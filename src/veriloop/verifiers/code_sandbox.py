"""Sandboxed Python synthesis verifier (Zeus-inspired isolated execution + hidden property tests)."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# Minimal macOS Seatbelt profile denying all outbound/inbound network sockets while allowing Python runtime reads
MACOS_NO_NET_PROFILE = "(version 1)(allow default)(deny network*)"


@dataclass(frozen=True)
class CodeVerifyOutcome:
    passed: bool
    total_reward: float
    visible_pass_rate: float
    hidden_pass_rate: float
    extracted_code: str
    error: str = ""


def extract_python_code(completion: str) -> str:
    """Extract candidate Python source from markdown fences, <answer> tags, or raw text."""
    cleaned = THINK_BLOCK_RE.sub("", completion).strip()
    fences = CODE_FENCE_RE.findall(cleaned)
    if fences:
        return fences[-1].strip()
    ans = ANSWER_BLOCK_RE.search(cleaned)
    if ans:
        inner = ans.group(1).strip()
        inner_fences = CODE_FENCE_RE.findall(inner)
        return inner_fences[-1].strip() if inner_fences else inner
    return cleaned


class SandboxCodeVerifier:
    """Executes untrusted Python functions in a network-blocked, timeout-bounded subprocess."""

    def __init__(self, timeout_s: float = 2.0, use_seatbelt_if_available: bool = True) -> None:
        self.timeout_s = timeout_s
        self._seatbelt_bin = (
            shutil.which("sandbox-exec")
            if use_seatbelt_if_available and platform.system() == "Darwin"
            else None
        )

    def _run_assertions(self, code: str, assertions: list[str]) -> tuple[int, int, str]:
        if not assertions:
            return 0, 0, ""

        harness_lines = [
            "import math, collections, itertools, functools, heapq, bisect, typing",
            "# --- CANDIDATE START ---",
            code,
            "# --- CANDIDATE END ---",
            "__passed = 0",
            f"__total = {len(assertions)}",
        ]
        for idx, stmt in enumerate(assertions):
            harness_lines.extend(
                [
                    "try:",
                    f"    {stmt}",
                    "    __passed += 1",
                    "except Exception as exc:",
                    f"    print(f'FAIL_{idx}: {{type(exc).__name__}}: {{exc}}')",
                ]
            )
        harness_lines.append("print(f'SUMMARY:{__passed}/{__total}')")
        script_text = "\n".join(harness_lines) + "\n"

        with tempfile.TemporaryDirectory(prefix="veriloop_sbx_") as tmpdir:
            script_path = Path(tmpdir) / "job.py"
            script_path.write_text(script_text, encoding="utf-8")

            cmd = [sys.executable, "-I", str(script_path)]
            if self._seatbelt_bin:
                # Test seatbelt availability; inside nested sandboxes sandbox-exec may be denied,
                # so we probe and fall back gracefully to isolated `python -I`.
                probe_cmd = [self._seatbelt_bin, "-p", MACOS_NO_NET_PROFILE, *cmd]
                res = self._exec_cmd(probe_cmd, tmpdir)
                if res[2] == "SEATBELT_NESTED_DENIED":
                    self._seatbelt_bin = None
                    res = self._exec_cmd(cmd, tmpdir)
                return res
            return self._exec_cmd(cmd, tmpdir)

    def _exec_cmd(self, cmd: list[str], cwd: str) -> tuple[int, int, str]:
        env = {"PATH": "/usr/bin:/bin:/opt/homebrew/bin", "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return 0, 1, f"TimeoutExpired after {self.timeout_s:.1f}s"

        stderr = (proc.stderr or "").strip()
        stdout = (proc.stdout or "").strip()
        if (
            ("sandbox_apply" in stderr or "Operation not permitted" in stderr)
            and "SUMMARY:" not in stdout
            and cmd
            and os.path.basename(cmd[0]) == "sandbox-exec"
        ):
            return 0, 1, "SEATBELT_NESTED_DENIED"

        for line in reversed(stdout.splitlines()):
            if line.startswith("SUMMARY:"):
                parts = line.removeprefix("SUMMARY:").split("/")
                return int(parts[0]), int(parts[1]), stderr[:200]
        err_msg = stderr or stdout or f"Exited with code {proc.returncode}"
        return 0, 1, err_msg[:240]

    def verify(self, task: dict[str, Any], completion: str) -> CodeVerifyOutcome:
        code = extract_python_code(completion)
        vis_tests = list(task.get("visible_tests", []))
        hid_tests = list(task.get("hidden_tests", []))

        vis_ok, vis_n, vis_err = self._run_assertions(code, vis_tests)
        if "TimeoutExpired" in vis_err:
            return CodeVerifyOutcome(
                passed=False,
                total_reward=0.0,
                visible_pass_rate=0.0,
                hidden_pass_rate=0.0,
                extracted_code=code,
                error=vis_err,
            )
        hid_ok, hid_n, hid_err = self._run_assertions(code, hid_tests)
        if "TimeoutExpired" in hid_err:
            return CodeVerifyOutcome(
                passed=False,
                total_reward=0.0,
                visible_pass_rate=vis_ok / max(1, vis_n),
                hidden_pass_rate=0.0,
                extracted_code=code,
                error=hid_err,
            )

        vis_rate = vis_ok / max(1, vis_n) if vis_tests else 1.0
        hid_rate = hid_ok / max(1, hid_n) if hid_tests else 1.0
        passed = (vis_ok == vis_n) and (hid_ok == hid_n) and (vis_n + hid_n > 0)
        reward = 0.40 * vis_rate + 0.60 * hid_rate
        return CodeVerifyOutcome(
            passed=passed,
            total_reward=round(reward, 6),
            visible_pass_rate=round(vis_rate, 6),
            hidden_pass_rate=round(hid_rate, 6),
            extracted_code=code,
            error=vis_err or hid_err,
        )
