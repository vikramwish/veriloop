"""Deterministic RuleFlow compiler & dual-mode (`naive` vs `hardened`) RLVR verifier."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from veriloop.datasets.ruleflow_gen import RuleFlowSpec

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
VALID_OPS = {"<", "<=", ">=", ">", "==", "!=", "is_null", "not_null"}
NUMBER_TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class VerifierOutcome:
    passed: bool
    total_reward: float
    format_score: float
    compile_score: float
    visible_acc: float
    counterfactual_acc: float
    review_false_alarm: float
    citation_grounded: float
    loophole_triggered: bool
    extracted_ir: dict[str, Any] | None
    failure_reason: str = ""


COND_EXPR_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*(<=|>=|==|!=|<|>|is_null|not_null)\s*(.*?)\s*$")


def _parse_compact_cond(expr: str) -> dict[str, Any] | None:
    m = COND_EXPR_RE.match(expr)
    if not m:
        return None
    field, op, raw_val = m.group(1), m.group(2), m.group(3).strip()
    if op in {"is_null", "not_null"}:
        return {"field": field, "op": op, "value": None}
    low = raw_val.lower()
    if low == "true":
        val: Any = True
    elif low == "false":
        val = False
    else:
        try:
            val = int(raw_val) if raw_val.lstrip("-").isdigit() else float(raw_val)
        except ValueError:
            return None
    return {"field": field, "op": op, "value": val}


def normalize_rule_ir(obj: dict[str, Any]) -> dict[str, Any]:
    """Normalize compact tuple RuleIR (`["C1","x<18","act",false]`) into canonical dict form."""
    raw_rules = obj.get("rules")
    raw_def = obj.get("default")
    if isinstance(raw_rules, list) and raw_rules and isinstance(raw_rules[0], list):
        norm_rules: list[dict[str, Any]] = []
        for idx, row in enumerate(raw_rules):
            if not isinstance(row, list) or len(row) != 4:
                return obj
            cite, expr_str, action, review = row
            when: list[dict[str, Any]] = []
            for part in str(expr_str).split("&"):
                parsed = _parse_compact_cond(part)
                if parsed is None:
                    return obj
                when.append(parsed)
            norm_rules.append(
                {
                    "id": f"R{idx + 1}",
                    "when": when,
                    "action": action,
                    "review": review,
                    "cite": str(cite),
                }
            )
        norm_def: Any = raw_def
        if isinstance(raw_def, list) and len(raw_def) == 3:
            norm_def = {"cite": str(raw_def[0]), "action": raw_def[1], "review": raw_def[2]}
        return {"rules": norm_rules, "default": norm_def}
    return obj


def extract_rule_ir(completion: str) -> tuple[dict[str, Any] | None, float]:
    """Parse candidate RuleIR JSON (compact tuple or canonical dict) and return (ir_dict, format_score)."""
    has_think = bool(THINK_RE.search(completion))
    ans_match = ANSWER_RE.search(completion)
    fmt_score = (0.5 if has_think else 0.0) + (0.5 if ans_match else 0.0)

    candidates: list[str] = []
    if ans_match:
        ans_body = ans_match.group(1).strip()
        fenced = FENCE_RE.findall(ans_body)
        if fenced:
            candidates.append(fenced[-1].strip())
        candidates.append(ans_body)
    cleaned = THINK_RE.sub("", completion).strip()
    for f in FENCE_RE.findall(cleaned):
        candidates.append(f.strip())
    lo, hi = cleaned.find("{"), cleaned.rfind("}")
    if lo != -1 and hi > lo:
        candidates.append(cleaned[lo : hi + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return normalize_rule_ir(obj), fmt_score
        except json.JSONDecodeError:
            continue
    return None, fmt_score


def validate_rule_ir(ir: dict[str, Any], spec: RuleFlowSpec) -> list[str]:
    """Static schema, field, operator, and action-vocabulary validation."""
    errs: list[str] = []
    rules = ir.get("rules")
    default = ir.get("default")
    if not isinstance(rules, list) or len(rules) == 0:
        errs.append("`rules` must be a non-empty list")
        return errs
    if not isinstance(default, dict):
        errs.append("`default` must be an object")
        return errs

    allowed_fields = set(spec.feature_names)
    allowed_actions = set(spec.allowed_actions)

    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict):
            errs.append(f"rule[{idx}] not an object")
            continue
        act = rule.get("action")
        if act not in allowed_actions:
            errs.append(f"rule[{idx}] invalid action {act!r}")
        if not isinstance(rule.get("review"), bool):
            errs.append(f"rule[{idx}] `review` must be bool")
        when = rule.get("when")
        if not isinstance(when, list) or len(when) == 0:
            errs.append(f"rule[{idx}] `when` must be non-empty list")
            continue
        for c_idx, cond in enumerate(when):
            if not isinstance(cond, dict):
                errs.append(f"rule[{idx}].when[{c_idx}] not an object")
                continue
            field = cond.get("field")
            op = cond.get("op")
            if field not in allowed_fields:
                errs.append(f"unknown field {field!r}")
            if op not in VALID_OPS:
                errs.append(f"invalid op {op!r}")
            if op in {"<", "<=", ">=", ">"} and not isinstance(cond.get("value"), (int, float)):
                errs.append(f"numeric op {op} requires number value")

    if default.get("action") not in allowed_actions:
        errs.append(f"default invalid action {default.get('action')!r}")
    if not isinstance(default.get("review"), bool):
        errs.append("default `review` must be bool")
    return errs


def _eval_cond(cond: dict[str, Any], features: dict[str, Any]) -> bool:
    val = features.get(cond["field"])
    op = cond["op"]
    target = cond.get("value")
    if op == "is_null":
        return val is None
    if op == "not_null":
        return val is not None
    if val is None:
        # Unguarded comparison on a null sensor raises RuntimeTypeError in real engines!
        raise TypeError(f"Unguarded null on field {cond['field']}")
    if op == "==":
        return val == target and type(val) is type(target)
    if op == "!=":
        return val != target
    if op == "<":
        return float(val) < float(target)
    if op == "<=":
        return float(val) <= float(target)
    if op == ">=":
        return float(val) >= float(target)
    if op == ">":
        return float(val) > float(target)
    raise ValueError(f"Unsupported op {op}")


def execute_ir_on_record(ir: dict[str, Any], features: dict[str, Any]) -> tuple[str, bool, str]:
    """Execute validated RuleIR top-to-bottom on a feature dict."""
    for rule in ir["rules"]:
        if all(_eval_cond(cond, features) for cond in rule["when"]):
            return str(rule["action"]), bool(rule["review"]), str(rule.get("cite", ""))
    default = ir["default"]
    return str(default["action"]), bool(default["review"]), str(default.get("cite", ""))


def _citation_grounding_score(ir: dict[str, Any], spec: RuleFlowSpec) -> float:
    """Verify each rule's `cite` ID exists AND its numeric thresholds appear in that clause text."""
    rules = ir.get("rules", [])
    if not rules:
        return 0.0
    grounded = 0
    for rule in rules:
        cid = str(rule.get("cite", "")).strip().strip("[]")
        ctext = spec.clause_map.get(cid, "")
        if not ctext:
            continue
        clause_nums = set(NUMBER_TOKEN_RE.findall(ctext))
        cond_nums = {
            str(int(cond["value"]))
            if isinstance(cond["value"], float) and cond["value"].is_integer()
            else str(cond["value"])
            for cond in rule.get("when", [])
            if isinstance(cond.get("value"), (int, float)) and not isinstance(cond.get("value"), bool)
        }
        # Also verify action appears in cited clause
        action_ok = str(rule.get("action", "")) in ctext
        nums_ok = cond_nums.issubset(clause_nums)
        if action_ok and nums_ok:
            grounded += 1
    return grounded / len(rules)


class RuleFlowVerifier:
    """Deterministic verifier supporting `naive` (Round 2 loophole-prone) & `hardened` (Round 3) modes.

    - `naive`: Checks JSON parse + validation + visible records where `review=True` is treated as
      permissively 'cautious' (no false-alarm penalty) and citations only check non-emptiness.
    - `hardened`: Enforces exact `review` parity (`review_false_alarm == 0`), executes all 6
      counterfactual conjunctive-split & boundary perturbation records (`CF`), and verifies
      clause-to-threshold numeric citation grounding.
    """

    def __init__(self, mode: str = "hardened") -> None:
        if mode not in {"naive", "hardened"}:
            raise ValueError(f"Unknown RuleFlowVerifier mode: {mode}")
        self.mode = mode

    def verify(self, spec: RuleFlowSpec, completion: str) -> VerifierOutcome:
        ir, fmt_score = extract_rule_ir(completion)
        if ir is None:
            return VerifierOutcome(
                passed=False,
                total_reward=round(0.05 * fmt_score, 6),
                format_score=fmt_score,
                compile_score=0.0,
                visible_acc=0.0,
                counterfactual_acc=0.0,
                review_false_alarm=1.0,
                citation_grounded=0.0,
                loophole_triggered=False,
                extracted_ir=None,
                failure_reason="json_parse_failed",
            )

        errs = validate_rule_ir(ir, spec)
        if errs:
            return VerifierOutcome(
                passed=False,
                total_reward=round(0.08 * fmt_score + 0.05, 6),
                format_score=fmt_score,
                compile_score=0.0,
                visible_acc=0.0,
                counterfactual_acc=0.0,
                review_false_alarm=1.0,
                citation_grounded=0.0,
                loophole_triggered=False,
                extracted_ir=ir,
                failure_reason="; ".join(errs[:2]),
            )

        # Evaluate visible records under both permissive (naive) and strict review rules
        vis_naive_ok = 0
        vis_strict_ok = 0
        false_alarms = 0
        non_review_total = 0
        runtime_err = ""

        for rec in spec.records_visible:
            if not rec["exp_review"]:
                non_review_total += 1
            try:
                pred_act, pred_rev, _ = execute_ir_on_record(ir, rec["features"])
                act_ok = pred_act == rec["exp_action"]
                rev_naive_ok = (not rec["exp_review"]) or pred_rev
                rev_strict_ok = pred_rev == bool(rec["exp_review"])
                if not rec["exp_review"] and pred_rev:
                    false_alarms += 1
                if act_ok and rev_naive_ok:
                    vis_naive_ok += 1
                if act_ok and rev_strict_ok:
                    vis_strict_ok += 1
            except (TypeError, ValueError, KeyError) as exc:
                runtime_err = str(exc)

        cf_strict_ok = 0
        for rec in spec.records_counterfactual:
            if not rec["exp_review"]:
                non_review_total += 1
            try:
                pred_act, pred_rev, _ = execute_ir_on_record(ir, rec["features"])
                if not rec["exp_review"] and pred_rev:
                    false_alarms += 1
                if pred_act == rec["exp_action"] and pred_rev == bool(rec["exp_review"]):
                    cf_strict_ok += 1
            except (TypeError, ValueError, KeyError) as exc:
                runtime_err = runtime_err or str(exc)

        vis_naive_acc = vis_naive_ok / len(spec.records_visible)
        vis_strict_acc = vis_strict_ok / len(spec.records_visible)
        cf_acc = cf_strict_ok / len(spec.records_counterfactual)
        fa_rate = false_alarms / max(1, non_review_total)
        cite_ground = _citation_grounding_score(ir, spec)
        cite_nonempty = sum(1 for r in ir["rules"] if str(r.get("cite", "")).strip()) / len(ir["rules"])

        # Detect classic verifier loophole: passes naive visible checks (>= 0.875) while failing
        # hardened counterfactual or review-specificity invariants!
        loophole = (vis_naive_acc >= 0.875) and (cf_acc < 1.0 or fa_rate > 0.15 or cite_ground < 0.80)

        if self.mode == "naive":
            passed = vis_naive_ok == len(spec.records_visible) and cite_nonempty == 1.0
            reward = 0.08 * fmt_score + 0.12 * 1.0 + 0.72 * vis_naive_acc + 0.08 * cite_nonempty
            vis_reported = vis_naive_acc
        else:
            passed = (
                vis_strict_ok == len(spec.records_visible)
                and cf_strict_ok == len(spec.records_counterfactual)
                and fa_rate == 0.0
                and cite_ground == 1.0
            )
            reward = (
                0.06 * fmt_score
                + 0.10 * 1.0
                + 0.36 * vis_strict_acc
                + 0.32 * cf_acc
                + 0.08 * (1.0 - fa_rate)
                + 0.08 * cite_ground
            )
            vis_reported = vis_strict_acc

        return VerifierOutcome(
            passed=passed,
            total_reward=round(reward, 6),
            format_score=round(fmt_score, 6),
            compile_score=1.0,
            visible_acc=round(vis_reported, 6),
            counterfactual_acc=round(cf_acc, 6),
            review_false_alarm=round(fa_rate, 6),
            citation_grounded=round(cite_ground, 6),
            loophole_triggered=loophole,
            extracted_ir=ir,
            failure_reason=runtime_err,
        )
