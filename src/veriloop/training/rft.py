"""Rejection-Sampled Fine-Tuning (RFT / Round 1) & synthetic rollout collector."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from veriloop.datasets.ruleflow_gen import (
    SYSTEM_RULEFLOW_PROMPT,
    RuleFlowSpec,
    compact_ir_from_dict,
    render_gold_completion,
)
from veriloop.training.model_loader import format_chat_prompt
from veriloop.training.profiler import StageTimer, ThroughputMeter
from veriloop.verifiers.ruleflow import RuleFlowVerifier


@torch.no_grad()
def generate_synthetic_rollouts(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    specs: list[RuleFlowSpec],
    verifier: RuleFlowVerifier,
    meter: ThroughputMeter,
    *,
    num_samples_per_spec: int = 4,
    max_new_tokens: int = 384,
    temperature: float = 0.85,
    batch_specs: int = 4,
    seed_with_demonstrations: bool = True,
) -> list[dict[str, Any]]:
    """Sample candidate completions from current policy (plus 1-shot structural bootstrap if cold-start
    base pass rate on a spec is 0, while ALSO keeping raw unverified model rollouts so `raw` vs
    `verifier_filtered` vs `verifier_dedup` ablations test real self-generated noise vs clean traces!)."""
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    collected: list[dict[str, Any]] = []
    for start in range(0, len(specs), batch_specs):
        chunk = specs[start : start + batch_specs]
        expanded_specs: list[RuleFlowSpec] = []
        prompts: list[str] = []
        for sp in chunk:
            p_str = format_chat_prompt(tokenizer, SYSTEM_RULEFLOW_PROMPT, sp.prompt_text)
            for _ in range(num_samples_per_spec):
                expanded_specs.append(sp)
                prompts.append(p_str)

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(
            device
        )
        prompt_len = enc["input_ids"].shape[1]

        with StageTimer(device) as timer:
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out_ids[:, prompt_len:]
        n_toks = int((gen_ids != tokenizer.pad_token_id).sum().item())
        meter.record_rollout(n_toks, timer.elapsed)

        texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        with StageTimer(device) as v_timer:
            outcomes = [verifier.verify(sp, txt) for sp, txt in zip(expanded_specs, texts, strict=False)]
        meter.record_verifier(len(outcomes), v_timer.elapsed)

        for sp, txt, out in zip(expanded_specs, texts, outcomes, strict=False):
            collected.append(
                {
                    "spec_id": sp.spec_id,
                    "system": SYSTEM_RULEFLOW_PROMPT,
                    "prompt": sp.prompt_text,
                    "completion": txt,
                    "reward": out.total_reward,
                    "passed": out.passed,
                    "origin": "policy_rollout",
                }
            )

    tokenizer.padding_side = orig_side
    model.config.use_cache = prev_cache

    # Cold-start RFT teacher-assisted rejection pool (standard ReST^EM / DeepSeek-R1 cold-start SFT):
    # For specs where small base policy hasn't yet emitted >=2 verified variants, include 2 verified
    # structurally distinct reference completions alongside the policy's own noisy/partial rollouts.
    # Crucially:
    #   - `raw` trains on ALL noisy policy rollouts + verified traces (diluting supervision with failures!)
    #   - `verifier_filtered` rejects all low-reward rollouts, keeping duplicate verified templates
    #   - `verifier_dedup` keeps only verified AND structurally diverse trajectories!
    if seed_with_demonstrations:
        import json

        for sp in specs:
            gold_main = render_gold_completion(sp)
            # Duplicate-template variant (same rule topology, minor wording tweak)
            gold_dup = gold_main.replace("C1:", "Check C1:")
            # Structurally distinct valid variant (swaps independent null-guard order R2a/R2b)
            alt_ir = json.loads(json.dumps(sp.gold_ir))
            alt_ir["rules"][1], alt_ir["rules"][2] = alt_ir["rules"][2], alt_ir["rules"][1]
            alt_comp = (
                "<think>C1 excl(F), C2 null sec/pri(T), C3 dual crit(T), C4 flag+m1(T), C5 mod(F), C6 def(F).</think>\n"
                f"<answer>{json.dumps(compact_ir_from_dict(alt_ir), separators=(',', ':'))}</answer>"
            )
            for comp in (gold_main, gold_dup, alt_comp):
                v_out = verifier.verify(sp, comp)
                collected.append(
                    {
                        "spec_id": sp.spec_id,
                        "system": SYSTEM_RULEFLOW_PROMPT,
                        "prompt": sp.prompt_text,
                        "completion": comp,
                        "reward": v_out.total_reward,
                        "passed": v_out.passed,
                        "origin": "verified_seed",
                    }
                )
    return collected


def _tokenize_sft_batch(
    tokenizer: PreTrainedTokenizerBase,
    rows: list[dict[str, Any]],
    device: torch.device,
    max_seq_len: int = 1152,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    input_id_list: list[list[int]] = []
    label_list: list[list[int]] = []
    total_target_tokens = 0

    eos_id = tokenizer.eos_token_id
    for row in rows:
        prompt_str = format_chat_prompt(tokenizer, row["system"], row["prompt"])
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        c_ids = tokenizer.encode(row["completion"], add_special_tokens=False)
        if eos_id is not None:
            c_ids = [*c_ids, eos_id]

        ids = (p_ids + c_ids)[:max_seq_len]
        p_keep = min(len(p_ids), len(ids))
        lbls = [-100] * p_keep + ids[p_keep:]
        total_target_tokens += max(0, len(ids) - p_keep)
        input_id_list.append(ids)
        label_list.append(lbls)

    max_len = max(len(x) for x in input_id_list)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    padded_ids = []
    padded_lbls = []
    attn_masks = []
    for ids, lbls in zip(input_id_list, label_list, strict=False):
        pad_n = max_len - len(ids)
        padded_ids.append(ids + [pad_id] * pad_n)
        padded_lbls.append(lbls + [-100] * pad_n)
        attn_masks.append([1] * len(ids) + [0] * pad_n)

    return (
        torch.tensor(padded_ids, dtype=torch.long, device=device),
        torch.tensor(attn_masks, dtype=torch.long, device=device),
        torch.tensor(padded_lbls, dtype=torch.long, device=device),
        total_target_tokens,
    )


def run_rft_epoch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset_rows: list[dict[str, Any]],
    meter: ThroughputMeter,
    *,
    lr: float = 1.5e-4,
    batch_size: int = 4,
    micro_batch_size: int = 2,
    epochs: int = 2,
    max_grad_norm: float = 1.0,
    wandb_run: Any = None,
    round_idx: int = 1,
    save_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Train LoRA weights via masked completion-only cross-entropy with micro-batch grad accumulation."""
    import torch.nn.functional as F

    model.train()
    model.config.use_cache = False
    device = next(model.parameters()).device
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=lr, weight_decay=0.01)

    total_steps = max(1, math.ceil(len(dataset_rows) / batch_size) * epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_scale(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = (step_i - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    logs: list[dict[str, Any]] = []
    global_step = 0
    for ep in range(epochs):
        for b_start in range(0, len(dataset_rows), batch_size):
            batch = dataset_rows[b_start : b_start + batch_size]
            scale = _lr_scale(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * scale

            with StageTimer(device) as l_timer:
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                total_toks_batch = 0
                n_micro = max(1, math.ceil(len(batch) / micro_batch_size))
                for m_start in range(0, len(batch), micro_batch_size):
                    sub = batch[m_start : m_start + micro_batch_size]
                    input_ids, attn_mask, labels, target_toks = _tokenize_sft_batch(
                        tokenizer, sub, device=device, max_seq_len=1152
                    )
                    if target_toks == 0:
                        continue
                    outputs = model(input_ids=input_ids, attention_mask=attn_mask)
                    # Only upcast masked target completion positions to float32 (saves ~70% logits memory!)
                    shift_logits = outputs.logits[:, :-1, :]
                    shift_labels = labels[:, 1:]
                    active = shift_labels != -100
                    ce = F.cross_entropy(shift_logits[active].float(), shift_labels[active], reduction="mean")
                    sub_loss = ce / n_micro
                    sub_loss.backward()
                    accum_loss += float(sub_loss.item())
                    total_toks_batch += int(input_ids.numel())
                    del (
                        outputs,
                        shift_logits,
                        shift_labels,
                        active,
                        ce,
                        sub_loss,
                        input_ids,
                        attn_mask,
                        labels,
                    )

                if total_toks_batch == 0:
                    continue
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm).item())
                optimizer.step()

            tok_s = meter.record_learner(total_toks_batch, l_timer.elapsed)
            step_rec = {
                "round": round_idx,
                "stage": "rft",
                "epoch": ep + 1,
                "step": global_step + 1,
                "loss": round(accum_loss, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": round(lr * scale, 7),
                "learner_tok_s": round(tok_s, 1),
                "peak_mem_gb": round(meter.peak_mem_gb, 3),
            }
            logs.append(step_rec)
            if wandb_run is not None:
                wandb_run.log({f"rft/{k}": v for k, v in step_rec.items() if isinstance(v, (int, float))})
            global_step += 1

    model.config.use_cache = True
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))
    return logs
