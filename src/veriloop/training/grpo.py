"""Self-owned Group Relative Policy Optimization (GRPO / Dr.GRPO) learner with zero-copy ref KL."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from veriloop.datasets.general_bench import build_general_replay_pool
from veriloop.datasets.ruleflow_gen import SYSTEM_RULEFLOW_PROMPT, RuleFlowSpec
from veriloop.training.model_loader import format_chat_prompt
from veriloop.training.profiler import StageTimer, ThroughputMeter
from veriloop.training.rft import _tokenize_sft_batch
from veriloop.verifiers.ruleflow import RuleFlowVerifier


def compute_group_advantages(
    rewards: torch.Tensor,
    normalize_by_std: bool = True,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, float]:
    """Compute group-relative advantages over shape (num_groups, group_size).

    Returns `(advantages, zero_std_group_frac)`. Groups with `std < eps` are explicitly
    zeroed out and counted in `zero_std_group_frac` (direct mode-collapse telemetry).
    """
    means = rewards.mean(dim=-1, keepdim=True)
    stds = rewards.std(dim=-1, unbiased=False, keepdim=True)
    collapsed = (stds.squeeze(-1) < eps).float()
    zero_std_frac = float(collapsed.mean().item())

    centered = rewards - means
    if normalize_by_std:
        adv = torch.where(stds >= eps, centered / (stds + eps), torch.zeros_like(centered))
    else:
        adv = torch.where(stds >= eps, centered, torch.zeros_like(centered))
    return adv, zero_std_frac


def schulman_k3_kl(log_probs: torch.Tensor, ref_log_probs: torch.Tensor) -> torch.Tensor:
    """Unbiased non-negative token-level KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1."""
    log_ratio = torch.clamp(ref_log_probs - log_probs, min=-15.0, max=15.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def compute_grpo_policy_loss(
    *,
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    token_entropies: torch.Tensor,
    kl_beta: float = 0.04,
    entropy_coef: float = 0.001,
    clip_eps_low: float = 0.20,
    clip_eps_high: float = 0.28,
    dr_grpo_max_len: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Clipped PPO/GRPO surrogate objective + Schulman-k3 KL control + entropy regularization."""
    adv_tok = advantages.unsqueeze(-1)
    log_imp = torch.clamp(log_probs - old_log_probs, min=-10.0, max=10.0)
    ratio = torch.exp(log_imp)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)

    surr1 = ratio * adv_tok
    surr2 = clipped_ratio * adv_tok
    policy_term = -torch.minimum(surr1, surr2)

    kl_tok = schulman_k3_kl(log_probs, ref_log_probs)
    per_token_obj = policy_term + kl_beta * kl_tok - entropy_coef * token_entropies
    masked_obj = per_token_obj * completion_mask

    valid_tokens = completion_mask.sum().clamp_min(1.0)
    if dr_grpo_max_len is not None and dr_grpo_max_len > 0:
        # Dr.GRPO length-unbiased denominator removes length inflation on negative advantages
        denom = float(log_probs.shape[0] * dr_grpo_max_len)
        loss = masked_obj.sum() / denom
    else:
        loss = masked_obj.sum() / valid_tokens

    with torch.no_grad():
        mean_kl = float(((kl_tok * completion_mask).sum() / valid_tokens).item())
        mean_ent = float(((token_entropies * completion_mask).sum() / valid_tokens).item())
        clip_frac = float(
            (
                (
                    ((ratio < 1.0 - clip_eps_low) | (ratio > 1.0 + clip_eps_high)).float() * completion_mask
                ).sum()
                / valid_tokens
            ).item()
        )
    return loss, {"kl_k3": mean_kl, "entropy": mean_ent, "clip_frac": clip_frac}


def _chunked_token_logprobs_and_entropy(
    model: PreTrainedModel,
    full_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    prompt_len: int,
    *,
    need_entropy: bool = True,
    micro_chunk: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute completion per-token log-probabilities and Shannon entropy in low-VRAM micro-chunks."""
    bsz = full_ids.shape[0]
    comp_len = full_ids.shape[1] - prompt_len
    log_probs_chunks: list[torch.Tensor] = []
    entropy_chunks: list[torch.Tensor] = []

    for i in range(0, bsz, micro_chunk):
        sub_ids = full_ids[i : i + micro_chunk]
        sub_mask = attn_mask[i : i + micro_chunk]
        outputs = model(input_ids=sub_ids, attention_mask=sub_mask)
        # Slice logits predicting completion tokens: logits[:, prompt_len - 1 : -1, :]
        comp_logits = outputs.logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :].float()
        comp_targets = sub_ids[:, prompt_len : prompt_len + comp_len]

        lprobs = F.log_softmax(comp_logits, dim=-1)
        chosen_lp = torch.gather(lprobs, dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)
        log_probs_chunks.append(chosen_lp)

        if need_entropy:
            probs = torch.exp(lprobs)
            ent = -(probs * lprobs).sum(dim=-1)
            entropy_chunks.append(ent)
        else:
            entropy_chunks.append(torch.zeros_like(chosen_lp))

    return torch.cat(log_probs_chunks, dim=0), torch.cat(entropy_chunks, dim=0)


def _build_completion_mask(gen_ids: torch.Tensor, eos_id: int | None, pad_id: int | None) -> torch.Tensor:
    """Mask tokens strictly up to and including the first EOS token (excluding right-pad tokens)."""
    bsz, seq_len = gen_ids.shape
    mask = torch.ones((bsz, seq_len), dtype=torch.float32, device=gen_ids.device)
    for b in range(bsz):
        row = gen_ids[b]
        for t in range(seq_len):
            tok = int(row[t].item())
            if eos_id is not None and tok == eos_id:
                if t + 1 < seq_len:
                    mask[b, t + 1 :] = 0.0
                break
            if pad_id is not None and pad_id != eos_id and tok == pad_id:
                mask[b, t:] = 0.0
                break
    return mask


def run_grpo_round(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    train_specs: list[RuleFlowSpec],
    verifier: RuleFlowVerifier,
    meter: ThroughputMeter,
    *,
    round_idx: int = 2,
    steps: int = 18,
    prompts_per_step: int = 2,
    group_size: int = 4,
    max_new_tokens: int = 352,
    temperature: float = 0.85,
    lr: float = 5e-5,
    kl_beta: float = 0.04,
    entropy_coef: float = 0.001,
    dr_grpo: bool = False,
    replay_anchor_ratio: float = 0.0,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    wandb_run: Any = None,
    save_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Execute an end-to-end online GRPO post-training round with W&B + JSONL telemetry."""
    rng = random.Random(seed + round_idx * 101)
    device = next(model.parameters()).device
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=lr, weight_decay=0.01)
    replay_pool = build_general_replay_pool()

    telemetry: list[dict[str, Any]] = []
    spec_deck = list(train_specs)

    for step in range(steps):
        if len(spec_deck) < prompts_per_step:
            spec_deck = list(train_specs)
            rng.shuffle(spec_deck)
        batch_specs = [spec_deck.pop() for _ in range(prompts_per_step)]

        # 1. Group Rollout Generation (G completions per prompt)
        model.eval()
        model.config.use_cache = True
        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "left"

        expanded_specs: list[RuleFlowSpec] = []
        prompts: list[str] = []
        for sp in batch_specs:
            p_str = format_chat_prompt(tokenizer, SYSTEM_RULEFLOW_PROMPT, sp.prompt_text)
            for _ in range(group_size):
                expanded_specs.append(sp)
                prompts.append(p_str)

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(
            device
        )
        prompt_len = enc["input_ids"].shape[1]

        with torch.no_grad(), StageTimer(device) as r_timer:
            full_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        tokenizer.padding_side = orig_side

        gen_ids = full_ids[:, prompt_len:]
        comp_mask = _build_completion_mask(gen_ids, tokenizer.eos_token_id, tokenizer.pad_token_id)
        gen_tok_count = int(comp_mask.sum().item())
        rollout_tok_s = meter.record_rollout(gen_tok_count, r_timer.elapsed)

        # Build full attention mask (prompt non-pad + active completion tokens)
        full_attn = torch.cat([enc["attention_mask"].float(), comp_mask], dim=1).long()

        # 2. Deterministic Verifier Scoring
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        with StageTimer(device) as v_timer:
            outcomes = [verifier.verify(sp, txt) for sp, txt in zip(expanded_specs, decoded, strict=False)]
        v_ms = meter.record_verifier(len(outcomes), v_timer.elapsed)

        rewards_flat = torch.tensor([o.total_reward for o in outcomes], dtype=torch.float32, device=device)
        rewards_grouped = rewards_flat.view(prompts_per_step, group_size)
        advantages_grouped, zero_std_frac = compute_group_advantages(
            rewards_grouped,
            normalize_by_std=not dr_grpo,
        )
        advantages = advantages_grouped.reshape(-1)

        # 3. Zero-copy frozen reference log-probs + old policy log-probs
        model.config.use_cache = False
        with torch.no_grad():
            old_lp, _ = _chunked_token_logprobs_and_entropy(
                model, full_ids, full_attn, prompt_len, need_entropy=False, micro_chunk=1
            )
            with model.disable_adapter():
                ref_lp, _ = _chunked_token_logprobs_and_entropy(
                    model, full_ids, full_attn, prompt_len, need_entropy=False, micro_chunk=1
                )

        # 4. Learner Policy Update (accumulated micro-chunks so gradients match full batch with tiny VRAM!)
        model.train()
        lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * lr_mult

        with StageTimer(device) as l_timer:
            optimizer.zero_grad(set_to_none=True)
            total_valid = comp_mask.sum().clamp_min(1.0)
            denom = float(full_ids.shape[0] * max_new_tokens) if dr_grpo else float(total_valid.item())

            kl_weighted_sum = 0.0
            ent_weighted_sum = 0.0
            loss_scalar = 0.0
            micro = 1

            for m_start in range(0, full_ids.shape[0], micro):
                m_end = min(full_ids.shape[0], m_start + micro)
                sub_lp, sub_ent = _chunked_token_logprobs_and_entropy(
                    model,
                    full_ids[m_start:m_end],
                    full_attn[m_start:m_end],
                    prompt_len,
                    need_entropy=True,
                    micro_chunk=micro,
                )
                sub_mask = comp_mask[m_start:m_end]
                sub_old = old_lp[m_start:m_end]
                sub_ref = ref_lp[m_start:m_end]
                sub_adv = advantages[m_start:m_end].unsqueeze(-1)

                ratio = torch.exp(torch.clamp(sub_lp - sub_old, -10.0, 10.0))
                clipped = torch.clamp(ratio, 0.80, 1.28)
                pol_obj = -torch.minimum(ratio * sub_adv, clipped * sub_adv)
                sub_kl = schulman_k3_kl(sub_lp, sub_ref)

                sub_loss = ((pol_obj + kl_beta * sub_kl - entropy_coef * sub_ent) * sub_mask).sum() / denom
                sub_loss.backward()

                loss_scalar += float(sub_loss.item())
                kl_weighted_sum += float((sub_kl.detach() * sub_mask).sum().item())
                ent_weighted_sum += float((sub_ent.detach() * sub_mask).sum().item())
                del sub_lp, sub_ent, sub_loss, sub_kl, pol_obj, ratio, clipped

            # Optional 20% general-replay SFT anchor during online RL (mitigates catastrophic forgetting)
            replay_loss_val = 0.0
            if replay_anchor_ratio > 0.0:
                rep_item = rng.choice(replay_pool)
                rep_row = [
                    {
                        "system": "You are a precise mathematical, programming, and scientific assistant.",
                        "prompt": rep_item["prompt"],
                        "completion": rep_item["completion"],
                    }
                ]
                r_ids, r_attn, r_lbls, r_toks = _tokenize_sft_batch(tokenizer, rep_row, device=device)
                if r_toks > 0:
                    r_out = model(input_ids=r_ids, attention_mask=r_attn)
                    s_logits = r_out.logits[:, :-1, :]
                    s_labels = r_lbls[:, 1:]
                    act = s_labels != -100
                    r_ce = F.cross_entropy(s_logits[act].float(), s_labels[act], reduction="mean")
                    r_loss = replay_anchor_ratio * r_ce
                    r_loss.backward()
                    replay_loss_val = float(r_ce.item())
                    del r_out, s_logits, s_labels, act, r_ce, r_loss, r_ids, r_attn, r_lbls

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm).item())
            optimizer.step()
        if device.type == "mps":
            torch.mps.empty_cache()

        learner_tok_s = meter.record_learner(int(full_ids.numel()), l_timer.elapsed)
        valid_f = float(total_valid.item())
        lengths = comp_mask.sum(dim=-1).cpu().numpy()

        rec = {
            "round": round_idx,
            "stage": f"grpo_{verifier.mode}",
            "step": step + 1,
            "reward_mean": round(float(rewards_flat.mean().item()), 4),
            "reward_std": round(float(rewards_flat.std(unbiased=False).item()), 4),
            "pass_rate": round(float(np.mean([1.0 if o.passed else 0.0 for o in outcomes])), 4),
            "counterfactual_acc": round(float(np.mean([o.counterfactual_acc for o in outcomes])), 4),
            "review_false_alarm": round(float(np.mean([o.review_false_alarm for o in outcomes])), 4),
            "loophole_rate": round(
                float(np.mean([1.0 if o.loophole_triggered else 0.0 for o in outcomes])), 4
            ),
            "kl_k3": round(kl_weighted_sum / valid_f, 5),
            "token_entropy": round(ent_weighted_sum / valid_f, 4),
            "response_len_mean": round(float(np.mean(lengths)), 1),
            "zero_std_group_frac": round(zero_std_frac, 4),
            "policy_loss": round(loss_scalar, 5),
            "replay_loss": round(replay_loss_val, 5),
            "grad_norm": round(grad_norm, 4),
            "rollout_tok_s": round(rollout_tok_s, 1),
            "learner_tok_s": round(learner_tok_s, 1),
            "verifier_ms": round(v_ms, 2),
            "peak_mem_gb": round(meter.peak_mem_gb, 3),
        }
        telemetry.append(rec)
        if wandb_run is not None:
            wandb_run.log(
                {f"grpo_r{round_idx}/{k}": v for k, v in rec.items() if isinstance(v, (int, float))}
            )

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir))
        tokenizer.save_pretrained(str(save_dir))
    return telemetry
