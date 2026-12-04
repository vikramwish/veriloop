"""Model & PEFT LoRA loader with automatic FlashAttention-2 / SDPA and bfloat16 selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from veriloop.training.profiler import select_device

DEFAULT_LORA_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_base_and_lora_model(
    model_name_or_path: str = "Qwen/Qwen2.5-0.5B-Instruct",
    *,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    adapter_path: str | Path | None = None,
    device_str: str = "auto",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, torch.device]:
    """Load causal LM in bfloat16 (CUDA/MPS) or float32 (CPU) and attach/restore rank-r LoRA."""
    device = select_device(device_str)
    dtype = torch.bfloat16 if device.type in {"cuda", "mps"} else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    attn_impl = "sdpa"
    if device.type == "cuda":
        try:
            import flash_attn  # noqa: F401

            attn_impl = "flash_attention_2"
        except ImportError:
            attn_impl = "sdpa"

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        dtype=dtype,
        attn_implementation=attn_impl,
    )
    base_model.to(device)

    if adapter_path is not None:
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(DEFAULT_LORA_MODULES),
            bias="none",
        )
        peft_model = get_peft_model(base_model, lora_cfg)

    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.to(device)
    return peft_model, tokenizer, device


def format_chat_prompt(
    tokenizer: PreTrainedTokenizerBase,
    system_prompt: str,
    user_prompt: str,
) -> str:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )
