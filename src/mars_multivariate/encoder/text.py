"""Qwen text channel with mandatory PEFT LoRA adaptation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TextEncoder(nn.Module):
    """Encode textual case descriptions through a LoRA-adapted causal LM."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3.5-0.8B-Base",
        *,
        embedding_dim: int = 128,
        max_length: int = 256,
        pooling: str = "last",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError("PEFT is required for the production Qwen LoRA text channel") from exc
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if pooling not in {"last", "mean", "cls"}:
            raise ValueError(f"Unsupported pooling strategy: {pooling}")
        self.max_length = max_length
        self.pooling = pooling
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=True, use_fast=False
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        load_kwargs = {"trust_remote_code": True, "torch_dtype": torch.float32}
        try:
            from transformers import PreTrainedModel as _PTM

            if hasattr(_PTM, "set_use_kernels"):
                load_kwargs["use_kernels"] = False
        except Exception:
            pass
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **load_kwargs
        )
        hidden_size = getattr(base_model.config, "hidden_size", None)
        if hidden_size is None and hasattr(base_model.config, "text_config"):
            hidden_size = getattr(base_model.config.text_config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError(f"Cannot determine hidden size for {model_name_or_path}")
        model_type = str(getattr(base_model.config, "model_type", "")).lower()
        targets = (
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            if "qwen" in model_type or "llama" in model_type
            else ["q_proj", "v_proj"]
        )
        adapter = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=targets,
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base_model, adapter)
        self.projection = nn.Sequential(
            nn.Linear(int(hidden_size), int(hidden_size)),
            nn.GELU(),
            nn.Linear(int(hidden_size), embedding_dim),
        )

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1]
        if self.pooling == "last":
            if attention_mask is None:
                pooled = hidden[:, -1]
            else:
                positions = (attention_mask.sum(dim=1) - 1).clamp(min=0).long()
                rows = torch.arange(hidden.size(0), device=hidden.device)
                pooled = hidden[rows, positions]
        elif self.pooling == "mean":
            if attention_mask is None:
                pooled = hidden.mean(dim=1)
            else:
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = hidden[:, 0]
        return F.normalize(self.projection(pooled), p=2, dim=-1)
