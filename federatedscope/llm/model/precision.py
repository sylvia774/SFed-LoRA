"""Precision policy helpers for LLM base models and trainable LoRA weights."""

import torch


_DTYPES = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def resolve_precision_dtype(name):
    """Resolve an explicit precision name, or return ``None`` for ``auto``."""
    normalized = str(name).lower()
    if normalized == "auto":
        return None
    try:
        return _DTYPES[normalized]
    except KeyError as error:
        raise ValueError(
            f"Unsupported LLM precision {name!r}; expected one of "
            f"{['auto', *_DTYPES]}.") from error


def get_precision_name(config, field):
    precision = getattr(config.llm, "precision", None)
    return str(getattr(precision, field, "auto")).lower()


def cast_trainable_lora_parameters(model, dtype_name):
    """Cast only trainable LoRA parameters to the requested storage dtype."""
    dtype = resolve_precision_dtype(dtype_name)
    if dtype is None:
        return model
    for name, parameter in model.named_parameters():
        if "lora_" in name and parameter.requires_grad:
            parameter.data = parameter.data.to(dtype=dtype)
            if parameter.grad is not None:
                parameter.grad.data = parameter.grad.data.to(dtype=dtype)
    return model
