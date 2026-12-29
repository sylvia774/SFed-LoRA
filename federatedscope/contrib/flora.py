"""Minimal FLoRA aggregation and PEFT lifecycle helpers."""

from collections import OrderedDict
import copy
import math
import re

import torch

from federatedscope.llm.model.precision import cast_trainable_lora_parameters


_LORA_KEY_PATTERN = re.compile(
    r"^(?P<stem>.+)\.lora_(?P<factor>[AB])\."
    r"(?P<adapter>[^.]+)\.weight$")


def split_lora_state(state_dict):
    """Split a trainable state dict into paired LoRA and non-LoRA tensors."""
    pairs = OrderedDict()
    non_lora = OrderedDict()
    for key, value in state_dict.items():
        match = _LORA_KEY_PATTERN.match(key)
        if match is None:
            non_lora[key] = value
            continue

        stem = match.group("stem")
        factor = match.group("factor").lower()
        pair = pairs.setdefault(stem, {})
        pair[f"{factor}_key"] = key
        pair[factor] = value

    for stem, pair in pairs.items():
        if "a" not in pair:
            raise ValueError(f"LoRA target {stem!r} is missing lora_A")
        if "b" not in pair:
            raise ValueError(f"LoRA target {stem!r} is missing lora_B")

    return pairs, non_lora


def compute_client_weights(feedback, ignore_weight=False):
    """Return FederatedScope-compatible aggregation weights."""
    if not feedback:
        raise ValueError("FLoRA requires at least one client feedback")
    if ignore_weight:
        uniform = 1.0 / len(feedback)
        return tuple(uniform for _ in feedback)

    total = sum(float(sample_size) for sample_size, _ in feedback)
    if total <= 0:
        raise ValueError("The total client sample size must be positive")
    return tuple(float(sample_size) / total for sample_size, _ in feedback)


def stack_lora_updates(feedback, scalings, ignore_weight=False):
    """Stack effective client LoRA factors and retain non-LoRA feedback."""
    if len(feedback) != len(scalings):
        raise ValueError("Each client feedback requires a scaling mapping")

    weights = compute_client_weights(feedback, ignore_weight)
    client_pairs = []
    non_lora_feedback = []
    expected_targets = None

    for (sample_size, state_dict), scaling in zip(feedback, scalings):
        pairs, non_lora = split_lora_state(state_dict)
        targets = set(pairs)
        if expected_targets is None:
            expected_targets = targets
        elif targets != expected_targets:
            raise ValueError("All clients must use the same LoRA target modules")
        if set(scaling) != targets:
            raise ValueError("LoRA scaling keys must match target modules")
        client_pairs.append(pairs)
        non_lora_feedback.append((sample_size, non_lora))

    stacked = OrderedDict()
    total_rank = None
    for stem in sorted(expected_targets or ()):
        a_blocks = []
        b_blocks = []
        input_size = None
        output_size = None
        rank_sum = 0

        for client_idx, pairs in enumerate(client_pairs):
            pair = pairs[stem]
            a = pair["a"]
            b = pair["b"]
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"LoRA target {stem!r} must contain matrices")
            if b.shape[1] != a.shape[0]:
                raise ValueError(f"LoRA rank mismatch for target {stem!r}")
            if input_size is None:
                input_size = a.shape[1]
                output_size = b.shape[0]
            elif a.shape[1] != input_size or b.shape[0] != output_size:
                raise ValueError(
                    f"Incompatible base dimensions for target {stem!r}")

            effective_weight = (
                weights[client_idx] * float(scalings[client_idx][stem]))
            a_blocks.append(a * effective_weight)
            b_blocks.append(b)
            rank_sum += a.shape[0]

        if total_rank is None:
            total_rank = rank_sum
        elif total_rank != rank_sum:
            raise ValueError(
                "All target modules must have the same stacked rank")

        first_pair = client_pairs[0][stem]
        stacked[first_pair["a_key"]] = torch.cat(a_blocks, dim=0)
        stacked[first_pair["b_key"]] = torch.cat(b_blocks, dim=1)

    return stacked, non_lora_feedback, total_rank or 0


def get_active_lora_scalings(adapter_model, adapter_name="default"):
    """Return the effective PEFT scaling for every active LoRA target."""
    from peft.tuners.lora import LoraLayer

    scalings = {}
    for module_name, module in adapter_model.model.named_modules():
        if isinstance(module, LoraLayer) and adapter_name in module.scaling:
            scalings[module_name] = float(module.scaling[adapter_name])

    if not scalings:
        raise ValueError("No active LoRA layers were found.")
    return scalings


def discard_local_lora(adapter_model):
    """Remove the active LoRA adapter without merging it into the base model."""
    inner_model = adapter_model.model
    if hasattr(inner_model, "unload"):
        adapter_model.model = inner_model.unload()
    return adapter_model


def replace_with_fresh_local_lora(adapter_model, adapter_cfg):
    """Discard any previous local adapter and attach a freshly initialized one."""
    from peft import get_peft_model

    discard_local_lora(adapter_model)
    adapter_model.model = get_peft_model(adapter_model.model,
                                         copy.deepcopy(adapter_cfg))
    return adapter_model


def merge_stacked_lora(adapter_model, stacked_state, total_rank, adapter_cfg):
    """Attach a scale-one stacked adapter and merge it into the base weights."""
    from peft import get_peft_model

    if total_rank <= 0:
        raise ValueError("The stacked LoRA rank must be positive.")

    discard_local_lora(adapter_model)

    global_cfg = copy.deepcopy(adapter_cfg)
    global_cfg.r = total_rank
    global_cfg.lora_alpha = total_rank
    global_cfg.use_rslora = False
    global_cfg.rank_pattern = {}
    global_cfg.alpha_pattern = {}

    global_model = get_peft_model(adapter_model.model, global_cfg)
    incompatible = global_model.load_state_dict(stacked_state, strict=False)
    unexpected_lora = [
        key for key in incompatible.unexpected_keys if "lora_" in key
    ]
    if unexpected_lora:
        raise ValueError(
            f"Unexpected LoRA parameters in stacked state: {unexpected_lora}")

    adapter_model.model = global_model.merge_and_unload()
    return adapter_model


def scale_lora_a_in_state(state_dict, scalings, key_prefix=""):
    """Absorb each PEFT LoRA scale into A in a detached upload copy."""
    pairs, _ = split_lora_state(state_dict)
    expected = {
        stem[len(key_prefix):] if stem.startswith(key_prefix) else stem
        for stem in pairs
    }
    if set(scalings) != expected:
        raise ValueError("LoRA scaling keys must match target modules")

    scaled_state = OrderedDict()
    for key, value in state_dict.items():
        match = _LORA_KEY_PATTERN.match(key)
        if match is not None and match.group("factor") == "A":
            stem = match.group("stem")
            lookup_stem = stem[len(key_prefix):] \
                if stem.startswith(key_prefix) else stem
            scaled_state[key] = value.detach().clone() * scalings[lookup_stem]
        elif torch.is_tensor(value):
            scaled_state[key] = value.detach().clone()
        else:
            scaled_state[key] = copy.deepcopy(value)
    return scaled_state


def make_client_lora_config(base_cfg, adapter_args, client_num):
    """Derive a client's PEFT LoRA config from the existing YAML fields."""
    args = dict(adapter_args)
    package = args.pop("adapter_package", "peft")
    method = args.pop("adapter_method", "lora")
    if package != "peft" or method.lower() != "lora":
        raise ValueError("FLoRA requires the PEFT LoRA adapter")

    scale_alpha = args.pop("scale_alpha_by_client_num", False)
    args.pop("client_num", None)
    init_lora_a_mean = args.pop("init_lora_a_mean", None)
    if init_lora_a_mean is not None:
        raise ValueError(
            "FLoRA does not support the custom init_lora_a_mean extension")
    if scale_alpha and "lora_alpha" in args:
        args["lora_alpha"] = int(args["lora_alpha"] * math.sqrt(client_num))

    client_cfg = copy.deepcopy(base_cfg)
    for key, value in args.items():
        if not hasattr(client_cfg, key):
            raise ValueError(f"Unsupported PEFT LoRA option for FLoRA: {key}")
        setattr(client_cfg, key, value)

    client_cfg.rank_pattern = copy.deepcopy(
        getattr(client_cfg, "rank_pattern", {}))
    client_cfg.alpha_pattern = copy.deepcopy(
        getattr(client_cfg, "alpha_pattern", {}))
    return client_cfg


def reset_client_lora(adapter_model,
                      global_state,
                      adapter_cfg,
                      adapter_dtype="auto"):
    """Restore broadcast non-LoRA state, then attach a fresh local LoRA."""
    discard_local_lora(adapter_model)
    adapter_model.load_state_dict(global_state, strict=False)
    replace_with_fresh_local_lora(adapter_model, adapter_cfg)
    cast_trainable_lora_parameters(adapter_model, adapter_dtype)
    return adapter_model
