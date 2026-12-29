"""Exact FedEx-LoRA aggregation helpers.

FedEx-LoRA keeps the active low-rank adapter between rounds. The server
averages the client factors and adds only the discrepancy between the
average product and the product of averages to the frozen base weight.
"""

from collections import OrderedDict

import torch

from federatedscope.contrib.flora import (
    compute_client_weights,
    split_lora_state,
)


def aggregate_fedex_updates(feedback, scalings, ignore_weight=False):
    """Average LoRA factors and compute the exact dense residual per target.

    Args:
        feedback: FederatedScope ``(sample_size, trainable_state)`` messages.
        scalings: Mapping from LoRA target name to its effective PEFT scale.
        ignore_weight: Use uniform rather than sample-size client weights.

    Returns:
        A tuple of ``(averaged_lora, residuals, non_lora_feedback)``.
    """
    weights = compute_client_weights(feedback, ignore_weight)
    client_pairs = []
    non_lora_feedback = []
    expected_targets = None

    for sample_size, state_dict in feedback:
        pairs, non_lora = split_lora_state(state_dict)
        targets = set(pairs)
        if expected_targets is None:
            expected_targets = targets
        elif targets != expected_targets:
            raise ValueError(
                "All clients must use the same LoRA target modules")
        client_pairs.append(pairs)
        non_lora_feedback.append((sample_size, non_lora))

    expected_targets = expected_targets or set()
    if set(scalings) != expected_targets:
        raise ValueError("LoRA scaling keys must match target modules")

    averaged_lora = OrderedDict()
    residuals = OrderedDict()
    for stem in sorted(expected_targets):
        first = client_pairs[0][stem]
        first_a = first["a"]
        first_b = first["b"]
        _validate_lora_pair(stem, first_a, first_b)

        averaged_a = torch.zeros_like(first_a, dtype=torch.float32)
        averaged_b = torch.zeros_like(first_b, dtype=torch.float32)
        ideal_delta = torch.zeros(
            (first_b.shape[0], first_a.shape[1]),
            dtype=torch.float32,
            device=first_a.device,
        )
        scaling = float(scalings[stem])

        for client_idx, pairs in enumerate(client_pairs):
            pair = pairs[stem]
            a = pair["a"]
            b = pair["b"]
            _validate_lora_pair(stem, a, b)
            if a.shape != first_a.shape or b.shape != first_b.shape:
                raise ValueError(
                    f"All clients must use identical LoRA shapes for {stem!r}")
            if pair["a_key"] != first["a_key"] or \
                    pair["b_key"] != first["b_key"]:
                raise ValueError(
                    f"All clients must use identical LoRA keys for {stem!r}")
            if a.device != first_a.device or b.device != first_b.device:
                raise ValueError(
                    f"All client LoRA tensors for {stem!r} must share a "
                    "device")

            weight = weights[client_idx]
            a_float = a.float()
            b_float = b.float()
            averaged_a.add_(a_float, alpha=weight)
            averaged_b.add_(b_float, alpha=weight)
            ideal_delta.add_(b_float @ a_float,
                             alpha=weight * scaling)

        # Install factors using their communicated dtype. The residual is
        # corrected against these exact cast values, so half-precision factor
        # rounding does not silently alter the intended server update.
        installed_a = averaged_a.to(dtype=first_a.dtype)
        installed_b = averaged_b.to(dtype=first_b.dtype)
        residual = ideal_delta - scaling * (
            installed_b.float() @ installed_a.float())

        averaged_lora[first["a_key"]] = installed_a
        averaged_lora[first["b_key"]] = installed_b
        residuals[stem] = residual

    return averaged_lora, residuals, non_lora_feedback


def apply_fedex_update(adapter_model,
                       averaged_lora,
                       residuals,
                       adapter_name="default"):
    """Merge residuals into W0 and overwrite the active LoRA factors in-place."""
    from peft.tuners.lora import LoraLayer

    pairs, non_lora = split_lora_state(averaged_lora)
    if non_lora:
        raise ValueError(
            "FedEx-LoRA averaged_lora must contain only LoRA parameters")

    modules = dict(adapter_model.model.named_modules())
    for stem in residuals:
        module = modules.get(stem)
        if not isinstance(module, LoraLayer):
            raise ValueError(f"No active LoRA layer found for target {stem!r}")

    if set(residuals) != set(pairs):
        raise ValueError(
            "FedEx-LoRA residual targets must match averaged LoRA targets")

    pending_updates = []
    for stem, pair in pairs.items():
        module = modules[stem]
        if adapter_name not in module.lora_A or \
                adapter_name not in module.lora_B:
            raise ValueError(
                f"LoRA target {stem!r} has no adapter {adapter_name!r}")

        a_param = module.lora_A[adapter_name].weight
        b_param = module.lora_B[adapter_name].weight
        if pair["a"].shape != a_param.shape or \
                pair["b"].shape != b_param.shape:
            raise ValueError(
                f"Aggregated LoRA shape does not match target {stem!r}")

        base_weight = module.get_base_layer().weight
        residual = residuals[stem]
        if residual.ndim != 2:
            raise ValueError(f"Residual for target {stem!r} must be a matrix")
        if getattr(module, "fan_in_fan_out", False):
            residual = residual.transpose(0, 1)
        if residual.shape != base_weight.shape:
            raise ValueError(
                f"Residual shape does not match base weight for {stem!r}")

        pending_updates.append(
            (base_weight, residual, a_param, pair["a"], b_param, pair["b"]))

    with torch.no_grad():
        for base_weight, residual, a_param, averaged_a, b_param, averaged_b \
                in pending_updates:
            base_weight.add_(
                residual.to(device=base_weight.device,
                            dtype=base_weight.dtype))
            a_param.copy_(
                averaged_a.to(device=a_param.device, dtype=a_param.dtype))
            b_param.copy_(
                averaged_b.to(device=b_param.device, dtype=b_param.dtype))

    return adapter_model


def _validate_lora_pair(stem, a, b):
    if not torch.is_tensor(a) or not torch.is_tensor(b):
        raise ValueError(f"LoRA target {stem!r} must contain tensors")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"LoRA target {stem!r} must contain matrices")
    if b.shape[1] != a.shape[0]:
        raise ValueError(f"LoRA rank mismatch for target {stem!r}")
