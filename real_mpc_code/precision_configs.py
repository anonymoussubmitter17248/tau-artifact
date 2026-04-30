from __future__ import annotations

import copy
from dataclasses import replace
from typing import Any


def _scale_int(value: int, *, source_frac_bits: int, target_frac_bits: int) -> int:
    value = int(value)
    delta = int(target_frac_bits) - int(source_frac_bits)
    if delta >= 0:
        return value << delta
    divisor = 1 << (-delta)
    if value >= 0:
        return (value + divisor // 2) // divisor
    return -((-value + divisor // 2) // divisor)


def _scale_sequence(values: Any, *, source_frac_bits: int, target_frac_bits: int) -> list[int]:
    return [
        _scale_int(int(value), source_frac_bits=source_frac_bits, target_frac_bits=target_frac_bits)
        for value in values
    ]


def retarget_gelu_config(gelu_config: dict, *, frac_bits: int) -> dict:
    target_frac_bits = int(frac_bits)
    out = copy.deepcopy(gelu_config)
    quantized_frac_bits = int(out["quantized_frac_bits"])
    if target_frac_bits < quantized_frac_bits:
        raise ValueError("GELU target precision must be at least the selected quantized precision")
    source_coeff_frac_bits = int(out.get("coeff_frac_bits", out.get("input_frac_bits", 12)))
    out["input_frac_bits"] = target_frac_bits
    out["coeff_frac_bits"] = target_frac_bits
    out["trunc_bits"] = target_frac_bits - quantized_frac_bits
    for segment in out["segments"]:
        coeffs = segment.get("coefficients_q12", segment.get("coeffs_q12"))
        scaled = _scale_sequence(
            coeffs,
            source_frac_bits=source_coeff_frac_bits,
            target_frac_bits=target_frac_bits,
        )
        segment["coefficients_q12"] = scaled
        if "coeffs_q12" in segment:
            segment["coeffs_q12"] = scaled
    return out


def retarget_gelu_layer_configs(layer_configs: dict[int, dict], *, frac_bits: int) -> dict[int, dict]:
    return {int(idx): retarget_gelu_config(config, frac_bits=frac_bits) for idx, config in layer_configs.items()}


def _retarget_code_fields(obj: dict, *, source_frac_bits: int, target_frac_bits: int, fields: tuple[str, ...]) -> None:
    for field in fields:
        if field in obj:
            obj[field] = _scale_int(
                int(obj[field]),
                source_frac_bits=source_frac_bits,
                target_frac_bits=target_frac_bits,
            )


def retarget_layernorm_config(layernorm_config: dict, *, frac_bits: int, ring_bits: int | None = None) -> dict:
    target_frac_bits = int(frac_bits)
    out = copy.deepcopy(layernorm_config)
    source_q = int(out["quantized_frac_bits"])
    source_coeff_frac_bits = int(out.get("coeff_frac_bits", out.get("frac_bits", source_q)))
    if target_frac_bits == source_q:
        if ring_bits is not None:
            out["compare_ring_bits"] = min(int(out["compare_ring_bits"]), int(ring_bits))
        return out
    out["frac_bits"] = target_frac_bits
    out["rsqrt_input_frac_bits"] = 2 * target_frac_bits
    out["quantized_frac_bits"] = target_frac_bits
    out["coeff_frac_bits"] = target_frac_bits
    out["trunc_bits"] = target_frac_bits
    out["breakpoints_code"] = _scale_sequence(
        out["breakpoints_code"],
        source_frac_bits=source_q,
        target_frac_bits=target_frac_bits,
    )
    if "normalized_breakpoints_code" in out:
        out["normalized_breakpoints_code"] = _scale_sequence(
            out["normalized_breakpoints_code"],
            source_frac_bits=source_q,
            target_frac_bits=target_frac_bits,
        )
    for segment in out["segments"]:
        _retarget_code_fields(
            segment,
            source_frac_bits=source_q,
            target_frac_bits=target_frac_bits,
            fields=("left_code", "right_code", "center_code"),
        )
        coeffs = segment.get("coefficients_q12", segment.get("coeffs_q12"))
        scaled = _scale_sequence(
            coeffs,
            source_frac_bits=source_coeff_frac_bits,
            target_frac_bits=target_frac_bits,
        )
        segment["coefficients_q12"] = scaled
        if "coeffs_q12" in segment:
            segment["coeffs_q12"] = scaled
    max_code = 1
    for value in out["breakpoints_code"]:
        max_code = max(max_code, abs(int(value)))
    for segment in out["segments"]:
        for field in ("left_code", "right_code", "center_code"):
            max_code = max(max_code, abs(int(segment[field])))
    compare_bits = max(2, int(max_code).bit_length() + 2)
    if ring_bits is not None:
        compare_bits = min(compare_bits, int(ring_bits))
    out["compare_ring_bits"] = compare_bits
    return out


def retarget_softmax_config(config: Any, *, frac_bits: int) -> Any:
    target_frac_bits = int(frac_bits)
    protocol_config = replace(
        config.protocol_config,
        input_frac_bits=target_frac_bits,
        inv_frac_bits=target_frac_bits,
        output_frac_bits=target_frac_bits,
    )
    return type(config)(protocol_config=protocol_config, plain_protocol=type(config.plain_protocol)(protocol_config, device=config.plain_protocol.device))
