from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import json


def _digit_widths(total_bits: int, digit_bits: int) -> list[int]:
    widths = []
    remaining = int(total_bits)
    while remaining > 0:
        width = min(int(digit_bits), remaining)
        widths.append(width)
        remaining -= width
    return widths


@dataclass(frozen=True)
class StructuredLayerNormMetadata:
    exponent_values: tuple[int, ...]
    exponent_thresholds: tuple[int, ...]
    exponent_scale_frac_bits: int
    exponent_scale_coeffs: tuple[int, ...]
    exponent_compare_ring_bits: int
    exponent_compare_digit_bits: int
    norm_thresholds: tuple[int, ...]
    norm_lut_base_code: int
    norm_lut_input_bits: int
    norm_lut_thresholds: tuple[int, ...]
    norm_region_count: int
    norm_compare_ring_bits: int
    norm_compare_digit_bits: int
    mask_ring_bits: int
    normalize_trunc_digit_bits: int
    coeff_table_q12: tuple[tuple[int, ...], ...]
    merged_thresholds: tuple[int, ...]
    merged_coeffs_q12: tuple[int, ...]


_LAYERNORM_STRUCTURED_METADATA_CACHE: dict[tuple[object, ...], StructuredLayerNormMetadata] = {}


def layernorm_structured_runtime_enabled(layernorm_config: dict, *, override: str | None = None) -> bool:
    raw = "" if override is None else str(override).strip().lower()
    if raw in {"0", "false", "off", "no"}:
        return False
    coeffs = layernorm_config["segments"][0].get("coefficients_q12", [])
    degree = max(0, len(coeffs) - 1)
    return str(layernorm_config.get("kind", "")) == "folded_structured_normalized" and degree == 0


def layernorm_structured_runtime_mode(*, override: str | None = None) -> str:
    raw = "" if override is None else str(override).strip().lower()
    if raw in {"", "1", "true", "on", "yes", "normalized", "two_stage", "two-stage", "normalized_two_stage", "normalized-two-stage"}:
        return "normalized_two_stage"
    raise ValueError(
        "ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME_MODE must be "
        "normalized_two_stage"
    )


def interval_select_digit_bits(compare_ring_bits: int, threshold_count: int, output_ring_bits: int) -> int:
    low_bits = max(1, int(compare_ring_bits) - 1)
    if low_bits >= 32:
        return 4
    if low_bits >= 12:
        return 3
    if low_bits >= 6:
        return 2
    return 1


def structured_interval_index(breakpoints: tuple[int, ...], code: int) -> int:
    return max(0, min(len(breakpoints) - 2, bisect_right(breakpoints, int(code)) - 1))


def layernorm_structured_metadata(layernorm_config: dict) -> StructuredLayerNormMetadata:
    cache_key = ("layernorm_structured_metadata", json.dumps(layernorm_config, sort_keys=True))
    metadata = _LAYERNORM_STRUCTURED_METADATA_CACHE.get(cache_key)
    if metadata is not None:
        return metadata
    normalized_breakpoints = tuple(int(value) for value in layernorm_config["normalized_breakpoints_code"])
    if len(normalized_breakpoints) < 2:
        raise ValueError("structured LayerNorm requires normalized breakpoints")
    norm_lut_base_code = int(normalized_breakpoints[0])
    norm_lut_extent = int(normalized_breakpoints[-1]) - int(normalized_breakpoints[0])
    if norm_lut_extent <= 0 or norm_lut_extent & (norm_lut_extent - 1):
        raise ValueError("structured LayerNorm normalized interval must span a power-of-two domain")
    norm_lut_input_bits = int(norm_lut_extent.bit_length() - 1)
    segments = tuple(layernorm_config["segments"])
    q = int(layernorm_config["quantized_frac_bits"])
    exponent_values = tuple(
        sorted({max(0, int(segment["left_code"]).bit_length() - q - 1) for segment in segments})
    )
    exponent_thresholds = tuple(1 << (q + exp_idx + 1) for exp_idx in exponent_values[:-1])
    exponent_scale_frac_bits = int(max(exponent_values))
    exponent_scale_coeffs = tuple(1 << (exponent_scale_frac_bits - exp_idx) for exp_idx in exponent_values)
    norm_region_count = len(normalized_breakpoints) - 1
    coeff_rows: list[tuple[int, ...]] = []
    for exp_idx in exponent_values:
        row: list[int | None] = [None] * norm_region_count
        for segment in segments:
            segment_left = int(segment["left_code"])
            if max(0, segment_left.bit_length() - q - 1) != exp_idx:
                continue
            norm_left = segment_left >> exp_idx
            region_idx = structured_interval_index(normalized_breakpoints, norm_left)
            row[region_idx] = int(segment["coefficients_q12"][0])
        last_value: int | None = None
        for idx in range(norm_region_count):
            if row[idx] is None:
                row[idx] = last_value
            else:
                last_value = row[idx]
        last_value = None
        for idx in range(norm_region_count - 1, -1, -1):
            if row[idx] is None:
                row[idx] = last_value
            else:
                last_value = row[idx]
        if any(value is None for value in row):
            raise ValueError("structured LayerNorm coefficient tiling left an empty normalized region")
        coeff_rows.append(tuple(int(value) for value in row))
    merged_intervals: list[list[int]] = []
    for exp_idx, exp_value in enumerate(exponent_values):
        scaled_bounds = [int(boundary) << int(exp_value) for boundary in normalized_breakpoints]
        coeff_row = coeff_rows[exp_idx]
        for region_idx, coeff_q12 in enumerate(coeff_row):
            left = int(scaled_bounds[region_idx])
            right = int(scaled_bounds[region_idx + 1])
            coeff_value = int(coeff_q12)
            if not merged_intervals or merged_intervals[-1][1] != left or merged_intervals[-1][2] != coeff_value:
                merged_intervals.append([left, right, coeff_value])
            else:
                merged_intervals[-1][1] = right
    merged_thresholds = tuple(int(interval[1]) for interval in merged_intervals[:-1])
    merged_coeffs_q12 = tuple(int(interval[2]) for interval in merged_intervals)
    metadata = StructuredLayerNormMetadata(
        exponent_values=exponent_values,
        exponent_thresholds=exponent_thresholds,
        exponent_scale_frac_bits=exponent_scale_frac_bits,
        exponent_scale_coeffs=exponent_scale_coeffs,
        exponent_compare_ring_bits=int(layernorm_config["compare_ring_bits"]),
        exponent_compare_digit_bits=interval_select_digit_bits(
            int(layernorm_config["compare_ring_bits"]),
            len(exponent_thresholds),
            16,
        ),
        norm_thresholds=tuple(int(value) for value in normalized_breakpoints[1:-1]),
        norm_lut_base_code=norm_lut_base_code,
        norm_lut_input_bits=norm_lut_input_bits,
        norm_lut_thresholds=tuple(int(value) - norm_lut_base_code for value in normalized_breakpoints[1:-1]),
        norm_region_count=norm_region_count,
        norm_compare_ring_bits=max(normalized_breakpoints).bit_length() + 1,
        norm_compare_digit_bits=interval_select_digit_bits(
            max(normalized_breakpoints).bit_length() + 1,
            max(0, len(normalized_breakpoints) - 2),
            16,
        ),
        mask_ring_bits=16,
        normalize_trunc_digit_bits=int(layernorm_config["trunc_digit_bits"]),
        coeff_table_q12=tuple(coeff_rows),
        merged_thresholds=merged_thresholds,
        merged_coeffs_q12=merged_coeffs_q12,
    )
    _LAYERNORM_STRUCTURED_METADATA_CACHE[cache_key] = metadata
    return metadata
