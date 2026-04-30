#!/usr/bin/env python3

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import torch


ROOT = Path(__file__).resolve().parent
DEFAULT_EXP_POLY_SOLUTION = ROOT / "exp_q12_q20_piecewise_search_deg8_1ulp.json"
DEFAULT_CODEEXP_CANDIDATE_EVAL = ROOT / "radix_codeexp_candidate_eval.json"
DEFAULT_EXP_POLY_OUTPUT_FRAC_BITS = 20
DEFAULT_RADIX_INVERSE_BASE = 8
DEFAULT_RADIX_INVERSE_COEFF_FRAC_BITS = 24
DEFAULT_RADIX_INVERSE_PIECE_BREAKPOINTS = (0.34375, 0.5625, 0.78125)
DEFAULT_RADIX_INVERSE_PIECE_COEFFS_FP = (
    (247105967, -1151962017, 1705218485),
    (115028170, -259714504, 193136955),
    (76070132, -114353316, 56995012),
    (56990403, -64333038, 24133610),
)


def round_div_int(x: torch.Tensor, divisor: int | torch.Tensor) -> torch.Tensor:
    if isinstance(divisor, int):
        if divisor <= 0:
            raise ValueError("divisor must be positive")
        return torch.where(x >= 0, (x + divisor // 2) // divisor, -((-x + divisor // 2) // divisor))
    if torch.any(divisor <= 0):
        raise ValueError("divisor tensor must be positive")
    return torch.where(x >= 0, (x + divisor // 2) // divisor, -((-x + divisor // 2) // divisor))


def round_div_signed_int(x: torch.Tensor, divisor: int | torch.Tensor) -> torch.Tensor:
    if isinstance(divisor, int):
        if divisor == 0:
            raise ValueError("divisor must be non-zero")
        sign = 1 if divisor > 0 else -1
        d = abs(divisor)
        out = torch.where(x >= 0, (x + d // 2) // d, -((-x + d // 2) // d))
        return out if sign > 0 else -out
    if torch.any(divisor == 0):
        raise ValueError("divisor tensor must be non-zero")
    sign = torch.where(divisor >= 0, torch.ones_like(divisor), -torch.ones_like(divisor))
    d = divisor.abs()
    out = torch.where(x >= 0, (x + d // 2) // d, -((-x + d // 2) // d))
    return out * sign


def trunc_div_pow2_signed(x: torch.Tensor, bits: int) -> torch.Tensor:
    bits = int(bits)
    if bits < 0:
        raise ValueError("bits must be non-negative")
    if bits == 0:
        return x.to(torch.int64)
    return torch.bitwise_right_shift(x.to(torch.int64), bits)


def eval_public_poly_fixed(
    x_fp: torch.Tensor,
    *,
    coeffs_fp: torch.Tensor,
    x_frac_bits: int,
    coeff_frac_bits: int,
    out_frac_bits: int,
) -> torch.Tensor:
    coeffs = coeffs_fp.to(torch.int64)
    if coeffs.ndim == 1:
        acc = coeffs[0].expand_as(x_fp).clone()
        c1 = coeffs[1] if coeffs.numel() >= 2 else None
        c2 = coeffs[2] if coeffs.numel() >= 3 else None
    else:
        acc = coeffs[:, 0].clone()
        c1 = coeffs[:, 1] if coeffs.shape[1] >= 2 else None
        c2 = coeffs[:, 2] if coeffs.shape[1] >= 3 else None
    if c1 is not None:
        acc = acc + trunc_div_pow2_signed(c1 * x_fp, x_frac_bits)
    if c2 is not None:
        x2_fp = trunc_div_pow2_signed(x_fp * x_fp, x_frac_bits)
        acc = acc + trunc_div_pow2_signed(c2 * x2_fp, x_frac_bits)
    if coeff_frac_bits > out_frac_bits:
        return trunc_div_pow2_signed(acc, coeff_frac_bits - out_frac_bits)
    if coeff_frac_bits < out_frac_bits:
        return torch.bitwise_left_shift(acc, out_frac_bits - coeff_frac_bits)
    return acc


def eval_power_poly_low_depth_fixed(
    x_fp: torch.Tensor,
    *,
    coeffs_asc_fp: torch.Tensor,
    x_frac_bits: int,
) -> torch.Tensor:
    coeffs = [torch.full_like(x_fp, int(value.item()), dtype=torch.int64) for value in coeffs_asc_fp.to(torch.int64)]
    if len(coeffs) == 1:
        return coeffs[0]

    power = x_fp.to(torch.int64)
    while len(coeffs) > 1:
        next_power = trunc_div_pow2_signed(power * power, x_frac_bits) if len(coeffs) > 2 else None
        reduced: list[torch.Tensor] = []
        odd_terms: list[torch.Tensor] = []
        for idx in range(1, len(coeffs), 2):
            odd_terms.append(trunc_div_pow2_signed(coeffs[idx] * power, x_frac_bits))
        odd_idx = 0
        for idx in range(0, len(coeffs), 2):
            even = coeffs[idx]
            if idx + 1 < len(coeffs):
                reduced.append(even + odd_terms[odd_idx])
                odd_idx += 1
            else:
                reduced.append(even)
        coeffs = reduced
        if next_power is not None:
            power = next_power
    return coeffs[0]


def quantize_tensor(x: torch.Tensor, frac_bits: int) -> torch.Tensor:
    scale = 1 << frac_bits
    return torch.round(x.to(torch.float64) * scale).to(torch.int64)


def dequantize_tensor(x: torch.Tensor, frac_bits: int) -> torch.Tensor:
    return x.to(torch.float32) / float(1 << frac_bits)


@dataclass(frozen=True)
class RadixSoftmaxProtocolConfig:
    upper: float = 48.0
    refine_bits: int = 3
    input_frac_bits: int = 12
    exp_frac_bits: int = 20
    inv_frac_bits: int = 12
    output_frac_bits: int = 12
    clip_low: float = -16.0
    clip_high: float = 0.0
    exp_impl: Literal["lut", "piecewise_poly", "triple_4bit_lut", "double_4bit_lut", "rounded_lut"] = "lut"
    exp_poly_output_frac_bits: int = DEFAULT_EXP_POLY_OUTPUT_FRAC_BITS
    poly_solution_path: str | None = None
    poly_solution_key: str = "recommended_one_ulp"
    poly_coeff_frac_bits: int = 12
    poly_local_frac_bits: int = 19
    poly_eval_basis: Literal["normalized", "centered"] = "normalized"
    exp_lut_effective_frac_bits: int = 8
    exp_lut_factor_bits: int = 4
    exp_lut_floor_mode: Literal["clamp1", "plus1", "none"] = "clamp1"
    exp_input_mode: Literal["explicit_clip", "code_saturate"] = "explicit_clip"
    inv_impl: Literal[
        "frexp_lut",
        "piecewise_base8_quad",
        "anchor_residual_lut",
        "normalized_mantissa_lut",
        "mantissa_topbits_lut",
        "mantissa_global_affine",
    ] = "frexp_lut"
    inv_base: int = DEFAULT_RADIX_INVERSE_BASE
    inv_coeff_frac_bits: int = DEFAULT_RADIX_INVERSE_COEFF_FRAC_BITS
    inv_piece_breakpoints: tuple[float, ...] = DEFAULT_RADIX_INVERSE_PIECE_BREAKPOINTS
    inv_piece_coeffs_fp: tuple[tuple[int, ...], ...] = DEFAULT_RADIX_INVERSE_PIECE_COEFFS_FP
    inv_anchor_count: int = 8
    inv_residual_lut_bits: int = 4
    inv_residual_frac_bits: int = 16
    inv_direct_lut_bits: int = 4
    inv_newton_steps: int = 0

    @property
    def bucket_count(self) -> int:
        return 1 << self.refine_bits

    @property
    def bucket_width(self) -> float:
        return self.upper / float(self.bucket_count)

    @property
    def thresholds(self) -> list[float]:
        return [self.bucket_width * idx for idx in range(self.bucket_count)]


SEMI4_16_RADIX_SOFTMAX_PROTOCOL_CONFIG = RadixSoftmaxProtocolConfig(
    upper=48.0,
    refine_bits=3,
    input_frac_bits=12,
    exp_frac_bits=18,
    inv_frac_bits=12,
    output_frac_bits=12,
    clip_low=-(255.0 / 16.0),
    clip_high=0.0,
    exp_impl="double_4bit_lut",
    exp_lut_effective_frac_bits=4,
    exp_lut_factor_bits=4,
    inv_impl="anchor_residual_lut",
    inv_anchor_count=4,
    inv_residual_lut_bits=4,
    inv_residual_frac_bits=16,
)

DOUBLE4_CLIP12_5_RADIX_SOFTMAX_PROTOCOL_CONFIG = RadixSoftmaxProtocolConfig(
    upper=48.0,
    refine_bits=3,
    input_frac_bits=12,
    exp_frac_bits=18,
    inv_frac_bits=12,
    output_frac_bits=12,
    clip_low=-12.5,
    clip_high=0.0,
    exp_impl="double_4bit_lut",
    exp_lut_effective_frac_bits=4,
    exp_lut_factor_bits=4,
    exp_lut_floor_mode="none",
    exp_input_mode="explicit_clip",
    inv_impl="anchor_residual_lut",
    inv_anchor_count=4,
    inv_residual_lut_bits=4,
    inv_residual_frac_bits=16,
)

DOUBLE4_CODESAT12_5_RADIX_SOFTMAX_PROTOCOL_CONFIG = RadixSoftmaxProtocolConfig(
    upper=48.0,
    refine_bits=3,
    input_frac_bits=12,
    exp_frac_bits=18,
    inv_frac_bits=12,
    output_frac_bits=12,
    clip_low=-12.5,
    clip_high=0.0,
    exp_impl="double_4bit_lut",
    exp_lut_effective_frac_bits=4,
    exp_lut_factor_bits=4,
    exp_lut_floor_mode="none",
    exp_input_mode="code_saturate",
    inv_impl="anchor_residual_lut",
    inv_anchor_count=4,
    inv_residual_lut_bits=4,
    inv_residual_frac_bits=16,
)

REF2_U24_GAFF_B2_RADIX_SOFTMAX_PROTOCOL_CONFIG = replace(
    DOUBLE4_CODESAT12_5_RADIX_SOFTMAX_PROTOCOL_CONFIG,
    refine_bits=2,
    upper=24.0,
    inv_impl="mantissa_global_affine",
    inv_base=2,
    inv_newton_steps=0,
)

EXP8_FLATINV_RADIX_SOFTMAX_PROTOCOL_CONFIG = RadixSoftmaxProtocolConfig(
    upper=48.0,
    refine_bits=3,
    input_frac_bits=12,
    exp_frac_bits=18,
    inv_frac_bits=12,
    output_frac_bits=12,
    clip_low=-(255.0 / 16.0),
    clip_high=0.0,
    exp_impl="rounded_lut",
    exp_lut_effective_frac_bits=4,
    inv_impl="anchor_residual_lut",
    inv_anchor_count=4,
    inv_residual_lut_bits=4,
    inv_residual_frac_bits=16,
)


POLY_PIECEWISE_RADIX_SOFTMAX_PROTOCOL_CONFIG = RadixSoftmaxProtocolConfig(
    upper=48.0,
    refine_bits=3,
    input_frac_bits=12,
    exp_frac_bits=18,
    inv_frac_bits=12,
    output_frac_bits=12,
    clip_low=-16.0,
    clip_high=0.0,
    exp_impl="piecewise_poly",
    exp_poly_output_frac_bits=20,
    poly_coeff_frac_bits=14,
    poly_local_frac_bits=17,
    poly_eval_basis="centered",
    inv_impl="piecewise_base8_quad",
)

DEFAULT_RADIX_SOFTMAX_PROTOCOL_CONFIG = REF2_U24_GAFF_B2_RADIX_SOFTMAX_PROTOCOL_CONFIG

LEGACY_RADIX_SOFTMAX_PROTOCOL_CONFIG = RadixSoftmaxProtocolConfig(
    upper=48.0,
    refine_bits=3,
    input_frac_bits=12,
    exp_frac_bits=20,
    inv_frac_bits=12,
    output_frac_bits=12,
    clip_low=-16.0,
    clip_high=0.0,
    exp_impl="piecewise_poly",
    exp_poly_output_frac_bits=20,
    poly_coeff_frac_bits=14,
    poly_local_frac_bits=17,
    poly_eval_basis="centered",
    inv_impl="frexp_lut",
)


@dataclass(frozen=True)
class FixedPointCodeExpSegment:
    start_code: int
    end_code: int
    center_code: int
    coeffs_q18_asc: torch.Tensor


class FixedPointCodeExp:
    """Quantized exp approximation on the nonnegative code domain."""

    def __init__(
        self,
        *,
        input_frac_bits: int,
        effective_frac_bits: int,
        output_frac_bits: int,
        max_code: int,
        segments: list[FixedPointCodeExpSegment],
        device: torch.device,
    ) -> None:
        self.input_frac_bits = int(input_frac_bits)
        self.effective_frac_bits = int(effective_frac_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.max_code = int(max_code)
        self.segments = segments
        self.device = device
        self.max_degree = max(int(segment.coeffs_q18_asc.numel()) for segment in segments)
        self.thresholds = torch.tensor(
            [int(segment.start_code) for segment in segments],
            dtype=torch.int64,
            device=device,
        )
        self.centers = torch.tensor(
            [0] + [int(segment.center_code) for segment in segments],
            dtype=torch.int64,
            device=device,
        )
        coeff_rows = [torch.tensor([1 << self.output_frac_bits] + [0] * (self.max_degree - 1), dtype=torch.int64, device=device)]
        for segment in segments:
            coeffs = segment.coeffs_q18_asc.to(torch.int64).to(device)
            if coeffs.numel() < self.max_degree:
                coeffs = torch.cat(
                    [coeffs, torch.zeros(self.max_degree - coeffs.numel(), dtype=torch.int64, device=device)],
                    dim=0,
                )
            coeff_rows.append(coeffs)
        self.coeffs = torch.stack(coeff_rows, dim=0)

    @classmethod
    def from_candidate_eval(
        cls,
        path: Path,
        candidate_key: str,
        *,
        input_frac_bits: int,
        output_frac_bits: int = 18,
        device: torch.device,
    ) -> "FixedPointCodeExp":
        payload = json.loads(path.read_text())["candidate_specs"][candidate_key]
        segments = [
            FixedPointCodeExpSegment(
                start_code=int(segment["start_code"]),
                end_code=int(segment["end_code"]),
                center_code=int(segment["center_code"]),
                coeffs_q18_asc=torch.tensor(segment["coeffs_q18_asc"], dtype=torch.int64, device=device),
            )
            for segment in payload["segments"]
        ]
        proto = cls(
            input_frac_bits=input_frac_bits,
            effective_frac_bits=int(payload["effective_frac_bits"]),
            output_frac_bits=output_frac_bits,
            max_code=int(payload["max_code"]),
            segments=segments,
            device=device,
        )
        if output_frac_bits != 18:
            raise ValueError("FixedPointCodeExp currently expects q18 output coefficients")
        return proto

    @property
    def round_shift(self) -> int:
        return int(self.input_frac_bits) - int(self.effective_frac_bits)

    @property
    def round_offset(self) -> int:
        if self.round_shift <= 0:
            return 0
        return 1 << (self.round_shift - 1)

    @property
    def max_input_fp(self) -> int:
        return int(self.max_code) << int(self.round_shift)

    def eval(self, centered_fp: torch.Tensor) -> torch.Tensor:
        neg_fp = (-centered_fp.to(torch.int64)).clamp_(0, self.max_input_fp)
        if self.round_shift > 0:
            codes = round_div_int(neg_fp, 1 << self.round_shift)
        else:
            codes = neg_fp
        codes = codes.clamp_(0, self.max_code)
        out = torch.zeros_like(codes, dtype=torch.int64)
        for segment in self.segments:
            mask = (codes >= int(segment.start_code)) & (codes < int(segment.end_code))
            if not mask.any():
                continue
            dx = codes[mask].to(torch.int64) - int(segment.center_code)
            coeffs = segment.coeffs_q18_asc.to(torch.int64)
            seg = torch.full_like(dx, int(coeffs[0].item()))
            if coeffs.numel() >= 2:
                seg = seg + int(coeffs[1].item()) * dx
            if coeffs.numel() >= 3:
                seg = seg + int(coeffs[2].item()) * dx * dx
            out[mask] = seg
        return out


@dataclass(frozen=True)
class FixedPointExpPolySegment:
    left_fp: int
    right_fp: int
    width_fp: int
    midpoint_sum_fp: int
    coeffs_fp: torch.Tensor
    output_bias_fp: int = 0


class FixedPointPiecewiseExp:
    """Public piecewise polynomial exp approximation on the clipped Q12 domain."""

    def __init__(
        self,
        *,
        zero_tail_hi_fp: int | None,
        zero_tail_output_fp: int,
        segments: list[FixedPointExpPolySegment],
        input_frac_bits: int,
        coeff_frac_bits: int,
        local_frac_bits: int,
        eval_basis: Literal["normalized", "centered"],
        source_output_frac_bits: int,
        output_frac_bits: int,
        output_max_fp: int,
        device: torch.device,
    ) -> None:
        self.zero_tail_hi_fp = zero_tail_hi_fp
        self.zero_tail_output_fp = int(zero_tail_output_fp)
        self.segments = segments
        self.input_frac_bits = input_frac_bits
        self.coeff_frac_bits = coeff_frac_bits
        self.local_frac_bits = local_frac_bits
        self.eval_basis = eval_basis
        self.source_output_frac_bits = int(source_output_frac_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.output_max_fp = output_max_fp
        self.device = device
        self.right_bounds_fp = torch.tensor(
            [segment.right_fp for segment in segments[:-1]],
            dtype=torch.int64,
            device=device,
        )

    @staticmethod
    def _normalized_to_centered_coeffs(
        coeffs_desc: torch.Tensor,
        *,
        radius: float,
    ) -> torch.Tensor:
        coeffs_asc = torch.flip(coeffs_desc.to(torch.float64), dims=[0])
        centered_asc = coeffs_asc.clone()
        for degree in range(1, coeffs_asc.numel()):
            centered_asc[degree] = coeffs_asc[degree] / (radius**degree)
        return torch.flip(centered_asc, dims=[0])

    @classmethod
    def from_search_result(
        cls,
        path: Path,
        result_key: str,
        *,
        input_frac_bits: int,
        coeff_frac_bits: int,
        local_frac_bits: int,
        eval_basis: Literal["normalized", "centered"] = "normalized",
        source_output_frac_bits: int = DEFAULT_EXP_POLY_OUTPUT_FRAC_BITS,
        output_frac_bits: int = DEFAULT_EXP_POLY_OUTPUT_FRAC_BITS,
        output_max_fp: int,
        device: torch.device,
    ) -> "FixedPointPiecewiseExp":
        payload = json.loads(path.read_text())[result_key]
        scale = 1 << input_frac_bits
        segments: list[FixedPointExpPolySegment] = []
        zero_tail_hi_fp: int | None = None
        for segment in payload["segments"]:
            left_fp = int(round(float(segment["interval"][0]) * scale))
            right_fp = int(round(float(segment["interval"][1]) * scale))
            width_fp = max(1, right_fp - left_fp)
            coeffs_desc = torch.tensor(segment["normalized_power_coefficients"], dtype=torch.float64, device=device)
            if eval_basis == "centered" and coeffs_desc.numel() > 1:
                radius = width_fp / float(scale * 2)
                coeffs_desc = cls._normalized_to_centered_coeffs(coeffs_desc, radius=radius)
            coeffs_fp = quantize_tensor(coeffs_desc, coeff_frac_bits)
            segments.append(
                FixedPointExpPolySegment(
                    left_fp=left_fp,
                    right_fp=right_fp,
                    width_fp=width_fp,
                    midpoint_sum_fp=left_fp + right_fp,
                    coeffs_fp=coeffs_fp.to(torch.int64),
                )
            )
        if segments and int(torch.count_nonzero(segments[0].coeffs_fp).item()) == 0:
            zero_tail_hi_fp = segments[0].right_fp
            segments = segments[1:]
        proto = cls(
            zero_tail_hi_fp=zero_tail_hi_fp,
            zero_tail_output_fp=1,
            segments=segments,
            input_frac_bits=input_frac_bits,
            coeff_frac_bits=coeff_frac_bits,
            local_frac_bits=local_frac_bits,
            eval_basis=eval_basis,
            source_output_frac_bits=source_output_frac_bits,
            output_frac_bits=output_frac_bits,
            output_max_fp=output_max_fp,
            device=device,
        )
        return proto._with_certified_positive_bias()

    def _with_certified_positive_bias(self) -> "FixedPointPiecewiseExp":
        biased_segments: list[FixedPointExpPolySegment] = []
        for segment in self.segments:
            xs = torch.arange(segment.left_fp, segment.right_fp + 1, dtype=torch.int64, device=self.device)
            raw = self._eval_segment_raw(xs, segment)
            min_raw = int(raw.min().item())
            max_raw = int(raw.max().item())
            bias_fp = max(0, 1 - min_raw)
            if max_raw + bias_fp > self.output_max_fp:
                raise ValueError("certified exp bias would exceed the configured output upper bound")
            biased_segments.append(
                FixedPointExpPolySegment(
                    left_fp=segment.left_fp,
                    right_fp=segment.right_fp,
                    width_fp=segment.width_fp,
                    midpoint_sum_fp=segment.midpoint_sum_fp,
                    coeffs_fp=segment.coeffs_fp,
                    output_bias_fp=bias_fp,
                )
            )
        return FixedPointPiecewiseExp(
            zero_tail_hi_fp=self.zero_tail_hi_fp,
            zero_tail_output_fp=1,
            segments=biased_segments,
            input_frac_bits=self.input_frac_bits,
            coeff_frac_bits=self.coeff_frac_bits,
            local_frac_bits=self.local_frac_bits,
            eval_basis=self.eval_basis,
            source_output_frac_bits=self.source_output_frac_bits,
            output_frac_bits=self.output_frac_bits,
            output_max_fp=self.output_max_fp,
            device=self.device,
        )

    def eval(self, x_fp: torch.Tensor) -> torch.Tensor:
        flat = x_fp.reshape(-1).to(device=self.device, dtype=torch.int64)
        out = torch.full_like(flat, self.zero_tail_output_fp)
        active_mask = torch.ones_like(flat, dtype=torch.bool)
        if self.zero_tail_hi_fp is not None:
            active_mask = flat > self.zero_tail_hi_fp
        if not active_mask.any():
            return out.reshape_as(x_fp)
        active_flat = flat[active_mask]
        active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        seg_idx = (
            torch.bucketize(active_flat, self.right_bounds_fp, right=False)
            if self.right_bounds_fp.numel()
            else torch.zeros_like(active_flat)
        )
        for idx, segment in enumerate(self.segments):
            mask = seg_idx == idx
            if not mask.any():
                continue
            out[active_indices[mask]] = self._eval_segment(active_flat[mask], segment)
        return out.reshape_as(x_fp)

    def _eval_segment_raw(self, x_fp: torch.Tensor, segment: FixedPointExpPolySegment) -> torch.Tensor:
        coeffs_fp = segment.coeffs_fp
        output_shift_bits = self.coeff_frac_bits + (self.source_output_frac_bits - self.output_frac_bits)
        if coeffs_fp.numel() == 1:
            return trunc_div_pow2_signed(coeffs_fp[0].expand_as(x_fp), output_shift_bits)

        if self.eval_basis == "normalized":
            numer = torch.bitwise_left_shift((2 * x_fp) - segment.midpoint_sum_fp, self.local_frac_bits)
            t_fp = round_div_signed_int(numer, segment.width_fp).clamp(
                -(1 << self.local_frac_bits),
                1 << self.local_frac_bits,
            )
        elif self.eval_basis == "centered":
            centered_fp = (2 * x_fp) - segment.midpoint_sum_fp
            centered_frac_bits = self.input_frac_bits + 1
            shift = self.local_frac_bits - centered_frac_bits
            if shift >= 0:
                t_fp = torch.bitwise_left_shift(centered_fp, shift)
            else:
                t_fp = round_div_signed_int(centered_fp, 1 << (-shift))
        else:
            raise ValueError(f"unsupported piecewise exp basis {self.eval_basis!r}")
        coeffs_asc = torch.flip(coeffs_fp, dims=[0])
        acc = eval_power_poly_low_depth_fixed(
            t_fp,
            coeffs_asc_fp=coeffs_asc,
            x_frac_bits=self.local_frac_bits,
        )
        return trunc_div_pow2_signed(acc, output_shift_bits)

    def _eval_segment(self, x_fp: torch.Tensor, segment: FixedPointExpPolySegment) -> torch.Tensor:
        out = self._eval_segment_raw(x_fp, segment) + int(segment.output_bias_fp)
        return out


class FixedPointTriple4BitExp:
    """Approximate exp on [-16, 0] by rounding to Q8 and splitting into three 4-bit LUTs."""

    def __init__(
        self,
        *,
        input_frac_bits: int,
        effective_frac_bits: int,
        factor_bits: int,
        output_frac_bits: int,
        output_max_fp: int,
        clip_low: float,
        clip_high: float,
        floor_mode: Literal["clamp1", "plus1", "none"],
        device: torch.device,
    ) -> None:
        if factor_bits != 4:
            raise ValueError("triple 4-bit exp requires factor_bits=4")
        if clip_high != 0.0 or clip_low < -16.0 or clip_low > 0.0:
            raise ValueError("triple 4-bit exp expects a clipped negative interval ending at 0")
        total_bits = factor_bits * 3
        int_bits = total_bits - int(effective_frac_bits)
        if int_bits != 4:
            raise ValueError("triple 4-bit exp expects total bits to encode [0,16) as 4 integer bits")

        self.input_frac_bits = int(input_frac_bits)
        self.effective_frac_bits = int(effective_frac_bits)
        self.factor_bits = int(factor_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.output_max_fp = int(output_max_fp)
        self.floor_mode = floor_mode
        self.max_code = (1 << total_bits) - 1
        self.round_shift = self.input_frac_bits - self.effective_frac_bits
        if self.round_shift < 0:
            raise ValueError("effective exp precision must not exceed the input precision")
        self.input_max_fp = (1 << (self.input_frac_bits + int_bits)) - 1
        self.mask = (1 << self.factor_bits) - 1

        high_domain = torch.arange(1 << self.factor_bits, dtype=torch.float64, device=device)
        mid_domain = high_domain / float(1 << self.factor_bits)
        low_domain = high_domain / float(1 << (2 * self.factor_bits))
        self.high_lut_fp = quantize_tensor(torch.exp(-high_domain), self.output_frac_bits).to(torch.int64)
        self.mid_lut_fp = quantize_tensor(torch.exp(-mid_domain), self.output_frac_bits).to(torch.int64)
        self.low_lut_fp = quantize_tensor(torch.exp(-low_domain), self.output_frac_bits).to(torch.int64)
        self.device = device

    def eval(self, centered_fp: torch.Tensor) -> torch.Tensor:
        neg_fp = (-centered_fp.to(torch.int64)).clamp_(0, self.input_max_fp)
        if self.round_shift > 0:
            code = round_div_int(neg_fp, 1 << self.round_shift)
        else:
            code = neg_fp
        code = code.clamp(0, self.max_code)

        high = torch.bitwise_right_shift(code, 2 * self.factor_bits).to(torch.long)
        mid = torch.bitwise_and(torch.bitwise_right_shift(code, self.factor_bits), self.mask).to(torch.long)
        low = torch.bitwise_and(code, self.mask).to(torch.long)

        out = trunc_div_pow2_signed(self.high_lut_fp[high] * self.mid_lut_fp[mid], self.output_frac_bits)
        out = trunc_div_pow2_signed(out * self.low_lut_fp[low], self.output_frac_bits)
        if self.floor_mode == "clamp1":
            return out.clamp_(1, self.output_max_fp)
        if self.floor_mode == "plus1":
            return (out + 1).clamp_(1, self.output_max_fp)
        return out.clamp_(0, self.output_max_fp)


class FixedPointDouble4BitExp:
    """Approximate exp on [-16, 0] by rounding to Q4 and splitting into two 4-bit LUTs."""

    def __init__(
        self,
        *,
        input_frac_bits: int,
        effective_frac_bits: int,
        factor_bits: int,
        output_frac_bits: int,
        output_max_fp: int,
        clip_low: float,
        clip_high: float,
        floor_mode: Literal["clamp1", "plus1", "none"],
        device: torch.device,
    ) -> None:
        if factor_bits != 4:
            raise ValueError("double 4-bit exp requires factor_bits=4")
        if clip_high != 0.0 or clip_low < -16.0 or clip_low > 0.0:
            raise ValueError("double 4-bit exp expects a clipped negative interval ending at 0")
        total_bits = factor_bits * 2
        int_bits = total_bits - int(effective_frac_bits)
        if int_bits != 4:
            raise ValueError("double 4-bit exp expects total bits to encode [0,16) as 4 integer bits")

        self.input_frac_bits = int(input_frac_bits)
        self.effective_frac_bits = int(effective_frac_bits)
        self.factor_bits = int(factor_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.output_max_fp = int(output_max_fp)
        self.floor_mode = floor_mode
        self.max_code = int(round((-clip_low) * float(1 << self.effective_frac_bits)))
        if self.max_code <= 0 or self.max_code > (1 << total_bits) - 1:
            raise ValueError("double 4-bit exp clip_low must map to a valid 8-bit code range")
        self.round_shift = self.input_frac_bits - self.effective_frac_bits
        if self.round_shift < 0:
            raise ValueError("effective exp precision must not exceed the input precision")
        self.input_max_fp = self.max_code << self.round_shift
        self.mask = (1 << self.factor_bits) - 1

        high_domain = torch.arange(1 << self.factor_bits, dtype=torch.float64, device=device)
        low_domain = high_domain / float(1 << self.factor_bits)
        self.high_lut_fp = quantize_tensor(torch.exp(-high_domain), self.output_frac_bits).to(torch.int64)
        self.low_lut_fp = quantize_tensor(torch.exp(-low_domain), self.output_frac_bits).to(torch.int64)
        self.device = device

    def eval(self, centered_fp: torch.Tensor) -> torch.Tensor:
        neg_fp = (-centered_fp.to(torch.int64)).clamp_(0, self.input_max_fp)
        if self.round_shift > 0:
            code = round_div_int(neg_fp, 1 << self.round_shift)
        else:
            code = neg_fp
        code = code.clamp(0, self.max_code)

        high = torch.bitwise_right_shift(code, self.factor_bits).to(torch.long)
        low = torch.bitwise_and(code, self.mask).to(torch.long)

        out = trunc_div_pow2_signed(self.high_lut_fp[high] * self.low_lut_fp[low], self.output_frac_bits)
        if self.floor_mode == "clamp1":
            return out.clamp_(1, self.output_max_fp)
        if self.floor_mode == "plus1":
            return (out + 1).clamp_(1, self.output_max_fp)
        return out.clamp_(0, self.output_max_fp)


class FixedPointRoundedLUTExp:
    """Approximate exp on a clipped negative interval by rounding once and using one direct LUT."""

    def __init__(
        self,
        *,
        input_frac_bits: int,
        effective_frac_bits: int,
        output_frac_bits: int,
        output_max_fp: int,
        clip_low: float,
        clip_high: float,
        device: torch.device,
    ) -> None:
        if clip_high != 0.0 or clip_low >= 0.0:
            raise ValueError("rounded LUT exp expects a clipped negative interval ending at 0")

        self.input_frac_bits = int(input_frac_bits)
        self.effective_frac_bits = int(effective_frac_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.output_max_fp = int(output_max_fp)
        self.round_shift = self.input_frac_bits - self.effective_frac_bits
        if self.round_shift < 0:
            raise ValueError("effective exp precision must not exceed the input precision")
        self.max_code = int(round((-clip_low) * float(1 << self.effective_frac_bits)))
        if self.max_code < 1:
            raise ValueError("rounded LUT exp needs at least one code point")
        self.input_max_fp = self.max_code << self.round_shift
        code_domain = torch.arange(self.max_code + 1, dtype=torch.float64, device=device)
        self.exp_lut_fp = quantize_tensor(
            torch.exp(-code_domain / float(1 << self.effective_frac_bits)),
            self.output_frac_bits,
        ).clamp_(1, self.output_max_fp).to(torch.int64)
        self.device = device

    def eval(self, centered_fp: torch.Tensor) -> torch.Tensor:
        neg_fp = (-centered_fp.to(torch.int64)).clamp_(0, self.input_max_fp)
        if self.round_shift > 0:
            code = round_div_int(neg_fp, 1 << self.round_shift)
        else:
            code = neg_fp
        code = code.clamp(0, self.max_code)
        return self.exp_lut_fp[code.to(torch.long)]


class FixedPointPiecewiseInverse:
    def __init__(
        self,
        *,
        base: int,
        input_frac_bits: int,
        output_frac_bits: int,
        coeff_frac_bits: int,
        piece_breakpoints: tuple[float, ...],
        piece_coeffs_fp: tuple[tuple[int, ...], ...],
        device: torch.device,
    ) -> None:
        if base <= 1 or (base & (base - 1)) != 0:
            raise ValueError("piecewise inverse base must be a power of two greater than one")
        self.base = int(base)
        self.base_shift_bits = int(math.log2(self.base))
        self.input_frac_bits = int(input_frac_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.coeff_frac_bits = int(coeff_frac_bits)
        self.breakpoints_real = tuple(float(value) for value in piece_breakpoints)
        self.breakpoints_fp = quantize_tensor(
            torch.tensor(self.breakpoints_real, dtype=torch.float64, device=device),
            self.input_frac_bits,
        ).to(torch.int64)
        self.coeffs_fp = torch.tensor(piece_coeffs_fp, dtype=torch.int64, device=device)
        self.device = device
        self._bucket_cache: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}

    def bucket_constants(self, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row_len = int(row_len)
        cached = self._bucket_cache.get(row_len)
        if cached is not None:
            return cached
        max_value = max(1, row_len * (1 << self.input_frac_bits))
        upper_values: list[int] = []
        shift_bits: list[int] = []
        current = self.base
        shift = self.base_shift_bits
        while current < max_value:
            upper_values.append(current)
            shift_bits.append(shift)
            current *= self.base
            shift += self.base_shift_bits
        upper_values.append(current)
        shift_bits.append(shift)
        max_shift_bits = shift_bits[-1]
        out = (
            torch.tensor(upper_values, dtype=torch.int64, device=self.device),
            torch.tensor(shift_bits, dtype=torch.int64, device=self.device),
            max(0, max_shift_bits - self.input_frac_bits),
        )
        self._bucket_cache[row_len] = out
        return out

    def components(self, denom_fp: torch.Tensor, *, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        safe = denom_fp.to(torch.int64).clamp_min(1)
        bucket_upper_fp, bucket_shift_bits, alpha_frac_bits = self.bucket_constants(row_len)
        bucket_idx = (
            torch.bucketize(safe, bucket_upper_fp[:-1], right=False)
            if bucket_upper_fp.numel() > 1
            else torch.zeros_like(safe, dtype=torch.long)
        )
        upper_shift = bucket_shift_bits[bucket_idx]
        alpha_shift = alpha_frac_bits + self.input_frac_bits - upper_shift
        alpha_fp = torch.bitwise_left_shift(torch.ones_like(safe), alpha_shift)
        mantissa_fp = trunc_div_pow2_signed(safe * alpha_fp, alpha_frac_bits)
        piece_idx = torch.bucketize(mantissa_fp, self.breakpoints_fp.to(mantissa_fp.device), right=False)
        coeffs_fp = self.coeffs_fp[piece_idx]
        inv_mantissa_fp = eval_public_poly_fixed(
            mantissa_fp,
            coeffs_fp=coeffs_fp.to(mantissa_fp.device),
            x_frac_bits=self.input_frac_bits,
            coeff_frac_bits=self.coeff_frac_bits,
            out_frac_bits=self.output_frac_bits,
        ).clamp_min(0)
        return inv_mantissa_fp.to(torch.int64), alpha_fp.to(torch.int64), alpha_frac_bits


class FixedPointAnchorResidualInverse:
    """Approximate 1/x on [1/8, 1) via log-spaced anchors and a shared residual LUT."""

    def __init__(
        self,
        *,
        base: int,
        input_frac_bits: int,
        output_frac_bits: int,
        anchor_count: int,
        residual_lut_bits: int,
        residual_frac_bits: int,
        device: torch.device,
    ) -> None:
        if base <= 1 or (base & (base - 1)) != 0:
            raise ValueError("anchor-residual inverse base must be a power of two greater than one")
        if anchor_count < 2:
            raise ValueError("anchor-residual inverse needs at least two anchors")
        self.base = int(base)
        self.base_shift_bits = int(math.log2(self.base))
        self.input_frac_bits = int(input_frac_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.anchor_count = int(anchor_count)
        self.residual_lut_bits = int(residual_lut_bits)
        self.residual_bin_count = 1 << self.residual_lut_bits
        self.residual_frac_bits = int(residual_frac_bits)
        self.device = device

        boundary_exponents = torch.linspace(
            -float(self.base_shift_bits),
            0.0,
            steps=self.anchor_count + 1,
            dtype=torch.float64,
            device=device,
        )
        self.boundaries_real = torch.pow(2.0, boundary_exponents)
        self.boundaries_fp = quantize_tensor(self.boundaries_real, self.input_frac_bits).to(torch.int64)
        self.anchors_real = torch.sqrt(self.boundaries_real[:-1] * self.boundaries_real[1:])
        self.anchors_fp = quantize_tensor(self.anchors_real, self.input_frac_bits).to(torch.int64)
        self.anchor_inv_fp = quantize_tensor(1.0 / self.anchors_real, self.output_frac_bits).to(torch.int64)

        step_ratio = float((self.boundaries_real[1] / self.boundaries_real[0]).item())
        residual_lo = 1.0 / math.sqrt(step_ratio)
        residual_hi = math.sqrt(step_ratio)
        self.residual_lo_fp = int(round(residual_lo * (1 << self.residual_frac_bits)))
        self.residual_hi_fp = int(round(residual_hi * (1 << self.residual_frac_bits)))
        residual_grid = torch.linspace(
            residual_lo,
            residual_hi,
            steps=self.residual_bin_count + 1,
            dtype=torch.float64,
            device=device,
        )
        residual_midpoints = 0.5 * (residual_grid[:-1] + residual_grid[1:])
        self.residual_breakpoints_fp = quantize_tensor(residual_grid[1:-1], self.residual_frac_bits).to(torch.int64)
        self.residual_inv_lut_fp = quantize_tensor(1.0 / residual_midpoints, self.output_frac_bits).to(torch.int64)
        self._bucket_cache: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
        self._flattened_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def bucket_constants(self, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row_len = int(row_len)
        cached = self._bucket_cache.get(row_len)
        if cached is not None:
            return cached
        max_value = max(1, row_len * (1 << self.input_frac_bits))
        upper_values: list[int] = []
        shift_bits: list[int] = []
        current = self.base
        shift = self.base_shift_bits
        while current < max_value:
            upper_values.append(current)
            shift_bits.append(shift)
            current *= self.base
            shift += self.base_shift_bits
        upper_values.append(current)
        shift_bits.append(shift)
        max_shift_bits = shift_bits[-1]
        out = (
            torch.tensor(upper_values, dtype=torch.int64, device=self.device),
            torch.tensor(shift_bits, dtype=torch.int64, device=self.device),
            max(0, max_shift_bits - self.input_frac_bits),
        )
        self._bucket_cache[row_len] = out
        return out

    def components(self, denom_fp: torch.Tensor, *, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        safe = denom_fp.to(torch.int64).clamp_min(1)
        bucket_upper_fp, bucket_shift_bits, alpha_frac_bits = self.bucket_constants(row_len)
        bucket_idx = (
            torch.bucketize(safe, bucket_upper_fp[:-1], right=False)
            if bucket_upper_fp.numel() > 1
            else torch.zeros_like(safe, dtype=torch.long)
        )
        upper_shift = bucket_shift_bits[bucket_idx]
        alpha_shift = alpha_frac_bits + self.input_frac_bits - upper_shift
        alpha_fp = torch.bitwise_left_shift(torch.ones_like(safe), alpha_shift)
        mantissa_fp = trunc_div_pow2_signed(safe * alpha_fp, alpha_frac_bits)

        anchor_idx = torch.bucketize(mantissa_fp, self.boundaries_fp[1:-1], right=False)
        anchor_fp = self.anchors_fp[anchor_idx]
        anchor_inv_fp = self.anchor_inv_fp[anchor_idx]

        ratio_fp = round_div_int(torch.bitwise_left_shift(mantissa_fp, self.residual_frac_bits), anchor_fp)
        ratio_fp = ratio_fp.clamp(self.residual_lo_fp, self.residual_hi_fp)
        residual_idx = torch.bucketize(ratio_fp, self.residual_breakpoints_fp, right=False)
        residual_inv_fp = self.residual_inv_lut_fp[residual_idx]

        inv_mantissa_fp = trunc_div_pow2_signed(anchor_inv_fp * residual_inv_fp, self.output_frac_bits).clamp_min(0)
        return inv_mantissa_fp.to(torch.int64), alpha_fp.to(torch.int64), alpha_frac_bits

    def flattened_piecewise_constant(self) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._flattened_cache
        if cached is not None:
            return cached

        mantissa_lo_fp = int(self.boundaries_fp[0].item())
        mantissa_hi_fp = (1 << self.input_frac_bits) - 1
        mantissa_fp = torch.arange(mantissa_lo_fp, mantissa_hi_fp + 1, dtype=torch.int64, device=self.device)

        anchor_idx = torch.bucketize(mantissa_fp, self.boundaries_fp[1:-1], right=False)
        anchor_fp = self.anchors_fp[anchor_idx]
        anchor_inv_fp = self.anchor_inv_fp[anchor_idx]

        ratio_fp = round_div_int(torch.bitwise_left_shift(mantissa_fp, self.residual_frac_bits), anchor_fp)
        ratio_fp = ratio_fp.clamp(self.residual_lo_fp, self.residual_hi_fp)
        residual_idx = torch.bucketize(ratio_fp, self.residual_breakpoints_fp, right=False)
        residual_inv_fp = self.residual_inv_lut_fp[residual_idx]
        inv_values_fp = trunc_div_pow2_signed(anchor_inv_fp * residual_inv_fp, self.output_frac_bits).clamp_min(0)

        if inv_values_fp.numel() == 0:
            out = (
                torch.empty(0, dtype=torch.int64, device=self.device),
                torch.empty(0, dtype=torch.int64, device=self.device),
            )
            self._flattened_cache = out
            return out

        change_mask = inv_values_fp[1:] != inv_values_fp[:-1]
        breakpoints_fp = mantissa_fp[1:][change_mask]
        piece_values_fp = torch.cat([inv_values_fp[:1], inv_values_fp[1:][change_mask]], dim=0)
        out = (breakpoints_fp.to(torch.int64), piece_values_fp.to(torch.int64))
        self._flattened_cache = out
        return out


class FixedPointNormalizedMantissaLUTInverse:
    """Approximate 1/x by base-8 normalization followed by a direct LUT on mantissa in [1/8, 1)."""

    def __init__(
        self,
        *,
        base: int,
        input_frac_bits: int,
        output_frac_bits: int,
        lut_bits: int,
        device: torch.device,
    ) -> None:
        if base <= 1 or (base & (base - 1)) != 0:
            raise ValueError("normalized-mantissa inverse base must be a power of two greater than one")
        if lut_bits < 1:
            raise ValueError("normalized-mantissa inverse needs at least one LUT bit")
        self.base = int(base)
        self.base_shift_bits = int(math.log2(self.base))
        self.input_frac_bits = int(input_frac_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.lut_bits = int(lut_bits)
        self.bin_count = 1 << self.lut_bits
        self.device = device

        self.mantissa_lo = 1.0 / float(self.base)
        self.mantissa_hi = 1.0
        grid = torch.linspace(
            self.mantissa_lo,
            self.mantissa_hi,
            steps=self.bin_count + 1,
            dtype=torch.float64,
            device=device,
        )
        midpoints = 0.5 * (grid[:-1] + grid[1:])
        self.breakpoints_fp = quantize_tensor(grid[1:-1], self.input_frac_bits).to(torch.int64)
        self.inv_lut_fp = quantize_tensor(1.0 / midpoints, self.output_frac_bits).to(torch.int64)
        self._bucket_cache: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}

    def bucket_constants(self, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row_len = int(row_len)
        cached = self._bucket_cache.get(row_len)
        if cached is not None:
            return cached
        max_value = max(1, row_len * (1 << self.input_frac_bits))
        upper_values: list[int] = []
        shift_bits: list[int] = []
        current = self.base
        shift = self.base_shift_bits
        while current < max_value:
            upper_values.append(current)
            shift_bits.append(shift)
            current *= self.base
            shift += self.base_shift_bits
        upper_values.append(current)
        shift_bits.append(shift)
        max_shift_bits = shift_bits[-1]
        out = (
            torch.tensor(upper_values, dtype=torch.int64, device=self.device),
            torch.tensor(shift_bits, dtype=torch.int64, device=self.device),
            max(0, max_shift_bits - self.input_frac_bits),
        )
        self._bucket_cache[row_len] = out
        return out

    def components(self, denom_fp: torch.Tensor, *, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        safe = denom_fp.to(torch.int64).clamp_min(1)
        bucket_upper_fp, bucket_shift_bits, alpha_frac_bits = self.bucket_constants(row_len)
        bucket_idx = (
            torch.bucketize(safe, bucket_upper_fp[:-1], right=False)
            if bucket_upper_fp.numel() > 1
            else torch.zeros_like(safe, dtype=torch.long)
        )
        upper_shift = bucket_shift_bits[bucket_idx]
        alpha_shift = alpha_frac_bits + self.input_frac_bits - upper_shift
        alpha_fp = torch.bitwise_left_shift(torch.ones_like(safe), alpha_shift)
        mantissa_fp = trunc_div_pow2_signed(safe * alpha_fp, alpha_frac_bits)
        mantissa_fp = mantissa_fp.clamp(
            int(round(self.mantissa_lo * (1 << self.input_frac_bits))),
            (1 << self.input_frac_bits) - 1,
        )
        lut_idx = torch.bucketize(mantissa_fp, self.breakpoints_fp, right=False)
        inv_mantissa_fp = self.inv_lut_fp[lut_idx].clamp_min(0)
        return inv_mantissa_fp.to(torch.int64), alpha_fp.to(torch.int64), alpha_frac_bits


class FixedPointTopBitsMantissaLUTInverse:
    """Approximate 1/x by base-8 normalization and a LUT indexed by the top bits of mantissa."""

    def __init__(
        self,
        *,
        base: int,
        input_frac_bits: int,
        output_frac_bits: int,
        lut_bits: int,
        device: torch.device,
    ) -> None:
        if base <= 1 or (base & (base - 1)) != 0:
            raise ValueError("top-bits mantissa inverse base must be a power of two greater than one")
        if lut_bits < 4:
            raise ValueError("top-bits mantissa inverse expects at least 4 code bits")
        if lut_bits > input_frac_bits:
            raise ValueError("top-bits mantissa inverse code width must not exceed mantissa precision")
        self.base = int(base)
        self.base_shift_bits = int(math.log2(self.base))
        self.input_frac_bits = int(input_frac_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.lut_bits = int(lut_bits)
        self.shift_bits = self.input_frac_bits - self.lut_bits
        self.offset = 1 << (self.lut_bits - self.base_shift_bits)
        self.bin_count = (1 << self.lut_bits) - self.offset
        self.device = device

        code = torch.arange(self.bin_count, dtype=torch.float64, device=device)
        raw = code + float(self.offset)
        lo_fp = raw * float(1 << self.shift_bits)
        hi_fp = torch.minimum(
            lo_fp + float(1 << self.shift_bits),
            torch.full_like(lo_fp, float(1 << self.input_frac_bits)),
        )
        mid_fp = 0.5 * (lo_fp + hi_fp - 1.0)
        mid = mid_fp / float(1 << self.input_frac_bits)
        self.inv_lut_fp = quantize_tensor(1.0 / mid, self.output_frac_bits).clamp_min(0).to(torch.int64)
        self._bucket_cache: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}

    def bucket_constants(self, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row_len = int(row_len)
        cached = self._bucket_cache.get(row_len)
        if cached is not None:
            return cached
        max_value = max(1, row_len * (1 << self.input_frac_bits))
        upper_values: list[int] = []
        shift_bits: list[int] = []
        current = self.base
        shift = self.base_shift_bits
        while current < max_value:
            upper_values.append(current)
            shift_bits.append(shift)
            current *= self.base
            shift += self.base_shift_bits
        upper_values.append(current)
        shift_bits.append(shift)
        max_shift_bits = shift_bits[-1]
        out = (
            torch.tensor(upper_values, dtype=torch.int64, device=self.device),
            torch.tensor(shift_bits, dtype=torch.int64, device=self.device),
            max(0, max_shift_bits - self.input_frac_bits),
        )
        self._bucket_cache[row_len] = out
        return out

    def components(self, denom_fp: torch.Tensor, *, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        safe = denom_fp.to(torch.int64).clamp_min(1)
        bucket_upper_fp, bucket_shift_bits, alpha_frac_bits = self.bucket_constants(row_len)
        bucket_idx = (
            torch.bucketize(safe, bucket_upper_fp[:-1], right=False)
            if bucket_upper_fp.numel() > 1
            else torch.zeros_like(safe, dtype=torch.long)
        )
        upper_shift = bucket_shift_bits[bucket_idx]
        alpha_shift = alpha_frac_bits + self.input_frac_bits - upper_shift
        alpha_fp = torch.bitwise_left_shift(torch.ones_like(safe), alpha_shift)
        mantissa_fp = trunc_div_pow2_signed(safe * alpha_fp, alpha_frac_bits)
        raw_code = torch.bitwise_right_shift(mantissa_fp.clamp_min(1), self.shift_bits)
        lut_idx = (raw_code - self.offset).clamp(0, self.bin_count - 1)
        inv_mantissa_fp = self.inv_lut_fp[lut_idx.to(torch.long)].clamp_min(0)
        return inv_mantissa_fp.to(torch.int64), alpha_fp.to(torch.int64), alpha_frac_bits


class FixedPointGlobalAffineInverse:
    """Approximate 1/x by radix normalization and one global affine mantissa seed."""

    def __init__(
        self,
        *,
        base: int,
        input_frac_bits: int,
        output_frac_bits: int,
        device: torch.device,
    ) -> None:
        if base <= 1 or (base & (base - 1)) != 0:
            raise ValueError("global affine inverse base must be a power of two greater than one")
        self.base = int(base)
        self.base_shift_bits = int(math.log2(self.base))
        self.input_frac_bits = int(input_frac_bits)
        self.output_frac_bits = int(output_frac_bits)
        self.device = device

        a = 1.0 / float(self.base)
        denom = 1.0 + 6.0 * a + a * a
        intercept = 8.0 * (1.0 + a) / denom
        slope = -8.0 / denom
        self.intercept_fp = int(round(intercept * float(1 << self.output_frac_bits)))
        self.slope_fp = int(round(slope * float(1 << self.output_frac_bits)))
        self._bucket_cache: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}

    def bucket_constants(self, row_len: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        row_len = int(row_len)
        cached = self._bucket_cache.get(row_len)
        if cached is not None:
            return cached
        max_value = max(1, row_len * (1 << self.input_frac_bits))
        upper_values: list[int] = []
        shift_bits: list[int] = []
        current = self.base
        shift = self.base_shift_bits
        while current < max_value:
            upper_values.append(current)
            shift_bits.append(shift)
            current *= self.base
            shift += self.base_shift_bits
        upper_values.append(current)
        shift_bits.append(shift)
        max_shift_bits = shift_bits[-1]
        out = (
            torch.tensor(upper_values, dtype=torch.int64, device=self.device),
            torch.tensor(shift_bits, dtype=torch.int64, device=self.device),
            max(0, max_shift_bits - self.input_frac_bits),
        )
        self._bucket_cache[row_len] = out
        return out

    def components(self, denom_fp: torch.Tensor, *, row_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        safe = denom_fp.to(torch.int64).clamp_min(1)
        bucket_upper_fp, bucket_shift_bits, alpha_frac_bits = self.bucket_constants(row_len)
        bucket_idx = (
            torch.bucketize(safe, bucket_upper_fp[:-1], right=False)
            if bucket_upper_fp.numel() > 1
            else torch.zeros_like(safe, dtype=torch.long)
        )
        upper_shift = bucket_shift_bits[bucket_idx]
        alpha_shift = alpha_frac_bits + self.input_frac_bits - upper_shift
        alpha_fp = torch.bitwise_left_shift(torch.ones_like(safe), alpha_shift)
        intercept_fp = torch.full_like(safe, self.intercept_fp)
        slope_fp = torch.full_like(safe, self.slope_fp)
        return intercept_fp.to(torch.int64), slope_fp.to(torch.int64), alpha_fp.to(torch.int64), alpha_frac_bits


class RadixSoftmaxProtocol:
    """Plaintext realization of the radix-refined softmax, with encoded and decoded paths."""

    def __init__(self, config: RadixSoftmaxProtocolConfig, device: torch.device | str = "cpu") -> None:
        self.config = config
        self.device = torch.device(device)
        self.thresholds = torch.tensor(config.thresholds, dtype=torch.float64, device=self.device)
        self.thresholds_fp = quantize_tensor(self.thresholds, config.input_frac_bits)
        self.bucket_width_fp = int(round(config.bucket_width * (1 << config.input_frac_bits)))
        self.clip_low_fp = int(round(config.clip_low * (1 << config.input_frac_bits)))
        self.clip_high_fp = int(round(config.clip_high * (1 << config.input_frac_bits)))
        self.exp_output_max_fp = 1 << config.exp_frac_bits
        self.exp_poly = None
        self.exp_lut_values_fp = None
        self.exp_triple_lut = None
        self.exp_double_lut = None
        self.exp_rounded_lut = None
        self.inv_piecewise = None
        self.inv_anchor_residual = None
        self.inv_mantissa_lut = None
        self.inv_topbits_lut = None
        self.inv_global_affine = None
        self.inv_lut_lo_fp = None
        self.inv_lut_hi_fp = None
        self.inv_lut_values_fp = None
        self.pow2_bounds = None

        if config.exp_impl == "lut":
            exp_domain_fp = torch.arange(self.clip_low_fp, self.clip_high_fp + 1, dtype=torch.int64, device=self.device)
            exp_domain = dequantize_tensor(exp_domain_fp, config.input_frac_bits).to(torch.float64)
            self.exp_lut_values_fp = quantize_tensor(torch.exp(exp_domain), config.exp_frac_bits).clamp_min(0)
        elif config.exp_impl == "piecewise_poly":
            solution_path = Path(config.poly_solution_path) if config.poly_solution_path is not None else DEFAULT_EXP_POLY_SOLUTION
            self.exp_poly = FixedPointPiecewiseExp.from_search_result(
                solution_path,
                config.poly_solution_key,
                input_frac_bits=config.input_frac_bits,
                coeff_frac_bits=config.poly_coeff_frac_bits,
                local_frac_bits=config.poly_local_frac_bits,
                eval_basis=config.poly_eval_basis,
                source_output_frac_bits=config.exp_poly_output_frac_bits,
                output_frac_bits=config.exp_frac_bits,
                output_max_fp=self.exp_output_max_fp,
                device=self.device,
            )
        elif config.exp_impl == "triple_4bit_lut":
            self.exp_triple_lut = FixedPointTriple4BitExp(
                input_frac_bits=config.input_frac_bits,
                effective_frac_bits=config.exp_lut_effective_frac_bits,
                factor_bits=config.exp_lut_factor_bits,
                output_frac_bits=config.exp_frac_bits,
                output_max_fp=self.exp_output_max_fp,
                clip_low=config.clip_low,
                clip_high=config.clip_high,
                floor_mode=config.exp_lut_floor_mode,
                device=self.device,
            )
        elif config.exp_impl == "double_4bit_lut":
            self.exp_double_lut = FixedPointDouble4BitExp(
                input_frac_bits=config.input_frac_bits,
                effective_frac_bits=config.exp_lut_effective_frac_bits,
                factor_bits=config.exp_lut_factor_bits,
                output_frac_bits=config.exp_frac_bits,
                output_max_fp=self.exp_output_max_fp,
                clip_low=config.clip_low,
                clip_high=config.clip_high,
                floor_mode=config.exp_lut_floor_mode,
                device=self.device,
            )
        elif config.exp_impl == "rounded_lut":
            self.exp_rounded_lut = FixedPointRoundedLUTExp(
                input_frac_bits=config.input_frac_bits,
                effective_frac_bits=config.exp_lut_effective_frac_bits,
                output_frac_bits=config.exp_frac_bits,
                output_max_fp=self.exp_output_max_fp,
                clip_low=config.clip_low,
                clip_high=config.clip_high,
                device=self.device,
            )
        else:
            raise ValueError(f"unsupported exp_impl {config.exp_impl!r}")
        if config.inv_impl == "frexp_lut":
            self.inv_lut_lo_fp = 1 << (config.inv_frac_bits - 1)
            self.inv_lut_hi_fp = (1 << config.inv_frac_bits) - 1
            inv_domain_fp = torch.arange(self.inv_lut_lo_fp, self.inv_lut_hi_fp + 1, dtype=torch.int64, device=self.device)
            inv_domain = dequantize_tensor(inv_domain_fp, config.inv_frac_bits).to(torch.float64)
            self.inv_lut_values_fp = quantize_tensor(1.0 / inv_domain, config.inv_frac_bits).clamp_min(0)
            self.pow2_bounds = torch.bitwise_left_shift(
                torch.ones(62, dtype=torch.int64, device=self.device),
                torch.arange(1, 63, dtype=torch.int64, device=self.device),
            )
        elif config.inv_impl == "piecewise_base8_quad":
            self.inv_piecewise = FixedPointPiecewiseInverse(
                base=config.inv_base,
                input_frac_bits=config.exp_frac_bits,
                output_frac_bits=config.inv_frac_bits,
                coeff_frac_bits=config.inv_coeff_frac_bits,
                piece_breakpoints=config.inv_piece_breakpoints,
                piece_coeffs_fp=config.inv_piece_coeffs_fp,
                device=self.device,
            )
        elif config.inv_impl == "anchor_residual_lut":
            self.inv_anchor_residual = FixedPointAnchorResidualInverse(
                base=config.inv_base,
                input_frac_bits=config.exp_frac_bits,
                output_frac_bits=config.inv_frac_bits,
                anchor_count=config.inv_anchor_count,
                residual_lut_bits=config.inv_residual_lut_bits,
                residual_frac_bits=config.inv_residual_frac_bits,
                device=self.device,
            )
        elif config.inv_impl == "normalized_mantissa_lut":
            self.inv_mantissa_lut = FixedPointNormalizedMantissaLUTInverse(
                base=config.inv_base,
                input_frac_bits=config.exp_frac_bits,
                output_frac_bits=config.inv_frac_bits,
                lut_bits=config.inv_direct_lut_bits,
                device=self.device,
            )
        elif config.inv_impl == "mantissa_topbits_lut":
            self.inv_topbits_lut = FixedPointTopBitsMantissaLUTInverse(
                base=config.inv_base,
                input_frac_bits=config.exp_frac_bits,
                output_frac_bits=config.inv_frac_bits,
                lut_bits=config.inv_direct_lut_bits,
                device=self.device,
            )
        elif config.inv_impl == "mantissa_global_affine":
            self.inv_global_affine = FixedPointGlobalAffineInverse(
                base=config.inv_base,
                input_frac_bits=config.exp_frac_bits,
                output_frac_bits=config.inv_frac_bits,
                device=self.device,
            )
        else:
            raise ValueError(f"unsupported inv_impl {config.inv_impl!r}")

    def _flatten_rows(self, rows: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...] | None]:
        if rows.dim() == 2:
            return rows.to(device=self.device), None
        if rows.dim() == 3:
            flat = rows.reshape(-1, rows.shape[-1]).to(device=self.device)
            return flat, tuple(rows.shape[:-1])
        raise ValueError("rows must have shape [num_rows, row_len] or [batch, heads, row_len]")

    def _restore_rows(self, rows: torch.Tensor, prefix_shape: tuple[int, ...] | None) -> torch.Tensor:
        if prefix_shape is None:
            return rows
        return rows.reshape(*prefix_shape, rows.shape[-1])

    def pi_cmp_public_plain(self, rows: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
        return rows.unsqueeze(-1) > thresholds.view(1, 1, -1)

    def pi_or_plain(self, bits: torch.Tensor) -> torch.Tensor:
        if bits.dtype == torch.bool:
            return bits.any(dim=1)
        return bits.sum(dim=1) > 0

    def pi_refine_shift_float_plain(self, rows: torch.Tensor) -> torch.Tensor:
        threshold_hits = self.pi_cmp_public_plain(rows, self.thresholds)
        bucket_bits = self.pi_or_plain(threshold_hits)
        shift = bucket_bits.to(torch.float64).sum(dim=-1) * self.config.bucket_width
        has_positive = self.pi_or_plain(rows > 0.0)
        return torch.where(has_positive, shift, torch.zeros_like(shift))

    def pi_refine_shift_fixed_plain(self, rows_fp: torch.Tensor) -> torch.Tensor:
        threshold_hits = self.pi_cmp_public_plain(rows_fp, self.thresholds_fp)
        bucket_bits = self.pi_or_plain(threshold_hits)
        shift_fp = bucket_bits.to(torch.int64).sum(dim=-1) * self.bucket_width_fp
        has_positive = self.pi_or_plain(rows_fp > 0)
        return torch.where(has_positive, shift_fp, torch.zeros_like(shift_fp))

    def pi_clip_public_float_plain(self, rows: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        return (rows - shift.unsqueeze(-1)).clamp(self.config.clip_low, self.config.clip_high)

    def pi_clip_public_fixed_plain(self, rows_fp: torch.Tensor, shift_fp: torch.Tensor) -> torch.Tensor:
        centered_fp = rows_fp - shift_fp.unsqueeze(-1)
        return centered_fp.clamp(self.clip_low_fp, self.clip_high_fp)

    def pi_exp_fixed_plain(self, centered_fp: torch.Tensor) -> torch.Tensor:
        if self.config.exp_impl == "lut":
            assert self.exp_lut_values_fp is not None
            idx = (centered_fp - self.clip_low_fp).clamp(0, self.exp_lut_values_fp.numel() - 1).to(torch.long)
            return self.exp_lut_values_fp[idx]
        if self.config.exp_impl == "triple_4bit_lut":
            assert self.exp_triple_lut is not None
            return self.exp_triple_lut.eval(centered_fp)
        if self.config.exp_impl == "double_4bit_lut":
            assert self.exp_double_lut is not None
            return self.exp_double_lut.eval(centered_fp)
        if self.config.exp_impl == "rounded_lut":
            assert self.exp_rounded_lut is not None
            return self.exp_rounded_lut.eval(centered_fp)
        assert self.exp_poly is not None
        return self.exp_poly.eval(centered_fp)

    def pi_inv_frexp_fixed_plain(self, denom_fp: torch.Tensor) -> torch.Tensor:
        assert self.pow2_bounds is not None
        assert self.inv_lut_values_fp is not None
        assert self.inv_lut_lo_fp is not None
        assert self.inv_lut_hi_fp is not None
        safe = denom_fp.clamp_min(1).to(torch.int64)
        msb = torch.bucketize(safe, self.pow2_bounds, right=True)
        mantissa_shift = msb + 1
        mantissa_div = torch.bitwise_left_shift(torch.ones_like(safe), mantissa_shift)
        mantissa_fp = round_div_int(torch.bitwise_left_shift(safe, self.config.inv_frac_bits), mantissa_div)
        mantissa_fp = mantissa_fp.clamp(self.inv_lut_lo_fp, self.inv_lut_hi_fp)
        inv_mantissa_fp = self.inv_lut_values_fp[(mantissa_fp - self.inv_lut_lo_fp).to(torch.long)]
        exponent = msb - self.config.exp_frac_bits + 1
        inv_fp = torch.empty_like(inv_mantissa_fp)
        nonneg_mask = exponent >= 0
        if nonneg_mask.any():
            div = torch.bitwise_left_shift(torch.ones_like(exponent[nonneg_mask], dtype=torch.int64), exponent[nonneg_mask])
            inv_fp[nonneg_mask] = round_div_int(inv_mantissa_fp[nonneg_mask], div)
        if (~nonneg_mask).any():
            inv_fp[~nonneg_mask] = torch.bitwise_left_shift(inv_mantissa_fp[~nonneg_mask], -exponent[~nonneg_mask])
        return inv_fp

    def pi_inv_piecewise_components_fixed_plain(
        self,
        denom_fp: torch.Tensor,
        *,
        row_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        assert self.inv_piecewise is not None
        return self.inv_piecewise.components(denom_fp, row_len=row_len)

    def pi_inv_anchor_residual_components_fixed_plain(
        self,
        denom_fp: torch.Tensor,
        *,
        row_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        assert self.inv_anchor_residual is not None
        return self.inv_anchor_residual.components(denom_fp, row_len=row_len)

    def pi_inv_mantissa_lut_components_fixed_plain(
        self,
        denom_fp: torch.Tensor,
        *,
        row_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        assert self.inv_mantissa_lut is not None
        return self.inv_mantissa_lut.components(denom_fp, row_len=row_len)

    def pi_inv_topbits_lut_components_fixed_plain(
        self,
        denom_fp: torch.Tensor,
        *,
        row_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        assert self.inv_topbits_lut is not None
        return self.inv_topbits_lut.components(denom_fp, row_len=row_len)

    def pi_inv_global_affine_components_fixed_plain(
        self,
        denom_fp: torch.Tensor,
        *,
        row_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        assert self.inv_global_affine is not None
        return self.inv_global_affine.components(denom_fp, row_len=row_len)

    def _normalized_mantissa_from_inverse_components(
        self,
        denom_fp: torch.Tensor,
        alpha_fp: torch.Tensor,
        alpha_frac_bits: int,
    ) -> torch.Tensor:
        mantissa_raw = denom_fp.to(torch.int64) * alpha_fp.to(torch.int64)
        if alpha_frac_bits > 0:
            return trunc_div_pow2_signed(mantissa_raw, alpha_frac_bits)
        return mantissa_raw.to(torch.int64)

    def _affine_inverse_mantissa_from_components(
        self,
        denom_fp: torch.Tensor,
        intercept_fp: torch.Tensor,
        slope_fp: torch.Tensor,
        alpha_fp: torch.Tensor,
        alpha_frac_bits: int,
    ) -> torch.Tensor:
        mantissa_fp = self._normalized_mantissa_from_inverse_components(
            denom_fp,
            alpha_fp,
            alpha_frac_bits,
        ).clamp_min(1)
        linear_term_fp = trunc_div_pow2_signed(
            mantissa_fp * slope_fp.to(torch.int64),
            int(self.config.exp_frac_bits),
        )
        return (intercept_fp.to(torch.int64) + linear_term_fp).clamp_min(0)

    def _newton_refine_inverse_components_fixed_plain(
        self,
        denom_fp: torch.Tensor,
        inv_mantissa_fp: torch.Tensor,
        alpha_fp: torch.Tensor,
        alpha_frac_bits: int,
    ) -> torch.Tensor:
        steps = int(self.config.inv_newton_steps)
        if steps <= 0:
            return inv_mantissa_fp.to(torch.int64)
        mantissa_fp = self._normalized_mantissa_from_inverse_components(
            denom_fp,
            alpha_fp,
            alpha_frac_bits,
        ).clamp_min(1)
        inv_fp = inv_mantissa_fp.to(torch.int64)
        two_fp = 2 << int(self.config.inv_frac_bits)
        for _ in range(steps):
            product_fp = trunc_div_pow2_signed(
                mantissa_fp * inv_fp,
                int(self.config.exp_frac_bits),
            )
            correction_fp = two_fp - product_fp
            inv_fp = trunc_div_pow2_signed(
                inv_fp * correction_fp,
                int(self.config.inv_frac_bits),
            ).clamp_min(0)
        return inv_fp

    def _fused_probs_from_inverse_components(
        self,
        exp_fp: torch.Tensor,
        inv_mantissa_fp: torch.Tensor,
        alpha_fp: torch.Tensor,
        alpha_frac_bits: int,
    ) -> torch.Tensor:
        raw = exp_fp * inv_mantissa_fp.unsqueeze(-1) * alpha_fp.unsqueeze(-1)
        shift = (
            self.config.exp_frac_bits
            + self.config.inv_frac_bits
            + int(alpha_frac_bits)
            - self.config.output_frac_bits
        )
        return trunc_div_pow2_signed(raw, shift)

    def row_softmax_float(self, rows: torch.Tensor) -> torch.Tensor:
        flat_rows, prefix_shape = self._flatten_rows(rows.to(torch.float64))
        shift = self.pi_refine_shift_float_plain(flat_rows)
        centered = self.pi_clip_public_float_plain(flat_rows, shift)
        exp_vals = torch.exp(centered)
        denom = exp_vals.sum(dim=-1).unsqueeze(-1)
        zero_mask = denom.squeeze(-1) == 0
        safe = denom.squeeze(-1).clamp_min(torch.finfo(torch.float64).tiny)
        mantissa, exponent = torch.frexp(safe)
        probs = exp_vals * torch.ldexp(1.0 / mantissa, -exponent).unsqueeze(-1)
        if zero_mask.any():
            probs = probs.clone()
            probs[zero_mask] = 1.0 / float(flat_rows.shape[-1])
        return self._restore_rows(probs.to(torch.float32), prefix_shape)

    def row_softmax_encoded(self, rows_fp: torch.Tensor) -> torch.Tensor:
        flat_rows_fp, prefix_shape = self._flatten_rows(rows_fp.to(torch.int64))
        shift_fp = self.pi_refine_shift_fixed_plain(flat_rows_fp)
        raw_centered_fp = flat_rows_fp - shift_fp.unsqueeze(-1)
        if self.config.exp_input_mode == "explicit_clip":
            centered_fp = raw_centered_fp.clamp(self.clip_low_fp, self.clip_high_fp)
        elif self.config.exp_input_mode == "code_saturate":
            centered_fp = raw_centered_fp
        else:
            raise ValueError(f"unsupported exp_input_mode {self.config.exp_input_mode!r}")
        exp_fp = self.pi_exp_fixed_plain(centered_fp)
        denom_fp = exp_fp.sum(dim=-1)
        if self.config.inv_impl == "frexp_lut":
            inv_fp = self.pi_inv_frexp_fixed_plain(denom_fp)
            prod = exp_fp * inv_fp.unsqueeze(-1)
            shift = self.config.exp_frac_bits + self.config.inv_frac_bits - self.config.output_frac_bits
            probs_fp = trunc_div_pow2_signed(prod, shift)
        elif self.config.inv_impl == "piecewise_base8_quad":
            inv_mantissa_fp, alpha_fp, alpha_frac_bits = self.pi_inv_piecewise_components_fixed_plain(
                denom_fp,
                row_len=flat_rows_fp.shape[-1],
            )
            probs_fp = self._fused_probs_from_inverse_components(exp_fp, inv_mantissa_fp, alpha_fp, alpha_frac_bits)
        elif self.config.inv_impl == "anchor_residual_lut":
            inv_mantissa_fp, alpha_fp, alpha_frac_bits = self.pi_inv_anchor_residual_components_fixed_plain(
                denom_fp,
                row_len=flat_rows_fp.shape[-1],
            )
            inv_mantissa_fp = self._newton_refine_inverse_components_fixed_plain(
                denom_fp,
                inv_mantissa_fp,
                alpha_fp,
                alpha_frac_bits,
            )
            probs_fp = self._fused_probs_from_inverse_components(exp_fp, inv_mantissa_fp, alpha_fp, alpha_frac_bits)
        elif self.config.inv_impl == "mantissa_topbits_lut":
            inv_mantissa_fp, alpha_fp, alpha_frac_bits = self.pi_inv_topbits_lut_components_fixed_plain(
                denom_fp,
                row_len=flat_rows_fp.shape[-1],
            )
            inv_mantissa_fp = self._newton_refine_inverse_components_fixed_plain(
                denom_fp,
                inv_mantissa_fp,
                alpha_fp,
                alpha_frac_bits,
            )
            probs_fp = self._fused_probs_from_inverse_components(exp_fp, inv_mantissa_fp, alpha_fp, alpha_frac_bits)
        elif self.config.inv_impl == "mantissa_global_affine":
            intercept_fp, slope_fp, alpha_fp, alpha_frac_bits = self.pi_inv_global_affine_components_fixed_plain(
                denom_fp,
                row_len=flat_rows_fp.shape[-1],
            )
            inv_mantissa_fp = self._affine_inverse_mantissa_from_components(
                denom_fp,
                intercept_fp,
                slope_fp,
                alpha_fp,
                alpha_frac_bits,
            )
            inv_mantissa_fp = self._newton_refine_inverse_components_fixed_plain(
                denom_fp,
                inv_mantissa_fp,
                alpha_fp,
                alpha_frac_bits,
            )
            probs_fp = self._fused_probs_from_inverse_components(exp_fp, inv_mantissa_fp, alpha_fp, alpha_frac_bits)
        else:
            inv_mantissa_fp, alpha_fp, alpha_frac_bits = self.pi_inv_mantissa_lut_components_fixed_plain(
                denom_fp,
                row_len=flat_rows_fp.shape[-1],
            )
            probs_fp = self._fused_probs_from_inverse_components(exp_fp, inv_mantissa_fp, alpha_fp, alpha_frac_bits)
        return self._restore_rows(probs_fp.to(torch.int64), prefix_shape)

    def row_softmax_fixed(self, rows: torch.Tensor) -> torch.Tensor:
        rows_fp = quantize_tensor(rows.to(torch.float64), self.config.input_frac_bits)
        return dequantize_tensor(self.row_softmax_encoded(rows_fp), self.config.output_frac_bits)


class FixedPointRadixSoftmaxApproximation:
    def __init__(self, config: RadixSoftmaxProtocolConfig | None = None, *, device: torch.device | str = "cpu") -> None:
        self.config = config if config is not None else DEFAULT_RADIX_SOFTMAX_PROTOCOL_CONFIG
        self.protocol = RadixSoftmaxProtocol(self.config, device=device)
        self.frac_bits = self.config.output_frac_bits

    def row_softmax(
        self,
        rows_fp: torch.Tensor,
        *,
        layer_idx: int | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer_idx, valid_mask
        return self.protocol.row_softmax_encoded(rows_fp)
