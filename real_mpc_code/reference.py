from __future__ import annotations

import json
from pathlib import Path

import torch

from .runtime import ars_shift, wrap_signed


def load_selected_gelu_config(path: Path) -> dict:
    payload = json.loads(Path(path).read_text())
    if "0.001" in payload:
        return payload["0.001"]
    if "default" in payload:
        default = payload["default"]
        if isinstance(default, dict) and "0.001" in default:
            return default["0.001"]
        return default
    raise KeyError(f"unable to locate selected GELU config in {path}")


def load_selected_layernorm_config(path: Path) -> dict:
    return json.loads(Path(path).read_text())["0.001"]


def eval_quantized_centered_quadratic_gelu(
    x_fp: torch.Tensor,
    *,
    gelu_config: dict,
    total_bits: int,
) -> torch.Tensor:
    quantized_frac_bits = int(gelu_config["quantized_frac_bits"])
    trunc_bits = int(gelu_config["trunc_bits"])
    compare_ring_bits = int(gelu_config["compare_ring_bits"])
    breakpoints_code = torch.tensor(gelu_config["breakpoints_code"], dtype=torch.int64, device=x_fp.device)
    centers_code = torch.tensor([int(seg["center_code"]) for seg in gelu_config["segments"]], dtype=torch.int64, device=x_fp.device)
    coeffs_q12 = torch.tensor([seg["coefficients_q12"] for seg in gelu_config["segments"]], dtype=torch.int64, device=x_fp.device)

    q_fp = wrap_signed(ars_shift(x_fp.to(torch.int64), trunc_bits), total_bits, device=x_fp.device)
    q_code = wrap_signed(q_fp, compare_ring_bits, device=x_fp.device)
    flat_code = q_code.reshape(-1)
    piece_idx = torch.bucketize(flat_code, breakpoints_code, right=True)
    centers = centers_code[piece_idx]
    coeffs = coeffs_q12[piece_idx]
    centered = flat_code - centers
    out = coeffs[:, 0] * centered * centered + coeffs[:, 1] * centered + coeffs[:, 2]
    return wrap_signed(out.reshape_as(x_fp), total_bits, device=x_fp.device)


def _eval_selected_norm_parts(
    x_fp: torch.Tensor,
    *,
    layernorm_config: dict,
    total_bits: int,
    center: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_dim = int(layernorm_config["hidden_dim"])
    if x_fp.shape[-1] != hidden_dim:
        raise ValueError("selected LayerNorm config only supports the expected hidden dimension")
    q = int(layernorm_config["quantized_frac_bits"])
    rsqrt_input_frac_bits = int(layernorm_config["rsqrt_input_frac_bits"])
    mean_inv_frac_bits = int(layernorm_config["mean_inv_frac_bits"])
    breakpoints_code = torch.tensor(layernorm_config["breakpoints_code"], dtype=torch.int64, device=x_fp.device)
    centers_code = torch.tensor([int(seg["center_code"]) for seg in layernorm_config["segments"]], dtype=torch.int64, device=x_fp.device)
    coeffs_q12 = torch.tensor(
        [seg.get("coefficients_q12", seg.get("coeffs_q12")) for seg in layernorm_config["segments"]],
        dtype=torch.int64,
        device=x_fp.device,
    )
    if coeffs_q12.ndim == 1:
        coeffs_q12 = coeffs_q12.view(-1, 1)
    if center:
        inv_h_enc = int(round(float(1 << mean_inv_frac_bits) / float(hidden_dim)))
        total = x_fp.sum(dim=-1, keepdim=True)
        mean_raw = total * inv_h_enc
        mean_fp = ars_shift(mean_raw, mean_inv_frac_bits)
        centered = wrap_signed(x_fp - mean_fp, total_bits, device=x_fp.device)
    else:
        centered = x_fp
    sum_sq = wrap_signed((centered * centered).sum(dim=-1), total_bits, device=x_fp.device)
    eps_h_enc = int(round((float(layernorm_config["eps"]) * hidden_dim) * float(1 << rsqrt_input_frac_bits)))
    rsqrt_in = wrap_signed(sum_sq + eps_h_enc, total_bits, device=x_fp.device)
    q_code = ars_shift(rsqrt_in, rsqrt_input_frac_bits - q)
    flat_code = q_code.reshape(-1)
    piece_idx = torch.bucketize(flat_code, breakpoints_code, right=True)
    centers = centers_code[piece_idx]
    coeffs = coeffs_q12[piece_idx]
    centered_code = flat_code - centers
    out = coeffs[:, 0]
    if coeffs.shape[1] >= 2:
        out = out + coeffs[:, 1] * centered_code
    if coeffs.shape[1] >= 3:
        out = out + coeffs[:, 2] * centered_code * centered_code
    inv_std_fp = out.reshape_as(q_code).unsqueeze(-1)
    return centered, inv_std_fp


def _eval_selected_norm_core(
    x_fp: torch.Tensor,
    *,
    layernorm_config: dict,
    total_bits: int,
    center: bool,
) -> torch.Tensor:
    centered, inv_std_fp = _eval_selected_norm_parts(
        x_fp,
        layernorm_config=layernorm_config,
        total_bits=total_bits,
        center=center,
    )
    return wrap_signed(
        ars_shift(centered * inv_std_fp, int(layernorm_config["frac_bits"])),
        total_bits,
        device=x_fp.device,
    )


def eval_selected_layernorm_core(
    x_fp: torch.Tensor,
    *,
    layernorm_config: dict,
    total_bits: int,
) -> torch.Tensor:
    return _eval_selected_norm_core(x_fp, layernorm_config=layernorm_config, total_bits=total_bits, center=True)


def eval_selected_layernorm_core_raw(
    x_fp: torch.Tensor,
    *,
    layernorm_config: dict,
    total_bits: int,
) -> torch.Tensor:
    centered, inv_std_fp = _eval_selected_norm_parts(
        x_fp,
        layernorm_config=layernorm_config,
        total_bits=total_bits,
        center=True,
    )
    return wrap_signed(centered * inv_std_fp, total_bits, device=x_fp.device)


def eval_selected_rmsnorm_core(
    x_fp: torch.Tensor,
    *,
    rmsnorm_config: dict,
    total_bits: int,
) -> torch.Tensor:
    return _eval_selected_norm_core(x_fp, layernorm_config=rmsnorm_config, total_bits=total_bits, center=False)


def eval_selected_rmsnorm_core_raw(
    x_fp: torch.Tensor,
    *,
    rmsnorm_config: dict,
    total_bits: int,
) -> torch.Tensor:
    norm_input, inv_std_fp = _eval_selected_norm_parts(
        x_fp,
        layernorm_config=rmsnorm_config,
        total_bits=total_bits,
        center=False,
    )
    return wrap_signed(norm_input * inv_std_fp, total_bits, device=x_fp.device)


def eval_selected_layernorm(
    x_fp: torch.Tensor,
    weight_fp: torch.Tensor,
    bias_fp: torch.Tensor,
    *,
    layernorm_config: dict,
    total_bits: int,
) -> torch.Tensor:
    centered, inv_std_fp = _eval_selected_norm_parts(
        x_fp,
        layernorm_config=layernorm_config,
        total_bits=total_bits,
        center=True,
    )
    frac_bits = int(layernorm_config["frac_bits"])
    return wrap_signed(ars_shift(centered * weight_fp * inv_std_fp, 2 * frac_bits) + bias_fp, total_bits, device=x_fp.device)


def eval_selected_rmsnorm(
    x_fp: torch.Tensor,
    weight_fp: torch.Tensor,
    bias_fp: torch.Tensor | None = None,
    *,
    rmsnorm_config: dict,
    total_bits: int,
) -> torch.Tensor:
    core = eval_selected_rmsnorm_core(x_fp, rmsnorm_config=rmsnorm_config, total_bits=total_bits)
    out = ars_shift(core * weight_fp, int(rmsnorm_config["frac_bits"]))
    if bias_fp is not None:
        out = out + bias_fp
    return wrap_signed(out, total_bits, device=x_fp.device)
