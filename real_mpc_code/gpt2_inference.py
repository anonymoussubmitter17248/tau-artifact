from __future__ import annotations

import json
import math
import os
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from .offline_dealer import OfflineDealer, _random_unsigned
from .precision_configs import retarget_gelu_config, retarget_gelu_layer_configs, retarget_layernorm_config, retarget_softmax_config
from .protocols import (
    exact_trunc_digit_bits,
    load_prob_trunc_preproc,
    load_ltrand_preproc,
    load_selected_gelu_config,
    load_selected_layernorm_config,
    pi_gelu_selected_q5_k6,
    pi_layer_norm_selected,
    pi_truncate_mode_aware,
    preload_selected_gelu_q5_k6,
    preload_selected_layernorm,
    warm_selected_gelu_q5_k6,
    warm_selected_layernorm,
)
from .radix_softmax import (
    RealRadixSoftmaxConfig,
    active_causal_packed_attention_enabled,
    pi_active_radix_softmax_causal_square,
    preload_active_radix_softmax,
    warm_active_radix_softmax,
)
from .reference import eval_quantized_centered_quadratic_gelu, eval_selected_layernorm, eval_selected_layernorm_core, eval_selected_layernorm_core_raw
from .runtime import RealMPCSession, RealSharedTensor, ars_shift, causal_packed_entry_count, int_matmul, trunc_div_power_of_two, wrap_signed


_REPO_ROOT = Path(__file__).resolve().parents[1]
_RESEARCH_ROOT = _REPO_ROOT / "research_exploration"
_SAFETENSORS_DTYPE_MAP = {
    "F32": np.float32,
    "F64": np.float64,
    "I64": np.int64,
    "I32": np.int32,
    "U8": np.uint8,
}


def _first_existing_path(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _first_existing_model_dir(*candidates: Path) -> Path:
    for candidate in candidates:
        if (candidate / "config.json").exists() and (candidate / "model.safetensors").exists():
            return candidate
    return _first_existing_path(*candidates)


DEFAULT_MODEL_DIR = _first_existing_model_dir(
    _RESEARCH_ROOT / "models" / "gpt2",
    _RESEARCH_ROOT / "gpt2",
)
DEFAULT_GELU_PATH = _first_existing_path(
    _RESEARCH_ROOT / "selected_quantized_quadratic_gelu_targets_layered_gpt2.json",
    _RESEARCH_ROOT / "selected_quantized_quadratic_gelu_targets.json",
)
DEFAULT_LAYERNORM_PATH = _first_existing_path(
    _RESEARCH_ROOT / "selected_layernorm_rsqrt_targets.json",
)
DEFAULT_PROMPTS_PATH = _first_existing_path(
    _RESEARCH_ROOT / "gpt2_prompt_token_ids.json",
)
ATTN_VALUE_TRUNC_DIGIT_BITS = 3
PUBLIC_LINEAR_TRUNC_DIGIT_BITS = 3
PUBLIC_SCALE_TRUNC_DIGIT_BITS = 4


def load_safetensors_file(path: str | Path, *, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    file_path = Path(path)
    target_device = torch.device(device)
    with file_path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        data_base = 8 + header_len
        tensors: dict[str, torch.Tensor] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_name = meta["dtype"]
            np_dtype = _SAFETENSORS_DTYPE_MAP.get(dtype_name)
            if np_dtype is None:
                raise ValueError(f"unsupported safetensors dtype: {dtype_name}")
            start, end = meta["data_offsets"]
            handle.seek(data_base + int(start))
            buffer = handle.read(int(end) - int(start))
            array = np.frombuffer(buffer, dtype=np_dtype).copy().reshape(tuple(int(dim) for dim in meta["shape"]))
            tensors[name] = torch.from_numpy(array).to(target_device)
    return tensors


def load_safetensors_subset(
    path: str | Path,
    names: set[str] | list[str] | tuple[str, ...],
    *,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    requested = {str(name) for name in names}
    if not requested:
        return {}
    file_path = Path(path)
    target_device = torch.device(device)
    with file_path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        data_base = 8 + header_len
        tensors: dict[str, torch.Tensor] = {}
        for name in requested:
            meta = header.get(name)
            if meta is None or name == "__metadata__":
                continue
            dtype_name = meta["dtype"]
            np_dtype = _SAFETENSORS_DTYPE_MAP.get(dtype_name)
            if np_dtype is None:
                raise ValueError(f"unsupported safetensors dtype: {dtype_name}")
            start, end = meta["data_offsets"]
            handle.seek(data_base + int(start))
            buffer = handle.read(int(end) - int(start))
            array = np.frombuffer(buffer, dtype=np_dtype).copy().reshape(tuple(int(dim) for dim in meta["shape"]))
            tensors[name] = torch.from_numpy(array).to(target_device)
    return tensors


def _canonical_private_linear_mode(raw: str | None) -> str:
    value = "secret_shared" if raw is None else str(raw).strip().lower()
    aliases = {
        "": "secret_shared",
        "secret_shared": "secret_shared",
        "shared": "secret_shared",
        "beaver": "secret_shared",
        "model_owner_preproc": "model_owner_preproc",
        "fixed_weight_owner": "model_owner_preproc",
        "masked_right": "secret_shared",
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise ValueError(f"unsupported private linear mode: {raw}") from exc


def private_linear_mode_name() -> str:
    raw = os.environ.get("ACTFUNCTION_PRIVATE_LINEAR_MODE", "").strip()
    if raw:
        return _canonical_private_linear_mode(raw)
    legacy = os.environ.get("ACTFUNCTION_PRIVATE_STATIC_LINEAR_PREP", "").strip()
    if legacy:
        return "model_owner_preproc" if legacy.lower() not in {"0", "false", "no"} else "secret_shared"
    return "secret_shared"


def _load_selected_gelu_bundle(path: Path | str) -> tuple[dict, dict[int, dict]]:
    payload = json.loads(Path(path).read_text())
    if "0.001" in payload:
        return payload["0.001"], {}
    if "default" in payload:
        default = payload["default"]
        if isinstance(default, dict) and "0.001" in default:
            default = default["0.001"]
        layer_map: dict[int, dict] = {}
        for key, value in dict(payload.get("layers", {})).items():
            layer_cfg = value["0.001"] if isinstance(value, dict) and "0.001" in value else value
            merged = dict(default)
            merged.update(dict(layer_cfg))
            layer_map[int(key)] = merged
        return dict(default), layer_map
    raise KeyError(f"unable to locate selected GELU config in {path}")


def private_linear_owner_rank() -> int:
    return int(os.environ.get("ACTFUNCTION_PRIVATE_LINEAR_OWNER_RANK", "0"))


def linear_requested_ring_bits(default_ring_bits: int) -> int:
    raw = os.environ.get("ACTFUNCTION_LINEAR_RING_BITS", "").strip()
    if raw == "":
        return int(default_ring_bits)
    value = int(raw)
    if value <= 0:
        return int(default_ring_bits)
    if value > int(default_ring_bits):
        raise ValueError("ACTFUNCTION_LINEAR_RING_BITS cannot exceed the ambient ring width")
    return value


def linear_ring_schedule(default_ring_bits: int) -> str:
    if linear_requested_ring_bits(default_ring_bits) >= int(default_ring_bits):
        return "ambient"
    raw = os.environ.get("ACTFUNCTION_LINEAR_RING_SCHEDULE", "islands").strip().lower()
    aliases = {
        "": "islands",
        "island": "islands",
        "islands": "islands",
        "per_matmul": "per_matmul",
        "per-matmul": "per_matmul",
        "lift_each": "per_matmul",
        "lift-each": "per_matmul",
        "norm_inputs": "norm_inputs",
        "norm-inputs": "norm_inputs",
        "normalized_inputs": "norm_inputs",
        "normalized-inputs": "norm_inputs",
        "prenorm": "norm_inputs",
        "pre_norm": "norm_inputs",
    }
    try:
        return aliases[raw]
    except KeyError as exc:
        raise ValueError(f"unsupported ACTFUNCTION_LINEAR_RING_SCHEDULE: {raw}") from exc


def linear_compute_ring_bits(default_ring_bits: int) -> int:
    if linear_ring_schedule(default_ring_bits) == "norm_inputs":
        return int(default_ring_bits)
    return linear_requested_ring_bits(default_ring_bits)


def variable_linear_ring_enabled(default_ring_bits: int) -> bool:
    return linear_requested_ring_bits(default_ring_bits) < int(default_ring_bits)


def linear_norm_input_compute_ring_bits(default_ring_bits: int) -> int:
    if linear_ring_schedule(default_ring_bits) == "ambient":
        return int(default_ring_bits)
    return linear_requested_ring_bits(default_ring_bits)


def linear_ring_islands_enabled(default_ring_bits: int) -> bool:
    return linear_ring_schedule(default_ring_bits) == "islands"


def linear_intermediate_output_ring_bits(default_ring_bits: int) -> int:
    return linear_compute_ring_bits(default_ring_bits) if linear_ring_islands_enabled(default_ring_bits) else int(default_ring_bits)


def linear_terminal_output_ring_bits(default_ring_bits: int) -> int:
    if not linear_ring_islands_enabled(default_ring_bits):
        return int(default_ring_bits)
    raw = os.environ.get("ACTFUNCTION_LINEAR_TERMINAL_RING", "ambient").strip().lower()
    if raw in {"linear", "small"}:
        return linear_compute_ring_bits(default_ring_bits)
    if raw in {"", "ambient", "default", "residual"}:
        return int(default_ring_bits)
    raise ValueError(f"unsupported ACTFUNCTION_LINEAR_TERMINAL_RING: {raw}")


def _insecure_plaintext_layernorm_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_INSECURE_PLAINTEXT_LAYERNORM", "").strip().lower() in {"1", "true", "yes", "on"}


def _defer_inner_layernorm_final_trunc_enabled(*, truncation_mode: str | None = None, total_bits: int | None = None) -> bool:
    raw = os.environ.get("ACTFUNCTION_LAYERNORM_DEFER_INNER_FINAL_TRUNC", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    if total_bits is not None and variable_linear_ring_enabled(int(total_bits)):
        return False
    if truncation_mode is not None:
        if total_bits is not None:
            return str(truncation_mode) == "local" and int(total_bits) >= 56
        return str(truncation_mode) == "local"
    return int(total_bits or 0) == 56


def _norm_affine_fusion_enabled() -> bool:
    raw = os.environ.get("ACTFUNCTION_NORM_AFFINE_FUSION", "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    return True


def _fold_norm_affine_into_linear(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    gamma: torch.Tensor,
    beta: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    weight_f = weight.to(torch.float32)
    gamma_f = gamma.to(weight_f.device, dtype=torch.float32)
    folded_weight = weight_f * gamma_f.view(-1, 1)
    if beta is None:
        return folded_weight, bias
    beta_f = beta.to(weight_f.device, dtype=torch.float32)
    folded_bias = beta_f.matmul(weight_f)
    if bias is not None:
        folded_bias = folded_bias + bias.to(weight_f.device, dtype=torch.float32)
    return folded_weight, folded_bias


def _reveal_layernorm_operand_encoded(
    operand: RealSharedTensor | torch.Tensor,
    *,
    frac_bits: int,
    label: str,
) -> torch.Tensor:
    if isinstance(operand, RealSharedTensor):
        return operand.reveal_encoded(label=label)
    return _encode_public_tensor(operand, frac_bits=frac_bits)


def _pi_layer_norm_insecure_plaintext(
    session: RealMPCSession,
    x: RealSharedTensor,
    gamma: RealSharedTensor | torch.Tensor,
    beta: RealSharedTensor | torch.Tensor,
    *,
    layernorm_config: dict,
    name: str | None = None,
) -> RealSharedTensor:
    # Probe-only path: reveal LayerNorm inputs and affine parameters,
    # evaluate the selected fixed-point LayerNorm in plaintext, and reshare.
    x_plain = x.reveal_encoded(label=f"{name or 'layernorm'}_insecure_x")
    gamma_plain = _reveal_layernorm_operand_encoded(
        gamma,
        frac_bits=x.frac_bits,
        label=f"{name or 'layernorm'}_insecure_gamma",
    )
    beta_plain = _reveal_layernorm_operand_encoded(
        beta,
        frac_bits=x.frac_bits,
        label=f"{name or 'layernorm'}_insecure_beta",
    )
    plain_out = eval_selected_layernorm(
        x_plain,
        gamma_plain,
        beta_plain,
        layernorm_config=layernorm_config,
        total_bits=x.ring_bits,
    )
    local_share = (
        session.wrap(plain_out, ring_bits=x.ring_bits)
        if int(session.rank) == 0
        else torch.zeros_like(plain_out, dtype=torch.int64, device=session.device)
    )
    return RealSharedTensor(
        session,
        local_share,
        frac_bits=x.frac_bits,
        ring_bits=x.ring_bits,
        name=name,
    )


def _private_linear_match_tokens() -> tuple[str, ...]:
    raw = os.environ.get("ACTFUNCTION_PRIVATE_LINEAR_MODE_MATCHES", "").strip()
    if not raw:
        raw = os.environ.get("ACTFUNCTION_PRIVATE_STATIC_LINEAR_PREP_MATCHES", "").strip()
    if not raw:
        return ()
    return tuple(token.strip() for token in raw.split(",") if token.strip())


def private_linear_mode_matches() -> tuple[str, ...]:
    return _private_linear_match_tokens()


def _use_model_owner_linear_for_prefix(prefix: str) -> bool:
    if private_linear_mode_name() != "model_owner_preproc":
        return False
    tokens = _private_linear_match_tokens()
    if not tokens:
        return True
    return any(token in str(prefix) for token in tokens)


@contextmanager
def _session_timed(session: RealMPCSession | None, label: str):
    if session is None:
        yield
        return
    with session.timed(label):
        yield


def _maybe_dump_shared_trace(stage_prefix: str, tensor: RealSharedTensor) -> None:
    trace_prefix = os.environ.get("ACTFUNCTION_DEBUG_GPT2_TRACE_PREFIX", "").strip()
    if not trace_prefix or not str(stage_prefix).startswith(trace_prefix):
        return
    trace_out = os.environ.get("ACTFUNCTION_DEBUG_GPT2_TRACE_OUT", "").strip()
    if not trace_out:
        raise ValueError("ACTFUNCTION_DEBUG_GPT2_TRACE_OUT must be set when ACTFUNCTION_DEBUG_GPT2_TRACE_PREFIX is enabled")
    trace_path = Path(trace_out)
    payload = {}
    if trace_path.exists():
        payload = torch.load(trace_path, map_location="cpu")
        if not isinstance(payload, dict):
            payload = {}
    payload[str(stage_prefix)] = tensor.reveal_encoded().detach().cpu()
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, trace_path)


@dataclass
class GPT2BlockPublicWeights:
    ln_1_weight: torch.Tensor
    ln_1_bias: torch.Tensor
    attn_c_attn_weight: torch.Tensor
    attn_c_attn_bias: torch.Tensor
    attn_c_proj_weight: torch.Tensor
    attn_c_proj_bias: torch.Tensor
    ln_2_weight: torch.Tensor
    ln_2_bias: torch.Tensor
    mlp_c_fc_weight: torch.Tensor
    mlp_c_fc_bias: torch.Tensor
    mlp_c_proj_weight: torch.Tensor
    mlp_c_proj_bias: torch.Tensor


def _encode_public_tensor(tensor: torch.Tensor, *, frac_bits: int) -> torch.Tensor:
    return torch.round(tensor.to(torch.float64) * float(1 << frac_bits)).to(torch.int64)


def _attention_scale_shift_bits(head_dim: int) -> int | None:
    root = math.isqrt(int(head_dim))
    if root * root != int(head_dim):
        return None
    if root <= 0 or (root & (root - 1)) != 0:
        return None
    return int(root.bit_length() - 1)


def _active_attention_scale_shift_bits(head_dim: int, *, ring_bits: int) -> int | None:
    if int(ring_bits) > 36:
        return None
    return _attention_scale_shift_bits(head_dim)


def _scale_attention_scores_plain(
    scores_raw: torch.Tensor,
    *,
    scale_encoded: int,
    scale_shift_bits: int | None,
    frac_bits: int,
    ring_bits: int,
    device: torch.device,
) -> torch.Tensor:
    if scale_shift_bits is not None:
        return wrap_signed(
            trunc_div_power_of_two(scores_raw, int(frac_bits) + int(scale_shift_bits)),
            ring_bits,
            device=device,
        )
    return wrap_signed(
        ars_shift(scores_raw * int(scale_encoded), int(frac_bits) + int(frac_bits)),
        ring_bits,
        device=device,
    )


def _scale_attention_scores_shared(
    session: RealMPCSession,
    raw: RealSharedTensor,
    *,
    out_frac_bits: int,
    scale_encoded: int,
    scale_shift_bits: int | None,
    prefix: str,
    output_ring_bits: int | None = None,
    name: str | None = None,
) -> RealSharedTensor:
    target_ring_bits = raw.ring_bits if output_ring_bits is None else int(output_ring_bits)
    if scale_shift_bits is not None:
        return pi_truncate_mode_aware(
            session,
            raw,
            prefix=f"{prefix}/scale_trunc",
            trunc_bits=raw.frac_bits - int(out_frac_bits) + int(scale_shift_bits),
            digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
            out_frac_bits=int(out_frac_bits),
            small_ltz_use_b2a=True,
            output_ring_bits=target_ring_bits,
            name=name,
        )
    if target_ring_bits != raw.ring_bits:
        tensor = torch.tensor(int(scale_encoded), dtype=torch.int64, device=raw.device)
        scaled = RealSharedTensor(
            session,
            session.wrap(raw.local_share * tensor, ring_bits=raw.ring_bits),
            frac_bits=raw.frac_bits + int(out_frac_bits),
            ring_bits=raw.ring_bits,
            name=None if name is None else f"{name}_scaled_raw",
        )
        return pi_truncate_mode_aware(
            session,
            scaled,
            prefix=f"{prefix}/scale_trunc",
            trunc_bits=scaled.frac_bits - int(out_frac_bits),
            digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
            out_frac_bits=int(out_frac_bits),
            small_ltz_use_b2a=True,
            output_ring_bits=target_ring_bits,
            name=name,
        )
    return _mul_public_encoded(
        raw,
        scale_encoded,
        constant_frac_bits=int(out_frac_bits),
        out_frac_bits=int(out_frac_bits),
        prefix=f"{prefix}/scale_trunc",
        name=name,
    )


def _matmul_public(
    x: RealSharedTensor,
    weight_encoded: torch.Tensor,
    *,
    prefix: str,
    bias_encoded: torch.Tensor | None = None,
    compute_ring_bits: int | None = None,
    output_ring_bits: int | None = None,
    name: str | None = None,
) -> RealSharedTensor:
    compute_ring_bits = linear_compute_ring_bits(x.ring_bits) if compute_ring_bits is None else int(compute_ring_bits)
    return x.session.matmul_public(
        x,
        weight_encoded,
        weight_frac_bits=x.session.frac_bits,
        out_frac_bits=x.session.frac_bits,
        prefix=prefix,
        digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        compute_ring_bits=compute_ring_bits,
        output_ring_bits=x.ring_bits if output_ring_bits is None else int(output_ring_bits),
        bias_encoded=bias_encoded,
        name=name,
    )


def _matmul_private(
    x: RealSharedTensor,
    weight_shared: RealSharedTensor | None,
    *,
    weight_owner_encoded: torch.Tensor | None,
    prefix: str,
    trunc_prefix: str,
    output_dim: int,
    weight_frac_bits: int,
    bias_shared: RealSharedTensor | None = None,
    name: str | None = None,
    out_frac_bits: int | None = None,
    compute_ring_bits: int | None = None,
    output_ring_bits: int | None = None,
) -> RealSharedTensor:
    x_flat = x.reshape(-1, x.local_share.shape[-1])
    compute_ring_bits = linear_compute_ring_bits(x.ring_bits) if compute_ring_bits is None else int(compute_ring_bits)
    x_matmul = x_flat if compute_ring_bits == x.ring_bits else x_flat.downcast(compute_ring_bits)
    preproc_key = f"{prefix}/matmul"
    if (
        not x.session.has_static_right_matmul_preproc(preproc_key=preproc_key)
        and x.session.preproc_cache.has(f"{preproc_key}/base")
        and x.session.preproc_cache.has(f"{preproc_key}/masked_right")
    ):
        x.session.prepare_static_right_matmul_preproc(preproc_key=preproc_key)
    if (
        not x.session.has_model_owner_matmul_preproc(preproc_key=preproc_key)
        and x.session.preproc_cache.has(f"{preproc_key}/a")
        and x.session.preproc_cache.has(f"{preproc_key}/base")
        and not x.session.preproc_cache.has(f"{preproc_key}/masked_right")
    ):
        x.session.prepare_model_owner_matmul_preproc(
            preproc_key=preproc_key,
            right_frac_bits=weight_frac_bits,
        )
    if x.session.has_static_right_matmul_preproc(preproc_key=preproc_key):
        raw = x.session.matmul_raw_from_preproc_static_right(
            x_matmul,
            preproc_key=preproc_key,
            name=None if name is None else f"{name}_raw",
        )
    elif x.session.has_model_owner_matmul_preproc(preproc_key=preproc_key):
        if compute_ring_bits != x.ring_bits:
            raise ValueError("variable linear rings are not supported with model_owner_preproc")
        owner_weight = None if weight_owner_encoded is None else weight_owner_encoded.to(x.session.device, dtype=torch.int64)
        raw = x.session.matmul_raw_from_preproc_model_owner(
            x_flat,
            right_encoded=owner_weight,
            preproc_key=preproc_key,
            owner_rank=private_linear_owner_rank(),
            name=None if name is None else f"{name}_raw",
        )
    else:
        if weight_shared is None:
            raise ValueError(f"missing private weight share for {prefix}")
        weight_for_matmul = weight_shared if compute_ring_bits == weight_shared.ring_bits else weight_shared.downcast(compute_ring_bits)
        raw = _matmul_raw_with_prefix(
            x.session,
            x_matmul,
            weight_for_matmul,
            prefix=preproc_key,
            name=None if name is None else f"{name}_raw",
        )
    raw = raw.reshape(*x.shape[:-1], int(output_dim))
    target_frac_bits = int(x.session.frac_bits if out_frac_bits is None else out_frac_bits)
    target_ring_bits = x.ring_bits if output_ring_bits is None else int(output_ring_bits)
    out = pi_truncate_mode_aware(
        x.session,
        raw,
        prefix=str(trunc_prefix),
        trunc_bits=int(raw.frac_bits - target_frac_bits),
        digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        out_frac_bits=target_frac_bits,
        small_ltz_use_b2a=False,
        output_ring_bits=target_ring_bits,
        name=name,
    )
    if bias_shared is not None:
        if bias_shared.ring_bits != out.ring_bits:
            bias_shared = bias_shared.downcast(out.ring_bits)
        out = out + bias_shared
    return out


def _mul_public_encoded(
    x: RealSharedTensor,
    encoded_constant: torch.Tensor | int,
    *,
    constant_frac_bits: int,
    out_frac_bits: int,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    return x.session.mul_public_encoded(
        x,
        encoded_constant,
        constant_frac_bits=constant_frac_bits,
        out_frac_bits=out_frac_bits,
        prefix=prefix,
        digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
        name=name,
    )


def _embedding_lookup_stub_encoded(
    session: RealMPCSession,
    token_ids: torch.Tensor,
    encoded_weight: torch.Tensor,
    *,
    ring_bits: int,
    frac_bits: int,
    name: str | None = None,
) -> RealSharedTensor:
    weight = encoded_weight if encoded_weight.device == session.device else encoded_weight.to(session.device)
    indices = token_ids if token_ids.device == session.device and token_ids.dtype == torch.long else token_ids.to(torch.long).to(session.device)
    gathered = weight[indices]
    return session.public_encoded(gathered, frac_bits=frac_bits, ring_bits=ring_bits, name=name)


def _embedding_lookup_shared_public_indices(weight: RealSharedTensor, token_ids: torch.Tensor, *, name: str | None = None) -> RealSharedTensor:
    indices = token_ids if token_ids.device == weight.device and token_ids.dtype == torch.long else token_ids.to(torch.long).to(weight.device)
    return RealSharedTensor(
        weight.session,
        weight.local_share[indices],
        frac_bits=weight.frac_bits,
        ring_bits=weight.ring_bits,
        name=name,
    )


def _add_same_ring_truncation_modes(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
) -> None:
    _add_truncation_modes(
        dealer,
        prefix,
        shape,
        input_ring_bits=ring_bits,
        output_ring_bits=ring_bits,
        trunc_bits=trunc_bits,
        digit_bits=digit_bits,
    )


def _add_truncation_modes(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
    output_ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
) -> None:
    exact_digit_bits = exact_trunc_digit_bits(trunc_bits, digit_bits)
    dealer.add_ltrand_preproc(
        prefix,
        shape,
        input_ring_bits=int(input_ring_bits),
        trunc_bits=trunc_bits,
        digit_bits=exact_digit_bits,
        output_ring_bits=int(output_ring_bits),
        small_ltz_use_b2a=True,
    )
    if int(input_ring_bits) == int(output_ring_bits):
        dealer.add_prob_trunc_preproc(
            f"{prefix}/prob",
            shape,
            ring_bits=int(input_ring_bits),
            trunc_bits=trunc_bits,
        )


def _warm_same_ring_truncation_modes(
    session: RealMPCSession,
    prefix: str,
    shape: tuple[int, ...],
    *,
    frac_bits: int,
    out_frac_bits: int,
    trunc_bits: int,
    digit_bits: int,
) -> None:
    _warm_truncation_modes(
        session,
        prefix,
        shape,
        input_ring_bits=session.default_ring_bits,
        output_ring_bits=session.default_ring_bits,
        frac_bits=frac_bits,
        out_frac_bits=out_frac_bits,
        trunc_bits=trunc_bits,
        digit_bits=digit_bits,
    )


def _warm_truncation_modes(
    session: RealMPCSession,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
    output_ring_bits: int,
    frac_bits: int,
    out_frac_bits: int,
    trunc_bits: int,
    digit_bits: int,
) -> None:
    if session.truncation_mode == "exact":
        load_ltrand_preproc(
            session,
            prefix,
            input_ring_bits=int(input_ring_bits),
            trunc_bits=trunc_bits,
            digit_bits=exact_trunc_digit_bits(trunc_bits, digit_bits),
            output_ring_bits=int(output_ring_bits),
            frac_bits=frac_bits,
            out_frac_bits=out_frac_bits,
            small_ltz_use_b2a=True,
        )
    elif session.truncation_mode == "local" and int(input_ring_bits) != int(output_ring_bits):
        load_ltrand_preproc(
            session,
            prefix,
            input_ring_bits=int(input_ring_bits),
            trunc_bits=trunc_bits,
            digit_bits=exact_trunc_digit_bits(trunc_bits, digit_bits),
            output_ring_bits=int(output_ring_bits),
            frac_bits=frac_bits,
            out_frac_bits=out_frac_bits,
            small_ltz_use_b2a=True,
        )
    elif session.truncation_mode == "probabilistic":
        if int(input_ring_bits) != int(output_ring_bits):
            load_ltrand_preproc(
                session,
                prefix,
                input_ring_bits=int(input_ring_bits),
                trunc_bits=trunc_bits,
                digit_bits=exact_trunc_digit_bits(trunc_bits, digit_bits),
                output_ring_bits=int(output_ring_bits),
                frac_bits=frac_bits,
                out_frac_bits=out_frac_bits,
                small_ltz_use_b2a=True,
            )
            return
        load_prob_trunc_preproc(
            session,
            f"{prefix}/prob",
            shape=shape,
            ring_bits=int(input_ring_bits),
            trunc_bits=trunc_bits,
            frac_bits=frac_bits,
            out_frac_bits=out_frac_bits,
        )


def _load_matmul_triple_key(prefix: str) -> str:
    return prefix


def _matmul_raw_with_prefix(
    session: RealMPCSession,
    left: RealSharedTensor,
    right: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    return session.matmul_raw_from_preproc(left, right, preproc_key=_load_matmul_triple_key(prefix), name=name)


def _attn_scores(
    session: RealMPCSession,
    q: RealSharedTensor,
    k_t: RealSharedTensor,
    *,
    prefix: str,
    scale_encoded: int,
    scale_shift_bits: int | None = None,
    name: str | None = None,
) -> RealSharedTensor:
    output_ring_bits = q.ring_bits
    compute_ring_bits = linear_compute_ring_bits(output_ring_bits)
    q_matmul = q if compute_ring_bits == output_ring_bits else q.downcast(compute_ring_bits)
    k_matmul = k_t if compute_ring_bits == k_t.ring_bits else k_t.downcast(compute_ring_bits)
    if active_causal_packed_attention_enabled():
        raw = session.causal_packed_output_matmul_raw_from_preproc(
            q_matmul,
            k_matmul,
            preproc_key=_load_matmul_triple_key(prefix),
            name=f"{name}_raw" if name else None,
        )
    else:
        raw = _matmul_raw_with_prefix(session, q_matmul, k_matmul, prefix=prefix, name=f"{name}_raw" if name else None)
    return _scale_attention_scores_shared(
        session,
        raw,
        out_frac_bits=q.frac_bits,
        scale_encoded=scale_encoded,
        scale_shift_bits=scale_shift_bits,
        prefix=prefix,
        output_ring_bits=output_ring_bits,
        name=name,
    )


def _attn_context(
    session: RealMPCSession,
    probs: RealSharedTensor,
    v: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    output_ring_bits = probs.ring_bits
    compute_ring_bits = linear_compute_ring_bits(output_ring_bits)
    probs_matmul = probs if compute_ring_bits == output_ring_bits else probs.downcast(compute_ring_bits)
    v_matmul = v if compute_ring_bits == v.ring_bits else v.downcast(compute_ring_bits)
    if active_causal_packed_attention_enabled() and probs.local_share.ndim == 3:
        raw = session.causal_packed_left_matmul_raw_from_preproc(
            probs_matmul,
            v_matmul,
            seq_len=int(v.shape[-2]),
            preproc_key=_load_matmul_triple_key(prefix),
            name=f"{name}_raw" if name else None,
        )
    else:
        raw = _matmul_raw_with_prefix(session, probs_matmul, v_matmul, prefix=prefix, name=f"{name}_raw" if name else None)
    return pi_truncate_mode_aware(
        session,
        raw,
        prefix=f"{prefix}/trunc",
        trunc_bits=raw.frac_bits - probs.frac_bits,
        digit_bits=ATTN_VALUE_TRUNC_DIGIT_BITS,
        out_frac_bits=probs.frac_bits,
        small_ltz_use_b2a=False,
        output_ring_bits=output_ring_bits,
        name=name,
    )


def _public_linear_plain(
    x_fp: torch.Tensor,
    weight_fp: torch.Tensor,
    bias_fp: torch.Tensor | None,
    *,
    ring_bits: int,
    frac_bits: int,
    input_frac_bits: int | None = None,
    out_frac_bits: int | None = None,
) -> torch.Tensor:
    input_frac_bits = int(frac_bits if input_frac_bits is None else input_frac_bits)
    out_frac_bits = int(frac_bits if out_frac_bits is None else out_frac_bits)
    x_flat = x_fp.reshape(-1, x_fp.shape[-1])
    raw = int_matmul(x_flat, weight_fp).reshape(*x_fp.shape[:-1], weight_fp.shape[-1])
    out = wrap_signed(ars_shift(raw, input_frac_bits + int(frac_bits) - out_frac_bits), ring_bits, device=x_fp.device)
    if bias_fp is not None:
        out = wrap_signed(out + bias_fp.to(x_fp.device), ring_bits, device=x_fp.device)
    return out


def _eval_selected_layernorm_deferred_q36_plain(
    x_fp: torch.Tensor,
    weight_fp: torch.Tensor,
    bias_fp: torch.Tensor,
    *,
    layernorm_config: dict,
    total_bits: int,
) -> torch.Tensor:
    hidden_dim = int(layernorm_config["hidden_dim"])
    q = int(layernorm_config["quantized_frac_bits"])
    rsqrt_input_frac_bits = int(layernorm_config["rsqrt_input_frac_bits"])
    mean_inv_frac_bits = int(layernorm_config["mean_inv_frac_bits"])
    breakpoints_code = torch.tensor(layernorm_config["breakpoints_code"], dtype=torch.int64, device=x_fp.device)
    coeffs_q12 = torch.tensor(
        [seg.get("coefficients_q12", seg.get("coeffs_q12")) for seg in layernorm_config["segments"]],
        dtype=torch.int64,
        device=x_fp.device,
    )
    if coeffs_q12.ndim == 1:
        coeffs_q12 = coeffs_q12.view(-1, 1)
    inv_h_enc = int(round(float(1 << mean_inv_frac_bits) / float(hidden_dim)))
    total = x_fp.to(torch.int64).sum(dim=-1, keepdim=True)
    mean = ars_shift(total * inv_h_enc, mean_inv_frac_bits)
    centered = wrap_signed(x_fp.to(torch.int64) - mean, total_bits, device=x_fp.device)
    sum_sq = wrap_signed((centered * centered).sum(dim=-1), total_bits, device=x_fp.device)
    eps_h_enc = int(round((float(layernorm_config["eps"]) * hidden_dim) * float(1 << rsqrt_input_frac_bits)))
    q_code = ars_shift(wrap_signed(sum_sq + eps_h_enc, total_bits, device=x_fp.device), rsqrt_input_frac_bits - q)
    piece_idx = torch.bucketize(q_code.reshape(-1), breakpoints_code, right=True)
    inv_std_fp = coeffs_q12[piece_idx, 0].reshape_as(q_code).unsqueeze(-1)
    raw = wrap_signed(centered * weight_fp * inv_std_fp, total_bits, device=x_fp.device)
    beta_scaled = wrap_signed(
        torch.bitwise_left_shift(bias_fp.to(torch.int64), 2 * int(layernorm_config["frac_bits"])),
        total_bits,
        device=x_fp.device,
    )
    return wrap_signed(raw + beta_scaled, total_bits, device=x_fp.device)


def _radix_softmax_causal_square_plain(scores_fp: torch.Tensor, config: RealRadixSoftmaxConfig) -> torch.Tensor:
    batch, heads, seq_len, _ = scores_fp.shape
    out = torch.zeros_like(scores_fp)
    for t in range(seq_len):
        row = scores_fp[:, :, t, : t + 1]
        out[:, :, t, : t + 1] = config.plain_protocol.row_softmax_encoded(row)
    return out


def load_prompt_token_ids(path: Path | None = None) -> dict[str, list[int]]:
    prompt_path = DEFAULT_PROMPTS_PATH if path is None else Path(path)
    return json.loads(prompt_path.read_text())


class RealPublicGPT2LM:
    """
    Real CrypTen-backed GPT-2 path with public linear weights.

    Security status:
    - embedding lookup is an explicit insecure public/user-provided stub
    - LayerNorm uses the selected secure structured protocol with secret-shared affine parameters
    - linear weights are public and applied locally to shares, with the post-matmul
      fixed-point rescale routed through the session truncation mode
    - secure pieces are LayerNorm, QK^T, P@V, GeLU, and radix softmax
    """

    def __init__(
        self,
        session: RealMPCSession | None,
        *,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        gelu_path: Path | str = DEFAULT_GELU_PATH,
        layernorm_path: Path | str = DEFAULT_LAYERNORM_PATH,
        device: torch.device | str = "cpu",
        frac_bits: int = 12,
        total_bits: int = 52,
        online_preproc_mode: Literal["resident", "layer_stream", "softmax_stream"] = "resident",
        output_positions: int | None = None,
        load_fixed_linear_weights: bool = True,
        required_tensor_names: set[str] | None = None,
    ) -> None:
        self.session = session
        self.model_dir = Path(model_dir)
        self.gelu_path = Path(gelu_path)
        self.layernorm_path = Path(layernorm_path)
        self.device = torch.device(device)
        self.online_preproc_mode = str(online_preproc_mode)
        if self.online_preproc_mode not in {"resident", "layer_stream", "softmax_stream"}:
            raise ValueError("online_preproc_mode must be 'resident', 'layer_stream', or 'softmax_stream'")
        self.output_positions = None if output_positions is None else int(output_positions)
        self.frac_bits = int(frac_bits if session is None else session.frac_bits)
        self.total_bits = int(total_bits if session is None else session.default_ring_bits)
        self.gelu_config, self._gelu_layer_configs = _load_selected_gelu_bundle(self.gelu_path)
        self.gelu_config = retarget_gelu_config(self.gelu_config, frac_bits=self.frac_bits)
        self._gelu_layer_configs = retarget_gelu_layer_configs(self._gelu_layer_configs, frac_bits=self.frac_bits)
        self.layernorm_config = retarget_layernorm_config(
            load_selected_layernorm_config(self.layernorm_path),
            frac_bits=self.frac_bits,
            ring_bits=self.total_bits,
        )
        self.softmax_config = retarget_softmax_config(RealRadixSoftmaxConfig.default(device=self.device), frac_bits=self.frac_bits)
        self.norm_affine_fusion = _norm_affine_fusion_enabled() and not _insecure_plaintext_layernorm_enabled()
        self._prepared_online_shapes: set[tuple[str, tuple[int, int]]] = set()
        self._layernorm_shares: dict[str, RealSharedTensor] = {}

        model_config = json.loads((self.model_dir / "config.json").read_text())
        self.n_embd = int(model_config["n_embd"])
        self.n_head = int(model_config["n_head"])
        self.n_layer = int(model_config["n_layer"])
        self.layer_norm_epsilon = float(model_config["layer_norm_epsilon"])
        self.head_dim = self.n_embd // self.n_head
        self.vocab_size = int(model_config["vocab_size"])
        self.attn_scale_encoded = int(round((1.0 / math.sqrt(self.head_dim)) * (1 << self.frac_bits)))
        self.attn_scale_shift_bits = _active_attention_scale_shift_bits(
            self.head_dim,
            ring_bits=linear_compute_ring_bits(self.total_bits),
        )
        self._position_ids_cache: dict[tuple[int, int], torch.Tensor] = {}
        keep_reference_weights = session is None
        load_fixed_linear_weights = bool(load_fixed_linear_weights or keep_reference_weights)
        self.has_reference_weights = keep_reference_weights
        self.has_fixed_linear_weights = load_fixed_linear_weights

        if required_tensor_names is None:
            state = load_safetensors_file(self.model_dir / "model.safetensors", device=self.device)
        else:
            state = load_safetensors_subset(self.model_dir / "model.safetensors", required_tensor_names, device=self.device)

        def _take(name: str) -> torch.Tensor:
            tensor = state[name] if keep_reference_weights else state.pop(name)
            return tensor.to(torch.float32)

        if "transformer.wte.weight" in state:
            wte = _take("transformer.wte.weight")
            self.wte_encoded = _encode_public_tensor(wte, frac_bits=self.frac_bits)
        else:
            wte = None
            self.wte_encoded = None
        if "transformer.wpe.weight" in state:
            wpe = _take("transformer.wpe.weight")
            self.wpe_encoded = _encode_public_tensor(wpe, frac_bits=self.frac_bits)
        else:
            wpe = None
            self.wpe_encoded = None
        if "transformer.ln_f.weight" in state:
            ln_f_weight = _take("transformer.ln_f.weight")
        else:
            ln_f_weight = None
        if "transformer.ln_f.bias" in state:
            ln_f_bias = _take("transformer.ln_f.bias")
        else:
            ln_f_bias = None
        if keep_reference_weights:
            if wte is None or wpe is None or ln_f_weight is None or ln_f_bias is None:
                raise ValueError("reference GPT-2 path requires plaintext embeddings and final layernorm tensors")
            self.wte = wte
            self.wpe = wpe
            self.ln_f_weight = ln_f_weight
            self.ln_f_bias = ln_f_bias
        if self.has_fixed_linear_weights:
            if wte is None:
                raise ValueError("fixed linear weights require plaintext token embeddings for the LM head")
            lm_head_weight = wte.transpose(0, 1).contiguous()
            lm_head_bias = None
            if self.norm_affine_fusion:
                if ln_f_weight is None or ln_f_bias is None:
                    raise ValueError("norm affine fusion requires final LayerNorm tensors")
                lm_head_weight, lm_head_bias = _fold_norm_affine_into_linear(lm_head_weight, lm_head_bias, ln_f_weight, ln_f_bias)
            self.lm_head_weight_encoded = _encode_public_tensor(lm_head_weight, frac_bits=self.frac_bits)
            self.lm_head_bias_encoded = None if lm_head_bias is None else _encode_public_tensor(lm_head_bias, frac_bits=self.frac_bits)
        else:
            self.lm_head_weight_encoded = None
            self.lm_head_bias_encoded = None

        self.blocks: list[GPT2BlockPublicWeights] = []
        self.block_encoded: list[dict[str, torch.Tensor]] = []
        for idx in range(self.n_layer):
            prefix = f"transformer.h.{idx}"
            if keep_reference_weights:
                block = GPT2BlockPublicWeights(
                    ln_1_weight=_take(f"{prefix}.ln_1.weight"),
                    ln_1_bias=_take(f"{prefix}.ln_1.bias"),
                    attn_c_attn_weight=_take(f"{prefix}.attn.c_attn.weight"),
                    attn_c_attn_bias=_take(f"{prefix}.attn.c_attn.bias"),
                    attn_c_proj_weight=_take(f"{prefix}.attn.c_proj.weight"),
                    attn_c_proj_bias=_take(f"{prefix}.attn.c_proj.bias"),
                    ln_2_weight=_take(f"{prefix}.ln_2.weight"),
                    ln_2_bias=_take(f"{prefix}.ln_2.bias"),
                    mlp_c_fc_weight=_take(f"{prefix}.mlp.c_fc.weight"),
                    mlp_c_fc_bias=_take(f"{prefix}.mlp.c_fc.bias"),
                    mlp_c_proj_weight=_take(f"{prefix}.mlp.c_proj.weight"),
                    mlp_c_proj_bias=_take(f"{prefix}.mlp.c_proj.bias"),
                )
                self.blocks.append(block)
                attn_c_attn_weight = block.attn_c_attn_weight
                attn_c_attn_bias = block.attn_c_attn_bias
                attn_c_proj_weight = block.attn_c_proj_weight
                attn_c_proj_bias = block.attn_c_proj_bias
                ln_1_weight = block.ln_1_weight
                ln_1_bias = block.ln_1_bias
                ln_2_weight = block.ln_2_weight
                ln_2_bias = block.ln_2_bias
                mlp_c_fc_weight = block.mlp_c_fc_weight
                mlp_c_fc_bias = block.mlp_c_fc_bias
                mlp_c_proj_weight = block.mlp_c_proj_weight
                mlp_c_proj_bias = block.mlp_c_proj_bias
            else:
                ln_1_weight = _take(f"{prefix}.ln_1.weight") if f"{prefix}.ln_1.weight" in state else None
                ln_1_bias = _take(f"{prefix}.ln_1.bias") if f"{prefix}.ln_1.bias" in state else None
                attn_c_attn_weight = _take(f"{prefix}.attn.c_attn.weight") if f"{prefix}.attn.c_attn.weight" in state else None
                attn_c_attn_bias = _take(f"{prefix}.attn.c_attn.bias") if f"{prefix}.attn.c_attn.bias" in state else None
                attn_c_proj_weight = _take(f"{prefix}.attn.c_proj.weight") if f"{prefix}.attn.c_proj.weight" in state else None
                attn_c_proj_bias = _take(f"{prefix}.attn.c_proj.bias") if f"{prefix}.attn.c_proj.bias" in state else None
                ln_2_weight = _take(f"{prefix}.ln_2.weight") if f"{prefix}.ln_2.weight" in state else None
                ln_2_bias = _take(f"{prefix}.ln_2.bias") if f"{prefix}.ln_2.bias" in state else None
                mlp_c_fc_weight = _take(f"{prefix}.mlp.c_fc.weight") if f"{prefix}.mlp.c_fc.weight" in state else None
                mlp_c_fc_bias = _take(f"{prefix}.mlp.c_fc.bias") if f"{prefix}.mlp.c_fc.bias" in state else None
                mlp_c_proj_weight = _take(f"{prefix}.mlp.c_proj.weight") if f"{prefix}.mlp.c_proj.weight" in state else None
                mlp_c_proj_bias = _take(f"{prefix}.mlp.c_proj.bias") if f"{prefix}.mlp.c_proj.bias" in state else None
            if self.has_fixed_linear_weights:
                if attn_c_attn_weight is None or attn_c_proj_weight is None or mlp_c_fc_weight is None or mlp_c_proj_weight is None:
                    raise ValueError(f"missing plaintext fixed linear weights for layer {idx}")
                if self.norm_affine_fusion:
                    if ln_1_weight is None or ln_1_bias is None or ln_2_weight is None or ln_2_bias is None:
                        raise ValueError(f"norm affine fusion requires LayerNorm tensors for layer {idx}")
                    attn_c_attn_weight, attn_c_attn_bias = _fold_norm_affine_into_linear(attn_c_attn_weight, attn_c_attn_bias, ln_1_weight, ln_1_bias)
                    mlp_c_fc_weight, mlp_c_fc_bias = _fold_norm_affine_into_linear(mlp_c_fc_weight, mlp_c_fc_bias, ln_2_weight, ln_2_bias)
                encoded_block = {
                    "attn_c_attn_weight": _encode_public_tensor(attn_c_attn_weight, frac_bits=self.frac_bits),
                    "attn_c_proj_weight": _encode_public_tensor(attn_c_proj_weight, frac_bits=self.frac_bits),
                    "mlp_c_fc_weight": _encode_public_tensor(mlp_c_fc_weight, frac_bits=self.frac_bits),
                    "mlp_c_proj_weight": _encode_public_tensor(mlp_c_proj_weight, frac_bits=self.frac_bits),
                }
                if attn_c_attn_bias is not None:
                    encoded_block["attn_c_attn_bias"] = _encode_public_tensor(attn_c_attn_bias, frac_bits=self.frac_bits)
                if attn_c_proj_bias is not None:
                    encoded_block["attn_c_proj_bias"] = _encode_public_tensor(attn_c_proj_bias, frac_bits=self.frac_bits)
                if mlp_c_fc_bias is not None:
                    encoded_block["mlp_c_fc_bias"] = _encode_public_tensor(mlp_c_fc_bias, frac_bits=self.frac_bits)
                if mlp_c_proj_bias is not None:
                    encoded_block["mlp_c_proj_bias"] = _encode_public_tensor(mlp_c_proj_bias, frac_bits=self.frac_bits)
                self.block_encoded.append(encoded_block)
            else:
                self.block_encoded.append({})
        if not keep_reference_weights and self.device.type == "cuda":
            torch.cuda.empty_cache()

    def bind_session(self, session: RealMPCSession | None) -> None:
        self.session = session
        self._prepared_online_shapes = set()
        self._layernorm_shares = {}
        if session is None:
            return
        self.frac_bits = int(session.frac_bits)
        self.total_bits = int(session.default_ring_bits)
        self.device = session.device
        self.gelu_config, self._gelu_layer_configs = _load_selected_gelu_bundle(self.gelu_path)
        self.gelu_config = retarget_gelu_config(self.gelu_config, frac_bits=self.frac_bits)
        self._gelu_layer_configs = retarget_gelu_layer_configs(self._gelu_layer_configs, frac_bits=self.frac_bits)
        self.layernorm_config = retarget_layernorm_config(
            load_selected_layernorm_config(self.layernorm_path),
            frac_bits=self.frac_bits,
            ring_bits=self.total_bits,
        )
        self.softmax_config = retarget_softmax_config(RealRadixSoftmaxConfig.default(device=self.device), frac_bits=self.frac_bits)
        self.attn_scale_encoded = int(round((1.0 / math.sqrt(self.head_dim)) * (1 << self.frac_bits)))
        self.attn_scale_shift_bits = _active_attention_scale_shift_bits(
            self.head_dim,
            ring_bits=linear_compute_ring_bits(self.total_bits),
        )
        self._position_ids_cache = {}

    def prepare_static_online_state(self, *, prefix: str = "gpt2") -> None:
        if self.session is None:
            return
        self._prepare_layernorm_shares(prefix=prefix)

    def _position_ids(self, batch: int, seq_len: int) -> torch.Tensor:
        cache_key = (int(batch), int(seq_len))
        cached = self._position_ids_cache.get(cache_key)
        if cached is not None:
            return cached
        pos_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0).expand(batch, -1)
        self._position_ids_cache[cache_key] = pos_ids
        return pos_ids

    def _cache_layernorm_share(self, cache_key: str, *, name: str, prefix: str) -> None:
        if self.session is None or cache_key in self._layernorm_shares:
            return
        self._layernorm_shares[cache_key] = self.session.share_from_cache(
            prefix,
            frac_bits=self.session.frac_bits,
            ring_bits=self.session.default_ring_bits,
            name=name,
            count_preproc=False,
        )

    def _prepare_layernorm_shares(self, *, prefix: str) -> None:
        if self.session is None:
            raise ValueError("layernorm shares require a real MPC session")
        if self.norm_affine_fusion:
            return
        for layer_idx in range(self.n_layer):
            self._cache_layernorm_share(
                f"layer{layer_idx}.ln1.weight",
                name=f"layer{layer_idx}.ln1_weight",
                prefix=f"{prefix}/layer{layer_idx}/ln1_weight",
            )
            self._cache_layernorm_share(
                f"layer{layer_idx}.ln1.bias",
                name=f"layer{layer_idx}.ln1_bias",
                prefix=f"{prefix}/layer{layer_idx}/ln1_bias",
            )
            self._cache_layernorm_share(
                f"layer{layer_idx}.ln2.weight",
                name=f"layer{layer_idx}.ln2_weight",
                prefix=f"{prefix}/layer{layer_idx}/ln2_weight",
            )
            self._cache_layernorm_share(
                f"layer{layer_idx}.ln2.bias",
                name=f"layer{layer_idx}.ln2_bias",
                prefix=f"{prefix}/layer{layer_idx}/ln2_bias",
            )
        self._cache_layernorm_share("ln_f.weight", name="ln_f_weight", prefix=f"{prefix}/ln_f_weight")
        self._cache_layernorm_share("ln_f.bias", name="ln_f_bias", prefix=f"{prefix}/ln_f_bias")

    def _gelu_config_for_layer(self, layer_idx: int) -> dict:
        return self._gelu_layer_configs.get(int(layer_idx), self.gelu_config)

    def _defer_inner_layernorm_final_trunc(self) -> bool:
        if self.session is not None:
            return _defer_inner_layernorm_final_trunc_enabled(
                truncation_mode=self.session.truncation_mode,
                total_bits=self.session.default_ring_bits,
            )
        return _defer_inner_layernorm_final_trunc_enabled(total_bits=self.total_bits)

    def _release_online_prefixes(self, *prefixes: str) -> None:
        if self.session is None or self.online_preproc_mode == "resident":
            return
        self.session.release_preproc(prefixes=prefixes, clear_cuda_cache=False)

    def preload(self, dealer: OfflineDealer, *, input_shape: tuple[int, int], prefix: str = "gpt2") -> None:
        preload_public_gpt2(
            dealer,
            model_dir=self.model_dir,
            input_shape=input_shape,
            gelu_path=self.gelu_path,
            layernorm_path=self.layernorm_path,
            prefix=prefix,
            output_positions=self.output_positions,
        )

    def _token_and_position_embeddings(self, input_ids: torch.Tensor) -> RealSharedTensor:
        input_ids = input_ids.to(self.device, dtype=torch.long)
        batch, seq_len = input_ids.shape
        token_emb = _embedding_lookup_stub_encoded(
            self.session,
            input_ids,
            self.wte_encoded,
            ring_bits=self.session.default_ring_bits,
            frac_bits=self.session.frac_bits,
            name="token_embed",
        )
        pos_ids = self._position_ids(batch, seq_len)
        pos_emb = _embedding_lookup_stub_encoded(
            self.session,
            pos_ids,
            self.wpe_encoded,
            ring_bits=self.session.default_ring_bits,
            frac_bits=self.session.frac_bits,
            name="pos_embed",
        )
        return token_emb + pos_emb

    def prepare_online(self, *, input_shape: tuple[int, int], prefix: str = "gpt2", eager_warm: bool = True) -> None:
        if self.session is None:
            raise ValueError("prepare_online requires a real MPC session")
        cache_key = (prefix, (int(input_shape[0]), int(input_shape[1])))
        if cache_key in self._prepared_online_shapes:
            return
        batch, seq_len = cache_key[1]
        lm_head_positions = seq_len if self.output_positions is None else self.output_positions
        self._prepare_layernorm_shares(prefix=prefix)
        if not eager_warm:
            self._prepared_online_shapes.add(cache_key)
            return
        if self.online_preproc_mode == "layer_stream":
            self._prepared_online_shapes.add(cache_key)
            return
        attn_scores_shape = (batch, self.n_head, seq_len, seq_len)
        attn_scores_preproc_shape = (
            (batch, self.n_head, causal_packed_entry_count(seq_len))
            if active_causal_packed_attention_enabled()
            else attn_scores_shape
        )
        attn_hidden_shape = (batch, seq_len, self.n_embd)
        attn_value_shape = (batch, self.n_head, seq_len, self.head_dim)
        mlp_shape = (batch, seq_len, 4 * self.n_embd)
        use_insecure_plaintext_layernorm = _insecure_plaintext_layernorm_enabled()
        defer_inner_layernorm_final_trunc = self._defer_inner_layernorm_final_trunc()
        if defer_inner_layernorm_final_trunc:
            inner_linear_input_frac_bits = (2 if self.norm_affine_fusion else 3) * self.session.frac_bits
        else:
            inner_linear_input_frac_bits = self.session.frac_bits
        inner_linear_raw_frac_bits = inner_linear_input_frac_bits + self.session.frac_bits
        inner_linear_trunc_bits = inner_linear_raw_frac_bits - self.session.frac_bits
        qk_scale_raw_frac_bits = 2 * self.session.frac_bits if self.attn_scale_shift_bits is not None else 3 * self.session.frac_bits
        qk_scale_trunc_bits = (
            self.session.frac_bits + int(self.attn_scale_shift_bits)
            if self.attn_scale_shift_bits is not None
            else 2 * self.session.frac_bits
        )
        linear_ring_bits = linear_compute_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        linear_inner_ring_bits = linear_intermediate_output_ring_bits(self.session.default_ring_bits)
        linear_terminal_ring_bits = linear_terminal_output_ring_bits(self.session.default_ring_bits)
        for layer_idx in range(self.n_layer):
            if not use_insecure_plaintext_layernorm:
                warm_selected_layernorm(
                    self.session,
                    shape=(batch, seq_len, self.n_embd),
                    layernorm_config=self.layernorm_config,
                    prefix=f"{prefix}/layer{layer_idx}/ln1",
                    ring_bits=self.session.default_ring_bits,
                    frac_bits=self.session.frac_bits,
                    defer_final_trunc=defer_inner_layernorm_final_trunc,
                    fold_affine=self.norm_affine_fusion,
                )
                warm_selected_layernorm(
                    self.session,
                    shape=(batch, seq_len, self.n_embd),
                    layernorm_config=self.layernorm_config,
                    prefix=f"{prefix}/layer{layer_idx}/ln2",
                    ring_bits=self.session.default_ring_bits,
                    frac_bits=self.session.frac_bits,
                    defer_final_trunc=defer_inner_layernorm_final_trunc,
                    fold_affine=self.norm_affine_fusion,
                )
            warm_selected_gelu_q5_k6(
                self.session,
                shape=mlp_shape,
                gelu_config=self._gelu_config_for_layer(layer_idx),
                prefix=f"{prefix}/layer{layer_idx}/gelu",
                ring_bits=linear_inner_ring_bits,
                frac_bits=self.session.frac_bits,
            )
            if self.online_preproc_mode == "resident":
                warm_active_radix_softmax(
                    self.session,
                    shape=attn_scores_shape,
                    config=self.softmax_config,
                    prefix=f"{prefix}/layer{layer_idx}/softmax",
                )
            _warm_truncation_modes(
                self.session,
                f"{prefix}/layer{layer_idx}/qkv_trunc",
                (batch, seq_len, 3 * self.n_embd),
                input_ring_bits=norm_input_linear_ring_bits,
                output_ring_bits=linear_inner_ring_bits,
                frac_bits=inner_linear_raw_frac_bits,
                out_frac_bits=self.session.frac_bits,
                trunc_bits=inner_linear_trunc_bits,
                digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
            )
            _warm_truncation_modes(
                self.session,
                f"{prefix}/layer{layer_idx}/qk/scale_trunc",
                attn_scores_preproc_shape,
                input_ring_bits=linear_ring_bits,
                output_ring_bits=linear_inner_ring_bits,
                frac_bits=qk_scale_raw_frac_bits,
                out_frac_bits=self.session.frac_bits,
                trunc_bits=qk_scale_trunc_bits,
                digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
            )
            _warm_truncation_modes(
                self.session,
                f"{prefix}/layer{layer_idx}/pv/trunc",
                attn_value_shape,
                input_ring_bits=linear_ring_bits,
                output_ring_bits=linear_inner_ring_bits,
                frac_bits=2 * self.session.frac_bits,
                out_frac_bits=self.session.frac_bits,
                trunc_bits=self.session.frac_bits,
                digit_bits=ATTN_VALUE_TRUNC_DIGIT_BITS,
            )
            _warm_truncation_modes(
                self.session,
                f"{prefix}/layer{layer_idx}/attn_proj_trunc",
                attn_hidden_shape,
                input_ring_bits=linear_ring_bits,
                output_ring_bits=self.session.default_ring_bits,
                frac_bits=2 * self.session.frac_bits,
                out_frac_bits=self.session.frac_bits,
                trunc_bits=self.session.frac_bits,
                digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
            )
            _warm_truncation_modes(
                self.session,
                f"{prefix}/layer{layer_idx}/mlp_fc_trunc",
                mlp_shape,
                input_ring_bits=norm_input_linear_ring_bits,
                output_ring_bits=linear_inner_ring_bits,
                frac_bits=inner_linear_raw_frac_bits,
                out_frac_bits=self.session.frac_bits,
                trunc_bits=inner_linear_trunc_bits,
                digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
            )
            _warm_truncation_modes(
                self.session,
                f"{prefix}/layer{layer_idx}/mlp_proj_trunc",
                attn_hidden_shape,
                input_ring_bits=linear_ring_bits,
                output_ring_bits=self.session.default_ring_bits,
                frac_bits=2 * self.session.frac_bits,
                out_frac_bits=self.session.frac_bits,
                trunc_bits=self.session.frac_bits,
                digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
            )
        if not use_insecure_plaintext_layernorm:
            warm_selected_layernorm(
                self.session,
                shape=(batch, seq_len, self.n_embd),
                layernorm_config=self.layernorm_config,
                prefix=f"{prefix}/ln_f",
                ring_bits=self.session.default_ring_bits,
                frac_bits=self.session.frac_bits,
                fold_affine=self.norm_affine_fusion,
            )
        _warm_truncation_modes(
            self.session,
            f"{prefix}/lm_head_trunc",
            (batch, lm_head_positions, self.vocab_size),
            input_ring_bits=linear_ring_bits,
            output_ring_bits=linear_terminal_ring_bits,
            frac_bits=2 * self.session.frac_bits,
            out_frac_bits=self.session.frac_bits,
            trunc_bits=self.session.frac_bits,
            digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        )
        self._prepared_online_shapes.add(cache_key)

    def _forward_attention_layer(
        self,
        x: RealSharedTensor,
        block_enc: dict[str, torch.Tensor],
        *,
        batch: int,
        seq_len: int,
        layer_idx: int,
        prefix: str,
    ) -> RealSharedTensor:
        residual = x
        inner_ring_bits = linear_intermediate_output_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        with _session_timed(self.session, f"model/layer{layer_idx}/attn_total"):
            with _session_timed(self.session, f"model/layer{layer_idx}/ln1"):
                if _insecure_plaintext_layernorm_enabled():
                    x_norm = _pi_layer_norm_insecure_plaintext(
                        self.session,
                        x,
                        self._layernorm_shares[f"layer{layer_idx}.ln1.weight"],
                        self._layernorm_shares[f"layer{layer_idx}.ln1.bias"],
                        layernorm_config=self.layernorm_config,
                        name=f"layer{layer_idx}.ln1",
                    )
                else:
                    x_norm = pi_layer_norm_selected(
                        self.session,
                        x,
                        None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln1.weight"],
                        None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln1.bias"],
                        layernorm_config=self.layernorm_config,
                        prefix=f"{prefix}/layer{layer_idx}/ln1",
                        eps=self.layer_norm_epsilon,
                        name=f"layer{layer_idx}.ln1",
                        defer_final_trunc=self._defer_inner_layernorm_final_trunc(),
                        fold_affine=self.norm_affine_fusion,
                    )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/ln1_out", x_norm)
            with _session_timed(self.session, f"model/layer{layer_idx}/qkv"):
                qkv = _matmul_public(
                    x_norm,
                    block_enc["attn_c_attn_weight"],
                    prefix=f"{prefix}/layer{layer_idx}/qkv_trunc",
                    bias_encoded=block_enc["attn_c_attn_bias"],
                    compute_ring_bits=norm_input_linear_ring_bits,
                    output_ring_bits=inner_ring_bits,
                    name=f"layer{layer_idx}.qkv",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/qkv_out", qkv)
            q = qkv[:, :, : self.n_embd].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            k = qkv[:, :, self.n_embd : 2 * self.n_embd].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            v = qkv[:, :, 2 * self.n_embd :].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

            with _session_timed(self.session, f"model/layer{layer_idx}/qk_scores"):
                scores = _attn_scores(
                    self.session,
                    q,
                    k.transpose(-1, -2),
                    prefix=f"{prefix}/layer{layer_idx}/qk",
                    scale_encoded=self.attn_scale_encoded,
                    scale_shift_bits=self.attn_scale_shift_bits,
                    name=f"layer{layer_idx}.scores",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/scores_out", scores)
            with _session_timed(self.session, f"model/layer{layer_idx}/softmax"):
                probs = pi_active_radix_softmax_causal_square(
                    self.session,
                    scores,
                    config=self.softmax_config,
                    prefix=f"{prefix}/layer{layer_idx}/softmax",
                    name=f"layer{layer_idx}.softmax",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/softmax_out", probs)
            with _session_timed(self.session, f"model/layer{layer_idx}/attn_context"):
                attn_out = _attn_context(
                    self.session,
                    probs,
                    v,
                    prefix=f"{prefix}/layer{layer_idx}/pv",
                    name=f"layer{layer_idx}.attn_out",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/attn_context_out", attn_out)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch, seq_len, self.n_embd)
            with _session_timed(self.session, f"model/layer{layer_idx}/attn_proj"):
                attn_out = _matmul_public(
                    attn_out,
                    block_enc["attn_c_proj_weight"],
                    prefix=f"{prefix}/layer{layer_idx}/attn_proj_trunc",
                    bias_encoded=block_enc["attn_c_proj_bias"],
                    output_ring_bits=self.session.default_ring_bits,
                    name=f"layer{layer_idx}.attn_proj",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/attn_proj_out", attn_out)
            out = residual + attn_out
            _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/attn_residual_out", out)
            return out

    def _forward_mlp_layer(
        self,
        x: RealSharedTensor,
        block_enc: dict[str, torch.Tensor],
        *,
        layer_idx: int,
        prefix: str,
    ) -> RealSharedTensor:
        residual = x
        inner_ring_bits = linear_intermediate_output_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        with _session_timed(self.session, f"model/layer{layer_idx}/mlp_total"):
            with _session_timed(self.session, f"model/layer{layer_idx}/ln2"):
                if _insecure_plaintext_layernorm_enabled():
                    x_norm = _pi_layer_norm_insecure_plaintext(
                        self.session,
                        x,
                        self._layernorm_shares[f"layer{layer_idx}.ln2.weight"],
                        self._layernorm_shares[f"layer{layer_idx}.ln2.bias"],
                        layernorm_config=self.layernorm_config,
                        name=f"layer{layer_idx}.ln2",
                    )
                else:
                    x_norm = pi_layer_norm_selected(
                        self.session,
                        x,
                        None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln2.weight"],
                        None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln2.bias"],
                        layernorm_config=self.layernorm_config,
                        prefix=f"{prefix}/layer{layer_idx}/ln2",
                        eps=self.layer_norm_epsilon,
                        name=f"layer{layer_idx}.ln2",
                        defer_final_trunc=self._defer_inner_layernorm_final_trunc(),
                        fold_affine=self.norm_affine_fusion,
                    )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/ln2_out", x_norm)
            with _session_timed(self.session, f"model/layer{layer_idx}/mlp_fc"):
                mlp_in = _matmul_public(
                    x_norm,
                    block_enc["mlp_c_fc_weight"],
                    prefix=f"{prefix}/layer{layer_idx}/mlp_fc_trunc",
                    bias_encoded=block_enc["mlp_c_fc_bias"],
                    compute_ring_bits=norm_input_linear_ring_bits,
                    output_ring_bits=inner_ring_bits,
                    name=f"layer{layer_idx}.mlp_in",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/mlp_in_out", mlp_in)
            with _session_timed(self.session, f"model/layer{layer_idx}/gelu"):
                mlp_act = pi_gelu_selected_q5_k6(
                    self.session,
                    mlp_in,
                    gelu_config=self._gelu_config_for_layer(layer_idx),
                    prefix=f"{prefix}/layer{layer_idx}/gelu",
                    name=f"layer{layer_idx}.gelu",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/gelu_out", mlp_act)
            with _session_timed(self.session, f"model/layer{layer_idx}/mlp_proj"):
                mlp_out = _matmul_public(
                    mlp_act,
                    block_enc["mlp_c_proj_weight"],
                    prefix=f"{prefix}/layer{layer_idx}/mlp_proj_trunc",
                    bias_encoded=block_enc["mlp_c_proj_bias"],
                    output_ring_bits=self.session.default_ring_bits,
                    name=f"layer{layer_idx}.mlp_out",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/mlp_proj_out", mlp_out)
            out = residual + mlp_out
            _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/mlp_residual_out", out)
            return out

    def forward(self, input_ids: torch.Tensor, *, prefix: str = "gpt2", output_positions: int | None = None) -> RealSharedTensor:
        if self.session is None:
            raise ValueError("forward requires a real MPC session")
        with _session_timed(self.session, "model/embeddings"):
            x = self._token_and_position_embeddings(input_ids)
        batch, seq_len = input_ids.shape

        for layer_idx, block_enc in enumerate(self.block_encoded):
            with _session_timed(self.session, f"model/layer{layer_idx}/total"):
                x = self._forward_attention_layer(x, block_enc, batch=batch, seq_len=seq_len, layer_idx=layer_idx, prefix=prefix)
                if self.online_preproc_mode == "layer_stream":
                    self._release_online_prefixes(
                        f"{prefix}/layer{layer_idx}/ln1",
                        f"{prefix}/layer{layer_idx}/qkv_trunc",
                        f"{prefix}/layer{layer_idx}/qk",
                        f"{prefix}/layer{layer_idx}/pv",
                        f"{prefix}/layer{layer_idx}/softmax",
                        f"{prefix}/layer{layer_idx}/attn_proj_trunc",
                    )
                elif self.online_preproc_mode == "softmax_stream":
                    self._release_online_prefixes(f"{prefix}/layer{layer_idx}/softmax")
                x = self._forward_mlp_layer(x, block_enc, layer_idx=layer_idx, prefix=prefix)
                if self.online_preproc_mode == "layer_stream":
                    self._release_online_prefixes(
                        f"{prefix}/layer{layer_idx}/ln2",
                        f"{prefix}/layer{layer_idx}/gelu",
                        f"{prefix}/layer{layer_idx}/mlp_fc_trunc",
                        f"{prefix}/layer{layer_idx}/mlp_proj_trunc",
                    )

        with _session_timed(self.session, "model/final_ln_f"):
            if _insecure_plaintext_layernorm_enabled():
                x = _pi_layer_norm_insecure_plaintext(
                    self.session,
                    x,
                    self._layernorm_shares["ln_f.weight"],
                    self._layernorm_shares["ln_f.bias"],
                    layernorm_config=self.layernorm_config,
                    name="ln_f",
                )
            else:
                x = pi_layer_norm_selected(
                    self.session,
                    x,
                    None if self.norm_affine_fusion else self._layernorm_shares["ln_f.weight"],
                    None if self.norm_affine_fusion else self._layernorm_shares["ln_f.bias"],
                    layernorm_config=self.layernorm_config,
                    prefix=f"{prefix}/ln_f",
                    eps=self.layer_norm_epsilon,
                    name="ln_f",
                    fold_affine=self.norm_affine_fusion,
                )
        effective_output_positions = self.output_positions if output_positions is None else int(output_positions)
        lm_head_input = x if effective_output_positions is None else x[:, -effective_output_positions:, :]
        with _session_timed(self.session, "model/lm_head"):
            logits = _matmul_public(
                lm_head_input,
                self.lm_head_weight_encoded,
                prefix=f"{prefix}/lm_head_trunc",
                bias_encoded=self.lm_head_bias_encoded,
                output_ring_bits=linear_terminal_output_ring_bits(self.session.default_ring_bits),
                name="lm_head",
            )
        if self.online_preproc_mode == "layer_stream":
            self._release_online_prefixes(f"{prefix}/ln_f", f"{prefix}/lm_head_trunc")
        return logits

    def forward_reference_encoded(self, input_ids: torch.Tensor, *, output_positions: int | None = None) -> torch.Tensor:
        if not self.has_reference_weights:
            raise ValueError("forward_reference_encoded requires a reference model initialized without an MPC session")
        input_ids = input_ids.to(self.device, dtype=torch.long)
        batch, seq_len = input_ids.shape
        positions = self._position_ids(batch, seq_len)
        x_fp = self.wte_encoded[input_ids] + self.wpe_encoded[positions]
        ring_bits = self.total_bits
        frac_bits = self.frac_bits
        defer_inner_layernorm_final_trunc = self._defer_inner_layernorm_final_trunc()

        for layer_idx, (block, block_enc) in enumerate(zip(self.blocks, self.block_encoded)):
            residual = x_fp
            ln1_weight = _encode_public_tensor(block.ln_1_weight, frac_bits=frac_bits)
            ln1_bias = _encode_public_tensor(block.ln_1_bias, frac_bits=frac_bits)
            if self.norm_affine_fusion:
                x_norm = (
                    eval_selected_layernorm_core_raw(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
                    if defer_inner_layernorm_final_trunc
                    else eval_selected_layernorm_core(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
                )
                qkv = _public_linear_plain(
                    x_norm,
                    block_enc["attn_c_attn_weight"].to(self.device),
                    block_enc["attn_c_attn_bias"].to(self.device),
                    ring_bits=ring_bits,
                    frac_bits=frac_bits,
                    input_frac_bits=2 * frac_bits if defer_inner_layernorm_final_trunc else frac_bits,
                    out_frac_bits=frac_bits,
                )
            elif defer_inner_layernorm_final_trunc:
                x_norm = _eval_selected_layernorm_deferred_q36_plain(
                    x_fp,
                    ln1_weight,
                    ln1_bias,
                    layernorm_config=self.layernorm_config,
                    total_bits=ring_bits,
                )
                qkv = _public_linear_plain(
                    x_norm,
                    block_enc["attn_c_attn_weight"].to(self.device),
                    block_enc["attn_c_attn_bias"].to(self.device),
                    ring_bits=ring_bits,
                    frac_bits=frac_bits,
                    input_frac_bits=3 * frac_bits,
                    out_frac_bits=frac_bits,
                )
            else:
                x_norm = eval_selected_layernorm(
                    x_fp,
                    ln1_weight,
                    ln1_bias,
                    layernorm_config=self.layernorm_config,
                    total_bits=ring_bits,
                )
                qkv = _public_linear_plain(x_norm, block_enc["attn_c_attn_weight"].to(self.device), block_enc["attn_c_attn_bias"].to(self.device), ring_bits=ring_bits, frac_bits=frac_bits)
            q = qkv[:, :, : self.n_embd].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            k = qkv[:, :, self.n_embd : 2 * self.n_embd].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            v = qkv[:, :, 2 * self.n_embd :].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

            scores_raw = int_matmul(q, k.transpose(-1, -2))
            scores_fp = _scale_attention_scores_plain(
                scores_raw,
                scale_encoded=self.attn_scale_encoded,
                scale_shift_bits=self.attn_scale_shift_bits,
                frac_bits=frac_bits,
                ring_bits=ring_bits,
                device=self.device,
            )
            probs_fp = _radix_softmax_causal_square_plain(scores_fp, self.softmax_config)
            attn_out_raw = int_matmul(probs_fp, v)
            attn_out = wrap_signed(ars_shift(attn_out_raw, frac_bits), ring_bits, device=self.device)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch, seq_len, self.n_embd)
            attn_out = _public_linear_plain(attn_out, block_enc["attn_c_proj_weight"].to(self.device), block_enc["attn_c_proj_bias"].to(self.device), ring_bits=ring_bits, frac_bits=frac_bits)
            x_fp = wrap_signed(residual + attn_out, ring_bits, device=self.device)

            residual = x_fp
            ln2_weight = _encode_public_tensor(block.ln_2_weight, frac_bits=frac_bits)
            ln2_bias = _encode_public_tensor(block.ln_2_bias, frac_bits=frac_bits)
            if self.norm_affine_fusion:
                x_norm = (
                    eval_selected_layernorm_core_raw(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
                    if defer_inner_layernorm_final_trunc
                    else eval_selected_layernorm_core(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
                )
                mlp_in = _public_linear_plain(
                    x_norm,
                    block_enc["mlp_c_fc_weight"].to(self.device),
                    block_enc["mlp_c_fc_bias"].to(self.device),
                    ring_bits=ring_bits,
                    frac_bits=frac_bits,
                    input_frac_bits=2 * frac_bits if defer_inner_layernorm_final_trunc else frac_bits,
                    out_frac_bits=frac_bits,
                )
            elif defer_inner_layernorm_final_trunc:
                x_norm = _eval_selected_layernorm_deferred_q36_plain(
                    x_fp,
                    ln2_weight,
                    ln2_bias,
                    layernorm_config=self.layernorm_config,
                    total_bits=ring_bits,
                )
                mlp_in = _public_linear_plain(
                    x_norm,
                    block_enc["mlp_c_fc_weight"].to(self.device),
                    block_enc["mlp_c_fc_bias"].to(self.device),
                    ring_bits=ring_bits,
                    frac_bits=frac_bits,
                    input_frac_bits=3 * frac_bits,
                    out_frac_bits=frac_bits,
                )
            else:
                x_norm = eval_selected_layernorm(
                    x_fp,
                    ln2_weight,
                    ln2_bias,
                    layernorm_config=self.layernorm_config,
                    total_bits=ring_bits,
                )
                mlp_in = _public_linear_plain(x_norm, block_enc["mlp_c_fc_weight"].to(self.device), block_enc["mlp_c_fc_bias"].to(self.device), ring_bits=ring_bits, frac_bits=frac_bits)
            mlp_act = eval_quantized_centered_quadratic_gelu(
                mlp_in,
                gelu_config=self._gelu_config_for_layer(layer_idx),
                total_bits=ring_bits,
            )
            mlp_out = _public_linear_plain(mlp_act, block_enc["mlp_c_proj_weight"].to(self.device), block_enc["mlp_c_proj_bias"].to(self.device), ring_bits=ring_bits, frac_bits=frac_bits)
            x_fp = wrap_signed(residual + mlp_out, ring_bits, device=self.device)

        if self.norm_affine_fusion:
            x_fp = eval_selected_layernorm_core(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
        else:
            x_fp = eval_selected_layernorm(
                x_fp,
                _encode_public_tensor(self.ln_f_weight, frac_bits=frac_bits),
                _encode_public_tensor(self.ln_f_bias, frac_bits=frac_bits),
                layernorm_config=self.layernorm_config,
                total_bits=ring_bits,
            )
        effective_output_positions = self.output_positions if output_positions is None else int(output_positions)
        lm_head_input = x_fp if effective_output_positions is None else x_fp[:, -effective_output_positions:, :]
        return _public_linear_plain(lm_head_input, self.lm_head_weight_encoded.to(self.device), self.lm_head_bias_encoded, ring_bits=ring_bits, frac_bits=frac_bits)

    def forward_reference_prefix_encoded(self, input_ids: torch.Tensor, *, stop_after_layer: int) -> torch.Tensor:
        if not self.has_reference_weights:
            raise ValueError("forward_reference_prefix_encoded requires a reference model initialized without an MPC session")
        input_ids = input_ids.to(self.device, dtype=torch.long)
        batch, seq_len = input_ids.shape
        positions = self._position_ids(batch, seq_len)
        x_fp = self.wte_encoded[input_ids] + self.wpe_encoded[positions]
        ring_bits = self.total_bits
        frac_bits = self.frac_bits
        defer_inner_layernorm_final_trunc = self._defer_inner_layernorm_final_trunc()

        stop_after_layer = int(stop_after_layer)
        for layer_idx, (block, block_enc) in enumerate(zip(self.blocks, self.block_encoded)):
            residual = x_fp
            ln1_weight = _encode_public_tensor(block.ln_1_weight, frac_bits=frac_bits)
            ln1_bias = _encode_public_tensor(block.ln_1_bias, frac_bits=frac_bits)
            if self.norm_affine_fusion:
                x_norm = (
                    eval_selected_layernorm_core_raw(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
                    if defer_inner_layernorm_final_trunc
                    else eval_selected_layernorm_core(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
                )
            elif defer_inner_layernorm_final_trunc:
                x_norm = _eval_selected_layernorm_deferred_q36_plain(
                    x_fp,
                    ln1_weight,
                    ln1_bias,
                    layernorm_config=self.layernorm_config,
                    total_bits=ring_bits,
                )
            else:
                x_norm = eval_selected_layernorm(
                    x_fp,
                    ln1_weight,
                    ln1_bias,
                    layernorm_config=self.layernorm_config,
                    total_bits=ring_bits,
                )
            qkv = _public_linear_plain(
                x_norm,
                block_enc["attn_c_attn_weight"].to(self.device),
                block_enc["attn_c_attn_bias"].to(self.device),
                ring_bits=ring_bits,
                frac_bits=frac_bits,
                input_frac_bits=(2 if self.norm_affine_fusion else 3) * frac_bits if defer_inner_layernorm_final_trunc else frac_bits,
                out_frac_bits=frac_bits,
            )
            q = qkv[:, :, : self.n_embd].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            k = qkv[:, :, self.n_embd : 2 * self.n_embd].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            v = qkv[:, :, 2 * self.n_embd :].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

            scores_raw = int_matmul(q, k.transpose(-1, -2))
            scores_fp = _scale_attention_scores_plain(
                scores_raw,
                scale_encoded=self.attn_scale_encoded,
                scale_shift_bits=self.attn_scale_shift_bits,
                frac_bits=frac_bits,
                ring_bits=ring_bits,
                device=self.device,
            )
            probs_fp = _radix_softmax_causal_square_plain(scores_fp, self.softmax_config)
            attn_out_raw = int_matmul(probs_fp, v)
            attn_out = wrap_signed(ars_shift(attn_out_raw, frac_bits), ring_bits, device=self.device)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch, seq_len, self.n_embd)
            attn_out = _public_linear_plain(
                attn_out,
                block_enc["attn_c_proj_weight"].to(self.device),
                block_enc["attn_c_proj_bias"].to(self.device),
                ring_bits=ring_bits,
                frac_bits=frac_bits,
            )
            x_fp = wrap_signed(residual + attn_out, ring_bits, device=self.device)

            residual = x_fp
            ln2_weight = _encode_public_tensor(block.ln_2_weight, frac_bits=frac_bits)
            ln2_bias = _encode_public_tensor(block.ln_2_bias, frac_bits=frac_bits)
            if self.norm_affine_fusion:
                x_norm = (
                    eval_selected_layernorm_core_raw(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
                    if defer_inner_layernorm_final_trunc
                    else eval_selected_layernorm_core(x_fp, layernorm_config=self.layernorm_config, total_bits=ring_bits)
                )
            elif defer_inner_layernorm_final_trunc:
                x_norm = _eval_selected_layernorm_deferred_q36_plain(
                    x_fp,
                    ln2_weight,
                    ln2_bias,
                    layernorm_config=self.layernorm_config,
                    total_bits=ring_bits,
                )
            else:
                x_norm = eval_selected_layernorm(
                    x_fp,
                    ln2_weight,
                    ln2_bias,
                    layernorm_config=self.layernorm_config,
                    total_bits=ring_bits,
                )
            mlp_in = _public_linear_plain(
                x_norm,
                block_enc["mlp_c_fc_weight"].to(self.device),
                block_enc["mlp_c_fc_bias"].to(self.device),
                ring_bits=ring_bits,
                frac_bits=frac_bits,
                input_frac_bits=(2 if self.norm_affine_fusion else 3) * frac_bits if defer_inner_layernorm_final_trunc else frac_bits,
                out_frac_bits=frac_bits,
            )
            mlp_act = eval_quantized_centered_quadratic_gelu(
                mlp_in,
                gelu_config=self._gelu_config_for_layer(layer_idx),
                total_bits=ring_bits,
            )
            mlp_out = _public_linear_plain(
                mlp_act,
                block_enc["mlp_c_proj_weight"].to(self.device),
                block_enc["mlp_c_proj_bias"].to(self.device),
                ring_bits=ring_bits,
                frac_bits=frac_bits,
            )
            x_fp = wrap_signed(residual + mlp_out, ring_bits, device=self.device)
            if layer_idx >= stop_after_layer:
                return x_fp
        return x_fp


class RealPrivateGPT2LM(RealPublicGPT2LM):
    """
    GPT-2 path with secret-shared linear weights and affine parameters.

    Security status:
    - token and position embeddings are gathered from secret-shared tables using
      clear benchmark indices; this preserves model secrecy but still reveals
      the access pattern
    - LayerNorm, GeLU, softmax, QK^T, and P@V are secret-shared computations
      backed by generic preprocessing
    - fixed linear layers use the strict secret-shared fixed-weight path, which
      pre-opens the masked right operand offline under generic Beaver
      preprocessing; the legacy `model_owner_preproc` mode remains available
      only as a separate non-mainline experiment
    """

    def __init__(self, *args, **kwargs) -> None:
        session = args[0] if args else kwargs.get("session")
        owner_rank = private_linear_owner_rank()
        mode = private_linear_mode_name()
        load_fixed_linear_weights = (
            session is not None
            and mode == "model_owner_preproc"
            and int(session.rank) == int(owner_rank)
        )
        required_tensor_names: set[str] = set()
        if load_fixed_linear_weights:
            required_tensor_names.add("transformer.wte.weight")
            if _norm_affine_fusion_enabled() and not _insecure_plaintext_layernorm_enabled():
                required_tensor_names.update({"transformer.ln_f.weight", "transformer.ln_f.bias"})
            model_dir = Path(kwargs.get("model_dir", DEFAULT_MODEL_DIR))
            model_config = json.loads((model_dir / "config.json").read_text())
            n_layer = int(model_config["n_layer"])
            for idx in range(n_layer):
                base = f"transformer.h.{idx}"
                required_tensor_names.update(
                    {
                        f"{base}.attn.c_attn.weight",
                        f"{base}.attn.c_proj.weight",
                        f"{base}.mlp.c_fc.weight",
                        f"{base}.mlp.c_proj.weight",
                    }
                )
                if _norm_affine_fusion_enabled() and not _insecure_plaintext_layernorm_enabled():
                    required_tensor_names.update(
                        {
                            f"{base}.ln_1.weight",
                            f"{base}.ln_1.bias",
                            f"{base}.attn.c_attn.bias",
                            f"{base}.ln_2.weight",
                            f"{base}.ln_2.bias",
                            f"{base}.mlp.c_fc.bias",
                        }
                    )
        kwargs.setdefault("load_fixed_linear_weights", load_fixed_linear_weights)
        kwargs.setdefault("required_tensor_names", required_tensor_names)
        super().__init__(*args, **kwargs)
        self._model_shares: dict[str, RealSharedTensor] = {}
        self.private_linear_mode = mode
        self.private_linear_owner_rank = int(owner_rank)
        self._model_owner_preproc_generator = torch.Generator()
        self._model_owner_preproc_generator.manual_seed(20260411)

    def bind_session(self, session: RealMPCSession | None) -> None:
        super().bind_session(session)
        self._model_shares = {}

    def _cache_model_share(self, cache_key: str, *, prefix: str, name: str) -> None:
        if self.session is None or cache_key in self._model_shares:
            return
        self._model_shares[cache_key] = self.session.share_from_cache(
            prefix,
            frac_bits=self.session.frac_bits,
            ring_bits=self.session.default_ring_bits,
            name=name,
            count_preproc=False,
        )

    def _prepare_model_shares(self, *, prefix: str) -> None:
        if self.session is None:
            raise ValueError("model shares require a real MPC session")
        self._cache_model_share("wte", prefix=f"{prefix}/wte", name="wte")
        self._cache_model_share("wpe", prefix=f"{prefix}/wpe", name="wpe")
        if not _use_model_owner_linear_for_prefix(f"{prefix}/lm_head/matmul"):
            self._cache_model_share("lm_head_weight", prefix=f"{prefix}/lm_head_weight", name="lm_head_weight")
        if self.norm_affine_fusion:
            self._cache_model_share("lm_head_bias", prefix=f"{prefix}/lm_head_bias", name="lm_head_bias")
        for layer_idx in range(self.n_layer):
            base = f"{prefix}/layer{layer_idx}"
            suffixes = [
                "attn_c_attn_bias",
                "attn_c_proj_bias",
                "mlp_c_fc_bias",
                "mlp_c_proj_bias",
            ]
            for suffix, matmul_name in (
                ("attn_c_attn_weight", "qkv"),
                ("attn_c_proj_weight", "attn_proj"),
                ("mlp_c_fc_weight", "mlp_fc"),
                ("mlp_c_proj_weight", "mlp_proj"),
            ):
                if not _use_model_owner_linear_for_prefix(f"{base}/{matmul_name}/matmul"):
                    suffixes.append(suffix)
            for suffix in suffixes:
                self._cache_model_share(f"layer{layer_idx}.{suffix}", prefix=f"{base}/{suffix}", name=f"layer{layer_idx}.{suffix}")

    def prepare_static_online_state(self, *, prefix: str = "gpt2") -> None:
        if self.session is None:
            return
        self._prepare_model_shares(prefix=prefix)
        super().prepare_static_online_state(prefix=prefix)

    def _model_owner_preproc_specs(self, *, prefix: str, input_shape: tuple[int, int]) -> list[dict[str, object]]:
        if self.session is None:
            raise ValueError("model-owner preprocessing requires a real MPC session")
        batch, seq_len = int(input_shape[0]), int(input_shape[1])
        hidden_flat = (batch * seq_len, self.n_embd)
        mlp_flat = (batch * seq_len, 4 * self.n_embd)
        lm_head_positions = seq_len if self.output_positions is None else int(self.output_positions)
        specs: list[dict[str, object]] = []
        for layer_idx in range(self.n_layer):
            layer_prefix = f"{prefix}/layer{layer_idx}"
            block_enc = self.block_encoded[layer_idx] if layer_idx < len(self.block_encoded) else {}
            for matmul_name, left_shape, output_dim, weight_key in (
                ("qkv", hidden_flat, 3 * self.n_embd, "attn_c_attn_weight"),
                ("attn_proj", hidden_flat, self.n_embd, "attn_c_proj_weight"),
                ("mlp_fc", hidden_flat, 4 * self.n_embd, "mlp_c_fc_weight"),
                ("mlp_proj", mlp_flat, self.n_embd, "mlp_c_proj_weight"),
            ):
                preproc_key = f"{layer_prefix}/{matmul_name}/matmul"
                if not _use_model_owner_linear_for_prefix(preproc_key):
                    continue
                specs.append(
                    {
                        "preproc_key": preproc_key,
                        "left_shape": tuple(left_shape),
                        "output_shape": (int(left_shape[0]), int(output_dim)),
                        "weight_encoded": block_enc.get(weight_key),
                    }
                )
        lm_head_preproc_key = f"{prefix}/lm_head/matmul"
        if _use_model_owner_linear_for_prefix(lm_head_preproc_key):
            specs.append(
                {
                    "preproc_key": lm_head_preproc_key,
                    "left_shape": (batch * lm_head_positions, self.n_embd),
                    "output_shape": (batch * lm_head_positions, self.vocab_size),
                    "weight_encoded": self.lm_head_weight_encoded,
                }
            )
        return specs

    def _secret_shared_static_right_specs(self, *, prefix: str, input_shape: tuple[int, int]) -> list[dict[str, object]]:
        if self.session is None:
            raise ValueError("fixed-weight preprocessing requires a real MPC session")
        self._prepare_model_shares(prefix=prefix)
        del input_shape
        specs: list[dict[str, object]] = []
        for layer_idx in range(self.n_layer):
            layer_prefix = f"{prefix}/layer{layer_idx}"
            for matmul_name, weight_key in (
                ("qkv", f"layer{layer_idx}.attn_c_attn_weight"),
                ("attn_proj", f"layer{layer_idx}.attn_c_proj_weight"),
                ("mlp_fc", f"layer{layer_idx}.mlp_c_fc_weight"),
                ("mlp_proj", f"layer{layer_idx}.mlp_c_proj_weight"),
            ):
                specs.append(
                    {
                        "preproc_key": f"{layer_prefix}/{matmul_name}/matmul",
                        "weight_shared": self._model_shares[weight_key],
                    }
                )
        specs.append(
            {
                "preproc_key": f"{prefix}/lm_head/matmul",
                "weight_shared": self._model_shares["lm_head_weight"],
            }
        )
        return specs

    def _prepare_offline_model_owner_private_linears(self, *, prefix: str, input_shape: tuple[int, int]) -> None:
        if self.session is None:
            return
        if self.session.world_size != 2:
            raise ValueError("model_owner_preproc currently requires world_size=2")
        if variable_linear_ring_enabled(self.session.default_ring_bits):
            raise ValueError("variable linear rings are not supported with model_owner_preproc")
        cache_key = ("private_model_owner_linear_preproc", str(prefix), tuple(int(dim) for dim in input_shape))
        if cache_key in self.session.object_cache:
            return
        specs = self._model_owner_preproc_specs(prefix=prefix, input_shape=input_shape)
        if not specs:
            self.session.object_cache[cache_key] = True
            return
        ring_bits = int(self.session.default_ring_bits)
        total_payload_values = sum(
            int(math.prod(spec["left_shape"])) + int(math.prod(spec["output_shape"]))
            for spec in specs
        )
        sender_payload: torch.Tensor | None = None
        local_shares: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.session.rank == self.private_linear_owner_rank:
            sender_payload = torch.empty(total_payload_values, dtype=torch.int64, device=self.device)
            offset = 0
            for spec in specs:
                preproc_key = str(spec["preproc_key"])
                left_shape = tuple(int(dim) for dim in spec["left_shape"])
                output_shape = tuple(int(dim) for dim in spec["output_shape"])
                weight_encoded = spec["weight_encoded"]
                if weight_encoded is None:
                    raise ValueError(f"missing owner-side fixed weight for {preproc_key}")
                weight_tensor = weight_encoded.to(self.device, dtype=torch.int64)
                a_full = wrap_signed(
                    _random_unsigned(left_shape, ring_bits, generator=self._model_owner_preproc_generator, device=self.device),
                    ring_bits,
                    device=self.device,
                )
                recv_a = wrap_signed(
                    _random_unsigned(left_shape, ring_bits, generator=self._model_owner_preproc_generator, device=self.device),
                    ring_bits,
                    device=self.device,
                )
                own_a = wrap_signed(a_full - recv_a, ring_bits, device=self.device)
                base_full = wrap_signed(int_matmul(a_full, weight_tensor), ring_bits, device=self.device)
                recv_base = wrap_signed(
                    _random_unsigned(output_shape, ring_bits, generator=self._model_owner_preproc_generator, device=self.device),
                    ring_bits,
                    device=self.device,
                )
                own_base = wrap_signed(base_full - recv_base, ring_bits, device=self.device)
                local_shares[preproc_key] = (own_a, own_base)
                recv_a_flat = recv_a.reshape(-1)
                recv_base_flat = recv_base.reshape(-1)
                sender_payload[offset : offset + recv_a_flat.numel()] = recv_a_flat
                offset += recv_a_flat.numel()
                sender_payload[offset : offset + recv_base_flat.numel()] = recv_base_flat
                offset += recv_base_flat.numel()
        received_payload = self.session.broadcast_int64_tensor(
            sender_payload,
            src=self.private_linear_owner_rank,
            shape=(total_payload_values,),
            label="offline_private_linears/model_owner_preproc",
        )
        offset = 0
        for spec in specs:
            preproc_key = str(spec["preproc_key"])
            left_shape = tuple(int(dim) for dim in spec["left_shape"])
            output_shape = tuple(int(dim) for dim in spec["output_shape"])
            a_count = int(math.prod(left_shape))
            base_count = int(math.prod(output_shape))
            if self.session.rank == self.private_linear_owner_rank:
                local_a, local_base = local_shares[preproc_key]
            else:
                local_a = received_payload[offset : offset + a_count].reshape(left_shape).contiguous()
                local_base = received_payload[offset + a_count : offset + a_count + base_count].reshape(output_shape).contiguous()
            offset += a_count + base_count
            self.session.preproc_cache.set(f"{preproc_key}/a", local_a, ring_bits=ring_bits)
            self.session.preproc_cache.set(f"{preproc_key}/base", local_base, ring_bits=ring_bits)
            self.session.prepare_model_owner_matmul_preproc(
                preproc_key=preproc_key,
                right_frac_bits=self.session.frac_bits,
            )
            if self.online_preproc_mode != "resident":
                self.session.release_preproc(prefixes=(preproc_key,), clear_cuda_cache=False)
        self.session.record_cost(
            "offline_preproc_model_owner_private_linears",
            preproc_communication_bits_per_party=total_payload_values * ring_bits,
        )
        self.session.object_cache[cache_key] = True

    def _prepare_offline_secret_shared_private_linears(self, *, prefix: str, input_shape: tuple[int, int]) -> None:
        if self.session is None:
            return
        cache_key = ("private_static_right_linear_preproc", str(prefix), tuple(int(dim) for dim in input_shape))
        if cache_key in self.session.object_cache:
            return
        specs = self._secret_shared_static_right_specs(prefix=prefix, input_shape=input_shape)
        linear_ring_bits = linear_compute_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        for spec in specs:
            preproc_key = str(spec["preproc_key"])
            is_norm_input_linear = any(f"/{name}/matmul" in preproc_key for name in ("qkv", "mlp_fc"))
            ring_bits = norm_input_linear_ring_bits if is_norm_input_linear else linear_ring_bits
            weight_shared = spec["weight_shared"]
            if not isinstance(weight_shared, RealSharedTensor):
                raise TypeError(f"missing secret-shared fixed weight for {preproc_key}")
            self.session.prepare_static_right_matmul_preproc(
                weight_shared if ring_bits == weight_shared.ring_bits else weight_shared.downcast(ring_bits),
                preproc_key=preproc_key,
            )
            if self.online_preproc_mode != "resident":
                self.session.release_preproc(prefixes=(preproc_key,), clear_cuda_cache=False)
        self.session.object_cache[cache_key] = True

    def prepare_offline_private_linears(self, *, prefix: str, input_shape: tuple[int, int]) -> None:
        if self.session is None:
            return
        if self.private_linear_mode == "model_owner_preproc":
            self._prepare_offline_model_owner_private_linears(prefix=prefix, input_shape=input_shape)
            return
        self._prepare_offline_secret_shared_private_linears(prefix=prefix, input_shape=input_shape)

    def preload(self, dealer: OfflineDealer, *, input_shape: tuple[int, int], prefix: str = "gpt2") -> None:
        preload_private_gpt2(
            dealer,
            model_dir=self.model_dir,
            input_shape=input_shape,
            gelu_path=self.gelu_path,
            layernorm_path=self.layernorm_path,
            prefix=prefix,
            output_positions=self.output_positions,
        )

    def _token_and_position_embeddings(self, input_ids: torch.Tensor) -> RealSharedTensor:
        if self.session is None:
            raise ValueError("_token_and_position_embeddings requires a real MPC session")
        input_ids = input_ids.to(self.device, dtype=torch.long)
        batch, seq_len = input_ids.shape
        token_emb = _embedding_lookup_shared_public_indices(self._model_shares["wte"], input_ids, name="token_embed")
        pos_ids = self._position_ids(batch, seq_len)
        pos_emb = _embedding_lookup_shared_public_indices(self._model_shares["wpe"], pos_ids, name="pos_embed")
        return token_emb + pos_emb

    def prepare_online(self, *, input_shape: tuple[int, int], prefix: str = "gpt2", eager_warm: bool = True) -> None:
        self._prepare_model_shares(prefix=prefix)
        self.prepare_offline_private_linears(prefix=prefix, input_shape=input_shape)
        super().prepare_online(input_shape=input_shape, prefix=prefix, eager_warm=eager_warm)

    def _forward_attention_layer(
        self,
        x: RealSharedTensor,
        block_enc: dict[str, torch.Tensor],
        *,
        batch: int,
        seq_len: int,
        layer_idx: int,
        prefix: str,
    ) -> RealSharedTensor:
        residual = x
        inner_ring_bits = linear_intermediate_output_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        with _session_timed(self.session, f"model/layer{layer_idx}/attn_total"):
            with _session_timed(self.session, f"model/layer{layer_idx}/ln1"):
                if _insecure_plaintext_layernorm_enabled():
                    x_norm = _pi_layer_norm_insecure_plaintext(
                        self.session,
                        x,
                        self._layernorm_shares[f"layer{layer_idx}.ln1.weight"],
                        self._layernorm_shares[f"layer{layer_idx}.ln1.bias"],
                        layernorm_config=self.layernorm_config,
                        name=f"layer{layer_idx}.ln1",
                    )
                else:
                    x_norm = pi_layer_norm_selected(
                        self.session,
                        x,
                        None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln1.weight"],
                        None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln1.bias"],
                        layernorm_config=self.layernorm_config,
                        prefix=f"{prefix}/layer{layer_idx}/ln1",
                        eps=self.layer_norm_epsilon,
                        name=f"layer{layer_idx}.ln1",
                        defer_final_trunc=self._defer_inner_layernorm_final_trunc(),
                        fold_affine=self.norm_affine_fusion,
                    )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/ln1_out", x_norm)
            with _session_timed(self.session, f"model/layer{layer_idx}/qkv"):
                qkv = _matmul_private(
                    x_norm,
                    self._model_shares.get(f"layer{layer_idx}.attn_c_attn_weight"),
                    weight_owner_encoded=block_enc.get("attn_c_attn_weight"),
                    prefix=f"{prefix}/layer{layer_idx}/qkv",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/qkv_trunc",
                    output_dim=3 * self.n_embd,
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.attn_c_attn_bias"],
                    compute_ring_bits=norm_input_linear_ring_bits,
                    output_ring_bits=inner_ring_bits,
                    name=f"layer{layer_idx}.qkv",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/qkv_out", qkv)
            q = qkv[:, :, : self.n_embd].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            k = qkv[:, :, self.n_embd : 2 * self.n_embd].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            v = qkv[:, :, 2 * self.n_embd :].reshape(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
            with _session_timed(self.session, f"model/layer{layer_idx}/qk_scores"):
                scores = _attn_scores(
                    self.session,
                    q,
                    k.transpose(-1, -2),
                    prefix=f"{prefix}/layer{layer_idx}/qk",
                    scale_encoded=self.attn_scale_encoded,
                    scale_shift_bits=self.attn_scale_shift_bits,
                    name=f"layer{layer_idx}.scores",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/scores_out", scores)
            with _session_timed(self.session, f"model/layer{layer_idx}/softmax"):
                probs = pi_active_radix_softmax_causal_square(
                    self.session,
                    scores,
                    config=self.softmax_config,
                    prefix=f"{prefix}/layer{layer_idx}/softmax",
                    name=f"layer{layer_idx}.softmax",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/softmax_out", probs)
            with _session_timed(self.session, f"model/layer{layer_idx}/attn_context"):
                attn_out = _attn_context(
                    self.session,
                    probs,
                    v,
                    prefix=f"{prefix}/layer{layer_idx}/pv",
                    name=f"layer{layer_idx}.attn_out",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/attn_context_out", attn_out)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(batch, seq_len, self.n_embd)
            with _session_timed(self.session, f"model/layer{layer_idx}/attn_proj"):
                attn_out = _matmul_private(
                    attn_out,
                    self._model_shares.get(f"layer{layer_idx}.attn_c_proj_weight"),
                    weight_owner_encoded=block_enc.get("attn_c_proj_weight"),
                    prefix=f"{prefix}/layer{layer_idx}/attn_proj",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/attn_proj_trunc",
                    output_dim=self.n_embd,
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.attn_c_proj_bias"],
                    output_ring_bits=self.session.default_ring_bits,
                    name=f"layer{layer_idx}.attn_proj",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/attn_proj_out", attn_out)
            out = residual + attn_out
            _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/attn_residual_out", out)
            return out

    def _forward_mlp_layer(
        self,
        x: RealSharedTensor,
        block_enc: dict[str, torch.Tensor],
        *,
        layer_idx: int,
        prefix: str,
    ) -> RealSharedTensor:
        residual = x
        inner_ring_bits = linear_intermediate_output_ring_bits(self.session.default_ring_bits)
        norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(self.session.default_ring_bits)
        with _session_timed(self.session, f"model/layer{layer_idx}/mlp_total"):
            with _session_timed(self.session, f"model/layer{layer_idx}/ln2"):
                if _insecure_plaintext_layernorm_enabled():
                    x_norm = _pi_layer_norm_insecure_plaintext(
                        self.session,
                        x,
                        self._layernorm_shares[f"layer{layer_idx}.ln2.weight"],
                        self._layernorm_shares[f"layer{layer_idx}.ln2.bias"],
                        layernorm_config=self.layernorm_config,
                        name=f"layer{layer_idx}.ln2",
                    )
                else:
                    x_norm = pi_layer_norm_selected(
                        self.session,
                        x,
                        None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln2.weight"],
                        None if self.norm_affine_fusion else self._layernorm_shares[f"layer{layer_idx}.ln2.bias"],
                        layernorm_config=self.layernorm_config,
                        prefix=f"{prefix}/layer{layer_idx}/ln2",
                        eps=self.layer_norm_epsilon,
                        name=f"layer{layer_idx}.ln2",
                        defer_final_trunc=self._defer_inner_layernorm_final_trunc(),
                        fold_affine=self.norm_affine_fusion,
                    )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/ln2_out", x_norm)
            with _session_timed(self.session, f"model/layer{layer_idx}/mlp_fc"):
                mlp_in = _matmul_private(
                    x_norm,
                    self._model_shares.get(f"layer{layer_idx}.mlp_c_fc_weight"),
                    weight_owner_encoded=block_enc.get("mlp_c_fc_weight"),
                    prefix=f"{prefix}/layer{layer_idx}/mlp_fc",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/mlp_fc_trunc",
                    output_dim=4 * self.n_embd,
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.mlp_c_fc_bias"],
                    compute_ring_bits=norm_input_linear_ring_bits,
                    output_ring_bits=inner_ring_bits,
                    name=f"layer{layer_idx}.mlp_in",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/mlp_in_out", mlp_in)
            with _session_timed(self.session, f"model/layer{layer_idx}/gelu"):
                mlp_act = pi_gelu_selected_q5_k6(
                    self.session,
                    mlp_in,
                    gelu_config=self._gelu_config_for_layer(layer_idx),
                    prefix=f"{prefix}/layer{layer_idx}/gelu",
                    name=f"layer{layer_idx}.gelu",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/gelu_out", mlp_act)
            with _session_timed(self.session, f"model/layer{layer_idx}/mlp_proj"):
                mlp_out = _matmul_private(
                    mlp_act,
                    self._model_shares.get(f"layer{layer_idx}.mlp_c_proj_weight"),
                    weight_owner_encoded=block_enc.get("mlp_c_proj_weight"),
                    prefix=f"{prefix}/layer{layer_idx}/mlp_proj",
                    trunc_prefix=f"{prefix}/layer{layer_idx}/mlp_proj_trunc",
                    output_dim=self.n_embd,
                    weight_frac_bits=self.session.frac_bits,
                    bias_shared=self._model_shares[f"layer{layer_idx}.mlp_c_proj_bias"],
                    output_ring_bits=self.session.default_ring_bits,
                    name=f"layer{layer_idx}.mlp_out",
                )
                _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/mlp_proj_out", mlp_out)
            out = residual + mlp_out
            _maybe_dump_shared_trace(f"{prefix}/layer{layer_idx}/mlp_residual_out", out)
            return out

    def forward(self, input_ids: torch.Tensor, *, prefix: str = "gpt2", output_positions: int | None = None) -> RealSharedTensor:
        if self.session is None:
            raise ValueError("forward requires a real MPC session")
        with _session_timed(self.session, "model/embeddings"):
            x = self._token_and_position_embeddings(input_ids)
        batch, seq_len = input_ids.shape
        for layer_idx, block_enc in enumerate(self.block_encoded):
            with _session_timed(self.session, f"model/layer{layer_idx}/total"):
                x = self._forward_attention_layer(x, block_enc, batch=batch, seq_len=seq_len, layer_idx=layer_idx, prefix=prefix)
                if self.online_preproc_mode == "layer_stream":
                    self._release_online_prefixes(
                        f"{prefix}/layer{layer_idx}/ln1",
                        f"{prefix}/layer{layer_idx}/qkv",
                        f"{prefix}/layer{layer_idx}/qkv_trunc",
                        f"{prefix}/layer{layer_idx}/qk",
                        f"{prefix}/layer{layer_idx}/pv",
                        f"{prefix}/layer{layer_idx}/softmax",
                        f"{prefix}/layer{layer_idx}/attn_proj",
                        f"{prefix}/layer{layer_idx}/attn_proj_trunc",
                    )
                elif self.online_preproc_mode == "softmax_stream":
                    self._release_online_prefixes(f"{prefix}/layer{layer_idx}/softmax")
                x = self._forward_mlp_layer(x, block_enc, layer_idx=layer_idx, prefix=prefix)
                if self.online_preproc_mode == "layer_stream":
                    self._release_online_prefixes(
                        f"{prefix}/layer{layer_idx}/ln2",
                        f"{prefix}/layer{layer_idx}/gelu",
                        f"{prefix}/layer{layer_idx}/mlp_fc",
                        f"{prefix}/layer{layer_idx}/mlp_fc_trunc",
                        f"{prefix}/layer{layer_idx}/mlp_proj",
                        f"{prefix}/layer{layer_idx}/mlp_proj_trunc",
                    )
        with _session_timed(self.session, "model/final_ln_f"):
            if _insecure_plaintext_layernorm_enabled():
                x = _pi_layer_norm_insecure_plaintext(
                    self.session,
                    x,
                    self._layernorm_shares["ln_f.weight"],
                    self._layernorm_shares["ln_f.bias"],
                    layernorm_config=self.layernorm_config,
                    name="ln_f",
                )
            else:
                x = pi_layer_norm_selected(
                    self.session,
                    x,
                    None if self.norm_affine_fusion else self._layernorm_shares["ln_f.weight"],
                    None if self.norm_affine_fusion else self._layernorm_shares["ln_f.bias"],
                    layernorm_config=self.layernorm_config,
                    prefix=f"{prefix}/ln_f",
                    eps=self.layer_norm_epsilon,
                    name="ln_f",
                    fold_affine=self.norm_affine_fusion,
                )
        effective_output_positions = self.output_positions if output_positions is None else int(output_positions)
        lm_head_input = x if effective_output_positions is None else x[:, -effective_output_positions :, :]
        with _session_timed(self.session, "model/lm_head"):
            logits = _matmul_private(
                lm_head_input,
                self._model_shares.get("lm_head_weight"),
                weight_owner_encoded=self.lm_head_weight_encoded,
                prefix=f"{prefix}/lm_head",
                trunc_prefix=f"{prefix}/lm_head_trunc",
                output_dim=self.vocab_size,
                weight_frac_bits=self.session.frac_bits,
                bias_shared=self._model_shares.get("lm_head_bias") if self.norm_affine_fusion else None,
                output_ring_bits=linear_terminal_output_ring_bits(self.session.default_ring_bits),
                name="lm_head",
            )
        if self.online_preproc_mode == "layer_stream":
            self._release_online_prefixes(f"{prefix}/ln_f", f"{prefix}/lm_head", f"{prefix}/lm_head_trunc")
        return logits


def preload_public_gpt2(
    dealer: OfflineDealer,
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    input_shape: tuple[int, int],
    gelu_path: Path | str = DEFAULT_GELU_PATH,
    layernorm_path: Path | str = DEFAULT_LAYERNORM_PATH,
    prefix: str = "gpt2",
    output_positions: int | None = None,
) -> None:
    model_path = Path(model_dir)
    model_config = json.loads((model_path / "config.json").read_text())
    n_embd = int(model_config["n_embd"])
    n_head = int(model_config["n_head"])
    n_layer = int(model_config["n_layer"])
    head_dim = n_embd // n_head
    gelu_config, gelu_layer_configs = _load_selected_gelu_bundle(Path(gelu_path))
    gelu_config = retarget_gelu_config(gelu_config, frac_bits=dealer.frac_bits)
    gelu_layer_configs = retarget_gelu_layer_configs(gelu_layer_configs, frac_bits=dealer.frac_bits)
    layernorm_config = retarget_layernorm_config(
        load_selected_layernorm_config(Path(layernorm_path)),
        frac_bits=dealer.frac_bits,
        ring_bits=dealer.total_bits,
    )
    softmax_config = retarget_softmax_config(RealRadixSoftmaxConfig.default(device=dealer.device), frac_bits=dealer.frac_bits)
    batch, seq_len = int(input_shape[0]), int(input_shape[1])
    lm_head_positions = seq_len if output_positions is None else int(output_positions)
    attn_scores_shape = (batch, n_head, seq_len, seq_len)
    attn_scores_preproc_shape = (
        (batch, n_head, causal_packed_entry_count(seq_len))
        if active_causal_packed_attention_enabled()
        else attn_scores_shape
    )
    attn_value_shape = (batch, n_head, seq_len, head_dim)
    mlp_shape = (batch, seq_len, 4 * n_embd)
    q_shape = (batch, n_head, seq_len, head_dim)
    k_t_shape = (batch, n_head, head_dim, seq_len)
    v_shape = (batch, n_head, seq_len, head_dim)
    linear_ring_bits = linear_compute_ring_bits(dealer.total_bits)
    norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(dealer.total_bits)
    linear_inner_ring_bits = linear_intermediate_output_ring_bits(dealer.total_bits)
    linear_terminal_ring_bits = linear_terminal_output_ring_bits(dealer.total_bits)
    use_insecure_plaintext_layernorm = _insecure_plaintext_layernorm_enabled()
    norm_affine_fusion = _norm_affine_fusion_enabled() and not use_insecure_plaintext_layernorm
    defer_inner_layernorm_final_trunc = _defer_inner_layernorm_final_trunc_enabled(
        truncation_mode=getattr(dealer, "truncation_mode", None),
        total_bits=dealer.total_bits,
    )
    attn_scale_shift_bits = _active_attention_scale_shift_bits(head_dim, ring_bits=linear_ring_bits)
    qk_scale_trunc_bits = dealer.frac_bits + int(attn_scale_shift_bits) if attn_scale_shift_bits is not None else 2 * dealer.frac_bits
    for layer_idx in range(n_layer):
        inner_linear_trunc_bits = (2 if norm_affine_fusion else 3) * dealer.frac_bits if defer_inner_layernorm_final_trunc else dealer.frac_bits
        if not use_insecure_plaintext_layernorm:
            preload_selected_layernorm(
                dealer,
                shape=(batch, seq_len, n_embd),
                layernorm_config=layernorm_config,
                prefix=f"{prefix}/layer{layer_idx}/ln1",
                ring_bits=dealer.total_bits,
                frac_bits=dealer.frac_bits,
                defer_final_trunc=defer_inner_layernorm_final_trunc,
                fold_affine=norm_affine_fusion,
            )
            preload_selected_layernorm(
                dealer,
                shape=(batch, seq_len, n_embd),
                layernorm_config=layernorm_config,
                prefix=f"{prefix}/layer{layer_idx}/ln2",
                ring_bits=dealer.total_bits,
                frac_bits=dealer.frac_bits,
                defer_final_trunc=defer_inner_layernorm_final_trunc,
                fold_affine=norm_affine_fusion,
            )
        preload_selected_gelu_q5_k6(
            dealer,
            shape=mlp_shape,
            gelu_config=gelu_layer_configs.get(layer_idx, gelu_config),
            prefix=f"{prefix}/layer{layer_idx}/gelu",
            ring_bits=linear_inner_ring_bits,
            frac_bits=dealer.frac_bits,
        )
        preload_active_radix_softmax(
            dealer,
            shape=attn_scores_shape,
            config=softmax_config,
            prefix=f"{prefix}/layer{layer_idx}/softmax",
        )
        if active_causal_packed_attention_enabled():
            dealer.add_causal_packed_output_matmul_triple(
                f"{prefix}/layer{layer_idx}/qk",
                q_shape,
                k_t_shape,
                ring_bits=linear_ring_bits,
            )
        else:
            dealer.add_matmul_triple(
                f"{prefix}/layer{layer_idx}/qk",
                q_shape,
                k_t_shape,
                ring_bits=linear_ring_bits,
            )
        _add_truncation_modes(
            dealer,
            f"{prefix}/layer{layer_idx}/qk/scale_trunc",
            attn_scores_preproc_shape,
            input_ring_bits=linear_ring_bits,
            output_ring_bits=linear_inner_ring_bits,
            trunc_bits=qk_scale_trunc_bits,
            digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
        )
        if active_causal_packed_attention_enabled():
            dealer.add_causal_packed_left_matmul_triple(
                f"{prefix}/layer{layer_idx}/pv",
                attn_scores_preproc_shape,
                v_shape,
                seq_len=seq_len,
                ring_bits=linear_ring_bits,
            )
        else:
            dealer.add_matmul_triple(
                f"{prefix}/layer{layer_idx}/pv",
                attn_scores_shape,
                v_shape,
                ring_bits=linear_ring_bits,
            )
        dealer.add_ltrand_preproc(
            f"{prefix}/layer{layer_idx}/pv/trunc",
            attn_value_shape,
            input_ring_bits=linear_ring_bits,
            trunc_bits=dealer.frac_bits,
            digit_bits=exact_trunc_digit_bits(dealer.frac_bits, ATTN_VALUE_TRUNC_DIGIT_BITS),
            output_ring_bits=linear_inner_ring_bits,
            small_ltz_use_b2a=True,
        )
        if linear_ring_bits == linear_inner_ring_bits:
            dealer.add_prob_trunc_preproc(
                f"{prefix}/layer{layer_idx}/pv/trunc/prob",
                attn_value_shape,
                ring_bits=linear_inner_ring_bits,
                trunc_bits=dealer.frac_bits,
            )
        _add_truncation_modes(
            dealer,
            f"{prefix}/layer{layer_idx}/qkv_trunc",
            (batch, seq_len, 3 * n_embd),
            input_ring_bits=norm_input_linear_ring_bits,
            output_ring_bits=linear_inner_ring_bits,
            trunc_bits=inner_linear_trunc_bits,
            digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        )
        _add_truncation_modes(
            dealer,
            f"{prefix}/layer{layer_idx}/attn_proj_trunc",
            (batch, seq_len, n_embd),
            input_ring_bits=linear_ring_bits,
            output_ring_bits=dealer.total_bits,
            trunc_bits=dealer.frac_bits,
            digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        )
        _add_truncation_modes(
            dealer,
            f"{prefix}/layer{layer_idx}/mlp_fc_trunc",
            mlp_shape,
            input_ring_bits=norm_input_linear_ring_bits,
            output_ring_bits=linear_inner_ring_bits,
            trunc_bits=inner_linear_trunc_bits,
            digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        )
        _add_truncation_modes(
            dealer,
            f"{prefix}/layer{layer_idx}/mlp_proj_trunc",
            (batch, seq_len, n_embd),
            input_ring_bits=linear_ring_bits,
            output_ring_bits=dealer.total_bits,
            trunc_bits=dealer.frac_bits,
            digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        )
    state = load_safetensors_file(model_path / "model.safetensors", device=dealer.device)
    if not norm_affine_fusion:
        for layer_idx in range(n_layer):
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/ln1_weight",
                _encode_public_tensor(state[f"transformer.h.{layer_idx}.ln_1.weight"], frac_bits=dealer.frac_bits),
                ring_bits=dealer.total_bits,
            )
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/ln1_bias",
                _encode_public_tensor(state[f"transformer.h.{layer_idx}.ln_1.bias"], frac_bits=dealer.frac_bits),
                ring_bits=dealer.total_bits,
            )
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/ln2_weight",
                _encode_public_tensor(state[f"transformer.h.{layer_idx}.ln_2.weight"], frac_bits=dealer.frac_bits),
                ring_bits=dealer.total_bits,
            )
            dealer.add_shared_tensor(
                f"{prefix}/layer{layer_idx}/ln2_bias",
                _encode_public_tensor(state[f"transformer.h.{layer_idx}.ln_2.bias"], frac_bits=dealer.frac_bits),
                ring_bits=dealer.total_bits,
            )
    if not use_insecure_plaintext_layernorm:
        preload_selected_layernorm(
            dealer,
            shape=(batch, seq_len, n_embd),
            layernorm_config=layernorm_config,
            prefix=f"{prefix}/ln_f",
            ring_bits=dealer.total_bits,
            frac_bits=dealer.frac_bits,
            fold_affine=norm_affine_fusion,
        )
    if not norm_affine_fusion:
        dealer.add_shared_tensor(
            f"{prefix}/ln_f_weight",
            _encode_public_tensor(state["transformer.ln_f.weight"], frac_bits=dealer.frac_bits),
            ring_bits=dealer.total_bits,
        )
        dealer.add_shared_tensor(
            f"{prefix}/ln_f_bias",
            _encode_public_tensor(state["transformer.ln_f.bias"], frac_bits=dealer.frac_bits),
            ring_bits=dealer.total_bits,
        )
    _add_truncation_modes(
        dealer,
        f"{prefix}/lm_head_trunc",
        (batch, lm_head_positions, int(state["transformer.wte.weight"].shape[0])),
        input_ring_bits=linear_ring_bits,
        output_ring_bits=linear_terminal_ring_bits,
        trunc_bits=dealer.frac_bits,
        digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
    )


def preload_private_gpt2(
    dealer: OfflineDealer,
    *,
    model_dir: Path | str = DEFAULT_MODEL_DIR,
    input_shape: tuple[int, int],
    gelu_path: Path | str = DEFAULT_GELU_PATH,
    layernorm_path: Path | str = DEFAULT_LAYERNORM_PATH,
    prefix: str = "gpt2",
    output_positions: int | None = None,
) -> None:
    preload_public_gpt2(
        dealer,
        model_dir=model_dir,
        input_shape=input_shape,
        gelu_path=gelu_path,
        layernorm_path=layernorm_path,
        prefix=prefix,
        output_positions=output_positions,
    )
    model_path = Path(model_dir)
    model_config = json.loads((model_path / "config.json").read_text())
    n_embd = int(model_config["n_embd"])
    n_head = int(model_config["n_head"])
    n_layer = int(model_config["n_layer"])
    head_dim = n_embd // n_head
    batch, seq_len = int(input_shape[0]), int(input_shape[1])
    lm_head_positions = seq_len if output_positions is None else int(output_positions)
    state = load_safetensors_file(model_path / "model.safetensors", device=dealer.device)
    mlp_shape = (batch, seq_len, 4 * n_embd)
    attn_hidden_shape = (batch, seq_len, n_embd)
    attn_hidden_shape_flat = (batch * seq_len, n_embd)
    mlp_shape_flat = (batch * seq_len, 4 * n_embd)
    linear_ring_bits = linear_compute_ring_bits(dealer.total_bits)
    norm_input_linear_ring_bits = linear_norm_input_compute_ring_bits(dealer.total_bits)
    norm_affine_fusion = _norm_affine_fusion_enabled() and not _insecure_plaintext_layernorm_enabled()
    dealer.add_shared_tensor(f"{prefix}/wte", _encode_public_tensor(state["transformer.wte.weight"], frac_bits=dealer.frac_bits), ring_bits=dealer.total_bits)
    dealer.add_shared_tensor(f"{prefix}/wpe", _encode_public_tensor(state["transformer.wpe.weight"], frac_bits=dealer.frac_bits), ring_bits=dealer.total_bits)
    lm_head_weight_plain = state["transformer.wte.weight"].transpose(0, 1).contiguous()
    lm_head_bias_plain = None
    if norm_affine_fusion:
        lm_head_weight_plain, lm_head_bias_plain = _fold_norm_affine_into_linear(
            lm_head_weight_plain,
            lm_head_bias_plain,
            state["transformer.ln_f.weight"],
            state["transformer.ln_f.bias"],
        )
        dealer.add_shared_tensor(
            f"{prefix}/lm_head_bias",
            _encode_public_tensor(lm_head_bias_plain, frac_bits=dealer.frac_bits),
            ring_bits=dealer.total_bits,
        )
    lm_head_weight = _encode_public_tensor(lm_head_weight_plain, frac_bits=dealer.frac_bits)
    if not _use_model_owner_linear_for_prefix(f"{prefix}/lm_head/matmul"):
        dealer.add_shared_tensor(
            f"{prefix}/lm_head_weight",
            lm_head_weight,
            ring_bits=dealer.total_bits,
        )
    for layer_idx in range(n_layer):
        layer_prefix = f"{prefix}/layer{layer_idx}"
        attn_c_attn_weight_plain = state[f"transformer.h.{layer_idx}.attn.c_attn.weight"]
        attn_c_attn_bias_plain = state[f"transformer.h.{layer_idx}.attn.c_attn.bias"]
        mlp_c_fc_weight_plain = state[f"transformer.h.{layer_idx}.mlp.c_fc.weight"]
        mlp_c_fc_bias_plain = state[f"transformer.h.{layer_idx}.mlp.c_fc.bias"]
        if norm_affine_fusion:
            attn_c_attn_weight_plain, attn_c_attn_bias_plain = _fold_norm_affine_into_linear(
                attn_c_attn_weight_plain,
                attn_c_attn_bias_plain,
                state[f"transformer.h.{layer_idx}.ln_1.weight"],
                state[f"transformer.h.{layer_idx}.ln_1.bias"],
            )
            mlp_c_fc_weight_plain, mlp_c_fc_bias_plain = _fold_norm_affine_into_linear(
                mlp_c_fc_weight_plain,
                mlp_c_fc_bias_plain,
                state[f"transformer.h.{layer_idx}.ln_2.weight"],
                state[f"transformer.h.{layer_idx}.ln_2.bias"],
            )
        attn_c_attn_weight = _encode_public_tensor(attn_c_attn_weight_plain, frac_bits=dealer.frac_bits)
        attn_c_proj_weight = _encode_public_tensor(state[f"transformer.h.{layer_idx}.attn.c_proj.weight"], frac_bits=dealer.frac_bits)
        mlp_c_fc_weight = _encode_public_tensor(mlp_c_fc_weight_plain, frac_bits=dealer.frac_bits)
        mlp_c_proj_weight = _encode_public_tensor(state[f"transformer.h.{layer_idx}.mlp.c_proj.weight"], frac_bits=dealer.frac_bits)
        if not _use_model_owner_linear_for_prefix(f"{layer_prefix}/qkv/matmul"):
            dealer.add_shared_tensor(
                f"{layer_prefix}/attn_c_attn_weight",
                attn_c_attn_weight,
                ring_bits=dealer.total_bits,
            )
        dealer.add_shared_tensor(
            f"{layer_prefix}/attn_c_attn_bias",
            _encode_public_tensor(attn_c_attn_bias_plain, frac_bits=dealer.frac_bits),
            ring_bits=dealer.total_bits,
        )
        if not _use_model_owner_linear_for_prefix(f"{layer_prefix}/attn_proj/matmul"):
            dealer.add_shared_tensor(
                f"{layer_prefix}/attn_c_proj_weight",
                attn_c_proj_weight,
                ring_bits=dealer.total_bits,
            )
        dealer.add_shared_tensor(
            f"{layer_prefix}/attn_c_proj_bias",
            _encode_public_tensor(state[f"transformer.h.{layer_idx}.attn.c_proj.bias"], frac_bits=dealer.frac_bits),
            ring_bits=dealer.total_bits,
        )
        if not _use_model_owner_linear_for_prefix(f"{layer_prefix}/mlp_fc/matmul"):
            dealer.add_shared_tensor(
                f"{layer_prefix}/mlp_c_fc_weight",
                mlp_c_fc_weight,
                ring_bits=dealer.total_bits,
            )
        dealer.add_shared_tensor(
            f"{layer_prefix}/mlp_c_fc_bias",
            _encode_public_tensor(mlp_c_fc_bias_plain, frac_bits=dealer.frac_bits),
            ring_bits=dealer.total_bits,
        )
        if not _use_model_owner_linear_for_prefix(f"{layer_prefix}/mlp_proj/matmul"):
            dealer.add_shared_tensor(
                f"{layer_prefix}/mlp_c_proj_weight",
                mlp_c_proj_weight,
                ring_bits=dealer.total_bits,
            )
        dealer.add_shared_tensor(
            f"{layer_prefix}/mlp_c_proj_bias",
            _encode_public_tensor(state[f"transformer.h.{layer_idx}.mlp.c_proj.bias"], frac_bits=dealer.frac_bits),
            ring_bits=dealer.total_bits,
        )
        if not _use_model_owner_linear_for_prefix(f"{layer_prefix}/qkv/matmul"):
            dealer.add_masked_right_matmul_preproc(
                f"{layer_prefix}/qkv/matmul",
                attn_hidden_shape_flat,
                attn_c_attn_weight,
                ring_bits=norm_input_linear_ring_bits,
            )
        if not _use_model_owner_linear_for_prefix(f"{layer_prefix}/attn_proj/matmul"):
            dealer.add_masked_right_matmul_preproc(
                f"{layer_prefix}/attn_proj/matmul",
                attn_hidden_shape_flat,
                attn_c_proj_weight,
                ring_bits=linear_ring_bits,
            )
        if not _use_model_owner_linear_for_prefix(f"{layer_prefix}/mlp_fc/matmul"):
            dealer.add_masked_right_matmul_preproc(
                f"{layer_prefix}/mlp_fc/matmul",
                attn_hidden_shape_flat,
                mlp_c_fc_weight,
                ring_bits=norm_input_linear_ring_bits,
            )
        if not _use_model_owner_linear_for_prefix(f"{layer_prefix}/mlp_proj/matmul"):
            dealer.add_masked_right_matmul_preproc(
                f"{layer_prefix}/mlp_proj/matmul",
                mlp_shape_flat,
                mlp_c_proj_weight,
                ring_bits=linear_ring_bits,
            )
    if not _use_model_owner_linear_for_prefix(f"{prefix}/lm_head/matmul"):
        dealer.add_masked_right_matmul_preproc(
            f"{prefix}/lm_head/matmul",
            (batch * lm_head_positions, n_embd),
            lm_head_weight,
            ring_bits=linear_ring_bits,
        )
