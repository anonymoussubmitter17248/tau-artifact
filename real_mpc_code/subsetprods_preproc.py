from __future__ import annotations

import os
import time
import math
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .bit_packing import pack_unsigned_values as _pack_unsigned_values
from .bit_packing import packed_num_bytes as _packed_num_bytes
from .bit_packing import reduce_packed_unsigned_values as _reduce_packed_unsigned_values
from .bit_packing import unpack_unsigned_values_compact as _unpack_unsigned_values_compact
from .bit_packing import unpack_unsigned_values as _unpack_unsigned_values
from .offline_dealer import OfflineDealer, _randint_with_generator, _random_unsigned
from .runtime import (
    RealMPCSession,
    RealReducedTensor,
    _compact_dtype_for_ring_bits,
    _select_compact_integer_dtype,
    _unpack_compact_preproc_tensor,
    wrap_signed,
    wrap_unsigned,
)

_SMALL_RING_FP32_MAX_BITS = 10
_LINEAR_TRANSFORM_MATRIX_CACHE: dict[tuple[str, int, str, str], torch.Tensor] = {}


def subsetprods_mult_count(bit_width: int) -> int:
    bit_width = int(bit_width)
    if bit_width <= 0:
        return 0
    return (1 << bit_width) - bit_width - 1


def subsetprods_open_count(bit_width: int) -> int:
    bit_width = int(bit_width)
    if bit_width <= 1:
        return 0
    lower_width = (bit_width + 1) // 2
    upper_width = bit_width - lower_width
    return (
        subsetprods_open_count(lower_width)
        + subsetprods_open_count(upper_width)
        + ((1 << lower_width) - 1)
        + ((1 << upper_width) - 1)
    )


def subsetprods_round_count(bit_width: int) -> int:
    bit_width = int(bit_width)
    if bit_width <= 1:
        return 0
    return (bit_width - 1).bit_length()


def _digit_widths(total_bits: int, digit_bits: int) -> list[int]:
    widths: list[int] = []
    remaining = int(total_bits)
    while remaining > 0:
        width = min(int(digit_bits), remaining)
        widths.append(width)
        remaining -= width
    return widths


def _public_local_constant(
    session: RealMPCSession,
    shape: tuple[int, ...],
    value: int,
    *,
    ring_bits: int,
) -> torch.Tensor:
    if session.rank == 0:
        return wrap_signed(torch.full(shape, int(value), dtype=torch.int64, device=session.device), ring_bits, device=session.device)
    return torch.zeros(shape, dtype=torch.int64, device=session.device)


def _small_ring_fp32_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_PREP_SMALL_RING_FP32", "1").strip().lower() not in {"0", "false", "no"}


def _small_ring_fp32_max_bits() -> int:
    configured = os.environ.get("ACTFUNCTION_PREP_SMALL_RING_FP32_MAX_BITS")
    if configured is None:
        return _SMALL_RING_FP32_MAX_BITS
    value = int(configured)
    if value <= 0:
        raise ValueError("ACTFUNCTION_PREP_SMALL_RING_FP32_MAX_BITS must be positive")
    return int(value)


def _can_use_small_ring_fp32(session: RealMPCSession, *, ring_bits: int) -> bool:
    return (
        session.device.type == "cuda"
        and _small_ring_fp32_enabled()
        and int(ring_bits) <= _small_ring_fp32_max_bits()
    )


def _wrap_signed_fp32(x: torch.Tensor, ring_bits: int) -> torch.Tensor:
    modulus = float(1 << int(ring_bits))
    half = float(1 << (int(ring_bits) - 1))
    x.add_(half)
    x.remainder_(modulus)
    x.sub_(half)
    return x


def _subsetprods_work_tensor(tensor: torch.Tensor, *, ring_bits: int) -> torch.Tensor:
    if tensor.dtype == torch.float32:
        return tensor
    if tensor.device.type == "cuda" and int(ring_bits) <= _small_ring_fp32_max_bits() and _small_ring_fp32_enabled():
        return tensor.to(torch.float32)
    return tensor.to(torch.int64)


def _wrap_small_ring_tensor(x: torch.Tensor, *, ring_bits: int) -> torch.Tensor:
    if x.dtype == torch.float32:
        return _wrap_signed_fp32(x, int(ring_bits))
    return wrap_signed(x, int(ring_bits), device=x.device)


def _small_ring_fp32_local_transform_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_PREP_SMALL_RING_FP32_LOCAL_TRANSFORM", "1").strip().lower() not in {"0", "false", "no"}


def _group_batched_preproc_allreduce_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_PREP_GROUP_ALLREDUCE_BY_DTYPE", "1").strip().lower() not in {"0", "false", "no"}


def _packed_batched_preproc_payloads_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_PREP_PACKED_PAYLOADS", "1").strip().lower() not in {"0", "false", "no"}


def _packed_batched_preproc_max_temp_bytes() -> int:
    configured = os.environ.get("ACTFUNCTION_PREP_PACKED_MAX_TEMP_BYTES")
    if configured is None or not configured.strip():
        return 1 << 28
    value = int(configured)
    if value <= 0:
        raise ValueError("ACTFUNCTION_PREP_PACKED_MAX_TEMP_BYTES must be positive")
    return int(value)


def _preproc_payload_pack_enabled_for_tensor(tensor: torch.Tensor, *, ring_bits: int) -> bool:
    if not _packed_batched_preproc_payloads_enabled():
        return False
    return _packed_num_bytes(int(tensor.numel()), int(ring_bits)) < int(tensor.numel()) * int(tensor.element_size())


def _ring1_sparse_diff_max_temp_bytes() -> int:
    configured = os.environ.get("ACTFUNCTION_PREP_RING1_SPARSE_DIFF_MAX_TEMP_BYTES")
    if configured is None or not configured.strip():
        return 1 << 28
    value = int(configured)
    if value <= 0:
        raise ValueError("ACTFUNCTION_PREP_RING1_SPARSE_DIFF_MAX_TEMP_BYTES must be positive")
    return int(value)


def _maybe_empty_cuda_cache_for_allocation(session: RealMPCSession, *, required_bytes: int) -> None:
    if session.device.type != "cuda":
        return
    if int(required_bytes) < (1 << 26):
        return
    torch.cuda.empty_cache()


def _small_ring_fp16_local_transform_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_PREP_SMALL_RING_FP16_LOCAL_TRANSFORM", "1").strip().lower() not in {"0", "false", "no"}


def _can_use_small_ring_fp16_local_transform(
    tensor: torch.Tensor,
    *,
    bit_width: int,
) -> bool:
    return (
        tensor.device.type == "cuda"
        and tensor.dtype == torch.float32
        and _small_ring_fp16_local_transform_enabled()
        and int(bit_width) <= 10
    )


def _store_generated_tensor(
    session: RealMPCSession,
    key: str,
    tensor: torch.Tensor,
    *,
    ring_bits: int | None = None,
    lookup: bool = False,
) -> None:
    storage_device_name = os.environ.get("ACTFUNCTION_PREP_OUTPUT_DEVICE", "cpu").strip().lower()
    if storage_device_name not in {"cpu", "cuda"}:
        raise ValueError("ACTFUNCTION_PREP_OUTPUT_DEVICE must be 'cpu' or 'cuda'")
    storage_device = session.device if storage_device_name == "cuda" else torch.device("cpu")

    local = tensor if tensor.device == session.device else tensor.to(session.device)
    if not local.is_contiguous():
        local = local.contiguous()
    if lookup:
        lookup_tensor = local
        if lookup_tensor.dtype.is_floating_point:
            compact_dtype = _compact_dtype_for_ring_bits(int(ring_bits) if ring_bits is not None else 64)
            lookup_tensor = torch.round(lookup_tensor).to(dtype=compact_dtype)
        elif lookup_tensor.dtype == torch.bool:
            lookup_tensor = lookup_tensor.to(dtype=torch.int8)
        compact_dtype: torch.dtype
        if ring_bits is not None:
            ring_dtype = _compact_dtype_for_ring_bits(int(ring_bits))
            order = {torch.int8: 1, torch.int16: 2, torch.int32: 3, torch.int64: 4}
            if lookup_tensor.dtype in order and order[lookup_tensor.dtype] <= order[ring_dtype]:
                compact_dtype = lookup_tensor.dtype
            else:
                compact_dtype = _select_compact_integer_dtype(lookup_tensor, ring_bits=ring_bits)
        else:
            compact_dtype = _select_compact_integer_dtype(lookup_tensor, ring_bits=None)
        if compact_dtype != lookup_tensor.dtype:
            lookup_tensor = lookup_tensor.to(dtype=compact_dtype)
        stored = lookup_tensor if lookup_tensor.device == storage_device else lookup_tensor.to(device=storage_device)
        if storage_device.type == "cuda":
            session.preproc_cache.payload[key] = stored
        else:
            session.preproc_cache.set(key, stored, ring_bits=ring_bits)
        if stored.device == session.device:
            session.preproc_lookup_tensor_cache[key] = stored
        else:
            session.preproc_lookup_tensor_cache.pop(key, None)
    else:
        if local.dtype.is_floating_point or local.dtype == torch.bool:
            local = torch.round(local).to(torch.int64)
        elif local.dtype != torch.int64:
            local = local.to(torch.int64)
        stored = local if local.device == storage_device else local.to(device=storage_device, dtype=torch.int64)
        if storage_device.type == "cuda":
            session.preproc_cache.payload[key] = stored
        else:
            session.preproc_cache.set(key, stored, ring_bits=ring_bits)
        if stored.device == session.device:
            session.preproc_tensor_cache[key] = stored
        else:
            session.preproc_tensor_cache.pop(key, None)


def _load_randbit_arith(session: RealMPCSession, prefix: str, *, ring_bits: int) -> RealReducedTensor:
    return RealReducedTensor(
        session,
        session.preproc_tensor(f"{prefix}/mask_bit_arith", ring_bits=int(ring_bits)),
        ring_bits=int(ring_bits),
        frac_bits=0,
    )


def _concat_mask_shares(
    lower: RealReducedTensor,
    upper: RealReducedTensor,
    *,
    lower_bit_width: int,
) -> RealReducedTensor:
    ring_bits = int(lower.ring_bits)
    lower_unsigned = wrap_unsigned(lower.local_share, ring_bits, device=lower.device)
    upper_unsigned = wrap_unsigned(upper.local_share, ring_bits, device=upper.device)
    combined_unsigned = torch.bitwise_or(
        lower_unsigned,
        torch.bitwise_left_shift(upper_unsigned, int(lower_bit_width)),
    )
    return RealReducedTensor(
        lower.session,
        wrap_signed(combined_unsigned, ring_bits, device=lower.device),
        ring_bits,
        lower.frac_bits,
    )


def subset_products_from_public_mask(mask: int, bit_width: int) -> list[int]:
    size = 1 << int(bit_width)
    bits = [(int(mask) >> idx) & 1 for idx in range(int(bit_width))]
    out = [1] * size
    for subset in range(size):
        prod = 1
        for idx, bit in enumerate(bits):
            if (subset >> idx) & 1:
                prod *= bit
                if prod == 0:
                    break
        out[subset] = prod
    return out


def direct_sign_table(mask: int, bit_width: int) -> list[int]:
    return [
        -1 if x < int(mask) else (0 if x == int(mask) else 1)
        for x in range(1 << int(bit_width))
    ]


def direct_small_ltz_table(shift: int, compare_ring_bits: int) -> list[int]:
    modulus = 1 << int(compare_ring_bits)
    threshold = 1 << (int(compare_ring_bits) - 1)
    return [
        1 if ((x - int(shift)) % modulus) >= threshold else 0
        for x in range(modulus)
    ]


def direct_bucket_lut_table(shift: int, bit_width: int, thresholds: list[int] | torch.Tensor) -> list[int]:
    public_vector = multiselectinterval_bucket_public_vector(int(bit_width), thresholds, device=torch.device("cpu"))
    size = 1 << int(bit_width)
    shifted = torch.remainder(torch.arange(size, dtype=torch.int64) - int(shift), size)
    return public_vector.index_select(0, shifted.to(torch.long)).tolist()


def _subsetprods_to_signs_local_recursive(
    subset_products_local: torch.Tensor,
    *,
    bit_width: int,
    ring_bits: int,
) -> torch.Tensor:
    bit_width = int(bit_width)
    ring_bits = int(ring_bits)
    if subset_products_local.shape[-1] != (1 << bit_width):
        raise ValueError("subset-product vector length does not match bit_width")
    if bit_width == 0:
        return torch.zeros_like(subset_products_local, dtype=torch.int64)
    half = 1 << (bit_width - 1)
    lower = subset_products_local[..., :half]
    upper = subset_products_local[..., half:]
    signs_lower = _subsetprods_to_signs_local_recursive(lower, bit_width=bit_width - 1, ring_bits=ring_bits)
    signs_upper = _subsetprods_to_signs_local_recursive(upper, bit_width=bit_width - 1, ring_bits=ring_bits)
    upper_empty = upper[..., :1].expand_as(signs_lower)
    lower_empty = lower[..., :1].expand_as(signs_lower)
    first_half = _wrap_small_ring_tensor(-upper_empty + signs_lower - signs_upper, ring_bits=ring_bits)
    second_half = _wrap_small_ring_tensor(lower_empty - upper_empty + signs_upper, ring_bits=ring_bits)
    return torch.cat([first_half, second_half], dim=-1)


def _subsetprods_to_carries_local_recursive(
    subset_products_local: torch.Tensor,
    *,
    bit_width: int,
    ring_bits: int,
) -> torch.Tensor:
    bit_width = int(bit_width)
    ring_bits = int(ring_bits)
    if subset_products_local.shape[-1] != (1 << bit_width):
        raise ValueError("subset-product vector length does not match bit_width")
    if bit_width == 0:
        return subset_products_local.clone()
    half = 1 << (bit_width - 1)
    lower = subset_products_local[..., :half]
    upper = subset_products_local[..., half:]
    carries_lower = _subsetprods_to_carries_local_recursive(lower, bit_width=bit_width - 1, ring_bits=ring_bits)
    carries_upper = _subsetprods_to_carries_local_recursive(upper, bit_width=bit_width - 1, ring_bits=ring_bits)
    lower_empty = lower[..., :1].expand_as(carries_lower)
    upper_empty = upper[..., :1].expand_as(carries_lower)
    first_half = _wrap_small_ring_tensor(carries_lower - carries_upper, ring_bits=ring_bits)
    second_half = _wrap_small_ring_tensor(lower_empty - upper_empty + carries_upper, ring_bits=ring_bits)
    return torch.cat([first_half, second_half], dim=-1)


def _subsetprods_to_small_ltz_local_recursive(
    subset_products_local: torch.Tensor,
    *,
    compare_ring_bits: int,
    ring_bits: int,
) -> torch.Tensor:
    compare_ring_bits = int(compare_ring_bits)
    ring_bits = int(ring_bits)
    if compare_ring_bits <= 0:
        raise ValueError("compare_ring_bits must be positive")
    if subset_products_local.shape[-1] != (1 << compare_ring_bits):
        raise ValueError("subset-product vector length does not match compare_ring_bits")
    half = 1 << (compare_ring_bits - 1)
    lower = subset_products_local[..., :half]
    upper = subset_products_local[..., half:]
    carries_lower = _subsetprods_to_carries_local_recursive(lower, bit_width=compare_ring_bits - 1, ring_bits=ring_bits)
    carries_upper = _subsetprods_to_carries_local_recursive(upper, bit_width=compare_ring_bits - 1, ring_bits=ring_bits)
    lower_empty = lower[..., :1].expand_as(carries_lower)
    upper_empty = upper[..., :1].expand_as(carries_lower)
    first_half = _wrap_small_ring_tensor(lower_empty - upper_empty - carries_lower + 2 * carries_upper, ring_bits=ring_bits)
    second_half = _wrap_small_ring_tensor(upper_empty + carries_lower - 2 * carries_upper, ring_bits=ring_bits)
    return torch.cat([first_half, second_half], dim=-1)


def _subsetprods_to_point_local_recursive(
    subset_products_local: torch.Tensor,
    *,
    bit_width: int,
    ring_bits: int,
) -> torch.Tensor:
    bit_width = int(bit_width)
    ring_bits = int(ring_bits)
    if subset_products_local.shape[-1] != (1 << bit_width):
        raise ValueError("subset-product vector length does not match bit_width")
    if bit_width == 0:
        return subset_products_local.clone()
    half = 1 << (bit_width - 1)
    lower = subset_products_local[..., :half]
    upper = subset_products_local[..., half:]
    point_lower = _subsetprods_to_point_local_recursive(lower, bit_width=bit_width - 1, ring_bits=ring_bits)
    point_upper = _subsetprods_to_point_local_recursive(upper, bit_width=bit_width - 1, ring_bits=ring_bits)
    first_half = _wrap_small_ring_tensor(point_lower - point_upper, ring_bits=ring_bits)
    second_half = point_upper
    return torch.cat([first_half, second_half], dim=-1)


def subsetprods_to_point_add_count(bit_width: int) -> int:
    bit_width = int(bit_width)
    if bit_width <= 0:
        return 0
    return bit_width * (1 << (bit_width - 1))


def _linear_transform_matrix(
    kind: str,
    bit_width: int,
    *,
    ring_bits: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    cache_key = (str(kind), int(bit_width), int(ring_bits), str(device), str(dtype))
    cached = _LINEAR_TRANSFORM_MATRIX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    size = 1 << int(bit_width)
    basis = wrap_signed(torch.eye(size, dtype=torch.int64), int(ring_bits), device=torch.device("cpu"))
    if kind == "sign":
        matrix = _subsetprods_to_signs_local_recursive(basis, bit_width=int(bit_width), ring_bits=int(ring_bits))
    elif kind == "carry":
        matrix = _subsetprods_to_carries_local_recursive(basis, bit_width=int(bit_width), ring_bits=int(ring_bits))
    elif kind == "small_ltz":
        matrix = _subsetprods_to_small_ltz_local_recursive(basis, compare_ring_bits=int(bit_width), ring_bits=int(ring_bits))
    elif kind == "point":
        matrix = _subsetprods_to_point_local_recursive(basis, bit_width=int(bit_width), ring_bits=int(ring_bits))
    else:
        raise ValueError(f"unknown subset-products transform kind: {kind}")
    out = matrix.to(device=device, dtype=dtype).contiguous()
    _LINEAR_TRANSFORM_MATRIX_CACHE[cache_key] = out
    return out


def _apply_linear_subsetprods_transform(
    subset_products_local: torch.Tensor,
    *,
    kind: str,
    bit_width: int,
    ring_bits: int,
) -> torch.Tensor:
    if (
        str(kind) != "sign"
        and int(ring_bits) <= 8
        and _can_use_small_ring_fp16_local_transform(subset_products_local, bit_width=int(bit_width))
    ):
        matrix = _linear_transform_matrix(
            str(kind),
            int(bit_width),
            ring_bits=int(ring_bits),
            device=subset_products_local.device,
            dtype=torch.float16,
        )
        flat = subset_products_local.reshape(-1, 1 << int(bit_width)).to(torch.float16)
        transformed = flat.matmul(matrix).to(torch.float32)
        transformed = transformed.reshape(*subset_products_local.shape)
        return _wrap_signed_fp32(transformed, int(ring_bits))
    if (
        subset_products_local.dtype == torch.float32
        and subset_products_local.device.type == "cuda"
        and _small_ring_fp32_local_transform_enabled()
    ):
        matrix = _linear_transform_matrix(
            str(kind),
            int(bit_width),
            ring_bits=int(ring_bits),
            device=subset_products_local.device,
            dtype=subset_products_local.dtype,
        )
        flat = subset_products_local.reshape(-1, 1 << int(bit_width))
        transformed = flat.matmul(matrix)
        transformed = transformed.reshape(*subset_products_local.shape)
        return _wrap_signed_fp32(transformed, int(ring_bits))
    if kind == "sign":
        return _subsetprods_to_signs_local_recursive(
            subset_products_local,
            bit_width=int(bit_width),
            ring_bits=int(ring_bits),
        )
    if kind == "carry":
        return _subsetprods_to_carries_local_recursive(
            subset_products_local,
            bit_width=int(bit_width),
            ring_bits=int(ring_bits),
        )
    if kind == "small_ltz":
        return _subsetprods_to_small_ltz_local_recursive(
            subset_products_local,
            compare_ring_bits=int(bit_width),
            ring_bits=int(ring_bits),
        )
    if kind == "point":
        return _subsetprods_to_point_local_recursive(
            subset_products_local,
            bit_width=int(bit_width),
            ring_bits=int(ring_bits),
        )
    raise ValueError(f"unknown subset-products transform kind: {kind}")


def _apply_root_linear_transform_from_pieces(
    *,
    kind: str,
    lower_full: torch.Tensor,
    upper_nonempty: torch.Tensor,
    cross_local: torch.Tensor | None,
    bit_width: int,
    ring_bits: int,
) -> torch.Tensor:
    if str(kind) != "sign" and _can_use_small_ring_fp16_local_transform(lower_full, bit_width=int(bit_width)):
        total_size = 1 << int(bit_width)
        lower_count = int(lower_full.shape[-1])
        matrix = _linear_transform_matrix(
            str(kind),
            int(bit_width),
            ring_bits=int(ring_bits),
            device=lower_full.device,
            dtype=torch.float16,
        )
        flat_lower = lower_full.reshape(-1, lower_count).to(torch.float16)
        out = flat_lower.matmul(matrix[:lower_count, :])
        if upper_nonempty.numel() > 0:
            upper_count = int(upper_nonempty.shape[-1])
            suffix_matrix = matrix[lower_count:, :].reshape(upper_count, lower_count, total_size)
            block = torch.cat([upper_nonempty.unsqueeze(-1), cross_local], dim=-1).to(torch.float16)
            out = out + torch.einsum("...ul,uln->...n", block, suffix_matrix)
        out = out.to(torch.float32).reshape(*lower_full.shape[:-1], total_size)
        return _wrap_signed_fp32(out, int(ring_bits))
    if (
        lower_full.dtype == torch.float32
        and lower_full.device.type == "cuda"
        and _small_ring_fp32_local_transform_enabled()
    ):
        total_size = 1 << int(bit_width)
        lower_count = int(lower_full.shape[-1])
        matrix = _linear_transform_matrix(
            str(kind),
            int(bit_width),
            ring_bits=int(ring_bits),
            device=lower_full.device,
            dtype=lower_full.dtype,
        )
        flat_lower = lower_full.reshape(-1, lower_count)
        out = flat_lower.matmul(matrix[:lower_count, :])
        if upper_nonempty.numel() > 0:
            upper_count = int(upper_nonempty.shape[-1])
            suffix_matrix = matrix[lower_count:, :].reshape(upper_count, lower_count, total_size)
            block = torch.cat([upper_nonempty.unsqueeze(-1), cross_local], dim=-1)
            out = out + torch.einsum("...ul,uln->...n", block, suffix_matrix)
        out = out.reshape(*lower_full.shape[:-1], total_size)
        return _wrap_signed_fp32(out, int(ring_bits))
    full = lower_full
    if upper_nonempty.numel() > 0:
        suffix = torch.cat([upper_nonempty.unsqueeze(-1), cross_local], dim=-1).reshape(*lower_full.shape[:-1], -1)
        full = torch.cat([lower_full, suffix], dim=-1)
    return _apply_linear_subsetprods_transform(
        full,
        kind=str(kind),
        bit_width=int(bit_width),
        ring_bits=int(ring_bits),
    )


def sparse_difference_postprocess_add_count(size: int, support_size: int) -> int:
    size = int(size)
    support_size = int(support_size)
    if size <= 0:
        return 0
    return (size - 1) + max(0, support_size - 1) * size + (size - 1)


def multiselectinterval_threshold_payload_public_vectors(
    bit_width: int,
    thresholds: list[int] | torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    bit_width = int(bit_width)
    size = 1 << bit_width
    signed_values = torch.arange(size, dtype=torch.int64, device=device)
    signed_values = torch.where(
        signed_values >= (1 << (bit_width - 1)),
        signed_values - (1 << bit_width),
        signed_values,
    )
    threshold_tensor = torch.as_tensor(thresholds, dtype=torch.int64, device=device).flatten()
    if threshold_tensor.numel() == 0:
        return torch.empty(0, size, dtype=torch.int64, device=device)
    return (signed_values.unsqueeze(0) >= threshold_tensor.unsqueeze(-1)).to(torch.int64)


def multiselectinterval_bucket_public_vector(
    bit_width: int,
    thresholds: list[int] | torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    threshold_payload = multiselectinterval_threshold_payload_public_vectors(
        int(bit_width),
        thresholds,
        device=device,
    )
    if threshold_payload.numel() == 0:
        return torch.zeros(1 << int(bit_width), dtype=torch.int64, device=device)
    return threshold_payload.sum(dim=0)


def sparse_difference_support(public_vector: torch.Tensor) -> list[tuple[int, int]]:
    if public_vector.ndim != 1:
        raise ValueError("public_vector must be one-dimensional")
    diff = public_vector.to(torch.int64) - torch.roll(public_vector.to(torch.int64), shifts=1, dims=0)
    support = torch.nonzero(diff, as_tuple=False).flatten().tolist()
    return [(int(index), int(diff[index].item())) for index in support]


def multiselectinterval_threshold_payload_add_count(bit_width: int, threshold_count: int) -> int:
    size = 1 << int(bit_width)
    return subsetprods_to_point_add_count(bit_width) + int(threshold_count) * sparse_difference_postprocess_add_count(size, 2)


def multiselectinterval_bucket_add_count(bit_width: int, threshold_count: int) -> int:
    size = 1 << int(bit_width)
    return subsetprods_to_point_add_count(bit_width) + sparse_difference_postprocess_add_count(size, int(threshold_count) + 1)


def point_to_shifted_sparse_diff_payload_local(
    point_vector_local: torch.Tensor,
    *,
    public_vectors: torch.Tensor,
    ring_bits: int,
) -> torch.Tensor:
    ring_bits = int(ring_bits)
    if point_vector_local.ndim < 1:
        raise ValueError("point_vector_local must have at least one dimension")
    if public_vectors.ndim < 1:
        raise ValueError("public_vectors must have at least one dimension")
    size = point_vector_local.shape[-1]
    if public_vectors.shape[-1] != size:
        raise ValueError("public_vectors domain does not match point-vector length")

    payload_shape = tuple(int(dim) for dim in public_vectors.shape[:-1])
    flat_public = public_vectors.to(point_vector_local.device, dtype=torch.int64).reshape(-1, size)
    neg_indices = torch.remainder(-torch.arange(size, dtype=torch.int64, device=point_vector_local.device), size)
    batch_shape = point_vector_local.shape[:-1]

    if ring_bits == 1:
        point_bits = torch.ne(point_vector_local, 0).to(torch.int8)
        flat_rows = int(math.prod(batch_shape)) if batch_shape else 1
        point_bits_flat = point_bits.reshape(flat_rows, size)
        output_bits_flat = torch.empty(
            flat_rows,
            int(flat_public.shape[0]),
            size,
            dtype=torch.int8,
            device=point_vector_local.device,
        )
        bytes_per_row = max(1, int(size * 8))
        max_chunk_rows = max(1, int(_ring1_sparse_diff_max_temp_bytes() // bytes_per_row))
        for output_idx, public_vector in enumerate(flat_public):
            public_bits = torch.remainder(public_vector, 2).to(torch.int8)
            coeff_at_zero = public_bits.index_select(0, neg_indices.to(torch.long)).view(1, size)
            support = sparse_difference_support(public_vector)
            for chunk_start in range(0, flat_rows, max_chunk_rows):
                chunk_end = min(flat_rows, chunk_start + max_chunk_rows)
                point_chunk = point_bits_flat[chunk_start:chunk_end]
                base_local = torch.remainder(
                    torch.sum(torch.bitwise_and(point_chunk, coeff_at_zero), dim=-1, dtype=torch.int16),
                    2,
                ).to(torch.int8)
                target_chunk = output_bits_flat[chunk_start:chunk_end, int(output_idx)]
                if not support:
                    target_chunk[:] = base_local.unsqueeze(-1)
                    continue
                delta_local = torch.zeros_like(point_chunk, dtype=torch.int8, device=point_vector_local.device)
                for location, coeff in support:
                    if int(coeff) & 1:
                        delta_local = torch.bitwise_xor(delta_local, torch.roll(point_chunk, shifts=int(location), dims=-1))
                target_chunk[..., 0] = base_local
                target_chunk[..., 1:] = torch.remainder(
                    base_local.unsqueeze(-1).to(torch.int16)
                    + torch.cumsum(delta_local[..., 1:].to(torch.int16), dim=-1),
                    2,
                ).to(torch.int8)
        return output_bits_flat.reshape(*batch_shape, *payload_shape, size)

    outputs: list[torch.Tensor] = []

    for public_vector in flat_public:
        coeff_at_zero = public_vector.index_select(0, neg_indices.to(torch.long))
        coeff_view = coeff_at_zero.view(*([1] * len(batch_shape)), size)
        base_local = wrap_signed(
            (point_vector_local * coeff_view).sum(dim=-1),
            ring_bits,
            device=point_vector_local.device,
        )
        support = sparse_difference_support(public_vector)
        if not support:
            reconstructed = base_local.unsqueeze(-1).expand(*batch_shape, size)
            outputs.append(reconstructed)
            continue
        delta_local = torch.zeros_like(point_vector_local, dtype=torch.int64, device=point_vector_local.device)
        for location, coeff in support:
            shifted_point = torch.roll(point_vector_local, shifts=int(location), dims=-1)
            delta_local = wrap_signed(
                delta_local + int(coeff) * shifted_point,
                ring_bits,
                device=point_vector_local.device,
            )
        tail = wrap_signed(
            base_local.unsqueeze(-1) + torch.cumsum(delta_local[..., 1:], dim=-1),
            ring_bits,
            device=point_vector_local.device,
        )
        outputs.append(torch.cat([base_local.unsqueeze(-1), tail], dim=-1))

    stacked = torch.stack(outputs, dim=-2)
    return stacked.reshape(*batch_shape, *payload_shape, size)


def point_to_shifted_dense_payload_local(
    point_vector_local: torch.Tensor,
    *,
    public_values: torch.Tensor,
    ring_bits: int,
    point_ring_bits: int | None = None,
) -> torch.Tensor:
    ring_bits = int(ring_bits)
    if point_vector_local.ndim < 1:
        raise ValueError("point_vector_local must have at least one dimension")
    if public_values.ndim < 1:
        raise ValueError("public_values must have at least one dimension")
    domain = int(point_vector_local.shape[-1])
    if int(public_values.shape[-1]) != domain:
        raise ValueError("public_values domain does not match point-vector length")

    batch_shape = tuple(int(dim) for dim in point_vector_local.shape[:-1])
    payload_shape = tuple(int(dim) for dim in public_values.shape[:-1])
    dense_rows = torch.stack(
        [torch.roll(public_values.to(torch.int64), shifts=int(shift), dims=-1) for shift in range(domain)],
        dim=0,
    ).to(point_vector_local.device)

    point_ring_bits = int(point_ring_bits) if point_ring_bits is not None else None
    point_values = point_vector_local
    if point_ring_bits == 1:
        if point_values.dtype.is_floating_point:
            point_values = torch.round(point_values).to(torch.int64)
        else:
            point_values = point_values.to(torch.int64)
        point_values = wrap_unsigned(point_values, 1, device=point_vector_local.device)
    elif not point_values.dtype.is_floating_point:
        point_values = point_values.to(torch.int64)

    if point_values.dtype.is_floating_point:
        shifted = torch.tensordot(
            point_values.to(torch.float32),
            dense_rows.to(torch.float32),
            dims=([-1], [0]),
        )
        return wrap_signed(torch.round(shifted).to(torch.int64), ring_bits, device=point_vector_local.device)

    point_values = point_values.to(torch.int64)
    shifted = torch.zeros(
        *batch_shape,
        *payload_shape,
        domain,
        dtype=torch.int64,
        device=point_vector_local.device,
    )
    dense_rows = dense_rows.to(torch.int64)
    row_view_shape = (1,) * len(batch_shape) + tuple(payload_shape) + (domain,)
    coeff_view_shape = tuple(batch_shape) + (1,) * (len(payload_shape) + 1)
    for shift in range(domain):
        shifted = shifted + point_values[..., shift].view(coeff_view_shape) * dense_rows[shift].view(row_view_shape)
    return wrap_signed(shifted.to(torch.int64), ring_bits, device=point_vector_local.device)


def subsetprods_to_signs_local(
    subset_products_local: torch.Tensor,
    *,
    bit_width: int,
    ring_bits: int,
) -> torch.Tensor:
    return _apply_linear_subsetprods_transform(
        subset_products_local,
        kind="sign",
        bit_width=int(bit_width),
        ring_bits=int(ring_bits),
    )


def subsetprods_to_carries_local(
    subset_products_local: torch.Tensor,
    *,
    bit_width: int,
    ring_bits: int,
) -> torch.Tensor:
    return _apply_linear_subsetprods_transform(
        subset_products_local,
        kind="carry",
        bit_width=int(bit_width),
        ring_bits=int(ring_bits),
    )


def subsetprods_to_small_ltz_local(
    subset_products_local: torch.Tensor,
    *,
    compare_ring_bits: int,
    ring_bits: int,
) -> torch.Tensor:
    return _apply_linear_subsetprods_transform(
        subset_products_local,
        kind="small_ltz",
        bit_width=int(compare_ring_bits),
        ring_bits=int(ring_bits),
    )


def subsetprods_to_point_local(
    subset_products_local: torch.Tensor,
    *,
    bit_width: int,
    ring_bits: int,
) -> torch.Tensor:
    return _apply_linear_subsetprods_transform(
        subset_products_local,
        kind="point",
        bit_width=int(bit_width),
        ring_bits=int(ring_bits),
    )


def subsetprods_to_sparse_diff_payload_local(
    subset_products_local: torch.Tensor,
    *,
    bit_width: int,
    public_vectors: torch.Tensor,
    ring_bits: int,
) -> torch.Tensor:
    point_vector_local = subsetprods_to_point_local(
        subset_products_local,
        bit_width=int(bit_width),
        ring_bits=int(ring_bits),
    )
    return point_to_shifted_sparse_diff_payload_local(
        point_vector_local,
        public_vectors=public_vectors,
        ring_bits=int(ring_bits),
    )


@dataclass
class SubsetProdsMaterialized:
    mask: RealReducedTensor | None
    subset_products: torch.Tensor


@dataclass
class SignGateMaterialized:
    mask: RealReducedTensor
    sign_table: RealReducedTensor


@dataclass
class SmallLTZMaterialized:
    shift_mask: RealReducedTensor
    ltz_table: RealReducedTensor


@dataclass
class SmallLUTMaterialized:
    shift_mask: RealReducedTensor
    lut_table: RealReducedTensor


@dataclass(frozen=True)
class LTRandSubsetProdsSpec:
    prefix: str
    shape: tuple[int, ...]
    input_ring_bits: int
    trunc_bits: int
    digit_bits: int
    output_ring_bits: int
    small_ltz_use_b2a: bool
    include_small_ltz: bool = True


@dataclass(frozen=True)
class SmallLTZSubsetProdsSpec:
    prefix: str
    shape: tuple[int, ...]
    compare_ring_bits: int
    output_ring_bits: int
    table_ring_bits: int


@dataclass(frozen=True)
class SignSubsetProdsSpec:
    prefix: str
    output_key: str
    shape: tuple[int, ...]
    digit_bit_width: int
    compare_ring_bits: int
    mask_ring_bits: int


@dataclass(frozen=True)
class DenseSmallLUTSubsetProdsSpec:
    prefix: str
    shape: tuple[int, ...]
    input_ring_bits: int
    output_ring_bits: int
    values_fp: torch.Tensor | None = None
    public_vectors: torch.Tensor | None = None


@dataclass(frozen=True)
class PointSelectorSubsetProdsSpec:
    prefix: str
    shape: tuple[int, ...]
    input_ring_bits: int


@dataclass
class _SubsetProdNode:
    prefix: str
    bit_width: int
    height: int
    lower: _SubsetProdNode | None = None
    upper: _SubsetProdNode | None = None
    mask: RealReducedTensor | None = None
    subset_products: torch.Tensor | None = None


@dataclass
class _MulRoundRequest:
    node: _SubsetProdNode
    left_local: torch.Tensor
    right_local: torch.Tensor
    preproc_key: str
    ring_bits: int
    pair_start: int = 0
    pair_end: int | None = None
    lower_start: int = 0
    lower_end: int | None = None
    upper_start: int = 0
    upper_end: int | None = None


@dataclass(frozen=True)
class _MulOpenSpec:
    key: tuple[object, ...]
    local: torch.Tensor
    preproc_key: str
    mask_suffix: str
    start: int
    end: int | None
    ring_bits: int
    prefer_small_dtype: bool


@dataclass
class _SubsetProdTask:
    root: _SubsetProdNode
    shape: tuple[int, ...]
    mask_ring_bits: int
    output_ring_bits: int


def preload_subsetprods_resources(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    bit_width: int,
    mask_ring_bits: int,
    output_ring_bits: int,
) -> None:
    bit_width = int(bit_width)
    if bit_width <= 0:
        raise ValueError("bit_width must be positive")
    clear_mask = _random_unsigned(
        tuple(shape),
        bit_width,
        generator=dealer.rng,
        device=dealer.device,
    )
    preload_subsetprods_resources_from_clear_mask(
        dealer,
        prefix,
        tuple(shape),
        clear_mask,
        bit_width=bit_width,
        bit_offset=0,
        mask_ring_bits=int(mask_ring_bits),
        output_ring_bits=int(output_ring_bits),
    )


def preload_subsetprods_resources_from_clear_mask(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    clear_mask_unsigned: torch.Tensor,
    *,
    bit_width: int,
    bit_offset: int,
    mask_ring_bits: int,
    output_ring_bits: int,
    store_clear_mask: bool = True,
) -> None:
    bit_width = int(bit_width)
    bit_offset = int(bit_offset)
    mask_ring_bits = int(mask_ring_bits)
    output_ring_bits = int(output_ring_bits)
    if bit_width <= 0:
        raise ValueError("bit_width must be positive")
    if tuple(clear_mask_unsigned.shape) != tuple(shape):
        raise ValueError("clear_mask_unsigned shape must match the requested subset-products shape")
    if store_clear_mask:
        mask_slice = torch.bitwise_and(
            torch.bitwise_right_shift(clear_mask_unsigned.to(torch.int64), bit_offset),
            (1 << bit_width) - 1,
        )
        dealer.add_shared_tensor(f"{prefix}/clear_mask", mask_slice, ring_bits=mask_ring_bits)
    if bit_width == 1:
        bit_value = torch.bitwise_and(
            torch.bitwise_right_shift(clear_mask_unsigned.to(torch.int64), bit_offset),
            1,
        )
        dealer.add_shared_tensor(
            f"{prefix}/randbit/mask_bit_arith",
            bit_value,
            ring_bits=output_ring_bits,
        )
        if int(mask_ring_bits) != int(output_ring_bits):
            dealer.add_shared_tensor(
                f"{prefix}/randbit/mask_bit_mask",
                bit_value,
                ring_bits=mask_ring_bits,
            )
        return
    lower_width = (bit_width + 1) // 2
    upper_width = bit_width - lower_width
    preload_subsetprods_resources_from_clear_mask(
        dealer,
        f"{prefix}/lower",
        shape,
        clear_mask_unsigned,
        bit_width=lower_width,
        bit_offset=bit_offset,
        mask_ring_bits=mask_ring_bits,
        output_ring_bits=output_ring_bits,
        store_clear_mask=False,
    )
    preload_subsetprods_resources_from_clear_mask(
        dealer,
        f"{prefix}/upper",
        shape,
        clear_mask_unsigned,
        bit_width=upper_width,
        bit_offset=bit_offset + lower_width,
        mask_ring_bits=mask_ring_bits,
        output_ring_bits=output_ring_bits,
        store_clear_mask=False,
    )
    dealer.add_outer_mul_triple(
        f"{prefix}/mul",
        tuple(shape),
        lower_count=(1 << lower_width) - 1,
        upper_count=(1 << upper_width) - 1,
        ring_bits=output_ring_bits,
    )


def preload_sign_subsetprods_resources_from_clear_mask(
    dealer: OfflineDealer,
    spec: SignSubsetProdsSpec,
    clear_mask_unsigned: torch.Tensor,
    *,
    bit_offset: int,
) -> None:
    preload_subsetprods_resources_from_clear_mask(
        dealer,
        str(spec.prefix),
        tuple(spec.shape),
        clear_mask_unsigned,
        bit_width=int(spec.digit_bit_width),
        bit_offset=int(bit_offset),
        mask_ring_bits=int(spec.mask_ring_bits),
        output_ring_bits=int(spec.compare_ring_bits),
    )


def _build_subsetprod_tree(prefix: str, bit_width: int) -> _SubsetProdNode:
    bit_width = int(bit_width)
    if bit_width == 1:
        return _SubsetProdNode(prefix=str(prefix), bit_width=1, height=0)
    lower_width = (bit_width + 1) // 2
    upper_width = bit_width - lower_width
    lower = _build_subsetprod_tree(f"{prefix}/lower", lower_width)
    upper = _build_subsetprod_tree(f"{prefix}/upper", upper_width)
    return _SubsetProdNode(
        prefix=str(prefix),
        bit_width=bit_width,
        height=1 + max(lower.height, upper.height),
        lower=lower,
        upper=upper,
    )


def _materialize_subsetprod_leaves(
    session: RealMPCSession,
    node: _SubsetProdNode,
    *,
    shape: tuple[int, ...],
    mask_ring_bits: int,
    output_ring_bits: int,
    preserve_small_ring_float: bool = False,
) -> None:
    if node.bit_width == 1:
        bit_low_ring = _load_randbit_arith(session, f"{node.prefix}/randbit", ring_bits=int(output_ring_bits))
        if int(mask_ring_bits) == int(output_ring_bits):
            mask_small = bit_low_ring.downcast(int(mask_ring_bits))
        else:
            mask_key = f"{node.prefix}/randbit/mask_bit_mask"
            if session.preproc_cache.get(mask_key) is not None:
                mask_small = RealReducedTensor(
                    session,
                    session.preproc_tensor(mask_key, ring_bits=int(mask_ring_bits)),
                    ring_bits=int(mask_ring_bits),
                    frac_bits=0,
                )
            else:
                mask_small = bit_low_ring.downcast(int(mask_ring_bits))
        one_local = _public_local_constant(session, shape, 1, ring_bits=int(output_ring_bits))
        subset_products_local = torch.cat([one_local.unsqueeze(-1), bit_low_ring.local_share.unsqueeze(-1)], dim=-1)
        node.mask = mask_small
        if preserve_small_ring_float:
            subset_products_local = _subsetprods_work_tensor(
                subset_products_local,
                ring_bits=int(output_ring_bits),
            )
        node.subset_products = subset_products_local
        return
    assert node.lower is not None
    assert node.upper is not None
    _materialize_subsetprod_leaves(
        session,
        node.lower,
        shape=shape,
        mask_ring_bits=mask_ring_bits,
        output_ring_bits=output_ring_bits,
        preserve_small_ring_float=bool(preserve_small_ring_float),
    )
    _materialize_subsetprod_leaves(
        session,
        node.upper,
        shape=shape,
        mask_ring_bits=mask_ring_bits,
        output_ring_bits=output_ring_bits,
        preserve_small_ring_float=bool(preserve_small_ring_float),
    )


def _collect_nodes_at_height(node: _SubsetProdNode, target_height: int, out: list[_SubsetProdNode]) -> None:
    if node.height == target_height and node.bit_width > 1:
        out.append(node)
        return
    if node.lower is not None:
        _collect_nodes_at_height(node.lower, target_height, out)
    if node.upper is not None:
        _collect_nodes_at_height(node.upper, target_height, out)


_DEFAULT_MUL_ROUND_MAX_PAYLOAD_BYTES = 256 * 1024 * 1024


def _mul_round_max_payload_bytes(session: RealMPCSession) -> int:
    configured = os.environ.get("ACTFUNCTION_PREP_MUL_ALLREDUCE_MAX_MB")
    if configured is not None:
        try:
            value_mb = int(configured)
        except ValueError as exc:
            raise ValueError("ACTFUNCTION_PREP_MUL_ALLREDUCE_MAX_MB must be an integer") from exc
        if value_mb <= 0:
            raise ValueError("ACTFUNCTION_PREP_MUL_ALLREDUCE_MAX_MB must be positive")
        return int(value_mb) * 1024 * 1024
    if session.device.type != "cuda":
        return _DEFAULT_MUL_ROUND_MAX_PAYLOAD_BYTES
    try:
        device_index = session.device.index if session.device.index is not None else torch.cuda.current_device()
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device_index)
    except RuntimeError:
        return _DEFAULT_MUL_ROUND_MAX_PAYLOAD_BYTES
    safe_budget = max(64 * 1024 * 1024, int(free_bytes // 12))
    return min(_DEFAULT_MUL_ROUND_MAX_PAYLOAD_BYTES, safe_budget)


def _mul_round_open_max_payload_bytes(session: RealMPCSession) -> int:
    configured = os.environ.get("ACTFUNCTION_PREP_MUL_OPEN_MAX_MB")
    if configured is not None:
        try:
            value_mb = int(configured)
        except ValueError as exc:
            raise ValueError("ACTFUNCTION_PREP_MUL_OPEN_MAX_MB must be an integer") from exc
        if value_mb <= 0:
            raise ValueError("ACTFUNCTION_PREP_MUL_OPEN_MAX_MB must be positive")
        return int(value_mb) * 1024 * 1024
    if session.device.type != "cuda":
        return _mul_round_max_payload_bytes(session)
    try:
        device_index = session.device.index if session.device.index is not None else torch.cuda.current_device()
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device_index)
    except RuntimeError:
        return _mul_round_max_payload_bytes(session)
    base_budget = _mul_round_max_payload_bytes(session)
    packed_budget = min(2 * 1024 * 1024 * 1024, max(64 * 1024 * 1024, int(free_bytes // 4)))
    return max(base_budget, packed_budget)


def _mul_round_request_max_payload_bytes(session: RealMPCSession) -> int:
    configured = os.environ.get("ACTFUNCTION_PREP_MUL_REQUEST_MAX_MB")
    if configured is not None:
        try:
            value_mb = int(configured)
        except ValueError as exc:
            raise ValueError("ACTFUNCTION_PREP_MUL_REQUEST_MAX_MB must be an integer") from exc
        if value_mb <= 0:
            raise ValueError("ACTFUNCTION_PREP_MUL_REQUEST_MAX_MB must be positive")
        return int(value_mb) * 1024 * 1024
    return max(32 * 1024 * 1024, _mul_round_max_payload_bytes(session) // 2)


def _preproc_tensor_slice(
    session: RealMPCSession,
    key: str,
    *,
    start: int,
    end: int | None,
    preserve_dtype: bool,
    ring_bits: int,
) -> torch.Tensor:
    cached_value = session.preproc_cache.get(key)
    unpacked = _unpack_compact_preproc_tensor(cached_value)
    if isinstance(unpacked, torch.Tensor) and unpacked.device == session.device:
        tensor = session.preproc_tensor(key, preserve_dtype=preserve_dtype, ring_bits=int(ring_bits))
        return tensor[..., start:end] if (start != 0 or end is not None) else tensor
    if isinstance(cached_value, torch.Tensor) and cached_value.device == session.device:
        tensor = session.preproc_tensor(key, preserve_dtype=preserve_dtype, ring_bits=int(ring_bits))
        return tensor[..., start:end] if (start != 0 or end is not None) else tensor
    if unpacked is not None:
        tensor = unpacked
    elif isinstance(cached_value, torch.Tensor):
        tensor = cached_value
    else:
        raise TypeError(f"preprocessing key '{key}' is not a tensor")
    if preserve_dtype:
        if tensor.device != session.device:
            tensor = tensor.to(device=session.device)
    elif tensor.device != session.device or tensor.dtype != torch.int64:
        tensor = tensor.to(device=session.device, dtype=torch.int64)
    session._record_preproc_tensor_use(
        key,
        cached_value=cached_value,
        tensor=tensor,
        ring_bits=int(ring_bits),
    )
    if start != 0 or end is not None:
        tensor = tensor[..., start:end]
    return tensor


def _append_tiled_mul_requests(
    session: RealMPCSession,
    requests: list[_MulRoundRequest],
    *,
    node: _SubsetProdNode,
    shape: tuple[int, ...],
    ring_bits: int,
) -> None:
    assert node.lower is not None
    assert node.upper is not None
    assert node.lower.subset_products is not None
    assert node.upper.subset_products is not None

    lower_nonempty = node.lower.subset_products[..., 1:]
    upper_nonempty = node.upper.subset_products[..., 1:]
    lower_nonempty_count = int(lower_nonempty.shape[-1])
    upper_nonempty_count = int(upper_nonempty.shape[-1])
    if lower_nonempty_count <= 0 or upper_nonempty_count <= 0:
        return

    base_elements = 1
    for dim in shape:
        base_elements *= int(dim)
    element_bytes = 4 if _can_use_small_ring_fp32(session, ring_bits=int(ring_bits)) else 8
    bytes_per_value = base_elements * element_bytes
    max_request_bytes = _mul_round_request_max_payload_bytes(session)
    # A single request materializes both left and right masked tensors, plus
    # their corresponding preprocessed slices, before the collective. Budget
    # terms conservatively so one side alone cannot consume the whole request
    # envelope on long-context cases.
    max_terms_per_request = max(1, int(max_request_bytes // max(1, 2 * bytes_per_value)))
    if lower_nonempty_count <= max_terms_per_request:
        max_upper_per_request = max(1, max_terms_per_request - lower_nonempty_count)
        left_local = lower_nonempty
        for upper_start in range(0, upper_nonempty_count, max_upper_per_request):
            upper_end = min(upper_nonempty_count, upper_start + max_upper_per_request)
            right_local = upper_nonempty[..., upper_start:upper_end]
            pair_start = upper_start * lower_nonempty_count
            pair_end = upper_end * lower_nonempty_count
            requests.append(
                _MulRoundRequest(
                    node=node,
                    left_local=left_local,
                    right_local=right_local,
                    preproc_key=f"{node.prefix}/mul",
                    ring_bits=int(ring_bits),
                    pair_start=int(pair_start),
                    pair_end=int(pair_end),
                    lower_start=0,
                    lower_end=None,
                    upper_start=int(upper_start),
                    upper_end=int(upper_end),
                )
            )
        return

    max_lower_per_request = max_terms_per_request
    for upper_start in range(0, upper_nonempty_count):
        upper_end = upper_start + 1
        right_local = upper_nonempty[..., upper_start:upper_end]
        for lower_start in range(0, lower_nonempty_count, max_lower_per_request):
            lower_end = min(lower_nonempty_count, lower_start + max_lower_per_request)
            left_local = lower_nonempty[..., lower_start:lower_end]
            pair_start = upper_start * lower_nonempty_count + lower_start
            pair_end = upper_start * lower_nonempty_count + lower_end
            requests.append(
                _MulRoundRequest(
                    node=node,
                    left_local=left_local,
                    right_local=right_local,
                    preproc_key=f"{node.prefix}/mul",
                    ring_bits=int(ring_bits),
                    pair_start=int(pair_start),
                    pair_end=int(pair_end),
                    lower_start=int(lower_start),
                    lower_end=int(lower_end),
                    upper_start=int(upper_start),
                    upper_end=int(upper_end),
                )
            )


def _all_reduce_batched_preproc_payloads(session: RealMPCSession, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    if not tensors:
        return []
    backend = getattr(session.comm, "distributed_backend", None)
    if not dist.is_available() or not dist.is_initialized() or backend is None:
        return session._communicator_all_reduce_batched(tensors)
    if tensors[0].device.type == "cuda" and str(backend).lower() != "nccl":
        return session._communicator_all_reduce_batched(tensors)
    if not _group_batched_preproc_allreduce_enabled():
        group = getattr(session.comm, "main_group", None)
        payload_bytes = sum(int(tensor.numel()) * int(tensor.element_size()) for tensor in tensors)
        with session.timed("prep_subsetprods/transport_allreduce", device=tensors[0].device):
            requests = [dist.all_reduce(tensor, group=group, async_op=True) for tensor in tensors]
            for request in requests:
                request.wait()
        elapsed = 0.0
        session._record_custom_communication(
            rounds=1,
            bytes_sent=(int(session.world_size) - 1) * payload_bytes,
            payload_bytes=(int(session.world_size) - 1) * payload_bytes,
            time_s=elapsed,
        )
        return tensors
    group = getattr(session.comm, "main_group", None)
    payload_bytes = sum(int(tensor.numel()) * int(tensor.element_size()) for tensor in tensors)
    grouped_specs: dict[torch.dtype, list[tuple[int, torch.Size, int]]] = {}
    grouped_payloads: dict[torch.dtype, list[torch.Tensor]] = {}
    for idx, tensor in enumerate(tensors):
        flat = tensor.reshape(-1).contiguous()
        grouped_specs.setdefault(flat.dtype, []).append((idx, tensor.shape, int(flat.numel())))
        grouped_payloads.setdefault(flat.dtype, []).append(flat)
    requests: list[object] = []
    reduced_payloads: dict[torch.dtype, torch.Tensor] = {}
    with session.timed("prep_subsetprods/transport_allreduce", device=tensors[0].device):
        for dtype, payload_group in grouped_payloads.items():
            if len(payload_group) == 1:
                reduced = payload_group[0]
            else:
                reduced = torch.cat(payload_group, dim=0)
            reduced_payloads[dtype] = reduced
            requests.append(dist.all_reduce(reduced, group=group, async_op=True))
        for request in requests:
            request.wait()
    elapsed = 0.0
    session._record_custom_communication(
        rounds=1,
        bytes_sent=(int(session.world_size) - 1) * payload_bytes,
        payload_bytes=(int(session.world_size) - 1) * payload_bytes,
        time_s=elapsed,
    )
    outputs: list[torch.Tensor | None] = [None] * len(tensors)
    for dtype, specs in grouped_specs.items():
        reduced = reduced_payloads[dtype]
        offset = 0
        for idx, shape, count in specs:
            outputs[idx] = reduced[offset : offset + count].reshape(shape)
            offset += count
    if any(tensor is None for tensor in outputs):
        raise RuntimeError("missing all-reduce outputs for preproc payload batch")
    return [tensor for tensor in outputs if tensor is not None]


def _packed_gather_batched_preproc_payloads(
    session: RealMPCSession,
    tensors: list[torch.Tensor],
    *,
    ring_bits_by_tensor: list[int],
    prefer_small_dtype_by_tensor: list[bool] | None = None,
) -> list[torch.Tensor] | None:
    if not tensors or not _packed_batched_preproc_payloads_enabled():
        return None
    if len(tensors) != len(ring_bits_by_tensor):
        raise ValueError("packed preproc payload metadata length mismatch")
    if prefer_small_dtype_by_tensor is None:
        prefer_small_dtype_by_tensor = [False] * len(tensors)
    if len(tensors) != len(prefer_small_dtype_by_tensor):
        raise ValueError("packed preproc small-dtype metadata length mismatch")
    device = tensors[0].device
    if any(tensor.device != device for tensor in tensors):
        return None
    if not session._can_use_packed_open_collective(device=device):
        return None

    layout: list[tuple[torch.Size, int, int, int, int]] = []
    total_raw_bytes = 0
    total_packed_bytes = 0
    max_pack_temp_bytes = 0
    for tensor, ring_bits in zip(tensors, ring_bits_by_tensor):
        num_values = int(tensor.numel())
        packed_bytes = _packed_num_bytes(num_values, int(ring_bits))
        layout.append((tensor.shape, num_values, int(ring_bits), total_packed_bytes, packed_bytes))
        total_raw_bytes += num_values * int(tensor.element_size())
        total_packed_bytes += packed_bytes
        max_pack_temp_bytes = max(max_pack_temp_bytes, num_values * 8)
        session.record_debug_counter(
            "packed_preproc_transport",
            f"ring_bits_{int(ring_bits)}",
            tensors=1,
            values=num_values,
            raw_bytes=num_values * int(tensor.element_size()),
            packed_bytes=packed_bytes,
        )
    if total_packed_bytes >= total_raw_bytes:
        return None
    if max_pack_temp_bytes > _packed_batched_preproc_max_temp_bytes():
        return None

    payload = torch.empty(total_packed_bytes, dtype=torch.uint8, device=device)
    with session.timed("prep_subsetprods/transport_pack", device=device):
        for tensor, (_shape, _num_values, ring_bits, offset, packed_bytes) in zip(tensors, layout):
            if packed_bytes == 0:
                continue
            local_unsigned = wrap_unsigned(tensor.reshape(-1).to(torch.int64), int(ring_bits), device=device)
            payload[offset : offset + packed_bytes] = _pack_unsigned_values(local_unsigned, int(ring_bits))

    with session.timed("prep_subsetprods/transport_collective", device=device):
        gathered = session._all_gather_packed_bytes(payload)
    outputs: list[torch.Tensor] = []
    with session.timed("prep_subsetprods/transport_unpack_reduce", device=device):
        for (shape, num_values, ring_bits, offset, packed_bytes), prefer_small_dtype in zip(layout, prefer_small_dtype_by_tensor):
            use_small_dtype = bool(prefer_small_dtype) and int(ring_bits) <= 16
            accumulator_dtype = torch.int16 if use_small_dtype else torch.int64
            accumulator = torch.zeros(num_values, dtype=accumulator_dtype, device=device)
            if packed_bytes:
                reduced_packed = _reduce_packed_unsigned_values(
                    gathered[:, offset : offset + packed_bytes],
                    int(ring_bits),
                )
                if reduced_packed is not None:
                    if use_small_dtype:
                        accumulator = _unpack_unsigned_values_compact(
                            reduced_packed,
                            num_values=num_values,
                            ring_bits=int(ring_bits),
                        )
                    else:
                        accumulator = _unpack_unsigned_values(
                            reduced_packed,
                            num_values=num_values,
                            ring_bits=int(ring_bits),
                        )
                else:
                    for rank_idx in range(int(session.world_size)):
                        if use_small_dtype:
                            unpacked = _unpack_unsigned_values_compact(
                                gathered[rank_idx, offset : offset + packed_bytes],
                                num_values=num_values,
                                ring_bits=int(ring_bits),
                            )
                            mask = (1 << int(ring_bits)) - 1
                            accumulator = torch.bitwise_and(accumulator + unpacked.to(accumulator_dtype), mask).to(accumulator_dtype)
                        else:
                            unpacked = _unpack_unsigned_values(
                                gathered[rank_idx, offset : offset + packed_bytes],
                                num_values=num_values,
                                ring_bits=int(ring_bits),
                            )
                            accumulator = wrap_unsigned(accumulator + unpacked, int(ring_bits), device=device)
            outputs.append(accumulator.reshape(shape))
    return outputs


def _open_preproc_payloads_modular(
    session: RealMPCSession,
    payloads: list[torch.Tensor],
    *,
    ring_bits_by_tensor: list[int],
    prefer_small_dtype_by_tensor: list[bool],
) -> list[torch.Tensor]:
    if not payloads:
        return []
    if len(payloads) != len(ring_bits_by_tensor):
        raise ValueError("preproc payload metadata length mismatch")
    if len(payloads) != len(prefer_small_dtype_by_tensor):
        raise ValueError("preproc payload small-dtype metadata length mismatch")

    opened: list[torch.Tensor | None] = [None] * len(payloads)
    raw_indices: list[int] = []
    raw_index_set: set[int] = set()
    can_pack = (
        _packed_batched_preproc_payloads_enabled()
        and session._can_use_packed_open_collective(device=payloads[0].device)
    )

    packed_entries: list[tuple[int, int, int, torch.Tensor, int, bool]] = []
    for idx, (payload, ring_bits, prefer_small_dtype) in enumerate(
        zip(payloads, ring_bits_by_tensor, prefer_small_dtype_by_tensor)
    ):
        if int(payload.numel()) == 0:
            opened[idx] = payload.clone()
            continue
        if not can_pack or not _preproc_payload_pack_enabled_for_tensor(payload, ring_bits=int(ring_bits)):
            raw_indices.append(idx)
            raw_index_set.add(idx)
            continue
        flat = payload.reshape(-1).contiguous()
        packed_entries.append((idx, 0, int(flat.numel()), flat, int(ring_bits), bool(prefer_small_dtype)))

    chunks_by_index: dict[int, list[tuple[int, int, torch.Tensor]]] = {}
    if packed_entries:
        parts = _packed_gather_batched_preproc_payloads(
            session,
            [entry[3] for entry in packed_entries],
            ring_bits_by_tensor=[entry[4] for entry in packed_entries],
            prefer_small_dtype_by_tensor=[entry[5] for entry in packed_entries],
        )
        if parts is None:
            for entry in packed_entries:
                idx = int(entry[0])
                if idx not in raw_index_set:
                    raw_indices.append(idx)
                    raw_index_set.add(idx)
                chunks_by_index.pop(idx, None)
        else:
            for (idx, start, end, _payload, _ring_bits, _prefer), part in zip(packed_entries, parts):
                if int(idx) not in raw_index_set:
                    chunks_by_index.setdefault(idx, []).append((int(start), int(end), part.reshape(-1)))

    for idx, chunks in chunks_by_index.items():
        chunks.sort(key=lambda item: item[0])
        if len(chunks) == 1 and chunks[0][0] == 0 and chunks[0][1] == int(payloads[idx].numel()):
            opened[idx] = chunks[0][2].reshape_as(payloads[idx])
            continue
        opened_flat = torch.empty(
            int(payloads[idx].numel()),
            dtype=chunks[0][2].dtype,
            device=payloads[idx].device,
        )
        for start, end, part in chunks:
            opened_flat[int(start) : int(end)] = part
        opened[idx] = opened_flat.reshape_as(payloads[idx])

    if raw_indices:
        raw_parts = _all_reduce_batched_preproc_payloads(session, [payloads[idx] for idx in raw_indices])
        for idx, piece in zip(raw_indices, raw_parts):
            if opened[idx] is None:
                opened[idx] = piece

    if any(piece is None for piece in opened):
        raise RuntimeError("missing reduced subset-products payload part")
    return [piece for piece in opened if piece is not None]


def _run_mul_round_requests(
    session: RealMPCSession,
    requests: list[_MulRoundRequest],
    *,
    label: str,
    preserve_small_ring_float: bool = False,
) -> list[torch.Tensor]:
    if not requests:
        return []
    total_mults = 0
    for request in requests:
        total_mults += int(request.left_local.numel()) * int(request.right_local.shape[-1])

    open_specs: list[_MulOpenSpec] = []
    open_spec_by_key: dict[tuple[object, ...], _MulOpenSpec] = {}
    request_keys: list[tuple[tuple[object, ...], tuple[object, ...]]] = []
    for request in requests:
        use_fp32 = _can_use_small_ring_fp32(session, ring_bits=int(request.ring_bits))
        lower_end = int(request.lower_end) if request.lower_end is not None else int(request.left_local.shape[-1])
        upper_end = int(request.upper_end) if request.upper_end is not None else int(request.right_local.shape[-1])
        left_key = (
            id(request.node),
            request.preproc_key,
            "left",
            int(request.lower_start),
            int(lower_end),
            int(request.ring_bits),
        )
        right_key = (
            id(request.node),
            request.preproc_key,
            "right",
            int(request.upper_start),
            int(upper_end),
            int(request.ring_bits),
        )
        if left_key not in open_spec_by_key:
            spec = _MulOpenSpec(
                key=left_key,
                local=request.left_local,
                preproc_key=request.preproc_key,
                mask_suffix="a",
                start=int(request.lower_start),
                end=request.lower_end,
                ring_bits=int(request.ring_bits),
                prefer_small_dtype=use_fp32,
            )
            open_spec_by_key[left_key] = spec
            open_specs.append(spec)
        if right_key not in open_spec_by_key:
            spec = _MulOpenSpec(
                key=right_key,
                local=request.right_local,
                preproc_key=request.preproc_key,
                mask_suffix="b",
                start=int(request.upper_start),
                end=request.upper_end,
                ring_bits=int(request.ring_bits),
                prefer_small_dtype=use_fp32,
            )
            open_spec_by_key[right_key] = spec
            open_specs.append(spec)
        request_keys.append((left_key, right_key))

    opened_by_key: dict[tuple[object, ...], torch.Tensor] = {}
    mask_by_key: dict[tuple[object, ...], torch.Tensor] = {}
    total_payload_bits = sum(int(spec.local.numel()) * int(spec.ring_bits) for spec in open_specs)

    max_payload_bytes = _mul_round_open_max_payload_bytes(session)
    spec_start = 0
    while spec_start < len(open_specs):
        spec_end = spec_start
        chunk_payload_bytes = 0
        while spec_end < len(open_specs):
            spec = open_specs[spec_end]
            spec_bytes = int(spec.local.numel()) * 8
            if spec_end > spec_start and chunk_payload_bytes + spec_bytes > max_payload_bytes:
                break
            chunk_payload_bytes += spec_bytes
            spec_end += 1
        chunk_specs = open_specs[spec_start:spec_end]

        payloads: list[torch.Tensor] = []
        payload_ring_bits: list[int] = []
        payload_prefer_small_dtype: list[bool] = []
        with session.timed("prep_subsetprods/build_payload", device=session.device):
            for spec in chunk_specs:
                use_fp32 = _can_use_small_ring_fp32(session, ring_bits=int(spec.ring_bits))
                mask = _preproc_tensor_slice(
                    session,
                    f"{spec.preproc_key}/{spec.mask_suffix}",
                    start=int(spec.start),
                    end=spec.end,
                    preserve_dtype=use_fp32,
                    ring_bits=int(spec.ring_bits),
                )
                if use_fp32:
                    local = spec.local.to(torch.float32)
                    mask = mask.to(torch.float32)
                    payload = torch.round(_wrap_signed_fp32(local - mask, int(spec.ring_bits))).to(torch.int64)
                else:
                    mask = mask.to(torch.int64)
                    payload = wrap_signed(spec.local - mask, int(spec.ring_bits), device=session.device).to(torch.int64)
                mask_by_key[spec.key] = mask
                payloads.append(payload.reshape(-1))
                payload_ring_bits.append(int(spec.ring_bits))
                payload_prefer_small_dtype.append(bool(spec.prefer_small_dtype))

        opened_parts = _open_preproc_payloads_modular(
            session,
            payloads,
            ring_bits_by_tensor=payload_ring_bits,
            prefer_small_dtype_by_tensor=payload_prefer_small_dtype,
        )
        for spec, opened in zip(chunk_specs, opened_parts):
            opened_by_key[spec.key] = opened.reshape_as(spec.local)
        spec_start = spec_end

    outputs: list[torch.Tensor | None] = [None] * len(requests)
    with session.timed("prep_subsetprods/combine", device=session.device):
        for request_idx, request in enumerate(requests):
            left_key, right_key = request_keys[request_idx]
            ring_bits = int(request.ring_bits)
            use_fp32 = _can_use_small_ring_fp32(session, ring_bits=ring_bits)
            a = mask_by_key[left_key]
            b = mask_by_key[right_key]
            c = _preproc_tensor_slice(
                session,
                f"{request.preproc_key}/c",
                start=int(request.pair_start),
                end=request.pair_end,
                preserve_dtype=use_fp32,
                ring_bits=int(request.ring_bits),
            )
            upper_count = int(request.right_local.shape[-1])
            lower_count = int(request.left_local.shape[-1])
            shape = tuple(request.left_local.shape)
            output_shape = tuple(shape[:-1]) + (upper_count, lower_count)
            if use_fp32:
                e = _wrap_signed_fp32(opened_by_key[left_key].reshape(shape).to(torch.float32), ring_bits)
                f = _wrap_signed_fp32(
                    opened_by_key[right_key].reshape(tuple(shape[:-1]) + (upper_count,)).to(torch.float32),
                    ring_bits,
                )
                e_view = e.unsqueeze(-2)
                f_view = f.unsqueeze(-1)
                a_view = a.to(torch.float32).unsqueeze(-2)
                b_view = b.to(torch.float32).unsqueeze(-1)
                share = torch.addcmul(c.to(torch.float32).view(output_shape), e_view, b_view)
                share = torch.addcmul(share, f_view, a_view)
                if session.rank == 0:
                    share = torch.addcmul(share, f_view, e_view)
                if preserve_small_ring_float:
                    outputs[request_idx] = _wrap_signed_fp32(share.reshape(*shape[:-1], -1), ring_bits)
                else:
                    outputs[request_idx] = wrap_signed(
                        torch.round(share.reshape(*shape[:-1], -1)).to(torch.int64),
                        ring_bits,
                        device=session.device,
                    )
            else:
                e = wrap_signed(opened_by_key[left_key].reshape(shape), ring_bits, device=session.device)
                f = wrap_signed(
                    opened_by_key[right_key].reshape(tuple(shape[:-1]) + (upper_count,)),
                    ring_bits,
                    device=session.device,
                )
                share = c.view(output_shape)
                share = share + e.unsqueeze(-2) * b.unsqueeze(-1) + f.unsqueeze(-1) * a.unsqueeze(-2)
                if session.rank == 0:
                    share = share + f.unsqueeze(-1) * e.unsqueeze(-2)
                outputs[request_idx] = wrap_signed(share.reshape(*shape[:-1], -1), ring_bits, device=session.device)

    if any(tensor is None for tensor in outputs):
        raise RuntimeError("missing multiplication outputs after chunked all-reduce")
    session.record_cost(
        label,
        rounds=1,
        online_bits_per_party=int(total_payload_bits),
        secure_mults=total_mults,
    )
    return [tensor for tensor in outputs if tensor is not None]


def materialize_subsetprods_bundle_from_resources(
    session: RealMPCSession,
    specs: list[tuple[str, tuple[int, ...], int, int, int]],
    *,
    mul_label: str = "prep_subsetprods_mul",
    preserve_small_ring_float: bool = False,
    final_transform_by_prefix: dict[str, str] | None = None,
    include_mask: bool = True,
) -> list[SubsetProdsMaterialized]:
    tasks: list[_SubsetProdTask] = []
    for prefix, shape, bit_width, mask_ring_bits, output_ring_bits in specs:
        bit_width = int(bit_width)
        if bit_width <= 0:
            raise ValueError("bit_width must be positive")
        root = _build_subsetprod_tree(prefix, bit_width)
        _materialize_subsetprod_leaves(
            session,
            root,
            shape=tuple(shape),
            mask_ring_bits=int(mask_ring_bits),
            output_ring_bits=int(output_ring_bits),
            preserve_small_ring_float=bool(preserve_small_ring_float),
        )
        tasks.append(
            _SubsetProdTask(
                root=root,
                shape=tuple(shape),
                mask_ring_bits=int(mask_ring_bits),
                output_ring_bits=int(output_ring_bits),
            )
        )

    max_height = max(task.root.height for task in tasks)
    task_by_node_id: dict[int, _SubsetProdTask] = {}
    for task in tasks:
        stack = [task.root]
        while stack:
            node = stack.pop()
            task_by_node_id[id(node)] = task
            if node.lower is not None:
                stack.append(node.lower)
            if node.upper is not None:
                stack.append(node.upper)

    for height in range(1, max_height + 1):
        requests: list[_MulRoundRequest] = []
        nodes_at_height: list[_SubsetProdNode] = []
        for task in tasks:
            _collect_nodes_at_height(task.root, height, nodes_at_height)
        for node in nodes_at_height:
            task = task_by_node_id[id(node)]
            _append_tiled_mul_requests(
                session,
                requests,
                node=node,
                shape=task.shape,
                ring_bits=task.output_ring_bits,
            )
        outputs = _run_mul_round_requests(
            session,
            requests,
            label=mul_label,
            preserve_small_ring_float=bool(preserve_small_ring_float),
        )
        output_by_node_id: dict[int, list[tuple[int, int, torch.Tensor]]] = {}
        for request, output in zip(requests, outputs):
            entries = output_by_node_id.setdefault(id(request.node), [])
            entries.append((int(request.pair_start), int(request.pair_end if request.pair_end is not None else request.left_local.shape[-1]), output))
        del outputs
        for node in nodes_at_height:
            task = task_by_node_id[id(node)]
            assert node.lower is not None
            assert node.upper is not None
            if include_mask:
                assert node.lower.mask is not None
                assert node.upper.mask is not None
            assert node.lower.subset_products is not None
            assert node.upper.subset_products is not None
            lower_count = 1 << node.lower.bit_width
            upper_nonempty = node.upper.subset_products[..., 1:]
            upper_nonempty_count = upper_nonempty.shape[-1]
            final_kind = None
            if final_transform_by_prefix is not None and node is task.root:
                final_kind = final_transform_by_prefix.get(str(node.prefix))
            if upper_nonempty_count:
                node_outputs = sorted(output_by_node_id.get(id(node), []), key=lambda item: item[0])
                if not node_outputs:
                    raise RuntimeError(f"missing multiplication outputs for node {node.prefix}")
                if final_kind is not None:
                    _maybe_empty_cuda_cache_for_allocation(
                        session,
                        required_bytes=(
                            int(math.prod(task.shape))
                            * int(upper_nonempty_count)
                            * int(lower_count - 1)
                            * int(node_outputs[0][2].element_size())
                        ),
                    )
                    with session.timed("prep_subsetprods/concat_tiles", device=session.device):
                        flat_cross_local = torch.cat([part for _start, _end, part in node_outputs], dim=-1)
                    cross_local = flat_cross_local.view(*task.shape, upper_nonempty_count, lower_count - 1)
                else:
                    cross_local = None
            else:
                cross_local = None
            if include_mask:
                node.mask = _concat_mask_shares(
                    node.lower.mask,
                    node.upper.mask,
                    lower_bit_width=int(node.lower.bit_width),
                )
            if final_kind is not None:
                with session.timed("prep_subsetprods/assemble_tree", device=session.device):
                    node.subset_products = _apply_root_linear_transform_from_pieces(
                        kind=str(final_kind),
                        lower_full=node.lower.subset_products,
                        upper_nonempty=upper_nonempty,
                        cross_local=cross_local,
                        bit_width=int(node.bit_width),
                        ring_bits=int(task.output_ring_bits),
                    )
            else:
                suffix_bytes = (
                    int(math.prod(task.shape))
                    * int(upper_nonempty_count)
                    * int(lower_count)
                    * int(node.lower.subset_products.element_size())
                )
                _maybe_empty_cuda_cache_for_allocation(session, required_bytes=suffix_bytes)
                with session.timed("prep_subsetprods/assemble_tree", device=session.device):
                    total_width = int(lower_count + (upper_nonempty_count * lower_count))
                    _maybe_empty_cuda_cache_for_allocation(
                        session,
                        required_bytes=int(math.prod(task.shape)) * total_width * int(node.lower.subset_products.element_size()),
                    )
                    assembled = torch.empty(
                        *task.shape,
                        total_width,
                        dtype=node.lower.subset_products.dtype,
                        device=session.device,
                    )
                    assembled[..., :lower_count] = node.lower.subset_products
                    if upper_nonempty_count:
                        suffix_view = assembled[..., lower_count:].view(*task.shape, upper_nonempty_count, lower_count)
                        suffix_view[..., :, 0] = upper_nonempty
                        for pair_start, pair_end, part in node_outputs:
                            flat_start = int(pair_start)
                            flat_end = int(pair_end)
                            part_offset = 0
                            while flat_start < flat_end:
                                upper_idx = flat_start // (lower_count - 1)
                                inner_start = flat_start % (lower_count - 1)
                                span = min((lower_count - 1) - inner_start, flat_end - flat_start)
                                suffix_view[..., upper_idx, 1 + inner_start : 1 + inner_start + span] = part[
                                    ...,
                                    part_offset : part_offset + span,
                                ]
                                flat_start += span
                                part_offset += span
                    node.subset_products = assembled
            output_by_node_id.pop(id(node), None)
            node.lower.mask = None
            node.lower.subset_products = None
            node.upper.mask = None
            node.upper.subset_products = None

    results: list[SubsetProdsMaterialized] = []
    for task in tasks:
        assert task.root.subset_products is not None
        root_mask = task.root.mask
        if include_mask:
            clear_mask_key = f"{task.root.prefix}/clear_mask"
            if session.preproc_cache.get(clear_mask_key) is not None:
                root_mask = session.share_from_cache(
                    clear_mask_key,
                    frac_bits=0,
                    ring_bits=int(task.mask_ring_bits),
                    reduced=True,
                    count_preproc=False,
                )
                session.preproc_cache.payload.pop(clear_mask_key, None)
                session.preproc_tensor_cache.pop(clear_mask_key, None)
            assert root_mask is not None
        results.append(
            SubsetProdsMaterialized(
                mask=root_mask if include_mask else None,
                subset_products=task.root.subset_products,
            )
        )
    return results


def materialize_subsetprods_from_resources(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    bit_width: int,
    mask_ring_bits: int,
    output_ring_bits: int,
    mul_label: str = "prep_subsetprods_mul",
    preserve_small_ring_float: bool = False,
    final_transform_kind: str | None = None,
) -> SubsetProdsMaterialized:
    bit_width = int(bit_width)
    shape = tuple(shape)
    if bit_width <= 0:
        raise ValueError("bit_width must be positive")
    return materialize_subsetprods_bundle_from_resources(
        session,
        [(prefix, shape, bit_width, int(mask_ring_bits), int(output_ring_bits))],
        mul_label=mul_label,
        preserve_small_ring_float=bool(preserve_small_ring_float),
        final_transform_by_prefix=None if final_transform_kind is None else {str(prefix): str(final_transform_kind)},
    )[0]


def ltrand_subsetprods_mult_count(
    trunc_bits: int,
    digit_bits: int,
    *,
    include_small_ltz: bool = True,
) -> int:
    widths = _digit_widths(int(trunc_bits), int(digit_bits))
    compare_ring_bits = len(widths) + 1
    total = sum(subsetprods_mult_count(width) for width in widths)
    if include_small_ltz:
        total += subsetprods_mult_count(compare_ring_bits)
    return total


def ltrand_subsetprods_open_count(
    trunc_bits: int,
    digit_bits: int,
    *,
    include_small_ltz: bool = True,
) -> int:
    widths = _digit_widths(int(trunc_bits), int(digit_bits))
    compare_ring_bits = len(widths) + 1
    total = sum(subsetprods_open_count(width) for width in widths)
    if include_small_ltz:
        total += subsetprods_open_count(compare_ring_bits)
    return total


def ltrand_subsetprods_round_count(
    trunc_bits: int,
    digit_bits: int,
    *,
    include_small_ltz: bool = True,
) -> int:
    widths = _digit_widths(int(trunc_bits), int(digit_bits))
    rounds = [subsetprods_round_count(width) for width in widths]
    if include_small_ltz:
        rounds.append(subsetprods_round_count(len(widths) + 1))
    return max(rounds, default=0)


def optimal_ltrand_subsetprods_digit_bits(
    trunc_bits: int,
    *,
    include_small_ltz: bool = True,
    min_digit_bits: int = 1,
    max_digit_bits: int | None = None,
) -> int:
    trunc_bits = int(trunc_bits)
    min_digit_bits = max(1, int(min_digit_bits))
    upper = trunc_bits if max_digit_bits is None else min(int(max_digit_bits), trunc_bits)
    if upper < min_digit_bits:
        raise ValueError("digit-bit search interval is empty")

    def _score(digit_bits: int) -> tuple[int, int, int, int]:
        widths = _digit_widths(trunc_bits, int(digit_bits))
        return (
            ltrand_subsetprods_mult_count(trunc_bits, int(digit_bits), include_small_ltz=include_small_ltz),
            ltrand_subsetprods_round_count(trunc_bits, int(digit_bits), include_small_ltz=include_small_ltz),
            max((1 << int(width)) for width in widths),
            int(digit_bits),
        )

    return min(range(min_digit_bits, upper + 1), key=_score)


def materialize_sign_preproc_from_subsetprods(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    digit_bit_width: int,
    compare_ring_bits: int,
    mask_ring_bits: int,
    mul_label: str = "prep_subsetprods_mul",
) -> SignGateMaterialized:
    subsetprods = materialize_subsetprods_from_resources(
        session,
        prefix,
        shape=shape,
        bit_width=int(digit_bit_width),
        mask_ring_bits=int(mask_ring_bits),
        output_ring_bits=int(compare_ring_bits),
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )
    subset_products_local = _subsetprods_work_tensor(
        subsetprods.subset_products,
        ring_bits=int(compare_ring_bits),
    )
    with session.timed("prep_subsetprods/sign_local", device=session.device):
        sign_table_local = subsetprods_to_signs_local(
            subset_products_local,
            bit_width=int(digit_bit_width),
            ring_bits=int(compare_ring_bits),
        )
    if sign_table_local.dtype.is_floating_point:
        sign_table_local = torch.round(sign_table_local).to(torch.int64)
    return SignGateMaterialized(
        mask=subsetprods.mask,
        sign_table=RealReducedTensor(session, sign_table_local, ring_bits=int(compare_ring_bits), frac_bits=0),
    )


def materialize_small_ltz_preproc_from_subsetprods(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    compare_ring_bits: int,
    table_ring_bits: int,
    mul_label: str = "prep_subsetprods_mul",
) -> SmallLTZMaterialized:
    subsetprods = materialize_subsetprods_from_resources(
        session,
        prefix,
        shape=shape,
        bit_width=int(compare_ring_bits),
        mask_ring_bits=int(compare_ring_bits),
        output_ring_bits=int(table_ring_bits),
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )
    subset_products_local = _subsetprods_work_tensor(
        subsetprods.subset_products,
        ring_bits=int(table_ring_bits),
    )
    with session.timed("prep_subsetprods/small_ltz_local", device=session.device):
        table_local = subsetprods_to_small_ltz_local(
            subset_products_local,
            compare_ring_bits=int(compare_ring_bits),
            ring_bits=int(table_ring_bits),
        )
    if table_local.dtype.is_floating_point:
        table_local = torch.round(table_local).to(torch.int64)
    return SmallLTZMaterialized(
        shift_mask=subsetprods.mask.downcast(int(compare_ring_bits)),
        ltz_table=RealReducedTensor(session, table_local, ring_bits=int(table_ring_bits), frac_bits=0),
    )


def preload_sparse_diff_small_lut_resources(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
    output_ring_bits: int,
) -> None:
    preload_subsetprods_resources(
        dealer,
        f"{prefix}/subsetprods",
        tuple(shape),
        bit_width=int(input_ring_bits),
        mask_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
    )


def preload_dense_small_lut_resources(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
    output_ring_bits: int,
) -> None:
    preload_sparse_diff_small_lut_resources(
        dealer,
        prefix,
        tuple(shape),
        input_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
    )


def preload_dense_small_lut_resources_bundle(
    dealer: OfflineDealer,
    specs: list[DenseSmallLUTSubsetProdsSpec],
) -> None:
    for spec in specs:
        preload_dense_small_lut_resources(
            dealer,
            str(spec.prefix),
            tuple(spec.shape),
            input_ring_bits=int(spec.input_ring_bits),
            output_ring_bits=int(spec.output_ring_bits),
        )


def preload_point_selector_resources(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
) -> None:
    clear_mask = _random_unsigned(
        tuple(shape),
        int(input_ring_bits),
        generator=dealer.rng,
        device=dealer.device,
    )
    dealer.add_shared_tensor(f"{prefix}/shift_mask", clear_mask, ring_bits=int(input_ring_bits))
    preload_subsetprods_resources_from_clear_mask(
        dealer,
        f"{prefix}/subsetprods",
        tuple(shape),
        bit_width=int(input_ring_bits),
        bit_offset=0,
        clear_mask_unsigned=clear_mask,
        mask_ring_bits=int(input_ring_bits),
        output_ring_bits=1,
    )


def preload_point_selector_resources_bundle(
    dealer: OfflineDealer,
    specs: list[PointSelectorSubsetProdsSpec],
) -> None:
    for spec in specs:
        preload_point_selector_resources(
            dealer,
            str(spec.prefix),
            tuple(spec.shape),
            input_ring_bits=int(spec.input_ring_bits),
        )


def preload_multiselectinterval_threshold_lut_resources(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
    output_ring_bits: int,
) -> None:
    preload_sparse_diff_small_lut_resources(
        dealer,
        prefix,
        tuple(shape),
        input_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
    )


def preload_multiselectinterval_bucket_lut_resources(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
    output_ring_bits: int,
) -> None:
    preload_sparse_diff_small_lut_resources(
        dealer,
        prefix,
        tuple(shape),
        input_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
    )


def materialize_sparse_diff_small_lut_from_subsetprods(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    input_ring_bits: int,
    public_vectors: torch.Tensor,
    output_ring_bits: int,
    mul_label: str = "prep_subsetprods_mul",
) -> SmallLUTMaterialized:
    subsetprods = materialize_subsetprods_from_resources(
        session,
        f"{prefix}/subsetprods",
        shape=tuple(shape),
        bit_width=int(input_ring_bits),
        mask_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )
    subset_products_local = _subsetprods_work_tensor(
        subsetprods.subset_products,
        ring_bits=int(output_ring_bits),
    )
    with session.timed("prep_subsetprods/lut_local", device=session.device):
        lut_table_local = subsetprods_to_sparse_diff_payload_local(
            subset_products_local,
            bit_width=int(input_ring_bits),
            public_vectors=public_vectors.to(session.device, dtype=torch.int64),
            ring_bits=int(output_ring_bits),
        )
    if lut_table_local.dtype.is_floating_point:
        lut_table_local = torch.round(lut_table_local).to(torch.int64)
    _store_generated_tensor(session, f"{prefix}/shift_mask", subsetprods.mask.local_share)
    _store_generated_tensor(session, f"{prefix}/lut_table", lut_table_local)
    return SmallLUTMaterialized(
        shift_mask=subsetprods.mask.downcast(int(input_ring_bits)),
        lut_table=RealReducedTensor(session, lut_table_local, ring_bits=int(output_ring_bits), frac_bits=0),
    )


def materialize_multiselectinterval_threshold_lut_from_subsetprods(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    input_ring_bits: int,
    thresholds: list[int] | torch.Tensor,
    output_ring_bits: int,
    mul_label: str = "prep_subsetprods_mul",
) -> SmallLUTMaterialized:
    public_vectors = multiselectinterval_threshold_payload_public_vectors(
        int(input_ring_bits),
        thresholds,
        device=session.device,
    )
    return materialize_sparse_diff_small_lut_from_subsetprods(
        session,
        prefix,
        shape=tuple(shape),
        input_ring_bits=int(input_ring_bits),
        public_vectors=public_vectors,
        output_ring_bits=int(output_ring_bits),
        mul_label=mul_label,
    )


def materialize_multiselectinterval_bucket_lut_from_subsetprods(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    input_ring_bits: int,
    thresholds: list[int] | torch.Tensor,
    output_ring_bits: int,
    mul_label: str = "prep_subsetprods_mul",
) -> SmallLUTMaterialized:
    public_vector = multiselectinterval_bucket_public_vector(
        int(input_ring_bits),
        thresholds,
        device=session.device,
    )
    return materialize_sparse_diff_small_lut_from_subsetprods(
        session,
        prefix,
        shape=tuple(shape),
        input_ring_bits=int(input_ring_bits),
        public_vectors=public_vector,
        output_ring_bits=int(output_ring_bits),
        mul_label=mul_label,
    )


def materialize_dense_small_lut_from_subsetprods(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    input_ring_bits: int,
    public_values: torch.Tensor | None = None,
    public_vectors: torch.Tensor | None = None,
    output_ring_bits: int,
    mul_label: str = "prep_subsetprods_mul",
) -> SmallLUTMaterialized:
    if public_values is None and public_vectors is None:
        raise ValueError("materialize_dense_small_lut_from_subsetprods needs public_values or public_vectors")
    if public_values is not None and public_vectors is not None:
        raise ValueError("materialize_dense_small_lut_from_subsetprods accepts only one of public_values or public_vectors")
    subsetprods = materialize_subsetprods_from_resources(
        session,
        f"{prefix}/subsetprods",
        shape=tuple(shape),
        bit_width=int(input_ring_bits),
        mask_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )
    subset_products_local = _subsetprods_work_tensor(
        subsetprods.subset_products,
        ring_bits=int(output_ring_bits),
    )
    with session.timed("prep_subsetprods/lut_point_local", device=session.device):
        point_vector_local = subsetprods_to_point_local(
            subset_products_local,
            bit_width=int(input_ring_bits),
            ring_bits=int(output_ring_bits),
        )
    if public_vectors is not None:
        with session.timed("prep_subsetprods/lut_sparse_local", device=session.device):
            lut_table_local = point_to_shifted_sparse_diff_payload_local(
                point_vector_local,
                public_vectors=public_vectors.to(device=session.device, dtype=torch.int64),
                ring_bits=int(output_ring_bits),
            )
    else:
        assert public_values is not None
        with session.timed("prep_subsetprods/lut_dense_local", device=session.device):
            lut_table_local = point_to_shifted_dense_payload_local(
                point_vector_local,
                public_values=public_values.to(device=session.device, dtype=torch.int64),
                ring_bits=int(output_ring_bits),
                point_ring_bits=int(output_ring_bits),
            )
    if lut_table_local.dtype.is_floating_point:
        lut_table_local = torch.round(lut_table_local).to(torch.int64)
    _store_generated_tensor(session, f"{prefix}/shift_mask", subsetprods.mask.local_share, ring_bits=int(input_ring_bits))
    _store_generated_tensor(
        session,
        f"{prefix}/lut_table",
        lut_table_local,
        ring_bits=int(output_ring_bits),
        lookup=True,
    )
    return SmallLUTMaterialized(
        shift_mask=subsetprods.mask.downcast(int(input_ring_bits)),
        lut_table=RealReducedTensor(session, lut_table_local, ring_bits=int(output_ring_bits), frac_bits=0),
    )


def materialize_dense_small_lut_bundle_from_subsetprods(
    session: RealMPCSession,
    specs: list[DenseSmallLUTSubsetProdsSpec],
    *,
    mul_label: str = "prep_subsetprods_mul",
) -> None:
    if not specs:
        return
    bundle_specs = [
        (
            f"{spec.prefix}/subsetprods",
            tuple(spec.shape),
            int(spec.input_ring_bits),
            int(spec.input_ring_bits),
            int(spec.output_ring_bits),
        )
        for spec in specs
    ]
    materialized_bundle = materialize_subsetprods_bundle_from_resources(
        session,
        bundle_specs,
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )
    for spec, subsetprods in zip(specs, materialized_bundle):
        subset_products_local = _subsetprods_work_tensor(
            subsetprods.subset_products,
            ring_bits=int(spec.output_ring_bits),
        )
        with session.timed("prep_subsetprods/lut_point_local", device=session.device):
            point_vector_local = subsetprods_to_point_local(
                subset_products_local,
                bit_width=int(spec.input_ring_bits),
                ring_bits=int(spec.output_ring_bits),
            )
        if spec.public_vectors is not None:
            with session.timed("prep_subsetprods/lut_sparse_local", device=session.device):
                lut_table_local = point_to_shifted_sparse_diff_payload_local(
                    point_vector_local,
                    public_vectors=spec.public_vectors.to(device=session.device, dtype=torch.int64),
                    ring_bits=int(spec.output_ring_bits),
                )
        else:
            if spec.values_fp is None:
                raise ValueError("dense small LUT subset-products spec missing values_fp")
            with session.timed("prep_subsetprods/lut_dense_local", device=session.device):
                lut_table_local = point_to_shifted_dense_payload_local(
                    point_vector_local,
                    public_values=spec.values_fp.to(device=session.device, dtype=torch.int64),
                    ring_bits=int(spec.output_ring_bits),
                    point_ring_bits=int(spec.output_ring_bits),
                )
        if lut_table_local.dtype.is_floating_point:
            lut_table_local = torch.round(lut_table_local).to(torch.int64)
        _store_generated_tensor(session, f"{spec.prefix}/shift_mask", subsetprods.mask.local_share, ring_bits=int(spec.input_ring_bits))
        _store_generated_tensor(
            session,
            f"{spec.prefix}/lut_table",
            lut_table_local,
            ring_bits=int(spec.output_ring_bits),
            lookup=True,
        )


def _point_vector_to_neg_selector(point_vector_local: torch.Tensor, *, input_ring_bits: int) -> torch.Tensor:
    domain = 1 << int(input_ring_bits)
    neg_indices = torch.remainder(
        -torch.arange(domain, dtype=torch.int64, device=point_vector_local.device),
        domain,
    ).to(torch.long)
    return point_vector_local.index_select(-1, neg_indices)


def materialize_point_selector_from_subsetprods(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    input_ring_bits: int,
    mul_label: str = "prep_subsetprods_mul",
) -> None:
    subsetprods = materialize_subsetprods_from_resources(
        session,
        f"{prefix}/subsetprods",
        shape=tuple(shape),
        bit_width=int(input_ring_bits),
        mask_ring_bits=int(input_ring_bits),
        output_ring_bits=1,
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )
    subset_products_local = _subsetprods_work_tensor(subsetprods.subset_products, ring_bits=1)
    with session.timed("prep_subsetprods/point_selector_local", device=session.device):
        point_vector_local = subsetprods_to_point_local(
            subset_products_local,
            bit_width=int(input_ring_bits),
            ring_bits=1,
        )
        selector_neg_shift = _point_vector_to_neg_selector(
            point_vector_local,
            input_ring_bits=int(input_ring_bits),
        )
    if selector_neg_shift.dtype.is_floating_point:
        selector_neg_shift = torch.round(selector_neg_shift).to(torch.int64)
    _store_generated_tensor(session, f"{prefix}/shift_mask", subsetprods.mask.local_share, ring_bits=int(input_ring_bits))
    _store_generated_tensor(session, f"{prefix}/selector_neg_shift", selector_neg_shift, ring_bits=1)


def materialize_point_selector_bundle_from_subsetprods(
    session: RealMPCSession,
    specs: list[PointSelectorSubsetProdsSpec],
    *,
    mul_label: str = "prep_subsetprods_mul",
) -> None:
    if not specs:
        return
    bundle_specs = [
        (
            f"{spec.prefix}/subsetprods",
            tuple(spec.shape),
            int(spec.input_ring_bits),
            int(spec.input_ring_bits),
            1,
        )
        for spec in specs
    ]
    materialized_bundle = materialize_subsetprods_bundle_from_resources(
        session,
        bundle_specs,
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )
    for spec, subsetprods in zip(specs, materialized_bundle):
        subset_products_local = _subsetprods_work_tensor(subsetprods.subset_products, ring_bits=1)
        with session.timed("prep_subsetprods/point_selector_local", device=session.device):
            point_vector_local = subsetprods_to_point_local(
                subset_products_local,
                bit_width=int(spec.input_ring_bits),
                ring_bits=1,
            )
            selector_neg_shift = _point_vector_to_neg_selector(
                point_vector_local,
                input_ring_bits=int(spec.input_ring_bits),
            )
        if selector_neg_shift.dtype.is_floating_point:
            selector_neg_shift = torch.round(selector_neg_shift).to(torch.int64)
        _store_generated_tensor(session, f"{spec.prefix}/shift_mask", subsetprods.mask.local_share, ring_bits=int(spec.input_ring_bits))
        _store_generated_tensor(session, f"{spec.prefix}/selector_neg_shift", selector_neg_shift, ring_bits=1)


def preload_ltrand_subsetprods_resources(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
    output_ring_bits: int,
    small_ltz_use_b2a: bool,
    include_small_ltz: bool = True,
) -> None:
    shape = tuple(shape)
    widths = _digit_widths(int(trunc_bits), int(digit_bits))
    compare_ring_bits = len(widths) + 1
    quotient_bits = int(input_ring_bits) - int(trunc_bits)
    r1_plain = _random_unsigned(shape, quotient_bits, generator=dealer.rng, device=dealer.device)
    dealer.add_shared_tensor(f"{prefix}/ideal_r1_mask", r1_plain, ring_bits=int(input_ring_bits))
    dealer.add_shared_tensor(f"{prefix}/ideal_r1_output", r1_plain, ring_bits=int(output_ring_bits))
    rhigh_plain = torch.zeros(shape, dtype=torch.int64, device=dealer.device)
    if int(output_ring_bits) == int(input_ring_bits):
        rhigh_plain = (r1_plain >> (quotient_bits - 1)) & 1
    dealer.add_shared_tensor(f"{prefix}/ideal_rhigh", rhigh_plain, ring_bits=int(output_ring_bits))
    for idx, width in enumerate(widths):
        preload_subsetprods_resources(
            dealer,
            f"{prefix}/digit_{idx}",
            shape,
            bit_width=int(width),
            mask_ring_bits=int(input_ring_bits),
            output_ring_bits=compare_ring_bits,
        )
    if include_small_ltz:
        table_ring_bits = 1 if small_ltz_use_b2a else int(output_ring_bits)
        preload_subsetprods_resources(
            dealer,
            f"{prefix}/small_ltz_src",
            shape,
            bit_width=compare_ring_bits,
            mask_ring_bits=compare_ring_bits,
            output_ring_bits=table_ring_bits,
        )
        if small_ltz_use_b2a:
            dealer.add_b2a_preproc(f"{prefix}/small_ltz/b2a", shape, output_ring_bits=int(output_ring_bits))


def preload_ltrand_subsetprods_resources_bundle(
    dealer: OfflineDealer,
    specs: list[LTRandSubsetProdsSpec],
) -> None:
    for spec in specs:
        preload_ltrand_subsetprods_resources(
            dealer,
            str(spec.prefix),
            tuple(spec.shape),
            input_ring_bits=int(spec.input_ring_bits),
            trunc_bits=int(spec.trunc_bits),
            digit_bits=int(spec.digit_bits),
            output_ring_bits=int(spec.output_ring_bits),
            small_ltz_use_b2a=bool(spec.small_ltz_use_b2a),
            include_small_ltz=bool(spec.include_small_ltz),
        )


def preload_small_ltz_subsetprods_resources_bundle(
    dealer: OfflineDealer,
    specs: list[SmallLTZSubsetProdsSpec],
) -> None:
    for spec in specs:
        preload_subsetprods_resources(
            dealer,
            str(spec.prefix),
            tuple(spec.shape),
            bit_width=int(spec.compare_ring_bits),
            mask_ring_bits=int(spec.compare_ring_bits),
            output_ring_bits=int(spec.table_ring_bits),
        )


def materialize_ltrand_preproc_bundle_from_subsetprods(
    session: RealMPCSession,
    specs: list[LTRandSubsetProdsSpec],
    *,
    mul_label: str = "prep_subsetprods_mul",
) -> None:
    if not specs:
        return
    bundle_specs: list[tuple[str, tuple[int, ...], int, int, int]] = []
    layouts: list[tuple[LTRandSubsetProdsSpec, list[int], int, int, int]] = []
    for spec in specs:
        shape = tuple(spec.shape)
        widths = _digit_widths(int(spec.trunc_bits), int(spec.digit_bits))
        compare_ring_bits = len(widths) + 1
        start = len(bundle_specs)
        bundle_specs.extend(
            (
                f"{spec.prefix}/digit_{idx}",
                shape,
                int(width),
                int(spec.input_ring_bits),
                compare_ring_bits,
            )
            for idx, width in enumerate(widths)
        )
        if spec.include_small_ltz:
            table_ring_bits = 1 if spec.small_ltz_use_b2a else int(spec.output_ring_bits)
            bundle_specs.append(
                (
                    f"{spec.prefix}/small_ltz_src",
                    shape,
                    compare_ring_bits,
                    compare_ring_bits,
                    table_ring_bits,
                )
            )
        layouts.append((spec, widths, compare_ring_bits, start, len(bundle_specs) - start))

    materialized_bundle = materialize_subsetprods_bundle_from_resources(
        session,
        bundle_specs,
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )

    for spec, widths, compare_ring_bits, start, count in layouts:
        prefix = str(spec.prefix)
        shape = tuple(spec.shape)
        components = materialized_bundle[start : start + count]
        digit_components = components[: len(widths)]
        sign_table_total = sum(1 << int(width) for width in widths)
        sign_tables_concat: torch.Tensor | None = None
        mask_locals: list[torch.Tensor] = []
        bit_offsets: list[int] = []
        bit_offset = 0
        concat_offset = 0

        for width, subsetprods in zip(widths, digit_components):
            subset_products_local = _subsetprods_work_tensor(
                subsetprods.subset_products,
                ring_bits=compare_ring_bits,
            )
            with session.timed("prep_subsetprods/sign_local", device=session.device):
                sign_table_local = subsetprods_to_signs_local(
                    subset_products_local,
                    bit_width=int(width),
                    ring_bits=compare_ring_bits,
                )
            if sign_tables_concat is None:
                storage_dtype = _compact_dtype_for_ring_bits(compare_ring_bits)
                sign_tables_concat = torch.empty(
                    (*shape, sign_table_total),
                    dtype=storage_dtype,
                    device=session.device,
                )
            table_size = 1 << int(width)
            with session.timed("prep_subsetprods/pack_sign_tables", device=session.device):
                if sign_table_local.dtype.is_floating_point:
                    converted_sign_table = torch.round(sign_table_local).to(sign_tables_concat.dtype)
                elif sign_table_local.dtype != sign_tables_concat.dtype:
                    converted_sign_table = sign_table_local.to(sign_tables_concat.dtype)
                else:
                    converted_sign_table = sign_table_local
                sign_tables_concat[..., concat_offset : concat_offset + table_size] = converted_sign_table
            concat_offset += table_size
            mask_locals.append(subsetprods.mask.local_share)
            bit_offsets.append(bit_offset)
            bit_offset += int(width)

        if sign_tables_concat is None:
            sign_tables_concat = torch.empty((*shape, 0), dtype=torch.int8, device=session.device)
        with session.timed("prep_subsetprods/store_lookup", device=session.device):
            _store_generated_tensor(
                session,
                f"{prefix}/sign_tables_concat",
                sign_tables_concat,
                ring_bits=compare_ring_bits,
                lookup=True,
            )

        if mask_locals:
            weight_shape = (1,) * len(shape) + (len(bit_offsets),)
            weights = torch.tensor([1 << offset for offset in bit_offsets], dtype=torch.int64, device=session.device).view(weight_shape)
            mask_stack = torch.stack(mask_locals, dim=-1)
            r0_local = wrap_signed(
                (mask_stack * weights).sum(dim=-1),
                int(spec.input_ring_bits),
                device=session.device,
            )
        else:
            r0_local = torch.zeros(shape, dtype=torch.int64, device=session.device)

        r1_mask_local = session.preproc_tensor(f"{prefix}/ideal_r1_mask", ring_bits=int(spec.input_ring_bits))
        r1_output_local = session.preproc_tensor(f"{prefix}/ideal_r1_output", ring_bits=int(spec.output_ring_bits))
        rhigh_local = session.preproc_tensor(f"{prefix}/ideal_rhigh", ring_bits=int(spec.output_ring_bits))
        r_mask_local = wrap_signed(
            r0_local + torch.bitwise_left_shift(r1_mask_local, int(spec.trunc_bits)),
            int(spec.input_ring_bits),
            device=session.device,
        )
        with session.timed("prep_subsetprods/store_tensor", device=session.device):
            _store_generated_tensor(session, f"{prefix}/r_mask", r_mask_local, ring_bits=int(spec.input_ring_bits))
            _store_generated_tensor(session, f"{prefix}/r1", r1_output_local, ring_bits=int(spec.output_ring_bits))
            _store_generated_tensor(session, f"{prefix}/rhigh", rhigh_local, ring_bits=int(spec.output_ring_bits))

        if spec.include_small_ltz:
            table_ring_bits = 1 if spec.small_ltz_use_b2a else int(spec.output_ring_bits)
            small_ltz_subsetprods = components[len(widths)]
            small_ltz_local = _subsetprods_work_tensor(
                small_ltz_subsetprods.subset_products,
                ring_bits=int(table_ring_bits),
            )
            with session.timed("prep_subsetprods/small_ltz_local", device=session.device):
                small_ltz_table_local = subsetprods_to_small_ltz_local(
                    small_ltz_local,
                    compare_ring_bits=compare_ring_bits,
                    ring_bits=table_ring_bits,
                )
            if small_ltz_table_local.dtype.is_floating_point:
                small_ltz_table_local = torch.round(small_ltz_table_local)
            compact_dtype = _compact_dtype_for_ring_bits(table_ring_bits)
            if compact_dtype != small_ltz_table_local.dtype:
                small_ltz_table_local = small_ltz_table_local.to(compact_dtype)
            with session.timed("prep_subsetprods/store_tensor", device=session.device):
                _store_generated_tensor(
                    session,
                    f"{prefix}/small_ltz/shift_mask",
                    small_ltz_subsetprods.mask.downcast(compare_ring_bits).local_share,
                    ring_bits=compare_ring_bits,
                )
            with session.timed("prep_subsetprods/store_lookup", device=session.device):
                _store_generated_tensor(
                    session,
                    f"{prefix}/small_ltz/ltz_table",
                    small_ltz_table_local,
                    ring_bits=table_ring_bits,
                    lookup=True,
                )


def materialize_small_ltz_preproc_bundle_from_subsetprods(
    session: RealMPCSession,
    specs: list[SmallLTZSubsetProdsSpec],
    *,
    mul_label: str = "prep_subsetprods_mul",
) -> None:
    if not specs:
        return
    bundle_specs = [
        (
            str(spec.prefix),
            tuple(spec.shape),
            int(spec.compare_ring_bits),
            int(spec.compare_ring_bits),
            int(spec.table_ring_bits),
        )
        for spec in specs
    ]
    materialized_bundle = materialize_subsetprods_bundle_from_resources(
        session,
        bundle_specs,
        mul_label=mul_label,
        preserve_small_ring_float=True,
    )
    for spec, subsetprods in zip(specs, materialized_bundle):
        subset_products_local = _subsetprods_work_tensor(
            subsetprods.subset_products,
            ring_bits=int(spec.table_ring_bits),
        )
        with session.timed("prep_subsetprods/small_ltz_local", device=session.device):
            table_local = subsetprods_to_small_ltz_local(
                subset_products_local,
                compare_ring_bits=int(spec.compare_ring_bits),
                ring_bits=int(spec.table_ring_bits),
            )
        if table_local.dtype.is_floating_point:
            table_local = torch.round(table_local)
        compact_dtype = _compact_dtype_for_ring_bits(int(spec.table_ring_bits))
        if compact_dtype != table_local.dtype:
            table_local = table_local.to(compact_dtype)
        with session.timed("prep_subsetprods/store_tensor", device=session.device):
            _store_generated_tensor(
                session,
                f"{spec.prefix}/shift_mask",
                subsetprods.mask.downcast(int(spec.compare_ring_bits)).local_share,
                ring_bits=int(spec.compare_ring_bits),
            )
        with session.timed("prep_subsetprods/store_lookup", device=session.device):
            _store_generated_tensor(
                session,
                f"{spec.prefix}/ltz_table",
                table_local,
                ring_bits=int(spec.table_ring_bits),
                lookup=True,
            )


def materialize_sign_preproc_bundle_from_subsetprods(
    session: RealMPCSession,
    specs: list[SignSubsetProdsSpec],
    *,
    mul_label: str = "prep_subsetprods_mul",
) -> None:
    if not specs:
        return
    bundle_specs = [
        (
            str(spec.prefix),
            tuple(spec.shape),
            int(spec.digit_bit_width),
            int(spec.mask_ring_bits),
            int(spec.compare_ring_bits),
        )
        for spec in specs
    ]
    materialized_bundle = materialize_subsetprods_bundle_from_resources(
        session,
        bundle_specs,
        mul_label=mul_label,
        preserve_small_ring_float=True,
        include_mask=False,
    )
    for spec, subsetprods in zip(specs, materialized_bundle):
        subset_products_local = _subsetprods_work_tensor(
            subsetprods.subset_products,
            ring_bits=int(spec.compare_ring_bits),
        )
        with session.timed("prep_subsetprods/sign_local", device=session.device):
            sign_table_local = subsetprods_to_signs_local(
                subset_products_local,
                bit_width=int(spec.digit_bit_width),
                ring_bits=int(spec.compare_ring_bits),
            )
        if sign_table_local.dtype.is_floating_point:
            sign_table_local = torch.round(sign_table_local)
        compact_dtype = _compact_dtype_for_ring_bits(int(spec.compare_ring_bits))
        if compact_dtype != sign_table_local.dtype:
            sign_table_local = sign_table_local.to(compact_dtype)
        _store_generated_tensor(
            session,
            str(spec.output_key),
            sign_table_local,
            ring_bits=int(spec.compare_ring_bits),
            lookup=True,
        )


def materialize_ltrand_preproc_from_subsetprods(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    input_ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
    output_ring_bits: int,
    small_ltz_use_b2a: bool,
    include_small_ltz: bool = True,
    mul_label: str = "prep_subsetprods_mul",
) -> None:
    materialize_ltrand_preproc_bundle_from_subsetprods(
        session,
        [
            LTRandSubsetProdsSpec(
                prefix=str(prefix),
                shape=tuple(shape),
                input_ring_bits=int(input_ring_bits),
                trunc_bits=int(trunc_bits),
                digit_bits=int(digit_bits),
                output_ring_bits=int(output_ring_bits),
                small_ltz_use_b2a=bool(small_ltz_use_b2a),
                include_small_ltz=bool(include_small_ltz),
            )
        ],
        mul_label=mul_label,
    )
