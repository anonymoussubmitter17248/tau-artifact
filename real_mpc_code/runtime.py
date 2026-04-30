from __future__ import annotations

import ctypes
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

import torch
import torch.distributed as dist

from .bit_packing import (
    pack_unsigned_values as _pack_unsigned_values,
    packed_num_bytes as _packed_num_bytes,
    unpack_unsigned_values as _unpack_unsigned_values,
)
from .crypten_compat import CUDALongTensor, comm, crypten


_CUDA_LONG_SHARED_CACHE: dict[object, object] = {}
_CUBLAS_SHARED_STATE: dict[object, object] = {}
_DEBUG_PREPROC_KEYS = os.environ.get("ACTFUNCTION_DEBUG_PREPROC_KEYS", "").strip().lower() not in {"", "0", "false", "no"}
_DEBUG_PACKED_STATS = os.environ.get("ACTFUNCTION_DEBUG_PACKED_STATS", "").strip().lower() not in {"", "0", "false", "no"}

_RADIX_FP16_DIGIT_BITS = 7
_RADIX_FP16_BASE = 1 << _RADIX_FP16_DIGIT_BITS
_RADIX_FP16_HALF = 1 << (_RADIX_FP16_DIGIT_BITS - 1)
_CUBLAS_STATUS_SUCCESS = 0
_CUBLAS_OP_N = 0
_CUDA_R_32F = 0
_CUDA_R_16F = 2
_CUBLAS_COMPUTE_32F = 68
_CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99


def ring_mask(total_bits: int) -> int:
    total_bits = int(total_bits)
    if total_bits <= 0 or total_bits > 62:
        raise ValueError("ring width must be in [1, 62]")
    return (1 << total_bits) - 1


def wrap_unsigned(x: torch.Tensor | int, total_bits: int, *, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        tensor = x if x.device == device and x.dtype == torch.int64 else x.to(device=device, dtype=torch.int64)
    else:
        tensor = torch.tensor(x, dtype=torch.int64, device=device)
    return torch.bitwise_and(tensor, ring_mask(total_bits))


def wrap_signed(x: torch.Tensor | int, total_bits: int, *, device: torch.device) -> torch.Tensor:
    unsigned = wrap_unsigned(x, total_bits, device=device)
    half = 1 << (total_bits - 1)
    modulus = 1 << total_bits
    return torch.where(unsigned >= half, unsigned - modulus, unsigned).to(torch.int64)


_CAUSAL_TRIL_INDEX_CACHE: dict[tuple[int, str, int | None], tuple[torch.Tensor, torch.Tensor]] = {}


def causal_packed_entry_count(seq_len: int) -> int:
    seq = int(seq_len)
    if seq < 0:
        raise ValueError("sequence length must be non-negative")
    return seq * (seq + 1) // 2


def causal_packed_seq_len(entry_count: int) -> int:
    count = int(entry_count)
    if count < 0:
        raise ValueError("causal packed entry count must be non-negative")
    seq = int((math.isqrt(8 * count + 1) - 1) // 2)
    if causal_packed_entry_count(seq) != count:
        raise ValueError(f"{entry_count} is not a triangular causal entry count")
    return seq


def causal_tril_indices(seq_len: int, *, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    seq = int(seq_len)
    resolved = torch.device(device)
    key = (seq, resolved.type, resolved.index)
    cached = _CAUSAL_TRIL_INDEX_CACHE.get(key)
    if cached is None:
        cached = torch.tril_indices(seq, seq, device=resolved)
        _CAUSAL_TRIL_INDEX_CACHE[key] = (cached[0], cached[1])
    return cached


def pack_causal_square(value: torch.Tensor) -> torch.Tensor:
    if value.ndim < 2:
        raise ValueError("causal square packing expects at least two dimensions")
    seq_len = int(value.shape[-1])
    if int(value.shape[-2]) != seq_len:
        raise ValueError("causal square packing expects square trailing dimensions")
    row_idx, col_idx = causal_tril_indices(seq_len, device=value.device)
    return value[..., row_idx, col_idx].contiguous()


def scatter_causal_square(packed: torch.Tensor, seq_len: int) -> torch.Tensor:
    seq = int(seq_len)
    expected = causal_packed_entry_count(seq)
    if int(packed.shape[-1]) != expected:
        raise ValueError(f"packed causal tensor has {packed.shape[-1]} entries, expected {expected} for seq_len={seq}")
    row_idx, col_idx = causal_tril_indices(seq, device=packed.device)
    out = torch.zeros((*packed.shape[:-1], seq, seq), dtype=packed.dtype, device=packed.device)
    out[..., row_idx, col_idx] = packed
    return out


def ars_shift(x: torch.Tensor, shift: int) -> torch.Tensor:
    shift = int(shift)
    if shift < 0:
        raise ValueError("shift must be non-negative")
    if shift == 0:
        return x.to(torch.int64)
    return torch.bitwise_right_shift(x.to(torch.int64), shift)


def trunc_div_power_of_two(x: torch.Tensor, shift: int) -> torch.Tensor:
    shift = int(shift)
    if shift < 0:
        raise ValueError("shift must be non-negative")
    if shift == 0:
        return x.to(torch.int64)
    return torch.div(x.to(torch.int64), 1 << shift, rounding_mode="trunc")


def sync_device(device: torch.device | str) -> None:
    resolved = torch.device(device)
    if resolved.type == "cuda":
        torch.cuda.synchronize(resolved)


@dataclass
class TimingStat:
    count: int = 0
    total_s: float = 0.0
    min_s: float = float("inf")
    max_s: float = 0.0

    def record(self, duration_s: float) -> None:
        value = float(duration_s)
        self.count += 1
        self.total_s += value
        self.min_s = min(self.min_s, value)
        self.max_s = max(self.max_s, value)

    def to_dict(self) -> dict[str, float]:
        if self.count == 0:
            return {
                "count": 0,
                "total_s": 0.0,
                "mean_s": 0.0,
                "min_s": 0.0,
                "max_s": 0.0,
            }
        return {
            "count": self.count,
            "total_s": float(self.total_s),
            "mean_s": float(self.total_s / self.count),
            "min_s": float(self.min_s),
            "max_s": float(self.max_s),
        }


class TimingRecorder:
    def __init__(self, *, enabled: bool = True) -> None:
        self.stats: dict[str, TimingStat] = {}
        self.enabled = bool(enabled)

    def reset(self) -> None:
        self.stats = {}

    def record(self, label: str, duration_s: float) -> None:
        if not self.enabled:
            return
        if label not in self.stats:
            self.stats[label] = TimingStat()
        self.stats[label].record(duration_s)

    @contextmanager
    def time(self, label: str, device: torch.device | str) -> None:
        if not self.enabled:
            yield
            return
        sync_device(device)
        start = time.perf_counter()
        try:
            yield
        finally:
            sync_device(device)
            self.record(label, time.perf_counter() - start)

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {label: self.stats[label].to_dict() for label in sorted(self.stats)}


def int_matmul(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    timing_recorder: TimingRecorder | None = None,
    label: str | None = None,
) -> torch.Tensor:
    left_i64 = left if left.dtype == torch.int64 else left.to(torch.int64)
    right_i64 = right if right.dtype == torch.int64 else right.to(torch.int64)
    target_device = left_i64.device if left_i64.device.type != "cpu" else right_i64.device

    def _run() -> torch.Tensor:
        if left_i64.device.type == "cuda" or right_i64.device.type == "cuda":
            if left_i64.device != right_i64.device:
                raise ValueError("int_matmul requires both inputs to be on the same device")
            return _int_matmul_cuda_long(left_i64, right_i64, cache=_CUDA_LONG_SHARED_CACHE)
        return torch.matmul(left_i64, right_i64)

    if timing_recorder is None or label is None:
        return _run()
    with timing_recorder.time(label, target_device):
        return _run()


def _cuda_long_matmul_encoded_pairwise(left_encoded: torch.Tensor, right_encoded: torch.Tensor) -> torch.Tensor:
    products: list[torch.Tensor] = []
    for left_idx in range(int(left_encoded.shape[0])):
        left_block = left_encoded[left_idx]
        for right_idx in range(int(right_encoded.shape[0])):
            products.append(torch.matmul(left_block, right_encoded[right_idx]))
    return torch.stack(products, dim=0)


def _cuda_long_matmul_encoded(left_encoded: torch.Tensor, right_encoded: torch.Tensor) -> torch.Tensor:
    expanded_right_bytes = (
        int(left_encoded.shape[0])
        * int(right_encoded.shape[0])
        * int(right_encoded[0].numel())
        * int(right_encoded.element_size())
    )
    if expanded_right_bytes >= (512 << 20):
        return _cuda_long_matmul_encoded_pairwise(left_encoded, right_encoded)
    encoded = torch.matmul(left_encoded.unsqueeze(1), right_encoded.unsqueeze(0))
    return encoded.flatten(0, 1)


def _cuda_ring_matmul_max_column_chunk() -> int:
    raw = os.environ.get("ACTFUNCTION_CUDA_RING_MATMUL_MAX_COL_CHUNK")
    if raw is None:
        return 2048
    try:
        return max(1, int(raw))
    except ValueError:
        return 2048


def _radix_fp16_linear_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_RADIX_FP16_LINEAR", "0").strip().lower() not in {"0", "false", "no"}


def _flat_beaver_matmul_open_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_FLAT_BEAVER_MATMUL_OPEN", "0").strip().lower() not in {"0", "false", "no"}


def _prefer_packed_beaver_matmul_open_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_PREFER_PACKED_BEAVER_MATMUL_OPEN", "1").strip().lower() not in {"0", "false", "no"}


def _should_use_radix_fp16_linear(left: torch.Tensor, right: torch.Tensor, *, ring_bits: int) -> bool:
    if int(ring_bits) != 56 or not _radix_fp16_linear_enabled():
        return False
    if left.device.type != "cuda" or right.device.type != "cuda":
        return False
    if left.ndim != 2 or right.ndim != 2:
        return False
    m, k = (int(dim) for dim in left.shape)
    k_right, n = (int(dim) for dim in right.shape)
    if k != k_right:
        return False
    # The radix fp16 path wins on the wide private linear layers, but loses on
    # small projections, batched attention-score kernels, and the very wide LM head.
    if n > 8192:
        return False
    return k >= 1536 or n >= 2048


def _load_cublas_library() -> ctypes.CDLL:
    lib = _CUBLAS_SHARED_STATE.get("lib")
    if isinstance(lib, ctypes.CDLL):
        return lib
    last_error: Exception | None = None
    for candidate in ("libcublas.so", "/usr/local/cuda/lib64/libcublas.so"):
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError as exc:
            last_error = exc
            lib = None
    if not isinstance(lib, ctypes.CDLL):
        raise RuntimeError(f"failed to load libcublas: {last_error}")
    lib.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cublasCreate_v2.restype = ctypes.c_int
    lib.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cublasSetStream_v2.restype = ctypes.c_int
    lib.cublasGemmEx.restype = ctypes.c_int
    _CUBLAS_SHARED_STATE["lib"] = lib
    return lib


def _cublas_check(status: int, message: str) -> None:
    if int(status) != _CUBLAS_STATUS_SUCCESS:
        raise RuntimeError(f"{message} failed with cublas status {int(status)}")


def _cublas_handle_for_device(device: torch.device) -> ctypes.c_void_p:
    if device.type != "cuda":
        raise ValueError("cublas handle requires a CUDA device")
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    key = ("handle", int(device_index))
    handle = _CUBLAS_SHARED_STATE.get(key)
    if isinstance(handle, ctypes.c_void_p):
        return handle
    lib = _load_cublas_library()
    handle_ptr = ctypes.c_void_p()
    _cublas_check(lib.cublasCreate_v2(ctypes.byref(handle_ptr)), "cublasCreate_v2")
    _CUBLAS_SHARED_STATE[key] = handle_ptr
    return handle_ptr


def _cublas_gemm_ex_fp16_fp32(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.device.type != "cuda" or right.device.type != "cuda":
        raise ValueError("cublas fp16/fp32 gemm requires CUDA tensors")
    if left.dtype != torch.float16 or right.dtype != torch.float16:
        raise TypeError("cublas fp16/fp32 gemm requires float16 inputs")
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("cublas fp16/fp32 gemm expects 2D tensors")
    if not left.is_contiguous() or not right.is_contiguous():
        raise ValueError("cublas fp16/fp32 gemm expects contiguous inputs")
    m, k = left.shape
    k_right, n = right.shape
    if k != k_right:
        raise ValueError("gemm shape mismatch")
    out = torch.empty((m, n), dtype=torch.float32, device=left.device)
    lib = _load_cublas_library()
    handle = _cublas_handle_for_device(left.device)
    stream = torch.cuda.current_stream(left.device)
    _cublas_check(lib.cublasSetStream_v2(handle, ctypes.c_void_p(stream.cuda_stream)), "cublasSetStream_v2")
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    status = lib.cublasGemmEx(
        handle,
        _CUBLAS_OP_N,
        _CUBLAS_OP_N,
        int(n),
        int(m),
        int(k),
        ctypes.byref(alpha),
        ctypes.c_void_p(right.data_ptr()),
        _CUDA_R_16F,
        int(n),
        ctypes.c_void_p(left.data_ptr()),
        _CUDA_R_16F,
        int(k),
        ctypes.byref(beta),
        ctypes.c_void_p(out.data_ptr()),
        _CUDA_R_32F,
        int(n),
        _CUBLAS_COMPUTE_32F,
        _CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    _cublas_check(status, "cublasGemmEx")
    return out


def _balanced_radix_digits_int8(x: torch.Tensor, *, ring_bits: int) -> torch.Tensor:
    if int(ring_bits) != 56:
        raise ValueError("balanced radix digit decomposition currently expects ring_bits=56")
    unsigned = torch.bitwise_and(x, ring_mask(int(ring_bits)))
    digits: list[torch.Tensor] = []
    work = unsigned
    for _idx in range((int(ring_bits) // _RADIX_FP16_DIGIT_BITS) - 1):
        digit = torch.bitwise_and(work + _RADIX_FP16_HALF, _RADIX_FP16_BASE - 1) - _RADIX_FP16_HALF
        digits.append(digit.to(torch.int8))
        work = torch.bitwise_right_shift(work - digit, _RADIX_FP16_DIGIT_BITS)
    last = torch.where(work >= _RADIX_FP16_HALF, work - _RADIX_FP16_BASE, work)
    digits.append(last.to(torch.int8))
    return torch.stack(digits, dim=0)


def _int_matmul_cuda_radix_fp16(left: torch.Tensor, right: torch.Tensor, *, ring_bits: int, cache: dict[object, object]) -> torch.Tensor:
    del cache
    if int(ring_bits) != 56:
        raise ValueError("radix fp16 matmul currently expects ring_bits=56")
    remove_left = False
    remove_right = False
    left_work = left
    right_work = right
    if left_work.dim() == 1:
        left_work = left_work.view(1, left_work.shape[0])
        remove_left = True
    if right_work.dim() == 1:
        right_work = right_work.view(right_work.shape[0], 1)
        remove_right = True
    if left_work.shape[:-2] != right_work.shape[:-2]:
        raise ValueError("radix fp16 matmul requires matching batch dimensions")
    batch_shape = tuple(int(dim) for dim in left_work.shape[:-2])
    batch_count = int(math.prod(batch_shape)) if batch_shape else 1
    m = int(left_work.shape[-2])
    k = int(left_work.shape[-1])
    n = int(right_work.shape[-1])
    left_batched = left_work.reshape(batch_count, m, k)
    right_batched = right_work.reshape(batch_count, k, n)
    left_digits = _balanced_radix_digits_int8(left_batched, ring_bits=int(ring_bits))
    right_digits = _balanced_radix_digits_int8(right_batched, ring_bits=int(ring_bits))
    num_digits = int(left_digits.shape[0])
    out = torch.zeros((batch_count, m, n), dtype=torch.int64, device=left.device)
    for shift_idx in range(num_digits):
        pair_count = shift_idx + 1
        left_stack = torch.stack([left_digits[i] for i in range(pair_count)], dim=0).reshape(pair_count * batch_count, m, k).to(torch.float16)
        right_stack = torch.stack([right_digits[shift_idx - i] for i in range(pair_count)], dim=0).reshape(pair_count * batch_count, k, n).to(torch.float16)
        products = torch.empty((pair_count * batch_count, m, n), dtype=torch.float32, device=left.device)
        for batch_idx in range(pair_count * batch_count):
            products[batch_idx] = _cublas_gemm_ex_fp16_fp32(left_stack[batch_idx], right_stack[batch_idx])
        products_i64 = torch.round(products).to(torch.int64).reshape(pair_count, batch_count, m, n).sum(dim=0)
        out = out + torch.bitwise_left_shift(products_i64, shift_idx * _RADIX_FP16_DIGIT_BITS)
    if batch_shape:
        out = out.reshape(*batch_shape, m, n)
    else:
        out = out.reshape(m, n)
    if remove_left:
        out = out.squeeze(-2)
    if remove_right:
        out = out.squeeze(-1)
    return out


def _cuda_ring_num_blocks(effective_bits: int, inner_dim: int) -> int:
    effective_bits = max(1, int(effective_bits))
    inner_dim = max(1, int(inner_dim))
    log_inner = math.ceil(math.log2(inner_dim))
    for num_blocks in range(1, 5):
        block_size = math.ceil(effective_bits / num_blocks)
        if (2 * block_size) + log_inner <= 52:
            return num_blocks
    return 4


def _cuda_ring_encode_fp64(
    x: torch.Tensor,
    num_blocks: int,
    *,
    effective_bits: int,
    cache: dict[object, object],
) -> torch.Tensor:
    block_size = math.ceil(int(effective_bits) / int(num_blocks))
    shifts_key = ("cuda_ring_encode_shifts", num_blocks, int(effective_bits), str(x.device), x.ndim)
    shifts = cache.get(shifts_key)
    if shifts is None:
        shifts = torch.tensor(
            [block_size * idx for idx in range(int(num_blocks))],
            dtype=torch.int64,
            device=x.device,
        ).view(int(num_blocks), *([1] * x.ndim))
        cache[shifts_key] = shifts
    full_mask = (1 << int(effective_bits)) - 1
    block_mask = (1 << block_size) - 1
    masked = torch.bitwise_and(x, full_mask)
    return torch.bitwise_and(torch.bitwise_right_shift(masked.unsqueeze(0), shifts), block_mask).to(torch.float64)


def _cuda_ring_decode_int64(
    x: torch.Tensor,
    num_blocks: int,
    *,
    effective_bits: int,
    cache: dict[object, object],
) -> torch.Tensor:
    indices_key = ("cuda_ring_decode_indices", num_blocks, int(effective_bits), str(x.device))
    shifts_key = ("cuda_ring_decode_shifts", num_blocks, int(effective_bits), str(x.device), x.ndim)
    indices = cache.get(indices_key)
    if indices is None:
        block_size = math.ceil(int(effective_bits) / int(num_blocks))
        idx_values: list[int] = []
        shift_values: list[int] = []
        for i in range(int(num_blocks)):
            for j in range(int(num_blocks)):
                shift = (i + j) * block_size
                if shift >= int(effective_bits):
                    continue
                idx_values.append(i * int(num_blocks) + j)
                shift_values.append(shift)
        indices = torch.tensor(idx_values, device=x.device)
        cache[indices_key] = indices
        cache[("cuda_ring_decode_shift_values", num_blocks, int(effective_bits), str(x.device))] = shift_values
    shifts = cache.get(shifts_key)
    if shifts is None:
        shift_values = cache.get(("cuda_ring_decode_shift_values", num_blocks, int(effective_bits), str(x.device)))
        if shift_values is None:
            block_size = math.ceil(int(effective_bits) / int(num_blocks))
            shift_values = [
                (i + j) * block_size
                for i in range(int(num_blocks))
                for j in range(int(num_blocks))
                if (i + j) * block_size < int(effective_bits)
            ]
            cache[("cuda_ring_decode_shift_values", num_blocks, int(effective_bits), str(x.device))] = shift_values
        shifts = torch.tensor(shift_values, device=x.device).view(-1, *([1] * (x.ndim - 1)))
        cache[shifts_key] = shifts
    result = torch.index_select(x.long(), 0, indices)
    result <<= shifts
    return result.sum(0).to(torch.int64)


def _int_matmul_cuda_ring_encoded_work(
    left_work: torch.Tensor,
    right_work: torch.Tensor,
    *,
    ring_bits: int,
    cache: dict[object, object],
) -> torch.Tensor:
    effective_bits = max(1, int(ring_bits))
    num_blocks = _cuda_ring_num_blocks(effective_bits, int(left_work.shape[-1]))
    left_encoded = _cuda_ring_encode_fp64(left_work, num_blocks, effective_bits=effective_bits, cache=cache)
    right_encoded = _cuda_ring_encode_fp64(right_work, num_blocks, effective_bits=effective_bits, cache=cache)
    encoded = _cuda_long_matmul_encoded(left_encoded, right_encoded)
    return _cuda_ring_decode_int64(encoded, num_blocks, effective_bits=effective_bits, cache=cache)


def _int_matmul_cuda_ring(left: torch.Tensor, right: torch.Tensor, *, ring_bits: int, cache: dict[object, object]) -> torch.Tensor:
    remove_left = False
    remove_right = False
    left_work = left
    right_work = right
    if left_work.dim() == 1:
        left_work = left_work.view(1, left_work.shape[0])
        remove_left = True
    if right_work.dim() == 1:
        right_work = right_work.view(right_work.shape[0], 1)
        remove_right = True

    max_col_chunk = _cuda_ring_matmul_max_column_chunk()
    if int(right_work.shape[-1]) > max_col_chunk:
        parts: list[torch.Tensor] = []
        for start in range(0, int(right_work.shape[-1]), max_col_chunk):
            stop = min(start + max_col_chunk, int(right_work.shape[-1]))
            parts.append(
                _int_matmul_cuda_ring_encoded_work(
                    left_work,
                    right_work[..., start:stop],
                    ring_bits=int(ring_bits),
                    cache=cache,
                )
            )
            if left_work.device.type == "cuda":
                torch.cuda.empty_cache()
        decoded = torch.cat(parts, dim=-1)
    else:
        decoded = _int_matmul_cuda_ring_encoded_work(
            left_work,
            right_work,
            ring_bits=int(ring_bits),
            cache=cache,
        )
    if remove_left:
        decoded = decoded.squeeze(-2)
    if remove_right:
        decoded = decoded.squeeze(-1)
    return decoded


def int_matmul_mod_ring(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    ring_bits: int,
    cache: dict[object, object] | None = None,
    timing_recorder: TimingRecorder | None = None,
    label: str | None = None,
) -> torch.Tensor:
    left_i64 = left if left.dtype == torch.int64 else left.to(torch.int64)
    right_i64 = right if right.dtype == torch.int64 else right.to(torch.int64)
    target_device = left_i64.device if left_i64.device.type != "cpu" else right_i64.device
    shared_cache = _CUDA_LONG_SHARED_CACHE if cache is None else cache

    def _run() -> torch.Tensor:
        if left_i64.device.type == "cuda" or right_i64.device.type == "cuda":
            if left_i64.device != right_i64.device:
                raise ValueError("int_matmul_mod_ring requires both inputs to be on the same device")
            if _should_use_radix_fp16_linear(left_i64, right_i64, ring_bits=int(ring_bits)):
                return _int_matmul_cuda_radix_fp16(left_i64, right_i64, ring_bits=int(ring_bits), cache=shared_cache)
            return _int_matmul_cuda_ring(left_i64, right_i64, ring_bits=int(ring_bits), cache=shared_cache)
        mask = (1 << int(ring_bits)) - 1
        return torch.matmul(torch.bitwise_and(left_i64, mask), torch.bitwise_and(right_i64, mask))

    if timing_recorder is None or label is None:
        return _run()
    with timing_recorder.time(label, target_device):
        return _run()


def _int_matmul_cuda_long(left: torch.Tensor, right: torch.Tensor, *, cache: dict[object, object]) -> torch.Tensor:
    num_blocks = 3 if left.shape[-1] < 256 else 4

    remove_left = False
    remove_right = False
    left_work = left
    right_work = right
    if left_work.dim() == 1:
        left_work = left_work.view(1, left_work.shape[0])
        remove_left = True
    if right_work.dim() == 1:
        right_work = right_work.view(right_work.shape[0], 1)
        remove_right = True

    left_encoded = _cuda_long_encode_fp64(left_work, num_blocks, cache=cache)
    right_encoded = _cuda_long_encode_fp64(right_work, num_blocks, cache=cache)
    encoded = _cuda_long_matmul_encoded(left_encoded, right_encoded)
    decoded = _cuda_long_decode_int64(encoded, num_blocks, cache=cache)
    if remove_left:
        decoded = decoded.squeeze(-2)
    if remove_right:
        decoded = decoded.squeeze(-1)
    return decoded


def _cuda_long_encode_fp64(x: torch.Tensor, num_blocks: int, *, cache: dict[object, object]) -> torch.Tensor:
    block_size = math.ceil(torch.iinfo(torch.long).bits / int(num_blocks))
    shifts_key = ("cuda_long_encode_shifts", num_blocks, str(x.device), x.ndim)
    shifts = cache.get(shifts_key)
    if shifts is None:
        shifts = torch.tensor(
            [block_size * idx for idx in range(int(num_blocks))],
            dtype=torch.int64,
            device=x.device,
        ).view(int(num_blocks), *([1] * x.ndim))
        cache[shifts_key] = shifts
    mask = (1 << block_size) - 1
    return torch.bitwise_and(torch.bitwise_right_shift(x.unsqueeze(0), shifts), mask).to(torch.float64)


def _cuda_long_decode_int64(x: torch.Tensor, num_blocks: int, *, cache: dict[object, object]) -> torch.Tensor:
    indices_key = ("cuda_long_decode_indices", num_blocks, str(x.device))
    shifts_key = ("cuda_long_decode_shifts", num_blocks, str(x.device), x.ndim)
    indices = cache.get(indices_key)
    if indices is None:
        block_size = math.ceil(torch.iinfo(torch.long).bits / int(num_blocks))
        idx_values: list[int] = []
        shift_values: list[int] = []
        for i in range(int(num_blocks)):
            for j in range(int(num_blocks)):
                shift = (i + j) * block_size
                if shift >= torch.iinfo(torch.long).bits:
                    continue
                idx_values.append(i * int(num_blocks) + j)
                shift_values.append(shift)
        indices = torch.tensor(idx_values, device=x.device)
        cache[indices_key] = indices
        cache[("cuda_long_decode_shift_values", num_blocks, str(x.device))] = shift_values
    shifts = cache.get(shifts_key)
    if shifts is None:
        shift_values = cache.get(("cuda_long_decode_shift_values", num_blocks, str(x.device)))
        if shift_values is None:
            block_size = math.ceil(torch.iinfo(torch.long).bits / int(num_blocks))
            shift_values = [
                (i + j) * block_size
                for i in range(int(num_blocks))
                for j in range(int(num_blocks))
                if (i + j) * block_size < torch.iinfo(torch.long).bits
            ]
            cache[("cuda_long_decode_shift_values", num_blocks, str(x.device))] = shift_values
        shifts = torch.tensor(shift_values, device=x.device).view(-1, *([1] * (x.ndim - 1)))
        cache[shifts_key] = shifts
    result = torch.index_select(x.long(), 0, indices)
    result <<= shifts
    return result.sum(0).to(torch.int64)


def _cuda_long_weight_encoded(
    weight: torch.Tensor,
    *,
    num_blocks: int,
    cache: dict[object, object],
) -> torch.Tensor:
    key = (
        "cuda_long_weight_encoded",
        int(weight.untyped_storage().data_ptr()),
        int(weight.storage_offset()),
        tuple(weight.shape),
        tuple(weight.stride()),
        str(weight.device),
        num_blocks,
    )
    encoded = cache.get(key)
    if encoded is None:
        encoded = _cuda_long_encode_fp64(weight, num_blocks, cache=cache)
        encoded_bytes = int(encoded.numel()) * int(encoded.element_size())
        cache_budget_bytes = 5 * 1024 * 1024 * 1024
        cache_item_limit_bytes = 1536 * 1024 * 1024
        cache_usage_key = "cuda_long_weight_cache_usage_bytes"
        cache_usage = int(cache.get(cache_usage_key, 0))
        if encoded_bytes <= cache_item_limit_bytes and cache_usage + encoded_bytes <= cache_budget_bytes:
            cache[key] = encoded
            cache[cache_usage_key] = cache_usage + encoded_bytes
    return encoded


def int_matmul_public_weight_cached(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    cache: dict[object, object],
    ring_bits: int | None = None,
    timing_recorder: TimingRecorder | None = None,
    label: str | None = None,
) -> torch.Tensor:
    if left.device.type != "cuda" or right.device.type != "cuda" or left.ndim != 2 or right.ndim != 2:
        return int_matmul(left, right, timing_recorder=timing_recorder, label=label)

    def _run() -> torch.Tensor:
        if ring_bits is not None and int(ring_bits) < 64:
            if _should_use_radix_fp16_linear(left, right, ring_bits=int(ring_bits)):
                return _int_matmul_cuda_radix_fp16(left, right, ring_bits=int(ring_bits), cache=cache)
            return _int_matmul_cuda_ring(left, right, ring_bits=int(ring_bits), cache=cache)
        num_blocks = 3 if left.shape[-1] < 256 else 4
        left_encoded = _cuda_long_encode_fp64(left, num_blocks, cache=cache)
        right_encoded = _cuda_long_weight_encoded(right, num_blocks=num_blocks, cache=cache)
        encoded = _cuda_long_matmul_encoded(left_encoded, right_encoded)
        return _cuda_long_decode_int64(encoded, num_blocks, cache=cache)

    if timing_recorder is None or label is None:
        return _run()
    with timing_recorder.time(label, left.device):
        return _run()


def _suggest_cuda_public_matmul_chunk_cols(left: torch.Tensor, right: torch.Tensor) -> int | None:
    if left.device.type != "cuda" or right.ndim != 2:
        return None
    try:
        free_bytes, _ = torch.cuda.mem_get_info(left.device)
    except Exception:
        return None
    nblocks = 4 if left.shape[-1] >= 256 else 3
    estimated_temp_bytes = nblocks * nblocks * int(right.numel()) * 8
    if estimated_temp_bytes <= int(free_bytes * 0.75):
        return None
    target_temp_bytes = max(1, int(free_bytes * 0.5))
    suggested = int((target_temp_bytes * int(right.shape[1])) / max(1, estimated_temp_bytes))
    suggested = max(1024, suggested)
    suggested = max(256, (suggested // 256) * 256)
    if suggested >= int(right.shape[1]):
        return None
    return suggested


@dataclass
class RealMPCStats:
    online_rounds: int = 0
    online_bits_per_party: int = 0
    preproc_communication_bits_per_party: int = 0
    preproc_storage_bits_per_party: int = 0
    preproc_logical_bits_per_party: int = 0
    preproc_physical_storage_bits_per_party: int = 0
    secure_mults: int = 0
    rounds_by_label: dict[str, int] = field(default_factory=dict)
    online_bits_by_label: dict[str, int] = field(default_factory=dict)
    preproc_communication_bits_by_label: dict[str, int] = field(default_factory=dict)
    preproc_storage_bits_by_label: dict[str, int] = field(default_factory=dict)
    preproc_logical_bits_by_label: dict[str, int] = field(default_factory=dict)
    preproc_physical_storage_bits_by_label: dict[str, int] = field(default_factory=dict)
    preproc_bits_by_label: dict[str, int] = field(default_factory=dict)
    secure_mults_by_label: dict[str, int] = field(default_factory=dict)

    def record(
        self,
        label: str,
        *,
        rounds: int = 0,
        online_bits_per_party: int = 0,
        preproc_communication_bits_per_party: int = 0,
        preproc_storage_bits_per_party: int = 0,
        preproc_logical_bits_per_party: int = 0,
        preproc_physical_storage_bits_per_party: int = 0,
        secure_mults: int = 0,
    ) -> None:
        rounds = int(rounds)
        online_bits_per_party = int(online_bits_per_party)
        preproc_communication_bits_per_party = int(preproc_communication_bits_per_party)
        preproc_storage_bits_per_party = int(preproc_storage_bits_per_party)
        preproc_logical_bits_per_party = int(preproc_logical_bits_per_party)
        preproc_physical_storage_bits_per_party = int(preproc_physical_storage_bits_per_party)
        secure_mults = int(secure_mults)
        self.online_rounds += rounds
        self.online_bits_per_party += online_bits_per_party
        self.preproc_communication_bits_per_party += preproc_communication_bits_per_party
        self.preproc_storage_bits_per_party += preproc_storage_bits_per_party
        self.preproc_logical_bits_per_party += preproc_logical_bits_per_party
        self.preproc_physical_storage_bits_per_party += preproc_physical_storage_bits_per_party
        self.secure_mults += secure_mults
        if rounds:
            self.rounds_by_label[label] = self.rounds_by_label.get(label, 0) + rounds
        if online_bits_per_party:
            self.online_bits_by_label[label] = self.online_bits_by_label.get(label, 0) + online_bits_per_party
        if preproc_communication_bits_per_party:
            self.preproc_communication_bits_by_label[label] = self.preproc_communication_bits_by_label.get(label, 0) + preproc_communication_bits_per_party
        if preproc_storage_bits_per_party:
            self.preproc_storage_bits_by_label[label] = self.preproc_storage_bits_by_label.get(label, 0) + preproc_storage_bits_per_party
            self.preproc_bits_by_label[label] = self.preproc_bits_by_label.get(label, 0) + preproc_storage_bits_per_party
        if preproc_logical_bits_per_party:
            self.preproc_logical_bits_by_label[label] = self.preproc_logical_bits_by_label.get(label, 0) + preproc_logical_bits_per_party
        if preproc_physical_storage_bits_per_party:
            self.preproc_physical_storage_bits_by_label[label] = (
                self.preproc_physical_storage_bits_by_label.get(label, 0)
                + preproc_physical_storage_bits_per_party
            )
        if secure_mults:
            self.secure_mults_by_label[label] = self.secure_mults_by_label.get(label, 0) + secure_mults

    def to_dict(self) -> dict:
        return {
            "online_rounds": self.online_rounds,
            "online_bits_per_party": self.online_bits_per_party,
            "preproc_communication_bits_per_party": self.preproc_communication_bits_per_party,
            "preproc_storage_bits_per_party": self.preproc_storage_bits_per_party,
            "preproc_logical_bits_per_party": self.preproc_logical_bits_per_party,
            "preproc_physical_storage_bits_per_party": self.preproc_physical_storage_bits_per_party,
            "secure_mults": self.secure_mults,
            "rounds_by_label": dict(self.rounds_by_label),
            "online_bits_by_label": dict(self.online_bits_by_label),
            "preproc_communication_bits_by_label": dict(self.preproc_communication_bits_by_label),
            "preproc_storage_bits_by_label": dict(self.preproc_storage_bits_by_label),
            "preproc_logical_bits_by_label": dict(self.preproc_logical_bits_by_label),
            "preproc_physical_storage_bits_by_label": dict(self.preproc_physical_storage_bits_by_label),
            "preproc_bits_by_label": dict(self.preproc_bits_by_label),
            "secure_mults_by_label": dict(self.secure_mults_by_label),
        }

    def reset_online_only(self) -> None:
        self.online_rounds = 0
        self.online_bits_per_party = 0
        self.secure_mults = 0
        self.rounds_by_label = {}
        self.online_bits_by_label = {}
        self.secure_mults_by_label = {}


class PreprocCache:
    def __init__(self, payload: dict[str, object] | None = None) -> None:
        self.payload = {} if payload is None else payload

    @classmethod
    def load(cls, cache_dir: Path, rank: int) -> "PreprocCache":
        path = Path(cache_dir) / f"party_{rank}.pt"
        if not path.exists():
            return cls({})
        data = torch.load(path, map_location="cpu")
        return cls(data)

    def save(self, cache_dir: Path, rank: int) -> None:
        path = Path(cache_dir)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.payload, path / f"party_{rank}.pt")

    def get(self, key: str):
        if key not in self.payload:
            raise KeyError(f"missing preprocessing key: {key}")
        return self.payload[key]

    def set(
        self,
        key: str,
        value,
        *,
        ring_bits: int | None = None,
        prefer_ring_dtype: bool = False,
        storage_device: torch.device | str = "cpu",
    ) -> None:
        if isinstance(value, torch.Tensor):
            self.payload[key] = _compact_preproc_tensor(
                value,
                ring_bits=ring_bits,
                prefer_ring_dtype=prefer_ring_dtype,
                storage_device=storage_device,
            )
            return
        self.payload[key] = value

    def has(self, key: str) -> bool:
        return key in self.payload

def _compact_dtype_for_ring_bits(ring_bits: int) -> torch.dtype:
    width = max(1, int(ring_bits))
    if width <= 8:
        return torch.int8
    if width <= 16:
        return torch.int16
    if width <= 32:
        return torch.int32
    return torch.int64


def _smallest_signed_integer_dtype(min_value: int, max_value: int) -> torch.dtype:
    for dtype in (torch.int8, torch.int16, torch.int32):
        info = torch.iinfo(dtype)
        if info.min <= int(min_value) and int(max_value) <= info.max:
            return dtype
    return torch.int64


def _select_compact_integer_dtype(value: torch.Tensor, *, ring_bits: int | None = None) -> torch.dtype:
    if value.dtype.is_floating_point or value.dtype == torch.bool:
        return torch.int64
    if value.numel() == 0:
        if ring_bits is not None:
            return _compact_dtype_for_ring_bits(int(ring_bits))
        if value.dtype in {torch.int8, torch.int16, torch.int32, torch.int64}:
            return value.dtype
        return torch.int64
    min_value = int(value.min().item())
    max_value = int(value.max().item())
    range_dtype = _smallest_signed_integer_dtype(min_value, max_value)
    if ring_bits is None:
        return range_dtype
    ring_dtype = _compact_dtype_for_ring_bits(int(ring_bits))
    order = {torch.int8: 1, torch.int16: 2, torch.int32: 3, torch.int64: 4}
    return range_dtype if order[range_dtype] <= order[ring_dtype] else ring_dtype


def _compact_preproc_tensor(
    value: torch.Tensor,
    *,
    ring_bits: int | None = None,
    prefer_ring_dtype: bool = False,
    storage_device: torch.device | str = "cpu",
) -> dict[str, object]:
    work_value = value.detach()
    if work_value.dtype.is_floating_point or work_value.dtype == torch.bool:
        work_value = work_value.to(torch.int64)
    elif work_value.dtype not in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }:
        work_value = work_value.to(torch.int64)
    target_device = torch.device(storage_device)
    stored_value = work_value if work_value.device == target_device else work_value.to(device=target_device)
    if prefer_ring_dtype and ring_bits is not None:
        target_dtype = _compact_dtype_for_ring_bits(int(ring_bits))
    else:
        target_dtype = _select_compact_integer_dtype(stored_value, ring_bits=ring_bits)
    if target_dtype != stored_value.dtype:
        stored_value = stored_value.to(dtype=target_dtype)
    return {"compact_preproc_tensor": True, "tensor": stored_value}


def _unpack_compact_preproc_tensor(value: object) -> torch.Tensor | None:
    if not isinstance(value, dict) or value.get("compact_preproc_tensor") is not True:
        return None
    tensor = value.get("tensor")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("compact preprocessing payload is missing its tensor")
    return tensor


def _cached_tensor_storage_bits(value: object, *, fallback_tensor: torch.Tensor | None = None) -> int:
    if isinstance(value, dict) and value.get("compact_preproc_tensor") is True:
        packed_tensor = value.get("tensor")
        if isinstance(packed_tensor, torch.Tensor):
            return int(packed_tensor.numel()) * int(packed_tensor.element_size()) * 8
    unpacked = _unpack_compact_preproc_tensor(value)
    if unpacked is not None:
        return int(unpacked.numel()) * int(unpacked.element_size()) * 8
    if isinstance(value, torch.Tensor):
        return int(value.numel()) * int(value.element_size()) * 8
    if fallback_tensor is not None:
        return int(fallback_tensor.numel()) * int(fallback_tensor.element_size()) * 8
    raise TypeError("cached preprocessing value does not contain a tensor payload")


def _logical_tensor_bits(tensor: torch.Tensor, *, ring_bits: int) -> int:
    return int(tensor.numel()) * int(ring_bits)


def _packed_open_num_bytes(num_values: int, ring_bits: int) -> int:
    width = int(ring_bits)
    count = int(num_values)
    if count <= 0:
        return 0
    return _packed_num_bytes(count, width)


def _pack_open_unsigned_values(values: torch.Tensor, ring_bits: int) -> torch.Tensor:
    width = int(ring_bits)
    flat = values.reshape(-1).to(torch.int64)
    if flat.numel() == 0:
        return torch.empty(0, dtype=torch.uint8, device=values.device)
    if width <= 8:
        return _pack_unsigned_values(flat, width)
    byte_width = (width + 7) // 8
    if width % 8 == 4:
        low_bytes = width // 8
        flat_bytes = flat.contiguous().view(torch.uint8).view(-1, 8)
        pair_count = int(flat.numel()) // 2
        odd = int(flat.numel()) % 2
        out = torch.empty(_packed_num_bytes(int(flat.numel()), width), dtype=torch.uint8, device=values.device)
        offset = 0
        if pair_count:
            pairs = flat_bytes[: 2 * pair_count].view(pair_count, 2, 8)
            pair_payload = out[: pair_count * (2 * low_bytes + 1)].view(pair_count, 2 * low_bytes + 1)
            pair_payload[:, :low_bytes] = pairs[:, 0, :low_bytes]
            pair_payload[:, low_bytes] = torch.bitwise_or(
                torch.bitwise_and(pairs[:, 0, low_bytes], 0x0F),
                torch.bitwise_left_shift(torch.bitwise_and(pairs[:, 1, low_bytes], 0x0F), 4),
            )
            pair_payload[:, low_bytes + 1 :] = pairs[:, 1, :low_bytes]
            offset = pair_count * (2 * low_bytes + 1)
        if odd:
            last = flat_bytes[-1]
            out[offset : offset + low_bytes] = last[:low_bytes]
            out[offset + low_bytes] = torch.bitwise_and(last[low_bytes], 0x0F)
        return out.contiguous()
    if width % 8 != 0:
        return _pack_unsigned_values(flat, width)
    flat_bytes = flat.contiguous().view(torch.uint8).view(-1, 8)
    return flat_bytes[:, :byte_width].contiguous().reshape(-1)


def _unpack_open_unsigned_values(
    packed: torch.Tensor,
    *,
    num_values: int,
    ring_bits: int,
) -> torch.Tensor:
    width = int(ring_bits)
    count = int(num_values)
    if count == 0:
        return torch.empty(0, dtype=torch.int64, device=packed.device)
    if width <= 8:
        return _unpack_unsigned_values(packed, num_values=count, ring_bits=width)
    if width % 8 == 4:
        low_bytes = width // 8
        pair_count = count // 2
        odd = count % 2
        full_bytes = torch.zeros((count, 8), dtype=torch.uint8, device=packed.device)
        offset = 0
        if pair_count:
            pair_payload = packed[: pair_count * (2 * low_bytes + 1)].view(pair_count, 2 * low_bytes + 1)
            full_pairs = full_bytes[: 2 * pair_count].view(pair_count, 2, 8)
            full_pairs[:, 0, :low_bytes] = pair_payload[:, :low_bytes]
            full_pairs[:, 0, low_bytes] = torch.bitwise_and(pair_payload[:, low_bytes], 0x0F)
            full_pairs[:, 1, :low_bytes] = pair_payload[:, low_bytes + 1 :]
            full_pairs[:, 1, low_bytes] = torch.bitwise_right_shift(pair_payload[:, low_bytes], 4)
            offset = pair_count * (2 * low_bytes + 1)
        if odd:
            tail = packed[offset : offset + low_bytes + 1]
            full_bytes[-1, :low_bytes] = tail[:low_bytes]
            full_bytes[-1, low_bytes] = torch.bitwise_and(tail[low_bytes], 0x0F)
        values = full_bytes.contiguous().view(torch.int64).reshape(-1)
        return wrap_unsigned(values, width, device=packed.device)
    if width % 8 != 0:
        return _unpack_unsigned_values(packed, num_values=count, ring_bits=width)
    byte_width = (width + 7) // 8
    payload = packed[: count * byte_width].view(count, byte_width).contiguous()
    full_bytes = torch.zeros((count, 8), dtype=torch.uint8, device=packed.device)
    full_bytes[:, :byte_width] = payload
    values = full_bytes.contiguous().view(torch.int64).reshape(-1)
    return wrap_unsigned(values, width, device=packed.device)


class RealMPCSession:
    def __init__(
        self,
        *,
        frac_bits: int = 12,
        total_bits: int = 52,
        device: torch.device | str = "cpu",
        preproc_cache: PreprocCache | None = None,
        model_cache: dict[str, torch.Tensor] | None = None,
        truncation_mode: Literal["exact", "probabilistic", "local"] = "exact",
        timing_recorder: TimingRecorder | None = None,
        enable_timing: bool = True,
    ) -> None:
        self.frac_bits = int(frac_bits)
        self.default_ring_bits = int(total_bits)
        self.device = torch.device(device)
        self.stats = RealMPCStats()
        self.preproc_cache = preproc_cache if preproc_cache is not None else PreprocCache({})
        self.model_cache = {} if model_cache is None else model_cache
        self.object_cache: dict[object, object] = {}
        self.preproc_tensor_cache: dict[str, torch.Tensor] = {}
        self.preproc_lookup_tensor_cache: dict[str, torch.Tensor] = {}
        self.timing_recorder = TimingRecorder(enabled=enable_timing) if timing_recorder is None else timing_recorder
        self.comm = comm.get()
        self.rank = self.comm.get_rank()
        self.world_size = self.comm.get_world_size()
        self.truncation_mode = str(truncation_mode)
        if self.truncation_mode not in {"exact", "probabilistic", "local"}:
            raise ValueError("truncation_mode must be 'exact', 'probabilistic', or 'local'")
        self._counted_preproc_keys: set[str] = set()
        self._preproc_usage_by_key: dict[str, dict[str, int]] = {}
        self._custom_comm_rounds = 0
        self._custom_comm_bytes = 0
        self._custom_comm_payload_bytes = 0
        self._custom_comm_time = 0.0
        self._debug_counters: dict[str, dict[str, int]] = {}

    def _communicator_all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.contiguous()
        backend = getattr(self.comm, "distributed_backend", None)
        if tensor.device.type == "cuda" and backend is not None and str(backend).lower() != "nccl":
            reduced = self.comm.all_reduce(tensor.to(device="cpu", dtype=torch.int64))
            return reduced.to(device=self.device, dtype=torch.int64)
        return self.comm.all_reduce(tensor)

    def _communicator_all_reduce_batched(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        if not tensors:
            return []
        tensors = [tensor.contiguous() for tensor in tensors]
        backend = getattr(self.comm, "distributed_backend", None)
        if backend is None:
            return [self._communicator_all_reduce(tensor) for tensor in tensors]
        if tensors[0].device.type == "cuda" and str(backend).lower() != "nccl":
            cpu_tensors = [tensor.to(device="cpu", dtype=torch.int64) for tensor in tensors]
            reduced = self.comm.all_reduce(cpu_tensors, batched=True)
            return [tensor.to(device=self.device, dtype=torch.int64) for tensor in reduced]
        return self.comm.all_reduce(tensors, batched=True)

    def _record_custom_communication(
        self,
        *,
        rounds: int = 0,
        bytes_sent: int = 0,
        payload_bytes: int | None = None,
        time_s: float = 0.0,
    ) -> None:
        self._custom_comm_rounds += int(rounds)
        self._custom_comm_bytes += int(bytes_sent)
        self._custom_comm_payload_bytes += int(bytes_sent if payload_bytes is None else payload_bytes)
        self._custom_comm_time += float(time_s)

    def record_debug_counter(self, namespace: str, key: str, **values: int) -> None:
        if not _DEBUG_PACKED_STATS:
            return
        bucket = self._debug_counters.setdefault(str(namespace), {})
        prefix = str(key)
        for metric_name, metric_value in values.items():
            joined = f"{prefix}/{metric_name}"
            bucket[joined] = int(bucket.get(joined, 0)) + int(metric_value)

    def broadcast_int64_tensor(
        self,
        tensor: torch.Tensor | None,
        *,
        src: int,
        shape: tuple[int, ...],
        label: str,
    ) -> torch.Tensor:
        total_values = int(math.prod(int(dim) for dim in shape))
        if self.world_size < 2:
            if tensor is None:
                raise ValueError("broadcast source tensor is required when world_size < 2")
            return tensor.to(device=self.device, dtype=torch.int64).reshape(shape).contiguous()

        if self.rank == int(src):
            if tensor is None:
                raise ValueError("source rank must provide a tensor for broadcast")
            payload = tensor.to(device=self.device, dtype=torch.int64).reshape(-1).contiguous()
            if int(payload.numel()) != total_values:
                raise ValueError(f"broadcast payload for {label} has {payload.numel()} values, expected {total_values}")
        else:
            payload = torch.empty(total_values, dtype=torch.int64, device=self.device)

        sync_device(self.device)
        start = time.perf_counter()
        with self.timed(f"runtime/{label}", device=self.device):
            if dist.is_available() and dist.is_initialized():
                group = getattr(self.comm, "main_group", None)
                backend = str(dist.get_backend()).lower()
                if payload.device.type == "cuda" and backend != "nccl":
                    cpu_payload = payload.to(device="cpu", dtype=torch.int64)
                    dist.broadcast(cpu_payload, src=int(src), group=group)
                    payload = cpu_payload.to(device=self.device, dtype=torch.int64)
                else:
                    dist.broadcast(payload, src=int(src), group=group)
            else:
                if self.rank != int(src):
                    payload.zero_()
                payload = self._communicator_all_reduce(payload)
        sync_device(self.device)
        elapsed = time.perf_counter() - start
        payload_bytes = total_values * torch.iinfo(torch.int64).bits // 8
        self._record_custom_communication(
            rounds=1,
            bytes_sent=payload_bytes * (self.world_size - 1) if self.rank == int(src) else 0,
            payload_bytes=payload_bytes * (self.world_size - 1) if self.rank == int(src) else 0,
            time_s=elapsed,
        )
        return payload.reshape(shape)

    def _can_use_packed_open_collective(self, *, device: torch.device) -> bool:
        if self.world_size < 2 or not dist.is_available() or not dist.is_initialized():
            return False
        backend = str(dist.get_backend()).lower()
        if device.type == "cuda" and backend != "nccl":
            return False
        return True

    def _all_gather_packed_bytes(self, payload: torch.Tensor) -> torch.Tensor:
        if payload.dtype != torch.uint8:
            raise TypeError("packed transport expects uint8 payloads")
        if self.world_size < 2:
            return payload.reshape(1, -1)
        group = getattr(self.comm, "main_group", None)
        backend = str(dist.get_backend()).lower()
        sync_device(payload.device)
        start = time.perf_counter()
        if payload.numel() == 0:
            gathered = torch.empty((self.world_size, 0), dtype=torch.uint8, device=payload.device)
        elif backend == "nccl" and hasattr(dist, "all_gather_into_tensor"):
            gathered = torch.empty((self.world_size, payload.numel()), dtype=torch.uint8, device=payload.device)
            dist.all_gather_into_tensor(gathered, payload.contiguous(), group=group)
        else:  # pragma: no cover - compatibility fallback
            gathered_list = [torch.empty_like(payload) for _ in range(self.world_size)]
            dist.all_gather(gathered_list, payload.contiguous(), group=group)
            gathered = torch.stack(gathered_list, dim=0)
        sync_device(payload.device)
        elapsed = time.perf_counter() - start
        self._record_custom_communication(
            rounds=1,
            bytes_sent=(self.world_size - 1) * int(payload.numel()) * int(payload.element_size()),
            payload_bytes=(self.world_size - 1) * int(payload.numel()) * int(payload.element_size()),
            time_s=elapsed,
        )
        return gathered

    def _flattened_open_batch(
        self,
        shares: list["RealSharedTensor | RealReducedTensor"],
        *,
        timing_label: str,
    ) -> list[torch.Tensor] | None:
        if not shares:
            return []
        device = shares[0].local_share.device
        if any(share.local_share.device != device for share in shares):
            return None
        if self.world_size < 2 or not dist.is_available() or not dist.is_initialized():
            return None
        backend = str(dist.get_backend()).lower()
        if device.type == "cuda" and backend != "nccl":
            return None
        layout: list[tuple[RealSharedTensor | RealReducedTensor, int, int]] = []
        total_values = 0
        for share in shares:
            num_values = int(share.local_share.numel())
            layout.append((share, total_values, num_values))
            total_values += num_values
        group = getattr(self.comm, "main_group", None)
        flat = torch.empty(total_values, dtype=torch.int64, device=device)
        for share, offset, num_values in layout:
            if num_values == 0:
                continue
            flat[offset:offset + num_values] = share.local_share.reshape(-1).to(torch.int64)
        sync_device(device)
        start = time.perf_counter()
        with self.timed(timing_label, device=device):
            if total_values:
                dist.all_reduce(flat, group=group)
        sync_device(device)
        elapsed = time.perf_counter() - start
        self._record_custom_communication(
            rounds=1,
            bytes_sent=(self.world_size - 1) * total_values * torch.iinfo(torch.int64).bits // 8,
            payload_bytes=(self.world_size - 1) * total_values * torch.iinfo(torch.int64).bits // 8,
            time_s=elapsed,
        )
        opened: list[torch.Tensor] = []
        for share, offset, num_values in layout:
            piece = flat[offset:offset + num_values].reshape_as(share.local_share)
            opened.append(piece)
        return opened

    def _packed_open_batch(
        self,
        shares: list["RealSharedTensor | RealReducedTensor"],
        *,
        timing_label: str,
    ) -> list[torch.Tensor] | None:
        if not shares:
            return []
        device = shares[0].local_share.device
        if any(share.local_share.device != device for share in shares):
            return None
        if not self._can_use_packed_open_collective(device=device):
            return None

        layout: list[tuple[RealSharedTensor | RealReducedTensor, int, int, int]] = []
        total_packed_bytes = 0
        total_raw_bytes = 0
        for share in shares:
            num_values = int(share.local_share.numel())
            packed_bytes = _packed_open_num_bytes(num_values, share.ring_bits)
            layout.append((share, total_packed_bytes, packed_bytes, num_values))
            total_packed_bytes += packed_bytes
            total_raw_bytes += num_values * torch.iinfo(torch.int64).bits // 8
        all_large_ring = all(int(share.ring_bits) >= 48 for share, *_rest in layout)
        is_large_beaver_batch = timing_label.endswith("/beaver_matmul") and total_raw_bytes >= 8 * 1024 * 1024
        if total_packed_bytes >= total_raw_bytes:
            return None
        prefer_packed_large_beaver = _prefer_packed_beaver_matmul_open_enabled() and all_large_ring and is_large_beaver_batch
        if not prefer_packed_large_beaver and total_packed_bytes >= total_raw_bytes:
            return None

        with self.timed(timing_label, device=device):
            payload = torch.empty(total_packed_bytes, dtype=torch.uint8, device=device)
            for share, offset, packed_bytes, _ in layout:
                if packed_bytes == 0:
                    continue
                local_unsigned = wrap_unsigned(share.local_share, share.ring_bits, device=device).reshape(-1)
                payload[offset:offset + packed_bytes] = _pack_open_unsigned_values(local_unsigned, share.ring_bits)
            gathered = self._all_gather_packed_bytes(payload)
            opened: list[torch.Tensor] = []
            for share, offset, packed_bytes, num_values in layout:
                accumulator = torch.zeros(num_values, dtype=torch.int64, device=device)
                if packed_bytes:
                    for rank_idx in range(self.world_size):
                        unpacked = _unpack_open_unsigned_values(
                            gathered[rank_idx, offset:offset + packed_bytes],
                            num_values=num_values,
                            ring_bits=share.ring_bits,
                        )
                        accumulator = wrap_unsigned(accumulator + unpacked, share.ring_bits, device=device)
                opened.append(accumulator.reshape_as(share.local_share))
        return opened

    def reset_online_stats(self) -> None:
        self.stats.reset_online_only()
        self.timing_recorder.reset()
        self._custom_comm_rounds = 0
        self._custom_comm_bytes = 0
        self._custom_comm_payload_bytes = 0
        self._custom_comm_time = 0.0
        crypten.reset_communication_stats()

    def communicator_stats(self) -> dict:
        base_stats = dict(self.comm.get_communication_stats())
        base_rounds = int(base_stats.get("rounds", 0))
        base_bytes = int(base_stats.get("bytes", 0))
        base_time = float(base_stats.get("time", 0.0))
        stats = dict(base_stats)
        stats["rounds"] = base_rounds + self._custom_comm_rounds
        stats["bytes"] = base_bytes // 2 + self._custom_comm_bytes
        stats["payload_bytes"] = base_bytes // 2 + self._custom_comm_payload_bytes
        stats["time"] = base_time + self._custom_comm_time
        if self._custom_comm_rounds or self._custom_comm_bytes or self._custom_comm_payload_bytes or self._custom_comm_time:
            stats["custom_packed_collectives"] = {
                "rounds": self._custom_comm_rounds,
                "bytes": self._custom_comm_bytes,
                "payload_bytes": self._custom_comm_payload_bytes,
                "time": self._custom_comm_time,
            }
        return stats

    def cost_report(self) -> dict:
        report = self.stats.to_dict()
        report["communicator"] = self.communicator_stats()
        report["timings"] = self.timing_recorder.to_dict()
        if _DEBUG_PREPROC_KEYS:
            report["preproc_usage_by_key"] = dict(self._preproc_usage_by_key)
        if _DEBUG_PACKED_STATS and self._debug_counters:
            report["debug_counters"] = {name: dict(values) for name, values in self._debug_counters.items()}
        return report

    @contextmanager
    def timed(self, label: str, *, device: torch.device | str | None = None):
        with self.timing_recorder.time(label, self.device if device is None else device):
            yield

    def record_cost(
        self,
        label: str,
        *,
        rounds: int = 0,
        online_bits_per_party: int = 0,
        preproc_communication_bits_per_party: int = 0,
        preproc_storage_bits_per_party: int = 0,
        preproc_logical_bits_per_party: int = 0,
        preproc_physical_storage_bits_per_party: int = 0,
        secure_mults: int = 0,
    ) -> None:
        self.stats.record(
            label,
            rounds=rounds,
            online_bits_per_party=online_bits_per_party,
            preproc_communication_bits_per_party=preproc_communication_bits_per_party,
            preproc_storage_bits_per_party=preproc_storage_bits_per_party,
            preproc_logical_bits_per_party=preproc_logical_bits_per_party,
            preproc_physical_storage_bits_per_party=preproc_physical_storage_bits_per_party,
            secure_mults=secure_mults,
        )

    def encode(self, value: torch.Tensor | float | int, *, frac_bits: int | None = None, ring_bits: int | None = None) -> torch.Tensor:
        frac_bits = self.frac_bits if frac_bits is None else int(frac_bits)
        ring_bits = self.default_ring_bits if ring_bits is None else int(ring_bits)
        if isinstance(value, torch.Tensor):
            tensor = value.to(self.device)
            if tensor.dtype.is_floating_point:
                encoded = torch.round(tensor.to(torch.float64) * (1 << frac_bits)).to(torch.int64)
            else:
                encoded = tensor.to(torch.int64)
                if frac_bits:
                    encoded = encoded * (1 << frac_bits)
            return wrap_signed(encoded, ring_bits, device=self.device)
        if isinstance(value, float):
            encoded = int(round(value * (1 << frac_bits)))
        else:
            encoded = int(value) * (1 << frac_bits)
        return wrap_signed(torch.tensor(encoded, dtype=torch.int64, device=self.device), ring_bits, device=self.device)

    def decode(self, encoded: torch.Tensor, *, frac_bits: int | None = None) -> torch.Tensor:
        frac_bits = self.frac_bits if frac_bits is None else int(frac_bits)
        return encoded.to(torch.float32) / float(1 << frac_bits)

    def wrap(self, value: torch.Tensor | int, *, ring_bits: int | None = None) -> torch.Tensor:
        ring_bits = self.default_ring_bits if ring_bits is None else int(ring_bits)
        return wrap_signed(value, ring_bits, device=self.device)

    def public(self, value: torch.Tensor | float | int, *, frac_bits: int | None = None, ring_bits: int | None = None, name: str | None = None) -> "RealSharedTensor":
        frac_bits = self.frac_bits if frac_bits is None else int(frac_bits)
        ring_bits = self.default_ring_bits if ring_bits is None else int(ring_bits)
        encoded = self.encode(value, frac_bits=frac_bits, ring_bits=ring_bits)
        if self.rank == 0:
            share = encoded
        else:
            share = torch.zeros_like(encoded, dtype=torch.int64, device=self.device)
        return RealSharedTensor(self, share.to(torch.int64), frac_bits=frac_bits, ring_bits=ring_bits, name=name)

    def public_encoded(self, encoded: torch.Tensor | int, *, frac_bits: int, ring_bits: int | None = None, name: str | None = None) -> "RealSharedTensor":
        ring_bits = self.default_ring_bits if ring_bits is None else int(ring_bits)
        tensor = encoded if isinstance(encoded, torch.Tensor) else torch.tensor(encoded, dtype=torch.int64, device=self.device)
        if self.rank == 0:
            share = self.wrap(tensor.to(self.device), ring_bits=ring_bits)
        else:
            share = torch.zeros_like(tensor, dtype=torch.int64, device=self.device)
        return RealSharedTensor(self, share, frac_bits=int(frac_bits), ring_bits=ring_bits, name=name)

    def share_from_cache(
        self,
        key: str,
        *,
        frac_bits: int,
        ring_bits: int,
        reduced: bool = False,
        name: str | None = None,
        count_preproc: bool = True,
    ):
        cached_value = self.preproc_cache.get(key)
        tensor = self.preproc_tensor(key, ring_bits=int(ring_bits), count_preproc=bool(count_preproc))
        if reduced:
            return RealReducedTensor(self, tensor, ring_bits=ring_bits, frac_bits=int(frac_bits), name=name)
        return RealSharedTensor(self, tensor, frac_bits=int(frac_bits), ring_bits=ring_bits, name=name)

    def _record_preproc_tensor_use(self, key: str, *, cached_value: object, tensor: torch.Tensor, ring_bits: int) -> None:
        if key in self._counted_preproc_keys:
            return
        physical_storage_bits = _cached_tensor_storage_bits(cached_value, fallback_tensor=tensor)
        logical_bits = _logical_tensor_bits(tensor, ring_bits=int(ring_bits))
        self.record_cost(
            "offline_preproc",
            preproc_storage_bits_per_party=logical_bits,
            preproc_logical_bits_per_party=logical_bits,
            preproc_physical_storage_bits_per_party=physical_storage_bits,
        )
        if _DEBUG_PREPROC_KEYS:
            self._preproc_usage_by_key[str(key)] = {
                "storage_bits_per_party": int(logical_bits),
                "logical_bits_per_party": int(logical_bits),
                "physical_storage_bits_per_party": int(physical_storage_bits),
            }
        self._counted_preproc_keys.add(key)

    def _record_derived_preproc_use(self, key: object, *, tensors: list[torch.Tensor], ring_bits: int) -> None:
        synthetic_key = ("derived_preproc", key)
        if synthetic_key in self._counted_preproc_keys:
            return
        logical_bits = sum(int(t.numel()) * int(ring_bits) for t in tensors)
        physical_storage_bits = sum(int(t.numel()) * int(t.element_size()) * 8 for t in tensors)
        self.record_cost(
            "offline_preproc",
            preproc_storage_bits_per_party=logical_bits,
            preproc_logical_bits_per_party=logical_bits,
            preproc_physical_storage_bits_per_party=physical_storage_bits,
        )
        if _DEBUG_PREPROC_KEYS:
            self._preproc_usage_by_key[str(synthetic_key)] = {
                "storage_bits_per_party": int(logical_bits),
                "logical_bits_per_party": int(logical_bits),
                "physical_storage_bits_per_party": int(physical_storage_bits),
            }
        self._counted_preproc_keys.add(synthetic_key)

    def preproc_tensor(
        self,
        key: str,
        *,
        preserve_dtype: bool = False,
        ring_bits: int | None = None,
        count_preproc: bool = True,
    ) -> torch.Tensor:
        cache_key: object = (key, "preserve_dtype") if preserve_dtype else key
        tensor = self.preproc_tensor_cache.get(cache_key)
        if tensor is not None:
            if count_preproc and ring_bits is not None:
                cached_value = self.preproc_cache.get(key)
                self._record_preproc_tensor_use(key, cached_value=cached_value, tensor=tensor, ring_bits=int(ring_bits))
            return tensor
        cached_value = self.preproc_cache.get(key)
        unpacked = _unpack_compact_preproc_tensor(cached_value)
        if unpacked is not None:
            tensor = unpacked
        elif isinstance(cached_value, torch.Tensor):
            tensor = cached_value
        else:
            raise TypeError(f"preprocessing key '{key}' is not a tensor")
        if preserve_dtype:
            if tensor.device != self.device:
                tensor = tensor.to(device=self.device)
        elif tensor.device != self.device or tensor.dtype != torch.int64:
            tensor = tensor.to(device=self.device, dtype=torch.int64)
        self.preproc_tensor_cache[cache_key] = tensor
        if count_preproc and ring_bits is not None:
            self._record_preproc_tensor_use(key, cached_value=cached_value, tensor=tensor, ring_bits=int(ring_bits))
        return tensor

    def preproc_lookup_tensor(self, key: str, *, ring_bits: int) -> torch.Tensor:
        tensor = self.preproc_lookup_tensor_cache.get(key)
        if tensor is not None:
            return tensor
        cached_value = self.preproc_cache.get(key)
        unpacked = _unpack_compact_preproc_tensor(cached_value)
        if unpacked is not None:
            tensor = unpacked
        elif isinstance(cached_value, torch.Tensor):
            tensor = cached_value
        else:
            raise TypeError(f"preprocessing key '{key}' is not a tensor")
        if key not in self._counted_preproc_keys:
            physical_storage_bits = _cached_tensor_storage_bits(cached_value, fallback_tensor=tensor)
            logical_bits = _logical_tensor_bits(tensor, ring_bits=int(ring_bits))
            self.record_cost(
                "offline_preproc",
                preproc_storage_bits_per_party=logical_bits,
                preproc_logical_bits_per_party=logical_bits,
                preproc_physical_storage_bits_per_party=physical_storage_bits,
            )
            if _DEBUG_PREPROC_KEYS:
                self._preproc_usage_by_key[str(key)] = {
                    "storage_bits_per_party": int(logical_bits),
                    "logical_bits_per_party": int(logical_bits),
                    "physical_storage_bits_per_party": int(physical_storage_bits),
                }
            self._counted_preproc_keys.add(key)
        if tensor.device != self.device:
            tensor = tensor.to(device=self.device)
        self.preproc_lookup_tensor_cache[key] = tensor
        return tensor

    def _cache_key_matches_prefix(self, cache_key: object, prefixes: tuple[str, ...]) -> bool:
        if isinstance(cache_key, str):
            return any(cache_key.startswith(prefix) for prefix in prefixes)
        if isinstance(cache_key, tuple):
            return any(self._cache_key_matches_prefix(part, prefixes) for part in cache_key)
        return False

    def release_preproc(self, *, prefixes: Iterable[str], clear_cuda_cache: bool = True) -> None:
        normalized = tuple(str(prefix) for prefix in prefixes if str(prefix))
        if not normalized:
            return
        tensor_keys = [key for key in self.preproc_tensor_cache if self._cache_key_matches_prefix(key, normalized)]
        for key in tensor_keys:
            del self.preproc_tensor_cache[key]
        lookup_keys = [key for key in self.preproc_lookup_tensor_cache if self._cache_key_matches_prefix(key, normalized)]
        for key in lookup_keys:
            del self.preproc_lookup_tensor_cache[key]
        object_keys = [key for key in self.object_cache if self._cache_key_matches_prefix(key, normalized)]
        for key in object_keys:
            del self.object_cache[key]
        if clear_cuda_cache and self.device.type == "cuda" and (tensor_keys or lookup_keys or object_keys):
            torch.cuda.empty_cache()

    def warm_all_preproc_tensors(self) -> None:
        for key in self.preproc_cache.payload:
            self.preproc_tensor(key)

    def open_unsigned(self, share: "RealSharedTensor | RealReducedTensor", *, ring_bits: int | None = None, label: str, rounds: int = 1, logical_bits: int | None = None) -> torch.Tensor:
        ring_bits = share.ring_bits if ring_bits is None else int(ring_bits)
        packed_open = self._packed_open_batch([share], timing_label=f"runtime/open/{label}")
        if packed_open is None:
            tensor = share.local_share.to(torch.int64)
            with self.timed(f"runtime/open/{label}", device=tensor.device):
                opened = self._communicator_all_reduce(tensor)
        else:
            opened = packed_open[0]
            tensor = share.local_share.to(torch.int64)
        logical_bits = int(tensor.numel()) * ring_bits if logical_bits is None else int(logical_bits)
        self.record_cost(label, rounds=rounds, online_bits_per_party=logical_bits)
        return wrap_unsigned(opened.to(self.device), ring_bits, device=self.device)

    def open_signed(self, share: "RealSharedTensor | RealReducedTensor", *, ring_bits: int | None = None, label: str, rounds: int = 1, logical_bits: int | None = None) -> torch.Tensor:
        ring_bits = share.ring_bits if ring_bits is None else int(ring_bits)
        return wrap_signed(
            self.open_unsigned(share, ring_bits=ring_bits, label=label, rounds=rounds, logical_bits=logical_bits),
            ring_bits,
            device=self.device,
        )

    def open_batch(self, shares: list["RealSharedTensor | RealReducedTensor"], *, label: str) -> list[torch.Tensor]:
        if not shares:
            return []
        logical_bits = sum(int(s.local_share.numel()) * s.ring_bits for s in shares)
        self.record_cost(label, rounds=1, online_bits_per_party=logical_bits)
        packed_open = self._packed_open_batch(shares, timing_label=f"runtime/open_batch/{label}")
        if packed_open is not None:
            return [wrap_unsigned(piece, share.ring_bits, device=self.device) for piece, share in zip(packed_open, shares)]
        opened_parts = None
        if label == "beaver_matmul" and _flat_beaver_matmul_open_enabled():
            opened_parts = self._flattened_open_batch(shares, timing_label=f"runtime/open_batch/{label}")
        if opened_parts is None:
            tensors = [share.local_share.to(torch.int64) for share in shares]
            with self.timed(f"runtime/open_batch/{label}", device=tensors[0].device):
                opened_parts = self._communicator_all_reduce_batched(tensors)
        results = []
        for share, piece in zip(shares, opened_parts):
            results.append(wrap_unsigned(piece, share.ring_bits, device=self.device))
        return results

    def open_batch_preproc(self, shares: list["RealSharedTensor | RealReducedTensor"], *, label: str) -> list[torch.Tensor]:
        if not shares:
            return []
        logical_bits = sum(int(s.local_share.numel()) * s.ring_bits for s in shares)
        self.record_cost(label, preproc_communication_bits_per_party=logical_bits)
        packed_open = self._packed_open_batch(shares, timing_label=f"runtime/open_batch/{label}")
        if packed_open is not None:
            return [wrap_unsigned(piece, share.ring_bits, device=self.device) for piece, share in zip(packed_open, shares)]
        tensors = [share.local_share.to(torch.int64) for share in shares]
        with self.timed(f"runtime/open_batch/{label}", device=tensors[0].device):
            opened_parts = self._communicator_all_reduce_batched(tensors)
        return [wrap_unsigned(piece, share.ring_bits, device=self.device) for piece, share in zip(opened_parts, shares)]

    def add_model_share(self, key: str, tensor: torch.Tensor) -> None:
        self.model_cache[key] = tensor.to(self.device, dtype=torch.int64)

    def model_share(self, key: str, *, frac_bits: int, ring_bits: int, name: str | None = None) -> "RealSharedTensor":
        if key not in self.model_cache:
            raise KeyError(f"missing model share: {key}")
        return RealSharedTensor(self, self.model_cache[key], frac_bits=frac_bits, ring_bits=ring_bits, name=name)

    def mul_raw_from_preproc(
        self,
        left: "RealSharedTensor",
        right: "RealSharedTensor",
        *,
        preproc_key: str,
        name: str | None = None,
    ) -> "RealSharedTensor":
        a = self.preproc_tensor(f"{preproc_key}/a", ring_bits=left.ring_bits)
        b = self.preproc_tensor(f"{preproc_key}/b", ring_bits=left.ring_bits)
        c = self.preproc_tensor(f"{preproc_key}/c", ring_bits=left.ring_bits)
        e_share = self.wrap(left.local_share - a, ring_bits=left.ring_bits)
        f_share = self.wrap(right.local_share - b, ring_bits=left.ring_bits)
        opened = self.open_batch(
            [
                RealSharedTensor(self, e_share, frac_bits=left.frac_bits, ring_bits=left.ring_bits),
                RealSharedTensor(self, f_share, frac_bits=right.frac_bits, ring_bits=left.ring_bits),
            ],
            label="beaver_mul",
        )
        e = wrap_signed(opened[0], left.ring_bits, device=self.device)
        f = wrap_signed(opened[1], left.ring_bits, device=self.device)
        with self.timed("runtime/mul_raw_from_preproc"):
            if self.rank == 0:
                share = c + e * b + f * a + e * f
            else:
                share = c + e * b + f * a
        return RealSharedTensor(
            self,
            self.wrap(share, ring_bits=left.ring_bits),
            frac_bits=left.frac_bits + right.frac_bits,
            ring_bits=left.ring_bits,
            name=name,
        )

    def mul3_raw_from_preproc(
        self,
        x: "RealSharedTensor",
        y: "RealSharedTensor",
        z: "RealSharedTensor",
        *,
        preproc_key: str,
        name: str | None = None,
    ) -> "RealSharedTensor":
        a = self.preproc_tensor(f"{preproc_key}/a", ring_bits=x.ring_bits)
        b = self.preproc_tensor(f"{preproc_key}/b", ring_bits=x.ring_bits)
        c = self.preproc_tensor(f"{preproc_key}/c", ring_bits=x.ring_bits)
        ab = self.preproc_tensor(f"{preproc_key}/ab", ring_bits=x.ring_bits)
        ac = self.preproc_tensor(f"{preproc_key}/ac", ring_bits=x.ring_bits)
        bc = self.preproc_tensor(f"{preproc_key}/bc", ring_bits=x.ring_bits)
        abc = self.preproc_tensor(f"{preproc_key}/abc", ring_bits=x.ring_bits)
        opened = self.open_batch(
            [
                RealSharedTensor(self, self.wrap(x.local_share - a, ring_bits=x.ring_bits), frac_bits=x.frac_bits, ring_bits=x.ring_bits),
                RealSharedTensor(self, self.wrap(y.local_share - b, ring_bits=x.ring_bits), frac_bits=y.frac_bits, ring_bits=x.ring_bits),
                RealSharedTensor(self, self.wrap(z.local_share - c, ring_bits=x.ring_bits), frac_bits=z.frac_bits, ring_bits=x.ring_bits),
            ],
            label="beaver_mul3",
        )
        e = wrap_signed(opened[0], x.ring_bits, device=self.device)
        f = wrap_signed(opened[1], x.ring_bits, device=self.device)
        g = wrap_signed(opened[2], x.ring_bits, device=self.device)
        with self.timed("runtime/mul3_raw_from_preproc"):
            share = abc + e * bc + f * ac + g * ab + (e * f) * c + (e * g) * b + (f * g) * a
            if self.rank == 0:
                share = share + (e * f * g)
        return RealSharedTensor(
            self,
            self.wrap(share, ring_bits=x.ring_bits),
            frac_bits=x.frac_bits + y.frac_bits + z.frac_bits,
            ring_bits=x.ring_bits,
            name=name,
        )

    def matmul_raw_from_preproc(
        self,
        left: "RealSharedTensor",
        right: "RealSharedTensor",
        *,
        preproc_key: str,
        name: str | None = None,
    ) -> "RealSharedTensor":
        if left.ring_bits != right.ring_bits:
            raise ValueError("matrix multiplication requires matching ring widths")
        a = self.preproc_tensor(f"{preproc_key}/a", ring_bits=left.ring_bits)
        b = self.preproc_tensor(f"{preproc_key}/b", ring_bits=left.ring_bits)
        c = self.preproc_tensor(f"{preproc_key}/c", ring_bits=left.ring_bits)
        e_share = self.wrap(left.local_share - a, ring_bits=left.ring_bits)
        f_share = self.wrap(right.local_share - b, ring_bits=left.ring_bits)
        opened = self.open_batch(
            [
                RealSharedTensor(self, e_share, frac_bits=left.frac_bits, ring_bits=left.ring_bits),
                RealSharedTensor(self, f_share, frac_bits=right.frac_bits, ring_bits=right.ring_bits),
            ],
            label="beaver_matmul",
        )
        e = wrap_signed(opened[0], left.ring_bits, device=self.device)
        f = wrap_signed(opened[1], left.ring_bits, device=self.device)
        with self.timed("runtime/matmul_raw_from_preproc"):
            share = (
                c
                + int_matmul_mod_ring(
                    e,
                    b,
                    ring_bits=left.ring_bits,
                    cache=_CUDA_LONG_SHARED_CACHE,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/beaver_matmul/e_b",
                )
                + int_matmul_mod_ring(
                    a,
                    f,
                    ring_bits=left.ring_bits,
                    cache=_CUDA_LONG_SHARED_CACHE,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/beaver_matmul/a_f",
                )
            )
            if self.rank == 0:
                share = share + int_matmul_mod_ring(
                    e,
                    f,
                    ring_bits=left.ring_bits,
                    cache=_CUDA_LONG_SHARED_CACHE,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/beaver_matmul/e_f",
                )
        return RealSharedTensor(
            self,
            self.wrap(share, ring_bits=left.ring_bits),
            frac_bits=left.frac_bits + right.frac_bits,
            ring_bits=left.ring_bits,
            name=name,
        )

    def causal_packed_output_matmul_raw_from_preproc(
        self,
        left: "RealSharedTensor",
        right: "RealSharedTensor",
        *,
        preproc_key: str,
        name: str | None = None,
    ) -> "RealSharedTensor":
        if left.ring_bits != right.ring_bits:
            raise ValueError("matrix multiplication requires matching ring widths")
        if int(left.shape[-2]) != int(right.shape[-1]):
            raise ValueError("causal packed output matmul expects a square output")
        seq_len = int(left.shape[-2])
        a = self.preproc_tensor(f"{preproc_key}/a", ring_bits=left.ring_bits)
        b = self.preproc_tensor(f"{preproc_key}/b", ring_bits=left.ring_bits)
        c = self.preproc_tensor(f"{preproc_key}/c", ring_bits=left.ring_bits)
        e_share = self.wrap(left.local_share - a, ring_bits=left.ring_bits)
        f_share = self.wrap(right.local_share - b, ring_bits=left.ring_bits)
        opened = self.open_batch(
            [
                RealSharedTensor(self, e_share, frac_bits=left.frac_bits, ring_bits=left.ring_bits),
                RealSharedTensor(self, f_share, frac_bits=right.frac_bits, ring_bits=right.ring_bits),
            ],
            label="beaver_matmul_causal_output",
        )
        e = wrap_signed(opened[0], left.ring_bits, device=self.device)
        f = wrap_signed(opened[1], left.ring_bits, device=self.device)
        with self.timed("runtime/causal_packed_output_matmul_raw_from_preproc"):
            share = (
                c
                + pack_causal_square(
                    int_matmul_mod_ring(
                        e,
                        b,
                        ring_bits=left.ring_bits,
                        cache=_CUDA_LONG_SHARED_CACHE,
                        timing_recorder=self.timing_recorder,
                        label="runtime/int_matmul/beaver_causal_output/e_b",
                    )
                )
                + pack_causal_square(
                    int_matmul_mod_ring(
                        a,
                        f,
                        ring_bits=left.ring_bits,
                        cache=_CUDA_LONG_SHARED_CACHE,
                        timing_recorder=self.timing_recorder,
                        label="runtime/int_matmul/beaver_causal_output/a_f",
                    )
                )
            )
            if self.rank == 0:
                share = share + pack_causal_square(
                    int_matmul_mod_ring(
                        e,
                        f,
                        ring_bits=left.ring_bits,
                        cache=_CUDA_LONG_SHARED_CACHE,
                        timing_recorder=self.timing_recorder,
                        label="runtime/int_matmul/beaver_causal_output/e_f",
                    )
                )
        expected = causal_packed_entry_count(seq_len)
        if int(c.shape[-1]) != expected:
            raise ValueError(f"causal packed output preproc has {c.shape[-1]} entries, expected {expected}")
        return RealSharedTensor(
            self,
            self.wrap(share, ring_bits=left.ring_bits),
            frac_bits=left.frac_bits + right.frac_bits,
            ring_bits=left.ring_bits,
            name=name,
        )

    def causal_packed_left_matmul_raw_from_preproc(
        self,
        left: "RealSharedTensor",
        right: "RealSharedTensor",
        *,
        seq_len: int,
        preproc_key: str,
        name: str | None = None,
    ) -> "RealSharedTensor":
        if left.ring_bits != right.ring_bits:
            raise ValueError("matrix multiplication requires matching ring widths")
        seq = int(seq_len)
        if int(right.shape[-2]) != seq:
            raise ValueError("causal packed-left matmul expects right.shape[-2] == seq_len")
        if int(left.shape[-1]) != causal_packed_entry_count(seq):
            raise ValueError("causal packed-left matmul received a non-triangular left operand")
        a = self.preproc_tensor(f"{preproc_key}/a", ring_bits=left.ring_bits)
        b = self.preproc_tensor(f"{preproc_key}/b", ring_bits=left.ring_bits)
        c = self.preproc_tensor(f"{preproc_key}/c", ring_bits=left.ring_bits)
        e_share = self.wrap(left.local_share - a, ring_bits=left.ring_bits)
        f_share = self.wrap(right.local_share - b, ring_bits=left.ring_bits)
        opened = self.open_batch(
            [
                RealSharedTensor(self, e_share, frac_bits=left.frac_bits, ring_bits=left.ring_bits),
                RealSharedTensor(self, f_share, frac_bits=right.frac_bits, ring_bits=right.ring_bits),
            ],
            label="beaver_matmul_causal_left",
        )
        e = wrap_signed(opened[0], left.ring_bits, device=self.device)
        f = wrap_signed(opened[1], left.ring_bits, device=self.device)
        with self.timed("runtime/causal_packed_left_matmul_raw_from_preproc"):
            e_dense = scatter_causal_square(e, seq)
            a_dense = scatter_causal_square(a, seq)
            share = (
                c
                + int_matmul_mod_ring(
                    e_dense,
                    b,
                    ring_bits=left.ring_bits,
                    cache=_CUDA_LONG_SHARED_CACHE,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/beaver_causal_left/e_b",
                )
                + int_matmul_mod_ring(
                    a_dense,
                    f,
                    ring_bits=left.ring_bits,
                    cache=_CUDA_LONG_SHARED_CACHE,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/beaver_causal_left/a_f",
                )
            )
            if self.rank == 0:
                share = share + int_matmul_mod_ring(
                    e_dense,
                    f,
                    ring_bits=left.ring_bits,
                    cache=_CUDA_LONG_SHARED_CACHE,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/beaver_causal_left/e_f",
                )
        return RealSharedTensor(
            self,
            self.wrap(share, ring_bits=left.ring_bits),
            frac_bits=left.frac_bits + right.frac_bits,
            ring_bits=left.ring_bits,
            name=name,
        )

    def prepare_static_right_matmul_preproc(
        self,
        right: "RealSharedTensor | None" = None,
        *,
        preproc_key: str,
    ) -> None:
        cache_key = ("static_right_matmul", str(preproc_key))
        if cache_key in self.object_cache:
            return
        if self.preproc_cache.has(f"{preproc_key}/base") and self.preproc_cache.has(f"{preproc_key}/masked_right"):
            ring_bits = self.default_ring_bits if right is None else int(right.ring_bits)
            base = self.preproc_tensor(f"{preproc_key}/base", ring_bits=ring_bits)
            masked_right = self.preproc_tensor(
                f"{preproc_key}/masked_right",
                ring_bits=ring_bits,
            )
            self.object_cache[cache_key] = {
                "base": base,
                "f_open": masked_right,
                "right_frac_bits": self.frac_bits if right is None else int(right.frac_bits),
            }
            return
        if right is None:
            raise KeyError(f"missing dealer-backed masked-right preproc for {preproc_key}")
        ring_bits = int(right.ring_bits)
        a = self.preproc_tensor(f"{preproc_key}/a", ring_bits=ring_bits)
        b = self.preproc_tensor(f"{preproc_key}/b", ring_bits=ring_bits)
        c = self.preproc_tensor(f"{preproc_key}/c", ring_bits=ring_bits, count_preproc=False)
        f_share = self.wrap(right.local_share - b, ring_bits=ring_bits)
        f_open = wrap_signed(
            self.open_batch_preproc(
                [RealSharedTensor(self, f_share, frac_bits=right.frac_bits, ring_bits=ring_bits)],
                label="beaver_matmul_static_right",
            )[0],
            ring_bits,
            device=self.device,
        )
        with self.timed("runtime/prepare_static_right_matmul_preproc"):
            base = self.wrap(
                c
                + int_matmul_mod_ring(
                    a,
                    f_open,
                    ring_bits=ring_bits,
                    cache=_CUDA_LONG_SHARED_CACHE,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/beaver_matmul_static_right/a_f",
                ),
                ring_bits=ring_bits,
            )
        self.object_cache[cache_key] = {
            "base": base,
            "f_open": f_open,
            "right_frac_bits": int(right.frac_bits),
        }
        base_key = f"{preproc_key}/base"
        masked_right_key = f"{preproc_key}/masked_right"
        self.preproc_cache.set(base_key, base, ring_bits=ring_bits)
        self.preproc_cache.set(masked_right_key, f_open, ring_bits=ring_bits)
        self._record_preproc_tensor_use(
            base_key,
            cached_value=self.preproc_cache.get(base_key),
            tensor=base,
            ring_bits=ring_bits,
        )
        self._record_preproc_tensor_use(
            masked_right_key,
            cached_value=self.preproc_cache.get(masked_right_key),
            tensor=f_open,
            ring_bits=ring_bits,
        )

    def has_static_right_matmul_preproc(self, *, preproc_key: str) -> bool:
        return ("static_right_matmul", str(preproc_key)) in self.object_cache

    def prepare_model_owner_matmul_preproc(self, *, preproc_key: str, right_frac_bits: int) -> None:
        cache_key = ("model_owner_matmul", str(preproc_key))
        if cache_key in self.object_cache:
            return
        a = self.preproc_tensor(f"{preproc_key}/a", ring_bits=self.default_ring_bits)
        base = self.preproc_tensor(f"{preproc_key}/base", ring_bits=self.default_ring_bits)
        self.object_cache[cache_key] = {
            "a": a,
            "base": base,
            "right_frac_bits": int(right_frac_bits),
        }

    def has_model_owner_matmul_preproc(self, *, preproc_key: str) -> bool:
        return ("model_owner_matmul", str(preproc_key)) in self.object_cache

    def matmul_raw_from_preproc_model_owner(
        self,
        left: "RealSharedTensor",
        *,
        right_encoded: torch.Tensor | None,
        preproc_key: str,
        owner_rank: int,
        name: str | None = None,
    ) -> "RealSharedTensor":
        cache_key = ("model_owner_matmul", str(preproc_key))
        cached = self.object_cache.get(cache_key)
        if not isinstance(cached, dict):
            raise KeyError(f"missing model-owner matmul preproc cache for {preproc_key}")
        ring_bits = int(left.ring_bits)
        a = cached["a"]
        base = cached["base"]
        e_share = self.wrap(left.local_share - a, ring_bits=ring_bits)
        e = wrap_signed(
            self.open_batch(
                [RealSharedTensor(self, e_share, frac_bits=left.frac_bits, ring_bits=ring_bits)],
                label="model_owner_matmul_left",
            )[0],
            ring_bits,
            device=self.device,
        )
        with self.timed("runtime/matmul_raw_from_preproc_model_owner"):
            share = base
            if self.rank == int(owner_rank):
                if right_encoded is None:
                    raise ValueError(f"missing owner-side encoded weight for {preproc_key}")
                share = self.wrap(
                    share
                    + int_matmul_mod_ring(
                        e,
                        right_encoded,
                        ring_bits=ring_bits,
                        cache=_CUDA_LONG_SHARED_CACHE,
                        timing_recorder=self.timing_recorder,
                        label="runtime/int_matmul/model_owner_matmul/e_w",
                    ),
                    ring_bits=ring_bits,
                )
        return RealSharedTensor(
            self,
            self.wrap(share, ring_bits=ring_bits),
            frac_bits=left.frac_bits + int(cached["right_frac_bits"]),
            ring_bits=ring_bits,
            name=name,
        )

    def matmul_raw_from_preproc_static_right(
        self,
        left: "RealSharedTensor",
        *,
        preproc_key: str,
        name: str | None = None,
    ) -> "RealSharedTensor":
        cache_key = ("static_right_matmul", str(preproc_key))
        cached = self.object_cache.get(cache_key)
        if not isinstance(cached, dict):
            raise KeyError(f"missing static-right preproc cache for {preproc_key}")
        ring_bits = int(left.ring_bits)
        a = self.preproc_tensor(f"{preproc_key}/a", ring_bits=ring_bits)
        b = self.preproc_tensor(f"{preproc_key}/b", ring_bits=ring_bits)
        e_share = self.wrap(left.local_share - a, ring_bits=ring_bits)
        e = wrap_signed(
            self.open_batch(
                [RealSharedTensor(self, e_share, frac_bits=left.frac_bits, ring_bits=ring_bits)],
                label="beaver_matmul_static_left",
            )[0],
            ring_bits,
            device=self.device,
        )
        with self.timed("runtime/matmul_raw_from_preproc_static_right"):
            share = cached["base"] + int_matmul_mod_ring(
                e,
                b,
                ring_bits=ring_bits,
                cache=_CUDA_LONG_SHARED_CACHE,
                timing_recorder=self.timing_recorder,
                label="runtime/int_matmul/beaver_matmul_static_right/e_b",
            )
            if self.rank == 0:
                share = share + int_matmul_mod_ring(
                    e,
                    cached["f_open"],
                    ring_bits=ring_bits,
                    cache=_CUDA_LONG_SHARED_CACHE,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/beaver_matmul_static_right/e_f",
                )
        return RealSharedTensor(
            self,
            self.wrap(share, ring_bits=ring_bits),
            frac_bits=left.frac_bits + int(cached["right_frac_bits"]),
            ring_bits=ring_bits,
            name=name,
        )

    def zeros(self, shape: Iterable[int], *, frac_bits: int | None = None, ring_bits: int | None = None, name: str | None = None) -> "RealSharedTensor":
        frac_bits = self.frac_bits if frac_bits is None else int(frac_bits)
        ring_bits = self.default_ring_bits if ring_bits is None else int(ring_bits)
        return RealSharedTensor(self, torch.zeros(tuple(shape), dtype=torch.int64, device=self.device), frac_bits=frac_bits, ring_bits=ring_bits, name=name)

    def truncate_shared(
        self,
        value: "RealSharedTensor",
        *,
        bits: int,
        prefix: str | None = None,
        digit_bits: int = 4,
        small_ltz_use_b2a: bool = False,
        name: str | None = None,
    ) -> "RealSharedTensor":
        bits = int(bits)
        if bits < 0:
            raise ValueError("truncation bits must be non-negative")
        if bits == 0:
            cloned = value.clone()
            if name is not None:
                cloned.name = name
            return cloned
        if self.truncation_mode == "local":
            with self.timed("runtime/truncate_shared/local", device=value.device):
                return RealSharedTensor(
                    self,
                    self.wrap(trunc_div_power_of_two(value.local_share, bits), ring_bits=value.ring_bits),
                    frac_bits=value.frac_bits - bits,
                    ring_bits=value.ring_bits,
                    name=name if name is not None else value.name,
                )

        if prefix is None:
            raise ValueError("non-local truncation requires a preprocessing prefix")

        if self.truncation_mode == "probabilistic":
            from .protocols import load_prob_trunc_preproc, pi_prob_truncate

            preproc = load_prob_trunc_preproc(
                self,
                f"{prefix}/prob",
                shape=tuple(value.shape),
                ring_bits=value.ring_bits,
                trunc_bits=bits,
                frac_bits=value.frac_bits,
                out_frac_bits=value.frac_bits - bits,
            )
            with self.timed("runtime/truncate_shared/probabilistic", device=value.device):
                return pi_prob_truncate(self, value, preproc=preproc, name=name)

        from .protocols import load_ltrand_preproc, pi_truncate

        small_ltz_use_b2a = True
        preproc = load_ltrand_preproc(
            self,
            prefix,
            input_ring_bits=value.ring_bits,
            trunc_bits=bits,
            digit_bits=digit_bits,
            output_ring_bits=value.ring_bits,
            frac_bits=value.frac_bits,
            out_frac_bits=value.frac_bits - bits,
            small_ltz_use_b2a=small_ltz_use_b2a,
        )
        with self.timed("runtime/truncate_shared/exact", device=value.device):
            return pi_truncate(self, value, preproc=preproc, name=name)

    def mul_public_encoded(
        self,
        left: "RealSharedTensor",
        encoded_constant: torch.Tensor | int,
        *,
        constant_frac_bits: int,
        out_frac_bits: int,
        prefix: str | None = None,
        digit_bits: int = 4,
        small_ltz_use_b2a: bool = False,
        name: str | None = None,
    ) -> "RealSharedTensor":
        if isinstance(encoded_constant, torch.Tensor):
            tensor = encoded_constant if encoded_constant.device == left.device and encoded_constant.dtype == torch.int64 else encoded_constant.to(left.device, dtype=torch.int64)
        else:
            tensor = torch.tensor(encoded_constant, dtype=torch.int64, device=left.device)
        with self.timed("runtime/mul_public_encoded", device=left.device):
            raw = left.local_share * tensor
        raw_frac_bits = left.frac_bits + int(constant_frac_bits)
        shift = raw_frac_bits - int(out_frac_bits)
        if shift < 0:
            raw = raw * (1 << (-shift))
            raw_frac_bits = int(out_frac_bits)
            shift = 0
        raw_shared = RealSharedTensor(
            self,
            self.wrap(raw, ring_bits=left.ring_bits),
            frac_bits=raw_frac_bits,
            ring_bits=left.ring_bits,
            name=None if name is None else f"{name}_raw",
        )
        return self.truncate_shared(
            raw_shared,
            bits=shift,
            prefix=prefix,
            digit_bits=digit_bits,
            small_ltz_use_b2a=small_ltz_use_b2a,
            name=name,
        )

    def matmul_public(
        self,
        left: "RealSharedTensor",
        weight_encoded: torch.Tensor,
        *,
        weight_frac_bits: int,
        out_frac_bits: int,
        prefix: str | None = None,
        digit_bits: int = 4,
        small_ltz_use_b2a: bool = False,
        compute_ring_bits: int | None = None,
        output_ring_bits: int | None = None,
        bias_encoded: torch.Tensor | None = None,
        name: str | None = None,
    ) -> "RealSharedTensor":
        compute_ring_bits = left.ring_bits if compute_ring_bits is None else int(compute_ring_bits)
        output_ring_bits = left.ring_bits if output_ring_bits is None else int(output_ring_bits)
        if compute_ring_bits > left.ring_bits:
            raise ValueError("public matmul compute ring cannot exceed the input ring")
        left_compute = left if compute_ring_bits == left.ring_bits else left.downcast(compute_ring_bits)
        weight = weight_encoded if weight_encoded.device == left.device and weight_encoded.dtype == torch.int64 else weight_encoded.to(left.device, dtype=torch.int64)
        if compute_ring_bits != left.ring_bits:
            weight = wrap_signed(weight, compute_ring_bits, device=left.device)
        left_flat = left_compute.local_share.reshape(-1, left_compute.local_share.shape[-1])
        chunk_cols = _suggest_cuda_public_matmul_chunk_cols(left_flat, weight)
        with self.timed("runtime/matmul_public", device=left.device):
            if chunk_cols is None:
                raw = int_matmul_public_weight_cached(
                    left_flat,
                    weight,
                    cache=self.object_cache,
                    ring_bits=compute_ring_bits,
                    timing_recorder=self.timing_recorder,
                    label="runtime/int_matmul/matmul_public",
                )
            else:
                raw = torch.empty((left_flat.shape[0], weight.shape[-1]), dtype=torch.int64, device=left.device)
                for start in range(0, int(weight.shape[-1]), int(chunk_cols)):
                    end = min(int(weight.shape[-1]), start + int(chunk_cols))
                    raw[:, start:end] = int_matmul_public_weight_cached(
                        left_flat,
                        weight[:, start:end],
                        cache=self.object_cache,
                        ring_bits=compute_ring_bits,
                        timing_recorder=self.timing_recorder,
                        label="runtime/int_matmul/matmul_public",
                    )
            raw = raw.reshape(*left_compute.local_share.shape[:-1], weight.shape[-1])
        raw_shared = RealSharedTensor(
            self,
            self.wrap(raw, ring_bits=compute_ring_bits),
            frac_bits=left_compute.frac_bits + int(weight_frac_bits),
            ring_bits=compute_ring_bits,
            name=None if name is None else f"{name}_raw",
        )
        trunc_bits = raw_shared.frac_bits - int(out_frac_bits)
        if output_ring_bits == raw_shared.ring_bits:
            out = self.truncate_shared(
                raw_shared,
                bits=trunc_bits,
                prefix=prefix,
                digit_bits=digit_bits,
                small_ltz_use_b2a=small_ltz_use_b2a,
                name=name,
            )
        else:
            if prefix is None:
                raise ValueError("cross-ring public matmul truncation requires a preprocessing prefix")
            from .protocols import pi_truncate_mode_aware

            out = pi_truncate_mode_aware(
                self,
                raw_shared,
                prefix=prefix,
                trunc_bits=trunc_bits,
                digit_bits=digit_bits,
                out_frac_bits=int(out_frac_bits),
                small_ltz_use_b2a=small_ltz_use_b2a,
                output_ring_bits=output_ring_bits,
                name=name,
            )
        if bias_encoded is not None and self.rank == 0:
            bias = bias_encoded if bias_encoded.device == left.device and bias_encoded.dtype == torch.int64 else bias_encoded.to(left.device, dtype=torch.int64)
            out = RealSharedTensor(
                self,
                self.wrap(out.local_share + bias, ring_bits=out.ring_bits),
                frac_bits=int(out_frac_bits),
                ring_bits=out.ring_bits,
                name=name if name is not None else out.name,
            )
        return out


@dataclass
class RealSharedTensor:
    session: RealMPCSession
    local_share: torch.Tensor
    frac_bits: int
    ring_bits: int
    name: str | None = None

    @property
    def shape(self) -> torch.Size:
        return self.local_share.shape

    @property
    def device(self) -> torch.device:
        return self.local_share.device

    def clone(self) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.local_share.clone(), self.frac_bits, self.ring_bits, self.name)

    def reveal_encoded(self, *, label: str = "output_reveal") -> torch.Tensor:
        return self.session.open_signed(self, label=label, logical_bits=int(self.local_share.numel()) * self.ring_bits)

    def reveal(self, *, label: str = "output_reveal") -> torch.Tensor:
        return self.session.decode(self.reveal_encoded(label=label), frac_bits=self.frac_bits)

    def downcast(self, ring_bits: int, *, name: str | None = None) -> "RealSharedTensor":
        return RealSharedTensor(
            self.session,
            wrap_signed(self.local_share, ring_bits, device=self.device),
            self.frac_bits,
            int(ring_bits),
            self.name if name is None else name,
        )

    def reshape(self, *shape: int) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.local_share.reshape(*shape), self.frac_bits, self.ring_bits, self.name)

    def view(self, *shape: int) -> "RealSharedTensor":
        return self.reshape(*shape)

    def unsqueeze(self, dim: int) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.local_share.unsqueeze(dim), self.frac_bits, self.ring_bits, self.name)

    def expand(self, *shape: int) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.local_share.expand(*shape), self.frac_bits, self.ring_bits, self.name)

    def squeeze(self, dim: int | None = None) -> "RealSharedTensor":
        if dim is None:
            return RealSharedTensor(self.session, self.local_share.squeeze(), self.frac_bits, self.ring_bits, self.name)
        return RealSharedTensor(self.session, self.local_share.squeeze(dim), self.frac_bits, self.ring_bits, self.name)

    def transpose(self, dim0: int, dim1: int) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.local_share.transpose(dim0, dim1), self.frac_bits, self.ring_bits, self.name)

    def permute(self, *dims: int) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.local_share.permute(*dims), self.frac_bits, self.ring_bits, self.name)

    def contiguous(self) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.local_share.contiguous(), self.frac_bits, self.ring_bits, self.name)

    def sum(self, dim: int | tuple[int, ...] | None = None, keepdim: bool = False) -> "RealSharedTensor":
        return RealSharedTensor(
            self.session,
            self.session.wrap(self.local_share.sum(dim=dim, keepdim=keepdim), ring_bits=self.ring_bits),
            self.frac_bits,
            self.ring_bits,
            self.name,
        )

    def __getitem__(self, item) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.local_share[item], self.frac_bits, self.ring_bits, self.name)

    def __add__(self, other) -> "RealSharedTensor":
        if isinstance(other, RealSharedTensor):
            if self.frac_bits != other.frac_bits or self.ring_bits != other.ring_bits:
                raise ValueError("addition requires matching frac_bits and ring_bits")
            return RealSharedTensor(
                self.session,
                self.session.wrap(self.local_share + other.local_share, ring_bits=self.ring_bits),
                self.frac_bits,
                self.ring_bits,
                self.name,
            )
        return self.session.public(other, frac_bits=self.frac_bits, ring_bits=self.ring_bits) + self

    def __radd__(self, other) -> "RealSharedTensor":
        return self.__add__(other)

    def __sub__(self, other) -> "RealSharedTensor":
        if isinstance(other, RealSharedTensor):
            if self.frac_bits != other.frac_bits or self.ring_bits != other.ring_bits:
                raise ValueError("subtraction requires matching frac_bits and ring_bits")
            return RealSharedTensor(
                self.session,
                self.session.wrap(self.local_share - other.local_share, ring_bits=self.ring_bits),
                self.frac_bits,
                self.ring_bits,
                self.name,
            )
        return self + (-other)

    def __rsub__(self, other) -> "RealSharedTensor":
        return (-self).__add__(other)

    def __neg__(self) -> "RealSharedTensor":
        return RealSharedTensor(self.session, self.session.wrap(-self.local_share, ring_bits=self.ring_bits), self.frac_bits, self.ring_bits, self.name)

    def __mul__(self, other) -> "RealSharedTensor":
        if isinstance(other, RealSharedTensor):
            raise NotImplementedError("secret-secret multiply requires explicit preprocessed key")
        if self.session.truncation_mode != "local":
            raise NotImplementedError("public fixed-point multiplication in exact/probabilistic mode requires an explicit prefix-aware helper")
        encoded = self.session.encode(other, frac_bits=self.frac_bits, ring_bits=self.ring_bits)
        raw = self.local_share * encoded
        return RealSharedTensor(self.session, self.session.wrap(trunc_div_power_of_two(raw, self.frac_bits), ring_bits=self.ring_bits), self.frac_bits, self.ring_bits, self.name)

    def __matmul__(self, other) -> "RealSharedTensor":
        if isinstance(other, RealSharedTensor):
            raise NotImplementedError("secret-secret matmul requires explicit preprocessed key")
        raise TypeError("matmul expects a secret-shared right operand")


@dataclass
class RealReducedTensor:
    session: RealMPCSession
    local_share: torch.Tensor
    ring_bits: int
    frac_bits: int
    name: str | None = None

    @property
    def shape(self) -> torch.Size:
        return self.local_share.shape

    @property
    def device(self) -> torch.device:
        return self.local_share.device

    def clone(self) -> "RealReducedTensor":
        return RealReducedTensor(self.session, self.local_share.clone(), self.ring_bits, self.frac_bits, self.name)

    def to_shared(self, *, name: str | None = None) -> RealSharedTensor:
        return RealSharedTensor(self.session, wrap_signed(self.local_share, self.ring_bits, device=self.device), self.frac_bits, self.ring_bits, self.name if name is None else name)

    def downcast(self, ring_bits: int, *, name: str | None = None) -> "RealReducedTensor":
        return RealReducedTensor(
            self.session,
            wrap_signed(self.local_share, ring_bits, device=self.device),
            int(ring_bits),
            self.frac_bits,
            self.name if name is None else name,
        )

    def reveal_unsigned(self, *, label: str) -> torch.Tensor:
        return self.session.open_unsigned(self, label=label)

    def reveal_signed(self, *, label: str) -> torch.Tensor:
        return self.session.open_signed(self, label=label)

    def mul_public_int(self, constant: int, *, name: str | None = None) -> "RealReducedTensor":
        return RealReducedTensor(
            self.session,
            wrap_signed(self.local_share * int(constant), self.ring_bits, device=self.device),
            self.ring_bits,
            self.frac_bits,
            name,
        )

    def mul_public_tensor(self, constant: torch.Tensor | int, *, name: str | None = None) -> "RealReducedTensor":
        tensor = torch.as_tensor(constant, dtype=torch.int64, device=self.device)
        return RealReducedTensor(
            self.session,
            wrap_signed(self.local_share * tensor, self.ring_bits, device=self.device),
            self.ring_bits,
            self.frac_bits,
            name,
        )

    def __getitem__(self, item) -> "RealReducedTensor":
        return RealReducedTensor(self.session, self.local_share[item], self.ring_bits, self.frac_bits, self.name)

    def __add__(self, other: "RealReducedTensor") -> "RealReducedTensor":
        if self.ring_bits != other.ring_bits or self.frac_bits != other.frac_bits:
            raise ValueError("reduced addition requires matching frac_bits and ring_bits")
        return RealReducedTensor(
            self.session,
            wrap_signed(self.local_share + other.local_share, self.ring_bits, device=self.device),
            self.ring_bits,
            self.frac_bits,
            self.name,
        )

    def __neg__(self) -> "RealReducedTensor":
        return RealReducedTensor(self.session, wrap_signed(-self.local_share, self.ring_bits, device=self.device), self.ring_bits, self.frac_bits, self.name)

    def __sub__(self, other: "RealReducedTensor") -> "RealReducedTensor":
        return self + (-other)
