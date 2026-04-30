from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from .offline_dealer import OfflineDealer
from .layernorm_structured import (
    StructuredLayerNormMetadata,
    layernorm_structured_metadata,
    layernorm_structured_runtime_mode,
    layernorm_structured_runtime_enabled,
)
from .runtime import RealMPCSession, RealReducedTensor, RealSharedTensor, ars_shift, trunc_div_power_of_two, wrap_signed, wrap_unsigned


@contextmanager
def _session_timed(session: RealMPCSession, label: str):
    with session.timed(label):
        yield


def _tensor_bits(value: RealSharedTensor | RealReducedTensor | torch.Tensor | torch.Size | tuple[int, ...], ring_bits: int) -> int:
    if isinstance(value, (RealSharedTensor, RealReducedTensor)):
        numel = int(value.local_share.numel())
    elif isinstance(value, torch.Tensor):
        numel = int(value.numel())
    else:
        numel = int(math.prod(tuple(value)))
    return numel * int(ring_bits)


def _digit_widths(trunc_bits: int, digit_bits: int) -> list[int]:
    widths = []
    remaining = int(trunc_bits)
    while remaining > 0:
        width = min(int(digit_bits), remaining)
        widths.append(width)
        remaining -= width
    return widths


def exact_trunc_digit_bits(trunc_bits: int, digit_bits: int) -> int:
    trunc_bits = int(trunc_bits)
    if trunc_bits == 12:
        return 3
    if trunc_bits in {7, 15, 18, 24, 25}:
        return 4
    return int(digit_bits)


def _unsigned_threshold_payload(bit_width: int, thresholds: tuple[int, ...], *, device: torch.device) -> torch.Tensor:
    size = 1 << int(bit_width)
    values = torch.arange(size, dtype=torch.int64, device=device)
    threshold_tensor = torch.tensor(thresholds, dtype=torch.int64, device=device)
    if threshold_tensor.numel() == 0:
        return torch.empty(0, size, dtype=torch.int64, device=device)
    return (values.unsqueeze(0) >= threshold_tensor.unsqueeze(-1)).to(torch.int64)


def _cached_int64_tensor(
    session: RealMPCSession,
    cache_key: tuple[object, ...],
    values,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    tensor = torch.tensor(values, dtype=torch.int64, device=session.device if device is None else device)
    session.object_cache[cache_key] = tensor
    return tensor


def _maybe_dump_interval_debug(
    session: RealMPCSession,
    *,
    prefix: str | None,
    payload: dict[str, object],
) -> None:
    if not prefix:
        return
    debug_prefix = os.environ.get("ACTFUNCTION_DEBUG_INTERVAL_PREFIX", "").strip()
    if not debug_prefix or str(prefix) != debug_prefix:
        return
    debug_out = os.environ.get("ACTFUNCTION_DEBUG_INTERVAL_OUT", "").strip()
    if not debug_out:
        raise ValueError("ACTFUNCTION_DEBUG_INTERVAL_OUT must be set when ACTFUNCTION_DEBUG_INTERVAL_PREFIX is enabled")
    dump_path = Path(debug_out.format(rank=session.rank))
    existing: dict[str, object] = {}
    if dump_path.exists():
        loaded = torch.load(dump_path, map_location="cpu")
        if isinstance(loaded, dict):
            existing = loaded
    normalized: dict[str, object] = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            normalized[key] = value.detach().cpu()
        else:
            normalized[key] = value
    existing[str(prefix)] = normalized
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(existing, dump_path)


def _maybe_dump_layernorm_debug(
    session: RealMPCSession,
    *,
    prefix: str | None,
    payload: dict[str, object],
) -> None:
    if not prefix:
        return
    debug_prefix = os.environ.get("ACTFUNCTION_DEBUG_LAYERNORM_PREFIX", "").strip()
    if not debug_prefix or str(prefix) != debug_prefix:
        return
    debug_out = os.environ.get("ACTFUNCTION_DEBUG_LAYERNORM_OUT", "").strip()
    if not debug_out:
        raise ValueError("ACTFUNCTION_DEBUG_LAYERNORM_OUT must be set when ACTFUNCTION_DEBUG_LAYERNORM_PREFIX is enabled")
    dump_path = Path(debug_out.format(rank=session.rank))
    existing: dict[str, object] = {}
    if dump_path.exists():
        loaded = torch.load(dump_path, map_location="cpu")
        if isinstance(loaded, dict):
            existing = loaded
    prior = existing.get(str(prefix))
    if not isinstance(prior, dict):
        prior = {}
    normalized: dict[str, object] = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            normalized[key] = value.detach().cpu()
        elif isinstance(value, RealSharedTensor):
            normalized[key] = value.local_share.detach().cpu()
        else:
            normalized[key] = value
    prior.update(normalized)
    existing[str(prefix)] = prior
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(existing, dump_path)


def reduced_public_unsigned(
    session: RealMPCSession,
    value: torch.Tensor | int,
    *,
    ring_bits: int,
    frac_bits: int,
    name: str | None = None,
) -> RealReducedTensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.tensor(value, dtype=torch.int64, device=session.device)
    if session.rank == 0:
        share = wrap_signed(tensor.to(torch.int64), ring_bits, device=session.device)
    else:
        share = torch.zeros_like(tensor, dtype=torch.int64, device=session.device)
    return RealReducedTensor(session, share, ring_bits=ring_bits, frac_bits=int(frac_bits), name=name)


def reduced_from_shared(value: RealSharedTensor, *, name: str | None = None) -> RealReducedTensor:
    return RealReducedTensor(value.session, value.local_share.clone(), ring_bits=value.ring_bits, frac_bits=value.frac_bits, name=value.name if name is None else name)


def _public_encoded_like(session: RealMPCSession, value: torch.Tensor | int, *, frac_bits: int, ref: RealSharedTensor, name: str | None = None) -> RealSharedTensor:
    return session.public_encoded(value, frac_bits=frac_bits, ring_bits=ref.ring_bits, name=name)


def _reinterpret_shared_frac_bits(x: RealSharedTensor, *, frac_bits: int, name: str | None = None) -> RealSharedTensor:
    return RealSharedTensor(x.session, x.local_share, frac_bits=int(frac_bits), ring_bits=x.ring_bits, name=x.name if name is None else name)


def _reduced_table_lookup(table: RealReducedTensor, public_index: torch.Tensor) -> RealReducedTensor:
    index = public_index.to(table.device, dtype=torch.long).unsqueeze(-1)
    local = torch.take_along_dim(table.local_share, index, dim=-1).squeeze(-1)
    return RealReducedTensor(table.session, local, table.ring_bits, table.frac_bits, table.name)


def _reduced_payload_table_lookup(table: RealReducedTensor, public_index: torch.Tensor) -> RealReducedTensor:
    index = public_index.to(table.device, dtype=torch.long)
    payload_ndim = max(0, table.local_share.ndim - index.ndim - 1)
    gather_index = index.view(*index.shape, *([1] * payload_ndim), 1)
    local = torch.take_along_dim(table.local_share, gather_index, dim=-1).squeeze(-1)
    return RealReducedTensor(table.session, local, table.ring_bits, table.frac_bits, table.name)


def _lookup_tensor_to_reduced(
    session: RealMPCSession,
    table: torch.Tensor,
    public_index: torch.Tensor,
    *,
    ring_bits: int,
    frac_bits: int,
    name: str | None = None,
) -> RealReducedTensor:
    index = public_index.to(table.device, dtype=torch.long).unsqueeze(-1)
    local = torch.take_along_dim(table, index, dim=-1).squeeze(-1)
    if local.dtype != torch.int64:
        local = local.to(torch.int64)
    return RealReducedTensor(session, local, ring_bits=ring_bits, frac_bits=frac_bits, name=name)


def _lookup_payload_tensor_to_reduced(
    session: RealMPCSession,
    table: torch.Tensor,
    public_index: torch.Tensor,
    *,
    ring_bits: int,
    frac_bits: int,
    name: str | None = None,
) -> RealReducedTensor:
    index = public_index.to(table.device, dtype=torch.long)
    payload_ndim = max(0, table.ndim - index.ndim - 1)
    gather_index = index.view(*index.shape, *([1] * payload_ndim), 1)
    local = torch.take_along_dim(table, gather_index, dim=-1).squeeze(-1)
    if local.dtype != torch.int64:
        local = local.to(torch.int64)
    return RealReducedTensor(session, local, ring_bits=ring_bits, frac_bits=frac_bits, name=name)


def _expand_shared_last_dim(value: RealSharedTensor, size: int, *, name: str | None = None) -> RealSharedTensor:
    return RealSharedTensor(
        value.session,
        value.local_share.unsqueeze(-1).expand(*value.shape, size),
        frac_bits=value.frac_bits,
        ring_bits=value.ring_bits,
        name=value.name if name is None else name,
    )


def _broadcast_shared_to_shape(value: RealSharedTensor, shape: tuple[int, ...], *, name: str | None = None) -> RealSharedTensor:
    target = tuple(int(dim) for dim in shape)
    if tuple(value.shape) == target:
        return value.clone() if name is None else RealSharedTensor(value.session, value.local_share.clone(), value.frac_bits, value.ring_bits, name)
    if tuple(value.shape) == tuple(target[:-1]):
        return _expand_shared_last_dim(value, target[-1], name=name)
    if tuple(value.shape) == (target[-1],):
        view = value.reshape(*([1] * (len(target) - 1)), target[-1])
        out = view.expand(*target)
        if name is not None:
            out.name = name
        return out
    if tuple(value.shape) == tuple(target[:-1]) + (1,):
        out = value.expand(*target)
        if name is not None:
            out.name = name
        return out
    raise ValueError(f"cannot broadcast shared tensor of shape {tuple(value.shape)} to {target}")


def _mul_public_encoded(
    left: RealSharedTensor,
    encoded_constant: torch.Tensor | int,
    *,
    constant_frac_bits: int,
    out_frac_bits: int,
    prefix: str | None = None,
    digit_bits: int = 4,
    small_ltz_use_b2a: bool = False,
    name: str | None = None,
) -> RealSharedTensor:
    return left.session.mul_public_encoded(
        left,
        encoded_constant,
        constant_frac_bits=constant_frac_bits,
        out_frac_bits=out_frac_bits,
        prefix=prefix,
        digit_bits=digit_bits,
        small_ltz_use_b2a=small_ltz_use_b2a,
        name=name,
    )


def _coerce_compare_operand(
    session: RealMPCSession,
    operand: RealSharedTensor | torch.Tensor | float | int,
    *,
    frac_bits: int,
    ring_bits: int,
    ref_device: torch.device,
) -> RealSharedTensor:
    if isinstance(operand, RealSharedTensor):
        if operand.ring_bits != ring_bits:
            raise ValueError("comparison requires matching ring bits")
        if operand.frac_bits == frac_bits:
            return operand
        if operand.frac_bits > frac_bits:
            raise ValueError("comparison alignment only supports lifting precision")
        scale = 1 << (frac_bits - operand.frac_bits)
        return RealSharedTensor(session, session.wrap(operand.local_share * scale, ring_bits=ring_bits), frac_bits=frac_bits, ring_bits=ring_bits, name=operand.name)
    encoded = session.encode(operand if isinstance(operand, torch.Tensor) else torch.tensor(operand, device=ref_device), frac_bits=frac_bits, ring_bits=ring_bits)
    return session.public_encoded(encoded, frac_bits=frac_bits, ring_bits=ring_bits)


@dataclass
class B2APreproc:
    output_ring_bits: int
    out_frac_bits: int
    mask_bit_z2: RealReducedTensor
    mask_bit_arith: RealReducedTensor


def load_b2a_preproc(session: RealMPCSession, prefix: str, *, output_ring_bits: int, out_frac_bits: int = 0) -> B2APreproc:
    cache_key = ("b2a", prefix, int(output_ring_bits), int(out_frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    preproc = B2APreproc(
        output_ring_bits=int(output_ring_bits),
        out_frac_bits=int(out_frac_bits),
        mask_bit_z2=session.share_from_cache(f"{prefix}/mask_bit_z2", frac_bits=0, ring_bits=1, reduced=True),
        mask_bit_arith=session.share_from_cache(f"{prefix}/mask_bit_arith", frac_bits=int(out_frac_bits), ring_bits=int(output_ring_bits), reduced=True),
    )
    session.object_cache[cache_key] = preproc
    return preproc


def pi_b2a_reduced(session: RealMPCSession, bit: RealReducedTensor, *, preproc: B2APreproc, name: str | None = None) -> RealReducedTensor:
    masked = RealReducedTensor(
        session,
        wrap_signed(bit.local_share + preproc.mask_bit_z2.local_share, 1, device=bit.device),
        ring_bits=1,
        frac_bits=0,
    )
    masked_open = session.open_unsigned(masked, label="b2a")
    public_masked = reduced_public_unsigned(session, masked_open, ring_bits=preproc.output_ring_bits, frac_bits=preproc.out_frac_bits)
    correction = preproc.mask_bit_arith.mul_public_tensor(2 * masked_open)
    out = preproc.mask_bit_arith + public_masked - correction
    if name is not None:
        out.name = name
    return out


def pi_b2a_reduced_batched(
    session: RealMPCSession,
    bits: list[RealReducedTensor],
    *,
    preprocs: list[B2APreproc],
    names: list[str | None] | None = None,
) -> list[RealReducedTensor]:
    if not bits:
        return []
    if names is None:
        names = [None] * len(bits)
    masked_list = [
        RealReducedTensor(
            session,
            wrap_signed(bit.local_share + preproc.mask_bit_z2.local_share, 1, device=bit.device),
            ring_bits=1,
            frac_bits=0,
        )
        for bit, preproc in zip(bits, preprocs)
    ]
    masked_opens = session.open_batch(masked_list, label="b2a")
    outputs: list[RealReducedTensor] = []
    for masked_open, preproc, name in zip(masked_opens, preprocs, names):
        public_masked = reduced_public_unsigned(session, masked_open, ring_bits=preproc.output_ring_bits, frac_bits=preproc.out_frac_bits)
        correction = preproc.mask_bit_arith.mul_public_tensor(2 * masked_open)
        out = preproc.mask_bit_arith + public_masked - correction
        if name is not None:
            out.name = name
        outputs.append(out)
    return outputs


@dataclass
class SmallLTZPreproc:
    compare_ring_bits: int
    output_ring_bits: int
    out_frac_bits: int
    table_ring_bits: int
    use_b2a: bool
    shift_mask: RealReducedTensor
    ltz_table: torch.Tensor
    b2a_preproc: B2APreproc | None = None


def load_small_ltz_preproc(
    session: RealMPCSession,
    prefix: str,
    *,
    compare_ring_bits: int,
    output_ring_bits: int,
    out_frac_bits: int = 0,
    use_b2a: bool = False,
) -> SmallLTZPreproc:
    cache_key = ("small_ltz", prefix, int(compare_ring_bits), int(output_ring_bits), int(out_frac_bits), bool(use_b2a))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    table_ring_bits = 1 if use_b2a else int(output_ring_bits)
    b2a_preproc = None
    if use_b2a:
        b2a_preproc = load_b2a_preproc(session, f"{prefix}/b2a", output_ring_bits=int(output_ring_bits), out_frac_bits=int(out_frac_bits))
    preproc = SmallLTZPreproc(
        compare_ring_bits=int(compare_ring_bits),
        output_ring_bits=int(output_ring_bits),
        out_frac_bits=int(out_frac_bits),
        table_ring_bits=table_ring_bits,
        use_b2a=bool(use_b2a),
        shift_mask=session.share_from_cache(f"{prefix}/shift_mask", frac_bits=0, ring_bits=int(compare_ring_bits), reduced=True),
        ltz_table=session.preproc_lookup_tensor(f"{prefix}/ltz_table", ring_bits=table_ring_bits),
        b2a_preproc=b2a_preproc,
    )
    session.object_cache[cache_key] = preproc
    return preproc


def pi_small_ltz(session: RealMPCSession, value: RealReducedTensor, *, preproc: SmallLTZPreproc, name: str | None = None) -> RealReducedTensor:
    masked = value + preproc.shift_mask
    masked_open = session.open_unsigned(masked, label="small_ltz_online")
    out = _lookup_tensor_to_reduced(
        session,
        preproc.ltz_table,
        masked_open,
        ring_bits=preproc.table_ring_bits,
        frac_bits=preproc.out_frac_bits,
        name=name,
    )
    if preproc.use_b2a and preproc.b2a_preproc is not None:
        out = pi_b2a_reduced(session, out, preproc=preproc.b2a_preproc, name=name)
    if name is not None:
        out.name = name
    return out


def pi_small_ltz_batched(
    session: RealMPCSession,
    values: list[RealReducedTensor],
    *,
    preprocs: list[SmallLTZPreproc],
    names: list[str | None] | None = None,
) -> list[RealReducedTensor]:
    if not values:
        return []
    if names is None:
        names = [None] * len(values)
    masked = [value + preproc.shift_mask for value, preproc in zip(values, preprocs)]
    masked_opens = session.open_batch(masked, label="small_ltz_online")
    outputs = []
    pending_b2a: list[RealReducedTensor] = []
    pending_preproc: list[B2APreproc] = []
    pending_indices: list[int] = []
    for idx, (masked_open, preproc, name) in enumerate(zip(masked_opens, preprocs, names)):
        out = _lookup_tensor_to_reduced(
            session,
            preproc.ltz_table,
            masked_open,
            ring_bits=preproc.table_ring_bits,
            frac_bits=preproc.out_frac_bits,
            name=name,
        )
        if preproc.use_b2a and preproc.b2a_preproc is not None:
            pending_b2a.append(out)
            pending_preproc.append(preproc.b2a_preproc)
            pending_indices.append(idx)
        outputs.append(out)
        if name is not None:
            outputs[-1].name = name
    if pending_b2a:
        converted = pi_b2a_reduced_batched(session, pending_b2a, preprocs=pending_preproc, names=[names[idx] for idx in pending_indices])
        for idx, out in zip(pending_indices, converted):
            outputs[idx] = out
    return outputs


@dataclass
class SmallLUTPreproc:
    input_ring_bits: int
    output_ring_bits: int
    out_frac_bits: int
    shift_mask: RealReducedTensor
    lut_table: torch.Tensor


@dataclass
class SmallLUTSelectorPreproc:
    input_ring_bits: int
    output_ring_bits: int
    out_frac_bits: int
    shift_mask: RealReducedTensor
    selector_neg_shift: RealReducedTensor
    selector_b2a_preproc: B2APreproc


def load_small_lut_preproc(
    session: RealMPCSession,
    prefix: str,
    *,
    input_ring_bits: int,
    output_ring_bits: int,
    out_frac_bits: int = 0,
) -> SmallLUTPreproc:
    cache_key = ("small_lut", prefix, int(input_ring_bits), int(output_ring_bits), int(out_frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    preproc = SmallLUTPreproc(
        input_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
        out_frac_bits=int(out_frac_bits),
        shift_mask=session.share_from_cache(f"{prefix}/shift_mask", frac_bits=0, ring_bits=int(input_ring_bits), reduced=True),
        lut_table=session.preproc_lookup_tensor(f"{prefix}/lut_table", ring_bits=int(output_ring_bits)),
    )
    session.object_cache[cache_key] = preproc
    return preproc


def load_small_lut_selector_preproc(
    session: RealMPCSession,
    prefix: str,
    *,
    input_ring_bits: int,
    output_ring_bits: int,
    out_frac_bits: int = 0,
) -> SmallLUTSelectorPreproc:
    cache_key = ("small_lut_selector", prefix, int(input_ring_bits), int(output_ring_bits), int(out_frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    preproc = SmallLUTSelectorPreproc(
        input_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
        out_frac_bits=int(out_frac_bits),
        shift_mask=session.share_from_cache(f"{prefix}/shift_mask", frac_bits=0, ring_bits=int(input_ring_bits), reduced=True),
        selector_neg_shift=session.share_from_cache(f"{prefix}/selector_neg_shift", frac_bits=0, ring_bits=1, reduced=True),
        selector_b2a_preproc=load_b2a_preproc(session, f"{prefix}/selector_b2a", output_ring_bits=int(output_ring_bits), out_frac_bits=0),
    )
    session.object_cache[cache_key] = preproc
    return preproc


def pi_small_lut_batched(
    session: RealMPCSession,
    values: list[RealReducedTensor],
    *,
    preprocs: list[SmallLUTPreproc],
    names: list[str | None] | None = None,
) -> list[RealReducedTensor]:
    if not values:
        return []
    if names is None:
        names = [None] * len(values)
    masked = [value + preproc.shift_mask for value, preproc in zip(values, preprocs)]
    masked_opens = session.open_batch(masked, label="small_lut_online")
    outputs = []
    for masked_open, preproc, name in zip(masked_opens, preprocs, names):
        out = _lookup_payload_tensor_to_reduced(
            session,
            preproc.lut_table,
            masked_open,
            ring_bits=preproc.output_ring_bits,
            frac_bits=preproc.out_frac_bits,
            name=name,
        )
        if name is not None:
            out.name = name
        outputs.append(out)
    return outputs


def _selector_from_open(
    session: RealMPCSession,
    preproc: SmallLUTSelectorPreproc,
    opened: torch.Tensor,
) -> RealReducedTensor:
    domain = 1 << int(preproc.input_ring_bits)
    positions = torch.arange(domain, dtype=torch.int64, device=session.device)
    view_shape = (1,) * int(opened.ndim) + (domain,)
    index = torch.remainder(positions.view(view_shape) - opened.unsqueeze(-1).to(torch.int64), domain).to(torch.long)
    local = torch.gather(preproc.selector_neg_shift.local_share, dim=-1, index=index)
    return RealReducedTensor(session, wrap_signed(local, 1, device=session.device), ring_bits=1, frac_bits=0)


def _selector_lut_from_b2a(
    session: RealMPCSession,
    selector_arith: RealReducedTensor,
    public_values: torch.Tensor,
    preproc: SmallLUTSelectorPreproc,
    *,
    name: str | None = None,
) -> RealReducedTensor:
    values = public_values.to(device=session.device, dtype=torch.int64)
    domain = 1 << int(preproc.input_ring_bits)
    if values.ndim != 1 or int(values.numel()) != domain:
        raise ValueError("selector LUT values must be one-dimensional with the input domain size")
    view_shape = (1,) * (selector_arith.local_share.ndim - 1) + (domain,)
    weighted = selector_arith.local_share * values.view(view_shape)
    out = wrap_signed(weighted.sum(dim=-1), preproc.output_ring_bits, device=session.device)
    return RealReducedTensor(session, out, ring_bits=preproc.output_ring_bits, frac_bits=preproc.out_frac_bits, name=name)


def pi_small_lut_selector_b2a_batched(
    session: RealMPCSession,
    values: list[RealReducedTensor],
    *,
    public_values: list[torch.Tensor],
    preprocs: list[SmallLUTSelectorPreproc],
    names: list[str | None] | None = None,
) -> list[RealReducedTensor]:
    if not values:
        return []
    if names is None:
        names = [None] * len(values)
    masked = [value + preproc.shift_mask for value, preproc in zip(values, preprocs)]
    masked_opens = session.open_batch(masked, label="small_lut_selector_online")
    selector_bits = [
        _selector_from_open(session, preproc, opened)
        for opened, preproc in zip(masked_opens, preprocs)
    ]
    selector_arith = pi_b2a_reduced_batched(
        session,
        selector_bits,
        preprocs=[preproc.selector_b2a_preproc for preproc in preprocs],
        names=names,
    )
    return [
        _selector_lut_from_b2a(session, selector, public, preproc, name=name)
        for selector, public, preproc, name in zip(selector_arith, public_values, preprocs, names)
    ]


def pi_small_lookup_mixed_batched(
    session: RealMPCSession,
    *,
    ltz_values: list[RealReducedTensor],
    ltz_preprocs: list[SmallLTZPreproc],
    lut_values: list[RealReducedTensor],
    lut_preprocs: list[SmallLUTPreproc],
    ltz_names: list[str | None] | None = None,
    lut_names: list[str | None] | None = None,
) -> tuple[list[RealReducedTensor], list[RealReducedTensor]]:
    ltz_names = [None] * len(ltz_values) if ltz_names is None else ltz_names
    lut_names = [None] * len(lut_values) if lut_names is None else lut_names
    masked = [value + preproc.shift_mask for value, preproc in zip(ltz_values, ltz_preprocs)]
    masked.extend(value + preproc.shift_mask for value, preproc in zip(lut_values, lut_preprocs))
    opens = session.open_batch(masked, label="small_lookup_mixed_online")
    ltz_opens = opens[: len(ltz_values)]
    lut_opens = opens[len(ltz_values) :]
    ltz_outputs = [
        _lookup_tensor_to_reduced(
            session,
            preproc.ltz_table,
            opened,
            ring_bits=preproc.table_ring_bits,
            frac_bits=preproc.out_frac_bits,
        )
        for opened, preproc in zip(ltz_opens, ltz_preprocs)
    ]
    lut_outputs = [
        _lookup_payload_tensor_to_reduced(
            session,
            preproc.lut_table,
            opened,
            ring_bits=preproc.output_ring_bits,
            frac_bits=preproc.out_frac_bits,
        )
        for opened, preproc in zip(lut_opens, lut_preprocs)
    ]
    pending_bits = []
    pending_preprocs = []
    pending_indices = []
    for idx, (out, preproc) in enumerate(zip(ltz_outputs, ltz_preprocs)):
        if preproc.use_b2a and preproc.b2a_preproc is not None:
            pending_bits.append(out)
            pending_preprocs.append(preproc.b2a_preproc)
            pending_indices.append(idx)
    if pending_bits:
        converted = pi_b2a_reduced_batched(session, pending_bits, preprocs=pending_preprocs, names=[ltz_names[idx] for idx in pending_indices])
        for idx, out in zip(pending_indices, converted):
            ltz_outputs[idx] = out
    for out, name in zip(ltz_outputs, ltz_names):
        if name is not None:
            out.name = name
    for out, name in zip(lut_outputs, lut_names):
        if name is not None:
            out.name = name
    return ltz_outputs, lut_outputs


def pi_small_lookup_selector_mixed_batched(
    session: RealMPCSession,
    *,
    ltz_values: list[RealReducedTensor],
    ltz_preprocs: list[SmallLTZPreproc],
    selector_lut_values: list[RealReducedTensor],
    selector_lut_public_values: list[torch.Tensor],
    selector_lut_preprocs: list[SmallLUTSelectorPreproc],
    ltz_names: list[str | None] | None = None,
    selector_lut_names: list[str | None] | None = None,
) -> tuple[list[RealReducedTensor], list[RealReducedTensor]]:
    ltz_names = [None] * len(ltz_values) if ltz_names is None else ltz_names
    selector_lut_names = [None] * len(selector_lut_values) if selector_lut_names is None else selector_lut_names
    masked = [value + preproc.shift_mask for value, preproc in zip(ltz_values, ltz_preprocs)]
    masked.extend(value + preproc.shift_mask for value, preproc in zip(selector_lut_values, selector_lut_preprocs))
    opens = session.open_batch(masked, label="small_lookup_selector_mixed_online")
    ltz_opens = opens[: len(ltz_values)]
    selector_opens = opens[len(ltz_values) :]
    ltz_outputs = [
        _lookup_tensor_to_reduced(
            session,
            preproc.ltz_table,
            opened,
            ring_bits=preproc.table_ring_bits,
            frac_bits=preproc.out_frac_bits,
        )
        for opened, preproc in zip(ltz_opens, ltz_preprocs)
    ]
    selector_bits = [
        _selector_from_open(session, preproc, opened)
        for opened, preproc in zip(selector_opens, selector_lut_preprocs)
    ]
    pending_bits: list[RealReducedTensor] = []
    pending_preprocs: list[B2APreproc] = []
    pending_kinds: list[tuple[str, int]] = []
    for idx, (out, preproc) in enumerate(zip(ltz_outputs, ltz_preprocs)):
        if preproc.use_b2a and preproc.b2a_preproc is not None:
            pending_bits.append(out)
            pending_preprocs.append(preproc.b2a_preproc)
            pending_kinds.append(("ltz", idx))
    for idx, (selector, preproc) in enumerate(zip(selector_bits, selector_lut_preprocs)):
        pending_bits.append(selector)
        pending_preprocs.append(preproc.selector_b2a_preproc)
        pending_kinds.append(("selector", idx))
    selector_arith: list[RealReducedTensor | None] = [None] * len(selector_bits)
    if pending_bits:
        pending_names = [
            ltz_names[idx] if kind == "ltz" else selector_lut_names[idx]
            for kind, idx in pending_kinds
        ]
        converted = pi_b2a_reduced_batched(session, pending_bits, preprocs=pending_preprocs, names=pending_names)
        for (kind, idx), out in zip(pending_kinds, converted):
            if kind == "ltz":
                ltz_outputs[idx] = out
            else:
                selector_arith[idx] = out
    lut_outputs: list[RealReducedTensor] = []
    for idx, (selector, public, preproc, name) in enumerate(
        zip(selector_arith, selector_lut_public_values, selector_lut_preprocs, selector_lut_names)
    ):
        if selector is None:
            raise RuntimeError("selector B2A output missing")
        lut_outputs.append(_selector_lut_from_b2a(session, selector, public, preproc, name=name))
    for out, name in zip(ltz_outputs, ltz_names):
        if name is not None:
            out.name = name
    return ltz_outputs, lut_outputs


@dataclass
class LTRandPreproc:
    prefix: str
    input_ring_bits: int
    trunc_bits: int
    digit_bits: int
    digit_widths: tuple[int, ...]
    compare_ring_bits: int
    output_ring_bits: int
    frac_bits: int
    out_frac_bits: int
    r_mask: RealSharedTensor
    r1: RealReducedTensor
    sign_tables: list[torch.Tensor]
    sign_tables_stacked: torch.Tensor
    sign_table_offsets: torch.Tensor | None
    digit_shifts: torch.Tensor
    digit_masks: torch.Tensor
    digit_weights: torch.Tensor
    small_ltz_preproc: SmallLTZPreproc | None
    rhigh: RealReducedTensor


@dataclass
class IntervalSelectAssets:
    thresholds: torch.Tensor
    outer_preproc: LTRandPreproc
    helper_preprocs: list[SmallLTZPreproc]
    final_b2a_preprocs: list[B2APreproc]
    helper_shift_mask: torch.Tensor
    helper_table: torch.Tensor
    b2a_mask_bit_z2: torch.Tensor
    b2a_mask_bit_arith_local: torch.Tensor


@dataclass
class StructuredLayerNormAssets:
    metadata: StructuredLayerNormMetadata
    shared_assets: IntervalSelectAssets | None = None
    merged_coeffs_q12: torch.Tensor | None = None
    exponent_assets: IntervalSelectAssets | None = None
    norm_assets: IntervalSelectAssets | None = None
    norm_lut_preproc: SmallLUTPreproc | None = None
    exponent_scale_coeffs: torch.Tensor | None = None
    coeff_table_q12: torch.Tensor | None = None


@dataclass
class ProbTruncPreproc:
    prefix: str
    ring_bits: int
    trunc_bits: int
    frac_bits: int
    out_frac_bits: int
    r_mask: RealSharedTensor
    r_trunc: RealSharedTensor


def _is_forbidden_nonlinear_exact_ltrand_prefix(prefix: str) -> bool:
    trunc_suffixes = [
        "/trunc",
        "/mean_trunc",
        "/rsqrt_trunc",
        "/final_trunc",
        "/structured_norm_trunc",
        "/mantissa_tr",
        "/final_tr",
        "/exp_trunc",
        "/q_round",
    ]
    if os.environ.get("ACTFUNCTION_SOFTMAX_REFINE_TRUNC_IMPL", "").strip().lower() not in {"legacy_exact", "legacy", "exact"}:
        trunc_suffixes.extend(("/refine_tr", "/refine/tr"))
    return any(str(prefix).endswith(suffix) for suffix in trunc_suffixes)


def _stack_sign_tables(
    tables: list[torch.Tensor],
    widths: list[int],
    *,
    device: torch.device,
) -> torch.Tensor:
    if len(tables) != len(widths):
        raise ValueError("digit sign-table stack expects one width per table")
    max_table_size = max((1 << int(width)) for width in widths) if widths else 1
    prefix_shape = tuple(tables[0].shape[:-1]) if tables else ()
    stacked = torch.zeros(
        (*prefix_shape, len(tables), max_table_size),
        dtype=tables[0].dtype if tables else torch.int64,
        device=device,
    )
    for idx, (table, width) in enumerate(zip(tables, widths)):
        stacked[..., idx, : (1 << int(width))] = table
    return stacked


def _digit_summary_from_unsigned(
    value_unsigned: torch.Tensor,
    *,
    compare_ring_bits: int,
    sign_tables_stacked: torch.Tensor,
    sign_table_offsets: torch.Tensor | None,
    digit_shifts: torch.Tensor,
    digit_masks: torch.Tensor,
    digit_weights: torch.Tensor,
) -> torch.Tensor:
    if sign_table_offsets is not None:
        digit_count = int(sign_table_offsets.numel())
        if digit_count == 0:
            return torch.zeros_like(value_unsigned, dtype=torch.int64, device=value_unsigned.device)
        view_shape = (1,) * value_unsigned.ndim + (digit_count,)
        digits = torch.bitwise_and(
            torch.bitwise_right_shift(value_unsigned.unsqueeze(-1), digit_shifts.view(view_shape)),
            digit_masks.view(view_shape),
        ).to(torch.long)
        table_prefix_ndim = sign_tables_stacked.ndim - 1
        extra_ndim = value_unsigned.ndim - table_prefix_ndim
        if extra_ndim < 0:
            raise ValueError("digit summary received a value with fewer leading dims than its sign tables")
        table_view = sign_tables_stacked.view(
            tuple(sign_tables_stacked.shape[:-1]) + (1,) * extra_ndim + (sign_tables_stacked.shape[-1],)
        )
        gather_indices = digits + sign_table_offsets.view(view_shape)
        gathered = torch.take_along_dim(table_view, gather_indices, dim=-1)
        weighted = gathered.to(torch.int64) * digit_weights.view(view_shape)
        return wrap_signed(weighted.sum(dim=-1), compare_ring_bits, device=value_unsigned.device)
    if sign_tables_stacked.shape[-2] == 0:
        return torch.zeros_like(value_unsigned, dtype=torch.int64, device=value_unsigned.device)
    digit_count = sign_tables_stacked.shape[-2]
    view_shape = (1,) * value_unsigned.ndim + (digit_count,)
    digits = torch.bitwise_and(
        torch.bitwise_right_shift(value_unsigned.unsqueeze(-1), digit_shifts.view(view_shape)),
        digit_masks.view(view_shape),
    ).to(torch.long)
    table_prefix_ndim = sign_tables_stacked.ndim - 2
    extra_ndim = value_unsigned.ndim - table_prefix_ndim
    if extra_ndim < 0:
        raise ValueError("digit summary received a value with fewer leading dims than its sign tables")
    table_view = sign_tables_stacked.view(
        tuple(sign_tables_stacked.shape[:-2]) + (1,) * extra_ndim + tuple(sign_tables_stacked.shape[-2:])
    )
    gathered = torch.take_along_dim(table_view, digits.unsqueeze(-1), dim=-1).squeeze(-1)
    weighted = gathered.to(torch.int64) * digit_weights.view(view_shape)
    return wrap_signed(weighted.sum(dim=-1), compare_ring_bits, device=value_unsigned.device)


def load_ltrand_preproc(
    session: RealMPCSession,
    prefix: str,
    *,
    input_ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
    output_ring_bits: int,
    frac_bits: int,
    out_frac_bits: int,
    small_ltz_use_b2a: bool = False,
    include_small_ltz: bool = True,
) -> LTRandPreproc:
    assert_no_hidden_exact = (
        os.environ.get("ACTFUNCTION_ASSERT_NO_NONLINEAR_EXACT_TRUNC", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if (
        assert_no_hidden_exact
        and getattr(session, "truncation_mode", "exact") != "exact"
        and _is_forbidden_nonlinear_exact_ltrand_prefix(str(prefix))
    ):
        raise AssertionError(
            f"forbidden nonlinear exact-truncation LTRand load in mode={session.truncation_mode}: {prefix}"
        )
    cache_key = (
        "ltrand",
        prefix,
        int(input_ring_bits),
        int(trunc_bits),
        int(digit_bits),
        int(output_ring_bits),
        int(frac_bits),
        int(out_frac_bits),
        bool(small_ltz_use_b2a),
        bool(include_small_ltz),
    )
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    widths = _digit_widths(trunc_bits, digit_bits)
    compare_ring_bits = len(widths) + 1
    sign_table_offsets = None
    if session.preproc_cache.has(f"{prefix}/sign_tables_concat"):
        sign_tables_stacked = session.preproc_lookup_tensor(
            f"{prefix}/sign_tables_concat",
            ring_bits=compare_ring_bits,
        )
        offset_values: list[int] = []
        running_offset = 0
        sign_tables = []
        for width in widths:
            offset_values.append(running_offset)
            table_size = 1 << int(width)
            sign_tables.append(sign_tables_stacked[..., running_offset : running_offset + table_size])
            running_offset += table_size
        sign_table_offsets = _cached_int64_tensor(
            session,
            ("ltrand_sign_table_offsets", tuple(widths)),
            offset_values,
        )
    elif session.preproc_cache.has(f"{prefix}/sign_tables_stacked"):
        sign_tables_stacked = session.preproc_lookup_tensor(
            f"{prefix}/sign_tables_stacked",
            ring_bits=compare_ring_bits,
        )
        sign_tables = [
            sign_tables_stacked[..., idx, : (1 << int(width))]
            for idx, width in enumerate(widths)
        ]
    else:
        sign_tables = [
            session.preproc_lookup_tensor(f"{prefix}/sign_table_{idx}", ring_bits=compare_ring_bits)
            for idx in range(len(widths))
        ]
        sign_tables_stacked = _stack_sign_tables(sign_tables, widths, device=session.device)
    digit_shifts = _cached_int64_tensor(
        session,
        ("ltrand_digit_shifts", tuple(widths)),
        [sum(widths[:idx]) for idx in range(len(widths))],
    )
    digit_masks = _cached_int64_tensor(
        session,
        ("ltrand_digit_masks", tuple(widths)),
        [(1 << int(width)) - 1 for width in widths],
    )
    digit_weights = _cached_int64_tensor(
        session,
        ("ltrand_digit_weights", tuple(widths)),
        [1 << idx for idx in range(len(widths))],
    )
    small_ltz_preproc = None
    if include_small_ltz:
        small_ltz_preproc = load_small_ltz_preproc(
            session,
            f"{prefix}/small_ltz",
            compare_ring_bits=compare_ring_bits,
            output_ring_bits=int(output_ring_bits),
            out_frac_bits=int(out_frac_bits),
            use_b2a=bool(small_ltz_use_b2a),
        )
    preproc = LTRandPreproc(
        prefix=str(prefix),
        input_ring_bits=int(input_ring_bits),
        trunc_bits=int(trunc_bits),
        digit_bits=int(digit_bits),
        digit_widths=tuple(int(width) for width in widths),
        compare_ring_bits=compare_ring_bits,
        output_ring_bits=int(output_ring_bits),
        frac_bits=int(frac_bits),
        out_frac_bits=int(out_frac_bits),
        r_mask=session.share_from_cache(f"{prefix}/r_mask", frac_bits=int(frac_bits), ring_bits=int(input_ring_bits), reduced=False),
        r1=session.share_from_cache(f"{prefix}/r1", frac_bits=int(out_frac_bits), ring_bits=int(output_ring_bits), reduced=True),
        sign_tables=sign_tables,
        sign_tables_stacked=sign_tables_stacked,
        sign_table_offsets=sign_table_offsets,
        digit_shifts=digit_shifts,
        digit_masks=digit_masks,
        digit_weights=digit_weights,
        small_ltz_preproc=small_ltz_preproc,
        rhigh=session.share_from_cache(f"{prefix}/rhigh", frac_bits=int(out_frac_bits), ring_bits=int(output_ring_bits), reduced=True),
    )
    session.object_cache[cache_key] = preproc
    return preproc


def _load_interval_select_assets(
    session: RealMPCSession,
    prefix: str,
    *,
    breakpoints: torch.Tensor | list[int],
    input_ring_bits: int,
    input_frac_bits: int = 0,
    compare_digit_bits: int,
    output_ring_bits: int,
) -> IntervalSelectAssets:
    breakpoints_tuple = tuple(int(value) for value in breakpoints)
    cache_key = (
        "interval_select_assets",
        prefix,
        breakpoints_tuple,
        int(input_ring_bits),
        int(input_frac_bits),
        int(compare_digit_bits),
        int(output_ring_bits),
    )
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    thresholds = _cached_int64_tensor(session, ("interval_thresholds", breakpoints_tuple), breakpoints_tuple)
    compare_outer = load_ltrand_preproc(
        session,
        f"{prefix}/compare_outer",
        input_ring_bits=int(input_ring_bits),
        trunc_bits=int(input_ring_bits) - 1,
        digit_bits=int(compare_digit_bits),
        output_ring_bits=1,
        frac_bits=int(input_frac_bits),
        out_frac_bits=0,
        small_ltz_use_b2a=False,
        include_small_ltz=False,
    )
    widths = _digit_widths(int(input_ring_bits) - 1, int(compare_digit_bits))
    helper_ring_bits = len(widths) + 1
    helper_preprocs: list[SmallLTZPreproc] = []
    final_b2a_preprocs: list[B2APreproc] = []
    if session.preproc_cache.has(f"{prefix}/compare_helper_shift_mask_stacked"):
        helper_shift_mask = session.share_from_cache(
            f"{prefix}/compare_helper_shift_mask_stacked",
            frac_bits=0,
            ring_bits=helper_ring_bits,
            reduced=False,
            name=f"{prefix}_compare_helper_shift_mask_stacked",
        ).local_share
        helper_table = session.preproc_lookup_tensor(
            f"{prefix}/compare_helper_table_stacked",
            ring_bits=1,
        )
        b2a_mask_bit_z2 = session.share_from_cache(
            f"{prefix}/compare_b2a_mask_bit_z2_stacked",
            frac_bits=0,
            ring_bits=1,
            reduced=True,
            name=f"{prefix}_compare_b2a_mask_bit_z2_stacked",
        ).local_share
        b2a_mask_bit_arith_local = session.share_from_cache(
            f"{prefix}/compare_b2a_mask_bit_arith_stacked",
            frac_bits=0,
            ring_bits=int(output_ring_bits),
            reduced=True,
            name=f"{prefix}_compare_b2a_mask_bit_arith_stacked",
        ).local_share
    else:
        helper_preprocs = [
            load_small_ltz_preproc(
                session,
                f"{prefix}/compare_helper_{idx}",
                compare_ring_bits=helper_ring_bits,
                output_ring_bits=1,
                out_frac_bits=0,
                use_b2a=False,
            )
            for idx in range(int(thresholds.numel()))
        ]
        final_b2a_preprocs = [
            load_b2a_preproc(
                session,
                f"{prefix}/compare_b2a_{idx}",
                output_ring_bits=int(output_ring_bits),
                out_frac_bits=0,
            )
            for idx in range(int(thresholds.numel()))
        ]
        helper_shift_mask = torch.stack([preproc.shift_mask.local_share for preproc in helper_preprocs], dim=-1)
        helper_table = torch.stack([preproc.ltz_table for preproc in helper_preprocs], dim=-2)
        b2a_mask_bit_z2 = torch.stack([preproc.mask_bit_z2.local_share for preproc in final_b2a_preprocs], dim=-1)
        b2a_mask_bit_arith_local = torch.stack([preproc.mask_bit_arith.local_share for preproc in final_b2a_preprocs], dim=-1)
    assets = IntervalSelectAssets(
        thresholds=thresholds,
        outer_preproc=compare_outer,
        helper_preprocs=helper_preprocs,
        final_b2a_preprocs=final_b2a_preprocs,
        helper_shift_mask=helper_shift_mask,
        helper_table=helper_table,
        b2a_mask_bit_z2=b2a_mask_bit_z2,
        b2a_mask_bit_arith_local=b2a_mask_bit_arith_local,
    )
    session.object_cache[cache_key] = assets
    return assets


def load_prob_trunc_preproc(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    ring_bits: int,
    trunc_bits: int,
    frac_bits: int,
    out_frac_bits: int,
) -> ProbTruncPreproc:
    cache_key = ("prob_trunc", prefix, tuple(shape), int(ring_bits), int(trunc_bits), int(frac_bits), int(out_frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    preproc = ProbTruncPreproc(
        prefix=str(prefix),
        ring_bits=int(ring_bits),
        trunc_bits=int(trunc_bits),
        frac_bits=int(frac_bits),
        out_frac_bits=int(out_frac_bits),
        r_mask=session.share_from_cache(f"{prefix}/r_mask", frac_bits=int(frac_bits), ring_bits=int(ring_bits), reduced=False),
        r_trunc=session.share_from_cache(f"{prefix}/r_trunc", frac_bits=int(out_frac_bits), ring_bits=int(ring_bits), reduced=False),
    )
    session.object_cache[cache_key] = preproc
    return preproc


@dataclass
class LTRandResult:
    masked_open_unsigned: torch.Tensor
    r1: RealReducedTensor
    u: RealReducedTensor
    rhigh: RealReducedTensor


def pi_ltrand(session: RealMPCSession, x: RealSharedTensor, *, preproc: LTRandPreproc) -> LTRandResult:
    if preproc.small_ltz_preproc is None:
        raise ValueError("LTRand preprocessing is missing its small_ltz helper")
    masked = x + preproc.r_mask
    masked_open_unsigned = session.open_unsigned(masked, ring_bits=preproc.input_ring_bits, label="ltrand_masked_open")
    low_mask = (1 << preproc.trunc_bits) - 1
    y_local = _digit_summary_from_unsigned(
        torch.bitwise_and(masked_open_unsigned, low_mask),
        compare_ring_bits=preproc.compare_ring_bits,
        sign_tables_stacked=preproc.sign_tables_stacked,
        sign_table_offsets=preproc.sign_table_offsets,
        digit_shifts=preproc.digit_shifts,
        digit_masks=preproc.digit_masks,
        digit_weights=preproc.digit_weights,
    )
    y = RealReducedTensor(session, y_local, ring_bits=preproc.compare_ring_bits, frac_bits=0)
    u = pi_small_ltz(session, y, preproc=preproc.small_ltz_preproc)
    return LTRandResult(masked_open_unsigned=masked_open_unsigned, r1=preproc.r1.clone(), u=u, rhigh=preproc.rhigh.clone())


def pi_tr(session: RealMPCSession, x: RealSharedTensor, *, preproc: LTRandPreproc) -> RealSharedTensor:
    result = pi_ltrand(session, x, preproc=preproc)
    bits = preproc.trunc_bits
    z_public = reduced_public_unsigned(
        session,
        torch.bitwise_right_shift(result.masked_open_unsigned, bits),
        ring_bits=preproc.output_ring_bits,
        frac_bits=preproc.out_frac_bits,
    )
    return (z_public - result.r1 - result.u).to_shared()


def pi_prob_truncate(
    session: RealMPCSession,
    x: RealSharedTensor,
    *,
    preproc: ProbTruncPreproc,
    name: str | None = None,
) -> RealSharedTensor:
    n = x.ring_bits
    bits = preproc.trunc_bits
    bias = 1 << (n - 2)
    shifted = x + session.public_encoded(bias, frac_bits=x.frac_bits, ring_bits=n)
    masked = shifted + preproc.r_mask
    masked_open_unsigned = session.open_unsigned(masked, ring_bits=n, label="prob_trunc_open")
    z_public = session.public_encoded(
        torch.bitwise_right_shift(masked_open_unsigned, bits),
        frac_bits=preproc.out_frac_bits,
        ring_bits=n,
    )
    bias_shift = session.public_encoded(1 << (n - 2 - bits), frac_bits=preproc.out_frac_bits, ring_bits=n)
    out = z_public - preproc.r_trunc - bias_shift
    if name is not None:
        out.name = name
    return out


def pi_local_truncate(
    session: RealMPCSession,
    x: RealSharedTensor,
    *,
    bits: int,
    out_frac_bits: int | None = None,
    name: str | None = None,
) -> RealSharedTensor:
    out = RealSharedTensor(
        session,
        session.wrap(trunc_div_power_of_two(x.local_share, bits), ring_bits=x.ring_bits),
        frac_bits=x.frac_bits - int(bits) if out_frac_bits is None else int(out_frac_bits),
        ring_bits=x.ring_bits,
        name=name if name is not None else x.name,
    )
    return out


def _pi_truncate_exact(session: RealMPCSession, x: RealSharedTensor, *, preproc: LTRandPreproc, name: str | None = None) -> RealSharedTensor:
    n = x.ring_bits
    bits = preproc.trunc_bits
    output_ring_bits = int(preproc.output_ring_bits)
    bias = 1 << (n - 2)
    shifted = x + session.public_encoded(bias, frac_bits=x.frac_bits, ring_bits=n)
    result = pi_ltrand(session, shifted, preproc=preproc)
    z_public = reduced_public_unsigned(
        session,
        torch.bitwise_right_shift(result.masked_open_unsigned, bits),
        ring_bits=output_ring_bits,
        frac_bits=preproc.out_frac_bits,
    )
    msb_xprime = torch.bitwise_right_shift(result.masked_open_unsigned, n - 1) & 1
    no_overflow = 1 - msb_xprime
    w_scaled = result.rhigh.mul_public_tensor(no_overflow).mul_public_int(1 << (n - bits))
    bias_shift = reduced_public_unsigned(session, 1 << (n - 2 - bits), ring_bits=output_ring_bits, frac_bits=preproc.out_frac_bits)
    out = (z_public - result.r1 - result.u + w_scaled - bias_shift).to_shared(name=name)
    if name is not None:
        out.name = name
    return out


def pi_truncate(session: RealMPCSession, x: RealSharedTensor, *, preproc: LTRandPreproc, name: str | None = None) -> RealSharedTensor:
    mode = getattr(session, "truncation_mode", "exact")
    if mode == "local":
        return pi_local_truncate(session, x, bits=preproc.trunc_bits, out_frac_bits=preproc.out_frac_bits, name=name)
    if mode == "probabilistic":
        prob_preproc = load_prob_trunc_preproc(
            session,
            f"{preproc.prefix}/prob",
            shape=tuple(x.shape),
            ring_bits=x.ring_bits,
            trunc_bits=preproc.trunc_bits,
            frac_bits=x.frac_bits,
            out_frac_bits=preproc.out_frac_bits,
        )
        return pi_prob_truncate(session, x, preproc=prob_preproc, name=name)
    return _pi_truncate_exact(session, x, preproc=preproc, name=name)


def pi_truncate_mode_aware(
    session: RealMPCSession,
    x: RealSharedTensor,
    *,
    prefix: str,
    trunc_bits: int,
    digit_bits: int,
    out_frac_bits: int,
    small_ltz_use_b2a: bool,
    mode_override: str | None = None,
    output_ring_bits: int | None = None,
    name: str | None = None,
) -> RealSharedTensor:
    mode = getattr(session, "truncation_mode", "exact") if mode_override is None else str(mode_override)
    target_ring_bits = x.ring_bits if output_ring_bits is None else int(output_ring_bits)
    if mode == "local" and target_ring_bits == x.ring_bits:
        return pi_local_truncate(session, x, bits=int(trunc_bits), out_frac_bits=int(out_frac_bits), name=name)
    if mode == "local":
        mode = "exact"
    if mode == "probabilistic":
        if target_ring_bits != x.ring_bits:
            mode = "exact"
        else:
            prob_preproc = load_prob_trunc_preproc(
                session,
                f"{prefix}/prob",
                shape=tuple(x.shape),
                ring_bits=x.ring_bits,
                trunc_bits=int(trunc_bits),
                frac_bits=x.frac_bits,
                out_frac_bits=int(out_frac_bits),
            )
            return pi_prob_truncate(session, x, preproc=prob_preproc, name=name)
    preproc = load_ltrand_preproc(
        session,
        prefix,
        input_ring_bits=x.ring_bits,
        trunc_bits=int(trunc_bits),
        digit_bits=exact_trunc_digit_bits(trunc_bits, digit_bits),
        output_ring_bits=target_ring_bits,
        frac_bits=x.frac_bits,
        out_frac_bits=int(out_frac_bits),
        small_ltz_use_b2a=True,
    )
    return _pi_truncate_exact(session, x, preproc=preproc, name=name)


def _layernorm_structured_norm_trunc_mode(session: RealMPCSession) -> str:
    mode = str(getattr(session, "truncation_mode", "exact"))
    return "probabilistic" if mode == "local" else mode


def pi_ltz(
    session: RealMPCSession,
    z: RealSharedTensor,
    *,
    preproc: LTRandPreproc,
    final_b2a_preproc: B2APreproc,
    name: str | None = None,
) -> RealSharedTensor:
    result = pi_ltrand(session, z, preproc=preproc)
    n = z.ring_bits
    msb = torch.bitwise_right_shift(result.masked_open_unsigned, n - 1) & 1
    bit_in_helper = result.u + result.r1 + reduced_public_unsigned(session, msb, ring_bits=1, frac_bits=0)
    out = pi_b2a_reduced(session, bit_in_helper, preproc=final_b2a_preproc, name=name)
    return out.to_shared(name=name)


def pi_interval_select_shared_secret_thresholds(
    session: RealMPCSession,
    x: RealSharedTensor,
    breakpoints: torch.Tensor | list[int],
    *,
    outer_preproc: LTRandPreproc,
    helper_preprocs: list[SmallLTZPreproc],
    final_b2a_preprocs: list[B2APreproc],
    output_ring_bits: int,
    name: str | None = None,
) -> list[RealSharedTensor]:
    masks_stacked = pi_interval_select_shared_secret_thresholds_stacked(
        session,
        x,
        breakpoints,
        outer_preproc=outer_preproc,
        helper_preprocs=helper_preprocs,
        final_b2a_preprocs=final_b2a_preprocs,
        output_ring_bits=output_ring_bits,
        name=name,
    )
    masks = [masks_stacked[..., idx] for idx in range(masks_stacked.shape[-1])]
    for idx, mask in enumerate(masks):
        if name is not None:
            mask.name = f"{name}_{idx}"
    return masks


def _pi_interval_select_shared_secret_thresholds_stacked_core(
    session: RealMPCSession,
    x: RealSharedTensor,
    *,
    debug_prefix: str | None = None,
    thresholds: torch.Tensor,
    outer_preproc: LTRandPreproc,
    helper_shift_mask: torch.Tensor,
    helper_table: torch.Tensor,
    b2a_mask_bit_z2: torch.Tensor,
    b2a_mask_bit_arith_local: torch.Tensor,
    output_ring_bits: int,
    name: str | None = None,
) -> RealSharedTensor:
    if thresholds.numel() == 0:
        one_local = torch.ones(*x.shape, 1, dtype=torch.int64, device=x.device) if session.rank == 0 else torch.zeros(*x.shape, 1, dtype=torch.int64, device=x.device)
        return RealSharedTensor(session, one_local, frac_bits=0, ring_bits=output_ring_bits, name=name)

    threshold_count = int(thresholds.numel())
    masked = x + outer_preproc.r_mask
    masked_open_unsigned = session.open_unsigned(masked, ring_bits=outer_preproc.input_ring_bits, label="ltrand_masked_open")
    compare_ring_bits = outer_preproc.compare_ring_bits
    low_mask = (1 << outer_preproc.trunc_bits) - 1
    thresholds_view = thresholds.view(*([1] * masked_open_unsigned.ndim), threshold_count)
    shifted_open = wrap_unsigned(
        masked_open_unsigned.unsqueeze(-1) - thresholds_view,
        outer_preproc.input_ring_bits,
        device=x.device,
    )
    y_local = _digit_summary_from_unsigned(
        torch.bitwise_and(shifted_open, low_mask),
        compare_ring_bits=compare_ring_bits,
        sign_tables_stacked=outer_preproc.sign_tables_stacked,
        sign_table_offsets=outer_preproc.sign_table_offsets,
        digit_shifts=outer_preproc.digit_shifts,
        digit_masks=outer_preproc.digit_masks,
        digit_weights=outer_preproc.digit_weights,
    )

    helper_masked = RealReducedTensor(
        session,
        wrap_signed(y_local + helper_shift_mask, compare_ring_bits, device=x.device),
        ring_bits=compare_ring_bits,
        frac_bits=0,
    )
    helper_masked_open = session.open_unsigned(helper_masked, label="small_ltz_online")
    u_local = torch.take_along_dim(helper_table, helper_masked_open.to(torch.long).unsqueeze(-1), dim=-1).squeeze(-1)
    if u_local.dtype != torch.int64:
        u_local = u_local.to(torch.int64)
    msb = torch.bitwise_right_shift(shifted_open, outer_preproc.input_ring_bits - 1) & 1
    r1_local = outer_preproc.r1.local_share.unsqueeze(-1).expand_as(u_local)
    public_msb_local = wrap_signed(msb.to(torch.int64), 1, device=x.device) if session.rank == 0 else torch.zeros_like(msb, dtype=torch.int64, device=x.device)
    helper_bits = RealReducedTensor(
        session,
        wrap_signed(u_local + r1_local + public_msb_local, 1, device=x.device),
        ring_bits=1,
        frac_bits=0,
    )

    b2a_mask_bit_arith = RealReducedTensor(session, b2a_mask_bit_arith_local, ring_bits=output_ring_bits, frac_bits=0)
    b2a_masked = RealReducedTensor(
        session,
        wrap_signed(helper_bits.local_share + b2a_mask_bit_z2, 1, device=x.device),
        ring_bits=1,
        frac_bits=0,
    )
    b2a_masked_open = session.open_unsigned(b2a_masked, label="b2a")
    public_masked = reduced_public_unsigned(session, b2a_masked_open, ring_bits=output_ring_bits, frac_bits=0)
    comparisons = (b2a_mask_bit_arith + public_masked - b2a_mask_bit_arith.mul_public_tensor(2 * b2a_masked_open)).to_shared()

    one_local = torch.ones(*x.shape, 1, dtype=torch.int64, device=x.device) if session.rank == 0 else torch.zeros(*x.shape, 1, dtype=torch.int64, device=x.device)
    first = comparisons.local_share[..., :1]
    diffs = session.wrap(comparisons.local_share[..., 1:] - comparisons.local_share[..., :-1], ring_bits=output_ring_bits)
    last = session.wrap(one_local - comparisons.local_share[..., -1:], ring_bits=output_ring_bits)
    mask_local = torch.cat([first, diffs, last], dim=-1)
    _maybe_dump_interval_debug(
        session,
        prefix=debug_prefix,
        payload={
            "thresholds": thresholds,
            "masked_open_unsigned": masked_open_unsigned,
            "shifted_open": shifted_open,
            "y_local": y_local,
            "helper_shift_mask": helper_shift_mask,
            "helper_masked_open": helper_masked_open,
            "u_local": u_local,
            "r1_local": r1_local,
            "msb": msb,
            "public_msb_local": public_msb_local,
            "helper_bits_local": helper_bits.local_share,
            "b2a_mask_bit_z2": b2a_mask_bit_z2,
            "b2a_mask_bit_arith_local": b2a_mask_bit_arith_local,
            "b2a_masked_open": b2a_masked_open,
            "comparisons_local": comparisons.local_share,
            "mask_local": mask_local,
        },
    )
    return RealSharedTensor(session, mask_local, frac_bits=0, ring_bits=output_ring_bits, name=name)


def pi_interval_select_shared_secret_thresholds_stacked(
    session: RealMPCSession,
    x: RealSharedTensor,
    breakpoints: torch.Tensor | list[int],
    *,
    outer_preproc: LTRandPreproc,
    helper_preprocs: list[SmallLTZPreproc],
    final_b2a_preprocs: list[B2APreproc],
    output_ring_bits: int,
    name: str | None = None,
) -> RealSharedTensor:
    thresholds = torch.as_tensor(breakpoints, dtype=torch.int64, device=x.device)
    threshold_count = int(thresholds.numel())
    if threshold_count != len(helper_preprocs) or threshold_count != len(final_b2a_preprocs):
        raise ValueError("interval selection requires one helper and one B2A preproc per threshold")
    return _pi_interval_select_shared_secret_thresholds_stacked_core(
        session,
        x,
        debug_prefix=None,
        thresholds=thresholds,
        outer_preproc=outer_preproc,
        helper_shift_mask=torch.stack([preproc.shift_mask.local_share for preproc in helper_preprocs], dim=-1),
        helper_table=torch.stack([preproc.ltz_table for preproc in helper_preprocs], dim=-2),
        b2a_mask_bit_z2=torch.stack([preproc.mask_bit_z2.local_share for preproc in final_b2a_preprocs], dim=-1),
        b2a_mask_bit_arith_local=torch.stack([preproc.mask_bit_arith.local_share for preproc in final_b2a_preprocs], dim=-1),
        output_ring_bits=output_ring_bits,
        name=name,
    )


def _select_piecewise_coefficients(
    session: RealMPCSession,
    deltas: list[RealSharedTensor],
    coeffs_asc_fp: torch.Tensor,
    *,
    coeff_frac_bits: int,
    ref: RealSharedTensor,
    name: str | None = None,
) -> list[RealSharedTensor]:
    stacked = RealSharedTensor(
        session,
        torch.stack([delta.local_share for delta in deltas], dim=-1),
        frac_bits=0,
        ring_bits=ref.ring_bits,
        name=name,
    )
    selected_stacked = _select_piecewise_coefficients_stacked(
        session,
        stacked,
        coeffs_asc_fp,
        coeff_frac_bits=coeff_frac_bits,
        ref=ref,
        name=name,
    )
    selected = [selected_stacked[..., degree_idx] for degree_idx in range(selected_stacked.shape[-1])]
    for degree_idx, coeff in enumerate(selected):
        if name is not None:
            coeff.name = f"{name}_{degree_idx}"
    return selected


def _select_piecewise_coefficients_stacked(
    session: RealMPCSession,
    masks_stacked: RealSharedTensor,
    coeffs_asc_fp: torch.Tensor,
    *,
    coeff_frac_bits: int,
    ref: RealSharedTensor,
    name: str | None = None,
) -> RealSharedTensor:
    coeffs = coeffs_asc_fp.to(device=ref.device, dtype=torch.int64)
    if coeffs.ndim == 1:
        coeffs = coeffs.view(-1, 1)
    if masks_stacked.shape[-1] != coeffs.shape[0]:
        raise ValueError("piecewise selection expects one coefficient row per interval mask")
    coeff_view = coeffs.view(*([1] * (masks_stacked.local_share.ndim - 1)), coeffs.shape[0], coeffs.shape[1])
    partial = session.wrap(masks_stacked.local_share.unsqueeze(-1) * coeff_view, ring_bits=ref.ring_bits)
    while partial.shape[-2] > 1:
        even = partial[..., 0::2, :]
        odd = partial[..., 1::2, :]
        pair_count = odd.shape[-2]
        reduced = session.wrap(even[..., :pair_count, :] + odd, ring_bits=ref.ring_bits)
        if even.shape[-2] > pair_count:
            reduced = torch.cat([reduced, even[..., pair_count:, :]], dim=-2)
        partial = reduced
    selected_local = partial.squeeze(-2)
    return RealSharedTensor(
        session,
        selected_local,
        frac_bits=int(coeff_frac_bits),
        ring_bits=ref.ring_bits,
        name=name,
    )


def _load_mul_triple_local(session: RealMPCSession, prefix: str, *, ring_bits: int, frac_bits: int = 0) -> dict[str, torch.Tensor]:
    cache_key = ("mul_triple_local", prefix, int(ring_bits), int(frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    triple = {
        key: session.share_from_cache(f"{prefix}/{key}", frac_bits=frac_bits, ring_bits=ring_bits, name=f"{prefix}_{key}").local_share
        for key in ("a", "b", "c")
    }
    session.object_cache[cache_key] = triple
    return triple


def _load_mul3_triple_local(session: RealMPCSession, prefix: str, *, ring_bits: int, frac_bits: int = 0) -> dict[str, torch.Tensor]:
    cache_key = ("mul3_triple_local", prefix, int(ring_bits), int(frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    triple = {
        key: session.share_from_cache(f"{prefix}/{key}", frac_bits=frac_bits, ring_bits=ring_bits, name=f"{prefix}_{key}").local_share
        for key in ("a", "b", "c", "ab", "ac", "bc", "abc")
    }
    session.object_cache[cache_key] = triple
    return triple


def _load_linquad_local(session: RealMPCSession, prefix: str, *, ring_bits: int, frac_bits: int = 0) -> dict[str, torch.Tensor]:
    cache_key = ("linquad_local", prefix, int(ring_bits), int(frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    payload = {
        key: session.share_from_cache(f"{prefix}/{key}", frac_bits=frac_bits, ring_bits=ring_bits, name=f"{prefix}_{key}").local_share
        for key in ("a", "b", "c", "ac", "bc", "c2", "bc2")
    }
    session.object_cache[cache_key] = payload
    return payload


def _load_dot_square_local(session: RealMPCSession, prefix: str, *, ring_bits: int, frac_bits: int = 0) -> dict[str, torch.Tensor]:
    cache_key = ("dot_square_local", prefix, int(ring_bits), int(frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    payload = {
        key: session.share_from_cache(f"{prefix}/{key}", frac_bits=frac_bits if key == "a" else 2 * frac_bits, ring_bits=ring_bits, name=f"{prefix}_{key}").local_share
        for key in ("a", "c")
    }
    session.object_cache[cache_key] = payload
    return payload


def _dot_square_last_dim_raw_same_round(
    session: RealMPCSession,
    x: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    payload = _load_dot_square_local(session, prefix, ring_bits=x.ring_bits, frac_bits=x.frac_bits)
    a = payload["a"]
    c = payload["c"]
    e_share = session.wrap(x.local_share - a, ring_bits=x.ring_bits)
    opened = session.open_batch(
        [RealSharedTensor(session, e_share, frac_bits=x.frac_bits, ring_bits=x.ring_bits)],
        label="beaver_dot_square",
    )
    e = wrap_signed(opened[0], x.ring_bits, device=x.device)
    share = c + 2 * (e * a).sum(dim=-1)  # type: ignore[operator]
    if session.rank == 0:
        share = share + (e * e).sum(dim=-1)
    return RealSharedTensor(
        session,
        session.wrap(share, ring_bits=x.ring_bits),
        frac_bits=2 * x.frac_bits,
        ring_bits=x.ring_bits,
        name=name,
    )


def _load_mul_vector_scalar_vector_local(
    session: RealMPCSession,
    prefix: str,
    *,
    ring_bits: int,
    vector_frac_bits: int,
    scalar_frac_bits: int,
    vector_right_frac_bits: int,
) -> dict[str, torch.Tensor]:
    cache_key = ("mul_vsv_local", prefix, int(ring_bits), int(vector_frac_bits), int(scalar_frac_bits), int(vector_right_frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    frac_by_key = {
        "a": int(vector_frac_bits),
        "b": int(scalar_frac_bits),
        "c": int(vector_right_frac_bits),
        "ab": int(vector_frac_bits + scalar_frac_bits),
        "ac": int(vector_frac_bits + vector_right_frac_bits),
        "bc": int(scalar_frac_bits + vector_right_frac_bits),
        "abc": int(vector_frac_bits + scalar_frac_bits + vector_right_frac_bits),
    }
    payload = {
        key: session.share_from_cache(f"{prefix}/{key}", frac_bits=frac_by_key[key], ring_bits=ring_bits, name=f"{prefix}_{key}").local_share
        for key in ("a", "b", "c", "ab", "ac", "bc", "abc")
    }
    session.object_cache[cache_key] = payload
    return payload


def _load_mul_vector_scalar_local(
    session: RealMPCSession,
    prefix: str,
    *,
    ring_bits: int,
    vector_frac_bits: int,
    scalar_frac_bits: int,
) -> dict[str, torch.Tensor]:
    cache_key = ("mul_vs_local", prefix, int(ring_bits), int(vector_frac_bits), int(scalar_frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    frac_by_key = {
        "a": int(vector_frac_bits),
        "b": int(scalar_frac_bits),
        "ab": int(vector_frac_bits + scalar_frac_bits),
    }
    payload = {
        key: session.share_from_cache(f"{prefix}/{key}", frac_bits=frac_by_key[key], ring_bits=ring_bits, name=f"{prefix}_{key}").local_share
        for key in ("a", "b", "ab")
    }
    session.object_cache[cache_key] = payload
    return payload


def _mul_vector_scalar_raw_same_round(
    session: RealMPCSession,
    vector_left: RealSharedTensor,
    scalar: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    if tuple(vector_left.shape[:-1]) != tuple(scalar.shape):
        raise ValueError("vector-scalar gadget expects a scalar for each vector")
    if vector_left.ring_bits != scalar.ring_bits:
        raise ValueError("vector-scalar gadget requires a common ring width")
    payload = _load_mul_vector_scalar_local(
        session,
        prefix,
        ring_bits=vector_left.ring_bits,
        vector_frac_bits=vector_left.frac_bits,
        scalar_frac_bits=scalar.frac_bits,
    )
    a = payload["a"]
    b = payload["b"]
    ab = payload["ab"]
    e_share = session.wrap(vector_left.local_share - a, ring_bits=vector_left.ring_bits)
    f_share = session.wrap(scalar.local_share - b, ring_bits=vector_left.ring_bits)
    opened = session.open_batch(
        [
            RealSharedTensor(session, e_share, frac_bits=vector_left.frac_bits, ring_bits=vector_left.ring_bits),
            RealSharedTensor(session, f_share, frac_bits=scalar.frac_bits, ring_bits=vector_left.ring_bits),
        ],
        label="beaver_mul_broadcast_vs",
    )
    e = wrap_signed(opened[0], vector_left.ring_bits, device=vector_left.device)
    f = wrap_signed(opened[1], vector_left.ring_bits, device=vector_left.device)
    f_view = f.unsqueeze(-1)
    b_view = b.unsqueeze(-1)
    share = ab + e * b_view + f_view * a
    if session.rank == 0:
        share = share + e * f_view
    return RealSharedTensor(
        session,
        session.wrap(share, ring_bits=vector_left.ring_bits),
        frac_bits=vector_left.frac_bits + scalar.frac_bits,
        ring_bits=vector_left.ring_bits,
        name=name,
    )


def _mul_vector_scalar_vector_raw_same_round(
    session: RealMPCSession,
    vector_left: RealSharedTensor,
    scalar: RealSharedTensor,
    vector_right: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    if tuple(vector_left.shape) != tuple(vector_right.shape) or tuple(vector_left.shape[:-1]) != tuple(scalar.shape):
        raise ValueError("vector-scalar-vector gadget expects matching broadcast shapes")
    if len({vector_left.ring_bits, scalar.ring_bits, vector_right.ring_bits}) != 1:
        raise ValueError("vector-scalar-vector gadget requires a common ring width")
    payload = _load_mul_vector_scalar_vector_local(
        session,
        prefix,
        ring_bits=vector_left.ring_bits,
        vector_frac_bits=vector_left.frac_bits,
        scalar_frac_bits=scalar.frac_bits,
        vector_right_frac_bits=vector_right.frac_bits,
    )
    a = payload["a"]
    b = payload["b"]
    c = payload["c"]
    ab = payload["ab"]
    ac = payload["ac"]
    bc = payload["bc"]
    abc = payload["abc"]
    e_share = session.wrap(vector_left.local_share - a, ring_bits=vector_left.ring_bits)
    f_share = session.wrap(scalar.local_share - b, ring_bits=vector_left.ring_bits)
    g_share = session.wrap(vector_right.local_share - c, ring_bits=vector_left.ring_bits)
    opened = session.open_batch(
        [
            RealSharedTensor(session, e_share, frac_bits=vector_left.frac_bits, ring_bits=vector_left.ring_bits),
            RealSharedTensor(session, f_share, frac_bits=scalar.frac_bits, ring_bits=vector_left.ring_bits),
            RealSharedTensor(session, g_share, frac_bits=vector_right.frac_bits, ring_bits=vector_left.ring_bits),
        ],
        label="beaver_mul_broadcast_vsv",
    )
    e = wrap_signed(opened[0], vector_left.ring_bits, device=vector_left.device)
    f = wrap_signed(opened[1], vector_left.ring_bits, device=vector_left.device)
    g = wrap_signed(opened[2], vector_left.ring_bits, device=vector_left.device)
    f_view = f.unsqueeze(-1)
    b_view = b.unsqueeze(-1)
    share = (
        abc
        + e * bc
        + f_view * ac
        + g * ab
        + (e * f_view) * c
        + (e * g) * b_view
        + (f_view * g) * a
    )
    if session.rank == 0:
        share = share + e * f_view * g
    return RealSharedTensor(
        session,
        session.wrap(share, ring_bits=vector_left.ring_bits),
        frac_bits=vector_left.frac_bits + scalar.frac_bits + vector_right.frac_bits,
        ring_bits=vector_left.ring_bits,
        name=name,
    )


def _mul_linquad_raw_same_round(
    session: RealMPCSession,
    lin_coeff: RealSharedTensor,
    quad_coeff: RealSharedTensor,
    x: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    out_frac_bits = lin_coeff.frac_bits + x.frac_bits
    if out_frac_bits != quad_coeff.frac_bits + 2 * x.frac_bits:
        raise ValueError("linquad gadget expects matching output frac bits")
    payload = _load_linquad_local(session, prefix, ring_bits=x.ring_bits)
    e_share = session.wrap(lin_coeff.local_share - payload["a"], ring_bits=x.ring_bits)
    f_share = session.wrap(quad_coeff.local_share - payload["b"], ring_bits=x.ring_bits)
    g_share = session.wrap(x.local_share - payload["c"], ring_bits=x.ring_bits)
    opened = session.open_batch(
        [
            RealSharedTensor(session, e_share, frac_bits=lin_coeff.frac_bits, ring_bits=x.ring_bits),
            RealSharedTensor(session, f_share, frac_bits=quad_coeff.frac_bits, ring_bits=x.ring_bits),
            RealSharedTensor(session, g_share, frac_bits=x.frac_bits, ring_bits=x.ring_bits),
        ],
        label="beaver_linquad",
    )
    e, f, g = [wrap_signed(piece, x.ring_bits, device=x.device) for piece in opened]
    a = payload["a"]
    b = payload["b"]
    c = payload["c"]
    ac = payload["ac"]
    bc = payload["bc"]
    c2 = payload["c2"]
    bc2 = payload["bc2"]
    share = ac + bc2 + e * c + f * c2 + g * (a + 2 * bc) + 2 * f * g * c + (g * g) * b
    if session.rank == 0:
        share = share + e * g + f * g * g
    return RealSharedTensor(
        session,
        session.wrap(share, ring_bits=x.ring_bits),
        frac_bits=out_frac_bits,
        ring_bits=x.ring_bits,
        name=name,
    )


def _coerce_shared_operand(
    session: RealMPCSession,
    operand: RealSharedTensor | torch.Tensor,
    *,
    frac_bits: int,
    ring_bits: int,
    name: str | None = None,
) -> RealSharedTensor:
    if isinstance(operand, RealSharedTensor):
        if operand.ring_bits != ring_bits:
            raise ValueError("shared operand ring width mismatch")
        if operand.frac_bits != frac_bits:
            raise ValueError("shared operand fractional precision mismatch")
        return operand if name is None else RealSharedTensor(session, operand.local_share, frac_bits, ring_bits, name)
    tensor = operand.to(session.device)
    if tensor.dtype.is_floating_point:
        return session.public(tensor, frac_bits=frac_bits, ring_bits=ring_bits, name=name)
    return session.public_encoded(tensor.to(torch.int64), frac_bits=frac_bits, ring_bits=ring_bits, name=name)


def _gelu_polynomial_degree(gelu_config: dict) -> int:
    raw = gelu_config.get("poly_degree")
    if raw is not None:
        return int(raw)
    coeffs = [tuple(int(value) for value in seg.get("coefficients_q12", ())) for seg in gelu_config["segments"]]
    if all(len(row) >= 3 and row[0] == 0 for row in coeffs):
        return 1
    return 2


def pi_gelu_selected_q5_k6(
    session: RealMPCSession,
    x: RealSharedTensor,
    *,
    gelu_config: dict,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    with _session_timed(session, "protocol/gelu/total"):
        q = pi_truncate_mode_aware(
            session,
            x,
            prefix=f"{prefix}/trunc",
            trunc_bits=int(gelu_config["trunc_bits"]),
            digit_bits=int(gelu_config["trunc_digit_bits_direct"]),
            out_frac_bits=int(gelu_config["quantized_frac_bits"]),
            small_ltz_use_b2a=False,
            name=f"{name}_trunc" if name else None,
        )
        q_code = _reinterpret_shared_frac_bits(q, frac_bits=0, name=f"{name}_q_code" if name else None)
        q_cmp = q_code.downcast(int(gelu_config["compare_ring_bits"]), name=f"{name}_q_cmp" if name else None)

        with _session_timed(session, "protocol/gelu/intervals"):
            interval_assets = _load_interval_select_assets(
                session,
                prefix,
                breakpoints=gelu_config["breakpoints_code"],
                input_ring_bits=q_cmp.ring_bits,
                compare_digit_bits=int(gelu_config["compare_digit_bits"]),
                output_ring_bits=x.ring_bits,
            )
            masks_stacked = _pi_interval_select_shared_secret_thresholds_stacked_core(
                session,
                q_cmp,
                debug_prefix=str(prefix),
                thresholds=interval_assets.thresholds,
                outer_preproc=interval_assets.outer_preproc,
                helper_shift_mask=interval_assets.helper_shift_mask,
                helper_table=interval_assets.helper_table,
                b2a_mask_bit_z2=interval_assets.b2a_mask_bit_z2,
                b2a_mask_bit_arith_local=interval_assets.b2a_mask_bit_arith_local,
                output_ring_bits=x.ring_bits,
                name=f"{name}_intervals" if name else None,
            )

        with _session_timed(session, "protocol/gelu/coeff_select"):
            center_codes = tuple(int(seg["center_code"]) for seg in gelu_config["segments"])
            coeff_values = tuple(tuple(int(value) for value in seg["coefficients_q12"]) for seg in gelu_config["segments"])
            centers_code = _cached_int64_tensor(session, ("gelu_centers_code", center_codes), center_codes)
            coeffs_q12 = _cached_int64_tensor(session, ("gelu_coeffs_q12", coeff_values), coeff_values)
            centers = _select_piecewise_coefficients_stacked(
                session,
                masks_stacked,
                centers_code.view(-1, 1),
                coeff_frac_bits=0,
                ref=q_code,
                name=f"{name}_center" if name else None,
            ).squeeze(-1)
            coeffs_selected = _select_piecewise_coefficients_stacked(
                session,
                masks_stacked,
                coeffs_q12,
                coeff_frac_bits=x.frac_bits,
                ref=x,
                name=f"{name}_coeff" if name else None,
            )
            coeff_q2, coeff_q1, coeff_q0 = [coeffs_selected[..., idx] for idx in range(coeffs_selected.shape[-1])]
            centered = q_code - centers

        with _session_timed(session, "protocol/gelu/poly"):
            pair_preproc = _load_mul_triple_local(session, f"{prefix}/mul_pair", ring_bits=x.ring_bits)
            pair_a = pair_preproc["a"]
            pair_b = pair_preproc["b"]
            pair_c = pair_preproc["c"]
            if _gelu_polynomial_degree(gelu_config) <= 1:
                e_share = session.wrap(coeff_q1.local_share - pair_a, ring_bits=x.ring_bits)
                f_share = session.wrap(centered.local_share - pair_b, ring_bits=x.ring_bits)
                opened = session.open_batch(
                    [
                        RealSharedTensor(session, e_share, frac_bits=coeff_q1.frac_bits, ring_bits=x.ring_bits),
                        RealSharedTensor(session, f_share, frac_bits=centered.frac_bits, ring_bits=x.ring_bits),
                    ],
                    label="beaver_mul_affine",
                )
                e, f = [wrap_signed(piece, x.ring_bits, device=x.device) for piece in opened]
                lin_share = pair_c + e * pair_b + f * pair_a
                if session.rank == 0:
                    lin_share = lin_share + e * f
                out = RealSharedTensor(
                    session,
                    session.wrap(coeff_q0.local_share + lin_share, ring_bits=x.ring_bits),
                    frac_bits=x.frac_bits,
                    ring_bits=x.ring_bits,
                )
                if name is not None:
                    out.name = name
                return out

            triple_preproc = _load_mul3_triple_local(session, f"{prefix}/mul3_triple", ring_bits=x.ring_bits)
            triple_a = triple_preproc["a"]
            triple_b = triple_preproc["b"]
            triple_c = triple_preproc["c"]
            tab = triple_preproc["ab"]
            tac = triple_preproc["ac"]
            tbc = triple_preproc["bc"]
            tabc = triple_preproc["abc"]
            e_share = session.wrap(coeff_q1.local_share - pair_a, ring_bits=x.ring_bits)
            f_share = session.wrap(centered.local_share - pair_b, ring_bits=x.ring_bits)
            g1_share = session.wrap(coeff_q2.local_share - triple_a, ring_bits=x.ring_bits)
            g2_share = session.wrap(centered.local_share - triple_b, ring_bits=x.ring_bits)
            g3_share = session.wrap(centered.local_share - triple_c, ring_bits=x.ring_bits)
            opened = session.open_batch(
                [
                    RealSharedTensor(session, e_share, frac_bits=coeff_q1.frac_bits, ring_bits=x.ring_bits),
                    RealSharedTensor(session, f_share, frac_bits=centered.frac_bits, ring_bits=x.ring_bits),
                    RealSharedTensor(session, g1_share, frac_bits=coeff_q2.frac_bits, ring_bits=x.ring_bits),
                    RealSharedTensor(session, g2_share, frac_bits=centered.frac_bits, ring_bits=x.ring_bits),
                    RealSharedTensor(session, g3_share, frac_bits=centered.frac_bits, ring_bits=x.ring_bits),
                ],
                label="beaver_mul_mixed",
            )
            e, f, g1, g2, g3 = [wrap_signed(piece, x.ring_bits, device=x.device) for piece in opened]

            lin_share = pair_c + e * pair_b + f * pair_a
            if session.rank == 0:
                lin_share = lin_share + e * f

            quad_share = tabc + g1 * tbc + g2 * tac + g3 * tab + (g1 * g2) * triple_c + (g1 * g3) * triple_b + (g2 * g3) * triple_a
            if session.rank == 0:
                quad_share = quad_share + (g1 * g2 * g3)

            out = RealSharedTensor(
                session,
                session.wrap(coeff_q0.local_share + lin_share + quad_share, ring_bits=x.ring_bits),
                frac_bits=x.frac_bits,
                ring_bits=x.ring_bits,
            )
        if name is not None:
            out.name = name
        return out


def load_selected_layernorm_config(path: Path) -> dict:
    return json.loads(Path(path).read_text())["0.001"]


def _load_layernorm_structured_assets(
    session: RealMPCSession,
    prefix: str,
    *,
    layernorm_config: dict,
    runtime_mode: str,
    output_ring_bits: int,
) -> StructuredLayerNormAssets:
    metadata = layernorm_structured_metadata(layernorm_config)
    cache_key = ("layernorm_structured_assets", prefix, runtime_mode, int(output_ring_bits), metadata)
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    if runtime_mode != "normalized_two_stage":
        raise ValueError(f"unsupported structured LayerNorm runtime mode: {runtime_mode}")
    assets = StructuredLayerNormAssets(
        metadata=metadata,
        exponent_assets=_load_interval_select_assets(
            session,
            f"{prefix}/structured_exp",
            breakpoints=metadata.exponent_thresholds,
            input_ring_bits=metadata.exponent_compare_ring_bits,
            compare_digit_bits=metadata.exponent_compare_digit_bits,
            output_ring_bits=int(output_ring_bits),
        ),
        exponent_scale_coeffs=_cached_int64_tensor(
            session,
            ("layernorm_structured_scale_coeffs", metadata.exponent_scale_coeffs),
            metadata.exponent_scale_coeffs,
        ),
        coeff_table_q12=_cached_int64_tensor(
            session,
            ("layernorm_structured_coeff_table_q12", metadata.coeff_table_q12),
            metadata.coeff_table_q12,
        ),
    )
    assets.norm_assets = _load_interval_select_assets(
        session,
        f"{prefix}/structured_norm",
        breakpoints=metadata.norm_thresholds,
        input_ring_bits=metadata.norm_compare_ring_bits,
        compare_digit_bits=metadata.norm_compare_digit_bits,
        output_ring_bits=int(output_ring_bits),
    )
    session.object_cache[cache_key] = assets
    return assets


def _select_structured_layernorm_coefficients(
    session: RealMPCSession,
    exponent_masks: RealSharedTensor,
    norm_masks: RealSharedTensor,
    coeff_table_q12: torch.Tensor,
    *,
    coeff_frac_bits: int,
    ref: RealSharedTensor,
    mul_preproc_key: str,
    name: str | None = None,
) -> RealSharedTensor:
    coeffs = coeff_table_q12.to(device=ref.device, dtype=torch.int64)
    if coeffs.ndim != 2:
        raise ValueError("structured LayerNorm coefficient table must be two-dimensional")
    if exponent_masks.shape[-1] != coeffs.shape[0] or norm_masks.shape[-1] != coeffs.shape[1]:
        raise ValueError("structured LayerNorm coefficient selection expects matching mask dimensions")
    coeff_view = coeffs.view(*([1] * (exponent_masks.local_share.ndim - 1)), coeffs.shape[0], coeffs.shape[1])
    row_terms = session.wrap(exponent_masks.local_share.unsqueeze(-1) * coeff_view, ring_bits=ref.ring_bits)
    while row_terms.shape[-2] > 1:
        even = row_terms[..., 0::2, :]
        odd = row_terms[..., 1::2, :]
        pair_count = odd.shape[-2]
        reduced = session.wrap(even[..., :pair_count, :] + odd, ring_bits=ref.ring_bits)
        if even.shape[-2] > pair_count:
            reduced = torch.cat([reduced, even[..., pair_count:, :]], dim=-2)
        row_terms = reduced
    selected_row = RealSharedTensor(
        session,
        row_terms.squeeze(-2),
        frac_bits=int(coeff_frac_bits),
        ring_bits=ref.ring_bits,
    )
    weighted = session.mul_raw_from_preproc(
        selected_row,
        norm_masks,
        preproc_key=mul_preproc_key,
        name=f"{name}_weighted" if name else None,
    )
    partial = weighted.local_share
    while partial.shape[-1] > 1:
        even = partial[..., 0::2]
        odd = partial[..., 1::2]
        pair_count = odd.shape[-1]
        reduced = session.wrap(even[..., :pair_count] + odd, ring_bits=ref.ring_bits)
        if even.shape[-1] > pair_count:
            reduced = torch.cat([reduced, even[..., pair_count:]], dim=-1)
        partial = reduced
    return RealSharedTensor(
        session,
        partial.squeeze(-1),
        frac_bits=int(coeff_frac_bits),
        ring_bits=ref.ring_bits,
        name=name,
    )


def _pi_layernorm_invstd_folded_structured_degree0_normalized(
    session: RealMPCSession,
    q_code: RealSharedTensor,
    q_cmp: RealSharedTensor,
    *,
    layernorm_config: dict,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    assets = _load_layernorm_structured_assets(
        session,
        prefix,
        layernorm_config=layernorm_config,
        runtime_mode="normalized_two_stage",
        output_ring_bits=q_code.ring_bits,
    )
    with _session_timed(session, "protocol/layernorm_invstd/exp_intervals"):
        exponent_masks = _pi_interval_select_shared_secret_thresholds_stacked_core(
            session,
            q_cmp,
            debug_prefix=str(prefix),
            thresholds=assets.exponent_assets.thresholds,
            outer_preproc=assets.exponent_assets.outer_preproc,
            helper_shift_mask=assets.exponent_assets.helper_shift_mask,
            helper_table=assets.exponent_assets.helper_table,
            b2a_mask_bit_z2=assets.exponent_assets.b2a_mask_bit_z2,
            b2a_mask_bit_arith_local=assets.exponent_assets.b2a_mask_bit_arith_local,
            output_ring_bits=q_code.ring_bits,
            name=f"{name}_exp_intervals" if name else None,
        )
    with _session_timed(session, "protocol/layernorm_invstd/normalize"):
        exponent_scale = _select_piecewise_coefficients_stacked(
            session,
            exponent_masks,
            assets.exponent_scale_coeffs.view(-1, 1),
            coeff_frac_bits=assets.metadata.exponent_scale_frac_bits,
            ref=q_code,
            name=f"{name}_exp_scale" if name else None,
        ).squeeze(-1)
        normalized_raw = session.mul_raw_from_preproc(
            q_code,
            exponent_scale,
            preproc_key=f"{prefix}/structured_norm_mul",
            name=f"{name}_normalized_raw" if name else None,
        )
        normalized_code = pi_truncate_mode_aware(
            session,
            normalized_raw,
            prefix=f"{prefix}/structured_norm_trunc",
            trunc_bits=assets.metadata.exponent_scale_frac_bits,
            digit_bits=assets.metadata.normalize_trunc_digit_bits,
            out_frac_bits=0,
            small_ltz_use_b2a=False,
            mode_override=_layernorm_structured_norm_trunc_mode(session),
            name=f"{name}_normalized_code" if name else None,
        )
        normalized_cmp = normalized_code.downcast(
            assets.metadata.norm_compare_ring_bits,
            name=f"{name}_normalized_cmp" if name else None,
        )
    with _session_timed(session, "protocol/layernorm_invstd/norm_intervals"):
        norm_masks = _pi_interval_select_shared_secret_thresholds_stacked_core(
            session,
            normalized_cmp,
            debug_prefix=str(prefix),
            thresholds=assets.norm_assets.thresholds,
            outer_preproc=assets.norm_assets.outer_preproc,
            helper_shift_mask=assets.norm_assets.helper_shift_mask,
            helper_table=assets.norm_assets.helper_table,
            b2a_mask_bit_z2=assets.norm_assets.b2a_mask_bit_z2,
            b2a_mask_bit_arith_local=assets.norm_assets.b2a_mask_bit_arith_local,
            output_ring_bits=q_code.ring_bits,
            name=f"{name}_norm_intervals" if name else None,
        )
    with _session_timed(session, "protocol/layernorm_invstd/coeff_select"):
        out = _select_structured_layernorm_coefficients(
            session,
            exponent_masks,
            norm_masks,
            assets.coeff_table_q12,
            coeff_frac_bits=session.frac_bits,
            ref=q_code,
            mul_preproc_key=f"{prefix}/structured_coeff_select_mul",
            name=f"{name}_coeff" if name else None,
        )
    _maybe_dump_layernorm_debug(
        session,
        prefix=str(prefix),
        payload={
            "structured_exponent_masks_local": exponent_masks.local_share,
            "structured_exponent_scale_local": exponent_scale.local_share,
            "structured_normalized_code_local": normalized_code.local_share,
            "structured_norm_masks_local": norm_masks.local_share,
            "structured_invstd_local": out.local_share,
        },
    )
    return out


def _pi_layernorm_invstd_folded_structured(
    session: RealMPCSession,
    folded_input: RealSharedTensor,
    *,
    layernorm_config: dict,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    if int(folded_input.frac_bits) != int(layernorm_config["rsqrt_input_frac_bits"]):
        raise ValueError("LayerNorm folded rsqrt input precision does not match the selected config")
    with _session_timed(session, "protocol/layernorm_invstd/total"):
        with _session_timed(session, "protocol/layernorm_invstd/quant"):
            q = pi_truncate_mode_aware(
                session,
                folded_input,
                prefix=f"{prefix}/rsqrt_trunc",
                trunc_bits=int(layernorm_config["trunc_bits"]),
                digit_bits=int(layernorm_config["trunc_digit_bits"]),
                out_frac_bits=int(layernorm_config["quantized_frac_bits"]),
                small_ltz_use_b2a=False,
                name=f"{name}_quant" if name else None,
            )
            q_code = _reinterpret_shared_frac_bits(q, frac_bits=0, name=f"{name}_q_code" if name else None)
            q_cmp = q_code.downcast(int(layernorm_config["compare_ring_bits"]), name=f"{name}_q_cmp" if name else None)
            if layernorm_structured_runtime_enabled(
                layernorm_config,
                override=os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME"),
            ):
                runtime_mode = layernorm_structured_runtime_mode(
                    override=os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME_MODE"),
                )
                if runtime_mode == "normalized_two_stage":
                    out = _pi_layernorm_invstd_folded_structured_degree0_normalized(
                        session,
                        q_code,
                        q_cmp,
                        layernorm_config=layernorm_config,
                        prefix=prefix,
                        name=name,
                    )
                else:  # pragma: no cover
                    raise ValueError(f"unsupported structured LayerNorm runtime mode: {runtime_mode}")
                if name is not None:
                    out.name = name
                return out

        with _session_timed(session, "protocol/layernorm_invstd/intervals"):
            interval_assets = _load_interval_select_assets(
                session,
                prefix,
                breakpoints=layernorm_config["breakpoints_code"],
                input_ring_bits=q_cmp.ring_bits,
                compare_digit_bits=int(layernorm_config["compare_digit_bits"]),
                output_ring_bits=folded_input.ring_bits,
            )
            masks_stacked = _pi_interval_select_shared_secret_thresholds_stacked_core(
                session,
                q_cmp,
                debug_prefix=str(prefix),
                thresholds=interval_assets.thresholds,
                outer_preproc=interval_assets.outer_preproc,
                helper_shift_mask=interval_assets.helper_shift_mask,
                helper_table=interval_assets.helper_table,
                b2a_mask_bit_z2=interval_assets.b2a_mask_bit_z2,
                b2a_mask_bit_arith_local=interval_assets.b2a_mask_bit_arith_local,
                output_ring_bits=folded_input.ring_bits,
                name=f"{name}_intervals" if name else None,
            )

        with _session_timed(session, "protocol/layernorm_invstd/coeff_select"):
            center_codes = tuple(int(seg["center_code"]) for seg in layernorm_config["segments"])
            coeff_values = tuple(tuple(int(value) for value in seg["coefficients_q12"]) for seg in layernorm_config["segments"])
            centers_code = _cached_int64_tensor(session, ("layernorm_centers_code", center_codes), center_codes)
            coeffs_q12 = _cached_int64_tensor(session, ("layernorm_coeffs_q12", coeff_values), coeff_values)
            if coeffs_q12.ndim == 1:
                coeffs_q12 = coeffs_q12.view(-1, 1)
            degree = coeffs_q12.shape[1] - 1
            centers = None
            if degree >= 1:
                centers = _select_piecewise_coefficients_stacked(
                    session,
                    masks_stacked,
                    centers_code.view(-1, 1),
                    coeff_frac_bits=0,
                    ref=q_code,
                    name=f"{name}_center" if name else None,
                ).squeeze(-1)
            selected_coeffs = _select_piecewise_coefficients_stacked(
                session,
                masks_stacked,
                coeffs_q12,
                coeff_frac_bits=folded_input.session.frac_bits,
                ref=q_code,
                name=f"{name}_coeff" if name else None,
            )

        with _session_timed(session, "protocol/layernorm_invstd/poly"):
            lin_term = None
            quad_term = None
            centered_code = None
            if degree == 0:
                out = selected_coeffs.squeeze(-1)
            elif degree == 1:
                if centers is None:
                    raise ValueError("degree-1 selected LayerNorm rsqrt requires interval centers")
                centered_code = q_code - centers
                out = selected_coeffs[..., 0] + session.mul_raw_from_preproc(
                    selected_coeffs[..., 1],
                    centered_code,
                    preproc_key=f"{prefix}/lin_pair",
                    name=f"{name}_lin" if name else None,
                )
            elif degree == 2:
                if centers is None:
                    raise ValueError("degree-2 selected LayerNorm rsqrt requires interval centers")
                centered_code = q_code - centers
                lin_term = session.mul_raw_from_preproc(
                    selected_coeffs[..., 1],
                    centered_code,
                    preproc_key=f"{prefix}/lin_pair",
                    name=f"{name}_lin" if name else None,
                )
                quad_term = session.mul3_raw_from_preproc(
                    selected_coeffs[..., 2],
                    centered_code,
                    centered_code,
                    preproc_key=f"{prefix}/quad_triple",
                    name=f"{name}_quad" if name else None,
                )
                out = selected_coeffs[..., 0] + lin_term + quad_term
            else:
                raise ValueError("selected LayerNorm rsqrt config uses an unsupported polynomial degree")
        _maybe_dump_layernorm_debug(
            session,
            prefix=str(prefix),
            payload={
                "q_code_local": q_code.local_share,
                "masks_stacked_local": masks_stacked.local_share,
                "selected_coeffs_local": selected_coeffs.local_share,
                "centers_local": None if centers is None else centers.local_share,
                "centered_code_local": None if centered_code is None else centered_code.local_share,
                "lin_term_local": None if lin_term is None else lin_term.local_share,
                "quad_term_local": None if quad_term is None else quad_term.local_share,
                "invstd_local": out.local_share,
            },
        )
    if name is not None:
        out.name = name
    return out


def pi_layer_norm_selected(
    session: RealMPCSession,
    x: RealSharedTensor,
    gamma: RealSharedTensor | torch.Tensor | None,
    beta: RealSharedTensor | torch.Tensor | None,
    *,
    layernorm_config: dict,
    prefix: str,
    eps: float,
    name: str | None = None,
    defer_final_trunc: bool = False,
    center: bool = True,
    fold_affine: bool = False,
) -> RealSharedTensor:
    if x.shape[-1] != int(layernorm_config["hidden_dim"]):
        raise ValueError("selected LayerNorm config only supports the expected hidden dimension")
    if abs(float(eps) - float(layernorm_config["eps"])) > 1e-12:
        raise ValueError("selected LayerNorm config expects the GPT-2 epsilon used during search")
    if fold_affine:
        gamma_s = None
        beta_s = None
    else:
        if gamma is None or beta is None:
            raise ValueError("LayerNorm affine parameters are required unless fold_affine=True")
        gamma_s = _coerce_shared_operand(session, gamma, frac_bits=x.frac_bits, ring_bits=x.ring_bits, name=f"{name}_gamma" if name else None)
        beta_s = _coerce_shared_operand(session, beta, frac_bits=x.frac_bits, ring_bits=x.ring_bits, name=f"{name}_beta" if name else None)

    if center:
        with _session_timed(session, "protocol/layernorm/mean"):
            total = x.sum(dim=-1, keepdim=True)
            inv_h_enc = int(round(float(1 << int(layernorm_config["mean_inv_frac_bits"])) / float(int(layernorm_config["hidden_dim"]))))
            mean_raw = _mul_public_encoded(
                total,
                inv_h_enc,
                constant_frac_bits=int(layernorm_config["mean_inv_frac_bits"]),
                out_frac_bits=total.frac_bits + int(layernorm_config["mean_inv_frac_bits"]),
                name=f"{name}_mean_raw" if name else None,
            )
            mean = pi_truncate_mode_aware(
                session,
                mean_raw,
                prefix=f"{prefix}/mean_trunc",
                trunc_bits=int(layernorm_config["mean_inv_frac_bits"]),
                digit_bits=int(layernorm_config["mean_trunc_digit_bits"]),
                out_frac_bits=x.frac_bits,
                small_ltz_use_b2a=False,
                name=f"{name}_mean" if name else None,
            )
            centered = x - mean
    else:
        centered = x

    with _session_timed(session, "protocol/layernorm/dot_square"):
        sum_sq = _dot_square_last_dim_raw_same_round(session, centered, prefix=f"{prefix}/dot_square", name=f"{name}_sum_sq" if name else None)
    with _session_timed(session, "protocol/layernorm/invstd"):
        eps_h_enc = int(round((float(eps) * int(layernorm_config["hidden_dim"])) * float(1 << int(layernorm_config["rsqrt_input_frac_bits"])) ))
        rsqrt_in = sum_sq + _public_encoded_like(
            session,
            torch.full(sum_sq.shape, eps_h_enc, dtype=torch.int64, device=x.device),
            frac_bits=int(layernorm_config["rsqrt_input_frac_bits"]),
            ref=sum_sq,
            name=f"{name}_eps_h" if name else None,
        )
        inv_std = _pi_layernorm_invstd_folded_structured(
            session,
            rsqrt_in,
            layernorm_config=layernorm_config,
            prefix=prefix,
            name=f"{name}_inv_std" if name else None,
        )
    with _session_timed(session, "protocol/layernorm/final"):
        if fold_affine:
            beta_b = None
            final_trunc_bits = x.frac_bits
            final_raw_frac_bits = 2 * x.frac_bits
            out_raw = _mul_vector_scalar_raw_same_round(
                session,
                centered,
                inv_std,
                prefix=f"{prefix}/final_mul_vs",
                name=f"{name}_norm_raw" if name else None,
            )
        else:
            gamma_b = _broadcast_shared_to_shape(gamma_s, tuple(x.shape), name=f"{name}_gamma_b" if name else None)
            beta_b = _broadcast_shared_to_shape(beta_s, tuple(x.shape), name=f"{name}_beta_b" if name else None)
            final_trunc_bits = 2 * x.frac_bits
            final_raw_frac_bits = 3 * x.frac_bits
            out_raw = _mul_vector_scalar_vector_raw_same_round(
                session,
                centered,
                inv_std,
                gamma_b,
                prefix=f"{prefix}/final_mul_vsv",
                name=f"{name}_norm_raw" if name else None,
            )
        if defer_final_trunc:
            if fold_affine:
                normalized = out_raw
            else:
                beta_scaled = RealSharedTensor(
                    session,
                    session.wrap(torch.bitwise_left_shift(beta_b.local_share, 2 * x.frac_bits), ring_bits=x.ring_bits),
                    frac_bits=out_raw.frac_bits,
                    ring_bits=x.ring_bits,
                    name=f"{name}_beta_scaled" if name else None,
                )
                normalized = out_raw + beta_scaled
            _maybe_dump_layernorm_debug(
                session,
                prefix=str(prefix),
                payload={
                    "centered_local": centered.local_share,
                    "out_raw_local": out_raw.local_share,
                    "normalized_local": normalized.local_share,
                    "beta_b_local": None if beta_b is None else beta_b.local_share,
                },
            )
            if name is not None:
                normalized.name = name
            return normalized
        final_trunc_override = os.environ.get("ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE", "").strip().lower()
        if final_trunc_override == "probabilistic":
            prob_preproc = load_prob_trunc_preproc(
                session,
                f"{prefix}/final_trunc/prob",
                shape=tuple(out_raw.shape),
                ring_bits=out_raw.ring_bits,
                trunc_bits=final_trunc_bits,
                frac_bits=out_raw.frac_bits,
                out_frac_bits=x.frac_bits,
            )
            normalized = pi_prob_truncate(
                session,
                out_raw,
                preproc=prob_preproc,
                name=f"{name}_normalized" if name else None,
            )
        else:
            normalized = pi_truncate_mode_aware(
                session,
                out_raw,
                prefix=f"{prefix}/final_trunc",
                trunc_bits=final_trunc_bits,
                digit_bits=int(layernorm_config["final_trunc_digit_bits"]),
                out_frac_bits=x.frac_bits,
                small_ltz_use_b2a=False,
                name=f"{name}_normalized" if name else None,
            )
    _maybe_dump_layernorm_debug(
        session,
        prefix=str(prefix),
        payload={
            "centered_local": centered.local_share,
            "out_raw_local": out_raw.local_share,
            "normalized_local": normalized.local_share,
            "beta_b_local": None if beta_b is None else beta_b.local_share,
        },
    )
    if normalized.frac_bits != final_raw_frac_bits - final_trunc_bits:
        raise ValueError("unexpected selected LayerNorm output precision")
    out = normalized if fold_affine else normalized + beta_b
    if name is not None:
        out.name = name
    return out


def pi_rms_norm_selected(
    session: RealMPCSession,
    x: RealSharedTensor,
    gamma: RealSharedTensor | torch.Tensor | None,
    beta: RealSharedTensor | torch.Tensor | None = None,
    *,
    rmsnorm_config: dict,
    prefix: str,
    eps: float,
    name: str | None = None,
    defer_final_trunc: bool = False,
    fold_affine: bool = False,
) -> RealSharedTensor:
    beta_arg = beta
    if beta_arg is None and not fold_affine:
        beta_arg = torch.zeros((int(rmsnorm_config["hidden_dim"]),), dtype=torch.int64, device=x.device)
    return pi_layer_norm_selected(
        session,
        x,
        gamma,
        beta_arg,
        layernorm_config=rmsnorm_config,
        prefix=prefix,
        eps=eps,
        name=name,
        defer_final_trunc=defer_final_trunc,
        center=False,
        fold_affine=fold_affine,
    )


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


def _add_same_ring_truncation_modes(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
) -> None:
    exact_digit_bits = exact_trunc_digit_bits(trunc_bits, digit_bits)
    dealer.add_ltrand_preproc(
        prefix,
        shape,
        input_ring_bits=ring_bits,
        trunc_bits=int(trunc_bits),
        digit_bits=exact_digit_bits,
        output_ring_bits=ring_bits,
        small_ltz_use_b2a=True,
    )
    dealer.add_prob_trunc_preproc(
        f"{prefix}/prob",
        shape,
        ring_bits=ring_bits,
        trunc_bits=int(trunc_bits),
    )


def _warm_same_ring_truncation_modes(
    session: RealMPCSession,
    prefix: str,
    *,
    shape: tuple[int, ...],
    ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
    frac_bits: int,
    out_frac_bits: int,
    mode_override: str | None = None,
) -> None:
    mode = session.truncation_mode if mode_override is None else str(mode_override)
    if mode == "exact":
        load_ltrand_preproc(
            session,
            prefix,
            input_ring_bits=ring_bits,
            trunc_bits=int(trunc_bits),
            digit_bits=exact_trunc_digit_bits(trunc_bits, digit_bits),
            output_ring_bits=ring_bits,
            frac_bits=int(frac_bits),
            out_frac_bits=int(out_frac_bits),
            small_ltz_use_b2a=True,
        )
    elif mode == "probabilistic":
        load_prob_trunc_preproc(
            session,
            f"{prefix}/prob",
            shape=shape,
            ring_bits=ring_bits,
            trunc_bits=int(trunc_bits),
            frac_bits=int(frac_bits),
            out_frac_bits=int(out_frac_bits),
        )


def preload_selected_gelu_q5_k6(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    gelu_config: dict,
    prefix: str,
    ring_bits: int = 52,
    frac_bits: int = 12,
) -> None:
    _add_same_ring_truncation_modes(
        dealer,
        f"{prefix}/trunc",
        shape,
        trunc_bits=int(gelu_config["trunc_bits"]),
        digit_bits=int(gelu_config["trunc_digit_bits_direct"]),
        ring_bits=ring_bits,
    )
    compare_ring_bits = int(gelu_config["compare_ring_bits"])
    compare_digit_bits = int(gelu_config["compare_digit_bits"])
    dealer.add_interval_select_stacked_preproc(
        prefix,
        shape,
        compare_ring_bits=compare_ring_bits,
        compare_digit_bits=compare_digit_bits,
        output_ring_bits=ring_bits,
        threshold_count=len(gelu_config["breakpoints_code"]),
    )
    dealer.add_mul_triple(f"{prefix}/mul_pair", shape, ring_bits=ring_bits)
    if _gelu_polynomial_degree(gelu_config) >= 2:
        dealer.add_mul3_triple(f"{prefix}/mul3_triple", shape, ring_bits=ring_bits)


def preload_selected_layernorm(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    layernorm_config: dict,
    prefix: str,
    ring_bits: int = 52,
    frac_bits: int = 12,
    defer_final_trunc: bool = False,
    center: bool = True,
    fold_affine: bool = False,
) -> None:
    scalar_shape = tuple(shape[:-1]) + (1,)
    rsqrt_shape = tuple(shape[:-1])
    if center:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/mean_trunc",
            scalar_shape,
            trunc_bits=int(layernorm_config["mean_inv_frac_bits"]),
            digit_bits=int(layernorm_config["mean_trunc_digit_bits"]),
            ring_bits=ring_bits,
        )
    dealer.add_dot_square_preproc(f"{prefix}/dot_square", shape, ring_bits=ring_bits)
    _add_same_ring_truncation_modes(
        dealer,
        f"{prefix}/rsqrt_trunc",
        rsqrt_shape,
        trunc_bits=int(layernorm_config["trunc_bits"]),
        digit_bits=int(layernorm_config["trunc_digit_bits"]),
        ring_bits=ring_bits,
    )
    if layernorm_structured_runtime_enabled(
        layernorm_config,
        override=os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME"),
    ):
        metadata = layernorm_structured_metadata(layernorm_config)
        runtime_mode = layernorm_structured_runtime_mode(
            override=os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME_MODE"),
        )
        if runtime_mode == "normalized_two_stage":
            dealer.add_interval_select_stacked_preproc(
                f"{prefix}/structured_exp",
                rsqrt_shape,
                compare_ring_bits=metadata.exponent_compare_ring_bits,
                compare_digit_bits=metadata.exponent_compare_digit_bits,
                output_ring_bits=ring_bits,
                threshold_count=len(metadata.exponent_thresholds),
            )
            dealer.add_mul_triple(f"{prefix}/structured_norm_mul", rsqrt_shape, ring_bits=ring_bits)
            _add_same_ring_truncation_modes(
                dealer,
                f"{prefix}/structured_norm_trunc",
                rsqrt_shape,
                trunc_bits=metadata.exponent_scale_frac_bits,
                digit_bits=metadata.normalize_trunc_digit_bits,
                ring_bits=ring_bits,
            )
            dealer.add_interval_select_stacked_preproc(
                f"{prefix}/structured_norm",
                rsqrt_shape,
                compare_ring_bits=metadata.norm_compare_ring_bits,
                compare_digit_bits=metadata.norm_compare_digit_bits,
                output_ring_bits=ring_bits,
                threshold_count=len(metadata.norm_thresholds),
            )
            dealer.add_mul_triple(
                f"{prefix}/structured_coeff_select_mul",
                tuple(rsqrt_shape) + (metadata.norm_region_count,),
                ring_bits=ring_bits,
            )
        else:  # pragma: no cover
            raise ValueError(f"unsupported structured LayerNorm runtime mode: {runtime_mode}")
    else:
        compare_ring_bits = int(layernorm_config["compare_ring_bits"])
        compare_digit_bits = int(layernorm_config["compare_digit_bits"])
        dealer.add_interval_select_stacked_preproc(
            prefix,
            rsqrt_shape,
            compare_ring_bits=compare_ring_bits,
            compare_digit_bits=compare_digit_bits,
            output_ring_bits=ring_bits,
            threshold_count=len(layernorm_config["breakpoints_code"]),
        )
    coeffs = layernorm_config["segments"][0].get("coefficients_q12", [])
    degree = max(0, len(coeffs) - 1)
    if degree >= 1:
        dealer.add_mul_triple(f"{prefix}/lin_pair", rsqrt_shape, ring_bits=ring_bits)
    if degree >= 2:
        dealer.add_mul3_triple(f"{prefix}/quad_triple", rsqrt_shape, ring_bits=ring_bits)
    if fold_affine:
        dealer.add_mul_vector_scalar_preproc(f"{prefix}/final_mul_vs", shape, rsqrt_shape, ring_bits=ring_bits)
        final_trunc_bits = frac_bits
    else:
        dealer.add_mul_vector_scalar_vector_preproc(f"{prefix}/final_mul_vsv", shape, rsqrt_shape, ring_bits=ring_bits)
        final_trunc_bits = 2 * frac_bits
    if not defer_final_trunc:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/final_trunc",
            shape,
            trunc_bits=final_trunc_bits,
            digit_bits=int(layernorm_config["final_trunc_digit_bits"]),
            ring_bits=ring_bits,
        )


def preload_selected_rmsnorm(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    rmsnorm_config: dict,
    prefix: str,
    ring_bits: int = 52,
    frac_bits: int = 12,
    defer_final_trunc: bool = False,
    fold_affine: bool = False,
) -> None:
    preload_selected_layernorm(
        dealer,
        shape=shape,
        layernorm_config=rmsnorm_config,
        prefix=prefix,
        ring_bits=ring_bits,
        frac_bits=frac_bits,
        defer_final_trunc=defer_final_trunc,
        center=False,
        fold_affine=fold_affine,
    )


def warm_selected_gelu_q5_k6(
    session: RealMPCSession,
    *,
    shape: tuple[int, ...],
    gelu_config: dict,
    prefix: str,
    ring_bits: int = 52,
    frac_bits: int = 12,
) -> None:
    _warm_same_ring_truncation_modes(
        session,
        f"{prefix}/trunc",
        shape=shape,
        ring_bits=ring_bits,
        trunc_bits=int(gelu_config["trunc_bits"]),
        digit_bits=int(gelu_config["trunc_digit_bits_direct"]),
        frac_bits=frac_bits,
        out_frac_bits=int(gelu_config["quantized_frac_bits"]),
    )
    compare_ring_bits = int(gelu_config["compare_ring_bits"])
    compare_digit_bits = int(gelu_config["compare_digit_bits"])
    _load_interval_select_assets(
        session,
        prefix,
        breakpoints=gelu_config["breakpoints_code"],
        input_ring_bits=compare_ring_bits,
        compare_digit_bits=compare_digit_bits,
        output_ring_bits=ring_bits,
    )
    center_codes = tuple(int(seg["center_code"]) for seg in gelu_config["segments"])
    coeff_values = tuple(tuple(int(value) for value in seg["coefficients_q12"]) for seg in gelu_config["segments"])
    _cached_int64_tensor(session, ("gelu_centers_code", center_codes), center_codes)
    _cached_int64_tensor(session, ("gelu_coeffs_q12", coeff_values), coeff_values)
    _load_mul_triple_local(session, f"{prefix}/mul_pair", ring_bits=ring_bits)
    if _gelu_polynomial_degree(gelu_config) >= 2:
        _load_mul3_triple_local(session, f"{prefix}/mul3_triple", ring_bits=ring_bits)


def warm_selected_layernorm(
    session: RealMPCSession,
    *,
    shape: tuple[int, ...],
    layernorm_config: dict,
    prefix: str,
    ring_bits: int = 52,
    frac_bits: int = 12,
    defer_final_trunc: bool = False,
    center: bool = True,
    fold_affine: bool = False,
) -> None:
    scalar_shape = tuple(shape[:-1]) + (1,)
    rsqrt_shape = tuple(shape[:-1])
    if center:
        _warm_same_ring_truncation_modes(
            session,
            f"{prefix}/mean_trunc",
            shape=scalar_shape,
            ring_bits=ring_bits,
            trunc_bits=int(layernorm_config["mean_inv_frac_bits"]),
            digit_bits=int(layernorm_config["mean_trunc_digit_bits"]),
            frac_bits=frac_bits + int(layernorm_config["mean_inv_frac_bits"]),
            out_frac_bits=frac_bits,
        )
    _load_dot_square_local(session, f"{prefix}/dot_square", ring_bits=ring_bits, frac_bits=frac_bits)
    _warm_same_ring_truncation_modes(
        session,
        f"{prefix}/rsqrt_trunc",
        shape=rsqrt_shape,
        ring_bits=ring_bits,
        trunc_bits=int(layernorm_config["trunc_bits"]),
        digit_bits=int(layernorm_config["trunc_digit_bits"]),
        frac_bits=int(layernorm_config["rsqrt_input_frac_bits"]),
        out_frac_bits=int(layernorm_config["quantized_frac_bits"]),
    )
    if layernorm_structured_runtime_enabled(
        layernorm_config,
        override=os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME"),
    ):
        metadata = layernorm_structured_metadata(layernorm_config)
        runtime_mode = layernorm_structured_runtime_mode(
            override=os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME_MODE"),
        )
        _load_layernorm_structured_assets(
            session,
            prefix,
            layernorm_config=layernorm_config,
            runtime_mode=runtime_mode,
            output_ring_bits=ring_bits,
        )
        if runtime_mode == "normalized_two_stage":
            _load_mul_triple_local(session, f"{prefix}/structured_norm_mul", ring_bits=ring_bits)
            _warm_same_ring_truncation_modes(
                session,
                f"{prefix}/structured_norm_trunc",
                shape=rsqrt_shape,
                ring_bits=ring_bits,
                trunc_bits=metadata.exponent_scale_frac_bits,
                digit_bits=metadata.normalize_trunc_digit_bits,
                frac_bits=metadata.exponent_scale_frac_bits,
                out_frac_bits=0,
                mode_override=_layernorm_structured_norm_trunc_mode(session),
            )
            _load_mul_triple_local(session, f"{prefix}/structured_coeff_select_mul", ring_bits=ring_bits)
        else:  # pragma: no cover
            raise ValueError(f"unsupported structured LayerNorm runtime mode: {runtime_mode}")
    else:
        compare_ring_bits = int(layernorm_config["compare_ring_bits"])
        compare_digit_bits = int(layernorm_config["compare_digit_bits"])
        _load_interval_select_assets(
            session,
            prefix,
            breakpoints=layernorm_config["breakpoints_code"],
            input_ring_bits=compare_ring_bits,
            compare_digit_bits=compare_digit_bits,
            output_ring_bits=ring_bits,
        )
        center_codes = tuple(int(seg["center_code"]) for seg in layernorm_config["segments"])
        coeff_values = tuple(tuple(int(value) for value in seg["coefficients_q12"]) for seg in layernorm_config["segments"])
        _cached_int64_tensor(session, ("layernorm_centers_code", center_codes), center_codes)
        _cached_int64_tensor(session, ("layernorm_coeffs_q12", coeff_values), coeff_values)
    coeffs = layernorm_config["segments"][0].get("coefficients_q12", [])
    degree = max(0, len(coeffs) - 1)
    if degree >= 1:
        _load_mul_triple_local(session, f"{prefix}/lin_pair", ring_bits=ring_bits)
    if degree >= 2:
        _load_mul3_triple_local(session, f"{prefix}/quad_triple", ring_bits=ring_bits)
    if fold_affine:
        _load_mul_vector_scalar_local(
            session,
            f"{prefix}/final_mul_vs",
            ring_bits=ring_bits,
            vector_frac_bits=frac_bits,
            scalar_frac_bits=frac_bits,
        )
        final_trunc_bits = frac_bits
        final_frac_bits = 2 * frac_bits
    else:
        _load_mul_vector_scalar_vector_local(
            session,
            f"{prefix}/final_mul_vsv",
            ring_bits=ring_bits,
            vector_frac_bits=frac_bits,
            scalar_frac_bits=frac_bits,
            vector_right_frac_bits=frac_bits,
        )
        final_trunc_bits = 2 * frac_bits
        final_frac_bits = 3 * frac_bits
    if not defer_final_trunc:
        _warm_same_ring_truncation_modes(
            session,
            f"{prefix}/final_trunc",
            shape=shape,
            ring_bits=ring_bits,
            trunc_bits=final_trunc_bits,
            digit_bits=int(layernorm_config["final_trunc_digit_bits"]),
            frac_bits=final_frac_bits,
            out_frac_bits=frac_bits,
        )


def warm_selected_rmsnorm(
    session: RealMPCSession,
    *,
    shape: tuple[int, ...],
    rmsnorm_config: dict,
    prefix: str,
    ring_bits: int = 52,
    frac_bits: int = 12,
    defer_final_trunc: bool = False,
    fold_affine: bool = False,
) -> None:
    warm_selected_layernorm(
        session,
        shape=shape,
        layernorm_config=rmsnorm_config,
        prefix=prefix,
        ring_bits=ring_bits,
        frac_bits=frac_bits,
        defer_final_trunc=defer_final_trunc,
        center=False,
        fold_affine=fold_affine,
    )
