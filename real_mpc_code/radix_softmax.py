from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

import torch

from research_exploration.radix_softmax import (
    DEFAULT_CODEEXP_CANDIDATE_EVAL,
    DEFAULT_RADIX_SOFTMAX_PROTOCOL_CONFIG,
    DOUBLE4_CODESAT12_5_RADIX_SOFTMAX_PROTOCOL_CONFIG,
    FixedPointCodeExp,
    RadixSoftmaxProtocol,
    RadixSoftmaxProtocolConfig,
)

from .offline_dealer import OfflineDealer, _random_unsigned
from .protocols import (
    B2APreproc,
    LTRandPreproc,
    SmallLTZPreproc,
    SmallLUTPreproc,
    _cached_int64_tensor,
    _digit_summary_from_unsigned,
    _digit_widths,
    _load_interval_select_assets,
    _load_mul3_triple_local,
    _load_mul_triple_local,
    _mul_public_encoded,
    _pi_interval_select_shared_secret_thresholds_stacked_core,
    _reduced_payload_table_lookup,
    _reduced_table_lookup,
    _selector_from_open,
    _selector_lut_from_b2a,
    _reinterpret_shared_frac_bits,
    _select_piecewise_coefficients,
    _select_piecewise_coefficients_stacked,
    _stack_sign_tables,
    exact_trunc_digit_bits,
    load_b2a_preproc,
    load_ltrand_preproc,
    load_selected_gelu_config,
    load_small_ltz_preproc,
    load_small_lut_preproc,
    load_small_lut_selector_preproc,
    pi_b2a_reduced_batched,
    pi_interval_select_shared_secret_thresholds,
    pi_small_lookup_mixed_batched,
    pi_small_lookup_selector_mixed_batched,
    pi_small_ltz,
    pi_small_ltz_batched,
    pi_small_lut_batched,
    pi_tr,
    pi_truncate_mode_aware,
    reduced_from_shared,
    reduced_public_unsigned,
)
from .runtime import (
    RealMPCSession,
    RealReducedTensor,
    RealSharedTensor,
    _compact_dtype_for_ring_bits,
    causal_packed_entry_count,
    causal_packed_seq_len,
    causal_tril_indices,
    pack_causal_square,
    scatter_causal_square,
    wrap_signed,
    wrap_unsigned,
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return int(default)
    return int(raw)

REFINE_TR_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_REFINE_TR_DIGIT_BITS", 3)
THRESHOLD_SMALL_LTZ_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_THRESHOLD_SMALL_LTZ_DIGIT_BITS", 4)
EXP_TAU_COMPARE_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_EXP_TAU_COMPARE_DIGIT_BITS", 4)
EXP_BRANCH_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_EXP_BRANCH_DIGIT_BITS", 4)
DENOM_BUCKET_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_DENOM_BUCKET_DIGIT_BITS", 4)
DENOM_MANTISSA_TR_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_DENOM_MANTISSA_TR_DIGIT_BITS", 4)
FLAT_INV_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_FLAT_INV_DIGIT_BITS", 4)
FINAL_TRUNC_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_FINAL_TRUNC_DIGIT_BITS", 4)
CODEEXP_PWDEG2_Q3_P14_KEY = "pwdeg2_q3_p14"
REFINE_THRESHOLD_LUT_RING_BITS = _env_int("ACTFUNCTION_SOFTMAX_REFINE_THRESHOLD_LUT_RING_BITS", 8)
CODEEXP_REFINE_THRESHOLD_LUT_RING_BITS = REFINE_THRESHOLD_LUT_RING_BITS
CODEEXP_Q_ROUND_INPUT_RING_BITS = _env_int("ACTFUNCTION_SOFTMAX_CODEEXP_Q_ROUND_INPUT_RING_BITS", 19)
CODEEXP_Q_ROUND_TRUNC_BITS = _env_int("ACTFUNCTION_SOFTMAX_CODEEXP_Q_ROUND_TRUNC_BITS", 9)
CODEEXP_Q_ROUND_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_CODEEXP_Q_ROUND_DIGIT_BITS", 4)
CODEEXP_Q_COMPARE_RING_BITS = _env_int("ACTFUNCTION_SOFTMAX_CODEEXP_Q_COMPARE_RING_BITS", 10)
CODEEXP_Q_COMPARE_DIGIT_BITS = _env_int("ACTFUNCTION_SOFTMAX_CODEEXP_Q_COMPARE_DIGIT_BITS", 6)
CODEEXP_WORK_RING_BITS = _env_int("ACTFUNCTION_SOFTMAX_CODEEXP_WORK_RING_BITS", 40)
SOFTMAX_MODE_BASELINE = "baseline"
SOFTMAX_MODE_CODEEXP_PWDEG2_Q3_P14_V2 = "codeexp_pwdeg2_q3_p14_v2"


def softmax_refine_trunc_impl_name() -> str:
    raw = os.environ.get("ACTFUNCTION_SOFTMAX_REFINE_TRUNC_IMPL", "").strip().lower()
    if not raw:
        return "mode_aware"
    aliases = {
        "mode_aware": "mode_aware",
        "default": "mode_aware",
        "legacy_exact": "legacy_exact",
        "legacy": "legacy_exact",
        "exact": "legacy_exact",
    }
    try:
        return aliases[raw]
    except KeyError as exc:
        raise ValueError(f"unsupported ACTFUNCTION_SOFTMAX_REFINE_TRUNC_IMPL={raw!r}") from exc


def softmax_refine_legacy_exact_enabled() -> bool:
    return softmax_refine_trunc_impl_name() == "legacy_exact"


def exp_lut_selector_b2a_enabled() -> bool:
    raw = os.environ.get("ACTFUNCTION_EXP_LUT_SELECTOR_B2A", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _pi_tr_mode_aware_same_ring(
    session: RealMPCSession,
    x: RealSharedTensor,
    *,
    prefix: str,
    trunc_bits: int,
    digit_bits: int,
    out_frac_bits: int,
    name: str | None = None,
) -> RealSharedTensor:
    return pi_truncate_mode_aware(
        session,
        x,
        prefix=prefix,
        trunc_bits=int(trunc_bits),
        digit_bits=int(digit_bits),
        out_frac_bits=int(out_frac_bits),
        small_ltz_use_b2a=False,
        name=name,
    )


def _pi_tr_reduced_mode_aware(
    session: RealMPCSession,
    x: RealSharedTensor,
    *,
    prefix: str,
    trunc_bits: int,
    digit_bits: int,
    out_frac_bits: int,
    output_ring_bits: int,
    name: str | None = None,
) -> RealSharedTensor:
    out = pi_truncate_mode_aware(
        session,
        x,
        prefix=prefix,
        trunc_bits=int(trunc_bits),
        digit_bits=int(digit_bits),
        out_frac_bits=int(out_frac_bits),
        small_ltz_use_b2a=False,
        name=name,
    )
    if int(out.ring_bits) == int(output_ring_bits):
        if name is not None:
            out.name = name
        return out
    return out.downcast(int(output_ring_bits), name=name)


@dataclass
class RealRadixSoftmaxConfig:
    protocol_config: RadixSoftmaxProtocolConfig
    plain_protocol: RadixSoftmaxProtocol

    @classmethod
    def default(cls, *, device: torch.device | str = "cpu") -> "RealRadixSoftmaxConfig":
        config = DEFAULT_RADIX_SOFTMAX_PROTOCOL_CONFIG
        refine_bits_override = os.environ.get("ACTFUNCTION_SOFTMAX_REFINE_BITS", "").strip()
        upper_override = os.environ.get("ACTFUNCTION_SOFTMAX_UPPER", "").strip()
        anchor_override = os.environ.get("ACTFUNCTION_SOFTMAX_INV_ANCHOR_COUNT", "").strip()
        base_override = os.environ.get("ACTFUNCTION_SOFTMAX_INV_BASE", "").strip()
        residual_override = os.environ.get("ACTFUNCTION_SOFTMAX_INV_RESIDUAL_LUT_BITS", "").strip()
        impl_override = os.environ.get("ACTFUNCTION_SOFTMAX_INV_IMPL", "").strip()
        newton_override = os.environ.get("ACTFUNCTION_SOFTMAX_INV_NEWTON_STEPS", "").strip()
        exp_impl_override = os.environ.get("ACTFUNCTION_SOFTMAX_EXP_IMPL", "").strip()
        exp_input_mode_override = os.environ.get("ACTFUNCTION_SOFTMAX_EXP_INPUT_MODE", "").strip()
        clip_low_override = os.environ.get("ACTFUNCTION_SOFTMAX_CLIP_LOW", "").strip()
        if refine_bits_override:
            config = replace(config, refine_bits=int(refine_bits_override))
        if upper_override:
            config = replace(config, upper=float(upper_override))
        if clip_low_override:
            config = replace(config, clip_low=float(clip_low_override))
        if anchor_override:
            config = replace(config, inv_anchor_count=int(anchor_override))
        if base_override:
            config = replace(config, inv_base=int(base_override))
        if residual_override:
            config = replace(config, inv_residual_lut_bits=int(residual_override))
        if exp_impl_override:
            config = replace(config, exp_impl=str(exp_impl_override))
        if exp_input_mode_override:
            config = replace(config, exp_input_mode=str(exp_input_mode_override))
        if impl_override:
            config = replace(config, inv_impl=str(impl_override))
        if newton_override:
            config = replace(config, inv_newton_steps=int(newton_override))
        return cls(protocol_config=config, plain_protocol=RadixSoftmaxProtocol(config, device=device))


def radix_softmax_mode_name() -> str:
    raw = os.environ.get("ACTFUNCTION_SOFTMAX_MODE", "").strip().lower()
    if not raw:
        return SOFTMAX_MODE_BASELINE
    aliases = {
        "baseline": SOFTMAX_MODE_BASELINE,
        "default": SOFTMAX_MODE_BASELINE,
        "double4": SOFTMAX_MODE_BASELINE,
        "double_4bit_lut": SOFTMAX_MODE_BASELINE,
        "codeexp": SOFTMAX_MODE_CODEEXP_PWDEG2_Q3_P14_V2,
        "codeexp_pwdeg2_q3_p14_v2": SOFTMAX_MODE_CODEEXP_PWDEG2_Q3_P14_V2,
        "pwdeg2_q3_p14_v2": SOFTMAX_MODE_CODEEXP_PWDEG2_Q3_P14_V2,
    }
    try:
        return aliases[raw]
    except KeyError as exc:
        raise ValueError(f"unsupported ACTFUNCTION_SOFTMAX_MODE={raw!r}") from exc


def causal_packed_attention_enabled() -> bool:
    raw = os.environ.get("ACTFUNCTION_CAUSAL_PACKED_ATTENTION", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def active_causal_packed_attention_enabled() -> bool:
    return causal_packed_attention_enabled() and radix_softmax_mode_name() == SOFTMAX_MODE_BASELINE


def _count_ring_bits(row_len: int) -> int:
    return max(2, int(math.ceil(math.log2(max(2, row_len + 1)))) + 1)


def _add_same_ring_truncation_modes(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
    small_ltz_use_b2a: bool,
) -> None:
    exact_digit_bits = exact_trunc_digit_bits(trunc_bits, digit_bits)
    dealer.add_ltrand_preproc(
        prefix,
        shape,
        input_ring_bits=ring_bits,
        trunc_bits=trunc_bits,
        digit_bits=exact_digit_bits,
        output_ring_bits=ring_bits,
        small_ltz_use_b2a=True,
    )
    dealer.add_prob_trunc_preproc(
        f"{prefix}/prob",
        shape,
        ring_bits=ring_bits,
        trunc_bits=trunc_bits,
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
    small_ltz_use_b2a: bool,
) -> None:
    if session.truncation_mode == "exact":
        load_ltrand_preproc(
            session,
            prefix,
            input_ring_bits=ring_bits,
            trunc_bits=trunc_bits,
            digit_bits=exact_trunc_digit_bits(trunc_bits, digit_bits),
            output_ring_bits=ring_bits,
            frac_bits=frac_bits,
            out_frac_bits=out_frac_bits,
            small_ltz_use_b2a=True,
        )
    elif session.truncation_mode == "probabilistic":
        from .protocols import load_prob_trunc_preproc

        load_prob_trunc_preproc(
            session,
            f"{prefix}/prob",
            shape=shape,
            ring_bits=ring_bits,
            trunc_bits=trunc_bits,
            frac_bits=frac_bits,
            out_frac_bits=out_frac_bits,
        )


def _mul_raw_with_prefix(
    session: RealMPCSession,
    left: RealSharedTensor,
    right: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    triple = _load_mul_triple_local(session, prefix, ring_bits=left.ring_bits)
    a = triple["a"]
    b = triple["b"]
    c = triple["c"]
    e_share = session.wrap(left.local_share - a, ring_bits=left.ring_bits)
    f_share = session.wrap(right.local_share - b, ring_bits=left.ring_bits)
    opened = session.open_batch(
        [
            RealSharedTensor(session, e_share, frac_bits=left.frac_bits, ring_bits=left.ring_bits),
            RealSharedTensor(session, f_share, frac_bits=right.frac_bits, ring_bits=right.ring_bits),
        ],
        label="beaver_mul",
    )
    e, f = [wrap_signed(value, left.ring_bits, device=left.device) for value in opened]
    share = c + e * b + f * a
    if session.rank == 0:
        share = share + e * f
    return RealSharedTensor(
        session,
        session.wrap(share, ring_bits=left.ring_bits),
        frac_bits=left.frac_bits + right.frac_bits,
        ring_bits=left.ring_bits,
        name=name,
    )


def _mul3_raw_with_prefix(
    session: RealMPCSession,
    x: RealSharedTensor,
    y: RealSharedTensor,
    z: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    triple = _load_mul3_triple_local(session, prefix, ring_bits=x.ring_bits)
    a = triple["a"]
    b = triple["b"]
    c = triple["c"]
    ab = triple["ab"]
    ac = triple["ac"]
    bc = triple["bc"]
    abc = triple["abc"]
    e_share = session.wrap(x.local_share - a, ring_bits=x.ring_bits)
    f_share = session.wrap(y.local_share - b, ring_bits=x.ring_bits)
    g_share = session.wrap(z.local_share - c, ring_bits=x.ring_bits)
    opened = session.open_batch(
        [
            RealSharedTensor(session, e_share, frac_bits=x.frac_bits, ring_bits=x.ring_bits),
            RealSharedTensor(session, f_share, frac_bits=y.frac_bits, ring_bits=y.ring_bits),
            RealSharedTensor(session, g_share, frac_bits=z.frac_bits, ring_bits=z.ring_bits),
        ],
        label="beaver_mul3",
    )
    e, f, g = [wrap_signed(value, x.ring_bits, device=x.device) for value in opened]
    share = (
        abc
        + e * bc
        + f * ac
        + g * ab
        + (e * f) * c
        + (e * g) * b
        + (f * g) * a
    )
    if session.rank == 0:
        share = share + e * f * g
    return RealSharedTensor(
        session,
        session.wrap(share, ring_bits=x.ring_bits),
        frac_bits=x.frac_bits + y.frac_bits + z.frac_bits,
        ring_bits=x.ring_bits,
        name=name,
    )


def _mul_vector_scalar_raw_with_prefix(
    session: RealMPCSession,
    vector: RealSharedTensor,
    scalar: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    a = session.share_from_cache(f"{prefix}/a", frac_bits=vector.frac_bits, ring_bits=vector.ring_bits, name=f"{prefix}_a").local_share
    b = session.share_from_cache(f"{prefix}/b", frac_bits=scalar.frac_bits, ring_bits=vector.ring_bits, name=f"{prefix}_b").local_share
    c = session.share_from_cache(f"{prefix}/c", frac_bits=vector.frac_bits + scalar.frac_bits, ring_bits=vector.ring_bits, name=f"{prefix}_c").local_share
    e_share = session.wrap(vector.local_share - a, ring_bits=vector.ring_bits)
    f_share = session.wrap(scalar.local_share - b, ring_bits=vector.ring_bits)
    opened = session.open_batch(
        [
            RealSharedTensor(session, e_share, frac_bits=vector.frac_bits, ring_bits=vector.ring_bits),
            RealSharedTensor(session, f_share, frac_bits=scalar.frac_bits, ring_bits=scalar.ring_bits),
        ],
        label="beaver_mul_broadcast",
    )
    e = wrap_signed(opened[0], vector.ring_bits, device=vector.device)
    f = wrap_signed(opened[1], vector.ring_bits, device=vector.device)
    share = c + e * b + f * a
    if session.rank == 0:
        share = share + e * f
    return RealSharedTensor(
        session,
        session.wrap(share, ring_bits=vector.ring_bits),
        frac_bits=vector.frac_bits + scalar.frac_bits,
        ring_bits=vector.ring_bits,
        name=name,
    )


def _load_pwdeg2_q3_p14_codeexp(device: torch.device | str, *, input_frac_bits: int, output_frac_bits: int) -> FixedPointCodeExp:
    return FixedPointCodeExp.from_candidate_eval(
        DEFAULT_CODEEXP_CANDIDATE_EVAL,
        CODEEXP_PWDEG2_Q3_P14_KEY,
        input_frac_bits=input_frac_bits,
        output_frac_bits=output_frac_bits,
        device=torch.device(device),
    )


def _stack_reduced_last_dim(parts: list[RealReducedTensor]) -> RealSharedTensor:
    first = parts[0]
    return RealSharedTensor(
        first.session,
        torch.stack([part.local_share for part in parts], dim=-1),
        frac_bits=first.frac_bits,
        ring_bits=first.ring_bits,
    )


def _load_local_tensors(
    session: RealMPCSession,
    prefix: str,
    keys: tuple[str, ...],
    *,
    ring_bits_by_key: dict[str, int],
) -> dict[str, torch.Tensor]:
    return {
        key: session.share_from_cache(
            f"{prefix}/{key}",
            frac_bits=0,
            ring_bits=ring_bits_by_key[key],
            name=f"{prefix}_{key}",
        ).local_share
        for key in keys
    }


def _store_linquad_preproc(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    ring_bits: int,
) -> None:
    a = wrap_signed(_random_unsigned(shape, ring_bits, generator=dealer.rng, device=dealer.device), ring_bits, device=dealer.device)
    b = wrap_signed(_random_unsigned(shape, ring_bits, generator=dealer.rng, device=dealer.device), ring_bits, device=dealer.device)
    c = wrap_signed(_random_unsigned(shape, ring_bits, generator=dealer.rng, device=dealer.device), ring_bits, device=dealer.device)
    ac = wrap_signed(a * c, ring_bits, device=dealer.device)
    bc = wrap_signed(b * c, ring_bits, device=dealer.device)
    c2 = wrap_signed(c * c, ring_bits, device=dealer.device)
    bc2 = wrap_signed(b * c2, ring_bits, device=dealer.device)
    for key, value in {
        "a": a,
        "b": b,
        "c": c,
        "ac": ac,
        "bc": bc,
        "c2": c2,
        "bc2": bc2,
    }.items():
        dealer.add_shared_tensor(f"{prefix}/{key}", value, ring_bits=ring_bits)


def _mul_linquad_raw_with_prefix(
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
    payload = _load_local_tensors(
        session,
        prefix,
        ("a", "b", "c", "ac", "bc", "c2", "bc2"),
        ring_bits_by_key={key: x.ring_bits for key in ("a", "b", "c", "ac", "bc", "c2", "bc2")},
    )
    a = payload["a"]
    b = payload["b"]
    c = payload["c"]
    ac = payload["ac"]
    bc = payload["bc"]
    c2 = payload["c2"]
    bc2 = payload["bc2"]
    e_share = session.wrap(lin_coeff.local_share - a, ring_bits=x.ring_bits)
    f_share = session.wrap(quad_coeff.local_share - b, ring_bits=x.ring_bits)
    g_share = session.wrap(x.local_share - c, ring_bits=x.ring_bits)
    opened = session.open_batch(
        [
            RealSharedTensor(session, e_share, frac_bits=lin_coeff.frac_bits, ring_bits=x.ring_bits),
            RealSharedTensor(session, f_share, frac_bits=quad_coeff.frac_bits, ring_bits=x.ring_bits),
            RealSharedTensor(session, g_share, frac_bits=x.frac_bits, ring_bits=x.ring_bits),
        ],
        label="beaver_linquad",
    )
    e, f, g = [wrap_signed(piece, x.ring_bits, device=x.device) for piece in opened]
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


def _store_vector_scalar_scalar_preproc(
    dealer: OfflineDealer,
    prefix: str,
    vector_shape: tuple[int, ...],
    scalar_shape: tuple[int, ...],
    *,
    ring_bits: int,
) -> None:
    a = wrap_signed(_random_unsigned(vector_shape, ring_bits, generator=dealer.rng, device=dealer.device), ring_bits, device=dealer.device)
    b = wrap_signed(_random_unsigned(scalar_shape, ring_bits, generator=dealer.rng, device=dealer.device), ring_bits, device=dealer.device)
    c = wrap_signed(_random_unsigned(scalar_shape, ring_bits, generator=dealer.rng, device=dealer.device), ring_bits, device=dealer.device)
    b_view = b.unsqueeze(-1)
    c_view = c.unsqueeze(-1)
    ab = wrap_signed(a * b_view, ring_bits, device=dealer.device)
    ac = wrap_signed(a * c_view, ring_bits, device=dealer.device)
    bc = wrap_signed(b * c, ring_bits, device=dealer.device)
    abc = wrap_signed(ab * c_view, ring_bits, device=dealer.device)
    for key, value in {
        "a": a,
        "b": b,
        "c": c,
        "ab": ab,
        "ac": ac,
        "bc": bc,
        "abc": abc,
    }.items():
        dealer.add_shared_tensor(f"{prefix}/{key}", value, ring_bits=ring_bits)


def _mul_vector_scalar_scalar_raw_with_prefix(
    session: RealMPCSession,
    vector: RealSharedTensor,
    scalar1: RealSharedTensor,
    scalar2: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    if vector.shape[:-1] != scalar1.shape or scalar1.shape != scalar2.shape:
        raise ValueError("vector-scalar-scalar gadget expects matching broadcast shapes")
    payload = _load_local_tensors(
        session,
        prefix,
        ("a", "b", "c", "ab", "ac", "bc", "abc"),
        ring_bits_by_key={key: vector.ring_bits for key in ("a", "b", "c", "ab", "ac", "bc", "abc")},
    )
    a = payload["a"]
    b = payload["b"]
    c = payload["c"]
    ab = payload["ab"]
    ac = payload["ac"]
    bc = payload["bc"]
    abc = payload["abc"]
    e_share = session.wrap(vector.local_share - a, ring_bits=vector.ring_bits)
    f_share = session.wrap(scalar1.local_share - b, ring_bits=vector.ring_bits)
    g_share = session.wrap(scalar2.local_share - c, ring_bits=vector.ring_bits)
    opened = session.open_batch(
        [
            RealSharedTensor(session, e_share, frac_bits=vector.frac_bits, ring_bits=vector.ring_bits),
            RealSharedTensor(session, f_share, frac_bits=scalar1.frac_bits, ring_bits=vector.ring_bits),
            RealSharedTensor(session, g_share, frac_bits=scalar2.frac_bits, ring_bits=vector.ring_bits),
        ],
        label="beaver_mul_broadcast3",
    )
    e = wrap_signed(opened[0], vector.ring_bits, device=vector.device)
    f = wrap_signed(opened[1], vector.ring_bits, device=vector.device)
    g = wrap_signed(opened[2], vector.ring_bits, device=vector.device)
    f_view = f.unsqueeze(-1)
    g_view = g.unsqueeze(-1)
    b_view = b.unsqueeze(-1)
    c_view = c.unsqueeze(-1)
    bc_view = bc.unsqueeze(-1)
    share = abc + e * bc_view + f_view * ac + g_view * ab + (f * g).unsqueeze(-1) * a + e * g_view * b_view + e * f_view * c_view
    if session.rank == 0:
        share = share + e * (f * g).unsqueeze(-1)
    return RealSharedTensor(
        session,
        session.wrap(share, ring_bits=vector.ring_bits),
        frac_bits=vector.frac_bits + scalar1.frac_bits + scalar2.frac_bits,
        ring_bits=vector.ring_bits,
        name=name,
    )


def _softmax_final_mul_raw_with_prefix(
    session: RealMPCSession,
    exp_vals: RealSharedTensor,
    inv_mantissa: RealSharedTensor,
    alpha: RealSharedTensor,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    return _mul3_raw_with_prefix(
        session,
        exp_vals,
        inv_mantissa.unsqueeze(-1),
        alpha.unsqueeze(-1),
        prefix=f"{prefix}/final_mul3",
        name=name,
    )


@dataclass
class ExpBatchTRCode17Preproc:
    mask: RealSharedTensor
    q_sign_tables: list[torch.Tensor]
    q_sign_tables_stacked: torch.Tensor
    q_sign_table_offsets: torch.Tensor | None
    q_digit_shifts: torch.Tensor
    q_digit_masks: torch.Tensor
    q_digit_weights: torch.Tensor
    q_upper: RealReducedTensor
    q_small_ltz: SmallLTZPreproc
    h_sign_tables: list[torch.Tensor]
    h_sign_tables_stacked: torch.Tensor
    h_sign_table_offsets: torch.Tensor | None
    h_digit_shifts: torch.Tensor
    h_digit_masks: torch.Tensor
    h_digit_weights: torch.Tensor
    h_upper: RealReducedTensor
    h_small_ltz: SmallLTZPreproc


def load_exp_batchtr_code17_preproc(
    session: RealMPCSession,
    prefix: str,
    *,
    frac_bits: int,
) -> ExpBatchTRCode17Preproc:
    cache_key = ("exp_batchtr_code17", prefix, int(frac_bits))
    cached = session.object_cache.get(cache_key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    q_widths = _digit_widths(8, EXP_BRANCH_DIGIT_BITS)
    h_widths = _digit_widths(12, EXP_BRANCH_DIGIT_BITS)
    q_sign_tables = [
        session.preproc_lookup_tensor(f"{prefix}/q/sign_table_{idx}", ring_bits=3)
        for idx in range(2)
    ]
    h_sign_tables = [
        session.preproc_lookup_tensor(f"{prefix}/h/sign_table_{idx}", ring_bits=4)
        for idx in range(3)
    ]
    preproc = ExpBatchTRCode17Preproc(
        mask=session.share_from_cache(f"{prefix}/mask", frac_bits=frac_bits, ring_bits=17),
        q_sign_tables=q_sign_tables,
        q_sign_tables_stacked=_stack_sign_tables(q_sign_tables, q_widths, device=session.device),
        q_sign_table_offsets=None,
        q_digit_shifts=_cached_int64_tensor(session, ("exp_batchtr_q_digit_shifts", tuple(q_widths)), [sum(q_widths[:idx]) for idx in range(len(q_widths))]),
        q_digit_masks=_cached_int64_tensor(session, ("exp_batchtr_q_digit_masks", tuple(q_widths)), [(1 << int(width)) - 1 for width in q_widths]),
        q_digit_weights=_cached_int64_tensor(session, ("exp_batchtr_q_digit_weights", tuple(q_widths)), [1 << idx for idx in range(len(q_widths))]),
        q_upper=session.share_from_cache(f"{prefix}/q/upper", frac_bits=0, ring_bits=9, reduced=True),
        q_small_ltz=load_small_ltz_preproc(
            session,
            f"{prefix}/q/small_ltz",
            compare_ring_bits=3,
            output_ring_bits=9,
            out_frac_bits=0,
            use_b2a=True,
        ),
        h_sign_tables=h_sign_tables,
        h_sign_tables_stacked=_stack_sign_tables(h_sign_tables, h_widths, device=session.device),
        h_sign_table_offsets=None,
        h_digit_shifts=_cached_int64_tensor(session, ("exp_batchtr_h_digit_shifts", tuple(h_widths)), [sum(h_widths[:idx]) for idx in range(len(h_widths))]),
        h_digit_masks=_cached_int64_tensor(session, ("exp_batchtr_h_digit_masks", tuple(h_widths)), [(1 << int(width)) - 1 for width in h_widths]),
        h_digit_weights=_cached_int64_tensor(session, ("exp_batchtr_h_digit_weights", tuple(h_widths)), [1 << idx for idx in range(len(h_widths))]),
        h_upper=session.share_from_cache(f"{prefix}/h/upper", frac_bits=0, ring_bits=5, reduced=True),
        h_small_ltz=load_small_ltz_preproc(
            session,
            f"{prefix}/h/small_ltz",
            compare_ring_bits=4,
            output_ring_bits=5,
            out_frac_bits=0,
            use_b2a=True,
        ),
    )
    session.object_cache[cache_key] = preproc
    return preproc


def _batchtr_summary(
    session: RealMPCSession,
    masked_open_unsigned: torch.Tensor,
    *,
    trunc_bits: int,
    digit_bits: int,
    sign_tables: list[RealReducedTensor],
) -> RealReducedTensor:
    widths = _digit_widths(trunc_bits, digit_bits)
    compare_ring_bits = len(widths) + 1
    remaining = torch.bitwise_and(masked_open_unsigned, (1 << trunc_bits) - 1)
    digits = []
    for width in widths:
        digits.append(torch.bitwise_and(remaining, (1 << width) - 1))
        remaining = torch.bitwise_right_shift(remaining, width)
    summary = reduced_public_unsigned(
        session,
        torch.zeros_like(masked_open_unsigned, dtype=torch.int64, device=masked_open_unsigned.device),
        ring_bits=compare_ring_bits,
        frac_bits=0,
    )
    for idx, digit in enumerate(digits):
        summary = summary + _reduced_table_lookup(sign_tables[idx], digit).mul_public_int(1 << idx)
    return summary


def pi_exp_batch_tr_code17(
    session: RealMPCSession,
    code_input: RealSharedTensor,
    *,
    preproc: ExpBatchTRCode17Preproc,
    trace_prefix: str | None = None,
    name: str | None = None,
) -> tuple[RealReducedTensor, RealReducedTensor]:
    if code_input.ring_bits != 17:
        raise ValueError("exp BatchTR expects a 17-bit code input")
    masked = code_input + preproc.mask
    masked_open_unsigned = session.open_unsigned(masked, ring_bits=17, label="exp_batch_tr_masked_open")
    q_summary = RealReducedTensor(
        session,
        _digit_summary_from_unsigned(
            torch.bitwise_and(masked_open_unsigned, (1 << 8) - 1),
            compare_ring_bits=3,
            sign_tables_stacked=preproc.q_sign_tables_stacked,
            sign_table_offsets=preproc.q_sign_table_offsets,
            digit_shifts=preproc.q_digit_shifts,
            digit_masks=preproc.q_digit_masks,
            digit_weights=preproc.q_digit_weights,
        ),
        ring_bits=3,
        frac_bits=0,
    )
    h_summary = RealReducedTensor(
        session,
        _digit_summary_from_unsigned(
            torch.bitwise_and(masked_open_unsigned, (1 << 12) - 1),
            compare_ring_bits=4,
            sign_tables_stacked=preproc.h_sign_tables_stacked,
            sign_table_offsets=preproc.h_sign_table_offsets,
            digit_shifts=preproc.h_digit_shifts,
            digit_masks=preproc.h_digit_masks,
            digit_weights=preproc.h_digit_weights,
        ),
        ring_bits=4,
        frac_bits=0,
    )
    q_carry, h_carry = pi_small_ltz_batched(
        session,
        [q_summary, h_summary],
        preprocs=[preproc.q_small_ltz, preproc.h_small_ltz],
        names=[f"{name}_q_carry" if name else None, f"{name}_h_carry" if name else None],
    )
    q_opened_upper = reduced_public_unsigned(
        session,
        torch.bitwise_right_shift(masked_open_unsigned, 8),
        ring_bits=9,
        frac_bits=0,
    )
    h_opened_upper = reduced_public_unsigned(
        session,
        torch.bitwise_right_shift(masked_open_unsigned, 12),
        ring_bits=5,
        frac_bits=0,
    )
    q = q_opened_upper - preproc.q_upper - q_carry
    h = h_opened_upper - preproc.h_upper - h_carry
    _maybe_dump_exp_batchtr_trace(
        session,
        prefix=str(trace_prefix) if trace_prefix is not None else "",
        code_input=code_input,
        masked_open_unsigned=masked_open_unsigned,
        q_summary=q_summary,
        h_summary=h_summary,
        q_carry=q_carry,
        h_carry=h_carry,
        q=q,
        h=h,
    )
    if name is not None:
        q.name = f"{name}_q"
        h.name = f"{name}_h"
    return q, h


def _maybe_dump_exp_batchtr_trace(
    session: RealMPCSession,
    *,
    prefix: str,
    code_input: RealSharedTensor,
    masked_open_unsigned: torch.Tensor,
    q_summary: RealReducedTensor,
    h_summary: RealReducedTensor,
    q_carry: RealReducedTensor,
    h_carry: RealReducedTensor,
    q: RealReducedTensor,
    h: RealReducedTensor,
) -> None:
    trace_prefix = os.environ.get("ACTFUNCTION_DEBUG_EXP_BATCHTR_PREFIX", "").strip()
    if not trace_prefix or trace_prefix not in str(prefix):
        return
    dump_path = os.environ.get("ACTFUNCTION_DEBUG_EXP_BATCHTR_OUT", "").strip()
    if not dump_path:
        raise ValueError("ACTFUNCTION_DEBUG_EXP_BATCHTR_OUT must be set when ACTFUNCTION_DEBUG_EXP_BATCHTR_PREFIX is enabled")
    done_key = ("debug_exp_batchtr_trace_written", str(prefix))
    if session.object_cache.get(done_key):
        return
    payload = {
        "code_input": code_input.reveal_encoded(label=f"{prefix}/debug_code_input").detach().cpu(),
        "masked_open_unsigned": masked_open_unsigned.detach().cpu(),
        "q_summary": q_summary.reveal_signed(label=f"{prefix}/debug_q_summary").detach().cpu(),
        "h_summary": h_summary.reveal_signed(label=f"{prefix}/debug_h_summary").detach().cpu(),
        "q_carry": q_carry.reveal_signed(label=f"{prefix}/debug_q_carry").detach().cpu(),
        "h_carry": h_carry.reveal_signed(label=f"{prefix}/debug_h_carry").detach().cpu(),
        "q": q.reveal_signed(label=f"{prefix}/debug_q").detach().cpu(),
        "h": h.reveal_signed(label=f"{prefix}/debug_h").detach().cpu(),
    }
    if session.rank == 0:
        torch.save(payload, dump_path)
    session.object_cache[done_key] = True


def _maybe_dump_exp_trace(
    session,
    *,
    prefix: str,
    code9: RealReducedTensor,
    high_code: RealReducedTensor,
    tau_neg: RealSharedTensor,
    high_factor: RealSharedTensor,
    low_factor: RealSharedTensor,
    out: RealSharedTensor,
) -> None:
    trace_prefix = os.environ.get("ACTFUNCTION_DEBUG_EXP_TRACE_PREFIX", "").strip()
    if not trace_prefix or trace_prefix != str(prefix):
        return
    dump_path = os.environ.get("ACTFUNCTION_DEBUG_EXP_TRACE_OUT", "").strip()
    if not dump_path:
        raise ValueError("ACTFUNCTION_DEBUG_EXP_TRACE_OUT must be set when ACTFUNCTION_DEBUG_EXP_TRACE_PREFIX is enabled")
    done_key = ("debug_exp_trace_written", str(prefix))
    if session.object_cache.get(done_key):
        return
    payload = {
        "code9": code9.reveal_signed(label=f"{prefix}/debug_code9").detach().cpu(),
        "high_code": high_code.reveal_signed(label=f"{prefix}/debug_high_code").detach().cpu(),
        "tau_neg": tau_neg.reveal_encoded(label=f"{prefix}/debug_tau_neg").detach().cpu(),
        "high_factor": high_factor.reveal_encoded(label=f"{prefix}/debug_high_factor").detach().cpu(),
        "low_factor": low_factor.reveal_encoded(label=f"{prefix}/debug_low_factor").detach().cpu(),
        "exp_out": out.reveal_encoded(label=f"{prefix}/debug_exp_out").detach().cpu(),
    }
    if session.rank == 0:
        torch.save(payload, dump_path)
    session.object_cache[done_key] = True


def _pi_refine_threshold_hits_point_lut(
    session: RealMPCSession,
    q_code: RealSharedTensor,
    *,
    threshold_count: int,
    count_ring_bits: int,
    prefix: str,
) -> RealSharedTensor:
    threshold_hits_bits = pi_small_lut_batched(
        session,
        [reduced_from_shared(q_code)],
        preprocs=[
            load_small_lut_preproc(
                session,
                f"{prefix}/threshold_lut",
                input_ring_bits=int(q_code.ring_bits),
                output_ring_bits=1,
                out_frac_bits=0,
            )
        ],
    )[0]
    threshold_parts = [
        RealReducedTensor(
            session,
            threshold_hits_bits.local_share[..., idx],
            ring_bits=1,
            frac_bits=0,
        )
        for idx in range(int(threshold_count))
    ]
    return _stack_reduced_last_dim(
        pi_b2a_reduced_batched(
            session,
            threshold_parts,
            preprocs=[
                load_b2a_preproc(
                    session,
                    f"{prefix}/threshold_b2a_{idx}",
                    output_ring_bits=int(count_ring_bits),
                    out_frac_bits=0,
                )
                for idx in range(int(threshold_count))
            ],
        )
    )


def _pi_refine_threshold_hits_shared_outer(
    session: RealMPCSession,
    q_code: RealSharedTensor,
    *,
    thresholds: torch.Tensor,
    count_ring_bits: int,
    prefix: str,
) -> RealSharedTensor:
    assets = _load_interval_select_assets(
        session,
        f"{prefix}/threshold_compare",
        breakpoints=thresholds.to(device=q_code.device, dtype=torch.int64),
        input_ring_bits=int(q_code.ring_bits),
        input_frac_bits=int(q_code.frac_bits),
        compare_digit_bits=THRESHOLD_SMALL_LTZ_DIGIT_BITS,
        output_ring_bits=int(count_ring_bits),
    )
    interval_masks = _pi_interval_select_shared_secret_thresholds_stacked_core(
        session,
        q_code,
        thresholds=assets.thresholds,
        outer_preproc=assets.outer_preproc,
        helper_shift_mask=assets.helper_shift_mask,
        helper_table=assets.helper_table,
        b2a_mask_bit_z2=assets.b2a_mask_bit_z2,
        b2a_mask_bit_arith_local=assets.b2a_mask_bit_arith_local,
        output_ring_bits=int(count_ring_bits),
    )
    suffix = torch.flip(
        torch.cumsum(torch.flip(interval_masks.local_share[..., 1:], dims=(-1,)), dim=-1),
        dims=(-1,),
    )
    return RealSharedTensor(
        session,
        session.wrap(suffix, ring_bits=int(count_ring_bits)),
        ring_bits=int(count_ring_bits),
        frac_bits=0,
    )


def _add_refine_threshold_point_lut_preproc(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    thresholds: torch.Tensor,
    count_ring_bits: int,
    prefix: str,
) -> None:
    signed_q = torch.arange(1 << REFINE_THRESHOLD_LUT_RING_BITS, dtype=torch.int64, device=dealer.device)
    signed_q = torch.where(
        signed_q >= (1 << (REFINE_THRESHOLD_LUT_RING_BITS - 1)),
        signed_q - (1 << REFINE_THRESHOLD_LUT_RING_BITS),
        signed_q,
    )
    threshold_payload_vectors = torch.stack(
        [(signed_q >= int(threshold)).to(torch.int64) for threshold in thresholds.tolist()],
        dim=0,
    )
    dealer.add_sparse_diff_small_lut_preproc(
        f"{prefix}/threshold_lut",
        shape,
        input_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
        public_vectors=threshold_payload_vectors,
        output_ring_bits=1,
    )
    for idx in range(int(thresholds.numel())):
        dealer.add_b2a_preproc(
            f"{prefix}/threshold_b2a_{idx}",
            shape,
            output_ring_bits=int(count_ring_bits),
        )


def _add_refine_threshold_shared_outer_preproc(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    thresholds: torch.Tensor,
    count_ring_bits: int,
    prefix: str,
) -> None:
    dealer.add_interval_select_stacked_preproc(
        f"{prefix}/threshold_compare",
        shape,
        compare_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
        compare_digit_bits=THRESHOLD_SMALL_LTZ_DIGIT_BITS,
        output_ring_bits=int(count_ring_bits),
        threshold_count=int(thresholds.numel()),
    )


def _warm_refine_threshold_point_lut_preproc(
    session: RealMPCSession,
    *,
    count_ring_bits: int,
    threshold_count: int,
    prefix: str,
) -> None:
    load_small_lut_preproc(
        session,
        f"{prefix}/threshold_lut",
        input_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
        output_ring_bits=1,
        out_frac_bits=0,
    )
    for idx in range(int(threshold_count)):
        load_b2a_preproc(
            session,
            f"{prefix}/threshold_b2a_{idx}",
            output_ring_bits=int(count_ring_bits),
            out_frac_bits=0,
        )


def _warm_refine_threshold_shared_outer_preproc(
    session: RealMPCSession,
    *,
    thresholds: torch.Tensor,
    count_ring_bits: int,
    prefix: str,
) -> None:
    _load_interval_select_assets(
        session,
        f"{prefix}/threshold_compare",
        breakpoints=thresholds.to(device=session.device, dtype=torch.int64),
        input_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
        input_frac_bits=0,
        compare_digit_bits=THRESHOLD_SMALL_LTZ_DIGIT_BITS,
        output_ring_bits=int(count_ring_bits),
    )


def _pi_radix_refine_shift(
    session: RealMPCSession,
    rows: RealSharedTensor,
    config: RealRadixSoftmaxConfig,
    *,
    prefix: str,
    valid_mask: torch.Tensor | None = None,
    name: str | None = None,
) -> RealSharedTensor:
    protocol = config.plain_protocol
    row_len = int(rows.shape[-1])
    count_ring_bits = _count_ring_bits(row_len)
    one_lsb = session.public_encoded(1, frac_bits=rows.frac_bits, ring_bits=rows.ring_bits)
    low20 = (rows - one_lsb).downcast(rows.frac_bits + 8)
    if softmax_refine_legacy_exact_enabled():
        refine_preproc = load_ltrand_preproc(
            session,
            f"{prefix}/refine_tr",
            input_ring_bits=20,
            trunc_bits=rows.frac_bits,
            digit_bits=exact_trunc_digit_bits(rows.frac_bits, REFINE_TR_DIGIT_BITS),
            output_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
            frac_bits=rows.frac_bits,
            out_frac_bits=0,
            small_ltz_use_b2a=True,
        )
        q8 = pi_tr(session, low20, preproc=refine_preproc)
    else:
        q8 = _pi_tr_reduced_mode_aware(
            session,
            low20,
            prefix=f"{prefix}/refine_tr",
            trunc_bits=rows.frac_bits,
            digit_bits=REFINE_TR_DIGIT_BITS,
            out_frac_bits=0,
            output_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
        )
    thresholds = torch.round(protocol.thresholds).to(dtype=torch.int64, device=rows.device)
    hits = _pi_refine_threshold_hits_shared_outer(
        session,
        q8,
        thresholds=thresholds,
        count_ring_bits=count_ring_bits,
        prefix=f"{prefix}/refine",
    )
    if valid_mask is not None:
        hits = _mul_public_encoded(
            hits,
            valid_mask.to(device=rows.device, dtype=torch.int64).unsqueeze(-1),
            constant_frac_bits=0,
            out_frac_bits=0,
        )
    bucket_counts = hits.sum(dim=-2)
    bucket_preproc = load_small_ltz_preproc(
        session,
        f"{prefix}/refine_bucket",
        compare_ring_bits=count_ring_bits,
        output_ring_bits=rows.ring_bits,
        out_frac_bits=0,
        use_b2a=True,
    )
    bucket_neg = pi_small_ltz(
        session,
        reduced_from_shared(bucket_counts - session.public_encoded(1, frac_bits=0, ring_bits=count_ring_bits)),
        preproc=bucket_preproc,
    )
    one_main = reduced_public_unsigned(session, 1, ring_bits=rows.ring_bits, frac_bits=0)
    bucket_bits = (one_main - bucket_neg).to_shared()
    bucket_total = bucket_bits.sum(dim=-1)
    one_threshold = session.public_encoded(1, frac_bits=0, ring_bits=count_ring_bits).expand(*hits.shape)
    threshold_neg = reduced_from_shared(one_threshold - hits)
    out = _mul_public_encoded(
        bucket_total,
        int(protocol.bucket_width_fp),
        constant_frac_bits=rows.frac_bits,
        out_frac_bits=rows.frac_bits,
        name=name,
    )
    _maybe_dump_refine_trace(
        session,
        prefix=prefix,
        rows=rows,
        low20=low20,
        q8=q8,
        threshold_neg=threshold_neg,
        bucket_counts=bucket_counts,
        bucket_neg=bucket_neg,
        bucket_total=bucket_total,
        out=out,
    )
    return out


def _maybe_dump_refine_trace(
    session: RealMPCSession,
    *,
    prefix: str,
    rows: RealSharedTensor,
    low20: RealSharedTensor,
    q8: RealSharedTensor,
    threshold_neg: RealReducedTensor,
    bucket_counts: RealSharedTensor,
    bucket_neg: RealReducedTensor,
    bucket_total: RealSharedTensor,
    out: RealSharedTensor,
) -> None:
    trace_prefix = os.environ.get("ACTFUNCTION_DEBUG_REFINE_PREFIX", "").strip()
    if not trace_prefix or trace_prefix != str(prefix):
        return
    dump_path = os.environ.get("ACTFUNCTION_DEBUG_REFINE_OUT", "").strip()
    if not dump_path:
        raise ValueError("ACTFUNCTION_DEBUG_REFINE_OUT must be set when ACTFUNCTION_DEBUG_REFINE_PREFIX is enabled")
    done_key = ("debug_refine_trace_written", str(prefix))
    if session.object_cache.get(done_key):
        return
    payload = {
        "rows": rows.reveal_encoded(label=f"{prefix}/debug_rows").detach().cpu(),
        "low20": low20.reveal_encoded(label=f"{prefix}/debug_low20").detach().cpu(),
        "q8": q8.reveal_encoded(label=f"{prefix}/debug_q8").detach().cpu(),
        "threshold_neg": threshold_neg.reveal_signed(label=f"{prefix}/debug_threshold_neg").detach().cpu(),
        "bucket_counts": bucket_counts.reveal_encoded(label=f"{prefix}/debug_bucket_counts").detach().cpu(),
        "bucket_neg": bucket_neg.reveal_signed(label=f"{prefix}/debug_bucket_neg").detach().cpu(),
        "bucket_total": bucket_total.reveal_encoded(label=f"{prefix}/debug_bucket_total").detach().cpu(),
        "refine_out": out.reveal_encoded(label=f"{prefix}/debug_refine_out").detach().cpu(),
    }
    if session.rank == 0:
        torch.save(payload, dump_path)
    session.object_cache[done_key] = True


def _pi_exp_tau_and_selector_luts(
    session: RealMPCSession,
    code9: RealReducedTensor,
    high_nibble: RealReducedTensor,
    low_nibble: RealReducedTensor,
    *,
    tau_threshold: int,
    tau_assets,
    selector_lut_preprocs,
    selector_lut_public_values,
    selector_lut_names: list[str | None],
    output_ring_bits: int,
    tau_name: str | None = None,
) -> tuple[RealSharedTensor, list[RealReducedTensor]]:
    if int(tau_assets.thresholds.numel()) != 1:
        raise ValueError("exp tau compare expects exactly one public threshold")
    x = code9.to_shared()
    masked_compare = x + tau_assets.outer_preproc.r_mask
    selector_values = [high_nibble, low_nibble]
    selector_masked = [
        value + preproc.shift_mask
        for value, preproc in zip(selector_values, selector_lut_preprocs)
    ]
    opened = session.open_batch([masked_compare, *selector_masked], label="exp_tau_selector_open")
    masked_open_unsigned = opened[0]
    selector_opens = opened[1:]
    selector_bits = [
        _selector_from_open(session, preproc, selector_open)
        for selector_open, preproc in zip(selector_opens, selector_lut_preprocs)
    ]

    threshold = int(tau_threshold)
    shifted_open = wrap_unsigned(masked_open_unsigned - threshold, tau_assets.outer_preproc.input_ring_bits, device=x.device)
    y_local = _digit_summary_from_unsigned(
        torch.bitwise_and(shifted_open, (1 << tau_assets.outer_preproc.trunc_bits) - 1),
        compare_ring_bits=tau_assets.outer_preproc.compare_ring_bits,
        sign_tables_stacked=tau_assets.outer_preproc.sign_tables_stacked,
        sign_table_offsets=tau_assets.outer_preproc.sign_table_offsets,
        digit_shifts=tau_assets.outer_preproc.digit_shifts,
        digit_masks=tau_assets.outer_preproc.digit_masks,
        digit_weights=tau_assets.outer_preproc.digit_weights,
    )
    helper_masked = RealReducedTensor(
        session,
        wrap_signed(y_local.unsqueeze(-1) + tau_assets.helper_shift_mask, tau_assets.outer_preproc.compare_ring_bits, device=x.device).squeeze(-1),
        ring_bits=tau_assets.outer_preproc.compare_ring_bits,
        frac_bits=0,
    )
    selector_b2a_masked = [
        RealReducedTensor(
            session,
            wrap_signed(selector.local_share + preproc.selector_b2a_preproc.mask_bit_z2.local_share, 1, device=x.device),
            ring_bits=1,
            frac_bits=0,
        )
        for selector, preproc in zip(selector_bits, selector_lut_preprocs)
    ]
    second_opened = session.open_batch([helper_masked, *selector_b2a_masked], label="exp_tau_selector_helper")
    helper_masked_open = second_opened[0]
    selector_b2a_opens = second_opened[1:]

    helper_table = tau_assets.helper_table.squeeze(-2)
    u_local = torch.take_along_dim(helper_table, helper_masked_open.to(torch.long).unsqueeze(-1), dim=-1).squeeze(-1)
    if u_local.dtype != torch.int64:
        u_local = u_local.to(torch.int64)
    msb = torch.bitwise_right_shift(shifted_open, tau_assets.outer_preproc.input_ring_bits - 1) & 1
    public_msb_local = wrap_signed(msb.to(torch.int64), 1, device=x.device) if session.rank == 0 else torch.zeros_like(msb, dtype=torch.int64, device=x.device)
    helper_bits = RealReducedTensor(
        session,
        wrap_signed(u_local + tau_assets.outer_preproc.r1.local_share + public_msb_local, 1, device=x.device),
        ring_bits=1,
        frac_bits=0,
    )

    selector_arith: list[RealReducedTensor] = []
    for masked_open, preproc, name in zip(selector_b2a_opens, selector_lut_preprocs, selector_lut_names):
        b2a = preproc.selector_b2a_preproc
        public_masked = reduced_public_unsigned(session, masked_open, ring_bits=b2a.output_ring_bits, frac_bits=b2a.out_frac_bits)
        out = b2a.mask_bit_arith + public_masked - b2a.mask_bit_arith.mul_public_tensor(2 * masked_open)
        if name is not None:
            out.name = name
        selector_arith.append(out)

    b2a_masked = RealReducedTensor(
        session,
        wrap_signed(helper_bits.local_share + tau_assets.b2a_mask_bit_z2.squeeze(-1), 1, device=x.device),
        ring_bits=1,
        frac_bits=0,
    )
    b2a_masked_open = session.open_unsigned(b2a_masked, label="exp_tau_b2a")
    b2a_mask_bit_arith = RealReducedTensor(
        session,
        tau_assets.b2a_mask_bit_arith_local.squeeze(-1),
        ring_bits=int(output_ring_bits),
        frac_bits=0,
    )
    public_masked = reduced_public_unsigned(session, b2a_masked_open, ring_bits=int(output_ring_bits), frac_bits=0)
    tau_neg = (b2a_mask_bit_arith + public_masked - b2a_mask_bit_arith.mul_public_tensor(2 * b2a_masked_open)).to_shared(name=tau_name)
    lut_outputs = [
        _selector_lut_from_b2a(session, selector, public, preproc, name=name)
        for selector, public, preproc, name in zip(selector_arith, selector_lut_public_values, selector_lut_preprocs, selector_lut_names)
    ]
    return tau_neg, lut_outputs


def _pi_radix_exp(
    session: RealMPCSession,
    centered: RealSharedTensor,
    config: RealRadixSoftmaxConfig,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    exp_lut = config.plain_protocol.exp_double_lut
    if exp_lut is None:
        raise ValueError("real radix softmax currently supports only double_4bit_lut")
    code_input = (session.public_encoded(0, frac_bits=centered.frac_bits, ring_bits=centered.ring_bits) - centered + session.public_encoded(1 << 7, frac_bits=centered.frac_bits, ring_bits=centered.ring_bits)).downcast(17)
    batchtr_preproc = load_exp_batchtr_code17_preproc(session, f"{prefix}/exp_batchtr", frac_bits=centered.frac_bits)
    code9, high_code = pi_exp_batch_tr_code17(
        session,
        code_input,
        preproc=batchtr_preproc,
        trace_prefix=prefix,
        name=f"{name}_batchtr" if name else None,
    )
    high_nibble = high_code.downcast(exp_lut.factor_bits)
    low_nibble = reduced_from_shared(code9.to_shared().downcast(exp_lut.factor_bits))
    if exp_lut_selector_b2a_enabled():
        selector_lut_preprocs = [
            load_small_lut_selector_preproc(
                session,
                f"{prefix}/exp_high_lut",
                input_ring_bits=exp_lut.factor_bits,
                output_ring_bits=centered.ring_bits,
                out_frac_bits=exp_lut.output_frac_bits,
            ),
            load_small_lut_selector_preproc(
                session,
                f"{prefix}/exp_low_lut",
                input_ring_bits=exp_lut.factor_bits,
                output_ring_bits=centered.ring_bits,
                out_frac_bits=exp_lut.output_frac_bits,
            ),
        ]
        tau_assets = _load_interval_select_assets(
            session,
            f"{prefix}/exp_tau",
            breakpoints=[int(exp_lut.max_code) + 1],
            input_ring_bits=code9.ring_bits,
            input_frac_bits=0,
            compare_digit_bits=EXP_TAU_COMPARE_DIGIT_BITS,
            output_ring_bits=centered.ring_bits,
        )
        tau_neg, lut_outputs = _pi_exp_tau_and_selector_luts(
            session,
            code9,
            high_nibble,
            low_nibble,
            tau_threshold=int(exp_lut.max_code) + 1,
            tau_assets=tau_assets,
            selector_lut_preprocs=selector_lut_preprocs,
            selector_lut_public_values=[exp_lut.high_lut_fp, exp_lut.low_lut_fp],
            selector_lut_names=[f"{name}_high_factor" if name else None, f"{name}_low_factor" if name else None],
            output_ring_bits=centered.ring_bits,
            tau_name=f"{name}_tau_neg" if name else None,
        )
    else:
        tau_preproc = load_small_ltz_preproc(
            session,
            f"{prefix}/exp_tau",
            compare_ring_bits=code9.ring_bits,
            output_ring_bits=centered.ring_bits,
            out_frac_bits=0,
            use_b2a=True,
        )
        lut_preprocs = [
            load_small_lut_preproc(
                session,
                f"{prefix}/exp_high_lut",
                input_ring_bits=exp_lut.factor_bits,
                output_ring_bits=centered.ring_bits,
                out_frac_bits=exp_lut.output_frac_bits,
            ),
            load_small_lut_preproc(
                session,
                f"{prefix}/exp_low_lut",
                input_ring_bits=exp_lut.factor_bits,
                output_ring_bits=centered.ring_bits,
                out_frac_bits=exp_lut.output_frac_bits,
            ),
        ]
        tau_neg_list, lut_outputs = pi_small_lookup_mixed_batched(
            session,
            ltz_values=[code9 - reduced_public_unsigned(session, exp_lut.max_code + 1, ring_bits=code9.ring_bits, frac_bits=0)],
            ltz_preprocs=[tau_preproc],
            ltz_names=[f"{name}_tau_neg" if name else None],
            lut_values=[high_nibble, low_nibble],
            lut_preprocs=lut_preprocs,
            lut_names=[f"{name}_high_factor" if name else None, f"{name}_low_factor" if name else None],
        )
        tau_neg = tau_neg_list[0].to_shared()
    high_factor = lut_outputs[0].to_shared()
    low_factor = lut_outputs[1].to_shared()
    product_raw = _mul_raw_with_prefix(session, high_factor, low_factor, prefix=f"{prefix}/exp_mul_hl")
    out = pi_truncate_mode_aware(
        session,
        product_raw,
        prefix=f"{prefix}/exp_trunc",
        trunc_bits=exp_lut.output_frac_bits,
        digit_bits=EXP_BRANCH_DIGIT_BITS,
        out_frac_bits=exp_lut.output_frac_bits,
        small_ltz_use_b2a=True,
    )
    tau = session.public_encoded(1, frac_bits=0, ring_bits=centered.ring_bits) - tau_neg
    tail_value = int(
        (int(exp_lut.high_lut_fp[exp_lut.max_code >> exp_lut.factor_bits].item()) * int(exp_lut.low_lut_fp[exp_lut.max_code & exp_lut.mask].item()))
        >> exp_lut.output_frac_bits
    )
    keep = session.public_encoded(1, frac_bits=0, ring_bits=centered.ring_bits) - tau
    kept = _mul_raw_with_prefix(session, keep, out, prefix=f"{prefix}/exp_keep")
    final_out = kept + _mul_public_encoded(tau, tail_value, constant_frac_bits=exp_lut.output_frac_bits, out_frac_bits=exp_lut.output_frac_bits, name=name)
    _maybe_dump_exp_trace(
        session,
        prefix=prefix,
        code9=code9,
        high_code=high_code,
        tau_neg=tau_neg,
        high_factor=high_factor,
        low_factor=low_factor,
        out=final_out,
    )
    return final_out


def _pi_radix_inverse_anchor_flattened_components(
    session: RealMPCSession,
    denom: RealSharedTensor,
    config: RealRadixSoftmaxConfig,
    *,
    row_len: int,
    prefix: str,
    name: str | None = None,
) -> tuple[RealSharedTensor, RealSharedTensor, int]:
    inverse = config.plain_protocol.inv_anchor_residual
    if inverse is None:
        raise ValueError("real radix softmax currently supports only anchor_residual_lut inverse")
    bucket_upper_fp, bucket_shift_bits, alpha_frac_bits = inverse.bucket_constants(row_len)
    denom_compare = denom.downcast(1 + int((row_len * (1 << denom.frac_bits)).bit_length()))
    thresholds = (bucket_upper_fp[:-1] + 1).to(torch.int64)
    with session.timed("protocol/softmax_inv/bucket_intervals"):
        if session.preproc_cache.has(f"{prefix}/bucket/compare_outer/r_mask"):
            bucket_assets = _load_interval_select_assets(
                session,
                f"{prefix}/bucket",
                breakpoints=thresholds,
                input_ring_bits=denom_compare.ring_bits,
                input_frac_bits=denom_compare.frac_bits,
                compare_digit_bits=DENOM_BUCKET_DIGIT_BITS,
                output_ring_bits=denom.ring_bits,
            )
            bucket_masks_stacked = _pi_interval_select_shared_secret_thresholds_stacked_core(
                session,
                denom_compare,
                thresholds=bucket_assets.thresholds,
                outer_preproc=bucket_assets.outer_preproc,
                helper_shift_mask=bucket_assets.helper_shift_mask,
                helper_table=bucket_assets.helper_table,
                b2a_mask_bit_z2=bucket_assets.b2a_mask_bit_z2,
                b2a_mask_bit_arith_local=bucket_assets.b2a_mask_bit_arith_local,
                output_ring_bits=denom.ring_bits,
                name=f"{name}_bucket" if name else None,
            )
        else:
            bucket_helper_ring_bits = len(_digit_widths(denom_compare.ring_bits - 1, DENOM_BUCKET_DIGIT_BITS)) + 1
            bucket_masks = pi_interval_select_shared_secret_thresholds(
                session,
                denom_compare,
                thresholds,
                outer_preproc=load_ltrand_preproc(
                    session,
                    f"{prefix}/bucket_outer",
                    input_ring_bits=denom_compare.ring_bits,
                    trunc_bits=denom_compare.ring_bits - 1,
                    digit_bits=DENOM_BUCKET_DIGIT_BITS,
                    output_ring_bits=1,
                    frac_bits=denom_compare.frac_bits,
                    out_frac_bits=0,
                    small_ltz_use_b2a=False,
                    include_small_ltz=False,
                ),
                helper_preprocs=[
                    load_small_ltz_preproc(
                        session,
                        f"{prefix}/bucket_helper_{idx}",
                        compare_ring_bits=bucket_helper_ring_bits,
                        output_ring_bits=1,
                        out_frac_bits=0,
                        use_b2a=False,
                    )
                    for idx in range(int(thresholds.numel()))
                ],
                final_b2a_preprocs=[
                    load_b2a_preproc(session, f"{prefix}/bucket_b2a_{idx}", output_ring_bits=denom.ring_bits, out_frac_bits=0)
                    for idx in range(int(thresholds.numel()))
                ],
                output_ring_bits=denom.ring_bits,
                name=f"{name}_bucket" if name else None,
            )
            bucket_masks_stacked = _stack_reduced_last_dim([reduced_from_shared(mask) for mask in bucket_masks])
    alpha_values_fp = torch.bitwise_left_shift(
        torch.ones_like(bucket_shift_bits, dtype=torch.int64),
        alpha_frac_bits + denom.frac_bits - bucket_shift_bits,
    ).to(denom.device)
    with session.timed("protocol/softmax_inv/bucket_coeff"):
        alpha_selected = _select_piecewise_coefficients_stacked(
            session,
            bucket_masks_stacked,
            alpha_values_fp.unsqueeze(-1),
            coeff_frac_bits=alpha_frac_bits,
            ref=denom,
            name=f"{name}_alpha" if name else None,
        ).squeeze(-1)
    mantissa_raw = _mul_raw_with_prefix(session, denom, alpha_selected, prefix=f"{prefix}/mantissa_mul")
    mantissa = pi_truncate_mode_aware(
        session,
        mantissa_raw,
        prefix=f"{prefix}/mantissa_tr",
        trunc_bits=alpha_frac_bits,
        digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
        out_frac_bits=denom.frac_bits,
        small_ltz_use_b2a=False,
    ) if alpha_frac_bits > 0 else mantissa_raw
    flat_breakpoints_fp, flat_values_fp = inverse.flattened_piecewise_constant()
    mantissa_compare = mantissa.downcast(19)
    with session.timed("protocol/softmax_inv/flat_intervals"):
        if session.preproc_cache.has(f"{prefix}/flat/compare_outer/r_mask"):
            flat_assets = _load_interval_select_assets(
                session,
                f"{prefix}/flat",
                breakpoints=flat_breakpoints_fp.to(torch.int64),
                input_ring_bits=mantissa_compare.ring_bits,
                input_frac_bits=mantissa_compare.frac_bits,
                compare_digit_bits=FLAT_INV_DIGIT_BITS,
                output_ring_bits=mantissa.ring_bits,
            )
            flat_masks_stacked = _pi_interval_select_shared_secret_thresholds_stacked_core(
                session,
                mantissa_compare,
                thresholds=flat_assets.thresholds,
                outer_preproc=flat_assets.outer_preproc,
                helper_shift_mask=flat_assets.helper_shift_mask,
                helper_table=flat_assets.helper_table,
                b2a_mask_bit_z2=flat_assets.b2a_mask_bit_z2,
                b2a_mask_bit_arith_local=flat_assets.b2a_mask_bit_arith_local,
                output_ring_bits=mantissa.ring_bits,
                name=f"{name}_flat" if name else None,
            )
        else:
            flat_helper_ring_bits = len(_digit_widths(mantissa_compare.ring_bits - 1, FLAT_INV_DIGIT_BITS)) + 1
            deltas = pi_interval_select_shared_secret_thresholds(
                session,
                mantissa_compare,
                flat_breakpoints_fp.to(torch.int64),
                outer_preproc=load_ltrand_preproc(
                    session,
                    f"{prefix}/flat_outer",
                    input_ring_bits=mantissa_compare.ring_bits,
                    trunc_bits=mantissa_compare.ring_bits - 1,
                    digit_bits=FLAT_INV_DIGIT_BITS,
                    output_ring_bits=1,
                    frac_bits=mantissa_compare.frac_bits,
                    out_frac_bits=0,
                    small_ltz_use_b2a=False,
                    include_small_ltz=False,
                ),
                helper_preprocs=[
                    load_small_ltz_preproc(session, f"{prefix}/flat_helper_{idx}", compare_ring_bits=flat_helper_ring_bits, output_ring_bits=1, out_frac_bits=0, use_b2a=False)
                    for idx in range(int(flat_breakpoints_fp.numel()))
                ],
                final_b2a_preprocs=[
                    load_b2a_preproc(session, f"{prefix}/flat_b2a_{idx}", output_ring_bits=mantissa.ring_bits, out_frac_bits=0)
                    for idx in range(int(flat_breakpoints_fp.numel()))
                ],
                output_ring_bits=mantissa.ring_bits,
                name=f"{name}_flat" if name else None,
            )
            flat_masks_stacked = _stack_reduced_last_dim([reduced_from_shared(mask) for mask in deltas])
    with session.timed("protocol/softmax_inv/flat_coeff"):
        inv_values = _select_piecewise_coefficients_stacked(
            session,
            flat_masks_stacked,
            flat_values_fp.to(denom.device, dtype=torch.int64).unsqueeze(-1),
            coeff_frac_bits=config.protocol_config.inv_frac_bits,
            ref=mantissa,
            name=f"{name}_inv" if name else None,
        )
    return inv_values[..., 0], alpha_selected, alpha_frac_bits


def _pi_radix_inverse_global_affine_components(
    session: RealMPCSession,
    denom: RealSharedTensor,
    config: RealRadixSoftmaxConfig,
    *,
    row_len: int,
    prefix: str,
    name: str | None = None,
) -> tuple[RealSharedTensor, RealSharedTensor, int]:
    inverse = config.plain_protocol.inv_global_affine
    if inverse is None:
        raise ValueError("real radix softmax mantissa_global_affine inverse is not available")
    bucket_upper_fp, bucket_shift_bits, alpha_frac_bits = inverse.bucket_constants(row_len)
    denom_compare = denom.downcast(1 + int((row_len * (1 << denom.frac_bits)).bit_length()))
    thresholds = (bucket_upper_fp[:-1] + 1).to(torch.int64)
    with session.timed("protocol/softmax_inv/bucket_intervals"):
        if session.preproc_cache.has(f"{prefix}/bucket/compare_outer/r_mask"):
            bucket_assets = _load_interval_select_assets(
                session,
                f"{prefix}/bucket",
                breakpoints=thresholds,
                input_ring_bits=denom_compare.ring_bits,
                input_frac_bits=denom_compare.frac_bits,
                compare_digit_bits=DENOM_BUCKET_DIGIT_BITS,
                output_ring_bits=denom.ring_bits,
            )
            bucket_masks_stacked = _pi_interval_select_shared_secret_thresholds_stacked_core(
                session,
                denom_compare,
                thresholds=bucket_assets.thresholds,
                outer_preproc=bucket_assets.outer_preproc,
                helper_shift_mask=bucket_assets.helper_shift_mask,
                helper_table=bucket_assets.helper_table,
                b2a_mask_bit_z2=bucket_assets.b2a_mask_bit_z2,
                b2a_mask_bit_arith_local=bucket_assets.b2a_mask_bit_arith_local,
                output_ring_bits=denom.ring_bits,
                name=f"{name}_bucket" if name else None,
            )
        else:
            bucket_helper_ring_bits = len(_digit_widths(denom_compare.ring_bits - 1, DENOM_BUCKET_DIGIT_BITS)) + 1
            bucket_masks = pi_interval_select_shared_secret_thresholds(
                session,
                denom_compare,
                thresholds,
                outer_preproc=load_ltrand_preproc(
                    session,
                    f"{prefix}/bucket_outer",
                    input_ring_bits=denom_compare.ring_bits,
                    trunc_bits=denom_compare.ring_bits - 1,
                    digit_bits=DENOM_BUCKET_DIGIT_BITS,
                    output_ring_bits=1,
                    frac_bits=denom_compare.frac_bits,
                    out_frac_bits=0,
                    small_ltz_use_b2a=False,
                    include_small_ltz=False,
                ),
                helper_preprocs=[
                    load_small_ltz_preproc(
                        session,
                        f"{prefix}/bucket_helper_{idx}",
                        compare_ring_bits=bucket_helper_ring_bits,
                        output_ring_bits=1,
                        out_frac_bits=0,
                        use_b2a=False,
                    )
                    for idx in range(int(thresholds.numel()))
                ],
                final_b2a_preprocs=[
                    load_b2a_preproc(session, f"{prefix}/bucket_b2a_{idx}", output_ring_bits=denom.ring_bits, out_frac_bits=0)
                    for idx in range(int(thresholds.numel()))
                ],
                output_ring_bits=denom.ring_bits,
                name=f"{name}_bucket" if name else None,
            )
            bucket_masks_stacked = _stack_reduced_last_dim([reduced_from_shared(mask) for mask in bucket_masks])
    alpha_values_fp = torch.bitwise_left_shift(
        torch.ones_like(bucket_shift_bits, dtype=torch.int64),
        alpha_frac_bits + denom.frac_bits - bucket_shift_bits,
    ).to(denom.device)
    with session.timed("protocol/softmax_inv/bucket_coeff"):
        alpha_selected = _select_piecewise_coefficients_stacked(
            session,
            bucket_masks_stacked,
            alpha_values_fp.unsqueeze(-1),
            coeff_frac_bits=alpha_frac_bits,
            ref=denom,
            name=f"{name}_alpha" if name else None,
        ).squeeze(-1)
    mantissa_raw = _mul_raw_with_prefix(session, denom, alpha_selected, prefix=f"{prefix}/mantissa_mul")
    mantissa = (
        pi_truncate_mode_aware(
            session,
            mantissa_raw,
            prefix=f"{prefix}/mantissa_tr",
            trunc_bits=alpha_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            out_frac_bits=denom.frac_bits,
            small_ltz_use_b2a=False,
        )
        if alpha_frac_bits > 0
        else mantissa_raw
    )
    linear_term = _mul_public_encoded(
        mantissa,
        inverse.slope_fp,
        constant_frac_bits=config.protocol_config.inv_frac_bits,
        out_frac_bits=config.protocol_config.inv_frac_bits,
        prefix=f"{prefix}/affine_tr",
        digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
        name=f"{name}_linear" if name else None,
    )
    intercept = session.public_encoded(
        inverse.intercept_fp,
        frac_bits=config.protocol_config.inv_frac_bits,
        ring_bits=denom.ring_bits,
        name=f"{name}_intercept" if name else None,
    )
    inv_mantissa = intercept + linear_term
    if name is not None:
        inv_mantissa.name = f"{name}_inv"
    if int(config.protocol_config.inv_newton_steps) != 0:
        raise ValueError("real radix softmax does not implement Newton refinement for mantissa_global_affine")
    return inv_mantissa, alpha_selected, alpha_frac_bits


def _pi_radix_inverse_components(
    session: RealMPCSession,
    denom: RealSharedTensor,
    config: RealRadixSoftmaxConfig,
    *,
    row_len: int,
    prefix: str,
    name: str | None = None,
) -> tuple[RealSharedTensor, RealSharedTensor, int]:
    if config.protocol_config.inv_impl == "anchor_residual_lut":
        return _pi_radix_inverse_anchor_flattened_components(
            session,
            denom,
            config,
            row_len=row_len,
            prefix=prefix,
            name=name,
        )
    if config.protocol_config.inv_impl == "mantissa_global_affine":
        return _pi_radix_inverse_global_affine_components(
            session,
            denom,
            config,
            row_len=row_len,
            prefix=prefix,
            name=name,
        )
    raise ValueError(f"real radix softmax currently supports only anchor_residual_lut and mantissa_global_affine inverses, got {config.protocol_config.inv_impl!r}")


def pi_radix_softmax(
    session: RealMPCSession,
    rows: RealSharedTensor,
    *,
    config: RealRadixSoftmaxConfig,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    if rows.frac_bits != config.protocol_config.input_frac_bits:
        raise ValueError("real radix softmax input precision mismatch")
    with session.timed("protocol/softmax/refine"):
        shift = _pi_radix_refine_shift(session, rows, config, prefix=prefix, name=f"{name}_shift" if name else None)
    centered = rows - shift.unsqueeze(-1)
    with session.timed("protocol/softmax/exp"):
        exp_vals = _pi_radix_exp(session, centered, config, prefix=prefix, name=f"{name}_exp" if name else None)
    denom = exp_vals.sum(dim=-1)
    with session.timed("protocol/softmax/inv"):
        inv_mantissa, alpha, alpha_frac_bits = _pi_radix_inverse_components(
            session,
            denom,
            config,
            row_len=rows.shape[-1],
            prefix=f"{prefix}/inv",
            name=f"{name}_inv" if name else None,
        )
    with session.timed("protocol/softmax/final"):
        probs_raw = _softmax_final_mul_raw_with_prefix(
            session,
            exp_vals,
            inv_mantissa,
            alpha,
            prefix=prefix,
        )
    final_shift = config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits
    return pi_truncate_mode_aware(
        session,
        probs_raw,
        prefix=f"{prefix}/final_tr",
        trunc_bits=final_shift,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        out_frac_bits=config.protocol_config.output_frac_bits,
        small_ltz_use_b2a=True,
        name=name,
    )


def _causal_pack_shared_square(scores: RealSharedTensor) -> RealSharedTensor:
    return RealSharedTensor(
        scores.session,
        pack_causal_square(scores.local_share),
        frac_bits=scores.frac_bits,
        ring_bits=scores.ring_bits,
        name=scores.name,
    )


def _causal_scatter_shared_square(packed: RealSharedTensor, seq_len: int) -> RealSharedTensor:
    return RealSharedTensor(
        packed.session,
        scatter_causal_square(packed.local_share, int(seq_len)),
        frac_bits=packed.frac_bits,
        ring_bits=packed.ring_bits,
        name=packed.name,
    )


def _causal_segment_sum_packed(values: RealSharedTensor, seq_len: int) -> RealSharedTensor:
    row_idx, _ = causal_tril_indices(int(seq_len), device=values.device)
    out = torch.zeros((*values.local_share.shape[:-1], int(seq_len)), dtype=torch.int64, device=values.device)
    index = row_idx.view(*((1,) * (values.local_share.ndim - 1)), -1).expand(*values.local_share.shape[:-1], -1)
    out.scatter_add_(-1, index, values.local_share)
    return RealSharedTensor(
        values.session,
        values.session.wrap(out, ring_bits=values.ring_bits),
        frac_bits=values.frac_bits,
        ring_bits=values.ring_bits,
        name=values.name,
    )


def _causal_segment_sum_hits(hits: RealSharedTensor, seq_len: int) -> RealSharedTensor:
    row_idx, _ = causal_tril_indices(int(seq_len), device=hits.device)
    bucket_count = int(hits.shape[-1])
    out = torch.zeros((*hits.local_share.shape[:-2], int(seq_len), bucket_count), dtype=torch.int64, device=hits.device)
    index = row_idx.view(*((1,) * (hits.local_share.ndim - 2)), -1, 1).expand(*hits.local_share.shape[:-2], -1, bucket_count)
    out.scatter_add_(-2, index, hits.local_share)
    return RealSharedTensor(
        hits.session,
        hits.session.wrap(out, ring_bits=hits.ring_bits),
        frac_bits=hits.frac_bits,
        ring_bits=hits.ring_bits,
        name=hits.name,
    )


def _causal_gather_row_values(row_values: RealSharedTensor, seq_len: int) -> RealSharedTensor:
    row_idx, _ = causal_tril_indices(int(seq_len), device=row_values.device)
    return RealSharedTensor(
        row_values.session,
        row_values.local_share.index_select(-1, row_idx).contiguous(),
        frac_bits=row_values.frac_bits,
        ring_bits=row_values.ring_bits,
        name=row_values.name,
    )


def _pi_radix_refine_shift_causal_packed(
    session: RealMPCSession,
    rows: RealSharedTensor,
    config: RealRadixSoftmaxConfig,
    *,
    seq_len: int,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    protocol = config.plain_protocol
    row_len = int(seq_len)
    if int(rows.shape[-1]) != causal_packed_entry_count(row_len):
        raise ValueError("packed causal softmax input has the wrong triangular length")
    count_ring_bits = _count_ring_bits(row_len)
    one_lsb = session.public_encoded(1, frac_bits=rows.frac_bits, ring_bits=rows.ring_bits)
    low20 = (rows - one_lsb).downcast(rows.frac_bits + 8)
    if softmax_refine_legacy_exact_enabled():
        refine_preproc = load_ltrand_preproc(
            session,
            f"{prefix}/refine_tr",
            input_ring_bits=20,
            trunc_bits=rows.frac_bits,
            digit_bits=exact_trunc_digit_bits(rows.frac_bits, REFINE_TR_DIGIT_BITS),
            output_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
            frac_bits=rows.frac_bits,
            out_frac_bits=0,
            small_ltz_use_b2a=True,
        )
        q8 = pi_tr(session, low20, preproc=refine_preproc)
    else:
        q8 = _pi_tr_reduced_mode_aware(
            session,
            low20,
            prefix=f"{prefix}/refine_tr",
            trunc_bits=rows.frac_bits,
            digit_bits=REFINE_TR_DIGIT_BITS,
            out_frac_bits=0,
            output_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
        )
    thresholds = torch.round(protocol.thresholds).to(dtype=torch.int64, device=rows.device)
    hits = _pi_refine_threshold_hits_shared_outer(
        session,
        q8,
        thresholds=thresholds,
        count_ring_bits=count_ring_bits,
        prefix=f"{prefix}/refine",
    )
    bucket_counts = _causal_segment_sum_hits(hits, row_len)
    bucket_preproc = load_small_ltz_preproc(
        session,
        f"{prefix}/refine_bucket",
        compare_ring_bits=count_ring_bits,
        output_ring_bits=rows.ring_bits,
        out_frac_bits=0,
        use_b2a=True,
    )
    bucket_neg = pi_small_ltz(
        session,
        reduced_from_shared(bucket_counts - session.public_encoded(1, frac_bits=0, ring_bits=count_ring_bits)),
        preproc=bucket_preproc,
    )
    one_main = reduced_public_unsigned(session, 1, ring_bits=rows.ring_bits, frac_bits=0)
    bucket_bits = (one_main - bucket_neg).to_shared()
    bucket_total = bucket_bits.sum(dim=-1)
    return _mul_public_encoded(
        bucket_total,
        int(protocol.bucket_width_fp),
        constant_frac_bits=rows.frac_bits,
        out_frac_bits=rows.frac_bits,
        name=name,
    )


def pi_radix_softmax_causal_packed(
    session: RealMPCSession,
    scores: RealSharedTensor,
    *,
    seq_len: int | None = None,
    config: RealRadixSoftmaxConfig,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    if scores.frac_bits != config.protocol_config.input_frac_bits:
        raise ValueError("real radix softmax input precision mismatch")
    resolved_seq_len = causal_packed_seq_len(int(scores.shape[-1])) if seq_len is None else int(seq_len)
    if int(scores.shape[-1]) != causal_packed_entry_count(resolved_seq_len):
        raise ValueError("packed causal softmax input has the wrong triangular length")
    with session.timed("protocol/softmax/refine"):
        shift = _pi_radix_refine_shift_causal_packed(
            session,
            scores,
            config,
            seq_len=resolved_seq_len,
            prefix=prefix,
            name=f"{name}_shift" if name else None,
        )
    centered = scores - _causal_gather_row_values(shift, resolved_seq_len)
    with session.timed("protocol/softmax/exp"):
        exp_vals = _pi_radix_exp(session, centered, config, prefix=prefix, name=f"{name}_exp" if name else None)
    denom = _causal_segment_sum_packed(exp_vals, resolved_seq_len)
    with session.timed("protocol/softmax/inv"):
        inv_mantissa, alpha, alpha_frac_bits = _pi_radix_inverse_components(
            session,
            denom,
            config,
            row_len=resolved_seq_len,
            prefix=f"{prefix}/inv",
            name=f"{name}_inv" if name else None,
        )
    with session.timed("protocol/softmax/final"):
        probs_raw = _mul3_raw_with_prefix(
            session,
            exp_vals,
            _causal_gather_row_values(inv_mantissa, resolved_seq_len),
            _causal_gather_row_values(alpha, resolved_seq_len),
            prefix=f"{prefix}/final_mul3",
        )
    final_shift = config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits
    return pi_truncate_mode_aware(
        session,
        probs_raw,
        prefix=f"{prefix}/final_tr",
        trunc_bits=final_shift,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        out_frac_bits=config.protocol_config.output_frac_bits,
        small_ltz_use_b2a=True,
        name=name,
    )


def pi_radix_softmax_causal_square(
    session: RealMPCSession,
    scores: RealSharedTensor,
    *,
    config: RealRadixSoftmaxConfig,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    if scores.local_share.ndim != 4:
        raise ValueError("pi_radix_softmax_causal_square expects [batch, heads, seq, seq]")
    seq_len = scores.shape[-1]
    if scores.shape[-2] != seq_len:
        raise ValueError("causal square softmax expects square inputs")
    causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.int64, device=scores.device)).view(1, 1, seq_len, seq_len)
    with session.timed("protocol/softmax/refine"):
        shift = _pi_radix_refine_shift(session, scores, config, prefix=prefix, valid_mask=causal_mask, name=f"{name}_shift" if name else None)
    centered = scores - shift.unsqueeze(-1)
    with session.timed("protocol/softmax/exp"):
        exp_vals = _pi_radix_exp(session, centered, config, prefix=prefix, name=f"{name}_exp" if name else None)
    exp_vals = _mul_public_encoded(exp_vals, causal_mask, constant_frac_bits=0, out_frac_bits=exp_vals.frac_bits)
    denom = exp_vals.sum(dim=-1)
    with session.timed("protocol/softmax/inv"):
        inv_mantissa, alpha, alpha_frac_bits = _pi_radix_inverse_components(
            session,
            denom,
            config,
            row_len=seq_len,
            prefix=f"{prefix}/inv",
            name=f"{name}_inv" if name else None,
        )
    with session.timed("protocol/softmax/final"):
        probs_raw = _softmax_final_mul_raw_with_prefix(
            session,
            exp_vals,
            inv_mantissa,
            alpha,
            prefix=prefix,
        )
    final_shift = config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits
    return pi_truncate_mode_aware(
        session,
        probs_raw,
        prefix=f"{prefix}/final_tr",
        trunc_bits=final_shift,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        out_frac_bits=config.protocol_config.output_frac_bits,
        small_ltz_use_b2a=True,
        name=name,
    )


def _validate_codeexp_pwdeg2_q3_p14_v2_config(config: RealRadixSoftmaxConfig) -> None:
    expected = (12, 18, 12, 12)
    actual = (
        int(config.protocol_config.input_frac_bits),
        int(config.protocol_config.exp_frac_bits),
        int(config.protocol_config.inv_frac_bits),
        int(config.protocol_config.output_frac_bits),
    )
    if actual != expected:
        raise ValueError("pwdeg2_q3_p14_v2 expects the default Q12/Q18/Q12/Q12 radix precisions")
    if config.protocol_config.inv_impl != "anchor_residual_lut":
        raise ValueError("pwdeg2_q3_p14_v2 requires the flattened anchor-residual inverse")


def _pi_radix_refine_shift_threshold_lut(
    session: RealMPCSession,
    rows: RealSharedTensor,
    config: RealRadixSoftmaxConfig,
    *,
    prefix: str,
    valid_mask: torch.Tensor | None = None,
    name: str | None = None,
) -> RealSharedTensor:
    protocol = config.plain_protocol
    row_len = int(rows.shape[-1])
    count_ring_bits = _count_ring_bits(row_len)
    one_lsb = session.public_encoded(1, frac_bits=rows.frac_bits, ring_bits=rows.ring_bits)
    low20 = (rows - one_lsb).downcast(rows.frac_bits + 8)
    if softmax_refine_legacy_exact_enabled():
        q8 = pi_tr(
            session,
            low20,
            preproc=load_ltrand_preproc(
                session,
                f"{prefix}/refine/tr",
                input_ring_bits=20,
                trunc_bits=rows.frac_bits,
                digit_bits=exact_trunc_digit_bits(rows.frac_bits, REFINE_TR_DIGIT_BITS),
                output_ring_bits=CODEEXP_REFINE_THRESHOLD_LUT_RING_BITS,
                frac_bits=rows.frac_bits,
                out_frac_bits=0,
                small_ltz_use_b2a=True,
            ),
        )
    else:
        q8 = _pi_tr_reduced_mode_aware(
            session,
            low20,
            prefix=f"{prefix}/refine/tr",
            trunc_bits=rows.frac_bits,
            digit_bits=REFINE_TR_DIGIT_BITS,
            out_frac_bits=0,
            output_ring_bits=CODEEXP_REFINE_THRESHOLD_LUT_RING_BITS,
        )
    threshold_hits = _pi_refine_threshold_hits_point_lut(
        session,
        q8,
        threshold_count=len(protocol.thresholds_fp),
        count_ring_bits=count_ring_bits,
        prefix=f"{prefix}/refine",
    )
    if valid_mask is not None:
        threshold_hits = _mul_public_encoded(
            threshold_hits,
            valid_mask.to(device=rows.device, dtype=torch.int64).unsqueeze(-1),
            constant_frac_bits=0,
            out_frac_bits=0,
        )
    bucket_counts = threshold_hits.sum(dim=-2)
    bucket_neg = pi_small_ltz(
        session,
        reduced_from_shared(bucket_counts - session.public_encoded(1, frac_bits=0, ring_bits=count_ring_bits)),
        preproc=load_small_ltz_preproc(
            session,
            f"{prefix}/refine/bucket",
            compare_ring_bits=count_ring_bits,
            output_ring_bits=rows.ring_bits,
            out_frac_bits=0,
            use_b2a=True,
        ),
    )
    bucket_bits = (reduced_public_unsigned(session, 1, ring_bits=rows.ring_bits, frac_bits=0) - bucket_neg).to_shared()
    bucket_total = bucket_bits.sum(dim=-1)
    return _mul_public_encoded(
        bucket_total,
        int(protocol.bucket_width_fp),
        constant_frac_bits=rows.frac_bits,
        out_frac_bits=rows.frac_bits,
        name=name,
    )


def _pi_radix_codeexp_pwdeg2_q3_p14_v2(
    session: RealMPCSession,
    centered: RealSharedTensor,
    config: RealRadixSoftmaxConfig,
    *,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    codeexp = _load_pwdeg2_q3_p14_codeexp(
        centered.device,
        input_frac_bits=config.protocol_config.input_frac_bits,
        output_frac_bits=config.protocol_config.exp_frac_bits,
    )
    if codeexp.max_degree != 3:
        raise ValueError("pwdeg2_q3_p14_v2 expects quadratic-or-constant q18 segments")
    neg = session.public_encoded(0, frac_bits=centered.frac_bits, ring_bits=centered.ring_bits) - centered
    neg_rounded = neg + session.public_encoded(codeexp.round_offset, frac_bits=centered.frac_bits, ring_bits=centered.ring_bits)
    q = pi_truncate_mode_aware(
        session,
        neg_rounded,
        prefix=f"{prefix}/exp/q_round",
        trunc_bits=CODEEXP_Q_ROUND_TRUNC_BITS,
        digit_bits=CODEEXP_Q_ROUND_DIGIT_BITS,
        out_frac_bits=codeexp.effective_frac_bits,
        small_ltz_use_b2a=False,
    )
    q_code = _reinterpret_shared_frac_bits(q, frac_bits=0)
    q_cmp = q_code.downcast(CODEEXP_Q_COMPARE_RING_BITS)
    q_work = q_code
    helper_ring_bits = len(_digit_widths(CODEEXP_Q_COMPARE_RING_BITS - 1, CODEEXP_Q_COMPARE_DIGIT_BITS)) + 1
    masks = pi_interval_select_shared_secret_thresholds(
        session,
        q_cmp,
        codeexp.thresholds,
        outer_preproc=load_ltrand_preproc(
            session,
            f"{prefix}/exp/compare_outer",
            input_ring_bits=CODEEXP_Q_COMPARE_RING_BITS,
            trunc_bits=CODEEXP_Q_COMPARE_RING_BITS - 1,
            digit_bits=CODEEXP_Q_COMPARE_DIGIT_BITS,
            output_ring_bits=1,
            frac_bits=0,
            out_frac_bits=0,
            small_ltz_use_b2a=False,
            include_small_ltz=False,
        ),
        helper_preprocs=[
            load_small_ltz_preproc(
                session,
                f"{prefix}/exp/compare_helper_{idx}",
                compare_ring_bits=helper_ring_bits,
                output_ring_bits=1,
                out_frac_bits=0,
                use_b2a=False,
            )
            for idx in range(int(codeexp.thresholds.numel()))
        ],
        final_b2a_preprocs=[
                load_b2a_preproc(
                    session,
                    f"{prefix}/exp/compare_b2a_{idx}",
                    output_ring_bits=q_work.ring_bits,
                    out_frac_bits=0,
                )
                for idx in range(int(codeexp.thresholds.numel()))
            ],
        output_ring_bits=q_work.ring_bits,
    )
    selected_center = _select_piecewise_coefficients(
        session,
        masks,
        codeexp.centers.to(q_work.device).view(-1, 1),
        coeff_frac_bits=0,
        ref=q_work,
    )[0]
    coeff_q0, coeff_q1, coeff_q2 = _select_piecewise_coefficients(
        session,
        masks,
        codeexp.coeffs.to(q_work.device),
        coeff_frac_bits=config.protocol_config.exp_frac_bits,
        ref=q_work,
    )
    centered_local = q_work - selected_center
    out = coeff_q0 + _mul_linquad_raw_with_prefix(
        session,
        coeff_q1,
        coeff_q2,
        centered_local,
        prefix=f"{prefix}/exp/linquad",
    )
    if name is not None:
        out.name = name
    return out


def pi_radix_softmax_codeexp_pwdeg2_q3_p14_v2(
    session: RealMPCSession,
    rows: RealSharedTensor,
    *,
    config: RealRadixSoftmaxConfig,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    _validate_codeexp_pwdeg2_q3_p14_v2_config(config)
    if rows.frac_bits != config.protocol_config.input_frac_bits:
        raise ValueError("real radix softmax input precision mismatch")
    shift = _pi_radix_refine_shift_threshold_lut(session, rows, config, prefix=prefix, name=f"{name}_shift" if name else None)
    centered = rows - shift.unsqueeze(-1).downcast(rows.ring_bits)
    exp_vals = _pi_radix_codeexp_pwdeg2_q3_p14_v2(session, centered, config, prefix=prefix, name=f"{name}_exp" if name else None)
    denom = exp_vals.sum(dim=-1)
    inv_mantissa, alpha, alpha_frac_bits = _pi_radix_inverse_anchor_flattened_components(
        session,
        denom,
        config,
        row_len=rows.shape[-1],
        prefix=f"{prefix}/inv",
        name=f"{name}_inv" if name else None,
    )
    probs_raw = _mul_vector_scalar_scalar_raw_with_prefix(
        session,
        exp_vals,
        inv_mantissa,
        alpha,
        prefix=f"{prefix}/final_mul_broadcast3",
        name=f"{name}_probs_raw" if name else None,
    )
    final_shift = config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits
    return pi_truncate_mode_aware(
        session,
        probs_raw,
        prefix=f"{prefix}/final_tr",
        trunc_bits=final_shift,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        out_frac_bits=config.protocol_config.output_frac_bits,
        small_ltz_use_b2a=True,
        name=name,
    )


def pi_radix_softmax_causal_square_codeexp_pwdeg2_q3_p14_v2(
    session: RealMPCSession,
    scores: RealSharedTensor,
    *,
    config: RealRadixSoftmaxConfig,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    _validate_codeexp_pwdeg2_q3_p14_v2_config(config)
    if scores.local_share.ndim != 4:
        raise ValueError("pi_radix_softmax_causal_square expects [batch, heads, seq, seq]")
    seq_len = scores.shape[-1]
    if scores.shape[-2] != seq_len:
        raise ValueError("causal square softmax expects square inputs")
    causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.int64, device=scores.device)).view(1, 1, seq_len, seq_len)
    shift = _pi_radix_refine_shift_threshold_lut(
        session,
        scores,
        config,
        prefix=prefix,
        valid_mask=causal_mask,
        name=f"{name}_shift" if name else None,
    )
    centered = scores - shift.unsqueeze(-1).downcast(scores.ring_bits)
    exp_vals = _pi_radix_codeexp_pwdeg2_q3_p14_v2(session, centered, config, prefix=prefix, name=f"{name}_exp" if name else None)
    exp_vals = _mul_public_encoded(exp_vals, causal_mask, constant_frac_bits=0, out_frac_bits=exp_vals.frac_bits)
    denom = exp_vals.sum(dim=-1)
    inv_mantissa, alpha, alpha_frac_bits = _pi_radix_inverse_anchor_flattened_components(
        session,
        denom,
        config,
        row_len=seq_len,
        prefix=f"{prefix}/inv",
        name=f"{name}_inv" if name else None,
    )
    probs_raw = _mul_vector_scalar_scalar_raw_with_prefix(
        session,
        exp_vals,
        inv_mantissa,
        alpha,
        prefix=f"{prefix}/final_mul_broadcast3",
        name=f"{name}_probs_raw" if name else None,
    )
    final_shift = config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits
    return pi_truncate_mode_aware(
        session,
        probs_raw,
        prefix=f"{prefix}/final_tr",
        trunc_bits=final_shift,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        out_frac_bits=config.protocol_config.output_frac_bits,
        small_ltz_use_b2a=True,
        name=name,
    )


def _add_small_ltz_with_optional_b2a(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    compare_ring_bits: int,
    output_ring_bits: int,
    use_b2a: bool,
) -> None:
    dealer.add_small_ltz_preproc(
        prefix,
        shape,
        compare_ring_bits=compare_ring_bits,
        output_ring_bits=output_ring_bits,
        table_ring_bits=1 if use_b2a else output_ring_bits,
    )
    if use_b2a:
        dealer.add_b2a_preproc(f"{prefix}/b2a", shape, output_ring_bits=output_ring_bits)


def _add_small_lut_selector_b2a_preproc(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    input_ring_bits: int,
    output_ring_bits: int,
) -> None:
    dealer.add_small_lut_selector_b2a_preproc(
        prefix,
        shape,
        input_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
    )


def _add_exp_batchtr_carry_b2a_preproc(dealer: OfflineDealer, prefix: str, shape: tuple[int, ...]) -> None:
    dealer.add_b2a_preproc(f"{prefix}/q/small_ltz/b2a", shape, output_ring_bits=9)
    dealer.add_b2a_preproc(f"{prefix}/h/small_ltz/b2a", shape, output_ring_bits=5)


def _store_shared_unsigned_with_random_width(
    dealer: OfflineDealer,
    key: str,
    value_unsigned: torch.Tensor,
    *,
    ring_bits: int,
    random_ring_bits: int,
) -> None:
    device = dealer.device
    value_unsigned = wrap_unsigned(value_unsigned.to(device=device, dtype=torch.int64), ring_bits, device=device)
    generator = dealer._generator_for_device(device)
    compact_dtype = _compact_dtype_for_ring_bits(int(ring_bits))
    acc = torch.zeros_like(value_unsigned, dtype=torch.int64, device=device)
    target_share: torch.Tensor | None = None
    stored_by_rank: list[torch.Tensor] = []
    for rank in range(int(dealer.world_size) - 1):
        wide_share = _random_unsigned(tuple(value_unsigned.shape), int(random_ring_bits), generator=generator, device=device)
        share_unsigned = wrap_unsigned(wide_share, int(ring_bits), device=device)
        share = wrap_signed(share_unsigned, int(ring_bits), device=device)
        if dealer.target_rank is None:
            stored_by_rank.append(share)
        elif rank == int(dealer.target_rank):
            target_share = share
        acc = wrap_unsigned(acc + share_unsigned, int(ring_bits), device=device)
    last_share = wrap_signed(value_unsigned - acc, int(ring_bits), device=device)
    if dealer.target_rank is None:
        stored_by_rank.append(last_share)
        for rank, share in enumerate(stored_by_rank):
            share_to_store = share if share.dtype == compact_dtype else share.to(dtype=compact_dtype)
            if share_to_store.device != dealer.payload_device:
                share_to_store = share_to_store.to(device=dealer.payload_device)
            dealer._store_compact_tensor_entry(dealer.caches[rank], key, share_to_store)
        return
    if int(dealer.target_rank) == int(dealer.world_size) - 1:
        target_share = last_share
    if target_share is None:
        raise RuntimeError("failed to materialize target share")
    share_to_store = target_share if target_share.dtype == compact_dtype else target_share.to(dtype=compact_dtype)
    if share_to_store.device != dealer.payload_device:
        share_to_store = share_to_store.to(device=dealer.payload_device)
    dealer._store_compact_tensor_entry(dealer.caches[0], key, share_to_store)


def _add_exp_batchtr_carry_small_ltz_preproc(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    compare_ring_bits: int,
    output_ring_bits: int,
) -> None:
    if type(dealer).add_small_ltz_preproc is not OfflineDealer.add_small_ltz_preproc:
        dealer.add_small_ltz_preproc(
            prefix,
            shape,
            compare_ring_bits=compare_ring_bits,
            output_ring_bits=output_ring_bits,
            table_ring_bits=1,
        )
        return
    shift = _random_unsigned(shape, compare_ring_bits, generator=dealer.rng, device=dealer.device)
    domain = 1 << int(compare_ring_bits)
    entries = torch.arange(domain, dtype=torch.int64, device=dealer.device).view((1,) * len(shape) + (domain,))
    delta = wrap_unsigned(entries - shift.unsqueeze(-1), compare_ring_bits, device=dealer.device)
    values = (delta >= (1 << (int(compare_ring_bits) - 1))).to(torch.int64)
    dealer._store_shared(f"{prefix}/shift_mask", shift, ring_bits=compare_ring_bits)
    _store_shared_unsigned_with_random_width(
        dealer,
        f"{prefix}/ltz_table",
        values,
        ring_bits=1,
        random_ring_bits=output_ring_bits,
    )


def _add_exp_batchtr_code17_preproc(
    dealer: OfflineDealer,
    prefix: str,
    shape: tuple[int, ...],
    *,
    include_carry_b2a: bool = True,
) -> None:
    mask = _random_unsigned(shape, 17, generator=dealer.rng, device=dealer.device)
    dealer._store_shared(f"{prefix}/mask", wrap_signed(mask, 17, device=dealer.device), ring_bits=17)
    for branch, trunc_bits, output_ring_bits, compare_ring_bits in (("q", 8, 9, 3), ("h", 12, 5, 4)):
        widths = _digit_widths(trunc_bits, EXP_BRANCH_DIGIT_BITS)
        remaining = torch.bitwise_and(mask, (1 << trunc_bits) - 1)
        digits = []
        for width in widths:
            digits.append(torch.bitwise_and(remaining, (1 << width) - 1))
            remaining = torch.bitwise_right_shift(remaining, width)
        for idx, (digit, width) in enumerate(zip(digits, widths)):
            entries = torch.arange(1 << width, dtype=torch.int64, device=dealer.device).view((1,) * len(shape) + (1 << width,))
            values = torch.where(
                entries < digit.unsqueeze(-1),
                -torch.ones_like(entries),
                torch.where(entries == digit.unsqueeze(-1), torch.zeros_like(entries), torch.ones_like(entries)),
            )
            dealer._store_shared(f"{prefix}/{branch}/sign_table_{idx}", values, ring_bits=compare_ring_bits)
        dealer._store_shared(f"{prefix}/{branch}/upper", torch.bitwise_right_shift(mask, trunc_bits), ring_bits=output_ring_bits)
        _add_exp_batchtr_carry_small_ltz_preproc(
            dealer,
            f"{prefix}/{branch}/small_ltz",
            shape,
            compare_ring_bits=compare_ring_bits,
            output_ring_bits=output_ring_bits,
        )
    if include_carry_b2a:
        _add_exp_batchtr_carry_b2a_preproc(dealer, prefix, shape)


def preload_radix_softmax(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    config: RealRadixSoftmaxConfig,
    prefix: str,
) -> None:
    if config.protocol_config.exp_impl != "double_4bit_lut" or config.protocol_config.exp_input_mode != "code_saturate":
        raise ValueError("real radix softmax preload only supports the code-saturate double-4bit exponent path")
    if config.protocol_config.inv_impl not in {"anchor_residual_lut", "mantissa_global_affine"}:
        raise ValueError("real radix softmax preload only supports anchor_residual_lut and mantissa_global_affine inverses")
    row_len = int(shape[-1])
    count_ring_bits = _count_ring_bits(row_len)
    bucket_count = len(config.plain_protocol.thresholds_fp)
    if softmax_refine_legacy_exact_enabled():
        dealer.add_ltrand_preproc(
            f"{prefix}/refine_tr",
            shape,
            input_ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=exact_trunc_digit_bits(config.protocol_config.input_frac_bits, REFINE_TR_DIGIT_BITS),
            output_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
            small_ltz_use_b2a=True,
        )
    else:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/refine_tr",
            shape,
            ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=REFINE_TR_DIGIT_BITS,
            small_ltz_use_b2a=False,
        )
    thresholds = torch.round(config.plain_protocol.thresholds).to(dtype=torch.int64, device=dealer.device)
    _add_refine_threshold_shared_outer_preproc(
        dealer,
        shape=shape,
        thresholds=thresholds,
        count_ring_bits=count_ring_bits,
        prefix=f"{prefix}/refine",
    )
    _add_small_ltz_with_optional_b2a(
        dealer,
        f"{prefix}/refine_bucket",
        tuple(shape[:-1]) + (bucket_count,),
        compare_ring_bits=count_ring_bits,
        output_ring_bits=dealer.total_bits,
        use_b2a=True,
    )
    _add_exp_batchtr_code17_preproc(dealer, f"{prefix}/exp_batchtr", shape, include_carry_b2a=False)
    exp_lut = config.plain_protocol.exp_double_lut
    assert exp_lut is not None
    if exp_lut_selector_b2a_enabled():
        dealer.add_interval_select_stacked_preproc(
            f"{prefix}/exp_tau",
            shape,
            compare_ring_bits=9,
            compare_digit_bits=EXP_TAU_COMPARE_DIGIT_BITS,
            output_ring_bits=dealer.total_bits,
            threshold_count=1,
        )
        _add_small_lut_selector_b2a_preproc(
            dealer,
            f"{prefix}/exp_high_lut",
            shape,
            input_ring_bits=exp_lut.factor_bits,
            output_ring_bits=dealer.total_bits,
        )
        _add_small_lut_selector_b2a_preproc(
            dealer,
            f"{prefix}/exp_low_lut",
            shape,
            input_ring_bits=exp_lut.factor_bits,
            output_ring_bits=dealer.total_bits,
        )
    else:
        _add_small_ltz_with_optional_b2a(
            dealer,
            f"{prefix}/exp_tau",
            shape,
            compare_ring_bits=9,
            output_ring_bits=dealer.total_bits,
            use_b2a=True,
        )
        dealer.add_small_lut_preproc(
            f"{prefix}/exp_high_lut",
            shape,
            input_ring_bits=exp_lut.factor_bits,
            values_fp=exp_lut.high_lut_fp,
            output_ring_bits=dealer.total_bits,
        )
        dealer.add_small_lut_preproc(
            f"{prefix}/exp_low_lut",
            shape,
            input_ring_bits=exp_lut.factor_bits,
            values_fp=exp_lut.low_lut_fp,
            output_ring_bits=dealer.total_bits,
        )
    dealer.add_mul_triple(f"{prefix}/exp_mul_hl", shape, ring_bits=dealer.total_bits)
    _add_same_ring_truncation_modes(
        dealer,
        f"{prefix}/exp_trunc",
        shape,
        ring_bits=dealer.total_bits,
        trunc_bits=config.protocol_config.exp_frac_bits,
        digit_bits=EXP_BRANCH_DIGIT_BITS,
        small_ltz_use_b2a=True,
    )
    dealer.add_mul_triple(f"{prefix}/exp_keep", shape, ring_bits=dealer.total_bits)

    if config.protocol_config.inv_impl == "anchor_residual_lut":
        inverse = config.plain_protocol.inv_anchor_residual
    else:
        inverse = config.plain_protocol.inv_global_affine
    if inverse is None:
        raise ValueError("real radix softmax preload inverse implementation is not available")
    bucket_upper_fp, _, alpha_frac_bits = inverse.bucket_constants(row_len)
    denom_shape = tuple(shape[:-1])
    denom_compare_bits = 1 + int((row_len * (1 << config.protocol_config.exp_frac_bits)).bit_length())
    dealer.add_interval_select_stacked_preproc(
        f"{prefix}/inv/bucket",
        denom_shape,
        compare_ring_bits=denom_compare_bits,
        compare_digit_bits=DENOM_BUCKET_DIGIT_BITS,
        output_ring_bits=dealer.total_bits,
        threshold_count=int(bucket_upper_fp.numel() - 1),
    )
    dealer.add_mul_triple(f"{prefix}/inv/mantissa_mul", denom_shape, ring_bits=dealer.total_bits)
    if alpha_frac_bits > 0:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/inv/mantissa_tr",
            denom_shape,
            ring_bits=dealer.total_bits,
            trunc_bits=alpha_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            small_ltz_use_b2a=False,
        )
    if config.protocol_config.inv_impl == "anchor_residual_lut":
        flat_breakpoints_fp, _ = inverse.flattened_piecewise_constant()
        dealer.add_interval_select_stacked_preproc(
            f"{prefix}/inv/flat",
            denom_shape,
            compare_ring_bits=19,
            compare_digit_bits=FLAT_INV_DIGIT_BITS,
            output_ring_bits=dealer.total_bits,
            threshold_count=int(flat_breakpoints_fp.numel()),
        )
    else:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/inv/affine_tr",
            denom_shape,
            ring_bits=dealer.total_bits,
            trunc_bits=config.protocol_config.exp_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            small_ltz_use_b2a=False,
        )

    dealer.add_mul3_triple(f"{prefix}/final_mul3", shape, ring_bits=dealer.total_bits)
    _add_same_ring_truncation_modes(
        dealer,
        f"{prefix}/final_tr",
        shape,
        ring_bits=dealer.total_bits,
        trunc_bits=config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        small_ltz_use_b2a=True,
    )
    _add_exp_batchtr_carry_b2a_preproc(dealer, f"{prefix}/exp_batchtr", shape)


def preload_radix_softmax_causal_packed(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    seq_len: int,
    config: RealRadixSoftmaxConfig,
    prefix: str,
) -> None:
    if config.protocol_config.exp_impl != "double_4bit_lut" or config.protocol_config.exp_input_mode != "code_saturate":
        raise ValueError("real radix softmax preload only supports the code-saturate double-4bit exponent path")
    if config.protocol_config.inv_impl not in {"anchor_residual_lut", "mantissa_global_affine"}:
        raise ValueError("real radix softmax preload only supports anchor_residual_lut and mantissa_global_affine inverses")
    row_len = int(seq_len)
    if int(shape[-1]) != causal_packed_entry_count(row_len):
        raise ValueError("packed causal softmax preload shape has the wrong triangular length")
    denom_shape = tuple(shape[:-1]) + (row_len,)
    count_ring_bits = _count_ring_bits(row_len)
    bucket_count = len(config.plain_protocol.thresholds_fp)
    if softmax_refine_legacy_exact_enabled():
        dealer.add_ltrand_preproc(
            f"{prefix}/refine_tr",
            shape,
            input_ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=exact_trunc_digit_bits(config.protocol_config.input_frac_bits, REFINE_TR_DIGIT_BITS),
            output_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
            small_ltz_use_b2a=True,
        )
    else:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/refine_tr",
            shape,
            ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=REFINE_TR_DIGIT_BITS,
            small_ltz_use_b2a=False,
        )
    thresholds = torch.round(config.plain_protocol.thresholds).to(dtype=torch.int64, device=dealer.device)
    _add_refine_threshold_shared_outer_preproc(
        dealer,
        shape=shape,
        thresholds=thresholds,
        count_ring_bits=count_ring_bits,
        prefix=f"{prefix}/refine",
    )
    _add_small_ltz_with_optional_b2a(
        dealer,
        f"{prefix}/refine_bucket",
        denom_shape + (bucket_count,),
        compare_ring_bits=count_ring_bits,
        output_ring_bits=dealer.total_bits,
        use_b2a=True,
    )
    _add_exp_batchtr_code17_preproc(dealer, f"{prefix}/exp_batchtr", shape, include_carry_b2a=False)
    exp_lut = config.plain_protocol.exp_double_lut
    assert exp_lut is not None
    if exp_lut_selector_b2a_enabled():
        dealer.add_interval_select_stacked_preproc(
            f"{prefix}/exp_tau",
            shape,
            compare_ring_bits=9,
            compare_digit_bits=EXP_TAU_COMPARE_DIGIT_BITS,
            output_ring_bits=dealer.total_bits,
            threshold_count=1,
        )
        _add_small_lut_selector_b2a_preproc(
            dealer,
            f"{prefix}/exp_high_lut",
            shape,
            input_ring_bits=exp_lut.factor_bits,
            output_ring_bits=dealer.total_bits,
        )
        _add_small_lut_selector_b2a_preproc(
            dealer,
            f"{prefix}/exp_low_lut",
            shape,
            input_ring_bits=exp_lut.factor_bits,
            output_ring_bits=dealer.total_bits,
        )
    else:
        _add_small_ltz_with_optional_b2a(
            dealer,
            f"{prefix}/exp_tau",
            shape,
            compare_ring_bits=9,
            output_ring_bits=dealer.total_bits,
            use_b2a=True,
        )
        dealer.add_small_lut_preproc(
            f"{prefix}/exp_high_lut",
            shape,
            input_ring_bits=exp_lut.factor_bits,
            values_fp=exp_lut.high_lut_fp,
            output_ring_bits=dealer.total_bits,
        )
        dealer.add_small_lut_preproc(
            f"{prefix}/exp_low_lut",
            shape,
            input_ring_bits=exp_lut.factor_bits,
            values_fp=exp_lut.low_lut_fp,
            output_ring_bits=dealer.total_bits,
        )
    dealer.add_mul_triple(f"{prefix}/exp_mul_hl", shape, ring_bits=dealer.total_bits)
    _add_same_ring_truncation_modes(
        dealer,
        f"{prefix}/exp_trunc",
        shape,
        ring_bits=dealer.total_bits,
        trunc_bits=config.protocol_config.exp_frac_bits,
        digit_bits=EXP_BRANCH_DIGIT_BITS,
        small_ltz_use_b2a=True,
    )
    dealer.add_mul_triple(f"{prefix}/exp_keep", shape, ring_bits=dealer.total_bits)

    if config.protocol_config.inv_impl == "anchor_residual_lut":
        inverse = config.plain_protocol.inv_anchor_residual
    else:
        inverse = config.plain_protocol.inv_global_affine
    if inverse is None:
        raise ValueError("real radix softmax preload inverse implementation is not available")
    bucket_upper_fp, _, alpha_frac_bits = inverse.bucket_constants(row_len)
    denom_compare_bits = 1 + int((row_len * (1 << config.protocol_config.exp_frac_bits)).bit_length())
    dealer.add_interval_select_stacked_preproc(
        f"{prefix}/inv/bucket",
        denom_shape,
        compare_ring_bits=denom_compare_bits,
        compare_digit_bits=DENOM_BUCKET_DIGIT_BITS,
        output_ring_bits=dealer.total_bits,
        threshold_count=int(bucket_upper_fp.numel() - 1),
    )
    dealer.add_mul_triple(f"{prefix}/inv/mantissa_mul", denom_shape, ring_bits=dealer.total_bits)
    if alpha_frac_bits > 0:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/inv/mantissa_tr",
            denom_shape,
            ring_bits=dealer.total_bits,
            trunc_bits=alpha_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            small_ltz_use_b2a=False,
        )
    if config.protocol_config.inv_impl == "anchor_residual_lut":
        flat_breakpoints_fp, _ = inverse.flattened_piecewise_constant()
        dealer.add_interval_select_stacked_preproc(
            f"{prefix}/inv/flat",
            denom_shape,
            compare_ring_bits=19,
            compare_digit_bits=FLAT_INV_DIGIT_BITS,
            output_ring_bits=dealer.total_bits,
            threshold_count=int(flat_breakpoints_fp.numel()),
        )
    else:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/inv/affine_tr",
            denom_shape,
            ring_bits=dealer.total_bits,
            trunc_bits=config.protocol_config.exp_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            small_ltz_use_b2a=False,
        )

    dealer.add_mul3_triple(f"{prefix}/final_mul3", shape, ring_bits=dealer.total_bits)
    _add_same_ring_truncation_modes(
        dealer,
        f"{prefix}/final_tr",
        shape,
        ring_bits=dealer.total_bits,
        trunc_bits=config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        small_ltz_use_b2a=True,
    )
    _add_exp_batchtr_carry_b2a_preproc(dealer, f"{prefix}/exp_batchtr", shape)


def _add_mul_vector_scalar_preproc(
    dealer: OfflineDealer,
    prefix: str,
    vector_shape: tuple[int, ...],
    scalar_shape: tuple[int, ...],
    *,
    ring_bits: int,
) -> None:
    a = wrap_signed(_random_unsigned(vector_shape, ring_bits, generator=dealer.rng, device=dealer.device), ring_bits, device=dealer.device)
    b = wrap_signed(_random_unsigned(scalar_shape, ring_bits, generator=dealer.rng, device=dealer.device), ring_bits, device=dealer.device)
    c = wrap_signed(a * b.unsqueeze(-1), ring_bits, device=dealer.device)
    dealer.add_shared_tensor(f"{prefix}/a", a, ring_bits=ring_bits)
    dealer.add_shared_tensor(f"{prefix}/b", b, ring_bits=ring_bits)
    dealer.add_shared_tensor(f"{prefix}/c", c, ring_bits=ring_bits)


def preload_radix_softmax_codeexp_pwdeg2_q3_p14_v2(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    config: RealRadixSoftmaxConfig,
    prefix: str,
) -> None:
    _validate_codeexp_pwdeg2_q3_p14_v2_config(config)
    protocol = config.plain_protocol
    codeexp = _load_pwdeg2_q3_p14_codeexp(
        dealer.device,
        input_frac_bits=config.protocol_config.input_frac_bits,
        output_frac_bits=config.protocol_config.exp_frac_bits,
    )
    row_len = int(shape[-1])
    count_ring_bits = _count_ring_bits(row_len)
    denom_shape = tuple(shape[:-1])

    if softmax_refine_legacy_exact_enabled():
        dealer.add_ltrand_preproc(
            f"{prefix}/refine/tr",
            shape,
            input_ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=exact_trunc_digit_bits(config.protocol_config.input_frac_bits, REFINE_TR_DIGIT_BITS),
            output_ring_bits=CODEEXP_REFINE_THRESHOLD_LUT_RING_BITS,
            small_ltz_use_b2a=True,
        )
    else:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/refine/tr",
            shape,
            ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=REFINE_TR_DIGIT_BITS,
            small_ltz_use_b2a=False,
        )
    thresholds = torch.round(protocol.thresholds).to(dtype=torch.int64, device=dealer.device)
    _add_refine_threshold_point_lut_preproc(
        dealer,
        shape=shape,
        thresholds=thresholds,
        count_ring_bits=count_ring_bits,
        prefix=f"{prefix}/refine",
    )
    dealer.add_small_ltz_preproc(
        f"{prefix}/refine/bucket",
        (*shape[:-1], len(protocol.thresholds_fp)),
        compare_ring_bits=count_ring_bits,
        output_ring_bits=dealer.total_bits,
        table_ring_bits=1,
    )
    dealer.add_b2a_preproc(
        f"{prefix}/refine/bucket/b2a",
        (*shape[:-1], len(protocol.thresholds_fp)),
        output_ring_bits=dealer.total_bits,
    )

    _add_same_ring_truncation_modes(
        dealer,
        f"{prefix}/exp/q_round",
        shape,
        ring_bits=dealer.total_bits,
        trunc_bits=CODEEXP_Q_ROUND_TRUNC_BITS,
        digit_bits=CODEEXP_Q_ROUND_DIGIT_BITS,
        small_ltz_use_b2a=False,
    )
    dealer.add_ltrand_preproc(
        f"{prefix}/exp/compare_outer",
        shape,
        input_ring_bits=CODEEXP_Q_COMPARE_RING_BITS,
        trunc_bits=CODEEXP_Q_COMPARE_RING_BITS - 1,
        digit_bits=CODEEXP_Q_COMPARE_DIGIT_BITS,
        output_ring_bits=1,
        small_ltz_use_b2a=False,
        include_small_ltz=False,
    )
    exp_helper_ring_bits = len(_digit_widths(CODEEXP_Q_COMPARE_RING_BITS - 1, CODEEXP_Q_COMPARE_DIGIT_BITS)) + 1
    for idx in range(int(codeexp.thresholds.numel())):
        dealer.add_small_ltz_preproc(
            f"{prefix}/exp/compare_helper_{idx}",
            shape,
            compare_ring_bits=exp_helper_ring_bits,
            output_ring_bits=1,
            table_ring_bits=1,
        )
        dealer.add_b2a_preproc(
            f"{prefix}/exp/compare_b2a_{idx}",
            shape,
            output_ring_bits=dealer.total_bits,
        )
    _store_linquad_preproc(dealer, f"{prefix}/exp/linquad", shape, ring_bits=dealer.total_bits)

    inverse = config.plain_protocol.inv_anchor_residual
    assert inverse is not None
    bucket_upper_fp, _, alpha_frac_bits = inverse.bucket_constants(row_len)
    denom_compare_bits = 1 + int((row_len * (1 << config.protocol_config.exp_frac_bits)).bit_length())
    bucket_helper_ring_bits = len(_digit_widths(denom_compare_bits - 1, DENOM_BUCKET_DIGIT_BITS)) + 1
    dealer.add_ltrand_preproc(
        f"{prefix}/inv/bucket_outer",
        denom_shape,
        input_ring_bits=denom_compare_bits,
        trunc_bits=denom_compare_bits - 1,
        digit_bits=DENOM_BUCKET_DIGIT_BITS,
        output_ring_bits=1,
        small_ltz_use_b2a=False,
        include_small_ltz=False,
    )
    for idx in range(int(bucket_upper_fp.numel() - 1)):
        dealer.add_small_ltz_preproc(
            f"{prefix}/inv/bucket_helper_{idx}",
            denom_shape,
            compare_ring_bits=bucket_helper_ring_bits,
            output_ring_bits=1,
            table_ring_bits=1,
        )
        dealer.add_b2a_preproc(
            f"{prefix}/inv/bucket_b2a_{idx}",
            denom_shape,
            output_ring_bits=dealer.total_bits,
        )
    dealer.add_mul_triple(f"{prefix}/inv/mantissa_mul", denom_shape, ring_bits=dealer.total_bits)
    if alpha_frac_bits > 0:
        _add_same_ring_truncation_modes(
            dealer,
            f"{prefix}/inv/mantissa_tr",
            denom_shape,
            ring_bits=dealer.total_bits,
            trunc_bits=alpha_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            small_ltz_use_b2a=False,
        )
    flat_breakpoints_fp, _ = inverse.flattened_piecewise_constant()
    flat_helper_ring_bits = len(_digit_widths(18, FLAT_INV_DIGIT_BITS)) + 1
    dealer.add_ltrand_preproc(
        f"{prefix}/inv/flat_outer",
        denom_shape,
        input_ring_bits=19,
        trunc_bits=18,
        digit_bits=FLAT_INV_DIGIT_BITS,
        output_ring_bits=1,
        small_ltz_use_b2a=False,
        include_small_ltz=False,
    )
    for idx in range(int(flat_breakpoints_fp.numel())):
        dealer.add_small_ltz_preproc(
            f"{prefix}/inv/flat_helper_{idx}",
            denom_shape,
            compare_ring_bits=flat_helper_ring_bits,
            output_ring_bits=1,
            table_ring_bits=1,
        )
        dealer.add_b2a_preproc(
            f"{prefix}/inv/flat_b2a_{idx}",
            denom_shape,
            output_ring_bits=dealer.total_bits,
        )

    _store_vector_scalar_scalar_preproc(
        dealer,
        f"{prefix}/final_mul_broadcast3",
        shape,
        denom_shape,
        ring_bits=dealer.total_bits,
    )
    _add_same_ring_truncation_modes(
        dealer,
        f"{prefix}/final_tr",
        shape,
        ring_bits=dealer.total_bits,
        trunc_bits=config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        small_ltz_use_b2a=True,
    )


def warm_radix_softmax_codeexp_pwdeg2_q3_p14_v2(
    session: RealMPCSession,
    *,
    shape: tuple[int, ...],
    config: RealRadixSoftmaxConfig,
    prefix: str,
) -> None:
    _validate_codeexp_pwdeg2_q3_p14_v2_config(config)
    protocol = config.plain_protocol
    codeexp = _load_pwdeg2_q3_p14_codeexp(
        session.device,
        input_frac_bits=config.protocol_config.input_frac_bits,
        output_frac_bits=config.protocol_config.exp_frac_bits,
    )
    row_len = int(shape[-1])
    count_ring_bits = _count_ring_bits(row_len)
    denom_shape = tuple(shape[:-1])

    if softmax_refine_legacy_exact_enabled():
        load_ltrand_preproc(
            session,
            f"{prefix}/refine/tr",
            input_ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=exact_trunc_digit_bits(config.protocol_config.input_frac_bits, REFINE_TR_DIGIT_BITS),
            output_ring_bits=CODEEXP_REFINE_THRESHOLD_LUT_RING_BITS,
            frac_bits=config.protocol_config.input_frac_bits,
            out_frac_bits=0,
            small_ltz_use_b2a=True,
        )
    else:
        _warm_same_ring_truncation_modes(
            session,
            f"{prefix}/refine/tr",
            shape=shape,
            ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=REFINE_TR_DIGIT_BITS,
            frac_bits=config.protocol_config.input_frac_bits,
            out_frac_bits=0,
            small_ltz_use_b2a=False,
        )
    _warm_refine_threshold_point_lut_preproc(
        session,
        count_ring_bits=count_ring_bits,
        threshold_count=len(protocol.thresholds_fp),
        prefix=f"{prefix}/refine",
    )
    load_small_ltz_preproc(
        session,
        f"{prefix}/refine/bucket",
        compare_ring_bits=count_ring_bits,
        output_ring_bits=session.default_ring_bits,
        out_frac_bits=0,
        use_b2a=True,
    )

    _warm_same_ring_truncation_modes(
        session,
        f"{prefix}/exp/q_round",
        shape=shape,
        ring_bits=session.default_ring_bits,
        trunc_bits=CODEEXP_Q_ROUND_TRUNC_BITS,
        digit_bits=CODEEXP_Q_ROUND_DIGIT_BITS,
        frac_bits=config.protocol_config.input_frac_bits,
        out_frac_bits=codeexp.effective_frac_bits,
        small_ltz_use_b2a=False,
    )
    load_ltrand_preproc(
        session,
        f"{prefix}/exp/compare_outer",
        input_ring_bits=CODEEXP_Q_COMPARE_RING_BITS,
        trunc_bits=CODEEXP_Q_COMPARE_RING_BITS - 1,
        digit_bits=CODEEXP_Q_COMPARE_DIGIT_BITS,
        output_ring_bits=1,
        frac_bits=0,
        out_frac_bits=0,
        small_ltz_use_b2a=False,
        include_small_ltz=False,
    )
    exp_helper_ring_bits = len(_digit_widths(CODEEXP_Q_COMPARE_RING_BITS - 1, CODEEXP_Q_COMPARE_DIGIT_BITS)) + 1
    for idx in range(int(codeexp.thresholds.numel())):
        load_small_ltz_preproc(
            session,
            f"{prefix}/exp/compare_helper_{idx}",
            compare_ring_bits=exp_helper_ring_bits,
            output_ring_bits=1,
            out_frac_bits=0,
            use_b2a=False,
        )
        load_b2a_preproc(session, f"{prefix}/exp/compare_b2a_{idx}", output_ring_bits=session.default_ring_bits, out_frac_bits=0)
    _load_local_tensors(
        session,
        f"{prefix}/exp/linquad",
        ("a", "b", "c", "ac", "bc", "c2", "bc2"),
        ring_bits_by_key={key: session.default_ring_bits for key in ("a", "b", "c", "ac", "bc", "c2", "bc2")},
    )

    inverse = config.plain_protocol.inv_anchor_residual
    assert inverse is not None
    bucket_upper_fp, _, alpha_frac_bits = inverse.bucket_constants(row_len)
    denom_compare_bits = 1 + int((row_len * (1 << config.protocol_config.exp_frac_bits)).bit_length())
    bucket_helper_ring_bits = len(_digit_widths(denom_compare_bits - 1, DENOM_BUCKET_DIGIT_BITS)) + 1
    load_ltrand_preproc(
        session,
        f"{prefix}/inv/bucket_outer",
        input_ring_bits=denom_compare_bits,
        trunc_bits=denom_compare_bits - 1,
        digit_bits=DENOM_BUCKET_DIGIT_BITS,
        output_ring_bits=1,
        frac_bits=config.protocol_config.exp_frac_bits,
        out_frac_bits=0,
        small_ltz_use_b2a=False,
        include_small_ltz=False,
    )
    for idx in range(int(bucket_upper_fp.numel() - 1)):
        load_small_ltz_preproc(
            session,
            f"{prefix}/inv/bucket_helper_{idx}",
            compare_ring_bits=bucket_helper_ring_bits,
            output_ring_bits=1,
            out_frac_bits=0,
            use_b2a=False,
        )
        load_b2a_preproc(session, f"{prefix}/inv/bucket_b2a_{idx}", output_ring_bits=session.default_ring_bits, out_frac_bits=0)
    _load_mul_triple_local(session, f"{prefix}/inv/mantissa_mul", ring_bits=session.default_ring_bits)
    if alpha_frac_bits > 0:
        _warm_same_ring_truncation_modes(
            session,
            f"{prefix}/inv/mantissa_tr",
            shape=denom_shape,
            ring_bits=session.default_ring_bits,
            trunc_bits=alpha_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            frac_bits=config.protocol_config.exp_frac_bits + alpha_frac_bits,
            out_frac_bits=config.protocol_config.exp_frac_bits,
            small_ltz_use_b2a=False,
        )
    flat_breakpoints_fp, _ = inverse.flattened_piecewise_constant()
    flat_helper_ring_bits = len(_digit_widths(18, FLAT_INV_DIGIT_BITS)) + 1
    load_ltrand_preproc(
        session,
        f"{prefix}/inv/flat_outer",
        input_ring_bits=19,
        trunc_bits=18,
        digit_bits=FLAT_INV_DIGIT_BITS,
        output_ring_bits=1,
        frac_bits=config.protocol_config.exp_frac_bits,
        out_frac_bits=0,
        small_ltz_use_b2a=False,
        include_small_ltz=False,
    )
    for idx in range(int(flat_breakpoints_fp.numel())):
        load_small_ltz_preproc(
            session,
            f"{prefix}/inv/flat_helper_{idx}",
            compare_ring_bits=flat_helper_ring_bits,
            output_ring_bits=1,
            out_frac_bits=0,
            use_b2a=False,
        )
        load_b2a_preproc(session, f"{prefix}/inv/flat_b2a_{idx}", output_ring_bits=session.default_ring_bits, out_frac_bits=0)
    _load_local_tensors(
        session,
        f"{prefix}/final_mul_broadcast3",
        ("a", "b", "c", "ab", "ac", "bc", "abc"),
        ring_bits_by_key={key: session.default_ring_bits for key in ("a", "b", "c", "ab", "ac", "bc", "abc")},
    )
    _warm_same_ring_truncation_modes(
        session,
        f"{prefix}/final_tr",
        shape=shape,
        ring_bits=session.default_ring_bits,
        trunc_bits=config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        frac_bits=config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits,
        out_frac_bits=config.protocol_config.output_frac_bits,
        small_ltz_use_b2a=True,
    )


def warm_radix_softmax(
    session: RealMPCSession,
    *,
    shape: tuple[int, ...],
    config: RealRadixSoftmaxConfig,
    prefix: str,
    row_len_override: int | None = None,
    denom_shape_override: tuple[int, ...] | None = None,
) -> None:
    row_len = int(shape[-1]) if row_len_override is None else int(row_len_override)
    denom_shape = tuple(shape[:-1]) if denom_shape_override is None else tuple(denom_shape_override)
    count_ring_bits = _count_ring_bits(row_len)
    protocol = config.plain_protocol
    if softmax_refine_legacy_exact_enabled():
        load_ltrand_preproc(
            session,
            f"{prefix}/refine_tr",
            input_ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=exact_trunc_digit_bits(config.protocol_config.input_frac_bits, REFINE_TR_DIGIT_BITS),
            output_ring_bits=REFINE_THRESHOLD_LUT_RING_BITS,
            frac_bits=config.protocol_config.input_frac_bits,
            out_frac_bits=0,
            small_ltz_use_b2a=True,
        )
    else:
        _warm_same_ring_truncation_modes(
            session,
            f"{prefix}/refine_tr",
            shape=shape,
            ring_bits=20,
            trunc_bits=config.protocol_config.input_frac_bits,
            digit_bits=REFINE_TR_DIGIT_BITS,
            frac_bits=config.protocol_config.input_frac_bits,
            out_frac_bits=0,
            small_ltz_use_b2a=False,
        )
    thresholds = torch.round(protocol.thresholds).to(dtype=torch.int64, device=session.device)
    _warm_refine_threshold_shared_outer_preproc(
        session,
        thresholds=thresholds,
        count_ring_bits=count_ring_bits,
        prefix=f"{prefix}/refine",
    )
    load_small_ltz_preproc(
        session,
        f"{prefix}/refine_bucket",
        compare_ring_bits=count_ring_bits,
        output_ring_bits=session.default_ring_bits,
        out_frac_bits=0,
        use_b2a=True,
    )
    load_exp_batchtr_code17_preproc(session, f"{prefix}/exp_batchtr", frac_bits=config.protocol_config.input_frac_bits)
    exp_lut = protocol.exp_double_lut
    if exp_lut is None:
        raise ValueError("real radix softmax warmup only supports the active double_4bit_lut path")
    if exp_lut_selector_b2a_enabled():
        _load_interval_select_assets(
            session,
            f"{prefix}/exp_tau",
            breakpoints=[int(exp_lut.max_code) + 1],
            input_ring_bits=9,
            input_frac_bits=0,
            compare_digit_bits=EXP_TAU_COMPARE_DIGIT_BITS,
            output_ring_bits=session.default_ring_bits,
        )
        load_small_lut_selector_preproc(
            session,
            f"{prefix}/exp_high_lut",
            input_ring_bits=exp_lut.factor_bits,
            output_ring_bits=session.default_ring_bits,
            out_frac_bits=exp_lut.output_frac_bits,
        )
        load_small_lut_selector_preproc(
            session,
            f"{prefix}/exp_low_lut",
            input_ring_bits=exp_lut.factor_bits,
            output_ring_bits=session.default_ring_bits,
            out_frac_bits=exp_lut.output_frac_bits,
        )
    else:
        load_small_ltz_preproc(
            session,
            f"{prefix}/exp_tau",
            compare_ring_bits=9,
            output_ring_bits=session.default_ring_bits,
            out_frac_bits=0,
            use_b2a=True,
        )
        load_small_lut_preproc(
            session,
            f"{prefix}/exp_high_lut",
            input_ring_bits=exp_lut.factor_bits,
            output_ring_bits=session.default_ring_bits,
            out_frac_bits=exp_lut.output_frac_bits,
        )
        load_small_lut_preproc(
            session,
            f"{prefix}/exp_low_lut",
            input_ring_bits=exp_lut.factor_bits,
            output_ring_bits=session.default_ring_bits,
            out_frac_bits=exp_lut.output_frac_bits,
        )
    _load_mul_triple_local(session, f"{prefix}/exp_mul_hl", ring_bits=session.default_ring_bits)
    _warm_same_ring_truncation_modes(
        session,
        f"{prefix}/exp_trunc",
        shape=shape,
        ring_bits=session.default_ring_bits,
        trunc_bits=config.protocol_config.exp_frac_bits,
        digit_bits=EXP_BRANCH_DIGIT_BITS,
        frac_bits=2 * exp_lut.output_frac_bits,
        out_frac_bits=exp_lut.output_frac_bits,
        small_ltz_use_b2a=True,
    )
    _load_mul_triple_local(session, f"{prefix}/exp_keep", ring_bits=session.default_ring_bits)

    if config.protocol_config.inv_impl == "anchor_residual_lut":
        inverse = protocol.inv_anchor_residual
    elif config.protocol_config.inv_impl == "mantissa_global_affine":
        inverse = protocol.inv_global_affine
    else:
        inverse = None
    if inverse is None:
        raise ValueError("real radix softmax warmup inverse implementation is not available")
    bucket_upper_fp, _, alpha_frac_bits = inverse.bucket_constants(row_len)
    denom_compare_bits = 1 + int((row_len * (1 << config.protocol_config.exp_frac_bits)).bit_length())
    if session.preproc_cache.has(f"{prefix}/inv/bucket/compare_outer/r_mask"):
        _load_interval_select_assets(
            session,
            f"{prefix}/inv/bucket",
            breakpoints=(bucket_upper_fp[:-1] + 1).to(torch.int64),
            input_ring_bits=denom_compare_bits,
            input_frac_bits=config.protocol_config.exp_frac_bits,
            compare_digit_bits=DENOM_BUCKET_DIGIT_BITS,
            output_ring_bits=session.default_ring_bits,
        )
    else:
        load_ltrand_preproc(
            session,
            f"{prefix}/inv/bucket_outer",
            input_ring_bits=denom_compare_bits,
            trunc_bits=denom_compare_bits - 1,
            digit_bits=DENOM_BUCKET_DIGIT_BITS,
            output_ring_bits=1,
            frac_bits=config.protocol_config.exp_frac_bits,
            out_frac_bits=0,
            small_ltz_use_b2a=False,
            include_small_ltz=False,
        )
        bucket_helper_ring_bits = len(_digit_widths(denom_compare_bits - 1, DENOM_BUCKET_DIGIT_BITS)) + 1
        for idx in range(int(bucket_upper_fp.numel() - 1)):
            load_small_ltz_preproc(
                session,
                f"{prefix}/inv/bucket_helper_{idx}",
                compare_ring_bits=bucket_helper_ring_bits,
                output_ring_bits=1,
                out_frac_bits=0,
                use_b2a=False,
            )
            load_b2a_preproc(session, f"{prefix}/inv/bucket_b2a_{idx}", output_ring_bits=session.default_ring_bits, out_frac_bits=0)
    _load_mul_triple_local(session, f"{prefix}/inv/mantissa_mul", ring_bits=session.default_ring_bits)
    if alpha_frac_bits > 0:
        _warm_same_ring_truncation_modes(
            session,
            f"{prefix}/inv/mantissa_tr",
            shape=denom_shape,
            ring_bits=session.default_ring_bits,
            trunc_bits=alpha_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            frac_bits=config.protocol_config.exp_frac_bits + alpha_frac_bits,
            out_frac_bits=config.protocol_config.exp_frac_bits,
            small_ltz_use_b2a=False,
        )
    if config.protocol_config.inv_impl == "anchor_residual_lut":
        flat_breakpoints_fp, _ = inverse.flattened_piecewise_constant()
        if session.preproc_cache.has(f"{prefix}/inv/flat/compare_outer/r_mask"):
            _load_interval_select_assets(
                session,
                f"{prefix}/inv/flat",
                breakpoints=flat_breakpoints_fp.to(torch.int64),
                input_ring_bits=19,
                input_frac_bits=config.protocol_config.exp_frac_bits,
                compare_digit_bits=FLAT_INV_DIGIT_BITS,
                output_ring_bits=session.default_ring_bits,
            )
        else:
            load_ltrand_preproc(
                session,
                f"{prefix}/inv/flat_outer",
                input_ring_bits=19,
                trunc_bits=18,
                digit_bits=FLAT_INV_DIGIT_BITS,
                output_ring_bits=1,
                frac_bits=config.protocol_config.exp_frac_bits,
                out_frac_bits=0,
                small_ltz_use_b2a=False,
                include_small_ltz=False,
            )
            flat_helper_ring_bits = len(_digit_widths(18, FLAT_INV_DIGIT_BITS)) + 1
            for idx in range(int(flat_breakpoints_fp.numel())):
                load_small_ltz_preproc(
                    session,
                    f"{prefix}/inv/flat_helper_{idx}",
                    compare_ring_bits=flat_helper_ring_bits,
                    output_ring_bits=1,
                    out_frac_bits=0,
                    use_b2a=False,
                )
                load_b2a_preproc(session, f"{prefix}/inv/flat_b2a_{idx}", output_ring_bits=session.default_ring_bits, out_frac_bits=0)
    else:
        _warm_same_ring_truncation_modes(
            session,
            f"{prefix}/inv/affine_tr",
            shape=denom_shape,
            ring_bits=session.default_ring_bits,
            trunc_bits=config.protocol_config.exp_frac_bits,
            digit_bits=DENOM_MANTISSA_TR_DIGIT_BITS,
            frac_bits=config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits,
            out_frac_bits=config.protocol_config.inv_frac_bits,
            small_ltz_use_b2a=False,
        )
    _load_mul3_triple_local(session, f"{prefix}/final_mul3", ring_bits=session.default_ring_bits)
    _warm_same_ring_truncation_modes(
        session,
        f"{prefix}/final_tr",
        shape=shape,
        ring_bits=session.default_ring_bits,
        trunc_bits=config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits - config.protocol_config.output_frac_bits,
        digit_bits=FINAL_TRUNC_DIGIT_BITS,
        frac_bits=config.protocol_config.exp_frac_bits + config.protocol_config.inv_frac_bits + alpha_frac_bits,
        out_frac_bits=config.protocol_config.output_frac_bits,
        small_ltz_use_b2a=True,
    )


def warm_radix_softmax_causal_packed(
    session: RealMPCSession,
    *,
    shape: tuple[int, ...],
    seq_len: int,
    config: RealRadixSoftmaxConfig,
    prefix: str,
) -> None:
    seq = int(seq_len)
    if int(shape[-1]) != causal_packed_entry_count(seq):
        raise ValueError("packed causal softmax warmup shape has the wrong triangular length")
    warm_radix_softmax(
        session,
        shape=shape,
        config=config,
        prefix=prefix,
        row_len_override=seq,
        denom_shape_override=tuple(shape[:-1]) + (seq,),
    )


def preload_active_radix_softmax(
    dealer: OfflineDealer,
    *,
    shape: tuple[int, ...],
    config: RealRadixSoftmaxConfig,
    prefix: str,
) -> None:
    if radix_softmax_mode_name() == SOFTMAX_MODE_CODEEXP_PWDEG2_Q3_P14_V2:
        preload_radix_softmax_codeexp_pwdeg2_q3_p14_v2(dealer, shape=shape, config=config, prefix=prefix)
        return
    if active_causal_packed_attention_enabled() and len(shape) >= 2 and int(shape[-2]) == int(shape[-1]):
        seq_len = int(shape[-1])
        packed_shape = tuple(shape[:-2]) + (causal_packed_entry_count(seq_len),)
        preload_radix_softmax_causal_packed(dealer, shape=packed_shape, seq_len=seq_len, config=config, prefix=prefix)
        return
    preload_radix_softmax(dealer, shape=shape, config=config, prefix=prefix)


def warm_active_radix_softmax(
    session: RealMPCSession,
    *,
    shape: tuple[int, ...],
    config: RealRadixSoftmaxConfig,
    prefix: str,
) -> None:
    if radix_softmax_mode_name() == SOFTMAX_MODE_CODEEXP_PWDEG2_Q3_P14_V2:
        warm_radix_softmax_codeexp_pwdeg2_q3_p14_v2(session, shape=shape, config=config, prefix=prefix)
        return
    if active_causal_packed_attention_enabled() and len(shape) >= 2 and int(shape[-2]) == int(shape[-1]):
        seq_len = int(shape[-1])
        packed_shape = tuple(shape[:-2]) + (causal_packed_entry_count(seq_len),)
        warm_radix_softmax_causal_packed(session, shape=packed_shape, seq_len=seq_len, config=config, prefix=prefix)
        return
    warm_radix_softmax(session, shape=shape, config=config, prefix=prefix)


def pi_active_radix_softmax_causal_square(
    session: RealMPCSession,
    scores: RealSharedTensor,
    *,
    config: RealRadixSoftmaxConfig,
    prefix: str,
    name: str | None = None,
) -> RealSharedTensor:
    if radix_softmax_mode_name() == SOFTMAX_MODE_CODEEXP_PWDEG2_Q3_P14_V2:
        return pi_radix_softmax_causal_square_codeexp_pwdeg2_q3_p14_v2(
            session,
            scores,
            config=config,
            prefix=prefix,
            name=name,
        )
    if scores.local_share.ndim == 3:
        return pi_radix_softmax_causal_packed(session, scores, config=config, prefix=prefix, name=name)
    if active_causal_packed_attention_enabled():
        if scores.local_share.ndim != 4:
            raise ValueError("active causal packed softmax expects packed [batch, heads, entries] or square [batch, heads, seq, seq] input")
        seq_len = int(scores.shape[-1])
        packed = _causal_pack_shared_square(scores)
        packed_out = pi_radix_softmax_causal_packed(session, packed, seq_len=seq_len, config=config, prefix=prefix, name=name)
        return _causal_scatter_shared_square(packed_out, seq_len)
    return pi_radix_softmax_causal_square(session, scores, config=config, prefix=prefix, name=name)
