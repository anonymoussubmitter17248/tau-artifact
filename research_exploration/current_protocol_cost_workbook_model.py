from __future__ import annotations

import json
import math
import os
import queue
import shutil
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from real_mpc_code.paper_registry import (
    ACCOUNTING_DEFAULT_LINEAR_MODE,
    ACCOUNTING_DEFAULT_SEQ_LEN,
    ACCOUNTING_DEFAULT_TRUNCATION_MODE,
    ACCOUNTING_GPT2_LINEAR_MODES,
    ACCOUNTING_GPT2_SEQ_LENS,
    ACCOUNTING_GPT2_TRUNCATION_MODES,
    ACCOUNTING_SELECTED_BREAKDOWN_SEQ_LENS,
)
from real_mpc_code.layernorm_structured import layernorm_structured_metadata


RESEARCH = ROOT / "research_exploration"
CURRENT_WORKBOOK_PATH = RESEARCH / "nonlinear_protocol_costs_current.xlsx"

FRAC_BITS = 12
VOCAB_SIZE = 50_257
BERT_LOCAL_RING_BITS = 60
HIDDEN_DIM = 768
HEADS = 12
LAYERS = 12
HEAD_DIM = HIDDEN_DIM // HEADS
FFN_DIM = 3072
SOFTMAX_BUCKET_COUNT = 4
SOFTMAX_INV_BASE = 2
PUBLIC_LINEAR_TRUNC_DIGIT_BITS = 3
PUBLIC_SCALE_TRUNC_DIGIT_BITS = 4
REFINE_TR_DIGIT_BITS = 3
THRESHOLD_SMALL_LTZ_DIGIT_BITS = 4
EXP_TAU_COMPARE_DIGIT_BITS = 4
EXP_BRANCH_DIGIT_BITS = 4
DENOM_BUCKET_DIGIT_BITS = 4
DENOM_MANTISSA_TR_DIGIT_BITS = 4
FLAT_INV_DIGIT_BITS = 4
FINAL_TRUNC_DIGIT_BITS = 4
LOCAL_SUPPORTED_SEQ_LENS = ACCOUNTING_GPT2_SEQ_LENS
TRUNCATION_MODES = ACCOUNTING_GPT2_TRUNCATION_MODES
LINEAR_MODES = ACCOUNTING_GPT2_LINEAR_MODES
SOFTMAX_REFINE_TRUNC_IMPLS = ("legacy_exact", "mode_aware")
SELECTED_SOFTMAX_REFINE_TRUNC_IMPL = "mode_aware"


def _softmax_count_ring_bits(row_len: int) -> int:
    return max(2, int(math.ceil(math.log2(max(2, int(row_len) + 1)))) + 1)


def canonical_softmax_refine_trunc_impl_name(raw: str) -> str:
    value = str(raw).strip().lower()
    if not value:
        return SELECTED_SOFTMAX_REFINE_TRUNC_IMPL
    aliases = {
        "legacy_exact": "legacy_exact",
        "legacy": "legacy_exact",
        "exact": "legacy_exact",
        "mode_aware": "mode_aware",
        "mode-aware": "mode_aware",
        "local": "mode_aware",
        "default": "mode_aware",
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise ValueError(f"unsupported softmax refine truncation implementation: {raw}") from exc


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


def load_selected_layernorm_config(path: Path) -> dict:
    return json.loads(Path(path).read_text())["0.001"]


DEFAULT_GELU_PATH = ROOT / "research_exploration" / "selected_quantized_quadratic_gelu_targets_layered_gpt2.json"
DEFAULT_LAYERNORM_PATH = ROOT / "research_exploration" / "selected_layernorm_rsqrt_targets.json"
DEFAULT_MODEL_DIR = ROOT / "research_exploration" / "models" / "gpt2"
DEFAULT_BERT_GELU_PATH = ROOT / "research_exploration" / "selected_quantized_quadratic_gelu_targets.json"
DEFAULT_BERT_LAYERNORM_PATH = DEFAULT_LAYERNORM_PATH


@dataclass(frozen=True)
class BertEncoderPreset:
    id: str
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    layer_norm_epsilon: float


BERT_ENCODER_PRESETS: dict[str, BertEncoderPreset] = {
    "bert-base": BertEncoderPreset(
        id="bert-base",
        hidden_size=768,
        intermediate_size=3072,
        num_attention_heads=12,
        num_hidden_layers=12,
        layer_norm_epsilon=1e-12,
    ),
    "bert-large": BertEncoderPreset(
        id="bert-large",
        hidden_size=1024,
        intermediate_size=4096,
        num_attention_heads=16,
        num_hidden_layers=24,
        layer_norm_epsilon=1e-12,
    ),
}


def canonical_bert_preset_name(raw: str) -> str:
    value = str(raw).strip().lower()
    aliases = {
        "bert-base": "bert-base",
        "base": "bert-base",
        "bert_large": "bert-large",
        "bert-large": "bert-large",
        "large": "bert-large",
    }
    try:
        return aliases[value]
    except KeyError as exc:
        raise ValueError(f"unsupported BERT preset: {raw}") from exc


def get_bert_preset(raw: str) -> BertEncoderPreset:
    return BERT_ENCODER_PRESETS[canonical_bert_preset_name(raw)]


def build_selected_bert_layernorm_config(path: Path | str, *, hidden_size: int, eps: float) -> dict:
    cfg = dict(load_selected_layernorm_config(Path(path)))
    cfg["hidden_dim"] = int(hidden_size)
    cfg["eps"] = float(eps)
    return cfg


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


def subsetprods_mult_count(bit_width: int) -> int:
    bit_width = int(bit_width)
    if bit_width <= 0:
        return 0
    return (1 << bit_width) - bit_width - 1


def subsetprods_outer_triple_value_count(bit_width: int) -> int:
    bit_width = int(bit_width)
    if bit_width <= 1:
        return 0
    lower_width = (bit_width + 1) // 2
    upper_width = bit_width - lower_width
    lower_nonempty = (1 << lower_width) - 1
    upper_nonempty = (1 << upper_width) - 1
    return (
        subsetprods_outer_triple_value_count(lower_width)
        + subsetprods_outer_triple_value_count(upper_width)
        + lower_nonempty
        + upper_nonempty
        + lower_nonempty * upper_nonempty
    )


@dataclass(frozen=True)
class Metrics:
    rounds: int
    online_bits: int
    preproc_storage_bits: int
    preproc_comm_bits: int = 0

    def __add__(self, other: "Metrics") -> "Metrics":
        return Metrics(
            rounds=int(self.rounds) + int(other.rounds),
            online_bits=int(self.online_bits) + int(other.online_bits),
            preproc_storage_bits=int(self.preproc_storage_bits) + int(other.preproc_storage_bits),
            preproc_comm_bits=int(self.preproc_comm_bits) + int(other.preproc_comm_bits),
        )

    def scale(self, count: int) -> "Metrics":
        return Metrics(
            rounds=int(self.rounds) * int(count),
            online_bits=int(self.online_bits) * int(count),
            preproc_storage_bits=int(self.preproc_storage_bits) * int(count),
            preproc_comm_bits=int(self.preproc_comm_bits) * int(count),
        )


@dataclass(frozen=True)
class ComponentRow:
    component: str
    count: int
    per_call: Metrics
    notes: str

    @property
    def total(self) -> Metrics:
        return self.per_call.scale(self.count)


@dataclass(frozen=True)
class ComboModel:
    seq_len: int
    truncation_mode: str
    linear_mode: str
    ring_bits: int
    layernorm_final_trunc_mode: str
    softmax_refine_trunc_impl: str
    rows: tuple[ComponentRow, ...]
    totals: Metrics


@dataclass(frozen=True)
class BertEncoderModel:
    preset: str
    seq_len: int
    truncation_mode: str
    linear_mode: str
    ring_bits: int
    layernorm_final_trunc_mode: str
    softmax_refine_trunc_impl: str
    rows: tuple[ComponentRow, ...]
    totals: Metrics


@dataclass(frozen=True)
class BertEncoderBenchmarkPoint:
    preset: str
    seq_len: int
    truncation_mode: str
    linear_mode: str
    ring_bits: int
    protocol_rounds: int
    protocol_online_bits: int
    protocol_preproc_storage_bits: int
    protocol_preproc_comm_bits: int
    benchmark_rounds: int
    benchmark_online_bits: int


def ring_bits_for_mode(mode: str) -> int:
    mode = str(mode)
    if mode == "local":
        return 56
    if mode in {"exact", "probabilistic"}:
        return 52
    raise ValueError(f"unsupported truncation mode: {mode}")


def effective_layernorm_final_trunc_mode(mode: str, override: str = "auto") -> str:
    mode = str(mode)
    override = str(override)
    if override == "auto":
        return "probabilistic" if mode == "local" else mode
    if override not in TRUNCATION_MODES:
        raise ValueError(f"unsupported layernorm final truncation mode: {override}")
    return override


def _shape_numel(shape: tuple[int, ...]) -> int:
    out = 1
    for dim in shape:
        out *= int(dim)
    return int(out)


def _digit_widths(total_bits: int, digit_bits: int) -> list[int]:
    widths: list[int] = []
    remaining = int(total_bits)
    while remaining > 0:
        width = min(int(digit_bits), remaining)
        widths.append(width)
        remaining -= width
    return widths


def exact_trunc_digit_bits(trunc_bits: int, digit_bits: int) -> int:
    """Selected exact-mode LTRand digit base for same-ring truncation."""
    trunc_bits = int(trunc_bits)
    if trunc_bits == 12:
        return 3
    if trunc_bits in {7, 15, 18, 24, 25}:
        return 4
    return int(digit_bits)


def causal_attention_entry_count(seq_len: int, *, heads: int = HEADS, batch: int = 1) -> int:
    seq = int(seq_len)
    return int(batch) * int(heads) * seq * (seq + 1) // 2


def prob_trunc_eval(numel: int, ring_bits: int) -> Metrics:
    if int(numel) == 0:
        return Metrics(0, 0, 0, 0)
    return Metrics(
        rounds=1,
        online_bits=int(numel) * int(ring_bits),
        preproc_storage_bits=2 * int(numel) * int(ring_bits),
        preproc_comm_bits=0,
    )


def exact_same_ring_trunc_eval(numel: int, ring_bits: int, trunc_bits: int, digit_bits: int, *, small_ltz_use_b2a: bool) -> Metrics:
    if int(numel) == 0 or int(trunc_bits) == 0:
        return Metrics(0, 0, 0, 0)
    widths = _digit_widths(int(trunc_bits), int(digit_bits))
    t = len(widths)
    b_h = t + 1
    digit_sum = sum(1 << int(width) for width in widths)
    base = int(numel) * ((1 + 2) * int(ring_bits) + int(b_h) * int(digit_sum))
    preproc_comm_bits = ltrand_preproc_comm_eval(
        shape_numel=int(numel),
        trunc_bits=int(trunc_bits),
        digit_bits=int(digit_bits),
        output_ring_bits=int(ring_bits),
        include_small_ltz=True,
        small_ltz_use_b2a=bool(small_ltz_use_b2a),
    )
    preproc_scratch_bits = ltrand_preproc_scratch_eval(
        shape_numel=int(numel),
        trunc_bits=int(trunc_bits),
        digit_bits=int(digit_bits),
        output_ring_bits=int(ring_bits),
        include_small_ltz=True,
        small_ltz_use_b2a=bool(small_ltz_use_b2a),
    )
    if small_ltz_use_b2a:
        return Metrics(
            rounds=3,
            online_bits=int(numel) * (int(ring_bits) + int(b_h) + 1),
            preproc_storage_bits=base + int(numel) * (int(b_h) + (1 << int(b_h)) + 1 + int(ring_bits)) + preproc_scratch_bits,
            preproc_comm_bits=preproc_comm_bits,
        )
    return Metrics(
        rounds=2,
        online_bits=int(numel) * (int(ring_bits) + int(b_h)),
        preproc_storage_bits=base + int(numel) * (int(b_h) + int(ring_bits) * (1 << int(b_h))) + preproc_scratch_bits,
        preproc_comm_bits=preproc_comm_bits,
    )


def exact_reduced_trunc_eval(numel: int, input_ring_bits: int, trunc_bits: int, digit_bits: int, output_ring_bits: int) -> Metrics:
    if int(numel) == 0 or int(trunc_bits) == 0:
        return Metrics(0, 0, 0, 0)
    digit_bits = exact_trunc_digit_bits(trunc_bits, digit_bits)
    widths = _digit_widths(int(trunc_bits), int(digit_bits))
    b_h = len(widths) + 1
    digit_sum = sum(1 << int(width) for width in widths)
    return Metrics(
        rounds=3,
        online_bits=int(numel) * (int(input_ring_bits) + int(b_h) + 1),
        preproc_storage_bits=(
            int(numel) * (int(input_ring_bits) + 2 * int(output_ring_bits) + int(b_h) * int(digit_sum))
            + int(numel) * (int(b_h) + (1 << int(b_h)) + 1 + int(output_ring_bits))
            + ltrand_preproc_scratch_eval(
                shape_numel=int(numel),
                trunc_bits=int(trunc_bits),
                digit_bits=int(digit_bits),
                input_ring_bits=int(input_ring_bits),
                output_ring_bits=int(output_ring_bits),
                include_small_ltz=True,
                small_ltz_use_b2a=True,
            )
        ),
        preproc_comm_bits=ltrand_preproc_comm_eval(
            shape_numel=int(numel),
            trunc_bits=int(trunc_bits),
            digit_bits=int(digit_bits),
            output_ring_bits=int(output_ring_bits),
            include_small_ltz=True,
            small_ltz_use_b2a=True,
        ),
    )


def mode_aware_trunc_eval(
    numel: int,
    ring_bits: int,
    trunc_bits: int,
    digit_bits: int,
    mode: str,
    *,
    small_ltz_use_b2a: bool,
) -> Metrics:
    mode = str(mode)
    if int(numel) == 0 or int(trunc_bits) == 0:
        return Metrics(0, 0, 0, 0)
    if mode == "local":
        return Metrics(0, 0, 0, 0)
    if mode == "probabilistic":
        return prob_trunc_eval(numel, ring_bits)
    if mode == "exact":
        return exact_same_ring_trunc_eval(
            numel,
            ring_bits,
            trunc_bits,
            exact_trunc_digit_bits(trunc_bits, digit_bits),
            small_ltz_use_b2a=True,
        )
    raise ValueError(f"unsupported truncation mode: {mode}")


def beaver_matmul_raw_eval(left_numel: int, right_numel: int, out_numel: int, ring_bits: int) -> Metrics:
    if min(int(left_numel), int(right_numel), int(out_numel), int(ring_bits)) == 0:
        return Metrics(0, 0, 0, 0)
    return Metrics(
        rounds=1,
        online_bits=(int(left_numel) + int(right_numel)) * int(ring_bits),
        preproc_storage_bits=(int(left_numel) + int(right_numel) + int(out_numel)) * int(ring_bits),
        preproc_comm_bits=0,
    )


def model_owner_matmul_raw_eval(left_numel: int, out_numel: int, ring_bits: int) -> Metrics:
    if min(int(left_numel), int(out_numel), int(ring_bits)) == 0:
        return Metrics(0, 0, 0, 0)
    payload_bits = (int(left_numel) + int(out_numel)) * int(ring_bits)
    return Metrics(
        rounds=1,
        online_bits=int(left_numel) * int(ring_bits),
        preproc_storage_bits=payload_bits,
        preproc_comm_bits=payload_bits,
    )


def static_right_matmul_raw_eval(left_numel: int, right_numel: int, out_numel: int, ring_bits: int) -> Metrics:
    if min(int(left_numel), int(right_numel), int(out_numel), int(ring_bits)) == 0:
        return Metrics(0, 0, 0, 0)
    return Metrics(
        rounds=1,
        online_bits=int(left_numel) * int(ring_bits),
        preproc_storage_bits=(int(left_numel) + 2 * int(right_numel) + int(out_numel)) * int(ring_bits),
        preproc_comm_bits=int(right_numel) * int(ring_bits),
    )


def fixed_private_linear_eval(
    left_numel: int,
    right_numel: int,
    out_numel: int,
    *,
    ring_bits: int,
    trunc_mode: str,
    linear_mode: str,
    trunc_bits: int = FRAC_BITS,
) -> Metrics:
    if str(linear_mode) == "model_owner_preproc":
        raw = model_owner_matmul_raw_eval(left_numel, out_numel, ring_bits)
    else:
        raw = static_right_matmul_raw_eval(left_numel, right_numel, out_numel, ring_bits)
        raw = Metrics(
            rounds=raw.rounds,
            online_bits=raw.online_bits,
            preproc_storage_bits=raw.preproc_storage_bits,
            preproc_comm_bits=0,
        )
    trunc = mode_aware_trunc_eval(
        out_numel,
        ring_bits,
        trunc_bits,
        PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        trunc_mode,
        small_ltz_use_b2a=False,
    )
    return raw + trunc


def bert_fixed_private_linear_eval(
    left_numel: int,
    right_numel: int,
    out_numel: int,
    *,
    ring_bits: int,
    trunc_mode: str,
    linear_mode: str,
) -> Metrics:
    if str(linear_mode) == "model_owner_preproc":
        raw = model_owner_matmul_raw_eval(left_numel, out_numel, ring_bits)
    else:
        raw = static_right_matmul_raw_eval(left_numel, right_numel, out_numel, ring_bits)
    trunc = mode_aware_trunc_eval(
        out_numel,
        ring_bits,
        FRAC_BITS,
        PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
        trunc_mode,
        small_ltz_use_b2a=False,
    )
    return raw + trunc


def shared_matmul_with_trunc_eval(
    left_numel: int,
    right_numel: int,
    out_numel: int,
    *,
    ring_bits: int,
    trunc_mode: str,
    trunc_bits: int,
    digit_bits: int,
    small_ltz_use_b2a: bool,
) -> Metrics:
    raw = beaver_matmul_raw_eval(left_numel, right_numel, out_numel, ring_bits)
    trunc = mode_aware_trunc_eval(
        out_numel,
        ring_bits,
        trunc_bits,
        digit_bits,
        trunc_mode,
        small_ltz_use_b2a=small_ltz_use_b2a,
    )
    return raw + trunc


def gelu_formula_metrics(
    *,
    scalar_count: int,
    ring_bits: int,
    compare_ring_bits: int,
    compare_digit_bits: int,
    trunc_mode: str,
    threshold_count: int = 7,
    poly_degree: int = 2,
    trunc_bits: int = 7,
    trunc_digit_bits: int = 7,
) -> Metrics:
    trunc = mode_aware_trunc_eval(
        scalar_count,
        ring_bits,
        trunc_bits=int(trunc_bits),
        digit_bits=int(trunc_digit_bits),
        mode=trunc_mode,
        small_ltz_use_b2a=False,
    )
    interval = shared_outer_stacked_lt_batched_eval(
        scalar_numel=scalar_count,
        threshold_count=int(threshold_count),
        compare_ring_bits=compare_ring_bits,
        compare_digit_bits=compare_digit_bits,
        output_ring_bits=ring_bits,
    )
    if int(poly_degree) <= 1:
        mixed = Metrics(
            rounds=0 if scalar_count == 0 else 1,
            online_bits=2 * scalar_count * ring_bits,
            preproc_storage_bits=3 * scalar_count * ring_bits,
            preproc_comm_bits=0,
        )
    else:
        mixed = Metrics(
            rounds=0 if scalar_count == 0 else 1,
            online_bits=5 * scalar_count * ring_bits,
            preproc_storage_bits=10 * scalar_count * ring_bits,
            preproc_comm_bits=0,
        )
    return trunc + interval + mixed


def gelu_config_poly_degree(gelu_config: dict[str, object]) -> int:
    raw = gelu_config.get("poly_degree")
    if raw is not None:
        return int(raw)
    segments = gelu_config.get("segments", [])
    if segments and all(int(seg.get("coefficients_q12", [0])[0]) == 0 for seg in segments):
        return 1
    return 2


def batched_dot_square_eval(batch_count: int, vec_len: int, ring_bits: int) -> Metrics:
    if int(batch_count) == 0:
        return Metrics(0, 0, 0, 0)
    return Metrics(
        rounds=1,
        online_bits=int(batch_count) * int(vec_len) * int(ring_bits),
        preproc_storage_bits=int(batch_count) * (int(vec_len) + 1) * int(ring_bits),
        preproc_comm_bits=0,
    )


def batched_mul_vector_scalar_vector_eval(batch_count: int, vec_len: int, ring_bits: int) -> Metrics:
    if int(batch_count) == 0:
        return Metrics(0, 0, 0, 0)
    return Metrics(
        rounds=1,
        online_bits=int(batch_count) * ((2 * int(vec_len) * int(ring_bits)) + int(ring_bits)),
        preproc_storage_bits=int(batch_count) * ((6 * int(vec_len) * int(ring_bits)) + int(ring_bits)),
        preproc_comm_bits=0,
    )


def batched_mul_vector_scalar_eval(batch_count: int, vec_len: int, ring_bits: int) -> Metrics:
    if int(batch_count) == 0:
        return Metrics(0, 0, 0, 0)
    return Metrics(
        rounds=1,
        online_bits=int(batch_count) * ((int(vec_len) * int(ring_bits)) + int(ring_bits)),
        preproc_storage_bits=int(batch_count) * ((2 * int(vec_len) * int(ring_bits)) + int(ring_bits)),
        preproc_comm_bits=0,
    )


def shared_outer_stacked_lt_batched_eval(
    *,
    scalar_numel: int,
    threshold_count: int,
    compare_ring_bits: int,
    compare_digit_bits: int,
    output_ring_bits: int,
) -> Metrics:
    if int(scalar_numel) == 0 or int(threshold_count) == 0:
        return Metrics(0, 0, 0, 0)
    widths = _digit_widths(int(compare_ring_bits) - 1, int(compare_digit_bits))
    b_h = len(widths) + 1
    digit_sum = sum(1 << int(width) for width in widths)
    return Metrics(
        rounds=3,
        online_bits=int(scalar_numel) * int(compare_ring_bits) + int(threshold_count) * int(scalar_numel) * int(b_h) + int(threshold_count) * int(scalar_numel),
        preproc_storage_bits=(
            int(scalar_numel) * int(compare_ring_bits)
            + 2 * int(scalar_numel)
            + int(scalar_numel) * int(b_h) * int(digit_sum)
            + int(threshold_count) * int(scalar_numel) * (int(b_h) + (1 << int(b_h)))
            + int(threshold_count) * int(scalar_numel) * (1 + int(output_ring_bits))
            + interval_select_stacked_local_preproc_scratch_eval(
                shape_numel=int(scalar_numel),
                compare_ring_bits=int(compare_ring_bits),
                compare_digit_bits=int(compare_digit_bits),
                threshold_count=int(threshold_count),
            )
        ),
        preproc_comm_bits=interval_select_stacked_local_preproc_comm_eval(
            shape_numel=int(scalar_numel),
            compare_ring_bits=int(compare_ring_bits),
            compare_digit_bits=int(compare_digit_bits),
            threshold_count=int(threshold_count),
        ),
    )


def selected_layernorm_private_eval(
    *,
    vector_count: int,
    ring_bits: int,
    trunc_mode: str,
    final_trunc_mode: str,
    layernorm_config: dict[str, object],
    defer_final_trunc: bool = False,
    center: bool = True,
    fold_affine: bool = False,
) -> Metrics:
    metadata = layernorm_structured_metadata(layernorm_config)
    structured_norm_trunc_mode = "probabilistic" if str(trunc_mode) == "local" else str(trunc_mode)
    mean_tr = (
        mode_aware_trunc_eval(
            vector_count,
            ring_bits,
            int(layernorm_config["mean_inv_frac_bits"]),
            int(layernorm_config["mean_trunc_digit_bits"]),
            trunc_mode,
            small_ltz_use_b2a=False,
        )
        if center
        else Metrics(0, 0, 0, 0)
    )
    dot_square = batched_dot_square_eval(vector_count, int(layernorm_config["hidden_dim"]), ring_bits)
    rsqrt_tr = mode_aware_trunc_eval(
        vector_count,
        ring_bits,
        int(layernorm_config["trunc_bits"]),
        int(layernorm_config["trunc_digit_bits"]),
        trunc_mode,
        small_ltz_use_b2a=False,
    )
    exponent_intervals = shared_outer_stacked_lt_batched_eval(
        scalar_numel=vector_count,
        threshold_count=len(metadata.exponent_thresholds),
        compare_ring_bits=int(metadata.exponent_compare_ring_bits),
        compare_digit_bits=int(metadata.exponent_compare_digit_bits),
        output_ring_bits=ring_bits,
    )
    normalize_mul = Metrics(1, vector_count * 2 * ring_bits, vector_count * 3 * ring_bits, 0)
    normalize_tr = mode_aware_trunc_eval(
        vector_count,
        ring_bits,
        int(metadata.exponent_scale_frac_bits),
        int(metadata.normalize_trunc_digit_bits),
        structured_norm_trunc_mode,
        small_ltz_use_b2a=False,
    )
    norm_intervals = shared_outer_stacked_lt_batched_eval(
        scalar_numel=vector_count,
        threshold_count=len(metadata.norm_thresholds),
        compare_ring_bits=int(metadata.norm_compare_ring_bits),
        compare_digit_bits=int(metadata.norm_compare_digit_bits),
        output_ring_bits=ring_bits,
    )
    coeff_select = Metrics(
        1,
        vector_count * int(metadata.norm_region_count) * 2 * ring_bits,
        vector_count * int(metadata.norm_region_count) * 3 * ring_bits,
        0,
    )
    if fold_affine:
        final_mul = batched_mul_vector_scalar_eval(vector_count, int(layernorm_config["hidden_dim"]), ring_bits)
        final_trunc_bits = FRAC_BITS
    else:
        final_mul = batched_mul_vector_scalar_vector_eval(vector_count, int(layernorm_config["hidden_dim"]), ring_bits)
        final_trunc_bits = 2 * FRAC_BITS
    total = mean_tr + dot_square + rsqrt_tr + exponent_intervals + normalize_mul + normalize_tr + norm_intervals + coeff_select + final_mul
    if not defer_final_trunc:
        total += mode_aware_trunc_eval(
            vector_count * int(layernorm_config["hidden_dim"]),
            ring_bits,
            final_trunc_bits,
            int(layernorm_config["final_trunc_digit_bits"]),
            final_trunc_mode,
            small_ltz_use_b2a=False,
        )
    return total


def selected_rmsnorm_private_eval(
    *,
    vector_count: int,
    ring_bits: int,
    trunc_mode: str,
    final_trunc_mode: str,
    rmsnorm_config: dict[str, object],
    defer_final_trunc: bool = False,
    fold_affine: bool = False,
) -> Metrics:
    return selected_layernorm_private_eval(
        vector_count=vector_count,
        ring_bits=ring_bits,
        trunc_mode=trunc_mode,
        final_trunc_mode=final_trunc_mode,
        layernorm_config=rmsnorm_config,
        defer_final_trunc=defer_final_trunc,
        center=False,
        fold_affine=fold_affine,
    )


def selected_layernorm_public_eval(
    *,
    vector_count: int,
    ring_bits: int,
    trunc_mode: str,
    final_trunc_mode: str,
    layernorm_config: dict[str, object],
    center: bool = True,
) -> Metrics:
    metadata = layernorm_structured_metadata(layernorm_config)
    structured_norm_trunc_mode = "probabilistic" if str(trunc_mode) == "local" else str(trunc_mode)
    mean_tr = (
        mode_aware_trunc_eval(
            vector_count,
            ring_bits,
            int(layernorm_config["mean_inv_frac_bits"]),
            int(layernorm_config["mean_trunc_digit_bits"]),
            trunc_mode,
            small_ltz_use_b2a=False,
        )
        if center
        else Metrics(0, 0, 0, 0)
    )
    dot_square = batched_dot_square_eval(vector_count, int(layernorm_config["hidden_dim"]), ring_bits)
    rsqrt_tr = mode_aware_trunc_eval(
        vector_count,
        ring_bits,
        int(layernorm_config["trunc_bits"]),
        int(layernorm_config["trunc_digit_bits"]),
        trunc_mode,
        small_ltz_use_b2a=False,
    )
    exponent_intervals = shared_outer_stacked_lt_batched_eval(
        scalar_numel=vector_count,
        threshold_count=len(metadata.exponent_thresholds),
        compare_ring_bits=int(metadata.exponent_compare_ring_bits),
        compare_digit_bits=int(metadata.exponent_compare_digit_bits),
        output_ring_bits=ring_bits,
    )
    normalize_mul = Metrics(1, vector_count * 2 * ring_bits, vector_count * 3 * ring_bits, 0)
    normalize_tr = mode_aware_trunc_eval(
        vector_count,
        ring_bits,
        int(metadata.exponent_scale_frac_bits),
        int(metadata.normalize_trunc_digit_bits),
        structured_norm_trunc_mode,
        small_ltz_use_b2a=False,
    )
    norm_intervals = shared_outer_stacked_lt_batched_eval(
        scalar_numel=vector_count,
        threshold_count=len(metadata.norm_thresholds),
        compare_ring_bits=int(metadata.norm_compare_ring_bits),
        compare_digit_bits=int(metadata.norm_compare_digit_bits),
        output_ring_bits=ring_bits,
    )
    coeff_select = Metrics(
        1,
        vector_count * int(metadata.norm_region_count) * 2 * ring_bits,
        vector_count * int(metadata.norm_region_count) * 3 * ring_bits,
        0,
    )
    final_mul = batched_mul_vector_scalar_eval(vector_count, int(layernorm_config["hidden_dim"]), ring_bits)
    final_tr = mode_aware_trunc_eval(
        vector_count * int(layernorm_config["hidden_dim"]),
        ring_bits,
        FRAC_BITS,
        int(layernorm_config["final_trunc_digit_bits"]),
        final_trunc_mode,
        small_ltz_use_b2a=False,
    )
    return mean_tr + dot_square + rsqrt_tr + exponent_intervals + normalize_mul + normalize_tr + norm_intervals + coeff_select + final_mul + final_tr


def _softmax_bucket_threshold_count(row_len: int) -> int:
    max_value = max(1, int(row_len) * (1 << 18))
    count = 0
    current = SOFTMAX_INV_BASE
    while current < max_value:
        count += 1
        current *= SOFTMAX_INV_BASE
    return max(1, count)


def _softmax_bucket_alpha_frac_bits(row_len: int) -> int:
    max_value = max(1, int(row_len) * (1 << 18))
    max_shift_bits = int(math.ceil(math.log2(max_value)))
    return max(0, max_shift_bits - 18)


def selected_softmax_eval(
    *,
    seq_len: int,
    ring_bits: int,
    trunc_mode: str,
    heads: int = HEADS,
    refine_trunc_impl: str = SELECTED_SOFTMAX_REFINE_TRUNC_IMPL,
    causal: bool = False,
) -> Metrics:
    batch = 1
    heads = int(heads)
    seq = int(seq_len)
    if seq <= 0:
        return Metrics(0, 0, 0, 0)
    refine_trunc_impl = canonical_softmax_refine_trunc_impl_name(refine_trunc_impl)
    tensor_numel = causal_attention_entry_count(seq, heads=heads, batch=batch) if bool(causal) else batch * heads * seq * seq
    row_count = batch * heads * seq
    count_ring_bits = max(2, int(math.ceil(math.log2(max(2, seq + 1)))) + 1)
    bucket_thresholds = _softmax_bucket_threshold_count(seq)
    denom_compare_bits = max(2, int((seq * (1 << 18)).bit_length()) + 1)
    alpha_frac_bits = _softmax_bucket_alpha_frac_bits(seq)
    final_shift = 18 + alpha_frac_bits
    if refine_trunc_impl == "legacy_exact":
        refine_tr = exact_reduced_trunc_eval(
            tensor_numel,
            input_ring_bits=20,
            trunc_bits=12,
            digit_bits=4,
            output_ring_bits=8,
        )
    else:
        refine_tr = mode_aware_trunc_eval(
            tensor_numel,
            20,
            12,
            REFINE_TR_DIGIT_BITS,
            trunc_mode,
            small_ltz_use_b2a=False,
        )
    refine_threshold = shared_outer_stacked_lt_batched_eval(
        scalar_numel=tensor_numel,
        threshold_count=SOFTMAX_BUCKET_COUNT,
        compare_ring_bits=8,
        compare_digit_bits=THRESHOLD_SMALL_LTZ_DIGIT_BITS,
        output_ring_bits=count_ring_bits,
    )
    refine_bucket = Metrics(
        rounds=3,
        online_bits=row_count * SOFTMAX_BUCKET_COUNT * (count_ring_bits + 1),
        preproc_storage_bits=(
            row_count * SOFTMAX_BUCKET_COUNT * (count_ring_bits + (1 << count_ring_bits) + 1 + ring_bits)
            + small_ltz_preproc_scratch_eval(
                shape_numel=row_count * SOFTMAX_BUCKET_COUNT,
                compare_ring_bits=count_ring_bits,
                table_ring_bits=1,
            )
        ),
        preproc_comm_bits=small_ltz_preproc_comm_eval(
            shape_numel=row_count * SOFTMAX_BUCKET_COUNT,
            compare_ring_bits=count_ring_bits,
            table_ring_bits=1,
        ),
    )
    exp_batchtr = Metrics(
        rounds=3,
        online_bits=tensor_numel * 26,
        preproc_storage_bits=(
            tensor_numel * (17 + (9 + 3 * 32) + (5 + 4 * 48) + (3 + (1 << 3) + 1 + 9) + (4 + (1 << 4) + 1 + 5))
            + 2 * sign_preproc_scratch_eval(shape_numel=tensor_numel, digit_bit_width=4, compare_ring_bits=3, mask_ring_bits=17)
            + 3 * sign_preproc_scratch_eval(shape_numel=tensor_numel, digit_bit_width=4, compare_ring_bits=4, mask_ring_bits=17)
            + small_ltz_preproc_scratch_eval(shape_numel=tensor_numel, compare_ring_bits=3, table_ring_bits=1)
            + small_ltz_preproc_scratch_eval(shape_numel=tensor_numel, compare_ring_bits=4, table_ring_bits=1)
        ),
        preproc_comm_bits=(
            2
            * sign_preproc_comm_eval(
                shape_numel=tensor_numel,
                digit_bit_width=4,
                compare_ring_bits=3,
            )
            + 3
            * sign_preproc_comm_eval(
                shape_numel=tensor_numel,
                digit_bit_width=4,
                compare_ring_bits=4,
            )
            + small_ltz_preproc_comm_eval(shape_numel=tensor_numel, compare_ring_bits=3, table_ring_bits=1)
            + small_ltz_preproc_comm_eval(shape_numel=tensor_numel, compare_ring_bits=4, table_ring_bits=1)
        ),
    )
    exp_tau_compare = shared_outer_stacked_lt_batched_eval(
        scalar_numel=tensor_numel,
        threshold_count=1,
        compare_ring_bits=9,
        compare_digit_bits=EXP_TAU_COMPARE_DIGIT_BITS,
        output_ring_bits=ring_bits,
    )
    exp_factor_selectors = Metrics(
        rounds=2,
        online_bits=2 * tensor_numel * (4 + (1 << 4)),
        preproc_storage_bits=(
            2 * tensor_numel * (4 + (1 << 4) + (1 << 4) * (1 + ring_bits))
            + 2 * dense_lut_selector_preproc_scratch_eval(shape_numel=tensor_numel, input_ring_bits=4)
        ),
        preproc_comm_bits=2 * dense_lut_selector_preproc_comm_eval(shape_numel=tensor_numel, input_ring_bits=4),
    )
    exp_tau_lut = Metrics(
        rounds=max(exp_tau_compare.rounds, exp_factor_selectors.rounds),
        online_bits=exp_tau_compare.online_bits + exp_factor_selectors.online_bits,
        preproc_storage_bits=exp_tau_compare.preproc_storage_bits + exp_factor_selectors.preproc_storage_bits,
        preproc_comm_bits=exp_tau_compare.preproc_comm_bits + exp_factor_selectors.preproc_comm_bits,
    )
    exp_mul = Metrics(1, 2 * tensor_numel * ring_bits, 3 * tensor_numel * ring_bits, 0)
    exp_tr = mode_aware_trunc_eval(
        tensor_numel,
        ring_bits,
        18,
        EXP_BRANCH_DIGIT_BITS,
        trunc_mode,
        small_ltz_use_b2a=True,
    )
    exp_keep = Metrics(1, 2 * tensor_numel * ring_bits, 3 * tensor_numel * ring_bits, 0)
    inv_bucket = shared_outer_stacked_lt_batched_eval(
        scalar_numel=row_count,
        threshold_count=bucket_thresholds,
        compare_ring_bits=denom_compare_bits,
        compare_digit_bits=DENOM_BUCKET_DIGIT_BITS,
        output_ring_bits=ring_bits,
    )
    mantissa_mul = Metrics(1, 2 * row_count * ring_bits, 3 * row_count * ring_bits, 0)
    mantissa_tr = mode_aware_trunc_eval(
        row_count,
        ring_bits,
        alpha_frac_bits,
        DENOM_MANTISSA_TR_DIGIT_BITS,
        trunc_mode,
        small_ltz_use_b2a=False,
    )
    affine_tr = mode_aware_trunc_eval(
        row_count,
        ring_bits,
        18,
        DENOM_MANTISSA_TR_DIGIT_BITS,
        trunc_mode,
        small_ltz_use_b2a=False,
    )
    final_mul3 = Metrics(1, 3 * tensor_numel * ring_bits, 7 * tensor_numel * ring_bits, 0)
    final_tr = mode_aware_trunc_eval(
        tensor_numel,
        ring_bits,
        final_shift,
        FINAL_TRUNC_DIGIT_BITS,
        trunc_mode,
        small_ltz_use_b2a=True,
    )
    if refine_trunc_impl == "legacy_exact":
        inverse_eval = inv_bucket + mantissa_mul + mantissa_tr + affine_tr
    else:
        inverse_eval = inv_bucket + mantissa_mul + mantissa_tr + affine_tr
    return (
        refine_tr
        + refine_threshold
        + refine_bucket
        + exp_batchtr
        + exp_tau_lut
        + exp_mul
        + exp_tr
        + exp_keep
        + inverse_eval
        + final_mul3
        + final_tr
    )


def _component_from_prefix(prefix: str) -> str:
    key = str(prefix)
    if "/ln1/" in key:
        return "LayerNorm (attn pre)"
    if "/ln2/" in key:
        return "LayerNorm (mlp pre)"
    if "/ln_f/" in key or key.startswith("gpt2/ln_f/"):
        return "Final LayerNorm"
    if "/gelu/" in key:
        return "GeLU"
    if "/softmax/" in key:
        return "Softmax square"
    raise ValueError(f"unmapped preprocessing prefix: {prefix}")


def _ltrand_preproc_comm_bits(spec) -> int:
    widths = _digit_widths(int(spec.trunc_bits), int(spec.digit_bits))
    compare_ring_bits = len(widths) + 1
    shape_numel = _shape_numel(tuple(spec.shape))
    total = 0
    for width in widths:
        total += shape_numel * subsetprods_open_count(int(width)) * compare_ring_bits
    if bool(spec.include_small_ltz):
        table_ring_bits = 1 if bool(spec.small_ltz_use_b2a) else int(spec.output_ring_bits)
        total += shape_numel * subsetprods_open_count(compare_ring_bits) * int(table_ring_bits)
    return int(total)


def _small_ltz_preproc_comm_bits(spec) -> int:
    return int(
        _shape_numel(tuple(spec.shape))
        * subsetprods_open_count(int(spec.compare_ring_bits))
        * int(spec.table_ring_bits)
    )


def _dense_lut_preproc_comm_bits(spec) -> int:
    payload_numel = _shape_numel(tuple(spec.values_fp.shape[:-1]))
    return int(
        _shape_numel(tuple(spec.shape))
        * payload_numel
        * subsetprods_open_count(int(spec.input_ring_bits))
        * int(spec.output_ring_bits)
    )


def _sign_preproc_comm_bits(spec) -> int:
    subsetprods_spec = spec.subsetprods_spec
    return int(
        _shape_numel(tuple(subsetprods_spec.shape))
        * subsetprods_open_count(int(subsetprods_spec.digit_bit_width))
        * int(subsetprods_spec.compare_ring_bits)
    )


def ltrand_preproc_comm_eval(
    *,
    shape_numel: int,
    trunc_bits: int,
    digit_bits: int,
    output_ring_bits: int,
    include_small_ltz: bool,
    small_ltz_use_b2a: bool,
) -> int:
    widths = _digit_widths(int(trunc_bits), int(digit_bits))
    compare_ring_bits = len(widths) + 1
    total = 0
    for width in widths:
        total += int(shape_numel) * subsetprods_open_count(int(width)) * compare_ring_bits
    if include_small_ltz:
        table_ring_bits = 1 if bool(small_ltz_use_b2a) else int(output_ring_bits)
        total += int(shape_numel) * subsetprods_open_count(compare_ring_bits) * table_ring_bits
    return int(total)


def ltrand_preproc_scratch_eval(
    *,
    shape_numel: int,
    trunc_bits: int,
    digit_bits: int,
    output_ring_bits: int,
    input_ring_bits: int | None = None,
    include_small_ltz: bool,
    small_ltz_use_b2a: bool,
) -> int:
    widths = _digit_widths(int(trunc_bits), int(digit_bits))
    compare_ring_bits = len(widths) + 1
    mask_ring_bits = int(output_ring_bits) if input_ring_bits is None else int(input_ring_bits)
    total = int(shape_numel) * (mask_ring_bits + 2 * int(output_ring_bits))
    for width in widths:
        total += subsetprods_preproc_scratch_eval(
            shape_numel=int(shape_numel),
            bit_width=int(width),
            mask_ring_bits=mask_ring_bits,
            output_ring_bits=compare_ring_bits,
        )
    if include_small_ltz:
        table_ring_bits = 1 if bool(small_ltz_use_b2a) else int(output_ring_bits)
        total += subsetprods_preproc_scratch_eval(
            shape_numel=int(shape_numel),
            bit_width=compare_ring_bits,
            mask_ring_bits=compare_ring_bits,
            output_ring_bits=table_ring_bits,
        )
    return int(total)


def subsetprods_leaf_preproc_storage_eval(
    *,
    shape_numel: int,
    bit_width: int,
    mask_ring_bits: int,
    output_ring_bits: int,
) -> int:
    leaf_bits = int(shape_numel) * int(bit_width) * int(output_ring_bits)
    if int(mask_ring_bits) != int(output_ring_bits):
        leaf_bits += int(shape_numel) * int(bit_width) * int(mask_ring_bits)
    return int(leaf_bits)


def subsetprods_preproc_scratch_eval(
    *,
    shape_numel: int,
    bit_width: int,
    mask_ring_bits: int,
    output_ring_bits: int,
) -> int:
    return int(
        subsetprods_leaf_preproc_storage_eval(
            shape_numel=int(shape_numel),
            bit_width=int(bit_width),
            mask_ring_bits=int(mask_ring_bits),
            output_ring_bits=int(output_ring_bits),
        )
        + int(shape_numel) * subsetprods_outer_triple_value_count(int(bit_width)) * int(output_ring_bits)
    )


def small_ltz_preproc_comm_eval(*, shape_numel: int, compare_ring_bits: int, table_ring_bits: int) -> int:
    return int(shape_numel) * subsetprods_open_count(int(compare_ring_bits)) * int(table_ring_bits)


def small_ltz_preproc_scratch_eval(*, shape_numel: int, compare_ring_bits: int, table_ring_bits: int) -> int:
    return subsetprods_preproc_scratch_eval(
        shape_numel=int(shape_numel),
        bit_width=int(compare_ring_bits),
        mask_ring_bits=int(compare_ring_bits),
        output_ring_bits=int(table_ring_bits),
    )


def dense_lut_preproc_comm_eval(*, shape_numel: int, input_ring_bits: int, output_ring_bits: int, payload_numel: int = 1) -> int:
    # Subset-products are opened once for the masked input index; all public payload
    # vectors are derived locally from that same opened bundle.
    _ = payload_numel
    return int(shape_numel) * subsetprods_open_count(int(input_ring_bits)) * int(output_ring_bits)


def dense_lut_preproc_scratch_eval(*, shape_numel: int, input_ring_bits: int, output_ring_bits: int, payload_numel: int = 1) -> int:
    _ = payload_numel
    return subsetprods_preproc_scratch_eval(
        shape_numel=int(shape_numel),
        bit_width=int(input_ring_bits),
        mask_ring_bits=int(input_ring_bits),
        output_ring_bits=int(output_ring_bits),
    )


def dense_lut_selector_preproc_comm_eval(*, shape_numel: int, input_ring_bits: int) -> int:
    return int(shape_numel) * subsetprods_open_count(int(input_ring_bits))


def dense_lut_selector_preproc_scratch_eval(*, shape_numel: int, input_ring_bits: int) -> int:
    return subsetprods_preproc_scratch_eval(
        shape_numel=int(shape_numel),
        bit_width=int(input_ring_bits),
        mask_ring_bits=int(input_ring_bits),
        output_ring_bits=1,
    )


def sign_preproc_comm_eval(*, shape_numel: int, digit_bit_width: int, compare_ring_bits: int) -> int:
    return int(shape_numel) * subsetprods_open_count(int(digit_bit_width)) * int(compare_ring_bits)


def sign_preproc_scratch_eval(
    *,
    shape_numel: int,
    digit_bit_width: int,
    compare_ring_bits: int,
    mask_ring_bits: int | None = None,
) -> int:
    return subsetprods_preproc_scratch_eval(
        shape_numel=int(shape_numel),
        bit_width=int(digit_bit_width),
        mask_ring_bits=int(compare_ring_bits) if mask_ring_bits is None else int(mask_ring_bits),
        output_ring_bits=int(compare_ring_bits),
    )


def interval_select_stacked_local_preproc_comm_eval(
    *,
    shape_numel: int,
    compare_ring_bits: int,
    compare_digit_bits: int,
    threshold_count: int,
) -> int:
    helper_ring_bits = len(_digit_widths(int(compare_ring_bits) - 1, int(compare_digit_bits))) + 1
    compare_outer = ltrand_preproc_comm_eval(
        shape_numel=int(shape_numel),
        trunc_bits=int(compare_ring_bits) - 1,
        digit_bits=int(compare_digit_bits),
        output_ring_bits=1,
        include_small_ltz=False,
        small_ltz_use_b2a=False,
    )
    helpers = int(threshold_count) * small_ltz_preproc_comm_eval(
        shape_numel=int(shape_numel),
        compare_ring_bits=helper_ring_bits,
        table_ring_bits=1,
    )
    return int(compare_outer + helpers)


def interval_select_stacked_local_preproc_scratch_eval(
    *,
    shape_numel: int,
    compare_ring_bits: int,
    compare_digit_bits: int,
    threshold_count: int,
) -> int:
    helper_ring_bits = len(_digit_widths(int(compare_ring_bits) - 1, int(compare_digit_bits))) + 1
    compare_outer = ltrand_preproc_scratch_eval(
        shape_numel=int(shape_numel),
        trunc_bits=int(compare_ring_bits) - 1,
        digit_bits=int(compare_digit_bits),
        input_ring_bits=int(compare_ring_bits),
        output_ring_bits=1,
        include_small_ltz=False,
        small_ltz_use_b2a=False,
    )
    helpers = int(threshold_count) * small_ltz_preproc_scratch_eval(
        shape_numel=int(shape_numel),
        compare_ring_bits=helper_ring_bits,
        table_ring_bits=1,
    )
    return int(compare_outer + helpers)


def gelu_local_preproc_comm_eval(*, scalar_count: int, compare_ring_bits: int, compare_digit_bits: int) -> int:
    return interval_select_stacked_local_preproc_comm_eval(
        shape_numel=int(scalar_count),
        compare_ring_bits=int(compare_ring_bits),
        compare_digit_bits=int(compare_digit_bits),
        threshold_count=7,
    )


def layernorm_local_preproc_comm_eval(*, vector_count: int, compare_ring_bits: int, compare_digit_bits: int, threshold_count: int) -> int:
    return interval_select_stacked_local_preproc_comm_eval(
        shape_numel=int(vector_count),
        compare_ring_bits=int(compare_ring_bits),
        compare_digit_bits=int(compare_digit_bits),
        threshold_count=int(threshold_count),
    )


def softmax_local_preproc_comm_eval(
    *,
    seq_len: int,
    ring_bits: int,
    refine_trunc_impl: str = SELECTED_SOFTMAX_REFINE_TRUNC_IMPL,
) -> int:
    return int(
        selected_softmax_eval(
            seq_len=int(seq_len),
            ring_bits=int(ring_bits),
            trunc_mode="local",
            refine_trunc_impl=refine_trunc_impl,
        ).preproc_comm_bits
    )


@lru_cache(maxsize=4)
def local_preproc_comm_by_component(seq_len: int) -> dict[str, int]:
    if int(seq_len) not in LOCAL_SUPPORTED_SEQ_LENS:
        raise ValueError(f"local preproc communication is only validated for seq_len in {LOCAL_SUPPORTED_SEQ_LENS}")
    model = build_combo_model(
        seq_len=int(seq_len),
        truncation_mode="local",
        linear_mode="secret_shared",
        softmax_refine_trunc_impl=SELECTED_SOFTMAX_REFINE_TRUNC_IMPL,
    )
    out: dict[str, int] = {}
    gelu_total = 0
    for row in model.rows:
        if row.component.startswith("GeLU"):
            gelu_total += int(row.total.preproc_comm_bits)
            continue
        if row.component in {"LayerNorm (attn pre)", "LayerNorm (mlp pre)", "Final LayerNorm", "Softmax square"}:
            out[row.component] = int(row.total.preproc_comm_bits)
    out["GeLU"] = int(gelu_total)
    return out


def _run_threaded_probe(setup_fn, party_fn):
    try:
        import crypten
        from crypten.config import cfg
    except ModuleNotFoundError:  # pragma: no cover
        sys.path.insert(0, str(ROOT / "CrypTen"))
        import crypten  # type: ignore
        from crypten.config import cfg  # type: ignore

    tmpdir = Path(tempfile.mkdtemp(prefix="current-protocol-workbook-"))
    exc_q: queue.Queue = queue.Queue()
    result_q: queue.Queue = queue.Queue()
    try:
        dealer = setup_fn()
        dealer.save(tmpdir)

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, 2)
                result_q.put((rank, party_fn(rank, tmpdir)))
            except Exception:
                exc_q.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if not exc_q.empty():
            exc_type, exc, tb = exc_q.get()
            raise exc.with_traceback(tb)
        results = [result_q.get() for _ in range(2)]
        results.sort(key=lambda item: item[0])
        return results[0][1]
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _probe_gelu_per_scalar(mode: str, compare_ring_bits: int) -> Metrics:
    import torch

    from real_mpc_code.offline_dealer import OfflineDealer
    from real_mpc_code.protocols import pi_gelu_selected_q5_k6, preload_selected_gelu_q5_k6
    from real_mpc_code.runtime import PreprocCache, RealMPCSession

    default_gelu, _layer_map = _load_selected_gelu_bundle(DEFAULT_GELU_PATH)
    gelu_config = dict(default_gelu)
    gelu_config["compare_ring_bits"] = int(compare_ring_bits)
    x_plain = torch.tensor([[[-3.75, -2.125, -0.5, 0.0, 0.75, 1.5, 3.25]]], dtype=torch.float32)
    x_encoded = torch.round(x_plain * (1 << FRAC_BITS)).to(torch.int64)
    ring_bits = ring_bits_for_mode(mode)

    def _setup() -> OfflineDealer:
        dealer = OfflineDealer(world_size=2, frac_bits=FRAC_BITS, total_bits=ring_bits, seed=1337)
        dealer.add_shared_tensor("input/x", x_encoded, ring_bits=ring_bits)
        preload_selected_gelu_q5_k6(dealer, shape=tuple(x_encoded.shape), gelu_config=gelu_config, prefix="gelu", ring_bits=ring_bits, frac_bits=FRAC_BITS)
        return dealer

    def _party(rank: int, tmpdir: Path) -> dict:
        session = RealMPCSession(frac_bits=FRAC_BITS, total_bits=ring_bits, preproc_cache=PreprocCache.load(tmpdir, rank), truncation_mode=mode)
        x = session.share_from_cache("input/x", frac_bits=FRAC_BITS, ring_bits=ring_bits, count_preproc=False)
        out = pi_gelu_selected_q5_k6(session, x, gelu_config=gelu_config, prefix="gelu")
        report = session.cost_report()
        out.reveal_encoded()
        return report

    report = _run_threaded_probe(_setup, _party)
    count = int(x_encoded.numel())
    return Metrics(
        rounds=int(report["online_rounds"]),
        online_bits=int(report["online_bits_per_party"]) // count,
        preproc_storage_bits=int(report["preproc_logical_bits_per_party"]) // count,
        preproc_comm_bits=0,
    )


def _probe_layernorm_per_vector(mode: str, final_mode: str) -> Metrics:
    import torch

    from real_mpc_code.offline_dealer import OfflineDealer
    from real_mpc_code.protocols import pi_layer_norm_selected, preload_selected_layernorm
    from real_mpc_code.runtime import PreprocCache, RealMPCSession

    layernorm_config = load_selected_layernorm_config(DEFAULT_LAYERNORM_PATH)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(91)
    x_plain = torch.randn((1, 1, int(layernorm_config["hidden_dim"])), generator=gen, dtype=torch.float32)
    gamma_plain = torch.randn((int(layernorm_config["hidden_dim"]),), generator=gen, dtype=torch.float32)
    beta_plain = torch.randn((int(layernorm_config["hidden_dim"]),), generator=gen, dtype=torch.float32)
    x_encoded = torch.round(x_plain * (1 << FRAC_BITS)).to(torch.int64)
    gamma_encoded = torch.round(gamma_plain * (1 << FRAC_BITS)).to(torch.int64)
    beta_encoded = torch.round(beta_plain * (1 << FRAC_BITS)).to(torch.int64)
    ring_bits = ring_bits_for_mode(mode)

    def _setup() -> OfflineDealer:
        dealer = OfflineDealer(world_size=2, frac_bits=FRAC_BITS, total_bits=ring_bits, seed=5151)
        dealer.add_shared_tensor("input/x", x_encoded, ring_bits=ring_bits)
        dealer.add_shared_tensor("model/gamma", gamma_encoded, ring_bits=ring_bits)
        dealer.add_shared_tensor("model/beta", beta_encoded, ring_bits=ring_bits)
        previous = os.environ.get("ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE")
        os.environ["ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE"] = str(final_mode)
        try:
            preload_selected_layernorm(dealer, shape=tuple(x_encoded.shape), layernorm_config=layernorm_config, prefix="layernorm", ring_bits=ring_bits, frac_bits=FRAC_BITS)
        finally:
            if previous is None:
                os.environ.pop("ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE", None)
            else:
                os.environ["ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE"] = previous
        return dealer

    def _party(rank: int, tmpdir: Path) -> dict:
        previous = os.environ.get("ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE")
        os.environ["ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE"] = str(final_mode)
        try:
            session = RealMPCSession(frac_bits=FRAC_BITS, total_bits=ring_bits, preproc_cache=PreprocCache.load(tmpdir, rank), truncation_mode=mode)
            x = session.share_from_cache("input/x", frac_bits=FRAC_BITS, ring_bits=ring_bits, count_preproc=False)
            gamma = session.share_from_cache("model/gamma", frac_bits=FRAC_BITS, ring_bits=ring_bits, count_preproc=False)
            beta = session.share_from_cache("model/beta", frac_bits=FRAC_BITS, ring_bits=ring_bits, count_preproc=False)
            out = pi_layer_norm_selected(session, x, gamma, beta, layernorm_config=layernorm_config, prefix="layernorm", eps=float(layernorm_config["eps"]))
            report = session.cost_report()
            out.reveal_encoded()
            return report
        finally:
            if previous is None:
                os.environ.pop("ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE", None)
            else:
                os.environ["ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE"] = previous

    report = _run_threaded_probe(_setup, _party)
    return Metrics(
        rounds=int(report["online_rounds"]),
        online_bits=int(report["online_bits_per_party"]),
        preproc_storage_bits=int(report["preproc_logical_bits_per_party"]),
        preproc_comm_bits=0,
    )


def _probe_softmax_per_call(mode: str, seq_len: int) -> Metrics:
    import torch

    from real_mpc_code.offline_dealer import OfflineDealer
    from real_mpc_code.radix_softmax import RealRadixSoftmaxConfig, SOFTMAX_MODE_BASELINE, pi_active_radix_softmax_causal_square, preload_active_radix_softmax
    from real_mpc_code.runtime import PreprocCache, RealMPCSession

    ring_bits = ring_bits_for_mode(mode)
    previous_softmax = os.environ.get("ACTFUNCTION_SOFTMAX_MODE")
    os.environ["ACTFUNCTION_SOFTMAX_MODE"] = SOFTMAX_MODE_BASELINE
    config = RealRadixSoftmaxConfig.default(device="cpu")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(7)
    scores_plain = 2.0 * torch.randn((1, 1, int(seq_len), int(seq_len)), generator=gen, dtype=torch.float32)
    scores_encoded = torch.round(scores_plain * (1 << FRAC_BITS)).to(torch.int64)

    def _setup() -> OfflineDealer:
        dealer = OfflineDealer(world_size=2, frac_bits=FRAC_BITS, total_bits=ring_bits, seed=2027)
        dealer.add_shared_tensor("input/scores", scores_encoded, ring_bits=ring_bits)
        preload_active_radix_softmax(dealer, shape=tuple(scores_encoded.shape), config=config, prefix="softmax_square")
        return dealer

    def _party(rank: int, tmpdir: Path) -> dict:
        session = RealMPCSession(frac_bits=FRAC_BITS, total_bits=ring_bits, preproc_cache=PreprocCache.load(tmpdir, rank), truncation_mode=mode)
        scores = session.share_from_cache("input/scores", frac_bits=FRAC_BITS, ring_bits=ring_bits, count_preproc=False)
        out = pi_active_radix_softmax_causal_square(session, scores, config=config, prefix="softmax_square")
        report = session.cost_report()
        out.reveal_encoded()
        return report

    try:
        report = _run_threaded_probe(_setup, _party)
    finally:
        if previous_softmax is None:
            os.environ.pop("ACTFUNCTION_SOFTMAX_MODE", None)
        else:
            os.environ["ACTFUNCTION_SOFTMAX_MODE"] = previous_softmax
    return Metrics(
        rounds=int(report["online_rounds"]),
        online_bits=int(report["online_bits_per_party"]) * HEADS,
        preproc_storage_bits=int(report["preproc_logical_bits_per_party"]) * HEADS,
        preproc_comm_bits=0,
    )


@lru_cache(maxsize=1)
def gelu_layer_compare_counts() -> dict[int, int]:
    default_gelu, layer_map = _load_selected_gelu_bundle(DEFAULT_GELU_PATH)
    counts: dict[int, int] = {}
    for layer_idx in range(LAYERS):
        cfg = dict(default_gelu)
        cfg.update(layer_map.get(layer_idx, {}))
        bits = int(cfg["compare_ring_bits"])
        counts[bits] = counts.get(bits, 0) + 1
    return counts


@lru_cache(maxsize=32)
def probed_nonlinear_constants(mode: str, seq_len: int, final_ln_mode: str) -> dict[str, object]:
    if int(seq_len) not in LOCAL_SUPPORTED_SEQ_LENS:
        raise ValueError(f"validated probe constants currently support seq_len in {LOCAL_SUPPORTED_SEQ_LENS}")
    layernorm = _probe_layernorm_per_vector(mode, final_ln_mode)
    softmax = _probe_softmax_per_call(mode, int(seq_len))
    gelu_groups = {
        int(compare_ring_bits): _probe_gelu_per_scalar(mode, int(compare_ring_bits))
        for compare_ring_bits in gelu_layer_compare_counts()
    }
    return {
        "layernorm_private_per_vector": layernorm,
        "softmax_per_call": softmax,
        "gelu_per_scalar_by_compare_bits": gelu_groups,
    }


def build_combo_model(
    *,
    seq_len: int,
    truncation_mode: str,
    linear_mode: str,
    output_positions: int = 1,
    layernorm_final_trunc_override: str = "auto",
    softmax_refine_trunc_impl: str = SELECTED_SOFTMAX_REFINE_TRUNC_IMPL,
) -> ComboModel:
    seq_len = int(seq_len)
    truncation_mode = str(truncation_mode)
    linear_mode = str(linear_mode)
    if seq_len not in LOCAL_SUPPORTED_SEQ_LENS:
        raise ValueError(f"workbook currently validates seq_len in {LOCAL_SUPPORTED_SEQ_LENS}")
    if truncation_mode not in TRUNCATION_MODES:
        raise ValueError(f"unsupported truncation mode: {truncation_mode}")
    if linear_mode not in LINEAR_MODES:
        raise ValueError(f"unsupported linear mode: {linear_mode}")
    softmax_refine_trunc_impl = canonical_softmax_refine_trunc_impl_name(softmax_refine_trunc_impl)

    ring_bits = ring_bits_for_mode(truncation_mode)
    final_ln_mode = effective_layernorm_final_trunc_mode(truncation_mode, layernorm_final_trunc_override)
    output_positions = int(output_positions)
    vector_count = seq_len
    default_gelu, _layer_map = _load_selected_gelu_bundle(DEFAULT_GELU_PATH)
    gelu_group_counts = gelu_layer_compare_counts()
    layernorm_config = load_selected_layernorm_config(DEFAULT_LAYERNORM_PATH)
    defer_inner_layernorm_final_trunc = truncation_mode == "local"
    norm_affine_fusion = True
    inner_linear_trunc_bits = (2 if norm_affine_fusion else 3) * FRAC_BITS if defer_inner_layernorm_final_trunc else FRAC_BITS
    layernorm_vec = selected_layernorm_private_eval(
        vector_count=vector_count,
        ring_bits=ring_bits,
        trunc_mode=truncation_mode,
        final_trunc_mode=final_ln_mode,
        layernorm_config=layernorm_config,
        defer_final_trunc=defer_inner_layernorm_final_trunc,
        fold_affine=norm_affine_fusion,
    )
    softmax_call = selected_softmax_eval(
        seq_len=seq_len,
        ring_bits=ring_bits,
        trunc_mode=truncation_mode,
        refine_trunc_impl=softmax_refine_trunc_impl,
        causal=True,
    )
    attention_scores_numel = causal_attention_entry_count(seq_len)

    rows: list[ComponentRow] = [
        ComponentRow(
            component="LayerNorm (attn pre)",
            count=LAYERS,
            per_call=layernorm_vec,
            notes=(
                "Selected structured LayerNorm; affine parameters are folded into the following QKV projection."
                if defer_inner_layernorm_final_trunc
                else f"Selected structured LayerNorm with affine parameters folded into the following QKV projection; final truncation follows {final_ln_mode}."
            ),
        ),
        ComponentRow(
            component="QKV projection",
            count=LAYERS,
            per_call=fixed_private_linear_eval(
                seq_len * HIDDEN_DIM,
                HIDDEN_DIM * (3 * HIDDEN_DIM),
                seq_len * (3 * HIDDEN_DIM),
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
            notes=f"Private fixed-weight linear using {linear_mode}.",
        ),
        ComponentRow(
            component="Attention scores",
            count=LAYERS,
            per_call=shared_matmul_with_trunc_eval(
                HEADS * seq_len * HEAD_DIM,
                HEADS * HEAD_DIM * seq_len,
                attention_scores_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                trunc_bits=24,
                digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
                small_ltz_use_b2a=True,
            ),
            notes="Secret QK^T matmul with public causal packing before the public scale truncation.",
        ),
        ComponentRow(
            component="Softmax square",
            count=LAYERS,
            per_call=softmax_call,
            notes="Selected radix softmax over public causal entries.",
        ),
        ComponentRow(
            component="Attention @ V",
            count=LAYERS,
            per_call=shared_matmul_with_trunc_eval(
                attention_scores_numel,
                HEADS * seq_len * HEAD_DIM,
                HEADS * seq_len * HEAD_DIM,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                trunc_bits=FRAC_BITS,
                digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
                small_ltz_use_b2a=True,
            ),
            notes="Secret P@V matmul with public causal-packed probability entries and mode-aware Q12 truncation.",
        ),
        ComponentRow(
            component="Attention output projection",
            count=LAYERS,
            per_call=fixed_private_linear_eval(
                seq_len * HIDDEN_DIM,
                HIDDEN_DIM * HIDDEN_DIM,
                seq_len * HIDDEN_DIM,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
                trunc_bits=inner_linear_trunc_bits,
            ),
            notes=f"Private fixed-weight linear using {linear_mode}.",
        ),
        ComponentRow(
            component="LayerNorm (mlp pre)",
            count=LAYERS,
            per_call=layernorm_vec,
            notes=(
                "Selected structured LayerNorm; affine parameters are folded into the following MLP up projection."
                if defer_inner_layernorm_final_trunc
                else f"Selected structured LayerNorm with affine parameters folded into the following MLP up projection; final truncation follows {final_ln_mode}."
            ),
        ),
        ComponentRow(
            component="MLP up projection",
            count=LAYERS,
            per_call=fixed_private_linear_eval(
                seq_len * HIDDEN_DIM,
                HIDDEN_DIM * FFN_DIM,
                seq_len * FFN_DIM,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
                trunc_bits=inner_linear_trunc_bits,
            ),
            notes=f"Private fixed-weight linear using {linear_mode}.",
        ),
    ]
    for compare_bits, count in sorted(gelu_group_counts.items()):
        per_call = gelu_formula_metrics(
            scalar_count=seq_len * FFN_DIM,
            ring_bits=ring_bits,
            compare_ring_bits=int(compare_bits),
            compare_digit_bits=6,
            trunc_mode=truncation_mode,
            threshold_count=len(default_gelu["breakpoints_code"]),
            poly_degree=gelu_config_poly_degree(default_gelu),
            trunc_bits=int(default_gelu["trunc_bits"]),
            trunc_digit_bits=int(default_gelu["trunc_digit_bits_direct"]),
        )
        rows.append(
            ComponentRow(
                component=f"GeLU (compare ring {int(compare_bits)})",
                count=int(count),
                per_call=per_call,
                notes=f"Layered selected GeLU group with compare_ring_bits={int(compare_bits)}.",
            )
        )
    rows.extend(
        [
            ComponentRow(
                component="MLP down projection",
                count=LAYERS,
                per_call=fixed_private_linear_eval(
                    seq_len * FFN_DIM,
                    FFN_DIM * HIDDEN_DIM,
                    seq_len * HIDDEN_DIM,
                    ring_bits=ring_bits,
                    trunc_mode=truncation_mode,
                    linear_mode=linear_mode,
                ),
                notes=f"Private fixed-weight linear using {linear_mode}.",
            ),
            ComponentRow(
                component="Final LayerNorm",
                count=1,
                per_call=selected_layernorm_private_eval(
                    vector_count=vector_count,
                    ring_bits=ring_bits,
                    trunc_mode=truncation_mode,
                    final_trunc_mode=final_ln_mode,
                    layernorm_config=layernorm_config,
                    fold_affine=norm_affine_fusion,
                ),
                notes=f"Final LayerNorm with affine parameters folded into the LM head; effective final truncation mode {final_ln_mode}.",
            ),
            ComponentRow(
                component="LM head",
                count=1,
                per_call=fixed_private_linear_eval(
                    output_positions * HIDDEN_DIM,
                    HIDDEN_DIM * VOCAB_SIZE,
                    output_positions * VOCAB_SIZE,
                    ring_bits=ring_bits,
                    trunc_mode=truncation_mode,
                    linear_mode=linear_mode,
                ),
                notes=f"Private fixed-weight LM head using {linear_mode}.",
            ),
        ]
    )

    totals = Metrics(
        rounds=sum(row.total.rounds for row in rows),
        online_bits=sum(row.total.online_bits for row in rows),
        preproc_storage_bits=sum(row.total.preproc_storage_bits for row in rows),
        preproc_comm_bits=sum(row.total.preproc_comm_bits for row in rows),
    )
    return ComboModel(
        seq_len=seq_len,
        truncation_mode=truncation_mode,
        linear_mode=linear_mode,
        ring_bits=ring_bits,
        layernorm_final_trunc_mode=final_ln_mode,
        softmax_refine_trunc_impl=softmax_refine_trunc_impl,
        rows=tuple(rows),
        totals=totals,
    )


def bert_ring_bits_for_mode(mode: str) -> int:
    mode = str(mode)
    if mode == "local":
        return BERT_LOCAL_RING_BITS
    return ring_bits_for_mode(mode)


def build_bert_encoder_model(
    *,
    preset: str,
    seq_len: int,
    truncation_mode: str,
    linear_mode: str,
    ring_bits_override: int | None = None,
    layernorm_final_trunc_mode: str = "mode_aware",
    softmax_refine_trunc_impl: str = SELECTED_SOFTMAX_REFINE_TRUNC_IMPL,
) -> BertEncoderModel:
    seq_len = int(seq_len)
    truncation_mode = str(truncation_mode)
    linear_mode = str(linear_mode)
    if truncation_mode not in TRUNCATION_MODES:
        raise ValueError(f"unsupported truncation mode: {truncation_mode}")
    if linear_mode not in LINEAR_MODES:
        raise ValueError(f"unsupported linear mode: {linear_mode}")
    softmax_refine_trunc_impl = canonical_softmax_refine_trunc_impl_name(softmax_refine_trunc_impl)

    spec = get_bert_preset(preset)
    ring_bits = int(ring_bits_override) if ring_bits_override is not None else bert_ring_bits_for_mode(truncation_mode)
    if layernorm_final_trunc_mode == "mode_aware":
        final_ln_mode = truncation_mode
    else:
        final_ln_mode = effective_layernorm_final_trunc_mode(truncation_mode, layernorm_final_trunc_mode)

    layernorm_config = build_selected_bert_layernorm_config(
        DEFAULT_BERT_LAYERNORM_PATH,
        hidden_size=int(spec.hidden_size),
        eps=float(spec.layer_norm_epsilon),
    )
    gelu_config, _ = _load_selected_gelu_bundle(DEFAULT_BERT_GELU_PATH)
    head_dim = int(spec.hidden_size) // int(spec.num_attention_heads)
    hidden_numel = seq_len * int(spec.hidden_size)
    ffn_numel = seq_len * int(spec.intermediate_size)
    attn_scores_left = int(spec.num_attention_heads) * seq_len * head_dim
    attn_scores_right = int(spec.num_attention_heads) * head_dim * seq_len
    attn_scores_out = int(spec.num_attention_heads) * seq_len * seq_len
    attn_value_right = int(spec.num_attention_heads) * seq_len * head_dim
    attn_value_out = int(spec.num_attention_heads) * seq_len * head_dim

    layernorm_vec = selected_layernorm_private_eval(
        vector_count=seq_len,
        ring_bits=ring_bits,
        trunc_mode=truncation_mode,
        final_trunc_mode=final_ln_mode,
        layernorm_config=layernorm_config,
        fold_affine=True,
    )
    softmax_call = selected_softmax_eval(
        seq_len=seq_len,
        ring_bits=ring_bits,
        trunc_mode=truncation_mode,
        heads=int(spec.num_attention_heads),
        refine_trunc_impl=softmax_refine_trunc_impl,
    )
    gelu_call = gelu_formula_metrics(
        scalar_count=ffn_numel,
        ring_bits=ring_bits,
        compare_ring_bits=int(gelu_config["compare_ring_bits"]),
        compare_digit_bits=int(gelu_config["compare_digit_bits"]),
        trunc_mode=truncation_mode,
        threshold_count=len(gelu_config["breakpoints_code"]),
        poly_degree=gelu_config_poly_degree(gelu_config),
        trunc_bits=int(gelu_config["trunc_bits"]),
        trunc_digit_bits=int(gelu_config["trunc_digit_bits_direct"]),
    )

    rows = (
        ComponentRow(
            component="Query projection",
            count=int(spec.num_hidden_layers),
            per_call=bert_fixed_private_linear_eval(
                hidden_numel,
                int(spec.hidden_size) * int(spec.hidden_size),
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
            notes=f"Private fixed-weight query projection using {linear_mode}.",
        ),
        ComponentRow(
            component="Key projection",
            count=int(spec.num_hidden_layers),
            per_call=bert_fixed_private_linear_eval(
                hidden_numel,
                int(spec.hidden_size) * int(spec.hidden_size),
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
            notes=f"Private fixed-weight key projection using {linear_mode}.",
        ),
        ComponentRow(
            component="Value projection",
            count=int(spec.num_hidden_layers),
            per_call=bert_fixed_private_linear_eval(
                hidden_numel,
                int(spec.hidden_size) * int(spec.hidden_size),
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
            notes=f"Private fixed-weight value projection using {linear_mode}.",
        ),
        ComponentRow(
            component="Attention scores",
            count=int(spec.num_hidden_layers),
            per_call=shared_matmul_with_trunc_eval(
                attn_scores_left,
                attn_scores_right,
                attn_scores_out,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                trunc_bits=2 * FRAC_BITS,
                digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
                small_ltz_use_b2a=False,
            ),
            notes="Secret QK^T matmul plus public scale truncation.",
        ),
        ComponentRow(
            component="Softmax square",
            count=int(spec.num_hidden_layers),
            per_call=softmax_call,
            notes="Selected radix softmax on the full attention square.",
        ),
        ComponentRow(
            component="Attention @ V",
            count=int(spec.num_hidden_layers),
            per_call=shared_matmul_with_trunc_eval(
                attn_scores_out,
                attn_value_right,
                attn_value_out,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                trunc_bits=FRAC_BITS,
                digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
                small_ltz_use_b2a=False,
            ),
            notes="Secret P@V matmul with mode-aware truncation.",
        ),
        ComponentRow(
            component="Attention output projection",
            count=int(spec.num_hidden_layers),
            per_call=bert_fixed_private_linear_eval(
                hidden_numel,
                int(spec.hidden_size) * int(spec.hidden_size),
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
            notes=f"Private fixed-weight attention output projection using {linear_mode}.",
        ),
        ComponentRow(
            component="LayerNorm (after attention)",
            count=int(spec.num_hidden_layers),
            per_call=layernorm_vec,
            notes=f"Post-attention LayerNorm with effective final truncation mode {final_ln_mode}.",
        ),
        ComponentRow(
            component="FFN up projection",
            count=int(spec.num_hidden_layers),
            per_call=bert_fixed_private_linear_eval(
                hidden_numel,
                int(spec.hidden_size) * int(spec.intermediate_size),
                ffn_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
            notes=f"Private fixed-weight FFN up projection using {linear_mode}.",
        ),
        ComponentRow(
            component="GeLU",
            count=int(spec.num_hidden_layers),
            per_call=gelu_call,
            notes="Selected quantized centered GeLU family with the BERT encoder-body parameter point.",
        ),
        ComponentRow(
            component="FFN down projection",
            count=int(spec.num_hidden_layers),
            per_call=bert_fixed_private_linear_eval(
                ffn_numel,
                int(spec.intermediate_size) * int(spec.hidden_size),
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
            notes=f"Private fixed-weight FFN down projection using {linear_mode}.",
        ),
        ComponentRow(
            component="LayerNorm (after FFN)",
            count=int(spec.num_hidden_layers),
            per_call=layernorm_vec,
            notes=f"Post-FFN LayerNorm with effective final truncation mode {final_ln_mode}.",
        ),
    )

    totals = Metrics(
        rounds=sum(row.total.rounds for row in rows),
        online_bits=sum(row.total.online_bits for row in rows),
        preproc_storage_bits=sum(row.total.preproc_storage_bits for row in rows),
        preproc_comm_bits=sum(row.total.preproc_comm_bits for row in rows),
    )
    return BertEncoderModel(
        preset=str(spec.id),
        seq_len=seq_len,
        truncation_mode=truncation_mode,
        linear_mode=linear_mode,
        ring_bits=ring_bits,
        layernorm_final_trunc_mode=final_ln_mode,
        softmax_refine_trunc_impl=softmax_refine_trunc_impl,
        rows=rows,
        totals=totals,
    )


def bert_encoder_benchmark_point(
    *,
    preset: str,
    seq_len: int = 128,
    truncation_mode: str = "local",
    linear_mode: str = "secret_shared",
) -> BertEncoderBenchmarkPoint:
    model = build_bert_encoder_model(
        preset=preset,
        seq_len=seq_len,
        truncation_mode=truncation_mode,
        linear_mode=linear_mode,
    )
    hidden_size = int(get_bert_preset(preset).hidden_size)
    return BertEncoderBenchmarkPoint(
        preset=str(model.preset),
        seq_len=int(model.seq_len),
        truncation_mode=str(model.truncation_mode),
        linear_mode=str(model.linear_mode),
        ring_bits=int(model.ring_bits),
        protocol_rounds=int(model.totals.rounds),
        protocol_online_bits=int(model.totals.online_bits),
        protocol_preproc_storage_bits=int(model.totals.preproc_storage_bits),
        protocol_preproc_comm_bits=int(model.totals.preproc_comm_bits),
        benchmark_rounds=int(model.totals.rounds) + 1,
        benchmark_online_bits=int(model.totals.online_bits) + hidden_size * int(model.ring_bits),
    )
