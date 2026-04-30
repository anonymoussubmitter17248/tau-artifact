from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import ChainMap, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from real_mpc_code.crypten_compat import crypten, crypten_cfg
from real_mpc_code.distributed_bench import (
    configure_distributed_env as _configure_distributed_env,
    distributed_barrier as _distributed_barrier,
    ensure_exclusive_cuda_device,
    gather_rank_times as _gather_rank_times,
    json_default as _json_default,
    resolve_distributed_backend as _resolve_distributed_backend,
    synchronize_device as _synchronize_device,
)
from real_mpc_code.gpt2_inference import (
    DEFAULT_GELU_PATH,
    DEFAULT_LAYERNORM_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_PROMPTS_PATH,
    RealPrivateGPT2LM,
    RealPublicGPT2LM,
    load_prompt_token_ids,
    private_linear_mode_matches,
    private_linear_mode_name,
    preload_private_gpt2,
    preload_public_gpt2,
)
from real_mpc_code.offline_dealer import OfflineDealer
from real_mpc_code.protocols import load_ltrand_preproc, load_small_ltz_preproc
from real_mpc_code.radix_softmax import EXP_BRANCH_DIGIT_BITS, SOFTMAX_MODE_BASELINE, radix_softmax_mode_name
from real_mpc_code.ring_plans import DEFAULT_RING_PLAN, RING_PLAN_CHOICES, apply_ring_plan_to_args
from real_mpc_code.runtime import (
    PreprocCache,
    RealMPCSession,
    _compact_dtype_for_ring_bits,
    _unpack_compact_preproc_tensor,
)
from real_mpc_code.subsetprods_preproc import (
    DenseSmallLUTSubsetProdsSpec,
    LTRandSubsetProdsSpec,
    PointSelectorSubsetProdsSpec,
    SignSubsetProdsSpec,
    SmallLTZSubsetProdsSpec,
    materialize_dense_small_lut_bundle_from_subsetprods,
    materialize_ltrand_preproc_bundle_from_subsetprods,
    materialize_point_selector_bundle_from_subsetprods,
    materialize_sign_preproc_bundle_from_subsetprods,
    materialize_small_ltz_preproc_bundle_from_subsetprods,
    preload_dense_small_lut_resources_bundle,
    preload_ltrand_subsetprods_resources_bundle,
    preload_point_selector_resources_bundle,
    preload_sign_subsetprods_resources_from_clear_mask,
    preload_small_ltz_subsetprods_resources_bundle,
)
from real_mpc_code.task_accuracy import compute_next_token_metrics


DEFAULT_OUTPUT_DIR = ROOT / "research_exploration" / "preproc_benchmarks"
DEFAULT_TOTAL_BITS_BY_TRUNCATION = {
    "exact": 52,
    "probabilistic": 52,
    "local": 56,
}
BENCHMARK_MODE_PRESETS = {
    "current_e2e_next_token": {
        "output_positions": "1",
        "reveal_mode": "untimed",
        "primary_metric_name": "e2e_time_s",
        "description": "Current main benchmark: next-token LM head, untimed reveal, and full measured e2e path excluding only dealer basics.",
    },
    "shaft_matched_nondealer": {
        "output_positions": "all",
        "reveal_mode": "untimed",
        "primary_metric_name": "shaft_matched_time_s",
        "description": "Diagnostic non-dealer secure-core timing scope: full-sequence LM head, untimed reveal, and primary metric offline_secure_preprocessing + online_forward.",
    },
    "public_artifact_fresh": {
        "output_positions": "all",
        "reveal_mode": "untimed",
        "primary_metric_name": "artifact_matched_time_s",
        "description": "Public-artifact-matched timing scope after one-time setup: full-sequence LM head, untimed reveal, and primary metric fresh dealer generation + payload staging + offline secure preprocessing + online forward.",
    },
}


def _resolve_total_bits(total_bits: int | None, truncation_mode: str) -> int:
    if total_bits is not None:
        return int(total_bits)
    return int(DEFAULT_TOTAL_BITS_BY_TRUNCATION[str(truncation_mode)])


def _resolve_layernorm_final_trunc_mode(truncation_mode: str) -> str:
    configured = os.environ.get("ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE", "").strip().lower()
    if configured:
        return configured
    return "probabilistic" if str(truncation_mode) == "local" else str(truncation_mode)


def _parse_output_positions(raw: str | None) -> int | None:
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if value in {"all", "none", "full", "*"}:
        return None
    return int(value)


def _apply_benchmark_mode_defaults(args: argparse.Namespace) -> None:
    preset = BENCHMARK_MODE_PRESETS[str(args.benchmark_mode)]
    if getattr(args, "output_positions", None) is None:
        args.output_positions = preset["output_positions"]
    if getattr(args, "reveal_mode", None) is None:
        args.reveal_mode = preset["reveal_mode"]
    args.primary_metric_name = str(preset["primary_metric_name"])
    args.benchmark_mode_description = str(preset["description"])


def _resolve_max_group_batch_size(max_group_batch_size: int | None) -> int:
    if max_group_batch_size is not None:
        return int(max_group_batch_size)
    return 8


def _resolve_small_ltz_batch_target_entries(target_entries: int | None, *, seq_len: int) -> int:
    if target_entries is not None:
        return int(target_entries)
    return 134_217_728 if int(seq_len) <= 64 else 100_663_296


def _force_benchmark_softmax_mode() -> None:
    # Keep the main benchmark harness pinned to the selected secure runtime softmax.
    os.environ["ACTFUNCTION_SOFTMAX_MODE"] = SOFTMAX_MODE_BASELINE


def _benchmark_paper_safety_issues(args: argparse.Namespace) -> list[str]:
    issues: list[str] = []
    if os.environ.get("ACTFUNCTION_INSECURE_PLAINTEXT_LAYERNORM", "").strip().lower() in {"1", "true", "yes", "on"}:
        issues.append("ACTFUNCTION_INSECURE_PLAINTEXT_LAYERNORM")
    if _use_direct_dense_lut():
        issues.append("ACTFUNCTION_E2E_DIRECT_DENSE_LUT")
    if _use_direct_exp_sign():
        issues.append("ACTFUNCTION_E2E_DIRECT_EXP_SIGN")
    if _use_direct_small_ltz():
        issues.append("ACTFUNCTION_E2E_DIRECT_SMALL_LTZ")
    if _use_direct_ltrand():
        issues.append("ACTFUNCTION_E2E_DIRECT_LTRAND")
    if _direct_small_ltz_match_tokens():
        issues.append("ACTFUNCTION_E2E_DIRECT_SMALL_LTZ_MATCHES")
    if _direct_ltrand_match_tokens():
        issues.append("ACTFUNCTION_E2E_DIRECT_LTRAND_MATCHES")
    if str(args.model_weight_visibility) == "private" and private_linear_mode_name() == "model_owner_preproc":
        issues.append("ACTFUNCTION_PRIVATE_LINEAR_MODE=model_owner_preproc")
    return issues


def _assert_benchmark_paper_safety(args: argparse.Namespace) -> None:
    issues = _benchmark_paper_safety_issues(args)
    if issues:
        raise RuntimeError(
            "paper-facing benchmark run rejected due to insecure or non-paper-faithful runtime overrides: "
            + ", ".join(sorted(issues))
        )


def _summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean_s": 0.0, "min_s": 0.0, "max_s": 0.0, "stdev_s": 0.0}
    return {
        "count": len(values),
        "mean_s": float(statistics.fmean(values)),
        "min_s": float(min(values)),
        "max_s": float(max(values)),
        "stdev_s": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
    }


def _select_input_ids(*, prompt: str, prompts_path: Path, max_input_tokens: int | None) -> tuple[int, ...]:
    prompt_ids = load_prompt_token_ids(prompts_path)
    if prompt not in prompt_ids:
        available = ", ".join(sorted(prompt_ids))
        raise SystemExit(f"Unknown prompt {prompt!r}. Available prompts: {available}")
    ids = prompt_ids[prompt]
    if max_input_tokens is not None:
        ids = ids[: int(max_input_tokens)]
    if not ids:
        raise SystemExit("Prompt produced an empty token list after truncation.")
    return tuple(int(token) for token in ids)


def _log_progress(enabled: bool, rank: int, message: str) -> None:
    if not enabled:
        return
    print(f"[rank {int(rank)}] {message}", flush=True)


def _radix_online_only_enabled() -> bool:
    return os.environ.get("ACTFUNCTION_RADIX_FP16_LINEAR_ONLINE_ONLY", "1").strip().lower() not in {"0", "false", "no"}


def _is_remaining_local_ltrand(prefix: str) -> bool:
    tokens = ["/compare_outer", "/bucket_outer", "/flat_outer"]
    if os.environ.get("ACTFUNCTION_SOFTMAX_REFINE_TRUNC_IMPL", "").strip().lower() in {"legacy_exact", "legacy", "exact"}:
        tokens.extend(("/refine_tr", "/refine/tr"))
    return any(token in prefix for token in tokens)


def _is_forbidden_nonlinear_exact_ltrand(prefix: str) -> bool:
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


def _use_direct_dense_lut() -> bool:
    return os.environ.get("ACTFUNCTION_E2E_DIRECT_DENSE_LUT", "").strip().lower() in {"1", "true", "yes", "on"}


def _use_direct_exp_sign() -> bool:
    return os.environ.get("ACTFUNCTION_E2E_DIRECT_EXP_SIGN", "").strip().lower() in {"1", "true", "yes", "on"}


def _use_direct_small_ltz() -> bool:
    return os.environ.get("ACTFUNCTION_E2E_DIRECT_SMALL_LTZ", "").strip().lower() in {"1", "true", "yes", "on"}


def _use_direct_ltrand() -> bool:
    return os.environ.get("ACTFUNCTION_E2E_DIRECT_LTRAND", "").strip().lower() in {"1", "true", "yes", "on"}


def _direct_small_ltz_match_tokens() -> tuple[str, ...]:
    raw = os.environ.get("ACTFUNCTION_E2E_DIRECT_SMALL_LTZ_MATCHES", "").strip()
    if not raw:
        return ()
    return tuple(token.strip() for token in raw.split(",") if token.strip())


def _use_direct_small_ltz_for_prefix(prefix: str) -> bool:
    if _use_direct_small_ltz():
        return True
    return any(token in prefix for token in _direct_small_ltz_match_tokens())


def _direct_ltrand_match_tokens() -> tuple[str, ...]:
    raw = os.environ.get("ACTFUNCTION_E2E_DIRECT_LTRAND_MATCHES", "").strip()
    if not raw:
        return ()
    return tuple(token.strip() for token in raw.split(",") if token.strip())


def _use_direct_ltrand_for_prefix(prefix: str) -> bool:
    if _use_direct_ltrand():
        return True
    return any(token in prefix for token in _direct_ltrand_match_tokens())


@dataclass(frozen=True)
class _CollectedExpSignSpec:
    subsetprods_spec: SignSubsetProdsSpec
    mask_prefix: str
    bit_offset: int


@dataclass(frozen=True)
class _GroupedSmallLTZBatch:
    generated_specs: tuple[SmallLTZSubsetProdsSpec, ...]
    output_specs: list[SmallLTZSubsetProdsSpec]
    split_axis: int | None = None
    generated_slices: tuple[tuple[tuple[int, int], ...], ...] | None = None


class _SubsetprodsE2EBaseDealer(OfflineDealer):
    def __init__(self, *, truncation_mode: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.truncation_mode = str(truncation_mode)
        self.ltrand_specs: list[LTRandSubsetProdsSpec] = []
        self.small_ltz_specs: list[SmallLTZSubsetProdsSpec] = []
        self.dense_lut_specs: list[DenseSmallLUTSubsetProdsSpec] = []
        self.point_selector_specs: list[PointSelectorSubsetProdsSpec] = []
        self.exp_sign_specs: list[_CollectedExpSignSpec] = []
        self.exp_batchtr_masks: dict[str, torch.Tensor] = {}

    def add_prob_trunc_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        ring_bits: int,
        trunc_bits: int,
    ) -> None:
        force_layernorm_final_prob = (
            os.environ.get("ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE", "").strip().lower() == "probabilistic"
            and str(prefix).endswith("/final_trunc/prob")
        )
        force_structured_layernorm_prob = str(prefix).endswith("/structured_norm_trunc/prob")
        if self.truncation_mode == "probabilistic" or force_layernorm_final_prob or force_structured_layernorm_prob:
            super().add_prob_trunc_preproc(
                prefix,
                shape,
                ring_bits=ring_bits,
                trunc_bits=trunc_bits,
            )

    def add_ltrand_preproc(
        self,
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
        if _use_direct_ltrand_for_prefix(str(prefix)):
            assert_no_hidden_exact = (
                os.environ.get("ACTFUNCTION_ASSERT_NO_NONLINEAR_EXACT_TRUNC", "").strip().lower()
                in {"1", "true", "yes", "on"}
            )
            if (
                assert_no_hidden_exact
                and self.truncation_mode != "exact"
                and _is_forbidden_nonlinear_exact_ltrand(str(prefix))
            ):
                raise AssertionError(
                    f"forbidden nonlinear exact-truncation LTRand generated directly in mode={self.truncation_mode}: {prefix}"
                )
            super().add_ltrand_preproc(
                prefix,
                shape,
                input_ring_bits=int(input_ring_bits),
                trunc_bits=int(trunc_bits),
                digit_bits=int(digit_bits),
                output_ring_bits=int(output_ring_bits),
                small_ltz_use_b2a=bool(small_ltz_use_b2a),
                include_small_ltz=bool(include_small_ltz),
            )
            return
        if self.truncation_mode == "local" and not _is_remaining_local_ltrand(str(prefix)):
            return
        if self.truncation_mode == "probabilistic" and not _is_remaining_local_ltrand(str(prefix)):
            return
        assert_no_hidden_exact = (
            os.environ.get("ACTFUNCTION_ASSERT_NO_NONLINEAR_EXACT_TRUNC", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if (
            assert_no_hidden_exact
            and self.truncation_mode != "exact"
            and _is_forbidden_nonlinear_exact_ltrand(str(prefix))
        ):
            raise AssertionError(
                f"forbidden nonlinear exact-truncation LTRand queued in mode={self.truncation_mode}: {prefix}"
            )
        self.ltrand_specs.append(
            LTRandSubsetProdsSpec(
                prefix=str(prefix),
                shape=tuple(int(dim) for dim in shape),
                input_ring_bits=int(input_ring_bits),
                trunc_bits=int(trunc_bits),
                digit_bits=int(digit_bits),
                output_ring_bits=int(output_ring_bits),
                small_ltz_use_b2a=bool(small_ltz_use_b2a),
                include_small_ltz=bool(include_small_ltz),
            )
        )

    def add_small_ltz_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        compare_ring_bits: int,
        output_ring_bits: int,
        table_ring_bits: int,
    ) -> None:
        if _use_direct_small_ltz_for_prefix(str(prefix)):
            super().add_small_ltz_preproc(
                prefix,
                shape,
                compare_ring_bits=int(compare_ring_bits),
                output_ring_bits=int(output_ring_bits),
                table_ring_bits=int(table_ring_bits),
            )
            if int(table_ring_bits) == 1:
                super().add_b2a_preproc(
                    f"{prefix}/b2a",
                    tuple(int(dim) for dim in shape),
                    output_ring_bits=int(output_ring_bits),
                )
            return
        self.small_ltz_specs.append(
            SmallLTZSubsetProdsSpec(
                prefix=str(prefix),
                shape=tuple(int(dim) for dim in shape),
                compare_ring_bits=int(compare_ring_bits),
                output_ring_bits=int(output_ring_bits),
                table_ring_bits=int(table_ring_bits),
            )
        )
        if int(table_ring_bits) == 1:
            super().add_b2a_preproc(
                f"{prefix}/b2a",
                tuple(int(dim) for dim in shape),
                output_ring_bits=int(output_ring_bits),
            )

    def add_small_lut_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        input_ring_bits: int,
        values_fp: torch.Tensor,
        output_ring_bits: int,
    ) -> None:
        if _use_direct_dense_lut():
            super().add_small_lut_preproc(
                prefix,
                shape,
                input_ring_bits=int(input_ring_bits),
                values_fp=values_fp,
                output_ring_bits=int(output_ring_bits),
            )
            return
        self.dense_lut_specs.append(
            DenseSmallLUTSubsetProdsSpec(
                prefix=str(prefix),
                shape=tuple(int(dim) for dim in shape),
                input_ring_bits=int(input_ring_bits),
                output_ring_bits=int(output_ring_bits),
                values_fp=values_fp.detach().cpu().to(torch.int64),
            )
        )

    def add_sparse_diff_small_lut_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        input_ring_bits: int,
        public_vectors: torch.Tensor,
        output_ring_bits: int,
    ) -> None:
        if _use_direct_dense_lut():
            super().add_sparse_diff_small_lut_preproc(
                prefix,
                shape,
                input_ring_bits=int(input_ring_bits),
                public_vectors=public_vectors,
                output_ring_bits=int(output_ring_bits),
            )
            return
        self.dense_lut_specs.append(
            DenseSmallLUTSubsetProdsSpec(
                prefix=str(prefix),
                shape=tuple(int(dim) for dim in shape),
                input_ring_bits=int(input_ring_bits),
                output_ring_bits=int(output_ring_bits),
                public_vectors=public_vectors.detach().cpu().to(torch.int64),
            )
        )

    def add_small_lut_selector_b2a_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        input_ring_bits: int,
        output_ring_bits: int,
    ) -> None:
        if _use_direct_dense_lut():
            super().add_small_lut_selector_b2a_preproc(
                prefix,
                shape,
                input_ring_bits=int(input_ring_bits),
                output_ring_bits=int(output_ring_bits),
            )
            return
        self.point_selector_specs.append(
            PointSelectorSubsetProdsSpec(
                prefix=str(prefix),
                shape=tuple(int(dim) for dim in shape),
                input_ring_bits=int(input_ring_bits),
            )
        )
        domain = 1 << int(input_ring_bits)
        super().add_b2a_preproc(
            f"{prefix}/selector_b2a",
            tuple(int(dim) for dim in shape) + (domain,),
            output_ring_bits=int(output_ring_bits),
        )

    def add_interval_select_stacked_preproc(
        self,
        prefix: str,
        shape: tuple[int, ...],
        *,
        compare_ring_bits: int,
        compare_digit_bits: int,
        output_ring_bits: int,
        threshold_count: int,
    ) -> None:
        self.add_ltrand_preproc(
            f"{prefix}/compare_outer",
            shape,
            input_ring_bits=int(compare_ring_bits),
            trunc_bits=int(compare_ring_bits) - 1,
            digit_bits=int(compare_digit_bits),
            output_ring_bits=1,
            small_ltz_use_b2a=False,
            include_small_ltz=False,
        )
        helper_ring_bits = len(_digit_widths(int(compare_ring_bits) - 1, int(compare_digit_bits))) + 1
        for idx in range(int(threshold_count)):
            self.add_small_ltz_preproc(
                f"{prefix}/compare_helper_{idx}",
                shape,
                compare_ring_bits=helper_ring_bits,
                output_ring_bits=1,
                table_ring_bits=1,
            )
            super().add_b2a_preproc(
                f"{prefix}/compare_b2a_{idx}",
                shape,
                output_ring_bits=int(output_ring_bits),
            )

    def _store_shared(self, key: str, value: torch.Tensor, *, ring_bits: int) -> None:
        key = str(key)
        if "/exp_batchtr/" in key and key.endswith("/mask"):
            self.exp_batchtr_masks[key.rsplit("/mask", 1)[0]] = torch.remainder(
                value.detach().cpu().to(torch.int64),
                1 << 17,
            )
            super()._store_shared(key, value, ring_bits=ring_bits)
            return
        if "/exp_batchtr/" in key and "/sign_table_" in key:
            if _use_direct_exp_sign():
                super()._store_shared(key, value, ring_bits=ring_bits)
                return
            if "/q/" in key:
                branch = "q"
            elif "/h/" in key:
                branch = "h"
            else:
                return
            idx = int(key.rsplit("_", 1)[1])
            digit_domain = int(value.shape[-1])
            digit_bit_width = int(math.log2(digit_domain))
            mask_prefix = key.split(f"/{branch}/", 1)[0]
            self.exp_sign_specs.append(
                _CollectedExpSignSpec(
                    subsetprods_spec=SignSubsetProdsSpec(
                        prefix=f"{mask_prefix}/{branch}/sign_src_{idx}",
                        output_key=key,
                        shape=tuple(int(dim) for dim in value.shape[:-1]),
                        digit_bit_width=digit_bit_width,
                        compare_ring_bits=int(ring_bits),
                        mask_ring_bits=17,
                    ),
                    mask_prefix=mask_prefix,
                    bit_offset=int(idx * EXP_BRANCH_DIGIT_BITS),
                )
            )
            return
        super()._store_shared(key, value, ring_bits=ring_bits)


def _digit_widths(total_bits: int, digit_bits: int) -> list[int]:
    widths: list[int] = []
    remaining = int(total_bits)
    while remaining > 0:
        width = min(int(digit_bits), remaining)
        widths.append(width)
        remaining -= width
    return widths


def _batch_by_signature(specs: list[object], signature_fn, *, max_batch_size: int) -> list[list[object]]:
    def _item_shape(item: object) -> tuple[int, ...]:
        shape = getattr(item, "shape", None)
        if shape is not None:
            return tuple(int(dim) for dim in shape)
        nested = getattr(item, "subsetprods_spec", None)
        if nested is not None and getattr(nested, "shape", None) is not None:
            return tuple(int(dim) for dim in nested.shape)
        raise AttributeError(f"unable to determine shape for batched spec type {type(item).__name__}")

    grouped: dict[tuple[object, ...], list[object]] = defaultdict(list)
    for spec in specs:
        grouped[signature_fn(spec)].append(spec)
    ordered_groups = sorted(
        grouped.values(),
        key=lambda items: (-len(items), -int(torch.tensor(_item_shape(items[0])).prod().item())),
    )
    batches: list[list[object]] = []
    for items in ordered_groups:
        for start in range(0, len(items), int(max_batch_size)):
            batches.append(items[start : start + int(max_batch_size)])
    return batches


def _batch_small_ltz_specs(
    specs: list[SmallLTZSubsetProdsSpec],
    *,
    max_batch_size: int,
    target_table_entries: int,
) -> list[list[SmallLTZSubsetProdsSpec]]:
    grouped: dict[tuple[object, ...], list[SmallLTZSubsetProdsSpec]] = defaultdict(list)
    for spec in specs:
        grouped[
            (
                tuple(int(dim) for dim in spec.shape),
                int(spec.compare_ring_bits),
                int(spec.output_ring_bits),
                int(spec.table_ring_bits),
            )
        ].append(spec)

    ordered_groups = sorted(
        grouped.values(),
        key=lambda items: (-len(items), -int(torch.tensor(tuple(items[0].shape)).prod().item()), -int(items[0].compare_ring_bits)),
    )
    batches: list[list[SmallLTZSubsetProdsSpec]] = []
    for items in ordered_groups:
        first = items[0]
        per_spec_entries = max(
            1,
            int(torch.tensor(tuple(first.shape)).prod().item()) * (1 << int(first.compare_ring_bits)),
        )
        by_entries = max(1, int(target_table_entries) // per_spec_entries)
        effective_batch_size = max(1, min(int(max_batch_size), by_entries))
        for start in range(0, len(items), effective_batch_size):
            batches.append(items[start : start + effective_batch_size])
    return batches


def _make_grouped_small_ltz_batches(
    specs: list[SmallLTZSubsetProdsSpec],
    *,
    prefix: str,
    max_batch_size: int,
    target_table_entries: int,
) -> list[_GroupedSmallLTZBatch]:
    grouped_batches: list[_GroupedSmallLTZBatch] = []
    for group_idx, batch in enumerate(
        _batch_small_ltz_specs(
            specs,
            max_batch_size=max_batch_size,
            target_table_entries=target_table_entries,
        )
    ):
        first = batch[0]
        per_spec_entries = max(
            1,
            int(torch.tensor(tuple(first.shape)).prod().item()) * (1 << int(first.compare_ring_bits)),
        )
        grouped_output_spec = SmallLTZSubsetProdsSpec(
            prefix=f"{prefix}/small_ltz_group_{group_idx}",
            shape=(len(batch), *tuple(int(dim) for dim in first.shape)),
            compare_ring_bits=int(first.compare_ring_bits),
            output_ring_bits=int(first.output_ring_bits),
            table_ring_bits=int(first.table_ring_bits),
        )
        grouped_entries = _small_ltz_generated_entries(grouped_output_spec)
        grouped_payload_bytes = _small_ltz_generated_payload_bytes(grouped_output_spec)
        target_payload_bytes = _resolve_small_ltz_dealer_target_bytes()
        if grouped_entries > int(target_table_entries) or grouped_payload_bytes > int(target_payload_bytes):
            split_output_spec = first if len(batch) == 1 else grouped_output_spec
            generated_specs, generated_slices = _split_small_ltz_generated_specs(
                output_spec=split_output_spec,
                prefix=f"{prefix}/small_ltz_group_{group_idx}",
                target_table_entries=int(target_table_entries),
                target_payload_bytes=int(target_payload_bytes),
            )
            split_batch = _GroupedSmallLTZBatch(
                generated_specs=generated_specs,
                output_specs=list(batch),
                generated_slices=generated_slices,
            )
            grouped_batches.extend(
                _split_grouped_small_ltz_batch_by_payload(
                    split_batch,
                    target_payload_bytes=int(target_payload_bytes),
                )
            )
            continue

        generated_specs = (grouped_output_spec,)
        grouped_batches.append(
            _GroupedSmallLTZBatch(
                generated_specs=generated_specs,
                output_specs=list(batch),
            )
            )
    return grouped_batches


def _split_grouped_small_ltz_batch_by_payload(
    batch: _GroupedSmallLTZBatch,
    *,
    target_payload_bytes: int,
) -> list[_GroupedSmallLTZBatch]:
    if (
        batch.generated_slices is None
        or len(batch.output_specs) != 1
        or len(batch.generated_specs) <= 1
    ):
        return [batch]
    split_batches: list[_GroupedSmallLTZBatch] = []
    current_specs: list[SmallLTZSubsetProdsSpec] = []
    current_slices: list[tuple[tuple[int, int], ...]] = []
    current_payload_bytes = 0
    for generated_spec, ranges in zip(batch.generated_specs, batch.generated_slices):
        spec_payload_bytes = _small_ltz_generated_payload_bytes(generated_spec)
        if current_specs and current_payload_bytes + spec_payload_bytes > int(target_payload_bytes):
            split_batches.append(
                _GroupedSmallLTZBatch(
                    generated_specs=tuple(current_specs),
                    output_specs=list(batch.output_specs),
                    split_axis=batch.split_axis,
                    generated_slices=tuple(current_slices),
                )
            )
            current_specs = [generated_spec]
            current_slices = [ranges]
            current_payload_bytes = int(spec_payload_bytes)
            continue
        current_specs.append(generated_spec)
        current_slices.append(ranges)
        current_payload_bytes += int(spec_payload_bytes)
    if current_specs:
        split_batches.append(
            _GroupedSmallLTZBatch(
                generated_specs=tuple(current_specs),
                output_specs=list(batch.output_specs),
                split_axis=batch.split_axis,
                generated_slices=tuple(current_slices),
            )
        )
    return split_batches


def _small_ltz_generated_entries(spec: SmallLTZSubsetProdsSpec) -> int:
    return max(
        1,
        int(torch.tensor(tuple(int(dim) for dim in spec.shape)).prod().item()) * (1 << int(spec.compare_ring_bits)),
    )


def _small_ltz_storage_bytes_for_ring(ring_bits: int) -> int:
    return int(torch.empty((), dtype=_compact_dtype_for_ring_bits(int(ring_bits))).element_size())


def _subsetprods_resource_total_payload_bytes(
    shape: tuple[int, ...],
    *,
    bit_width: int,
    mask_ring_bits: int,
    output_ring_bits: int,
) -> int:
    numel = int(torch.tensor(tuple(int(dim) for dim in shape)).prod().item())
    if int(bit_width) <= 1:
        if int(mask_ring_bits) == int(output_ring_bits):
            return numel * (
                _small_ltz_storage_bytes_for_ring(1) + _small_ltz_storage_bytes_for_ring(int(output_ring_bits))
            )
        return numel * (
            _small_ltz_storage_bytes_for_ring(int(mask_ring_bits))
            + _small_ltz_storage_bytes_for_ring(int(output_ring_bits))
        )
    lower_width = (int(bit_width) + 1) // 2
    upper_width = int(bit_width) - lower_width
    lower_count = (1 << lower_width) - 1
    upper_count = (1 << upper_width) - 1
    own_bytes = numel * (lower_count + upper_count + (lower_count * upper_count)) * _small_ltz_storage_bytes_for_ring(
        int(output_ring_bits)
    )
    return int(own_bytes) + _subsetprods_resource_total_payload_bytes(
        shape,
        bit_width=lower_width,
        mask_ring_bits=int(mask_ring_bits),
        output_ring_bits=int(output_ring_bits),
    ) + _subsetprods_resource_total_payload_bytes(
        shape,
        bit_width=upper_width,
        mask_ring_bits=int(mask_ring_bits),
        output_ring_bits=int(output_ring_bits),
    )


def _small_ltz_generated_payload_bytes(spec: SmallLTZSubsetProdsSpec) -> int:
    return _subsetprods_resource_total_payload_bytes(
        tuple(int(dim) for dim in spec.shape),
        bit_width=int(spec.compare_ring_bits),
        mask_ring_bits=int(spec.compare_ring_bits),
        output_ring_bits=int(spec.table_ring_bits),
    )


def _resolve_small_ltz_dealer_target_bytes() -> int:
    override = os.environ.get("ACTFUNCTION_SMALL_LTZ_DEALER_TARGET_BYTES", "").strip()
    if override:
        return max(1, int(override))
    return 1 << 30


def _ranges_shape(ranges: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    return tuple(int(end) - int(start) for start, end in ranges)


def _split_ranges_largest_axis(
    ranges: tuple[tuple[int, int], ...],
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]] | None:
    lengths = [int(end) - int(start) for start, end in ranges]
    split_axis = max((idx for idx, length in enumerate(lengths) if int(length) > 1), key=lambda idx: lengths[idx], default=None)
    if split_axis is None:
        return None
    start, end = ranges[int(split_axis)]
    mid = int(start) + (int(end) - int(start)) // 2
    if mid <= int(start) or mid >= int(end):
        return None
    left = list(ranges)
    right = list(ranges)
    left[int(split_axis)] = (int(start), int(mid))
    right[int(split_axis)] = (int(mid), int(end))
    return tuple(left), tuple(right)


def _split_small_ltz_generated_specs(
    *,
    output_spec: SmallLTZSubsetProdsSpec,
    prefix: str,
    target_table_entries: int,
    target_payload_bytes: int,
) -> tuple[tuple[SmallLTZSubsetProdsSpec, ...], tuple[tuple[tuple[int, int], ...], ...]]:
    full_ranges = tuple((0, int(dim)) for dim in output_spec.shape)
    pending = [full_ranges]
    accepted: list[tuple[tuple[int, int], ...]] = []
    while pending:
        ranges = pending.pop(0)
        chunk_spec = SmallLTZSubsetProdsSpec(
            prefix=str(prefix),
            shape=_ranges_shape(ranges),
            compare_ring_bits=int(output_spec.compare_ring_bits),
            output_ring_bits=int(output_spec.output_ring_bits),
            table_ring_bits=int(output_spec.table_ring_bits),
        )
        if (
            _small_ltz_generated_entries(chunk_spec) <= int(target_table_entries)
            and _small_ltz_generated_payload_bytes(chunk_spec) <= int(target_payload_bytes)
        ):
            accepted.append(ranges)
            continue
        split_pair = _split_ranges_largest_axis(ranges)
        if split_pair is None:
            accepted.append(ranges)
            continue
        pending.extend(split_pair)
    accepted.sort(key=lambda ranges: tuple(int(start) for start, _ in ranges))
    generated_specs = tuple(
        SmallLTZSubsetProdsSpec(
            prefix=f"{prefix}_chunk_{idx}",
            shape=_ranges_shape(ranges),
            compare_ring_bits=int(output_spec.compare_ring_bits),
            output_ring_bits=int(output_spec.output_ring_bits),
            table_ring_bits=int(output_spec.table_ring_bits),
        )
        for idx, ranges in enumerate(accepted)
    )
    return generated_specs, tuple(accepted)


def _small_ltz_materialization_target_entries(batch_target_entries: int) -> int:
    override = os.environ.get("ACTFUNCTION_SMALL_LTZ_MATERIALIZE_TARGET_ENTRIES", "").strip()
    if override:
        return max(1, int(override))
    return max(1, int(batch_target_entries) * 4)


def _small_ltz_materialization_target_bytes() -> int:
    override = os.environ.get("ACTFUNCTION_SMALL_LTZ_MATERIALIZE_TARGET_BYTES", "").strip()
    if override:
        return max(1, int(override))
    return _resolve_small_ltz_dealer_target_bytes()


def _make_small_ltz_materialization_waves(
    batches: list[_GroupedSmallLTZBatch],
    *,
    target_entries: int,
    target_payload_bytes: int,
) -> list[list[_GroupedSmallLTZBatch]]:
    waves: list[list[_GroupedSmallLTZBatch]] = []
    current_wave: list[_GroupedSmallLTZBatch] = []
    current_entries = 0
    current_payload_bytes = 0
    for batch in batches:
        batch_entries = sum(_small_ltz_generated_entries(spec) for spec in batch.generated_specs)
        batch_payload_bytes = sum(_small_ltz_generated_payload_bytes(spec) for spec in batch.generated_specs)
        if current_wave and (
            current_entries + batch_entries > int(target_entries)
            or current_payload_bytes + batch_payload_bytes > int(target_payload_bytes)
        ):
            waves.append(current_wave)
            current_wave = [batch]
            current_entries = int(batch_entries)
            current_payload_bytes = int(batch_payload_bytes)
            continue
        current_wave.append(batch)
        current_entries += int(batch_entries)
        current_payload_bytes += int(batch_payload_bytes)
    if current_wave:
        waves.append(current_wave)
    return waves


def _chunk_small_ltz_specs_for_dealer(
    specs: list[SmallLTZSubsetProdsSpec],
    *,
    target_payload_bytes: int,
) -> list[list[SmallLTZSubsetProdsSpec]]:
    chunks: list[list[SmallLTZSubsetProdsSpec]] = []
    current: list[SmallLTZSubsetProdsSpec] = []
    current_bytes = 0
    for spec in specs:
        spec_bytes = _small_ltz_generated_payload_bytes(spec)
        if current and current_bytes + spec_bytes > int(target_payload_bytes):
            chunks.append(current)
            current = [spec]
            current_bytes = int(spec_bytes)
            continue
        current.append(spec)
        current_bytes += int(spec_bytes)
    if current:
        chunks.append(current)
    return chunks


def _merge_payload_sets(world_size: int, payload_sets: list[list[dict[str, object]]]) -> list[dict[str, object]]:
    merged = [dict() for _ in range(int(world_size))]
    for payloads in payload_sets:
        for rank in range(int(world_size)):
            overlap = set(merged[rank]).intersection(payloads[rank])
            if overlap:
                sample = ", ".join(sorted(list(overlap))[:5])
                raise ValueError(f"overlapping preprocessing payload keys while merging base caches: {sample}")
            merged[rank].update(payloads[rank])
    return merged


def _stage_preproc_payload(payload: dict[str, object], *, device: torch.device | str) -> dict[str, object]:
    staged: dict[str, object] = {}
    target_device = torch.device(device)
    for key, value in payload.items():
        if isinstance(value, dict) and value.get("compact_preproc_tensor") is True:
            tensor = value.get("tensor")
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"compact preprocessing entry '{key}' is missing its tensor")
            staged_value = dict(value)
            staged_value["tensor"] = tensor.to(device=target_device)
            staged[key] = staged_value
        elif isinstance(value, torch.Tensor):
            staged[key] = value.to(device=target_device)
        else:
            staged[key] = value
    return staged


def _prepare_query_payload(
    payload: dict[str, object],
    *,
    payload_device: str,
    device: torch.device,
    stage_to_device: bool,
) -> dict[str, object]:
    payload_device_obj = torch.device(payload_device)
    if stage_to_device and payload_device_obj.type != device.type:
        return _stage_preproc_payload(payload, device=device)
    return payload


def _small_ltz_dealer_payload_device(args) -> str:
    override = os.environ.get("ACTFUNCTION_SMALL_LTZ_DEALER_PAYLOAD_DEVICE", "").strip()
    if override:
        return override
    return str(args.generated_output_device)


def _clone_preproc_payload(payload: dict[str, object]) -> dict[str, object]:
    # Repeated-query runs need a per-query writable view of the static setup
    # payload, but duplicating the full key table still shows up in the hot
    # path. ChainMap keeps generated keys in a tiny overlay while sharing the
    # resident static mapping unchanged.
    return ChainMap({}, payload)  # type: ignore[return-value]


def _logical_communication_bits_from_report(report: dict[str, object]) -> int:
    return int(report.get("online_bits_per_party", 0)) + int(report.get("preproc_communication_bits_per_party", 0))


def _theoretical_communication_bytes_from_report(report: dict[str, object]) -> int:
    logical_bits = _logical_communication_bits_from_report(report)
    return (logical_bits + 7) // 8


def _effective_payload_bytes_from_communicator(stats: dict[str, object]) -> int:
    payload_bytes = stats.get("payload_bytes")
    if payload_bytes is not None:
        return int(payload_bytes)
    return int(stats.get("bytes", 0)) // 2


def _make_ltrand_resource_payloads(
    *,
    world_size: int,
    total_bits: int,
    specs: list[LTRandSubsetProdsSpec],
    seed: int,
    dealer_device: str = "cpu",
    payload_device: str = "cpu",
    target_rank: int | None = None,
) -> list[dict[str, object]] | dict[str, object]:
    dealer = OfflineDealer(
        world_size=int(world_size),
        frac_bits=0,
        total_bits=int(total_bits),
        device=str(dealer_device),
        payload_device=str(payload_device),
        seed=int(seed),
        target_rank=None if target_rank is None else int(target_rank),
    )
    preload_ltrand_subsetprods_resources_bundle(dealer, specs)
    return dealer.export_payloads()


def _make_small_ltz_resource_payloads(
    *,
    world_size: int,
    specs: list[SmallLTZSubsetProdsSpec],
    seed: int,
    dealer_device: str = "cpu",
    payload_device: str = "cpu",
    target_rank: int | None = None,
) -> list[dict[str, object]] | dict[str, object]:
    dealer_target_bytes = _resolve_small_ltz_dealer_target_bytes()
    spec_chunks = _chunk_small_ltz_specs_for_dealer(
        list(specs),
        target_payload_bytes=int(dealer_target_bytes),
    )
    if not spec_chunks:
        return {} if target_rank is not None else [dict() for _ in range(int(world_size))]
    if target_rank is not None:
        merged: dict[str, object] = {}
    else:
        merged_payloads = [dict() for _ in range(int(world_size))]
    for chunk_idx, spec_chunk in enumerate(spec_chunks):
        dealer = OfflineDealer(
            world_size=int(world_size),
            frac_bits=0,
            total_bits=16,
            device=str(dealer_device),
            payload_device=str(payload_device),
            seed=int(seed) + int(chunk_idx),
            target_rank=None if target_rank is None else int(target_rank),
        )
        preload_small_ltz_subsetprods_resources_bundle(dealer, spec_chunk)
        shard = dealer.export_payloads()
        if target_rank is not None:
            if not isinstance(shard, dict):
                raise TypeError("target-rank small_ltz payload generation expected dict shards")
            overlap = set(merged).intersection(shard)
            if overlap:
                sample = ", ".join(sorted(list(overlap))[:5])
                raise ValueError(f"overlapping small_ltz payload keys while merging dealer shards: {sample}")
            merged.update(shard)
        else:
            if not isinstance(shard, list):
                raise TypeError("multi-party small_ltz payload generation expected list shards")
            for rank in range(int(world_size)):
                overlap = set(merged_payloads[rank]).intersection(shard[rank])
                if overlap:
                    sample = ", ".join(sorted(list(overlap))[:5])
                    raise ValueError(f"overlapping small_ltz payload keys while merging dealer shards: {sample}")
                merged_payloads[rank].update(shard[rank])
        del shard
        del dealer
        if torch.device(str(payload_device)).type == "cuda":
            torch.cuda.empty_cache()
    if target_rank is not None:
        return merged
    return merged_payloads


def _make_dense_lut_resource_payloads(
    *,
    world_size: int,
    total_bits: int,
    specs: list[DenseSmallLUTSubsetProdsSpec],
    seed: int,
    dealer_device: str = "cpu",
    payload_device: str = "cpu",
    target_rank: int | None = None,
) -> list[dict[str, object]] | dict[str, object]:
    dealer = OfflineDealer(
        world_size=int(world_size),
        frac_bits=0,
        total_bits=int(total_bits),
        device=str(dealer_device),
        payload_device=str(payload_device),
        seed=int(seed),
        target_rank=None if target_rank is None else int(target_rank),
    )
    preload_dense_small_lut_resources_bundle(dealer, specs)
    return dealer.export_payloads()


def _make_point_selector_resource_payloads(
    *,
    world_size: int,
    specs: list[PointSelectorSubsetProdsSpec],
    seed: int,
    dealer_device: str = "cpu",
    payload_device: str = "cpu",
    target_rank: int | None = None,
) -> list[dict[str, object]] | dict[str, object]:
    dealer = OfflineDealer(
        world_size=int(world_size),
        frac_bits=0,
        total_bits=1,
        device=str(dealer_device),
        payload_device=str(payload_device),
        seed=int(seed),
        target_rank=None if target_rank is None else int(target_rank),
    )
    preload_point_selector_resources_bundle(dealer, specs)
    return dealer.export_payloads()


def _make_sign_resource_payloads(
    *,
    world_size: int,
    specs: list[_CollectedExpSignSpec],
    masks: dict[str, torch.Tensor],
    seed: int,
    dealer_device: str = "cpu",
    payload_device: str = "cpu",
    target_rank: int | None = None,
) -> list[dict[str, object]] | dict[str, object]:
    dealer = OfflineDealer(
        world_size=int(world_size),
        frac_bits=0,
        total_bits=17,
        device=str(dealer_device),
        payload_device=str(payload_device),
        seed=int(seed),
        target_rank=None if target_rank is None else int(target_rank),
    )
    for spec in specs:
        clear_mask = masks.get(spec.mask_prefix)
        if clear_mask is None:
            raise KeyError(f"missing exp_batchtr mask for {spec.mask_prefix}")
        preload_sign_subsetprods_resources_from_clear_mask(
            dealer,
            spec.subsetprods_spec,
            clear_mask.to(torch.int64),
            bit_offset=int(spec.bit_offset),
        )
    return dealer.export_payloads()


def _drop_keys(session: RealMPCSession, keys: list[str], *, release_prefixes: list[str]) -> None:
    payload = _query_local_preproc_payload(session)
    for key in keys:
        payload.pop(key, None)
    session.release_preproc(prefixes=release_prefixes, clear_cuda_cache=False)


def _query_local_preproc_payload(session: RealMPCSession) -> dict[str, object]:
    payload = session.preproc_cache.payload
    if isinstance(payload, ChainMap):
        local = payload.maps[0]
        if not isinstance(local, dict):
            raise TypeError("ChainMap local preproc payload must be a dict")
        return local
    if not isinstance(payload, dict):
        raise TypeError("preproc payload must be a dict-like mapping")
    return payload


def _drop_payload_keys_by_prefixes(
    session: RealMPCSession,
    *,
    prefixes: tuple[str, ...],
    exact_keys: tuple[str, ...] = (),
    release_prefixes: list[str],
) -> None:
    payload = _query_local_preproc_payload(session)
    keys_to_delete = [key for key in list(payload) if key.startswith(prefixes)]
    for key in exact_keys:
        keys_to_delete.append(str(key))
    _drop_keys(session, keys_to_delete, release_prefixes=release_prefixes)


def _drop_ltrand_batch_resources(session: RealMPCSession, batch_specs: list[LTRandSubsetProdsSpec]) -> None:
    generated_prefixes: list[str] = []
    exact_keys: list[str] = []
    release_prefixes: list[str] = []
    for spec in batch_specs:
        prefix = str(spec.prefix)
        generated_prefixes.extend([f"{prefix}/digit_", f"{prefix}/small_ltz_src"])
        for suffix in ("ideal_r1", "ideal_rhigh_bit"):
            exact_keys.append(f"{prefix}/{suffix}")
        release_prefixes.extend(
            [
                f"{prefix}/digit_",
                f"{prefix}/small_ltz_src",
                f"{prefix}/ideal_r1",
                f"{prefix}/ideal_rhigh_bit",
            ]
        )
    _drop_payload_keys_by_prefixes(
        session,
        prefixes=tuple(generated_prefixes),
        exact_keys=tuple(exact_keys),
        release_prefixes=release_prefixes,
    )


def _drop_small_ltz_batch_resources(session: RealMPCSession, batch_specs: list[SmallLTZSubsetProdsSpec]) -> None:
    generated_prefixes: list[str] = []
    release_prefixes: list[str] = []
    for spec in batch_specs:
        prefix = str(spec.prefix)
        generated_prefixes.extend(
            [f"{prefix}/lower", f"{prefix}/upper", f"{prefix}/mul", f"{prefix}/randbit"]
        )
        release_prefixes.extend([f"{prefix}/lower", f"{prefix}/upper", f"{prefix}/mul", f"{prefix}/randbit"])
    _drop_payload_keys_by_prefixes(
        session,
        prefixes=tuple(generated_prefixes),
        release_prefixes=release_prefixes,
    )


def _slice_preproc_entry(value: object, idx: int) -> torch.Tensor:
    unpacked = _unpack_compact_preproc_tensor(value)
    if unpacked is not None:
        sliced = unpacked[idx]
        if not sliced.is_contiguous():
            sliced = sliced.contiguous()
        return sliced.clone()
    if isinstance(value, torch.Tensor):
        sliced = value[idx]
        if not sliced.is_contiguous():
            sliced = sliced.contiguous()
        return sliced.clone()
    raise TypeError(f"unsupported preprocessing entry type for slicing: {type(value).__name__}")


def _tensor_from_preproc_entry(value: object) -> torch.Tensor:
    unpacked = _unpack_compact_preproc_tensor(value)
    if unpacked is not None:
        return unpacked.clone()
    if isinstance(value, torch.Tensor):
        return value.clone()
    raise TypeError(f"unsupported preprocessing entry type for tensor conversion: {type(value).__name__}")


def _finalize_grouped_small_ltz_batch_outputs(
    session: RealMPCSession,
    batch: _GroupedSmallLTZBatch,
) -> None:
    if batch.generated_slices is not None:
        existing_shift_output: torch.Tensor | None = None
        existing_table_output: torch.Tensor | None = None
        if len(batch.output_specs) == 1:
            output_spec = batch.output_specs[0]
            existing_shift = session.preproc_cache.payload.get(f"{output_spec.prefix}/shift_mask")
            existing_table = session.preproc_cache.payload.get(f"{output_spec.prefix}/ltz_table")
            if existing_shift is not None:
                existing_shift_output = _tensor_from_preproc_entry(existing_shift)
            if existing_table is not None:
                existing_table_output = _tensor_from_preproc_entry(existing_table)
        grouped_prefix_shape = (
            tuple(int(dim) for dim in batch.output_specs[0].shape)
            if len(batch.output_specs) == 1
            else (len(batch.output_specs), *tuple(int(dim) for dim in batch.output_specs[0].shape))
        )
        shift_output: torch.Tensor | None = None
        table_output: torch.Tensor | None = None
        release_prefixes: list[str] = []
        for generated_spec, ranges in zip(batch.generated_specs, batch.generated_slices):
            shift_key = f"{generated_spec.prefix}/shift_mask"
            table_key = f"{generated_spec.prefix}/ltz_table"
            try:
                shift_tensor = _tensor_from_preproc_entry(session.preproc_cache.payload[shift_key])
                table_tensor = _tensor_from_preproc_entry(session.preproc_cache.payload[table_key])
            except KeyError as exc:
                raise KeyError(f"slice-reassembled small_ltz output missing expected key {exc}") from exc
            if shift_output is None:
                shift_shape = (*grouped_prefix_shape, *tuple(int(dim) for dim in shift_tensor.shape[len(ranges) :]))
                if existing_shift_output is not None:
                    shift_output = existing_shift_output.to(device=shift_tensor.device, dtype=shift_tensor.dtype)
                else:
                    shift_output = torch.zeros(
                        shift_shape,
                        dtype=shift_tensor.dtype,
                        device=shift_tensor.device,
                    )
            if table_output is None:
                table_shape = (*grouped_prefix_shape, *tuple(int(dim) for dim in table_tensor.shape[len(ranges) :]))
                if existing_table_output is not None:
                    table_output = existing_table_output.to(device=table_tensor.device, dtype=table_tensor.dtype)
                else:
                    table_output = torch.zeros(
                        table_shape,
                        dtype=table_tensor.dtype,
                        device=table_tensor.device,
                    )
            slices = tuple(slice(int(start), int(end)) for start, end in ranges)
            shift_slices = slices + (slice(None),) * max(0, shift_output.dim() - len(slices))
            table_slices = slices + (slice(None),) * max(0, table_output.dim() - len(slices))
            shift_output[shift_slices] = shift_tensor
            table_output[table_slices] = table_tensor
            session.preproc_cache.payload.pop(shift_key, None)
            session.preproc_cache.payload.pop(table_key, None)
            release_prefixes.append(str(generated_spec.prefix))
        if shift_output is None or table_output is None:
            raise ValueError("slice-reassembled small_ltz batch produced no chunks")
        if len(batch.output_specs) == 1:
            output_spec = batch.output_specs[0]
            session.preproc_cache.set(
                f"{output_spec.prefix}/shift_mask",
                shift_output,
                ring_bits=int(output_spec.compare_ring_bits),
            )
            session.preproc_cache.set(
                f"{output_spec.prefix}/ltz_table",
                table_output,
                ring_bits=int(output_spec.table_ring_bits),
            )
        else:
            for idx, output_spec in enumerate(batch.output_specs):
                session.preproc_cache.set(
                    f"{output_spec.prefix}/shift_mask",
                    _slice_preproc_entry(shift_output, idx),
                    ring_bits=int(output_spec.compare_ring_bits),
                )
                session.preproc_cache.set(
                    f"{output_spec.prefix}/ltz_table",
                    _slice_preproc_entry(table_output, idx),
                    ring_bits=int(output_spec.table_ring_bits),
                )
        session.release_preproc(prefixes=release_prefixes, clear_cuda_cache=False)
        return

    if batch.split_axis is None:
        grouped_spec = batch.generated_specs[0]
        shift_key = f"{grouped_spec.prefix}/shift_mask"
        table_key = f"{grouped_spec.prefix}/ltz_table"
        try:
            shift_value = session.preproc_cache.payload[shift_key]
            table_value = session.preproc_cache.payload[table_key]
        except KeyError as exc:
            raise KeyError(f"grouped small_ltz output missing expected key {exc}") from exc

        for idx, output_spec in enumerate(batch.output_specs):
            session.preproc_cache.set(
                f"{output_spec.prefix}/shift_mask",
                _slice_preproc_entry(shift_value, idx),
                ring_bits=int(output_spec.compare_ring_bits),
            )
            session.preproc_cache.set(
                f"{output_spec.prefix}/ltz_table",
                _slice_preproc_entry(table_value, idx),
                ring_bits=int(output_spec.table_ring_bits),
            )

        session.preproc_cache.payload.pop(shift_key, None)
        session.preproc_cache.payload.pop(table_key, None)
        session.release_preproc(prefixes=[grouped_spec.prefix], clear_cuda_cache=False)
        return

    if len(batch.output_specs) != 1:
        raise ValueError("chunked small_ltz batches currently support exactly one output spec")
    output_spec = batch.output_specs[0]
    shift_parts: list[torch.Tensor] = []
    table_parts: list[torch.Tensor] = []
    release_prefixes: list[str] = []
    for generated_spec in batch.generated_specs:
        shift_key = f"{generated_spec.prefix}/shift_mask"
        table_key = f"{generated_spec.prefix}/ltz_table"
        try:
            shift_parts.append(_tensor_from_preproc_entry(session.preproc_cache.payload[shift_key]))
            table_parts.append(_tensor_from_preproc_entry(session.preproc_cache.payload[table_key]))
        except KeyError as exc:
            raise KeyError(f"chunked small_ltz output missing expected key {exc}") from exc
        session.preproc_cache.payload.pop(shift_key, None)
        session.preproc_cache.payload.pop(table_key, None)
        release_prefixes.append(str(generated_spec.prefix))
    session.preproc_cache.set(
        f"{output_spec.prefix}/shift_mask",
        torch.cat(shift_parts, dim=int(batch.split_axis)),
        ring_bits=int(output_spec.compare_ring_bits),
    )
    session.preproc_cache.set(
        f"{output_spec.prefix}/ltz_table",
        torch.cat(table_parts, dim=int(batch.split_axis)),
        ring_bits=int(output_spec.table_ring_bits),
    )
    session.release_preproc(prefixes=release_prefixes, clear_cuda_cache=False)


def _materialize_grouped_small_ltz_batches(
    session: RealMPCSession,
    batches: list[_GroupedSmallLTZBatch],
) -> None:
    if not batches:
        return
    generated_specs = [
        generated_spec
        for batch in batches
        for generated_spec in batch.generated_specs
    ]
    materialize_small_ltz_preproc_bundle_from_subsetprods(session, generated_specs)
    for batch in batches:
        _finalize_grouped_small_ltz_batch_outputs(session, batch)


def _materialize_grouped_small_ltz_batch(
    session: RealMPCSession,
    batch: _GroupedSmallLTZBatch,
) -> None:
    _materialize_grouped_small_ltz_batches(session, [batch])


def _drop_dense_lut_batch_resources(session: RealMPCSession, batch_specs: list[DenseSmallLUTSubsetProdsSpec]) -> None:
    generated_prefixes: list[str] = []
    release_prefixes: list[str] = []
    for spec in batch_specs:
        root = f"{spec.prefix}/subsetprods"
        generated_prefixes.append(root)
        release_prefixes.append(root)
    _drop_payload_keys_by_prefixes(
        session,
        prefixes=tuple(generated_prefixes),
        release_prefixes=release_prefixes,
    )


def _drop_point_selector_batch_resources(session: RealMPCSession, batch_specs: list[PointSelectorSubsetProdsSpec]) -> None:
    generated_prefixes: list[str] = []
    release_prefixes: list[str] = []
    for spec in batch_specs:
        root = f"{spec.prefix}/subsetprods"
        generated_prefixes.append(root)
        release_prefixes.append(root)
    _drop_payload_keys_by_prefixes(
        session,
        prefixes=tuple(generated_prefixes),
        release_prefixes=release_prefixes,
    )


def _drop_sign_batch_resources(session: RealMPCSession, batch_specs: list[_CollectedExpSignSpec]) -> None:
    generated_prefixes: list[str] = []
    release_prefixes: list[str] = []
    for spec in batch_specs:
        root = str(spec.subsetprods_spec.prefix)
        generated_prefixes.append(root)
        release_prefixes.append(root)
    _drop_payload_keys_by_prefixes(
        session,
        prefixes=tuple(generated_prefixes),
        release_prefixes=release_prefixes,
    )


def _expected_generated_keys(
    ltrand_specs: list[LTRandSubsetProdsSpec],
    small_ltz_specs: list[SmallLTZSubsetProdsSpec],
    dense_lut_specs: list[DenseSmallLUTSubsetProdsSpec],
    point_selector_specs: list[PointSelectorSubsetProdsSpec],
    sign_specs: list[_CollectedExpSignSpec],
    *,
    extra_keys: set[str] | None = None,
) -> set[str]:
    expected: set[str] = set()
    for spec in ltrand_specs:
        expected.update(
            {
                f"{spec.prefix}/r_mask",
                f"{spec.prefix}/r1",
                f"{spec.prefix}/rhigh",
                f"{spec.prefix}/sign_tables_concat",
            }
        )
        if spec.include_small_ltz:
            expected.update(
                {
                    f"{spec.prefix}/small_ltz/shift_mask",
                    f"{spec.prefix}/small_ltz/ltz_table",
                }
            )
    for spec in small_ltz_specs:
        expected.update({f"{spec.prefix}/shift_mask", f"{spec.prefix}/ltz_table"})
    for spec in dense_lut_specs:
        expected.update({f"{spec.prefix}/shift_mask", f"{spec.prefix}/lut_table"})
    for spec in point_selector_specs:
        expected.update({f"{spec.prefix}/shift_mask", f"{spec.prefix}/selector_neg_shift"})
    for spec in sign_specs:
        expected.add(str(spec.subsetprods_spec.output_key))
    if extra_keys:
        expected.update(str(key) for key in extra_keys)
    return expected


def _expected_model_owner_private_linear_keys(*, prefix: str, n_layer: int) -> set[str]:
    expected: set[str] = set()
    for layer_idx in range(int(n_layer)):
        layer_prefix = f"{prefix}/layer{layer_idx}"
        for matmul_name in ("qkv", "attn_proj", "mlp_fc", "mlp_proj"):
            expected.update(
                {
                    f"{layer_prefix}/{matmul_name}/matmul/a",
                    f"{layer_prefix}/{matmul_name}/matmul/base",
                }
            )
    expected.update(
        {
            f"{prefix}/lm_head/matmul/a",
            f"{prefix}/lm_head/matmul/base",
        }
    )
    return expected


def _expected_preloaded_secret_shared_private_linear_keys(*, prefix: str, n_layer: int) -> set[str]:
    expected: set[str] = set()
    for layer_idx in range(int(n_layer)):
        layer_prefix = f"{prefix}/layer{layer_idx}"
        for matmul_name in ("qkv", "attn_proj", "mlp_fc", "mlp_proj"):
            expected.update(
                {
                    f"{layer_prefix}/{matmul_name}/matmul/a",
                    f"{layer_prefix}/{matmul_name}/matmul/b",
                    f"{layer_prefix}/{matmul_name}/matmul/base",
                    f"{layer_prefix}/{matmul_name}/matmul/masked_right",
                }
            )
    expected.update(
        {
            f"{prefix}/lm_head/matmul/a",
            f"{prefix}/lm_head/matmul/b",
            f"{prefix}/lm_head/matmul/base",
            f"{prefix}/lm_head/matmul/masked_right",
        }
    )
    return expected


def _prepare_base_payloads_and_specs(
    *,
    world_size: int,
    frac_bits: int,
    total_bits: int,
    truncation_mode: str,
    model_dir: Path,
    gelu_path: Path,
    layernorm_path: Path,
    input_shape: tuple[int, int],
    prefix: str,
    model_weight_visibility: str,
    output_positions: int | None,
    dealer_device: str,
    payload_device: str = "cpu",
    target_rank: int | None = None,
) -> tuple[
    dict[str, object] | list[dict[str, object]],
    list[LTRandSubsetProdsSpec],
    list[SmallLTZSubsetProdsSpec],
    list[DenseSmallLUTSubsetProdsSpec],
    list[PointSelectorSubsetProdsSpec],
    list[_CollectedExpSignSpec],
    dict[str, torch.Tensor],
]:
    dealer = _SubsetprodsE2EBaseDealer(
        world_size=int(world_size),
        frac_bits=int(frac_bits),
        total_bits=int(total_bits),
        device=str(dealer_device),
        payload_device=str(payload_device),
        seed=20260410,
        truncation_mode=str(truncation_mode),
        target_rank=None if target_rank is None else int(target_rank),
    )
    preload_fn = preload_private_gpt2 if str(model_weight_visibility) == "private" else preload_public_gpt2
    preload_fn(
        dealer,
        model_dir=model_dir,
        input_shape=input_shape,
        gelu_path=gelu_path,
        layernorm_path=layernorm_path,
        prefix=str(prefix),
        output_positions=output_positions,
    )
    base_payloads = dealer.export_payloads()
    return (
        base_payloads,
        dealer.ltrand_specs,
        dealer.small_ltz_specs,
        dealer.dense_lut_specs,
        dealer.point_selector_specs,
        dealer.exp_sign_specs,
        dealer.exp_batchtr_masks,
    )


def _base_preproc_cache_meta(
    *,
    world_size: int,
    frac_bits: int,
    total_bits: int,
    truncation_mode: str,
    model_dir: Path,
    gelu_path: Path,
    layernorm_path: Path,
    input_shape: tuple[int, int],
    prefix: str,
    model_weight_visibility: str,
    output_positions: int | None,
) -> dict[str, object]:
    protocols_path = ROOT / "real_mpc_code" / "protocols.py"
    layernorm_structured_path = ROOT / "real_mpc_code" / "layernorm_structured.py"
    return {
        "world_size": int(world_size),
        "frac_bits": int(frac_bits),
        "total_bits": int(total_bits),
        "truncation_mode": str(truncation_mode),
        "model_dir": str(Path(model_dir).resolve()),
        "model_dir_mtime_ns": int((Path(model_dir) / "model.safetensors").stat().st_mtime_ns),
        "gelu_path": str(Path(gelu_path).resolve()),
        "gelu_path_mtime_ns": int(Path(gelu_path).stat().st_mtime_ns),
        "layernorm_path": str(Path(layernorm_path).resolve()),
        "layernorm_path_mtime_ns": int(Path(layernorm_path).stat().st_mtime_ns),
        "input_shape": tuple(int(v) for v in input_shape),
        "prefix": str(prefix),
        "model_weight_visibility": str(model_weight_visibility),
        "output_positions": None if output_positions is None else int(output_positions),
        "protocols_py_mtime_ns": int(protocols_path.stat().st_mtime_ns),
        "layernorm_structured_py_mtime_ns": int(layernorm_structured_path.stat().st_mtime_ns) if layernorm_structured_path.exists() else None,
        "layernorm_structured_runtime_override": os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME"),
        "insecure_plaintext_layernorm_override": os.environ.get("ACTFUNCTION_INSECURE_PLAINTEXT_LAYERNORM"),
    }


def _base_preproc_cache_file(cache_dir: Path | str, *, rank: int) -> Path:
    return Path(cache_dir) / f"rank{int(rank)}_base_preproc.pt"


@contextmanager
def _optional_file_lock(lock_path: Path | None):
    if lock_path is None:
        yield
        return
    import fcntl

    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _load_base_preproc_cache(
    cache_dir: Path | str,
    *,
    rank: int,
    expected_meta: dict[str, object],
) -> tuple[
    dict[str, object],
    list[LTRandSubsetProdsSpec],
    list[SmallLTZSubsetProdsSpec],
    list[DenseSmallLUTSubsetProdsSpec],
    list[PointSelectorSubsetProdsSpec],
    list[_CollectedExpSignSpec],
    dict[str, torch.Tensor],
] | None:
    cache_file = _base_preproc_cache_file(cache_dir, rank=rank)
    if not cache_file.exists():
        return None
    cached = torch.load(cache_file, map_location="cpu", weights_only=False)
    if not isinstance(cached, dict) or cached.get("meta") != expected_meta:
        return None
    if "point_selector_specs" not in cached:
        return None
    return (
        dict(cached["base_payloads"]),
        list(cached["ltrand_specs"]),
        list(cached["small_ltz_specs"]),
        list(cached["dense_lut_specs"]),
        list(cached["point_selector_specs"]),
        list(cached["sign_specs"]),
        dict(cached["exp_batchtr_masks"]),
    )


def _save_base_preproc_cache(
    cache_dir: Path | str,
    *,
    rank: int,
    meta: dict[str, object],
    base_payloads: dict[str, object],
    ltrand_specs: list[LTRandSubsetProdsSpec],
    small_ltz_specs: list[SmallLTZSubsetProdsSpec],
    dense_lut_specs: list[DenseSmallLUTSubsetProdsSpec],
    point_selector_specs: list[PointSelectorSubsetProdsSpec],
    sign_specs: list[_CollectedExpSignSpec],
    exp_batchtr_masks: dict[str, torch.Tensor],
) -> None:
    cache_file = _base_preproc_cache_file(cache_dir, rank=rank)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "meta": meta,
            "base_payloads": dict(base_payloads),
            "ltrand_specs": list(ltrand_specs),
            "small_ltz_specs": list(small_ltz_specs),
            "dense_lut_specs": list(dense_lut_specs),
            "point_selector_specs": list(point_selector_specs),
            "sign_specs": list(sign_specs),
            "exp_batchtr_masks": dict(exp_batchtr_masks),
        },
        cache_file,
    )


def _validate_generated_examples(
    session: RealMPCSession,
    *,
    ltrand_specs: list[LTRandSubsetProdsSpec],
    small_ltz_specs: list[SmallLTZSubsetProdsSpec],
) -> None:
    if ltrand_specs:
        spec = ltrand_specs[0]
        load_ltrand_preproc(
            session,
            str(spec.prefix),
            input_ring_bits=int(spec.input_ring_bits),
            trunc_bits=int(spec.trunc_bits),
            digit_bits=int(spec.digit_bits),
            output_ring_bits=int(spec.output_ring_bits),
            frac_bits=0,
            out_frac_bits=0,
            small_ltz_use_b2a=bool(spec.small_ltz_use_b2a),
            include_small_ltz=bool(spec.include_small_ltz),
        )
    if small_ltz_specs:
        spec = small_ltz_specs[0]
        load_small_ltz_preproc(
            session,
            str(spec.prefix),
            compare_ring_bits=int(spec.compare_ring_bits),
            output_ring_bits=int(spec.output_ring_bits),
            out_frac_bits=0,
            use_b2a=bool(int(spec.table_ring_bits) == 1),
        )


def _instantiate_benchmark_model(args: argparse.Namespace, *, device: torch.device):
    model_cls = RealPrivateGPT2LM if str(args.model_weight_visibility) == "private" else RealPublicGPT2LM
    template_session = RealMPCSession(
        frac_bits=int(args.frac_bits),
        total_bits=int(args.total_bits),
        device=device,
        preproc_cache=PreprocCache({}),
        truncation_mode=str(args.truncation_mode),
        enable_timing=False,
    )
    return model_cls(
        template_session,
        model_dir=args.model_dir,
        gelu_path=args.gelu_path,
        layernorm_path=args.layernorm_path,
        device=device,
        online_preproc_mode=str(args.online_preproc_mode),
        output_positions=None if args.output_positions is None else int(args.output_positions),
    )


def _prefill_reusable_resource_payloads(
    *,
    args: argparse.Namespace,
    rank: int,
    device: torch.device,
    ltrand_batches: list[list[LTRandSubsetProdsSpec]],
    small_ltz_batches: list[_GroupedSmallLTZBatch],
    dense_lut_batches: list[list[DenseSmallLUTSubsetProdsSpec]],
    point_selector_batches: list[list[PointSelectorSubsetProdsSpec]],
    sign_batches: list[list[_CollectedExpSignSpec]],
    exp_batchtr_masks: dict[str, torch.Tensor],
) -> tuple[dict[str, list[dict[str, object]]], dict[str, float]]:
    payload_device = str(args.generated_output_device)
    small_ltz_payload_device = _small_ltz_dealer_payload_device(args)
    reusable_payloads: dict[str, list[dict[str, object]]] = {
        "ltrand": [],
        "small_ltz": [],
        "dense_lut": [],
        "point_selector": [],
        "exp_sign": [],
    }
    prefill_time_s = {kind: 0.0 for kind in reusable_payloads}

    for batch_idx, batch in enumerate(ltrand_batches):
        started = time.perf_counter()
        payloads = _make_ltrand_resource_payloads(
            world_size=int(args.world_size),
            total_bits=max(int(args.total_bits), max(int(spec.input_ring_bits) for spec in batch)),
            specs=batch,
            seed=int(args.seed) + batch_idx,
            dealer_device=str(args.dealer_device),
            payload_device=payload_device,
            target_rank=rank,
        )
        if not isinstance(payloads, dict):
            raise TypeError("target-rank ltrand payload prefill must return a single payload dict")
        reusable_payloads["ltrand"].append(
            _prepare_query_payload(
                payloads,
                payload_device=payload_device,
                device=device,
                stage_to_device=False,
            )
        )
        prefill_time_s["ltrand"] += time.perf_counter() - started

    for batch_idx, batch in enumerate(small_ltz_batches):
        started = time.perf_counter()
        payloads = _make_small_ltz_resource_payloads(
            world_size=int(args.world_size),
            specs=list(batch.generated_specs),
            seed=int(args.seed) + 1000 + batch_idx,
            dealer_device=str(args.dealer_device),
            payload_device=small_ltz_payload_device,
            target_rank=rank,
        )
        if not isinstance(payloads, dict):
            raise TypeError("target-rank small_ltz payload prefill must return a single payload dict")
        reusable_payloads["small_ltz"].append(
            _prepare_query_payload(
                payloads,
                payload_device=small_ltz_payload_device,
                device=device,
                stage_to_device=False,
            )
        )
        prefill_time_s["small_ltz"] += time.perf_counter() - started

    for batch_idx, batch in enumerate(dense_lut_batches):
        started = time.perf_counter()
        payloads = _make_dense_lut_resource_payloads(
            world_size=int(args.world_size),
            total_bits=int(args.total_bits),
            specs=batch,
            seed=int(args.seed) + 2000 + batch_idx,
            dealer_device=str(args.dealer_device),
            payload_device=payload_device,
            target_rank=rank,
        )
        if not isinstance(payloads, dict):
            raise TypeError("target-rank dense_lut payload prefill must return a single payload dict")
        reusable_payloads["dense_lut"].append(
            _prepare_query_payload(
                payloads,
                payload_device=payload_device,
                device=device,
                stage_to_device=False,
            )
        )
        prefill_time_s["dense_lut"] += time.perf_counter() - started

    for batch_idx, batch in enumerate(point_selector_batches):
        started = time.perf_counter()
        payloads = _make_point_selector_resource_payloads(
            world_size=int(args.world_size),
            specs=batch,
            seed=int(args.seed) + 2500 + batch_idx,
            dealer_device=str(args.dealer_device),
            payload_device=payload_device,
            target_rank=rank,
        )
        if not isinstance(payloads, dict):
            raise TypeError("target-rank point_selector payload prefill must return a single payload dict")
        reusable_payloads["point_selector"].append(
            _prepare_query_payload(
                payloads,
                payload_device=payload_device,
                device=device,
                stage_to_device=False,
            )
        )
        prefill_time_s["point_selector"] += time.perf_counter() - started

    for batch_idx, batch in enumerate(sign_batches):
        started = time.perf_counter()
        payloads = _make_sign_resource_payloads(
            world_size=int(args.world_size),
            specs=batch,
            masks=exp_batchtr_masks,
            seed=int(args.seed) + 3000 + batch_idx,
            dealer_device=str(args.dealer_device),
            payload_device=payload_device,
            target_rank=rank,
        )
        if not isinstance(payloads, dict):
            raise TypeError("target-rank exp_sign payload prefill must return a single payload dict")
        reusable_payloads["exp_sign"].append(
            _prepare_query_payload(
                payloads,
                payload_device=payload_device,
                device=device,
                stage_to_device=False,
            )
        )
        prefill_time_s["exp_sign"] += time.perf_counter() - started

    return reusable_payloads, prefill_time_s


def _run_full_query_iteration(
    *,
    args: argparse.Namespace,
    rank: int,
    device: torch.device,
    input_ids: torch.Tensor,
    base_payloads_resident: dict[str, object],
    ltrand_specs: list[LTRandSubsetProdsSpec],
    small_ltz_specs: list[SmallLTZSubsetProdsSpec],
    dense_lut_specs: list[DenseSmallLUTSubsetProdsSpec],
    point_selector_specs: list[PointSelectorSubsetProdsSpec],
    sign_specs: list[_CollectedExpSignSpec],
    exp_batchtr_masks: dict[str, torch.Tensor],
    ltrand_batches: list[list[LTRandSubsetProdsSpec]],
    small_ltz_batches: list[_GroupedSmallLTZBatch],
    dense_lut_batches: list[list[DenseSmallLUTSubsetProdsSpec]],
    point_selector_batches: list[list[PointSelectorSubsetProdsSpec]],
    sign_batches: list[list[_CollectedExpSignSpec]],
    model_template,
    reusable_resource_payloads: dict[str, list[dict[str, object]]] | None,
    query_index: int,
    validate_generated_examples: bool,
    verify_reference: bool,
) -> dict[str, object]:
    # Per-query execution begins here. Everything below is either charged to the
    # measured query itself or reported separately in this query record.
    query_total_start = time.perf_counter()
    # Synchronize both ranks so the per-query wall clock has a clean start.
    query_start_sync_start = time.perf_counter()
    _distributed_barrier()
    query_start_sync_time_s = time.perf_counter() - query_start_sync_start
    # Charge all per-query setup and dealer work into one coarse dealer phase.
    dealer_preproc_rank_elapsed = 0.0
    offline_rank_elapsed = 0.0
    online_rank_elapsed = 0.0
    offline_batch_records: list[dict[str, object]] = []
    payload_device = str(args.generated_output_device)
    small_ltz_payload_device = _small_ltz_dealer_payload_device(args)
    dealer_phase_start = time.perf_counter()
    local_input_ids = input_ids.to(device=device, dtype=torch.long)
    # Create a new session whose preproc cache starts from a writable overlay on
    # top of the static resident base payload map collected during setup.
    session = RealMPCSession(
        frac_bits=int(args.frac_bits),
        total_bits=int(args.total_bits),
        device=device,
        preproc_cache=PreprocCache(_clone_preproc_payload(base_payloads_resident)),
        truncation_mode=str(args.truncation_mode),
        enable_timing=bool(args.profile),
    )
    session.reset_online_stats()
    model_template.bind_session(session)
    if hasattr(model_template, "prepare_static_online_state"):
        model_template.prepare_static_online_state(prefix=str(args.prefix))
    # Anything beyond this key set is fresh per-query payload generated below.
    base_key_set = set(_query_local_preproc_payload(session))
    _synchronize_device(device)
    dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
    # LTRand path: for each grouped batch, either generate fresh target-rank
    # dealer payloads or pull a reused batch, then stage them into the session
    # cache before one fused subset-products materialization pass.
    for batch_idx, batch in enumerate(ltrand_batches):
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline ltrand batch {batch_idx + 1}/{len(ltrand_batches)} count={len(batch)}")
        dealer_phase_start = time.perf_counter()
        if reusable_resource_payloads is None:
            payloads = _make_ltrand_resource_payloads(
                world_size=int(args.world_size),
                total_bits=max(int(args.total_bits), max(int(spec.input_ring_bits) for spec in batch)),
                specs=batch,
                seed=int(args.seed) + (query_index * 10000) + batch_idx,
                dealer_device=str(args.dealer_device),
                payload_device=payload_device,
                target_rank=rank,
            )
            if not isinstance(payloads, dict):
                raise TypeError("target-rank ltrand payload generation must return a single payload dict")
            staged_payloads = _prepare_query_payload(
                payloads,
                payload_device=payload_device,
                device=device,
                stage_to_device=True,
            )
        else:
            staged_payloads = _prepare_query_payload(
                reusable_resource_payloads["ltrand"][batch_idx],
                payload_device=payload_device,
                device=device,
                stage_to_device=True,
            )
        session.preproc_cache.payload.update(staged_payloads)
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        materialize_ltrand_preproc_bundle_from_subsetprods(session, batch)
        _synchronize_device(device)
        _drop_ltrand_batch_resources(session, batch)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if ltrand_specs:
        offline_batch_records.append(
            {
                "kind": "ltrand",
                "fused_batches": int(len(ltrand_batches)),
                "count": int(len(ltrand_specs)),
            }
        )

    # small_ltz path: grouped batches may be further split into materialization
    # waves so the benchmark can cap peak staged payload size during execution.
    all_small_ltz_generated_specs = [
        generated_spec
        for batch in small_ltz_batches
        for generated_spec in batch.generated_specs
    ]
    small_ltz_batch_index_by_id = {id(batch): idx for idx, batch in enumerate(small_ltz_batches)}
    small_ltz_waves = _make_small_ltz_materialization_waves(
        small_ltz_batches,
        target_entries=_small_ltz_materialization_target_entries(int(args.small_ltz_batch_target_entries)),
        target_payload_bytes=_small_ltz_materialization_target_bytes(),
    )
    for wave_idx, wave in enumerate(small_ltz_waves):
        _log_progress(
            bool(args.progress),
            rank,
            f"query {query_index + 1}: offline small_ltz wave {wave_idx + 1}/{len(small_ltz_waves)} generated_specs={len([generated_spec for batch in wave for generated_spec in batch.generated_specs])}",
        )
        # Each wave stages all payloads for the batches in that wave, then
        # realizes the wave in one grouped subset-products materialization pass.
        wave_generated_specs = [
            generated_spec
            for batch in wave
            for generated_spec in batch.generated_specs
        ]
        dealer_phase_start = time.perf_counter()
        for batch in wave:
            batch_idx = int(small_ltz_batch_index_by_id[id(batch)])
            if reusable_resource_payloads is None:
                payloads = _make_small_ltz_resource_payloads(
                    world_size=int(args.world_size),
                    specs=list(batch.generated_specs),
                    seed=int(args.seed) + (query_index * 10000) + 1000 + batch_idx,
                    dealer_device=str(args.dealer_device),
                    payload_device=small_ltz_payload_device,
                    target_rank=rank,
                )
                if not isinstance(payloads, dict):
                    raise TypeError("target-rank small_ltz payload generation must return a single payload dict")
                staged_payloads = _prepare_query_payload(
                    payloads,
                    payload_device=small_ltz_payload_device,
                    device=device,
                    stage_to_device=True,
                )
            else:
                staged_payloads = _prepare_query_payload(
                    reusable_resource_payloads["small_ltz"][batch_idx],
                    payload_device=small_ltz_payload_device,
                    device=device,
                    stage_to_device=True,
                )
            session.preproc_cache.payload.update(staged_payloads)
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        _materialize_grouped_small_ltz_batches(session, wave)
        _synchronize_device(device)
        _drop_small_ltz_batch_resources(session, wave_generated_specs)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if small_ltz_batches:
        offline_batch_records.append(
            {
                "kind": "small_ltz",
                "fused_batches": int(len(small_ltz_batches)),
                "materialization_waves": int(len(small_ltz_waves)),
                "count": int(len(small_ltz_specs)),
                "generated_spec_count": int(len(all_small_ltz_generated_specs)),
            }
        )

    # Dense LUT path: same shape as ltrand, but for dense lookup-table
    # preprocessing collected from the nonlinear GPT-2 operators.
    for batch_idx, batch in enumerate(dense_lut_batches):
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline dense_lut batch {batch_idx + 1}/{len(dense_lut_batches)} count={len(batch)}")
        dealer_phase_start = time.perf_counter()
        if reusable_resource_payloads is None:
            payloads = _make_dense_lut_resource_payloads(
                world_size=int(args.world_size),
                total_bits=int(args.total_bits),
                specs=batch,
                seed=int(args.seed) + (query_index * 10000) + 2000 + batch_idx,
                dealer_device=str(args.dealer_device),
                payload_device=payload_device,
                target_rank=rank,
            )
            if not isinstance(payloads, dict):
                raise TypeError("target-rank dense_lut payload generation must return a single payload dict")
            staged_payloads = _prepare_query_payload(
                payloads,
                payload_device=payload_device,
                device=device,
                stage_to_device=True,
            )
        else:
            staged_payloads = _prepare_query_payload(
                reusable_resource_payloads["dense_lut"][batch_idx],
                payload_device=payload_device,
                device=device,
                stage_to_device=True,
            )
        session.preproc_cache.payload.update(staged_payloads)
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        materialize_dense_small_lut_bundle_from_subsetprods(session, batch)
        _synchronize_device(device)
        _drop_dense_lut_batch_resources(session, batch)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if dense_lut_specs:
        offline_batch_records.append(
            {
                "kind": "dense_lut",
                "fused_batches": int(len(dense_lut_batches)),
                "count": int(len(dense_lut_specs)),
            }
        )

    # Point-selector LUT path: materialize the random one-hot selector from
    # subset products, then the online phase rotates and lifts it with B2A.
    for batch_idx, batch in enumerate(point_selector_batches):
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline point_selector batch {batch_idx + 1}/{len(point_selector_batches)} count={len(batch)}")
        dealer_phase_start = time.perf_counter()
        if reusable_resource_payloads is None:
            payloads = _make_point_selector_resource_payloads(
                world_size=int(args.world_size),
                specs=batch,
                seed=int(args.seed) + (query_index * 10000) + 2500 + batch_idx,
                dealer_device=str(args.dealer_device),
                payload_device=payload_device,
                target_rank=rank,
            )
            if not isinstance(payloads, dict):
                raise TypeError("target-rank point_selector payload generation must return a single payload dict")
            staged_payloads = _prepare_query_payload(
                payloads,
                payload_device=payload_device,
                device=device,
                stage_to_device=True,
            )
        else:
            staged_payloads = _prepare_query_payload(
                reusable_resource_payloads["point_selector"][batch_idx],
                payload_device=payload_device,
                device=device,
                stage_to_device=True,
            )
        session.preproc_cache.payload.update(staged_payloads)
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        materialize_point_selector_bundle_from_subsetprods(session, batch)
        _synchronize_device(device)
        _drop_point_selector_batch_resources(session, batch)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if point_selector_specs:
        offline_batch_records.append(
            {
                "kind": "point_selector",
                "fused_batches": int(len(point_selector_batches)),
                "count": int(len(point_selector_specs)),
            }
        )

    # Sign / exp path: materialize the collected sign-table resources that come
    # from the radix softmax exponent preprocessing.
    for batch_idx, batch in enumerate(sign_batches):
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline exp_sign batch {batch_idx + 1}/{len(sign_batches)} count={len(batch)}")
        dealer_phase_start = time.perf_counter()
        if reusable_resource_payloads is None:
            payloads = _make_sign_resource_payloads(
                world_size=int(args.world_size),
                specs=batch,
                masks=exp_batchtr_masks,
                seed=int(args.seed) + (query_index * 10000) + 3000 + batch_idx,
                dealer_device=str(args.dealer_device),
                payload_device=payload_device,
                target_rank=rank,
            )
            if not isinstance(payloads, dict):
                raise TypeError("target-rank exp_sign payload generation must return a single payload dict")
            staged_payloads = _prepare_query_payload(
                payloads,
                payload_device=payload_device,
                device=device,
                stage_to_device=True,
            )
        else:
            staged_payloads = _prepare_query_payload(
                reusable_resource_payloads["exp_sign"][batch_idx],
                payload_device=payload_device,
                device=device,
                stage_to_device=True,
            )
        session.preproc_cache.payload.update(staged_payloads)
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        materialize_sign_preproc_bundle_from_subsetprods(
            session,
            [spec.subsetprods_spec for spec in batch],
        )
        _synchronize_device(device)
        _drop_sign_batch_resources(session, batch)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if sign_specs:
        offline_batch_records.append(
            {
                "kind": "exp_sign",
                "fused_batches": int(len(sign_batches)),
                "count": int(len(sign_specs)),
            }
        )

    # Optional correctness canary: load one example of the generated nonlinear
    # preprocessing objects so broken payload generation fails early.
    offline_phase_start = time.perf_counter()
    if validate_generated_examples:
        _validate_generated_examples(session, ltrand_specs=ltrand_specs, small_ltz_specs=small_ltz_specs)

    # Private fixed-weight linear preprocessing is treated as another offline
    # materialization component when the bound model exposes it.
    if hasattr(model_template, "prepare_offline_private_linears"):
        _synchronize_device(device)
        model_template.prepare_offline_private_linears(
            prefix=str(args.prefix),
            input_shape=tuple(input_ids.shape),
        )
        _synchronize_device(device)
        offline_batch_records.append(
            {
                "kind": "private_static_linear",
                "count": 1,
            }
        )

    # Snapshot the communicator state after offline preprocessing and verify
    # that the generated query-local payload keys match the collected specs.
    offline_report = session.cost_report()
    offline_preproc_storage_bits = int(offline_report["preproc_storage_bits_per_party"])
    offline_preproc_logical_bits = int(offline_report.get("preproc_logical_bits_per_party", 0))
    generated_keys = set(_query_local_preproc_payload(session)) - base_key_set
    extra_expected_keys: set[str] = set()
    missing_preloaded_private_linear_keys: list[str] = []
    if str(args.model_weight_visibility) == "private":
        if private_linear_mode_name() == "model_owner_preproc":
            extra_expected_keys = _expected_model_owner_private_linear_keys(
                prefix=str(args.prefix),
                n_layer=int(model_template.n_layer),
            )
        elif private_linear_mode_name() == "secret_shared":
            expected_preloaded_private_linear_keys = _expected_preloaded_secret_shared_private_linear_keys(
                prefix=str(args.prefix),
                n_layer=int(model_template.n_layer),
            )
            missing_preloaded_private_linear_keys = sorted(expected_preloaded_private_linear_keys - base_key_set)
    expected_keys = _expected_generated_keys(
        ltrand_specs,
        small_ltz_specs,
        dense_lut_specs,
        point_selector_specs,
        sign_specs,
        extra_keys=extra_expected_keys,
    )
    missing_generated_keys = sorted(expected_keys - generated_keys)
    excess_generated_keys = sorted(generated_keys - expected_keys)
    offline_rank_elapsed += time.perf_counter() - offline_phase_start
    offline_rank_times = _gather_rank_times(offline_rank_elapsed, device=device)
    offline_slower_elapsed = max(float(value) for value in offline_rank_times)

    # Online execution begins here. This coarse phase includes prepare_online,
    # synchronization, forward, reveal, and optional plaintext verification.
    online_phase_start = time.perf_counter()
    if bool(args.progress):
        print(
            f"[rank {rank}] query {query_index}: prepare_online start",
            flush=True,
        )
    model_template.prepare_online(
        input_shape=tuple(input_ids.shape),
        prefix=str(args.prefix),
        eager_warm=False,
    )
    _synchronize_device(device)
    if bool(args.progress):
        print(
            f"[rank {rank}] query {query_index}: prepare_online done",
            flush=True,
        )
    session.reset_online_stats()
    _distributed_barrier()
    _synchronize_device(device)
    if bool(args.progress):
        print(
            f"[rank {rank}] query {query_index}: forward start",
            flush=True,
        )
    forward_start = time.perf_counter()
    logits = model_template.forward(
        local_input_ids,
        prefix=str(args.prefix),
        output_positions=None if args.output_positions is None else int(args.output_positions),
    )
    _synchronize_device(device)
    forward_time = time.perf_counter() - forward_start
    if bool(args.progress):
        print(
            f"[rank {rank}] query {query_index}: forward done",
            flush=True,
        )

    reveal_mode = str(args.reveal_mode)
    timed_reveal = reveal_mode == "timed"
    untimed_final_reveal = reveal_mode == "untimed"
    reveal_time = 0.0
    last_revealed = None
    if timed_reveal:
        if bool(args.progress):
            print(
                f"[rank {rank}] query {query_index}: timed reveal start",
                flush=True,
            )
        reveal_start = time.perf_counter()
        revealed = logits.reveal_encoded()
        _synchronize_device(device)
        reveal_time = time.perf_counter() - reveal_start
        last_revealed = revealed.detach().cpu()
        if bool(args.progress):
            print(
                f"[rank {rank}] query {query_index}: timed reveal done",
                flush=True,
            )
    elif untimed_final_reveal and verify_reference:
        if bool(args.progress):
            print(
                f"[rank {rank}] query {query_index}: untimed reveal start",
                flush=True,
            )
        revealed = logits.reveal_encoded()
        _synchronize_device(device)
        last_revealed = revealed.detach().cpu()
        if bool(args.progress):
            print(
                f"[rank {rank}] query {query_index}: untimed reveal done",
                flush=True,
            )
    last_online_report = session.cost_report()
    _distributed_barrier()

    verification: dict[str, object] = {
        "generated_key_count": int(len(generated_keys)),
        "expected_generated_key_count": int(len(expected_keys)),
        "missing_generated_keys": missing_generated_keys,
        "excess_generated_keys": excess_generated_keys,
        "missing_preloaded_private_linear_keys": missing_preloaded_private_linear_keys,
    }
    if verify_reference and last_revealed is not None and not bool(args.skip_reference_verification):
        if bool(args.progress):
            print(
                f"[rank {rank}] query {query_index}: reference verification start",
                flush=True,
            )
        reference_model = RealPublicGPT2LM(
            None,
            model_dir=args.model_dir,
            gelu_path=args.gelu_path,
            layernorm_path=args.layernorm_path,
            device="cpu",
            frac_bits=int(args.frac_bits),
            total_bits=int(args.total_bits),
            output_positions=None if args.output_positions is None else int(args.output_positions),
        )
        expected = reference_model.forward_reference_encoded(
            input_ids,
            output_positions=None if args.output_positions is None else int(args.output_positions),
        )
        verification.update(
            compute_next_token_metrics(last_revealed, expected.cpu(), frac_bits=int(args.frac_bits))
        )
        if bool(args.progress):
            print(
                f"[rank {rank}] query {query_index}: reference verification done",
                flush=True,
            )
    online_rank_elapsed = time.perf_counter() - online_phase_start
    online_rank_times = _gather_rank_times(online_rank_elapsed, device=device)
    online_slower_elapsed = max(float(value) for value in online_rank_times)
    dealer_rank_times = _gather_rank_times(dealer_preproc_rank_elapsed, device=device)
    dealer_preproc_slower_elapsed = max(float(value) for value in dealer_rank_times)

    # Derive the final online/offline communication numbers and the different
    # timing boundaries reported to the evaluation harness and paper tables.
    online_total_time = float(online_slower_elapsed)
    online_stage_preproc_storage_bits = int(last_online_report["preproc_storage_bits_per_party"]) - offline_preproc_storage_bits
    online_stage_preproc_logical_bits = int(last_online_report.get("preproc_logical_bits_per_party", 0)) - offline_preproc_logical_bits
    offline_theoretical_comm_bytes = _theoretical_communication_bytes_from_report(offline_report)
    online_theoretical_comm_bytes = _theoretical_communication_bytes_from_report(last_online_report)
    offline_effective_payload_bytes = _effective_payload_bytes_from_communicator(dict(offline_report["communicator"]))
    online_effective_payload_bytes = _effective_payload_bytes_from_communicator(dict(last_online_report["communicator"]))
    attributed_rank_time_s = (
        float(query_start_sync_time_s)
        + float(dealer_preproc_rank_elapsed)
        + float(offline_rank_elapsed)
        + float(online_rank_elapsed)
    )
    _synchronize_device(device)
    # query_elapsed is the true wall time on this rank; the benchmark reports
    # the slower-rank wall as query_wall_time_s.
    query_elapsed = time.perf_counter() - query_total_start
    rank_query_times = _gather_rank_times(query_elapsed, device=device)
    query_slower_elapsed = max(float(value) for value in rank_query_times)

    # Return the full per-query record. The caller aggregates these records over
    # setup warmup queries and measured fresh queries.
    return {
        "query_index": int(query_index),
        "verification": verification,
        "offline": {
            "rank_elapsed_s": float(offline_rank_elapsed),
            "slower_rank_elapsed_s": float(offline_slower_elapsed),
            "communication": dict(offline_report["communicator"]),
            "cost_report": offline_report,
            "batch_records": offline_batch_records,
        },
        "handoff": {
            "prepare_online_time_s": 0.0,
        },
        "phase_profile": {
            "query_start_sync_time_s": float(query_start_sync_time_s),
            "dealer_preproc_rank_time_s": float(dealer_preproc_rank_elapsed),
            "dealer_preproc_slower_rank_time_s": float(dealer_preproc_slower_elapsed),
            "offline_phase_rank_time_s": float(offline_rank_elapsed),
            "offline_phase_slower_rank_time_s": float(offline_slower_elapsed),
            "online_phase_rank_time_s": float(online_rank_elapsed),
            "online_phase_slower_rank_time_s": float(online_slower_elapsed),
            "attributed_rank_time_s": float(attributed_rank_time_s),
            "query_wall_rank_time_s": float(query_elapsed),
            "query_wall_slower_rank_time_s": float(query_slower_elapsed),
            "residual_unattributed_time_s": float(query_elapsed - attributed_rank_time_s),
        },
        "online": {
            "forward_time_s": float(forward_time),
            "reveal_time_s": float(reveal_time),
            "online_total_time_s": float(online_total_time),
            "preproc_storage_bits_delta_from_offline": int(online_stage_preproc_storage_bits),
            "preproc_logical_bits_delta_from_offline": int(online_stage_preproc_logical_bits),
            "communication": dict(last_online_report["communicator"]),
            "cost_report": last_online_report,
        },
        "totals": {
            "e2e_time_s": float(offline_slower_elapsed + online_total_time),
            "query_wall_time_s": float(query_slower_elapsed),
            "shaft_matched_time_s": float(offline_slower_elapsed + forward_time),
            "artifact_matched_time_s": float(
                float(dealer_preproc_slower_elapsed)
                + float(offline_slower_elapsed)
                + float(online_total_time)
            ),
            "communication_bytes_per_party": int(offline_effective_payload_bytes + online_effective_payload_bytes),
            "effective_communication_bytes_per_party": int(offline_effective_payload_bytes + online_effective_payload_bytes),
            "transport_communication_bytes_per_party": int(offline_report["communicator"]["bytes"]) + int(last_online_report["communicator"]["bytes"]),
            "theoretical_communication_bytes_per_party": int(offline_theoretical_comm_bytes + online_theoretical_comm_bytes),
            "communication_rounds": int(offline_report["communicator"]["rounds"]) + int(last_online_report["communicator"]["rounds"]),
            "communication_time_s": float(offline_report["communicator"]["time"]) + float(last_online_report["communicator"]["time"]),
        },
    }


def _summarize_query_benchmark_results(
    *,
    args: argparse.Namespace,
    rank: int,
    device: torch.device,
    backend: str,
    bootstrap_time_s: float,
    benchmark_command_time_s: float,
    collect_specs_time_s: float,
    batch_specs_time_s: float,
    preload_untimed_total_s: float,
    model_template_init_time_s: float,
    resource_payload_prefill_time_s: dict[str, float],
    setup_phase_time_s: float,
    setup_warmup_records: list[dict[str, object]],
    measured_query_records: list[dict[str, object]],
    ltrand_specs: list[LTRandSubsetProdsSpec],
    small_ltz_specs: list[SmallLTZSubsetProdsSpec],
    dense_lut_specs: list[DenseSmallLUTSubsetProdsSpec],
    point_selector_specs: list[PointSelectorSubsetProdsSpec],
    sign_specs: list[_CollectedExpSignSpec],
    ltrand_batches: list[list[LTRandSubsetProdsSpec]],
    small_ltz_batches: list[_GroupedSmallLTZBatch],
    dense_lut_batches: list[list[DenseSmallLUTSubsetProdsSpec]],
    point_selector_batches: list[list[PointSelectorSubsetProdsSpec]],
    sign_batches: list[list[_CollectedExpSignSpec]],
    warmup_runs: int,
    fresh_query_runs: int,
    setup_warmup_queries: int,
    unsafe_reuse_resource_payloads: bool,
) -> dict[str, object]:
    if not measured_query_records:
        raise ValueError("measured_query_records must be non-empty")

    mean_offline_slower = statistics.fmean(record["offline"]["slower_rank_elapsed_s"] for record in measured_query_records)
    mean_e2e = statistics.fmean(record["totals"]["e2e_time_s"] for record in measured_query_records)
    mean_query_wall = statistics.fmean(record["totals"]["query_wall_time_s"] for record in measured_query_records)
    mean_shaft_matched = statistics.fmean(record["totals"]["shaft_matched_time_s"] for record in measured_query_records)
    mean_artifact_matched = statistics.fmean(
        record["totals"]["artifact_matched_time_s"] for record in measured_query_records
    )
    mean_effective_bytes = statistics.fmean(
        record["totals"]["effective_communication_bytes_per_party"] for record in measured_query_records
    )
    mean_transport_bytes = statistics.fmean(
        record["totals"]["transport_communication_bytes_per_party"] for record in measured_query_records
    )
    mean_theoretical_bytes = statistics.fmean(
        record["totals"]["theoretical_communication_bytes_per_party"] for record in measured_query_records
    )
    mean_rounds = statistics.fmean(record["totals"]["communication_rounds"] for record in measured_query_records)
    mean_comm_time = statistics.fmean(record["totals"]["communication_time_s"] for record in measured_query_records)
    mean_query_start_sync = statistics.fmean(
        record["phase_profile"]["query_start_sync_time_s"] for record in measured_query_records
    )
    mean_dealer_preproc_rank = statistics.fmean(
        record["phase_profile"]["dealer_preproc_rank_time_s"] for record in measured_query_records
    )
    mean_dealer_preproc_slower = statistics.fmean(
        record["phase_profile"]["dealer_preproc_slower_rank_time_s"] for record in measured_query_records
    )
    mean_offline_phase_rank = statistics.fmean(
        record["phase_profile"]["offline_phase_rank_time_s"] for record in measured_query_records
    )
    mean_offline_phase_slower = statistics.fmean(
        record["phase_profile"]["offline_phase_slower_rank_time_s"] for record in measured_query_records
    )
    mean_online_phase_rank = statistics.fmean(
        record["phase_profile"]["online_phase_rank_time_s"] for record in measured_query_records
    )
    mean_online_phase_slower = statistics.fmean(
        record["phase_profile"]["online_phase_slower_rank_time_s"] for record in measured_query_records
    )
    mean_attributed_rank = statistics.fmean(
        record["phase_profile"]["attributed_rank_time_s"] for record in measured_query_records
    )
    mean_residual = statistics.fmean(
        record["phase_profile"]["residual_unattributed_time_s"] for record in measured_query_records
    )
    last_record = measured_query_records[-1]
    primary_metric_name = (
        "mean_query_wall_time_s"
        if int(fresh_query_runs) > 1 or int(setup_warmup_queries) > 0
        else str(args.primary_metric_name)
    )

    return {
        "config": {
            "benchmark_mode": str(args.benchmark_mode),
            "benchmark_mode_description": str(args.benchmark_mode_description),
            "primary_metric_name": str(primary_metric_name),
            "seq_len": int(args.seq_len),
            "prompt": str(args.prompt),
            "world_size": int(args.world_size),
            "device": str(device),
            "rank": int(rank),
            "rendezvous": str(args.rendezvous),
            "distributed_backend": str(backend),
            "dealer_device": str(args.dealer_device),
            "base_preproc_payload_device": None if args.base_preproc_payload_device is None else str(args.base_preproc_payload_device),
            "base_preproc_resident_device": None if args.base_preproc_resident_device is None else str(args.base_preproc_resident_device),
            "base_preproc_lock_file": None if args.base_preproc_lock_file is None else str(args.base_preproc_lock_file),
            "resource_prefill_lock_file": None if args.resource_prefill_lock_file is None else str(args.resource_prefill_lock_file),
            "frac_bits": int(args.frac_bits),
            "total_bits": int(args.total_bits),
            "ring_plan": str(getattr(args, "ring_plan", DEFAULT_RING_PLAN)),
            "linear_ring_bits": None if args.linear_ring_bits is None else int(args.linear_ring_bits),
            "linear_ring_schedule": str(args.linear_ring_schedule),
            "truncation_mode": str(args.truncation_mode),
            "layernorm_final_trunc_mode": _resolve_layernorm_final_trunc_mode(args.truncation_mode),
            "softmax_mode": str(radix_softmax_mode_name()),
            "softmax_refine_trunc_impl": os.environ.get("ACTFUNCTION_SOFTMAX_REFINE_TRUNC_IMPL", "").strip() or "mode_aware",
            "online_preproc_mode": str(args.online_preproc_mode),
            "model_weight_visibility": str(args.model_weight_visibility),
            "private_linear_mode": private_linear_mode_name(),
            "private_linear_owner_rank": int(args.private_linear_owner_rank),
            "private_linear_mode_matches": list(private_linear_mode_matches()),
            "layernorm_structured_runtime_override": os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME"),
            "layernorm_structured_runtime_mode_override": os.environ.get("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME_MODE"),
            "insecure_plaintext_layernorm_enabled": bool(
                os.environ.get("ACTFUNCTION_INSECURE_PLAINTEXT_LAYERNORM", "").strip().lower() in {"1", "true", "yes", "on"}
            ),
            "direct_e2e_shortcuts": {
                "dense_lut": bool(_use_direct_dense_lut()),
                "exp_sign": bool(_use_direct_exp_sign()),
                "small_ltz": bool(_use_direct_small_ltz()),
                "ltrand": bool(_use_direct_ltrand()),
                "small_ltz_matches": list(_direct_small_ltz_match_tokens()),
                "ltrand_matches": list(_direct_ltrand_match_tokens()),
            },
            "paper_safety_checks_passed": True,
            "output_positions": None if args.output_positions is None else int(args.output_positions),
            "reveal_mode": str(args.reveal_mode),
            "warmup_runs": int(warmup_runs),
            "requested_warmup_runs": int(args.warmup_runs),
            "benchmark_runs": int(args.benchmark_runs),
            "fresh_query_runs": int(fresh_query_runs),
            "setup_warmup_queries": int(setup_warmup_queries),
            "unsafe_reuse_resource_payloads_across_queries": bool(unsafe_reuse_resource_payloads),
            "generated_output_device": str(args.generated_output_device),
        },
        "collected_counts": {
            "ltrand_specs": int(len(ltrand_specs)),
            "small_ltz_specs": int(len(small_ltz_specs)),
            "dense_lut_specs": int(len(dense_lut_specs)),
            "point_selector_specs": int(len(point_selector_specs)),
            "exp_sign_specs": int(len(sign_specs)),
            "ltrand_batches": int(len(ltrand_batches)),
            "small_ltz_batches": int(len(small_ltz_batches)),
            "dense_lut_batches": int(len(dense_lut_batches)),
            "point_selector_batches": int(len(point_selector_batches)),
            "sign_batches": int(len(sign_batches)),
        },
        "setup_phase": {
            "collect_specs_time_s": float(collect_specs_time_s),
            "batch_specs_time_s": float(batch_specs_time_s),
            "preload_untimed_total_s": float(preload_untimed_total_s),
            "model_template_init_time_s": float(model_template_init_time_s),
            "resource_payload_prefill_time_by_kind_s": {
                key: float(value) for key, value in resource_payload_prefill_time_s.items()
            },
            "resource_payload_prefill_total_s": float(sum(resource_payload_prefill_time_s.values())),
            "setup_total_time_s": float(setup_phase_time_s),
            "warmup_query_wall_time_s": _summarize(
                [record["totals"]["query_wall_time_s"] for record in setup_warmup_records]
            ),
            "warmup_e2e_time_s": _summarize([record["totals"]["e2e_time_s"] for record in setup_warmup_records]),
        },
        "verification": dict(last_record["verification"]),
        "offline": {
            "rank_elapsed_s": float(statistics.fmean(record["offline"]["rank_elapsed_s"] for record in measured_query_records)),
            "slower_rank_elapsed_s": float(mean_offline_slower),
            "communication": dict(last_record["offline"]["communication"]),
            "cost_report": last_record["offline"]["cost_report"],
            "batch_records": list(last_record["offline"]["batch_records"]),
        },
        "handoff": {
            "prepare_online_time_s": 0.0,
        },
        "preload_untimed": {
            "collect_specs_time_s": float(collect_specs_time_s),
            "batch_specs_time_s": float(batch_specs_time_s),
            "total_time_s": float(preload_untimed_total_s),
        },
        "phase_profile": {
            "benchmark_command_time_s": float(benchmark_command_time_s),
            "bootstrap_time_s": float(bootstrap_time_s),
            "query_start_sync_time_s": float(mean_query_start_sync),
            "dealer_preproc_rank_time_s": float(mean_dealer_preproc_rank),
            "dealer_preproc_slower_rank_time_s": float(mean_dealer_preproc_slower),
            "offline_phase_rank_time_s": float(mean_offline_phase_rank),
            "offline_phase_slower_rank_time_s": float(mean_offline_phase_slower),
            "online_phase_rank_time_s": float(mean_online_phase_rank),
            "online_phase_slower_rank_time_s": float(mean_online_phase_slower),
            "warmup_total_time_s": 0.0,
            "attributed_rank_time_s": float(mean_attributed_rank),
            "residual_unattributed_time_s": float(mean_residual),
        },
        "online": {
            "forward_time_s": _summarize([record["online"]["forward_time_s"] for record in measured_query_records]),
            "reveal_time_s": _summarize([record["online"]["reveal_time_s"] for record in measured_query_records]),
            "online_total_time_s": _summarize(
                [record["online"]["online_total_time_s"] for record in measured_query_records]
            ),
            "preproc_storage_bits_delta_from_offline": int(last_record["online"]["preproc_storage_bits_delta_from_offline"]),
            "preproc_logical_bits_delta_from_offline": int(last_record["online"]["preproc_logical_bits_delta_from_offline"]),
            "communication": dict(last_record["online"]["communication"]),
            "cost_report": last_record["online"]["cost_report"],
        },
        "repeated_queries": {
            "query_wall_time_s": _summarize([record["totals"]["query_wall_time_s"] for record in measured_query_records]),
            "e2e_time_s": _summarize([record["totals"]["e2e_time_s"] for record in measured_query_records]),
            "shaft_matched_time_s": _summarize(
                [record["totals"]["shaft_matched_time_s"] for record in measured_query_records]
            ),
            "artifact_matched_time_s": _summarize(
                [record["totals"]["artifact_matched_time_s"] for record in measured_query_records]
            ),
            "records": measured_query_records,
        },
        "totals": {
            "e2e_time_s": float(mean_e2e),
            "cold_start_e2e_time_s": float(preload_untimed_total_s + setup_phase_time_s + mean_e2e),
            "shaft_matched_time_s": float(mean_shaft_matched),
            "artifact_matched_time_s": float(mean_artifact_matched),
            "communication_bytes_per_party": int(round(mean_effective_bytes)),
            "effective_communication_bytes_per_party": int(round(mean_effective_bytes)),
            "transport_communication_bytes_per_party": int(round(mean_transport_bytes)),
            "theoretical_communication_bytes_per_party": int(round(mean_theoretical_bytes)),
            "communication_rounds": int(round(mean_rounds)),
            "communication_time_s": float(mean_comm_time),
            "mean_query_wall_time_s": float(mean_query_wall),
        },
    }


def _run_distributed_benchmark(args: argparse.Namespace) -> dict[str, object]:
    """Run the paper-facing distributed GPT-2 benchmark and return the JSON summary.

    Read this function as the top-level benchmark timeline:

    1. Bootstrap:
       - initialize distributed/CrypTen state
       - select the prompt and input ids
       - this becomes ``bootstrap_time_s``

    2. Untimed static setup:
       - collect the model's reusable preprocessing specs and base payloads
       - batch those specs into grouped ltrand / small_ltz / LUT / sign jobs
       - instantiate the reusable model template
       - optionally cache only the static base payload/spec state
       - these costs are reported separately under ``preload_untimed`` /
         ``setup_phase`` and are excluded from the per-query timing metrics

    3. Optional setup warmup queries:
       - execute full fresh queries that are intentionally excluded from the
         measured averages
       - used to pay one-time runtime warmup costs before the reported queries

    4. Measured fresh queries:
       - each query runs through ``_run_full_query_iteration``
       - that function performs, in order:
         a) fresh dealer payload generation
         b) payload staging into the session cache
         c) offline secure preprocessing materialization
         d) online model preparation / forward / optional reveal
         e) optional plaintext reference verification on the last query

    The returned summary contains several timing boundaries from the same run:

    - ``query_wall_time_s``:
      slower-rank wall time for the whole measured query body
    - ``e2e_time_s``:
      offline phase + online phase, both on the slower rank
    - ``shaft_matched_time_s``:
      offline secure preprocessing + forward only
    - ``artifact_matched_time_s``:
      dealer generation/staging + offline phase + online phase on the slower
      rank; excludes one-time setup and the pre-query benchmark barrier

    Communication counters come from the real communicator used during the run.
    They are not reconstructed from a formula in this function.
    """
    # Overall command wall. This is larger than the paper-facing per-query
    # metrics because it also includes bootstrap, static setup, and warmup.
    benchmark_total_start = time.perf_counter()
    bootstrap_start = time.perf_counter()

    # Resolve process-local runtime settings and initialize the real distributed
    # MPC environment that all later communication/timing comes from.
    _force_benchmark_softmax_mode()
    rank = int(args.rank)
    device = torch.device(str(args.device))
    warmup_runs = max(0, int(args.warmup_runs))
    fresh_query_runs = max(1, int(args.fresh_query_runs))
    setup_warmup_queries = max(0, int(args.setup_warmup_queries))
    unsafe_reuse_resource_payloads = bool(args.unsafe_reuse_resource_payloads_across_queries)
    backend = _resolve_distributed_backend(device, str(args.distributed_backend))
    _configure_distributed_env(
        rank=rank,
        world_size=int(args.world_size),
        rendezvous=str(args.rendezvous),
        backend=backend,
    )
    crypten_cfg.communicator.verbose = True
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
        ensure_exclusive_cuda_device(device)
    crypten.init()

    # Build the actual prompt tensor that every warmup/measured query will use.
    # This prompt selection is charged to bootstrap, not to the measured query.
    input_ids = torch.tensor(
        [list(_select_input_ids(prompt=str(args.prompt), prompts_path=args.prompts_path, max_input_tokens=args.max_input_tokens))],
        dtype=torch.long,
    )
    bootstrap_time_s = time.perf_counter() - bootstrap_start
    if int(input_ids.shape[1]) != int(args.seq_len):
        raise ValueError(f"selected prompt length {int(input_ids.shape[1])} does not match requested seq_len={int(args.seq_len)}")

    # Static setup before any measured query:
    # collect reusable preprocessing specs/base payloads and batch them into the
    # grouped jobs that each fresh query will realize.
    preload_untimed_start = time.perf_counter()
    _log_progress(bool(args.progress), rank, "collecting base payloads and specs")
    collect_specs_start = time.perf_counter()

    # Describe the static setup state we are willing to reuse across runs. This
    # cache only covers reusable base payload/spec metadata, not consumable
    # per-query dealer material.
    cache_meta = _base_preproc_cache_meta(
        world_size=int(args.world_size),
        frac_bits=int(args.frac_bits),
        total_bits=int(args.total_bits),
        truncation_mode=str(args.truncation_mode),
        model_dir=args.model_dir,
        gelu_path=args.gelu_path,
        layernorm_path=args.layernorm_path,
        input_shape=tuple(input_ids.shape),
        prefix=str(args.prefix),
        model_weight_visibility=str(args.model_weight_visibility),
        output_positions=None if args.output_positions is None else int(args.output_positions),
    )
    cached_base = None
    if args.base_preproc_cache_dir is not None:
        cached_base = _load_base_preproc_cache(
            args.base_preproc_cache_dir,
            rank=rank,
            expected_meta=cache_meta,
        )
    if cached_base is None:
        with _optional_file_lock(args.base_preproc_lock_file):
            if args.base_preproc_cache_dir is not None:
                cached_base = _load_base_preproc_cache(
                    args.base_preproc_cache_dir,
                    rank=rank,
                    expected_meta=cache_meta,
                )
            if cached_base is None:
                base_payload_device = (
                    str(args.base_preproc_payload_device)
                    if args.base_preproc_payload_device is not None
                    else (str(device) if args.base_preproc_cache_dir is None else "cpu")
                )
                # Walk the GPT-2 model once to collect all nonlinear preprocessing
                # requirements and the reusable base payload dictionary for this rank.
                (
                    base_payloads,
                    ltrand_specs,
                    small_ltz_specs,
                    dense_lut_specs,
                    point_selector_specs,
                    sign_specs,
                    exp_batchtr_masks,
                ) = _prepare_base_payloads_and_specs(
                    world_size=int(args.world_size),
                    frac_bits=int(args.frac_bits),
                    total_bits=int(args.total_bits),
                    truncation_mode=str(args.truncation_mode),
                    model_dir=args.model_dir,
                    gelu_path=args.gelu_path,
                    layernorm_path=args.layernorm_path,
                    input_shape=tuple(input_ids.shape),
                    prefix=str(args.prefix),
                    model_weight_visibility=str(args.model_weight_visibility),
                    output_positions=None if args.output_positions is None else int(args.output_positions),
                    dealer_device=str(args.dealer_device),
                    payload_device=base_payload_device,
                    target_rank=rank,
                )
                if torch.device(str(args.dealer_device)).type == "cuda":
                    torch.cuda.empty_cache()
                if args.base_preproc_cache_dir is not None:
                    _save_base_preproc_cache(
                        args.base_preproc_cache_dir,
                        rank=rank,
                        meta=cache_meta,
                        base_payloads=base_payloads,
                        ltrand_specs=ltrand_specs,
                        small_ltz_specs=small_ltz_specs,
                        dense_lut_specs=dense_lut_specs,
                        point_selector_specs=point_selector_specs,
                        sign_specs=sign_specs,
                        exp_batchtr_masks=exp_batchtr_masks,
                    )
    if cached_base is not None:
        # Reuse the static payload/spec state from the base cache. Fresh query
        # dealer payloads are still generated later unless unsafe reuse is on.
        (
            base_payloads,
            ltrand_specs,
            small_ltz_specs,
            dense_lut_specs,
            point_selector_specs,
            sign_specs,
            exp_batchtr_masks,
        ) = cached_base
    collect_specs_time_s = time.perf_counter() - collect_specs_start
    _log_progress(bool(args.progress), rank, "finished collecting base payloads and specs")

    # Group homogeneous collected specs so each measured query can realize them
    # in larger fused jobs instead of one primitive invocation at a time.
    batch_specs_start = time.perf_counter()
    ltrand_batches = _batch_by_signature(
        ltrand_specs,
        lambda spec: (
            tuple(spec.shape),
            int(spec.input_ring_bits),
            int(spec.trunc_bits),
            int(spec.digit_bits),
            int(spec.output_ring_bits),
            bool(spec.small_ltz_use_b2a),
            bool(spec.include_small_ltz),
        ),
        max_batch_size=int(args.max_group_batch_size),
    )
    small_ltz_batches = _make_grouped_small_ltz_batches(
        small_ltz_specs,
        prefix=str(args.prefix),
        max_batch_size=int(args.max_small_ltz_batch_size),
        target_table_entries=int(args.small_ltz_batch_target_entries),
    )
    dense_lut_batches = _batch_by_signature(
        dense_lut_specs,
        lambda spec: (
            tuple(spec.shape),
            int(spec.input_ring_bits),
            int(spec.output_ring_bits),
            tuple(int(value) for value in (
                spec.public_vectors if spec.public_vectors is not None else spec.values_fp
            ).reshape(-1).tolist()),
        ),
        max_batch_size=int(args.max_dense_lut_batch_size),
    )
    point_selector_batches = _batch_by_signature(
        point_selector_specs,
        lambda spec: (
            tuple(spec.shape),
            int(spec.input_ring_bits),
        ),
        max_batch_size=int(args.max_dense_lut_batch_size),
    )
    sign_batches = _batch_by_signature(
        sign_specs,
        lambda spec: (
            tuple(spec.subsetprods_spec.shape),
            int(spec.subsetprods_spec.digit_bit_width),
            int(spec.subsetprods_spec.compare_ring_bits),
            int(spec.bit_offset),
        ),
        max_batch_size=int(args.max_sign_batch_size),
    )
    batch_specs_time_s = time.perf_counter() - batch_specs_start
    preload_untimed_total_s = time.perf_counter() - preload_untimed_start

    # Move the static base payload map onto the requested resident device once.
    # The paper-facing two-party path keeps it on the active device; same-host
    # stress runs can keep it on CPU to avoid multiplying GPU residency by the
    # number of local ranks.
    base_resident_device = (
        torch.device(str(args.base_preproc_resident_device))
        if args.base_preproc_resident_device is not None
        else device
    )
    if base_resident_device.type == device.type:
        base_payloads_resident = _stage_preproc_payload(base_payloads, device=device)
    else:
        base_payloads_resident = base_payloads

    # These runtime overrides pin the benchmark to the intended output device
    # and disable the online-only radix linear shortcut while the benchmark is
    # running. They are restored in the finally block below.
    previous_output_device = os.environ.get("ACTFUNCTION_PREP_OUTPUT_DEVICE")
    previous_radix_linear = os.environ.get("ACTFUNCTION_RADIX_FP16_LINEAR")
    os.environ["ACTFUNCTION_PREP_OUTPUT_DEVICE"] = str(args.generated_output_device)
    if _radix_online_only_enabled():
        os.environ["ACTFUNCTION_RADIX_FP16_LINEAR"] = "0"

    try:
        _log_progress(
            bool(args.progress),
            rank,
            (
                "collected "
                f"{len(ltrand_specs)} ltrand, "
                f"{len(small_ltz_specs)} small_ltz, "
                f"{len(dense_lut_specs)} dense_lut, "
                f"{len(point_selector_specs)} point_selector, "
                f"{len(sign_specs)} exp_sign specs"
            ),
        )
        setup_phase_start = time.perf_counter()
        reusable_resource_payloads = None
        resource_payload_prefill_time_s = {
            "ltrand": 0.0,
            "small_ltz": 0.0,
            "dense_lut": 0.0,
            "point_selector": 0.0,
            "exp_sign": 0.0,
        }
        # Optional unsafe mode: pre-generate consumable per-query dealer payloads
        # once and reuse them across measured queries. This is off on the
        # paper-facing path and is surfaced explicitly in the output summary.
        if unsafe_reuse_resource_payloads:
            with _optional_file_lock(args.resource_prefill_lock_file):
                reusable_resource_payloads, resource_payload_prefill_time_s = _prefill_reusable_resource_payloads(
                    args=args,
                    rank=rank,
                    device=device,
                    ltrand_batches=ltrand_batches,
                    small_ltz_batches=small_ltz_batches,
                    dense_lut_batches=dense_lut_batches,
                    point_selector_batches=point_selector_batches,
                    sign_batches=sign_batches,
                    exp_batchtr_masks=exp_batchtr_masks,
                )
                if torch.device(str(args.dealer_device)).type == "cuda":
                    torch.cuda.empty_cache()

        # Build the reusable GPT-2 model template once. Per-query timing starts
        # later inside _run_full_query_iteration, so this initialization is not
        # part of the measured query metrics.
        model_template_init_start = time.perf_counter()
        model_template = _instantiate_benchmark_model(args, device=device)
        _synchronize_device(device)
        model_template_init_time_s = time.perf_counter() - model_template_init_start
        setup_warmup_records: list[dict[str, object]] = []
        # Setup warmup queries execute the full fresh-query path but are
        # excluded from the reported measured-query means below.
        for warm_idx in range(setup_warmup_queries):
            _log_progress(bool(args.progress), rank, f"setup warmup query {warm_idx + 1}/{setup_warmup_queries}")
            setup_warmup_records.append(
                _run_full_query_iteration(
                    args=args,
                    rank=rank,
                    device=device,
                    input_ids=input_ids,
                    base_payloads_resident=base_payloads_resident,
                    ltrand_specs=ltrand_specs,
                    small_ltz_specs=small_ltz_specs,
                    dense_lut_specs=dense_lut_specs,
                    point_selector_specs=point_selector_specs,
                    sign_specs=sign_specs,
                    exp_batchtr_masks=exp_batchtr_masks,
                    ltrand_batches=ltrand_batches,
                    small_ltz_batches=small_ltz_batches,
                    dense_lut_batches=dense_lut_batches,
                    point_selector_batches=point_selector_batches,
                    sign_batches=sign_batches,
                    model_template=model_template,
                    reusable_resource_payloads=reusable_resource_payloads,
                    query_index=100000 + warm_idx,
                    validate_generated_examples=(warm_idx == 0),
                    verify_reference=False,
                )
            )
        setup_phase_time_s = time.perf_counter() - setup_phase_start
        measured_query_records: list[dict[str, object]] = []

        # These are the paper-facing fresh measured queries. Each one includes
        # fresh dealer generation unless unsafe reuse is explicitly enabled.
        for query_idx in range(fresh_query_runs):
            _log_progress(bool(args.progress), rank, f"measured query {query_idx + 1}/{fresh_query_runs}")
            measured_query_records.append(
                _run_full_query_iteration(
                    args=args,
                    rank=rank,
                    device=device,
                    input_ids=input_ids,
                    base_payloads_resident=base_payloads_resident,
                    ltrand_specs=ltrand_specs,
                    small_ltz_specs=small_ltz_specs,
                    dense_lut_specs=dense_lut_specs,
                    point_selector_specs=point_selector_specs,
                    sign_specs=sign_specs,
                    exp_batchtr_masks=exp_batchtr_masks,
                    ltrand_batches=ltrand_batches,
                    small_ltz_batches=small_ltz_batches,
                    dense_lut_batches=dense_lut_batches,
                    point_selector_batches=point_selector_batches,
                    sign_batches=sign_batches,
                    model_template=model_template,
                    reusable_resource_payloads=reusable_resource_payloads,
                    query_index=query_idx,
                    validate_generated_examples=False,
                    verify_reference=(query_idx == fresh_query_runs - 1),
                )
            )

        # Collapse the per-query records into the final JSON summary. This is
        # where the benchmark publishes the different timing boundaries such as
        # query_wall_time_s, e2e_time_s, shaft_matched_time_s, and
        # artifact_matched_time_s.
        benchmark_command_time_s = time.perf_counter() - benchmark_total_start
        return _summarize_query_benchmark_results(
            args=args,
            rank=rank,
            device=device,
            backend=backend,
            bootstrap_time_s=bootstrap_time_s,
            benchmark_command_time_s=benchmark_command_time_s,
            collect_specs_time_s=collect_specs_time_s,
            batch_specs_time_s=batch_specs_time_s,
            preload_untimed_total_s=preload_untimed_total_s,
            model_template_init_time_s=model_template_init_time_s,
            resource_payload_prefill_time_s=resource_payload_prefill_time_s,
            setup_phase_time_s=setup_phase_time_s,
            setup_warmup_records=setup_warmup_records,
            measured_query_records=measured_query_records,
            ltrand_specs=ltrand_specs,
            small_ltz_specs=small_ltz_specs,
            dense_lut_specs=dense_lut_specs,
            point_selector_specs=point_selector_specs,
            sign_specs=sign_specs,
            ltrand_batches=ltrand_batches,
            small_ltz_batches=small_ltz_batches,
            dense_lut_batches=dense_lut_batches,
            point_selector_batches=point_selector_batches,
            sign_batches=sign_batches,
            warmup_runs=warmup_runs,
            fresh_query_runs=fresh_query_runs,
            setup_warmup_queries=setup_warmup_queries,
            unsafe_reuse_resource_payloads=unsafe_reuse_resource_payloads,
        )
    finally:
        # Tear down the distributed runtime and restore any environment
        # overrides so later commands start from a clean process state.
        crypten.uninit()
        if previous_output_device is None:
            os.environ.pop("ACTFUNCTION_PREP_OUTPUT_DEVICE", None)
        else:
            os.environ["ACTFUNCTION_PREP_OUTPUT_DEVICE"] = previous_output_device
        if previous_radix_linear is None:
            os.environ.pop("ACTFUNCTION_RADIX_FP16_LINEAR", None)
        else:
            os.environ["ACTFUNCTION_RADIX_FP16_LINEAR"] = previous_radix_linear


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark end-to-end GPT-2 preprocessing + online inference with subset-products-generated nonlinear preprocessing.")
    parser.add_argument(
        "--benchmark-mode",
        choices=tuple(BENCHMARK_MODE_PRESETS.keys()),
        default="current_e2e_next_token",
        help="Named benchmark preset controlling output scope and the primary reported metric.",
    )
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--prompt", type=str, default="A 64-token prompt for GPT2")
    parser.add_argument("--prompts-path", type=Path, default=DEFAULT_PROMPTS_PATH)
    parser.add_argument("--max-input-tokens", type=int, default=64)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--rendezvous", type=str, required=True)
    parser.add_argument("--distributed-backend", type=str, default="auto")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dealer-device", type=str, default=None)
    parser.add_argument("--frac-bits", type=int, default=12)
    parser.add_argument("--total-bits", type=int, default=None)
    parser.add_argument("--ring-plan", choices=RING_PLAN_CHOICES, default=DEFAULT_RING_PLAN)
    parser.add_argument("--linear-ring-bits", type=int, default=None)
    parser.add_argument("--linear-ring-schedule", choices=("auto", "islands", "per_matmul", "norm_inputs"), default="auto")
    parser.add_argument("--truncation-mode", choices=("exact", "local", "probabilistic"), default="local")
    parser.add_argument("--model-weight-visibility", choices=("private", "public"), default="private")
    parser.add_argument(
        "--private-linear-mode",
        choices=("secret_shared", "model_owner_preproc", "masked_right"),
        default="secret_shared",
    )
    parser.add_argument("--private-linear-owner-rank", type=int, default=0)
    parser.add_argument("--online-preproc-mode", choices=("resident", "layer_stream", "softmax_stream"), default="resident")
    parser.add_argument("--output-positions", type=str, default=None)
    parser.add_argument("--reveal-mode", choices=("timed", "untimed", "none"), default=None)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--benchmark-runs", type=int, default=1)
    parser.add_argument("--fresh-query-runs", type=int, default=1)
    parser.add_argument("--setup-warmup-queries", type=int, default=0)
    parser.add_argument("--unsafe-reuse-resource-payloads-across-queries", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-group-batch-size", type=int, default=None)
    parser.add_argument("--max-small-ltz-batch-size", type=int, default=4096)
    parser.add_argument("--small-ltz-batch-target-entries", type=int, default=None)
    parser.add_argument("--max-dense-lut-batch-size", type=int, default=24)
    parser.add_argument("--max-sign-batch-size", type=int, default=24)
    parser.add_argument("--generated-output-device", type=str, default="cuda")
    parser.add_argument("--profile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=20260410)
    parser.add_argument("--prefix", type=str, default="gpt2")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--gelu-path", type=Path, default=DEFAULT_GELU_PATH)
    parser.add_argument("--layernorm-path", type=Path, default=DEFAULT_LAYERNORM_PATH)
    parser.add_argument("--base-preproc-cache-dir", type=Path, default=None)
    parser.add_argument("--base-preproc-payload-device", type=str, default=None)
    parser.add_argument("--base-preproc-resident-device", type=str, default=None)
    parser.add_argument("--base-preproc-lock-file", type=Path, default=None)
    parser.add_argument("--resource-prefill-lock-file", type=Path, default=None)
    parser.add_argument("--skip-reference-verification", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()

def run_from_args(args: argparse.Namespace) -> tuple[dict[str, object], Path]:
    _apply_benchmark_mode_defaults(args)
    apply_ring_plan_to_args(args)
    args.total_bits = _resolve_total_bits(args.total_bits, args.truncation_mode)
    if args.dealer_device is None:
        args.dealer_device = args.device
    args.output_positions = _parse_output_positions(args.output_positions)
    args.max_group_batch_size = _resolve_max_group_batch_size(args.max_group_batch_size)
    args.small_ltz_batch_target_entries = _resolve_small_ltz_batch_target_entries(
        args.small_ltz_batch_target_entries,
        seq_len=args.seq_len,
    )
    os.environ["ACTFUNCTION_PRIVATE_LINEAR_MODE"] = str(args.private_linear_mode)
    os.environ["ACTFUNCTION_PRIVATE_LINEAR_OWNER_RANK"] = str(int(args.private_linear_owner_rank))
    if args.linear_ring_bits is None:
        os.environ.pop("ACTFUNCTION_LINEAR_RING_BITS", None)
    else:
        os.environ["ACTFUNCTION_LINEAR_RING_BITS"] = str(int(args.linear_ring_bits))
    if str(args.linear_ring_schedule) == "auto":
        os.environ.pop("ACTFUNCTION_LINEAR_RING_SCHEDULE", None)
    else:
        os.environ["ACTFUNCTION_LINEAR_RING_SCHEDULE"] = str(args.linear_ring_schedule)
    os.environ["ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE"] = _resolve_layernorm_final_trunc_mode(args.truncation_mode)
    _assert_benchmark_paper_safety(args)
    summary = _run_distributed_benchmark(args)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or (DEFAULT_OUTPUT_DIR / f"gpt2_e2e_subsetprods_seq{args.seq_len}_rank{args.rank}.json")
    output_json.write_text(json.dumps(summary, indent=2, default=_json_default) + "\n")
    return summary, output_json


def main() -> None:
    _summary, output_json = run_from_args(parse_args())
    print(f"wrote_json={output_json}")


if __name__ == "__main__":
    main()
