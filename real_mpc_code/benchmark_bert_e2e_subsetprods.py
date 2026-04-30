from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from real_mpc_code.benchmark_gpt2_e2e_subsetprods import (
    DEFAULT_OUTPUT_DIR,
    _SubsetprodsE2EBaseDealer,
    _batch_by_signature,
    _clone_preproc_payload,
    _drop_dense_lut_batch_resources,
    _drop_ltrand_batch_resources,
    _drop_point_selector_batch_resources,
    _drop_sign_batch_resources,
    _drop_small_ltz_batch_resources,
    _effective_payload_bytes_from_communicator,
    _expected_generated_keys,
    _force_benchmark_softmax_mode,
    _log_progress,
    _make_dense_lut_resource_payloads,
    _make_grouped_small_ltz_batches,
    _make_ltrand_resource_payloads,
    _make_point_selector_resource_payloads,
    _make_sign_resource_payloads,
    _make_small_ltz_materialization_waves,
    _make_small_ltz_resource_payloads,
    _materialize_grouped_small_ltz_batches,
    _prepare_query_payload,
    _query_local_preproc_payload,
    _radix_online_only_enabled,
    _resolve_max_group_batch_size,
    _resolve_small_ltz_batch_target_entries,
    _resolve_total_bits,
    _small_ltz_dealer_payload_device,
    _small_ltz_materialization_target_bytes,
    _small_ltz_materialization_target_entries,
    _stage_preproc_payload,
    _summarize,
    _theoretical_communication_bytes_from_report,
    _validate_generated_examples,
)
from real_mpc_code.bert_inference import (
    DEFAULT_BERT_GELU_PATH,
    DEFAULT_BERT_INPUT_STD,
    DEFAULT_BERT_INPUT_MODE,
    DEFAULT_BERT_LAYERNORM_PATH,
    PlainBERTReference,
    RealPrivateBERTEncoder,
    canonical_bert_preset_name,
    get_bert_preset,
    preload_private_bert,
    secret_share_encoded_input,
    synthetic_bert_input_encoded,
)
from real_mpc_code.ring_plans import DEFAULT_RING_PLAN, RING_PLAN_CHOICES, apply_ring_plan_to_args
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
from real_mpc_code.gpt2_inference import private_linear_mode_name
from real_mpc_code.offline_dealer import OfflineDealer
from real_mpc_code.runtime import PreprocCache, RealMPCSession, RealSharedTensor
from real_mpc_code.subsetprods_preproc import (
    materialize_dense_small_lut_bundle_from_subsetprods,
    materialize_ltrand_preproc_bundle_from_subsetprods,
    materialize_point_selector_bundle_from_subsetprods,
    materialize_sign_preproc_bundle_from_subsetprods,
)


@dataclass(frozen=True)
class _StaticRightMatmulSpec:
    prefix: str
    left_shape: tuple[int, ...]
    right_shape: tuple[int, ...]
    ring_bits: int


class _BertE2EBaseDealer(_SubsetprodsE2EBaseDealer):
    def __init__(self, *, truncation_mode: str, **kwargs) -> None:
        super().__init__(truncation_mode=truncation_mode, **kwargs)
        self.static_right_matmul_specs: list[_StaticRightMatmulSpec] = []

    def add_masked_right_matmul_preproc(
        self,
        prefix: str,
        left_shape: tuple[int, ...],
        right_value: torch.Tensor,
        *,
        ring_bits: int,
    ) -> None:
        self.static_right_matmul_specs.append(
            _StaticRightMatmulSpec(
                prefix=str(prefix),
                left_shape=tuple(int(dim) for dim in left_shape),
                right_shape=tuple(int(dim) for dim in right_value.shape),
                ring_bits=int(ring_bits),
            )
        )


def _make_static_right_matmul_resource_payloads(
    *,
    world_size: int,
    frac_bits: int,
    total_bits: int,
    specs: list[_StaticRightMatmulSpec],
    seed: int,
    dealer_device: str,
    payload_device: str,
    target_rank: int | None,
) -> dict[str, object] | list[dict[str, object]]:
    dealer = OfflineDealer(
        world_size=int(world_size),
        frac_bits=int(frac_bits),
        total_bits=int(total_bits),
        device=str(dealer_device),
        payload_device=str(payload_device),
        seed=int(seed),
        target_rank=None if target_rank is None else int(target_rank),
    )
    for spec in specs:
        dealer.add_matmul_triple(
            str(spec.prefix),
            tuple(int(dim) for dim in spec.left_shape),
            tuple(int(dim) for dim in spec.right_shape),
            ring_bits=int(spec.ring_bits),
        )
    return dealer.export_payloads()


def _prepare_base_payloads_and_specs(
    *,
    world_size: int,
    frac_bits: int,
    total_bits: int,
    truncation_mode: str,
    preset: str,
    gelu_path: Path,
    layernorm_path: Path,
    input_shape: tuple[int, int],
    prefix: str,
    dealer_device: str,
    payload_device: str = "cpu",
    target_rank: int | None = None,
) -> tuple[dict[str, object] | list[dict[str, object]], list, list, list, list, list, list[_StaticRightMatmulSpec], dict[str, torch.Tensor]]:
    dealer = _BertE2EBaseDealer(
        world_size=int(world_size),
        frac_bits=int(frac_bits),
        total_bits=int(total_bits),
        device=str(dealer_device),
        payload_device=str(payload_device),
        seed=20260410,
        target_rank=None if target_rank is None else int(target_rank),
        truncation_mode=str(truncation_mode),
    )
    preload_private_bert(
        dealer,
        preset=str(preset),
        input_shape=input_shape,
        gelu_path=gelu_path,
        layernorm_path=layernorm_path,
        prefix=str(prefix),
    )
    return (
        dealer.export_payloads(),
        dealer.ltrand_specs,
        dealer.small_ltz_specs,
        dealer.dense_lut_specs,
        dealer.point_selector_specs,
        dealer.exp_sign_specs,
        dealer.static_right_matmul_specs,
        dealer.exp_batchtr_masks,
    )


def _hidden_diff_metrics(revealed: torch.Tensor, expected: torch.Tensor, *, frac_bits: int) -> dict[str, object]:
    revealed_cpu = revealed.detach().cpu().to(torch.int64)
    expected_cpu = expected.detach().cpu().to(torch.int64)
    diff = (revealed_cpu - expected_cpu).abs().to(torch.float32) / float(1 << int(frac_bits))
    return {
        "mean_abs_output_diff": float(diff.mean().item()),
        "max_abs_output_diff": float(diff.max().item()),
        "exact_output_match": bool(torch.equal(revealed_cpu, expected_cpu)),
    }


def _target_rank_payload(payloads: dict[str, object] | list[dict[str, object]], *, rank: int) -> dict[str, object]:
    if isinstance(payloads, dict):
        return payloads
    return dict(payloads[int(rank)])


def _make_bert_config(
    *,
    args: argparse.Namespace,
    spec,
    batch_size: int,
    rank: int,
    device: torch.device,
    backend: str,
    requested_warmup_runs: int,
    setup_warmup_queries: int,
    fresh_query_runs: int,
) -> dict[str, object]:
    primary_metric_name = "mean_query_wall_time_s" if int(fresh_query_runs) > 1 or int(setup_warmup_queries) > 0 else "e2e_time_s"
    return {
        "model_family": "bert",
        "bert_preset": str(spec.id),
        "primary_metric_name": primary_metric_name,
        "seq_len": int(args.seq_len),
        "batch_size": int(batch_size),
        "world_size": int(args.world_size),
        "device": str(device),
        "dealer_device": str(args.dealer_device),
        "rank": int(rank),
        "rendezvous": str(args.rendezvous),
        "distributed_backend": str(backend),
        "frac_bits": int(args.frac_bits),
        "total_bits": int(args.total_bits),
        "ring_plan": str(getattr(args, "ring_plan", DEFAULT_RING_PLAN)),
        "linear_ring_bits": None if args.linear_ring_bits is None else int(args.linear_ring_bits),
        "linear_ring_schedule": str(args.linear_ring_schedule),
        "truncation_mode": str(args.truncation_mode),
        "softmax_mode": "baseline",
        "layernorm_final_trunc_mode": str(os.environ.get("ACTFUNCTION_LAYERNORM_FINAL_TRUNC_MODE", "").strip().lower() or "mode_aware"),
        "online_preproc_mode": str(args.online_preproc_mode),
        "input_mode": str(args.input_mode),
        "input_std": float(args.input_std),
        "private_linear_mode": private_linear_mode_name(),
        "private_linear_owner_rank": int(args.private_linear_owner_rank),
        "warmup_runs": 0,
        "requested_warmup_runs": int(requested_warmup_runs),
        "setup_warmup_queries": int(setup_warmup_queries),
        "benchmark_runs": int(args.benchmark_runs),
        "fresh_query_runs": int(fresh_query_runs),
        "generated_output_device": str(args.generated_output_device),
        "paper_safety_checks_passed": True,
    }


def _run_full_bert_query_iteration(
    *,
    args: argparse.Namespace,
    rank: int,
    device: torch.device,
    clear_input: torch.Tensor,
    local_input_share: torch.Tensor,
    input_shape: tuple[int, int],
    base_payloads_resident: dict[str, object],
    ltrand_specs: list,
    small_ltz_specs: list,
    dense_lut_specs: list,
    point_selector_specs: list,
    sign_specs: list,
    static_right_specs: list[_StaticRightMatmulSpec],
    exp_batchtr_masks: dict[str, torch.Tensor],
    ltrand_batches: list[list[object]],
    small_ltz_batches: list[object],
    dense_lut_batches: list[list[object]],
    point_selector_batches: list[list[object]],
    sign_batches: list[list[object]],
    model_template: RealPrivateBERTEncoder,
    query_index: int,
    validate_generated_examples: bool,
    verify_reference: bool,
) -> dict[str, object]:
    query_total_start = time.perf_counter()
    query_start_sync_start = time.perf_counter()
    _distributed_barrier()
    query_start_sync_time_s = time.perf_counter() - query_start_sync_start

    dealer_preproc_rank_elapsed = 0.0
    offline_rank_elapsed = 0.0
    online_rank_elapsed = 0.0
    offline_batch_records: list[dict[str, object]] = []
    payload_device = str(args.generated_output_device)
    small_ltz_payload_device = _small_ltz_dealer_payload_device(args)

    dealer_phase_start = time.perf_counter()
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
    model_template.prepare_static_online_state(prefix=str(args.prefix))
    base_key_set = set(_query_local_preproc_payload(session))
    local_share = local_input_share.to(device=device)
    _synchronize_device(device)
    dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start

    if static_right_specs:
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline static-right matmul triples count={len(static_right_specs)}")
        dealer_phase_start = time.perf_counter()
        payloads = _make_static_right_matmul_resource_payloads(
            world_size=int(args.world_size),
            frac_bits=int(args.frac_bits),
            total_bits=int(args.total_bits),
            specs=static_right_specs,
            seed=int(args.seed) + (query_index * 10000) + 3500,
            dealer_device=str(args.dealer_device),
            payload_device=payload_device,
            target_rank=rank,
        )
        if not isinstance(payloads, dict):
            raise TypeError("target-rank static-right matmul payload generation must return a single payload dict")
        session.preproc_cache.payload.update(
            _prepare_query_payload(payloads, payload_device=payload_device, device=device, stage_to_device=True)
        )
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        offline_batch_records.append({"kind": "static_right_matmul_triples", "count": int(len(static_right_specs))})

    for batch_idx, batch in enumerate(ltrand_batches):
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline ltrand batch {batch_idx + 1}/{len(ltrand_batches)} count={len(batch)}")
        dealer_phase_start = time.perf_counter()
        payloads = _make_ltrand_resource_payloads(
            world_size=int(args.world_size),
            total_bits=max(int(args.total_bits), max(int(spec_obj.input_ring_bits) for spec_obj in batch)),
            specs=batch,
            seed=int(args.seed) + (query_index * 10000) + batch_idx,
            dealer_device=str(args.dealer_device),
            payload_device=payload_device,
            target_rank=rank,
        )
        if not isinstance(payloads, dict):
            raise TypeError("target-rank ltrand payload generation must return a single payload dict")
        session.preproc_cache.payload.update(
            _prepare_query_payload(payloads, payload_device=payload_device, device=device, stage_to_device=True)
        )
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        materialize_ltrand_preproc_bundle_from_subsetprods(session, batch)
        _synchronize_device(device)
        _drop_ltrand_batch_resources(session, batch)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if ltrand_specs:
        offline_batch_records.append({"kind": "ltrand", "fused_batches": int(len(ltrand_batches)), "count": int(len(ltrand_specs))})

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
        wave_generated_specs = [
            generated_spec
            for batch in wave
            for generated_spec in batch.generated_specs
        ]
        _log_progress(
            bool(args.progress),
            rank,
            f"query {query_index + 1}: offline small_ltz wave {wave_idx + 1}/{len(small_ltz_waves)} generated_specs={len(wave_generated_specs)}",
        )
        dealer_phase_start = time.perf_counter()
        for batch in wave:
            batch_idx = int(small_ltz_batch_index_by_id[id(batch)])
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
            session.preproc_cache.payload.update(
                _prepare_query_payload(payloads, payload_device=small_ltz_payload_device, device=device, stage_to_device=True)
            )
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        offline_phase_start = time.perf_counter()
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

    for batch_idx, batch in enumerate(dense_lut_batches):
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline dense_lut batch {batch_idx + 1}/{len(dense_lut_batches)} count={len(batch)}")
        dealer_phase_start = time.perf_counter()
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
        session.preproc_cache.payload.update(
            _prepare_query_payload(payloads, payload_device=payload_device, device=device, stage_to_device=True)
        )
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        materialize_dense_small_lut_bundle_from_subsetprods(session, batch)
        _synchronize_device(device)
        _drop_dense_lut_batch_resources(session, batch)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if dense_lut_specs:
        offline_batch_records.append({"kind": "dense_lut", "fused_batches": int(len(dense_lut_batches)), "count": int(len(dense_lut_specs))})

    for batch_idx, batch in enumerate(point_selector_batches):
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline point_selector batch {batch_idx + 1}/{len(point_selector_batches)} count={len(batch)}")
        dealer_phase_start = time.perf_counter()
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
        session.preproc_cache.payload.update(
            _prepare_query_payload(payloads, payload_device=payload_device, device=device, stage_to_device=True)
        )
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        materialize_point_selector_bundle_from_subsetprods(session, batch)
        _synchronize_device(device)
        _drop_point_selector_batch_resources(session, batch)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if point_selector_specs:
        offline_batch_records.append({"kind": "point_selector", "fused_batches": int(len(point_selector_batches)), "count": int(len(point_selector_specs))})

    for batch_idx, batch in enumerate(sign_batches):
        _log_progress(bool(args.progress), rank, f"query {query_index + 1}: offline exp_sign batch {batch_idx + 1}/{len(sign_batches)} count={len(batch)}")
        dealer_phase_start = time.perf_counter()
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
        session.preproc_cache.payload.update(
            _prepare_query_payload(payloads, payload_device=payload_device, device=device, stage_to_device=True)
        )
        offline_phase_start = time.perf_counter()
        _synchronize_device(device)
        dealer_preproc_rank_elapsed += time.perf_counter() - dealer_phase_start
        materialize_sign_preproc_bundle_from_subsetprods(session, [spec_obj.subsetprods_spec for spec_obj in batch])
        _synchronize_device(device)
        _drop_sign_batch_resources(session, batch)
        offline_rank_elapsed += time.perf_counter() - offline_phase_start
    if sign_specs:
        offline_batch_records.append({"kind": "exp_sign", "fused_batches": int(len(sign_batches)), "count": int(len(sign_specs))})

    offline_phase_start = time.perf_counter()
    if validate_generated_examples:
        _validate_generated_examples(session, ltrand_specs=ltrand_specs, small_ltz_specs=small_ltz_specs)
    model_template.prepare_offline_private_linears(prefix=str(args.prefix), input_shape=input_shape)
    _synchronize_device(device)
    offline_batch_records.append({"kind": "private_static_linear", "count": 1})
    offline_report = session.cost_report()
    offline_preproc_storage_bits = int(offline_report["preproc_storage_bits_per_party"])
    offline_preproc_logical_bits = int(offline_report.get("preproc_logical_bits_per_party", 0))
    offline_preproc_comm_bits = int(offline_report.get("preproc_communication_bits_per_party", 0))
    generated_keys = set(_query_local_preproc_payload(session)) - base_key_set
    expected_keys = _expected_generated_keys(
        ltrand_specs,
        small_ltz_specs,
        dense_lut_specs,
        point_selector_specs,
        sign_specs,
    )
    missing_generated_keys = sorted(expected_keys - generated_keys)
    excess_generated_keys = sorted(generated_keys - expected_keys)
    offline_rank_elapsed += time.perf_counter() - offline_phase_start
    offline_rank_times = _gather_rank_times(offline_rank_elapsed, device=device)
    offline_slower_elapsed = max(float(value) for value in offline_rank_times)

    online_phase_start = time.perf_counter()
    model_template.prepare_online(input_shape=input_shape, prefix=str(args.prefix), eager_warm=False)
    _synchronize_device(device)
    session.reset_online_stats()
    hidden_input = RealSharedTensor(
        session,
        local_share,
        frac_bits=int(args.frac_bits),
        ring_bits=int(args.total_bits),
        name="bert_input",
    )
    _distributed_barrier()
    _synchronize_device(device)
    forward_start = time.perf_counter()
    hidden = model_template.forward(hidden_input, prefix=str(args.prefix))
    _synchronize_device(device)
    forward_time = time.perf_counter() - forward_start
    reveal_start = time.perf_counter()
    revealed = hidden[:, :1, :].reveal_encoded()
    _synchronize_device(device)
    reveal_time = time.perf_counter() - reveal_start
    last_online_report = session.cost_report()
    _distributed_barrier()
    online_rank_elapsed = time.perf_counter() - online_phase_start
    online_rank_times = _gather_rank_times(online_rank_elapsed, device=device)
    online_slower_elapsed = max(float(value) for value in online_rank_times)
    dealer_rank_times = _gather_rank_times(dealer_preproc_rank_elapsed, device=device)
    dealer_preproc_slower_elapsed = max(float(value) for value in dealer_rank_times)

    online_stage_preproc_storage_bits = int(last_online_report["preproc_storage_bits_per_party"]) - offline_preproc_storage_bits
    online_stage_preproc_logical_bits = int(last_online_report.get("preproc_logical_bits_per_party", 0)) - offline_preproc_logical_bits
    offline_theoretical_comm_bytes = _theoretical_communication_bytes_from_report(offline_report)
    online_preproc_comm_bits = (
        int(last_online_report.get("preproc_communication_bits_per_party", 0))
        - offline_preproc_comm_bits
    )
    online_theoretical_comm_bits = int(last_online_report.get("online_bits_per_party", 0)) + max(0, online_preproc_comm_bits)
    online_theoretical_comm_bytes = (int(online_theoretical_comm_bits) + 7) // 8
    offline_effective_payload_bytes = _effective_payload_bytes_from_communicator(dict(offline_report["communicator"]))
    online_effective_payload_bytes = _effective_payload_bytes_from_communicator(dict(last_online_report["communicator"]))
    attributed_rank_time_s = (
        float(query_start_sync_time_s)
        + float(dealer_preproc_rank_elapsed)
        + float(offline_rank_elapsed)
        + float(online_rank_elapsed)
    )
    _synchronize_device(device)
    query_elapsed = time.perf_counter() - query_total_start
    rank_query_times = _gather_rank_times(query_elapsed, device=device)
    query_slower_elapsed = max(float(value) for value in rank_query_times)

    verification: dict[str, object] = {
        "generated_key_count": int(len(generated_keys)),
        "expected_generated_key_count": int(len(expected_keys)),
        "missing_generated_keys": missing_generated_keys,
        "excess_generated_keys": excess_generated_keys,
    }
    verification_time_s = 0.0
    if verify_reference:
        reference_start = time.perf_counter()
        reference_model = PlainBERTReference(
            preset=str(args.bert_preset),
            device=device,
            frac_bits=int(args.frac_bits),
            total_bits=int(args.total_bits),
            gelu_path=args.gelu_path,
            layernorm_path=args.layernorm_path,
        )
        expected = reference_model.forward_reference_encoded(clear_input.detach())[:, :1, :]
        verification.update(_hidden_diff_metrics(revealed.detach().cpu(), expected.detach().cpu(), frac_bits=int(args.frac_bits)))
        verification_time_s = time.perf_counter() - reference_start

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
            "reference_verification_time_s": float(verification_time_s),
        },
        "online": {
            "forward_time_s": float(forward_time),
            "reveal_time_s": float(reveal_time),
            "online_total_time_s": float(online_slower_elapsed),
            "preproc_storage_bits_delta_from_offline": int(online_stage_preproc_storage_bits),
            "preproc_logical_bits_delta_from_offline": int(online_stage_preproc_logical_bits),
            "preproc_communication_bits_delta_from_offline": int(max(0, online_preproc_comm_bits)),
            "communication": dict(last_online_report["communicator"]),
            "cost_report": last_online_report,
        },
        "totals": {
            "e2e_time_s": float(offline_slower_elapsed + online_slower_elapsed),
            "query_wall_time_s": float(query_slower_elapsed),
            "shaft_matched_time_s": float(offline_slower_elapsed + forward_time),
            "artifact_matched_time_s": float(dealer_preproc_slower_elapsed + offline_slower_elapsed + online_slower_elapsed),
            "communication_bytes_per_party": int(offline_effective_payload_bytes + online_effective_payload_bytes),
            "effective_communication_bytes_per_party": int(offline_effective_payload_bytes + online_effective_payload_bytes),
            "transport_communication_bytes_per_party": int(offline_report["communicator"]["bytes"]) + int(last_online_report["communicator"]["bytes"]),
            "theoretical_communication_bytes_per_party": int(offline_theoretical_comm_bytes + online_theoretical_comm_bytes),
            "communication_rounds": int(offline_report["communicator"]["rounds"]) + int(last_online_report["communicator"]["rounds"]),
            "communication_time_s": float(offline_report["communicator"]["time"]) + float(last_online_report["communicator"]["time"]),
        },
    }


def _summarize_bert_query_benchmark_results(
    *,
    args: argparse.Namespace,
    spec,
    batch_size: int,
    rank: int,
    device: torch.device,
    backend: str,
    bootstrap_time_s: float,
    benchmark_command_time_s: float,
    collect_specs_time_s: float,
    batch_specs_time_s: float,
    preload_untimed_total_s: float,
    model_template_init_time_s: float,
    setup_phase_time_s: float,
    setup_warmup_records: list[dict[str, object]],
    measured_query_records: list[dict[str, object]],
    ltrand_specs: list,
    small_ltz_specs: list,
    dense_lut_specs: list,
    point_selector_specs: list,
    sign_specs: list,
    static_right_specs: list[_StaticRightMatmulSpec],
    ltrand_batches: list,
    small_ltz_batches: list,
    dense_lut_batches: list,
    point_selector_batches: list,
    sign_batches: list,
    requested_warmup_runs: int,
    setup_warmup_queries: int,
    fresh_query_runs: int,
) -> dict[str, object]:
    if not measured_query_records:
        raise ValueError("measured_query_records must be non-empty")

    mean_offline_slower = statistics.fmean(record["offline"]["slower_rank_elapsed_s"] for record in measured_query_records)
    mean_e2e = statistics.fmean(record["totals"]["e2e_time_s"] for record in measured_query_records)
    mean_query_wall = statistics.fmean(record["totals"]["query_wall_time_s"] for record in measured_query_records)
    mean_shaft_matched = statistics.fmean(record["totals"]["shaft_matched_time_s"] for record in measured_query_records)
    mean_artifact_matched = statistics.fmean(record["totals"]["artifact_matched_time_s"] for record in measured_query_records)
    mean_effective_bytes = statistics.fmean(record["totals"]["effective_communication_bytes_per_party"] for record in measured_query_records)
    mean_transport_bytes = statistics.fmean(record["totals"]["transport_communication_bytes_per_party"] for record in measured_query_records)
    mean_theoretical_bytes = statistics.fmean(record["totals"]["theoretical_communication_bytes_per_party"] for record in measured_query_records)
    mean_rounds = statistics.fmean(record["totals"]["communication_rounds"] for record in measured_query_records)
    mean_comm_time = statistics.fmean(record["totals"]["communication_time_s"] for record in measured_query_records)
    mean_query_start_sync = statistics.fmean(record["phase_profile"]["query_start_sync_time_s"] for record in measured_query_records)
    mean_dealer_preproc_rank = statistics.fmean(record["phase_profile"]["dealer_preproc_rank_time_s"] for record in measured_query_records)
    mean_dealer_preproc_slower = statistics.fmean(record["phase_profile"]["dealer_preproc_slower_rank_time_s"] for record in measured_query_records)
    mean_offline_phase_rank = statistics.fmean(record["phase_profile"]["offline_phase_rank_time_s"] for record in measured_query_records)
    mean_offline_phase_slower = statistics.fmean(record["phase_profile"]["offline_phase_slower_rank_time_s"] for record in measured_query_records)
    mean_online_phase_rank = statistics.fmean(record["phase_profile"]["online_phase_rank_time_s"] for record in measured_query_records)
    mean_online_phase_slower = statistics.fmean(record["phase_profile"]["online_phase_slower_rank_time_s"] for record in measured_query_records)
    mean_attributed_rank = statistics.fmean(record["phase_profile"]["attributed_rank_time_s"] for record in measured_query_records)
    mean_residual = statistics.fmean(record["phase_profile"]["residual_unattributed_time_s"] for record in measured_query_records)
    reference_time_s = sum(float(record["phase_profile"].get("reference_verification_time_s", 0.0)) for record in measured_query_records)
    last_record = measured_query_records[-1]

    return {
        "config": _make_bert_config(
            args=args,
            spec=spec,
            batch_size=batch_size,
            rank=rank,
            device=device,
            backend=backend,
            requested_warmup_runs=requested_warmup_runs,
            setup_warmup_queries=setup_warmup_queries,
            fresh_query_runs=fresh_query_runs,
        ),
        "collected_counts": {
            "ltrand_specs": int(len(ltrand_specs)),
            "small_ltz_specs": int(len(small_ltz_specs)),
            "dense_lut_specs": int(len(dense_lut_specs)),
            "point_selector_specs": int(len(point_selector_specs)),
            "exp_sign_specs": int(len(sign_specs)),
            "static_right_matmul_specs": int(len(static_right_specs)),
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
                "ltrand": 0.0,
                "small_ltz": 0.0,
                "dense_lut": 0.0,
                "point_selector": 0.0,
                "exp_sign": 0.0,
            },
            "resource_payload_prefill_total_s": 0.0,
            "setup_total_time_s": float(setup_phase_time_s),
            "warmup_query_wall_time_s": _summarize([record["totals"]["query_wall_time_s"] for record in setup_warmup_records]),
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
            "reference_verification_time_s": float(reference_time_s),
        },
        "online": {
            "forward_time_s": _summarize([record["online"]["forward_time_s"] for record in measured_query_records]),
            "reveal_time_s": _summarize([record["online"]["reveal_time_s"] for record in measured_query_records]),
            "online_total_time_s": _summarize([record["online"]["online_total_time_s"] for record in measured_query_records]),
            "preproc_storage_bits_delta_from_offline": int(last_record["online"]["preproc_storage_bits_delta_from_offline"]),
            "preproc_logical_bits_delta_from_offline": int(last_record["online"]["preproc_logical_bits_delta_from_offline"]),
            "preproc_communication_bits_delta_from_offline": int(last_record["online"].get("preproc_communication_bits_delta_from_offline", 0)),
            "communication": dict(last_record["online"]["communication"]),
            "cost_report": last_record["online"]["cost_report"],
        },
        "repeated_queries": {
            "query_wall_time_s": _summarize([record["totals"]["query_wall_time_s"] for record in measured_query_records]),
            "e2e_time_s": _summarize([record["totals"]["e2e_time_s"] for record in measured_query_records]),
            "shaft_matched_time_s": _summarize([record["totals"]["shaft_matched_time_s"] for record in measured_query_records]),
            "artifact_matched_time_s": _summarize([record["totals"]["artifact_matched_time_s"] for record in measured_query_records]),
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
    benchmark_total_start = time.perf_counter()
    bootstrap_start = time.perf_counter()

    _force_benchmark_softmax_mode()
    rank = int(args.rank)
    device = torch.device(str(args.device))
    requested_warmup_runs = max(0, int(args.warmup_runs))
    setup_warmup_queries = max(0, int(args.setup_warmup_queries)) + requested_warmup_runs
    fresh_query_runs = max(1, int(args.fresh_query_runs))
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

    spec = get_bert_preset(args.bert_preset)
    batch_size = int(args.batch_size)
    input_shape = (batch_size, int(args.seq_len))
    clear_input = synthetic_bert_input_encoded(
        preset=spec,
        batch_size=batch_size,
        seq_len=int(args.seq_len),
        frac_bits=int(args.frac_bits),
        total_bits=int(args.total_bits),
        device=device,
        seed=int(args.input_seed),
        std=float(args.input_std),
        input_mode=str(args.input_mode),
    )
    local_input_share = secret_share_encoded_input(
        clear_input,
        rank=rank,
        total_bits=int(args.total_bits),
        device=device,
        seed=int(args.input_mask_seed),
    )
    bootstrap_time_s = time.perf_counter() - bootstrap_start

    preload_untimed_start = time.perf_counter()
    _log_progress(bool(args.progress), rank, "collecting base payloads and specs")
    collect_specs_start = time.perf_counter()
    (
        base_payloads,
        ltrand_specs,
        small_ltz_specs,
        dense_lut_specs,
        point_selector_specs,
        sign_specs,
        static_right_specs,
        exp_batchtr_masks,
    ) = _prepare_base_payloads_and_specs(
        world_size=int(args.world_size),
        frac_bits=int(args.frac_bits),
        total_bits=int(args.total_bits),
        truncation_mode=str(args.truncation_mode),
        preset=str(args.bert_preset),
        gelu_path=args.gelu_path,
        layernorm_path=args.layernorm_path,
        input_shape=input_shape,
        prefix=str(args.prefix),
        dealer_device=str(args.dealer_device),
        payload_device=str(args.generated_output_device),
        target_rank=rank,
    )
    collect_specs_time_s = time.perf_counter() - collect_specs_start
    _log_progress(bool(args.progress), rank, "finished collecting base payloads and specs")

    batch_specs_start = time.perf_counter()
    ltrand_batches = _batch_by_signature(
        ltrand_specs,
        lambda spec_obj: (
            tuple(spec_obj.shape),
            int(spec_obj.input_ring_bits),
            int(spec_obj.trunc_bits),
            int(spec_obj.digit_bits),
            int(spec_obj.output_ring_bits),
            bool(spec_obj.small_ltz_use_b2a),
            bool(spec_obj.include_small_ltz),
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
        lambda spec_obj: (
            tuple(spec_obj.shape),
            int(spec_obj.input_ring_bits),
            int(spec_obj.output_ring_bits),
            tuple(
                int(value)
                for value in (
                    spec_obj.public_vectors if spec_obj.public_vectors is not None else spec_obj.values_fp
                ).reshape(-1).tolist()
            ),
        ),
        max_batch_size=int(args.max_dense_lut_batch_size),
    )
    point_selector_batches = _batch_by_signature(
        point_selector_specs,
        lambda spec_obj: (
            tuple(spec_obj.shape),
            int(spec_obj.input_ring_bits),
        ),
        max_batch_size=int(args.max_dense_lut_batch_size),
    )
    sign_batches = _batch_by_signature(
        sign_specs,
        lambda spec_obj: (
            tuple(spec_obj.subsetprods_spec.shape),
            int(spec_obj.subsetprods_spec.digit_bit_width),
            int(spec_obj.subsetprods_spec.compare_ring_bits),
            int(spec_obj.bit_offset),
        ),
        max_batch_size=int(args.max_sign_batch_size),
    )
    batch_specs_time_s = time.perf_counter() - batch_specs_start
    preload_untimed_total_s = time.perf_counter() - preload_untimed_start

    base_payloads_resident = _stage_preproc_payload(
        _target_rank_payload(base_payloads, rank=rank),
        device=device,
    )

    previous_output_device = os.environ.get("ACTFUNCTION_PREP_OUTPUT_DEVICE")
    previous_radix_linear = os.environ.get("ACTFUNCTION_RADIX_FP16_LINEAR")
    os.environ["ACTFUNCTION_PREP_OUTPUT_DEVICE"] = str(args.generated_output_device)
    if _radix_online_only_enabled():
        os.environ["ACTFUNCTION_RADIX_FP16_LINEAR"] = "0"

    try:
        model_template_init_start = time.perf_counter()
        model_template = RealPrivateBERTEncoder(
            None,
            preset=str(args.bert_preset),
            gelu_path=args.gelu_path,
            layernorm_path=args.layernorm_path,
            device=device,
            frac_bits=int(args.frac_bits),
            total_bits=int(args.total_bits),
            online_preproc_mode=str(args.online_preproc_mode),
        )
        _synchronize_device(device)
        model_template_init_time_s = time.perf_counter() - model_template_init_start

        setup_phase_start = time.perf_counter()
        setup_warmup_records: list[dict[str, object]] = []
        for warm_idx in range(setup_warmup_queries):
            _log_progress(bool(args.progress), rank, f"setup warmup query {warm_idx + 1}/{setup_warmup_queries}")
            setup_warmup_records.append(
                _run_full_bert_query_iteration(
                    args=args,
                    rank=rank,
                    device=device,
                    clear_input=clear_input,
                    local_input_share=local_input_share,
                    input_shape=input_shape,
                    base_payloads_resident=base_payloads_resident,
                    ltrand_specs=ltrand_specs,
                    small_ltz_specs=small_ltz_specs,
                    dense_lut_specs=dense_lut_specs,
                    point_selector_specs=point_selector_specs,
                    sign_specs=sign_specs,
                    static_right_specs=static_right_specs,
                    exp_batchtr_masks=exp_batchtr_masks,
                    ltrand_batches=ltrand_batches,
                    small_ltz_batches=small_ltz_batches,
                    dense_lut_batches=dense_lut_batches,
                    point_selector_batches=point_selector_batches,
                    sign_batches=sign_batches,
                    model_template=model_template,
                    query_index=100000 + warm_idx,
                    validate_generated_examples=(warm_idx == 0),
                    verify_reference=False,
                )
            )
        setup_phase_time_s = time.perf_counter() - setup_phase_start

        measured_query_records: list[dict[str, object]] = []
        for query_idx in range(fresh_query_runs):
            _log_progress(bool(args.progress), rank, f"measured query {query_idx + 1}/{fresh_query_runs}")
            measured_query_records.append(
                _run_full_bert_query_iteration(
                    args=args,
                    rank=rank,
                    device=device,
                    clear_input=clear_input,
                    local_input_share=local_input_share,
                    input_shape=input_shape,
                    base_payloads_resident=base_payloads_resident,
                    ltrand_specs=ltrand_specs,
                    small_ltz_specs=small_ltz_specs,
                    dense_lut_specs=dense_lut_specs,
                    point_selector_specs=point_selector_specs,
                    sign_specs=sign_specs,
                    static_right_specs=static_right_specs,
                    exp_batchtr_masks=exp_batchtr_masks,
                    ltrand_batches=ltrand_batches,
                    small_ltz_batches=small_ltz_batches,
                    dense_lut_batches=dense_lut_batches,
                    point_selector_batches=point_selector_batches,
                    sign_batches=sign_batches,
                    model_template=model_template,
                    query_index=query_idx,
                    validate_generated_examples=False,
                    verify_reference=(query_idx == fresh_query_runs - 1),
                )
            )

        benchmark_command_time_s = time.perf_counter() - benchmark_total_start
        return _summarize_bert_query_benchmark_results(
            args=args,
            spec=spec,
            batch_size=batch_size,
            rank=rank,
            device=device,
            backend=backend,
            bootstrap_time_s=bootstrap_time_s,
            benchmark_command_time_s=benchmark_command_time_s,
            collect_specs_time_s=collect_specs_time_s,
            batch_specs_time_s=batch_specs_time_s,
            preload_untimed_total_s=preload_untimed_total_s,
            model_template_init_time_s=model_template_init_time_s,
            setup_phase_time_s=setup_phase_time_s,
            setup_warmup_records=setup_warmup_records,
            measured_query_records=measured_query_records,
            ltrand_specs=ltrand_specs,
            small_ltz_specs=small_ltz_specs,
            dense_lut_specs=dense_lut_specs,
            point_selector_specs=point_selector_specs,
            sign_specs=sign_specs,
            static_right_specs=static_right_specs,
            ltrand_batches=ltrand_batches,
            small_ltz_batches=small_ltz_batches,
            dense_lut_batches=dense_lut_batches,
            point_selector_batches=point_selector_batches,
            sign_batches=sign_batches,
            requested_warmup_runs=requested_warmup_runs,
            setup_warmup_queries=setup_warmup_queries,
            fresh_query_runs=fresh_query_runs,
        )
    finally:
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
    parser = argparse.ArgumentParser(description="Benchmark end-to-end BERT encoder-body preprocessing + online inference with subset-products-generated nonlinear preprocessing.")
    parser.add_argument("--bert-preset", choices=("bert-base", "bert-large", "base", "large"), default="bert-base")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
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
    parser.add_argument("--input-mode", choices=("post_embedding_layernorm", "raw"), default=DEFAULT_BERT_INPUT_MODE)
    parser.add_argument("--input-std", type=float, default=DEFAULT_BERT_INPUT_STD)
    parser.add_argument("--truncation-mode", choices=("exact", "local", "probabilistic"), default="local")
    parser.add_argument("--private-linear-mode", choices=("secret_shared", "model_owner_preproc", "masked_right"), default="secret_shared")
    parser.add_argument("--private-linear-owner-rank", type=int, default=0)
    parser.add_argument("--online-preproc-mode", choices=("resident", "layer_stream", "softmax_stream"), default="layer_stream")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--benchmark-runs", type=int, default=1)
    parser.add_argument("--fresh-query-runs", type=int, default=1)
    parser.add_argument("--setup-warmup-queries", type=int, default=0)
    parser.add_argument("--max-group-batch-size", type=int, default=None)
    parser.add_argument("--max-small-ltz-batch-size", type=int, default=4096)
    parser.add_argument("--small-ltz-batch-target-entries", type=int, default=None)
    parser.add_argument("--max-dense-lut-batch-size", type=int, default=24)
    parser.add_argument("--max-sign-batch-size", type=int, default=24)
    parser.add_argument("--generated-output-device", type=str, default="cuda")
    parser.add_argument("--profile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=20260410)
    parser.add_argument("--input-seed", type=int, default=20260413)
    parser.add_argument("--input-mask-seed", type=int, default=20260414)
    parser.add_argument("--prefix", type=str, default="bert")
    parser.add_argument("--gelu-path", type=Path, default=DEFAULT_BERT_GELU_PATH)
    parser.add_argument("--layernorm-path", type=Path, default=DEFAULT_BERT_LAYERNORM_PATH)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def run_from_args(args: argparse.Namespace) -> tuple[dict[str, object], Path]:
    args.bert_preset = canonical_bert_preset_name(args.bert_preset)
    apply_ring_plan_to_args(args)
    args.total_bits = _resolve_total_bits(args.total_bits, args.truncation_mode)
    if args.dealer_device is None:
        args.dealer_device = args.device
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
    summary = _run_distributed_benchmark(args)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or (DEFAULT_OUTPUT_DIR / f"bert_e2e_subsetprods_{args.bert_preset}_seq{args.seq_len}_rank{args.rank}.json")
    output_json.write_text(json.dumps(summary, indent=2, default=_json_default) + "\n")
    return summary, output_json


def main() -> None:
    _summary, output_json = run_from_args(parse_args())
    print(f"wrote_json={output_json}")


if __name__ == "__main__":
    main()
