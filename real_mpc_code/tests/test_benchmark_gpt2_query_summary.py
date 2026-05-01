from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

try:
    from real_mpc_code.benchmark_gpt2_e2e_subsetprods import _summarize_query_benchmark_results

    _IMPORT_ERROR = None
except ModuleNotFoundError as exc:  # pragma: no cover - exercised in lean test envs
    _summarize_query_benchmark_results = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc


class QuerySummaryTests(unittest.TestCase):
    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_single_query_preserves_requested_primary_metric(self) -> None:
        args = SimpleNamespace(
            benchmark_mode="current_e2e_next_token",
            benchmark_mode_description="test",
            primary_metric_name="e2e_time_s",
            seq_len=128,
            prompt="bench",
            world_size=2,
            rendezvous="tcp://127.0.0.1:29500",
            dealer_device="cuda",
            base_preproc_payload_device=None,
            base_preproc_resident_device=None,
            base_preproc_lock_file=None,
            resource_prefill_lock_file=None,
            frac_bits=12,
            total_bits=56,
            linear_ring_bits=None,
            linear_ring_schedule="default",
            truncation_mode="local",
            online_preproc_mode="layer_stream",
            model_weight_visibility="private",
            private_linear_owner_rank=0,
            output_positions=1,
            reveal_mode="timed",
            warmup_runs=0,
            benchmark_runs=1,
            generated_output_device="cuda",
        )

        def _record(idx: int, *, wall: float) -> dict[str, object]:
            return {
                "query_index": idx,
                "verification": {"argmax_match": True},
                "offline": {
                    "rank_elapsed_s": 1.0,
                    "slower_rank_elapsed_s": 1.2,
                    "communication": {"bytes": 10, "rounds": 2, "time": 0.1},
                    "cost_report": {"preproc_storage_bits_per_party": 1},
                    "batch_records": [{"kind": "small_ltz", "count": 1, "slower_rank_elapsed_s": 0.5}],
                },
                "handoff": {"prepare_online_time_s": 0.3},
                "phase_profile": {
                    "query_start_sync_time_s": 0.01,
                    "dealer_preproc_rank_time_s": 0.32,
                    "dealer_preproc_slower_rank_time_s": 0.32,
                    "offline_phase_rank_time_s": 1.0,
                    "offline_phase_slower_rank_time_s": 1.2,
                    "online_phase_rank_time_s": 0.8,
                    "online_phase_slower_rank_time_s": 0.8,
                    "attributed_rank_time_s": 1.5,
                    "residual_unattributed_time_s": 0.02,
                },
                "online": {
                    "forward_time_s": 0.7,
                    "reveal_time_s": 0.1,
                    "online_total_time_s": 0.8,
                    "preproc_storage_bits_delta_from_offline": 0,
                    "preproc_logical_bits_delta_from_offline": 0,
                    "communication": {"bytes": 20, "rounds": 3, "time": 0.2},
                    "cost_report": {"online_bits_per_party": 1},
                },
                "totals": {
                    "e2e_time_s": 2.0,
                    "query_wall_time_s": wall,
                    "shaft_matched_time_s": 1.9,
                    "artifact_matched_time_s": 2.32,
                    "effective_communication_bytes_per_party": 123,
                    "transport_communication_bytes_per_party": 246,
                    "theoretical_communication_bytes_per_party": 120,
                    "communication_rounds": 5,
                    "communication_time_s": 0.3,
                },
            }

        single = _summarize_query_benchmark_results(
            args=args,
            rank=0,
            device=torch.device("cpu"),
            backend="gloo",
            bootstrap_time_s=0.1,
            benchmark_command_time_s=3.0,
            collect_specs_time_s=0.2,
            batch_specs_time_s=0.1,
            preload_untimed_total_s=0.3,
            model_template_init_time_s=0.4,
            resource_payload_prefill_time_s={"ltrand": 0.0, "small_ltz": 0.0, "dense_lut": 0.0, "exp_sign": 0.0},
            setup_phase_time_s=0.4,
            setup_warmup_records=[],
            measured_query_records=[_record(0, wall=2.5)],
            ltrand_specs=[],
            small_ltz_specs=[],
            dense_lut_specs=[],
            point_selector_specs=[],
            sign_specs=[],
            ltrand_batches=[],
            small_ltz_batches=[],
            dense_lut_batches=[],
            point_selector_batches=[],
            sign_batches=[],
            warmup_runs=0,
            fresh_query_runs=1,
            setup_warmup_queries=0,
            unsafe_reuse_resource_payloads=False,
        )
        self.assertEqual(single["config"]["primary_metric_name"], "e2e_time_s")
        self.assertEqual(single["totals"]["mean_query_wall_time_s"], 2.5)
        self.assertEqual(single["totals"]["artifact_matched_time_s"], 2.32)

        multi = _summarize_query_benchmark_results(
            args=args,
            rank=0,
            device=torch.device("cpu"),
            backend="gloo",
            bootstrap_time_s=0.1,
            benchmark_command_time_s=5.0,
            collect_specs_time_s=0.2,
            batch_specs_time_s=0.1,
            preload_untimed_total_s=0.3,
            model_template_init_time_s=0.4,
            resource_payload_prefill_time_s={"ltrand": 0.0, "small_ltz": 0.0, "dense_lut": 0.0, "exp_sign": 0.0},
            setup_phase_time_s=0.6,
            setup_warmup_records=[],
            measured_query_records=[_record(0, wall=2.5), _record(1, wall=3.5)],
            ltrand_specs=[],
            small_ltz_specs=[],
            dense_lut_specs=[],
            point_selector_specs=[],
            sign_specs=[],
            ltrand_batches=[],
            small_ltz_batches=[],
            dense_lut_batches=[],
            point_selector_batches=[],
            sign_batches=[],
            warmup_runs=0,
            fresh_query_runs=2,
            setup_warmup_queries=0,
            unsafe_reuse_resource_payloads=False,
        )
        self.assertEqual(multi["config"]["primary_metric_name"], "mean_query_wall_time_s")
        self.assertEqual(multi["totals"]["mean_query_wall_time_s"], 3.0)
        self.assertEqual(multi["totals"]["artifact_matched_time_s"], 2.32)


if __name__ == "__main__":
    unittest.main()
