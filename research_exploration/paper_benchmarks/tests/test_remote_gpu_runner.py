from __future__ import annotations

import json
import unittest

from research_exploration.paper_benchmarks.remote_gpu_runner import (
    SYNC_PATHS_BY_SYSTEM,
    _inject_shaft_formula_metrics,
    compute_shaft_formula_candidates,
    parse_shaft_gpt2,
    parse_shaft_bert,
    parse_shaft_gelu,
    parse_shaft_softmax,
    parse_sigma_gpt2,
    parse_sigma_layernorm,
    parse_sigma_transformer,
    parse_sigma_softmax,
    parse_tau_accuracy_json,
    parse_tau_multiparty_scaling,
    parse_tau_transformer_e2e,
    parse_tau_gpt2_e2e,
    select_case_ids,
)
from research_exploration.paper_benchmarks.remote_gpu_specs import CASES, DEPLOYMENTS, NETWORK_PROFILES, SYSTEMS, WORKLOADS


class RemoteParserTests(unittest.TestCase):
    def test_tau_sync_paths_include_unified_paper_entrypoints(self) -> None:
        tau_paths = {str(path) for path in SYNC_PATHS_BY_SYSTEM["tau"]}
        self.assertTrue(any(path.endswith("/real_mpc_code/task_accuracy.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/real_mpc_code/bit_packing.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/real_mpc_code/layernorm_structured.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/real_mpc_code/multiparty_gpt2_scaling.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/real_mpc_code/paper_bench.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/real_mpc_code/paper_registry.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/real_mpc_code/precision_configs.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/real_mpc_code/ring_plans.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/real_mpc_code/distributed_bench.py") for path in tau_paths))
        self.assertTrue(any(path.endswith("/scripts/prepare_gpt2_model.py") for path in tau_paths))
        self.assertFalse(any(path.endswith("/real_mpc_code/benchmark_cuda_preflight.py") for path in tau_paths))
        self.assertFalse(any(path.endswith("/real_mpc_code/benchmark_subsetprods_ltrand.py") for path in tau_paths))

    def test_parse_sigma_softmax_extracts_per_host_metrics(self) -> None:
        metrics = parse_sigma_softmax(
            stdout_by_host={
                "cuda1": "Time taken=1234 micros\nMaxpool time=777 micros\nComm=4096 B\n",
                "cuda2": "Time taken=1337 micros\nMaxpool time=800 micros\nComm=5000 B\n",
            },
            collected_files={},
        )
        self.assertEqual(metrics["per_host"]["cuda1"]["time_us"], 1234)
        self.assertEqual(metrics["per_host"]["cuda2"]["comm_bytes"], 5000)
        self.assertEqual(metrics["max_time_us"], 1337)

    def test_parse_sigma_layernorm_accepts_printed_total_time(self) -> None:
        metrics = parse_sigma_layernorm(
            stdout_by_host={
                "cuda1": (
                    "Layernorm time=0 micros\n"
                    "Comm time=25282 micros\n"
                    "Transfer time=3381 micros\n"
                    "Online Time = 12.463 milliseconds\n"
                    "Total Time (including Key Read) = 46.7843 milliseconds\n"
                    "layernorm: tests/fss/layernorm.cu:132: int main(int, char**): Assertion `0' failed.\n"
                )
            },
            collected_files={},
        )
        self.assertEqual(metrics["per_host"]["cuda1"]["time_us"], 0)
        self.assertAlmostEqual(metrics["per_host"]["cuda1"]["total_time_ms"], 46.7843)
        self.assertAlmostEqual(metrics["max_total_time_s"], 0.0467843)
        self.assertTrue(metrics["per_host"]["cuda1"]["artifact_forced_abort"])

    def test_parse_sigma_gpt2_extracts_evaluator_and_key_stats(self) -> None:
        metrics = parse_sigma_gpt2(
            stdout_by_host={},
            collected_files={
                "cuda1:dealer.txt": "Total time=2095905 us\nKey size=7308230656 B (6.806320 GB)\n",
                "cuda1:evaluator.txt": (
                    "Total time=2218345 us\n"
                    "Comm time=153914 us\n"
                    "Total Comm=397697042 B (0.370384 GB)\n"
                ),
                "cuda2:dealer.txt": "Total time=2095000 us\nKey size=7308230656 B (6.806320 GB)\n",
                "cuda2:evaluator.txt": (
                    "Total time=2220000 us\n"
                    "Comm time=150000 us\n"
                    "Total Comm=397697042 B (0.370384 GB)\n"
                ),
            },
        )
        self.assertEqual(metrics["per_host"]["cuda1"]["dealer"]["key_size_bytes"], 7308230656)
        self.assertEqual(metrics["per_host"]["cuda1"]["evaluator"]["comm_time_us"], 153914)
        self.assertEqual(metrics["max_evaluator_total_time_us"], 2220000)

    def test_parse_sigma_gpt2_extracts_online_only_stats(self) -> None:
        metrics = parse_sigma_gpt2(
            stdout_by_host={},
            collected_files={
                "cuda1:online.txt": (
                    "Total time=2583868 us\n"
                    "Comm time=1393518 us\n"
                    "Total Comm=397697042 B (0.370384 GB)\n"
                ),
                "cuda2:online.txt": (
                    "Total time=2583826 us\n"
                    "Comm time=1404968 us\n"
                    "Total Comm=397697042 B (0.370384 GB)\n"
                ),
            },
        )
        self.assertEqual(metrics["per_host"]["cuda1"]["online"]["comm_time_us"], 1393518)
        self.assertEqual(metrics["max_total_time_us"], 2583868)

    def test_parse_sigma_gpt2_accepts_unitless_total_time_field(self) -> None:
        metrics = parse_sigma_gpt2(
            stdout_by_host={},
            collected_files={
                "cuda1:online.txt": (
                    "Time in ms\n"
                    "Total time=10714555\n"
                    "Comm time=8671010\n"
                    "Total Comm=397697042 B (0.370384 GB)\n"
                ),
            },
        )
        self.assertEqual(metrics["per_host"]["cuda1"]["online"]["total_time"], 10714555)
        self.assertEqual(metrics["max_total_time_us"], 10714555)

    def test_parse_sigma_transformer_extracts_dealer_and_evaluator_stats(self) -> None:
        metrics = parse_sigma_transformer(
            stdout_by_host={},
            collected_files={
                "cuda1:dealer.txt": "Total time=4100000 us\nKey size=14290000000 B (14.290000 GB)\n",
                "cuda1:evaluator.txt": "Total time=2200000 us\nTotal Comm=820000000 B (0.820000 GB)\n",
                "cuda2:dealer.txt": "Total time=4050000 us\nKey size=14290000000 B (14.290000 GB)\n",
                "cuda2:evaluator.txt": "Total time=2210000 us\nTotal Comm=820000000 B (0.820000 GB)\n",
            },
        )
        self.assertEqual(metrics["per_host"]["cuda1"]["dealer"]["key_size_bytes"], 14290000000)
        self.assertEqual(metrics["max_evaluator_total_time_us"], 2210000)

    def test_parse_shaft_softmax_selects_length_128(self) -> None:
        metrics = parse_shaft_softmax(
            stdout_by_host={
                "cuda1": (
                    "l=32 time: 0.1157s, bytes: 0.0596 MB, rounds: 41\n"
                    "l=128 time: 0.1112s, bytes: 0.2383 MB, rounds: 41\n"
                )
            },
            collected_files={},
        )
        self.assertEqual(len(metrics["rows"]), 2)
        self.assertEqual(metrics["selected_length_128"]["length"], 128)
        self.assertAlmostEqual(metrics["selected_length_128"]["time_s"], 0.1112)

    def test_parse_shaft_gelu_selects_128x3072(self) -> None:
        metrics = parse_shaft_gelu(
            stdout_by_host={
                "cuda1": (
                    "max error: 0.0195, avg error: 0.000741\n"
                    "(128, 3072) time: 0.1554s, bytes: 354 MB, rounds: 19\n"
                    "(128, 4096) time: 0.1809s, bytes: 472 MB, rounds: 19\n"
                )
            },
            collected_files={},
        )
        self.assertAlmostEqual(metrics["max_error"], 0.0195)
        self.assertEqual(metrics["selected_shape_128x3072"]["shape"], [128, 3072])
        self.assertAlmostEqual(metrics["selected_shape_128x3072"]["time_s"], 0.1554)

    def test_parse_shaft_bert_extracts_comm_and_rounds(self) -> None:
        metrics = parse_shaft_bert(
            stdout_by_host={"cuda1": "comp time: 12.34s\ncomm byte: 4.56 GB, round: 789\n"},
            collected_files={},
        )
        self.assertAlmostEqual(metrics["reported_comp_time_s"], 12.34)
        self.assertAlmostEqual(metrics["reported_comm_gb"], 4.56)
        self.assertEqual(metrics["reported_rounds"], 789)

    def test_parse_shaft_gpt2_extracts_comm_and_rounds(self) -> None:
        metrics = parse_shaft_gpt2(
            stdout_by_host={"cuda1": "comm byte: 5.76 GB, round: 1445\n"},
            collected_files={},
        )
        self.assertAlmostEqual(metrics["reported_comm_gb"], 5.76)
        self.assertEqual(metrics["reported_rounds"], 1445)

    def test_compute_shaft_formula_candidates_keeps_both_models(self) -> None:
        profile = NETWORK_PROFILES["latency_0p5ms_rate_3gbps"]
        models = compute_shaft_formula_candidates(
            comp_time_s=6.55,
            comm_gb=11.27,
            rounds=1445,
            profile=profile,
        )
        self.assertEqual(set(models.keys()), {"per_party_bytes", "doubled_bytes"})
        self.assertLess(models["per_party_bytes"]["network_time_s"], models["doubled_bytes"]["network_time_s"])
        self.assertAlmostEqual(models["per_party_bytes"]["network_time_s"], (11.27 / 0.375) + (1445 * 0.0005), places=6)
        self.assertAlmostEqual(models["doubled_bytes"]["network_time_s"], (2.0 * 11.27 / 0.375) + (1445 * 0.0005), places=6)

    def test_injected_shaft_formula_uses_per_party_bytes(self) -> None:
        metrics = {
            "reported_comp_time_s": 6.56,
            "reported_comm_gb": 11.27,
            "reported_rounds": 1445,
        }
        _inject_shaft_formula_metrics(metrics, NETWORK_PROFILES["latency_4ms_rate_400mbps"])
        self.assertEqual(metrics["shaft_formula_variant"], "per_party_bytes")
        self.assertAlmostEqual(metrics["estimated_network_time_s"], (11.27 / 0.05) + (1445 * 0.004), places=6)
        self.assertAlmostEqual(metrics["estimated_total_time_s"], 237.74, places=6)
        self.assertAlmostEqual(metrics["shaft_formula_candidates"]["doubled_bytes"]["total_time_s"], 463.14, places=6)

    def test_parse_tau_gpt2_e2e_extracts_rank_metrics(self) -> None:
        payload = {
            "results": [
                {
                    "config": {
                        "seq_len": 64,
                        "truncation_mode": "local",
                        "private_linear_mode": "model_owner_preproc",
                        "softmax_mode": "baseline",
                        "online_preproc_mode": "resident",
                    },
                    "verification": {
                        "argmax_match": True,
                        "top5_match": True,
                        "mean_abs_logit_diff": 1.25,
                        "max_abs_logit_diff": 9.5,
                    },
                    "offline": {
                        "slower_rank_elapsed_s": 7.58,
                        "communication": {"bytes": 1461734920, "rounds": 222},
                    },
                    "online": {
                        "online_total_time_s": {"mean_s": 2.12},
                        "communication": {"bytes": 489844624, "rounds": 513},
                    },
                    "totals": {
                        "e2e_time_s": 9.70,
                        "communication_bytes_per_party": 1951579544,
                        "communication_rounds": 735,
                    },
                }
            ]
        }
        metrics = parse_tau_gpt2_e2e(
            stdout_by_host={},
            collected_files={
                "cuda1:rank0.json": json.dumps(payload),
                "cuda2:rank1.json": json.dumps(payload),
            },
        )
        self.assertAlmostEqual(metrics["max_e2e_time_s"], 9.70)
        self.assertEqual(metrics["max_total_comm_bytes"], 1951579544)
        self.assertEqual(metrics["max_total_transport_comm_bytes"], 1951579544)
        self.assertEqual(metrics["max_total_rounds"], 735)
        self.assertTrue(metrics["per_host"]["cuda1"]["argmax_match"])
        self.assertEqual(metrics["per_host"]["cuda2"]["total_comm_bytes"], 1951579544)

    def test_parse_tau_multiparty_scaling_extracts_points(self) -> None:
        payload = {
            "seq_len": 64,
            "truncation_mode": "probabilistic",
            "distributed_backend": "gloo",
            "plot_metric": "e2e_time_s",
            "points": [
                {
                    "world_size": 4,
                    "e2e_time_s": 10.0,
                    "query_wall_time_s": 11.0,
                    "communication_gb_per_party": 0.25,
                },
                {
                    "world_size": 8,
                    "e2e_time_s": 13.0,
                    "query_wall_time_s": 14.0,
                    "communication_gb_per_party": 0.30,
                },
            ],
        }
        metrics = parse_tau_multiparty_scaling(
            stdout_by_host={},
            collected_files={"cuda1:summary.json": json.dumps(payload)},
        )
        self.assertEqual(metrics["seq_len"], 64)
        self.assertEqual(metrics["truncation_mode"], "probabilistic")
        self.assertAlmostEqual(metrics["max_e2e_time_s"], 13.0)
        self.assertAlmostEqual(metrics["max_communication_gb_per_party"], 0.30)

    def test_parse_tau_transformer_e2e_accepts_generic_output_diff_fields(self) -> None:
        payload = {
            "results": [
                {
                    "config": {
                        "seq_len": 128,
                        "truncation_mode": "local",
                        "private_linear_mode": "model_owner_preproc",
                        "online_preproc_mode": "layer_stream",
                    },
                    "verification": {
                        "mean_abs_output_diff": 0.25,
                        "max_abs_output_diff": 1.5,
                    },
                    "offline": {
                        "slower_rank_elapsed_s": 10.0,
                        "communication": {"bytes": 100, "rounds": 5},
                    },
                    "online": {
                        "online_total_time_s": {"mean_s": 3.5},
                        "communication": {"bytes": 50, "rounds": 9},
                    },
                    "totals": {
                        "e2e_time_s": 13.5,
                        "communication_bytes_per_party": 150,
                        "communication_rounds": 14,
                    },
                }
            ]
        }
        metrics = parse_tau_transformer_e2e(
            stdout_by_host={},
            collected_files={"cuda1:rank0.json": json.dumps(payload)},
        )
        self.assertAlmostEqual(metrics["per_host"]["cuda1"]["mean_abs_output_diff"], 0.25)
        self.assertAlmostEqual(metrics["per_host"]["cuda1"]["max_abs_output_diff"], 1.5)

    def test_parse_tau_transformer_e2e_uses_exact_output_match_when_argmax_is_absent(self) -> None:
        payload = {
            "results": [
                {
                    "config": {
                        "seq_len": 128,
                        "truncation_mode": "local",
                        "private_linear_mode": "model_owner_preproc",
                        "online_preproc_mode": "layer_stream",
                    },
                    "verification": {
                        "exact_output_match": True,
                        "mean_abs_output_diff": 0.0,
                        "max_abs_output_diff": 0.0,
                    },
                    "offline": {
                        "slower_rank_elapsed_s": 10.0,
                        "communication": {"bytes": 100, "rounds": 5},
                    },
                    "online": {
                        "online_total_time_s": {"mean_s": 3.5},
                        "communication": {"bytes": 50, "rounds": 9},
                    },
                    "totals": {
                        "e2e_time_s": 13.5,
                        "communication_bytes_per_party": 150,
                        "communication_rounds": 14,
                    },
                }
            ]
        }
        metrics = parse_tau_transformer_e2e(
            stdout_by_host={},
            collected_files={"cuda1:rank0.json": json.dumps(payload)},
        )
        self.assertTrue(metrics["per_host"]["cuda1"]["exact_output_match"])
        self.assertTrue(metrics["per_host"]["cuda1"]["argmax_match"])

    def test_parse_tau_accuracy_json_handles_lambada_rows(self) -> None:
        metrics = parse_tau_accuracy_json(
            stdout_by_host={},
            collected_files={
                "cuda1:accuracy.json": json.dumps(
                    {
                        "task": "lambada",
                        "results": {
                            "128": {
                                "context_len": 128,
                                "eligible_examples": 10,
                                "exact_match_count": 3,
                                "accuracy": 0.3,
                            }
                        },
                    }
                )
            },
        )
        self.assertEqual(metrics["per_host"]["cuda1"]["context_len"], 128)
        self.assertAlmostEqual(metrics["per_host"]["cuda1"]["accuracy"], 0.3)

    def test_parse_tau_accuracy_json_handles_scalar_accuracy(self) -> None:
        metrics = parse_tau_accuracy_json(
            stdout_by_host={},
            collected_files={
                "cuda1:accuracy.json": json.dumps(
                    {
                        "task": "sst2",
                        "sample_count": 872,
                        "correct_count": 800,
                        "accuracy": 800 / 872,
                    }
                )
            },
        )
        self.assertEqual(metrics["per_host"]["cuda1"]["sample_count"], 872)
        self.assertAlmostEqual(metrics["max_accuracy"], 800 / 872)

    def test_parse_shaft_bert_handles_comp_and_comm(self) -> None:
        metrics = parse_shaft_bert(
            stdout_by_host={
                "cuda2": "comp time: 8.20s\ncomm byte: 10.46 GB, round: 1495\n",
            },
            collected_files={},
        )
        self.assertAlmostEqual(metrics["reported_comp_time_s"], 8.20)
        self.assertAlmostEqual(metrics["reported_comm_gb"], 10.46)
        self.assertEqual(metrics["reported_rounds"], 1495)


class RemoteSpecTests(unittest.TestCase):
    def test_expected_remote_specs_exist(self) -> None:
        self.assertIn("tau", SYSTEMS)
        self.assertIn("sigma", SYSTEMS)
        self.assertIn("gpt2_small_next_token_64", WORKLOADS)
        self.assertIn("gpt2_small_next_token_128", WORKLOADS)
        self.assertNotIn("gpt2_small_next_token_256", WORKLOADS)
        self.assertNotIn("gpt2_small_next_token_512", WORKLOADS)
        self.assertIn("tau_cuda1_cuda2", DEPLOYMENTS)
        self.assertIn("tau_cuda1", DEPLOYMENTS)
        self.assertIn("sigma_cuda1_cuda2", DEPLOYMENTS)
        self.assertIn("latency_0p5ms_rate_3gbps", NETWORK_PROFILES)
        self.assertIn("latency_4ms_rate_400mbps", NETWORK_PROFILES)
        self.assertIn("tau_gpt2_seq64_secret_shared_local", CASES)
        self.assertIn("sigma_gpt2_small_next_token_64", CASES)
        self.assertIn("shaft_gpt2_small_next_token_64", CASES)
        self.assertIn("sigma_gpt2_small_next_token_128", CASES)
        self.assertIn("tau_bert-base_encoder_secret_shared_local", CASES)
        self.assertIn("tau_gpt2_lambada_64", CASES)
        self.assertIn("tau_gpt2_seq64_multiparty_probabilistic", CASES)
        self.assertIn("tau_bert-base_sst2", CASES)
        self.assertIn("sigma_bert_large_encoder_128", CASES)
        self.assertIn("shaft_bert_base_encoder_128", CASES)
        self.assertNotIn("tau_gpt2_seq256_secret_shared_local", CASES)
        self.assertNotIn("tau_gpt2_seq512_secret_shared_local", CASES)
        self.assertNotIn("tau_gpt2_seq256_secret_shared_exact", CASES)
        self.assertNotIn("tau_gpt2_seq512_secret_shared_exact", CASES)
        self.assertEqual(CASES["sigma_gpt2_small_next_token_128"].execution.connectivity_port, 42002)

    def test_multiparty_case_runs_on_loopback_with_gloo(self) -> None:
        case = CASES["tau_gpt2_seq64_multiparty_probabilistic"]
        self.assertEqual(case.deployment_id, "tau_cuda1")
        self.assertIsNotNone(case.execution)
        assert case.execution is not None
        self.assertEqual(case.execution.network_scope, "loopback")
        self.assertEqual(case.execution.parser, "tau_multiparty_scaling")
        self.assertIn("--distributed-backend gloo", case.execution.command or "")
        self.assertIn("--truncation-mode probabilistic", case.execution.command or "")

    def test_shaft_layernorm_is_explicitly_skipped(self) -> None:
        support = CASES["shaft_cuda1_layernorm_micro"]
        self.assertIsNone(support.execution)
        self.assertIn("does not expose a standalone LayerNorm", support.skip_reason)

    def test_case_selection_filters_by_system_and_workload(self) -> None:
        case_ids = select_case_ids(
            system_ids=["shaft"],
            workload_ids=["softmax_micro"],
            deployment_ids=["shaft_cuda1", "shaft_cuda2"],
        )
        self.assertEqual(case_ids, ["shaft_cuda1_softmax_micro", "shaft_cuda2_softmax_micro"])

    def test_tau_selection_filters_exact_mode_cases(self) -> None:
        case_ids = select_case_ids(
            system_ids=["tau"],
            workload_ids=["gpt2_small_next_token_64"],
            deployment_ids=["tau_cuda1_cuda2"],
        )
        self.assertIn("tau_gpt2_seq64_secret_shared_exact", case_ids)
        self.assertIn("tau_gpt2_seq64_secret_shared_local", case_ids)


if __name__ == "__main__":
    unittest.main()
