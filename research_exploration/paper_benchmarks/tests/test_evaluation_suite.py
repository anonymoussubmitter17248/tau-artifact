from __future__ import annotations

from types import SimpleNamespace
import unittest

from real_mpc_code.paper_registry import PAPER_GPT2_TIMING_CASES
from research_exploration.paper_benchmarks.evaluation_suite_specs import EVALUATION_GROUPS
from research_exploration.paper_benchmarks.run_paper_evaluation_suite import _run_failure_lines


class EvaluationSuiteSpecTests(unittest.TestCase):
    def test_expected_groups_exist(self) -> None:
        self.assertIn("nonlinear_micro", EVALUATION_GROUPS)
        self.assertIn("transformer_main_gpt2", EVALUATION_GROUPS)
        self.assertIn("transformer_main_bert", EVALUATION_GROUPS)
        self.assertIn("gpt2_variant_grid", EVALUATION_GROUPS)
        self.assertIn("gpt2_accuracy_lambada", EVALUATION_GROUPS)
        self.assertIn("bert_accuracy_sst2", EVALUATION_GROUPS)
        self.assertIn("multiparty_scaling", EVALUATION_GROUPS)

    def test_variant_grid_contains_all_tau_modes(self) -> None:
        case_ids = EVALUATION_GROUPS["gpt2_variant_grid"].remote_case_ids
        self.assertEqual(len(case_ids), 4)
        self.assertIn("tau_gpt2_seq64_secret_shared_local", case_ids)
        self.assertIn("tau_gpt2_seq128_secret_shared_exact", case_ids)

    def test_bert_group_is_runnable(self) -> None:
        group = EVALUATION_GROUPS["transformer_main_bert"]
        self.assertEqual(group.status, "runnable")
        self.assertIn("tau_bert-base_encoder_secret_shared_local", group.remote_case_ids)
        self.assertIn("sigma_bert_large_encoder_128", group.remote_case_ids)
        self.assertTrue(group.notes)

    def test_gpt2_long_context_rows_are_not_paper_facing(self) -> None:
        self.assertNotIn("gpt2_local_context_appendix", EVALUATION_GROUPS)
        self.assertEqual({int(case.seq_len) for case in PAPER_GPT2_TIMING_CASES}, {64, 128})
        for group in EVALUATION_GROUPS.values():
            self.assertFalse(any("seq256" in case_id or "seq512" in case_id for case_id in group.remote_case_ids))

    def test_accuracy_groups_are_runnable(self) -> None:
        self.assertEqual(EVALUATION_GROUPS["gpt2_accuracy_lambada"].status, "runnable")
        self.assertIn("tau_gpt2_lambada_128", EVALUATION_GROUPS["gpt2_accuracy_lambada"].remote_case_ids)
        self.assertEqual(EVALUATION_GROUPS["bert_accuracy_sst2"].status, "runnable")
        self.assertIn("tau_bert-large_sst2", EVALUATION_GROUPS["bert_accuracy_sst2"].remote_case_ids)

    def test_multiparty_group_is_runnable(self) -> None:
        group = EVALUATION_GROUPS["multiparty_scaling"]
        self.assertEqual(group.status, "runnable")
        self.assertEqual(group.remote_case_ids, ("tau_gpt2_seq64_multiparty_probabilistic",))

    def test_run_failure_lines_allows_documented_shaft_layernorm_skip(self) -> None:
        failures = _run_failure_lines(
            remote_results=[
                SimpleNamespace(case_id="shaft_cuda1_layernorm_micro", status="skipped", reason="documented"),
                SimpleNamespace(case_id="tau_gpt2_seq64_secret_shared_local", status="completed", reason=None),
            ],
            local_results=[],
            skipped_groups=[],
        )
        self.assertEqual(failures, [])

    def test_run_failure_lines_rejects_unexpected_remote_failure(self) -> None:
        failures = _run_failure_lines(
            remote_results=[
                SimpleNamespace(case_id="tau_gpt2_seq64_secret_shared_local", status="failed", reason="boom"),
            ],
            local_results=[],
            skipped_groups=[],
        )
        self.assertEqual(failures, ["remote tau_gpt2_seq64_secret_shared_local: failed: boom"])


if __name__ == "__main__":
    unittest.main()
