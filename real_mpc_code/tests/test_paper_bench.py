from __future__ import annotations

import argparse
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from real_mpc_code import paper_bench


class _FakeParser:
    def parse_args(self, argv: list[str]) -> argparse.Namespace:
        values: dict[str, str] = {}
        idx = 0
        while idx < len(argv):
            token = argv[idx]
            if not token.startswith("--"):
                idx += 1
                continue
            key = token[2:].replace("-", "_")
            if idx + 1 < len(argv) and not argv[idx + 1].startswith("--"):
                values[key] = argv[idx + 1]
                idx += 2
                continue
            values[key] = "true"
            idx += 1
        return argparse.Namespace(**values)


def _fake_module(*, parser_factory) -> types.ModuleType:
    module = types.ModuleType("fake")
    module.build_parser = parser_factory
    module.build_lambada_parser = parser_factory
    module.build_sst2_parser = parser_factory
    module.run_from_args = lambda args: ({"ok": True}, Path("/tmp/out.json"))
    module.run_lambada_from_args = module.run_from_args
    module.run_sst2_from_args = module.run_from_args
    return module


class PaperBenchTests(unittest.TestCase):
    def test_parser_exposes_expected_subcommands(self) -> None:
        parser = paper_bench.build_parser()
        subcommands = parser._subparsers._group_actions[0].choices  # type: ignore[attr-defined]
        self.assertEqual(
            set(subcommands),
            {"transformer-e2e", "task-accuracy", "primitive-accounting", "primitive-check"},
        )

    def test_build_transformer_e2e_args_uses_registry_case(self) -> None:
        args = argparse.Namespace(
            case_id="tau_gpt2_seq128_secret_shared_local",
            world_size=2,
            rank=0,
            rendezvous="tcp://127.0.0.1:29511",
            distributed_backend="nccl",
            device="cuda",
            prompt="bench",
            prompts_path=paper_bench.DEFAULT_PROMPTS_PATH,
            base_preproc_cache_dir=None,
            output_json=Path("/tmp/tau.json"),
            profile=False,
            progress=False,
        )

        with mock.patch.dict(
            sys.modules,
            {
                "real_mpc_code.benchmark_gpt2_e2e_subsetprods": _fake_module(
                    parser_factory=_FakeParser
                ),
            },
        ):
            parsed = paper_bench._build_transformer_e2e_args(args)

        self.assertEqual(parsed.seq_len, "128")
        self.assertEqual(parsed.truncation_mode, "local")
        self.assertEqual(parsed.private_linear_mode, "secret_shared")
        self.assertEqual(parsed.benchmark_mode, "current_e2e_next_token")
        self.assertEqual(parsed.ring_plan, "default")
        self.assertEqual(parsed.output_json, "/tmp/tau.json")

    def test_build_transformer_e2e_args_passes_ring_plan_override(self) -> None:
        args = argparse.Namespace(
            case_id="tau_gpt2_seq64_secret_shared_local",
            world_size=2,
            rank=0,
            rendezvous="tcp://127.0.0.1:29511",
            distributed_backend="nccl",
            device="cuda",
            prompt="bench",
            prompts_path=paper_bench.DEFAULT_PROMPTS_PATH,
            base_preproc_cache_dir=None,
            output_json=None,
            profile=False,
            progress=False,
            ring_plan="f12_ring36",
        )

        with mock.patch.dict(
            sys.modules,
            {
                "real_mpc_code.benchmark_gpt2_e2e_subsetprods": _fake_module(
                    parser_factory=_FakeParser
                ),
            },
        ):
            parsed = paper_bench._build_transformer_e2e_args(args)

        self.assertEqual(parsed.ring_plan, "f12_ring36")

    def test_build_transformer_e2e_args_passes_linear_ring_override(self) -> None:
        args = argparse.Namespace(
            case_id="tau_gpt2_seq64_secret_shared_local",
            world_size=2,
            rank=0,
            rendezvous="tcp://127.0.0.1:29511",
            distributed_backend="nccl",
            device="cuda",
            prompt="bench",
            prompts_path=paper_bench.DEFAULT_PROMPTS_PATH,
            base_preproc_cache_dir=None,
            output_json=None,
            profile=False,
            progress=False,
            ring_plan="default",
            linear_ring_bits=36,
            linear_ring_schedule="islands",
        )

        with mock.patch.dict(
            sys.modules,
            {
                "real_mpc_code.benchmark_gpt2_e2e_subsetprods": _fake_module(
                    parser_factory=_FakeParser
                ),
            },
        ):
            parsed = paper_bench._build_transformer_e2e_args(args)

        self.assertEqual(parsed.linear_ring_bits, "36")
        self.assertEqual(parsed.linear_ring_schedule, "islands")

    def test_build_task_accuracy_args_uses_registry_case(self) -> None:
        args = argparse.Namespace(
            case_id="tau_gpt2_lambada_64",
            dataset_name="EleutherAI/lambada_openai",
            dataset_config=None,
            split="test",
            max_examples=None,
            output_json=None,
            device="cuda",
        )

        with mock.patch.dict(
            sys.modules,
            {
                "real_mpc_code.task_accuracy": _fake_module(
                    parser_factory=_FakeParser
                ),
            },
        ):
            kind, parsed = paper_bench._build_task_accuracy_args(args)

        self.assertEqual(kind, "gpt2_lambada")
        self.assertEqual(parsed.batch_size, "384")
        self.assertEqual(parsed.context_lengths, "64")
        self.assertEqual(parsed.split, "test")


if __name__ == "__main__":
    unittest.main()
