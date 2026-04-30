from __future__ import annotations

import argparse
import json
from pathlib import Path

from real_mpc_code.paper_registry import (
    PAPER_ACCURACY_CASES_BY_ID,
    PAPER_BERT_TIMING_CASES_BY_ID,
    PAPER_GPT2_TIMING_CASES_BY_ID,
)
from real_mpc_code.ring_plans import DEFAULT_RING_PLAN, RING_PLAN_CHOICES

DEFAULT_PROMPTS_PATH = Path("research_exploration/gpt2_prompt_token_ids.json")

# Older base-preproc caches can resolve collected sign specs through this module
# when the benchmark is launched via `python -m real_mpc_code.paper_bench`.
try:
    from real_mpc_code.benchmark_gpt2_e2e_subsetprods import _CollectedExpSignSpec as _CollectedExpSignSpec
except (ImportError, ModuleNotFoundError):
    pass


def _build_transformer_e2e_args(args: argparse.Namespace) -> argparse.Namespace:
    case_id = str(args.case_id)
    if case_id in PAPER_GPT2_TIMING_CASES_BY_ID:
        from real_mpc_code.benchmark_gpt2_e2e_subsetprods import build_parser as build_gpt2_e2e_parser

        case = PAPER_GPT2_TIMING_CASES_BY_ID[case_id]
        parser = build_gpt2_e2e_parser()
        argv = [
            "--benchmark-mode",
            str(case.benchmark_mode),
            "--seq-len",
            str(case.seq_len),
            "--prompt",
            str(args.prompt),
            "--prompts-path",
            str(args.prompts_path),
            "--max-input-tokens",
            str(case.seq_len),
            "--world-size",
            str(int(args.world_size)),
            "--rank",
            str(int(args.rank)),
            "--rendezvous",
            str(args.rendezvous),
            "--distributed-backend",
            str(args.distributed_backend),
            "--device",
            str(args.device),
            "--dealer-device",
            str(case.dealer_device),
            "--frac-bits",
            str(case.frac_bits),
            "--total-bits",
            str(case.total_bits),
            "--ring-plan",
            str(getattr(args, "ring_plan", DEFAULT_RING_PLAN)),
            "--truncation-mode",
            str(case.truncation_mode),
            "--model-weight-visibility",
            str(case.model_weight_visibility),
            "--private-linear-mode",
            str(case.private_linear_mode),
            "--private-linear-owner-rank",
            "0",
            "--online-preproc-mode",
            str(case.online_preproc_mode),
            "--max-group-batch-size",
            str(case.max_group_batch_size),
            "--max-dense-lut-batch-size",
            str(case.max_dense_lut_batch_size),
            "--max-sign-batch-size",
            str(case.max_sign_batch_size),
            "--small-ltz-batch-target-entries",
            str(case.small_ltz_batch_target_entries),
            "--output-positions",
            str(case.output_positions),
            "--reveal-mode",
            str(case.reveal_mode),
            "--warmup-runs",
            str(case.warmup_runs),
            "--benchmark-runs",
            str(case.benchmark_runs),
            "--fresh-query-runs",
            str(case.fresh_query_runs),
            "--setup-warmup-queries",
            str(case.setup_warmup_queries),
            "--generated-output-device",
            str(case.generated_output_device),
            "--prefix",
            "gpt2",
            "--skip-reference-verification",
        ]
        if args.base_preproc_cache_dir is not None:
            argv.extend(["--base-preproc-cache-dir", str(args.base_preproc_cache_dir)])
        linear_ring_bits = getattr(args, "linear_ring_bits", None)
        if linear_ring_bits is not None:
            argv.extend(["--linear-ring-bits", str(int(linear_ring_bits))])
        linear_ring_schedule = getattr(args, "linear_ring_schedule", "auto")
        if str(linear_ring_schedule) != "auto":
            argv.extend(["--linear-ring-schedule", str(linear_ring_schedule)])
        if args.progress:
            argv.append("--progress")
        if args.profile:
            argv.append("--profile")
        if args.output_json is not None:
            argv.extend(["--output-json", str(args.output_json)])
        return parser.parse_args(argv)

    if case_id in PAPER_BERT_TIMING_CASES_BY_ID:
        from real_mpc_code.benchmark_bert_e2e_subsetprods import build_parser as build_bert_e2e_parser

        case = PAPER_BERT_TIMING_CASES_BY_ID[case_id]
        parser = build_bert_e2e_parser()
        argv = [
            "--bert-preset",
            str(case.preset),
            "--seq-len",
            str(case.seq_len),
            "--batch-size",
            str(case.batch_size),
            "--world-size",
            str(int(args.world_size)),
            "--rank",
            str(int(args.rank)),
            "--rendezvous",
            str(args.rendezvous),
            "--distributed-backend",
            str(args.distributed_backend),
            "--device",
            str(args.device),
            "--dealer-device",
            str(case.dealer_device),
            "--frac-bits",
            str(case.frac_bits),
            "--total-bits",
            str(case.total_bits),
            "--ring-plan",
            str(getattr(args, "ring_plan", DEFAULT_RING_PLAN)),
            "--truncation-mode",
            str(case.truncation_mode),
            "--private-linear-mode",
            str(case.private_linear_mode),
            "--private-linear-owner-rank",
            str(case.private_linear_owner_rank),
            "--online-preproc-mode",
            str(case.online_preproc_mode),
            "--warmup-runs",
            str(case.warmup_runs),
            "--benchmark-runs",
            str(case.benchmark_runs),
            "--fresh-query-runs",
            str(case.fresh_query_runs),
            "--setup-warmup-queries",
            str(case.setup_warmup_queries),
            "--input-std",
            str(case.input_std),
            "--generated-output-device",
            str(case.generated_output_device),
            "--prefix",
            "bert",
        ]
        if args.progress:
            argv.append("--progress")
        linear_ring_bits = getattr(args, "linear_ring_bits", None)
        if linear_ring_bits is not None:
            argv.extend(["--linear-ring-bits", str(int(linear_ring_bits))])
        linear_ring_schedule = getattr(args, "linear_ring_schedule", "auto")
        if str(linear_ring_schedule) != "auto":
            argv.extend(["--linear-ring-schedule", str(linear_ring_schedule)])
        if args.profile:
            argv.append("--profile")
        if args.output_json is not None:
            argv.extend(["--output-json", str(args.output_json)])
        return parser.parse_args(argv)

    raise SystemExit(f"unsupported transformer paper case: {case_id}")


def _run_transformer_e2e(args: argparse.Namespace) -> None:
    case_id = str(args.case_id)
    parsed = _build_transformer_e2e_args(args)
    if case_id in PAPER_GPT2_TIMING_CASES_BY_ID:
        from real_mpc_code.benchmark_gpt2_e2e_subsetprods import run_from_args as run_gpt2_e2e_from_args

        summary, output_json = run_gpt2_e2e_from_args(parsed)
    else:
        from real_mpc_code.benchmark_bert_e2e_subsetprods import run_from_args as run_bert_e2e_from_args

        summary, output_json = run_bert_e2e_from_args(parsed)
    print(json.dumps({"case_id": case_id, "output_json": str(output_json), "summary_keys": list(summary.keys())}, indent=2))


def _build_task_accuracy_args(args: argparse.Namespace) -> tuple[str, argparse.Namespace]:
    case_id = str(args.case_id)
    if case_id not in PAPER_ACCURACY_CASES_BY_ID:
        raise SystemExit(f"unsupported accuracy paper case: {case_id}")
    case = PAPER_ACCURACY_CASES_BY_ID[case_id]
    if case.kind == "gpt2_lambada":
        from real_mpc_code.task_accuracy import build_lambada_parser

        parser = build_lambada_parser()
        argv = [
            "--dataset-name",
            str(args.dataset_name),
            "--split",
            str(args.split),
            "--context-lengths",
            str(case.seq_len),
            "--batch-size",
            str(case.batch_size),
            "--device",
            str(args.device),
        ]
        if args.dataset_config is not None:
            argv.extend(["--dataset-config", str(args.dataset_config)])
        if args.max_examples is not None:
            argv.extend(["--max-examples", str(int(args.max_examples))])
        if args.output_json is not None:
            argv.extend(["--output-json", str(args.output_json)])
        return case.kind, parser.parse_args(argv)
    if case.kind == "bert_sst2":
        from real_mpc_code.task_accuracy import build_sst2_parser

        parser = build_sst2_parser()
        argv = [
            "--preset",
            str(case.model_id),
            "--split",
            str(args.split),
            "--batch-size",
            str(case.batch_size),
            "--max-length",
            "128",
            "--device",
            str(args.device),
        ]
        if args.max_examples is not None:
            argv.extend(["--max-examples", str(int(args.max_examples))])
        if args.output_json is not None:
            argv.extend(["--output-json", str(args.output_json)])
        return case.kind, parser.parse_args(argv)
    raise SystemExit(f"unsupported accuracy kind: {case.kind}")


def _run_task_accuracy(args: argparse.Namespace) -> None:
    kind, parsed = _build_task_accuracy_args(args)
    if kind == "gpt2_lambada":
        from real_mpc_code.task_accuracy import run_lambada_from_args

        payload, output_json = run_lambada_from_args(parsed)
    else:
        from real_mpc_code.task_accuracy import run_sst2_from_args

        payload, output_json = run_sst2_from_args(parsed)
    print(json.dumps({"case_id": str(args.case_id), "output_json": str(output_json), "task": payload["task"]}, indent=2))


def _run_primitive_accounting(args: argparse.Namespace) -> None:
    from research_exploration.build_current_protocol_cost_workbook import build_workbook

    output_path = build_workbook(Path(args.output_workbook))
    print(json.dumps({"workbook": str(output_path)}, indent=2))


def _run_primitive_check(args: argparse.Namespace) -> None:
    if str(args.check) == "workbook-alignment":
        from scripts.verify_current_protocol_workbook_alignment import main as verify_workbook_alignment

        verify_workbook_alignment()
        return
    if str(args.check) == "bert-accounting-alignment":
        from scripts.verify_bert_accounting_alignment import main as verify_bert_accounting_alignment

        verify_bert_accounting_alignment()
        return
    raise SystemExit(f"unsupported primitive check: {args.check}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified benchmark and accounting CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    e2e = subparsers.add_parser("transformer-e2e", help="Run an approved GPT2 or BERT transformer paper case.")
    e2e.add_argument("--case-id", required=True)
    e2e.add_argument("--rank", type=int, required=True)
    e2e.add_argument("--rendezvous", required=True)
    e2e.add_argument("--world-size", type=int, default=2)
    e2e.add_argument("--distributed-backend", default="auto")
    e2e.add_argument("--device", default="cuda")
    e2e.add_argument("--prompt", default="bench")
    e2e.add_argument("--prompts-path", type=Path, default=DEFAULT_PROMPTS_PATH)
    e2e.add_argument("--base-preproc-cache-dir", type=Path, default=None)
    e2e.add_argument("--output-json", type=Path, default=None)
    e2e.add_argument("--ring-plan", choices=RING_PLAN_CHOICES, default=DEFAULT_RING_PLAN)
    e2e.add_argument("--linear-ring-bits", type=int, default=None)
    e2e.add_argument("--linear-ring-schedule", choices=("auto", "islands", "per_matmul", "norm_inputs"), default="auto")
    e2e.add_argument("--profile", action=argparse.BooleanOptionalAction, default=False)
    e2e.add_argument("--progress", action=argparse.BooleanOptionalAction, default=False)
    e2e.set_defaults(func=_run_transformer_e2e)

    accuracy = subparsers.add_parser("task-accuracy", help="Run an approved GPT2 Lambada or BERT SST-2 accuracy case.")
    accuracy.add_argument("--case-id", required=True)
    accuracy.add_argument("--device", default="auto")
    accuracy.add_argument("--dataset-name", default="EleutherAI/lambada_openai")
    accuracy.add_argument("--dataset-config", default=None)
    accuracy.add_argument("--split", default="test")
    accuracy.add_argument("--max-examples", type=int, default=None)
    accuracy.add_argument("--output-json", type=Path, default=None)
    accuracy.set_defaults(func=_run_task_accuracy)

    accounting = subparsers.add_parser("primitive-accounting", help="Rebuild the protocol-cost workbook.")
    accounting.add_argument("--output-workbook", type=Path, required=True)
    accounting.set_defaults(func=_run_primitive_accounting)

    check = subparsers.add_parser("primitive-check", help="Run workbook and accounting alignment checks.")
    check.add_argument("--check", choices=("workbook-alignment", "bert-accounting-alignment"), required=True)
    check.set_defaults(func=_run_primitive_check)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
