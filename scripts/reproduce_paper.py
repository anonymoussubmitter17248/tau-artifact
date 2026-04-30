from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "reproduction_results"
LAN_GROUPS = (
    "nonlinear_micro",
    "transformer_main_gpt2",
    "transformer_main_bert",
    "gpt2_variant_grid",
    "gpt2_accuracy_lambada",
    "bert_accuracy_sst2",
    "multiparty_scaling",
)
WAN_GROUPS = ("transformer_wan_gpt2_128",)
ALLOWED_REMOTE_SKIPS = {
    "shaft_cuda1_layernorm_micro",
    "shaft_cuda2_layernorm_micro",
}


def _timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _run(argv: list[str], *, cwd: Path = ROOT, log_path: Path | None = None) -> None:
    print("\n$ " + " ".join(argv), flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(
        argv,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        log_file = log_path.open("w", encoding="utf-8") if log_path is not None else None
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                if log_file is not None:
                    log_file.write(line)
        finally:
            if log_file is not None:
                log_file.close()
        returncode = proc.wait()
    if returncode != 0:
        raise SystemExit(returncode)


def _python_module(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def _validate_remote_results(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f"Expected benchmark result file was not written: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    bad_rows = []
    for row in payload.get("results", []):
        case_id = str(row.get("case_id", ""))
        status = str(row.get("status", ""))
        reason = row.get("reason")
        if status == "completed":
            continue
        if status == "skipped" and case_id in ALLOWED_REMOTE_SKIPS:
            continue
        bad_rows.append((case_id, status, reason))
    if bad_rows:
        message = ["Benchmark suite did not fully reproduce:"]
        for case_id, status, reason in bad_rows:
            suffix = f": {reason}" if reason else ""
            message.append(f"  - {case_id}: {status}{suffix}")
        raise SystemExit("\n".join(message))
    completed = sum(1 for row in payload.get("results", []) if row.get("status") == "completed")
    skipped = sum(1 for row in payload.get("results", []) if row.get("status") == "skipped")
    print(f"Validated {path}: {completed} completed, {skipped} documented skips.", flush=True)


def command_check(*, output_root: Path) -> None:
    log_dir = output_root / "logs"
    _run(
        [
            sys.executable,
            "-m",
            "py_compile",
            "real_mpc_code/benchmark_gpt2_e2e_subsetprods.py",
            "real_mpc_code/benchmark_bert_e2e_subsetprods.py",
            "real_mpc_code/bert_inference.py",
            "real_mpc_code/paper_bench.py",
            "research_exploration/build_current_protocol_cost_workbook.py",
            "research_exploration/current_protocol_cost_workbook_model.py",
            *[str(path) for path in sorted((ROOT / "research_exploration" / "paper_benchmarks").glob("*.py"))],
            *[str(path) for path in sorted((ROOT / "scripts").glob("*.py"))],
        ],
        log_path=log_dir / "py_compile.log",
    )
    _run(
        _python_module(
            "unittest",
            "real_mpc_code.tests.test_paper_bench",
            "real_mpc_code.tests.test_ring_plans",
            "research_exploration.paper_benchmarks.tests.test_remote_gpu_runner",
            "research_exploration.paper_benchmarks.tests.test_evaluation_suite",
        ),
        log_path=log_dir / "unit_tests.log",
    )
    _run(
        _python_module(
            "real_mpc_code.paper_bench",
            "primitive-accounting",
            "--output-workbook",
            "research_exploration/nonlinear_protocol_costs_current.xlsx",
        ),
        log_path=log_dir / "primitive_accounting.log",
    )
    _run(
        _python_module("real_mpc_code.paper_bench", "primitive-check", "--check", "workbook-alignment"),
        log_path=log_dir / "workbook_alignment.log",
    )
    _run(
        _python_module("real_mpc_code.paper_bench", "primitive-check", "--check", "bert-accounting-alignment"),
        log_path=log_dir / "bert_accounting_alignment.log",
    )


def command_probe(*, output_root: Path) -> None:
    log_dir = output_root / "logs"
    _run(
        _python_module(
            "research_exploration.paper_benchmarks.run_paper_evaluation_suite",
            "probe",
            "--groups",
            ",".join(LAN_GROUPS),
            "--profile",
            "latency_0p5ms_rate_3gbps",
        ),
        log_path=log_dir / "probe_lan_profile.log",
    )
    _run(
        _python_module(
            "research_exploration.paper_benchmarks.run_paper_evaluation_suite",
            "probe",
            "--groups",
            ",".join(WAN_GROUPS),
            "--profile",
            "latency_4ms_rate_400mbps",
        ),
        log_path=log_dir / "probe_wan_profile.log",
    )


def command_run_benchmarks(*, output_root: Path) -> None:
    log_dir = output_root / "logs"
    remote_root = output_root / "remote_gpu"
    lan_results = remote_root / "lan" / "remote_gpu_latest_results.json"
    wan_results = remote_root / "wan" / "remote_gpu_latest_results.json"
    _run(
        _python_module(
            "research_exploration.paper_benchmarks.run_paper_evaluation_suite",
            "run",
            "--groups",
            ",".join(LAN_GROUPS),
            "--profile",
            "latency_0p5ms_rate_3gbps",
            "--results-root",
            str(remote_root / "lan"),
        ),
        log_path=log_dir / "run_lan.log",
    )
    _validate_remote_results(lan_results)
    _run(
        _python_module(
            "research_exploration.paper_benchmarks.run_paper_evaluation_suite",
            "run",
            "--groups",
            ",".join(WAN_GROUPS),
            "--profile",
            "latency_4ms_rate_400mbps",
            "--results-root",
            str(remote_root / "wan"),
        ),
        log_path=log_dir / "run_wan.log",
    )
    _validate_remote_results(wan_results)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce the TAU paper artifact from README.md.")
    parser.add_argument(
        "command",
        choices=("check", "probe", "run-benchmarks", "all"),
        help="check: local validation; probe: remote readiness; run-benchmarks: full paper benchmark run; all: check, probe, and run-benchmarks.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output directory for logs and benchmark results. Defaults to reproduction_results/<UTC timestamp>.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_root = args.output_root or (DEFAULT_OUTPUT_ROOT / _timestamp())
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Writing reproduction outputs under {output_root}", flush=True)
    if args.command in {"check", "all"}:
        command_check(output_root=output_root)
    if args.command in {"probe", "all"}:
        command_probe(output_root=output_root)
    if args.command in {"run-benchmarks", "all"}:
        command_run_benchmarks(output_root=output_root)
    print(f"\nReproduction outputs: {output_root}", flush=True)


if __name__ == "__main__":
    main()
