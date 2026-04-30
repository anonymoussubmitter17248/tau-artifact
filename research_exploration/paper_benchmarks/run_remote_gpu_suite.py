from __future__ import annotations

import argparse
import json
from pathlib import Path

from .remote_gpu_runner import collect_all_host_facts, plan_cases, probe_summary, run_case, select_case_ids, write_results
from .remote_gpu_specs import (
    CASES,
    DEFAULT_DEPLOYMENT_IDS,
    DEFAULT_NETWORK_PROFILE_ID,
    DEFAULT_SYSTEM_IDS,
    DEFAULT_WORKLOAD_IDS,
    DEPLOYMENTS,
    NETWORK_PROFILES,
    SYSTEMS,
    WORKLOADS,
)


def _csv_arg(value: str | None, *, default: tuple[str, ...]) -> list[str]:
    if value is None or value.strip() == "":
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


def _validate_ids(values: list[str], allowed: set[str], label: str) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise SystemExit(f"Unknown {label}: {', '.join(unknown)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Remote GPU benchmark suite for TAU, SIGMA, and SHAFT.")
    parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Directory for JSON results and fetched logs. Defaults to `$PPML_REMOTE_GPU_RESULTS_ROOT` or `results/remote_gpu` under this suite.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="List systems, workloads, deployments, and network profiles.")

    probe = subparsers.add_parser("probe", help="Probe remote hosts and show which cases are runnable.")
    probe.add_argument("--systems", default=None, help="Comma-separated system ids. Defaults to all configured systems.")
    probe.add_argument("--workloads", default=None, help="Comma-separated workload ids. Defaults to all.")
    probe.add_argument("--deployments", default=None, help="Comma-separated deployment ids. Defaults to all.")
    probe.add_argument("--case-ids", default=None, help="Comma-separated benchmark case ids. Overrides systems/workloads/deployments.")
    probe.add_argument("--profile", default=DEFAULT_NETWORK_PROFILE_ID, help="Network profile id.")

    run = subparsers.add_parser("run", help="Execute the selected remote benchmark cases.")
    run.add_argument("--systems", default=None, help="Comma-separated system ids. Defaults to all configured systems.")
    run.add_argument("--workloads", default=None, help="Comma-separated workload ids. Defaults to all.")
    run.add_argument("--deployments", default=None, help="Comma-separated deployment ids. Defaults to all.")
    run.add_argument("--case-ids", default=None, help="Comma-separated benchmark case ids. Overrides systems/workloads/deployments.")
    run.add_argument("--profile", default=DEFAULT_NETWORK_PROFILE_ID, help="Network profile id.")

    return parser


def command_list() -> None:
    payload = {
        "systems": {
            system_id: {
                "display_name": spec.display_name,
                "repo_url": spec.repo_url,
            }
            for system_id, spec in SYSTEMS.items()
        },
        "workloads": {
            workload_id: {
                "display_name": spec.display_name,
                "description": spec.description,
            }
            for workload_id, spec in WORKLOADS.items()
        },
        "deployments": {
            deployment_id: {
                "display_name": spec.display_name,
                "hosts": list(spec.host_ids),
                "description": spec.description,
            }
            for deployment_id, spec in DEPLOYMENTS.items()
        },
        "network_profiles": {
            profile_id: {
                "display_name": spec.display_name,
                "description": spec.description,
            }
            for profile_id, spec in NETWORK_PROFILES.items()
        },
        "cases": {
            case_id: {
                "system_id": spec.system_id,
                "workload_id": spec.workload_id,
                "deployment_id": spec.deployment_id,
                "display_name": spec.display_name,
            }
            for case_id, spec in CASES.items()
        },
    }
    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    results_root = args.results_root

    if args.command == "list":
        command_list()
        return

    explicit_case_ids = _csv_arg(getattr(args, "case_ids", None), default=())
    if explicit_case_ids:
        _validate_ids(explicit_case_ids, set(CASES), "case ids")
        case_ids = explicit_case_ids
    else:
        system_ids = _csv_arg(args.systems, default=DEFAULT_SYSTEM_IDS)
        workload_ids = _csv_arg(args.workloads, default=DEFAULT_WORKLOAD_IDS)
        deployment_ids = _csv_arg(args.deployments, default=DEFAULT_DEPLOYMENT_IDS)
        _validate_ids(system_ids, set(SYSTEMS), "system ids")
        _validate_ids(workload_ids, set(WORKLOADS), "workload ids")
        _validate_ids(deployment_ids, set(DEPLOYMENTS), "deployment ids")
        case_ids = select_case_ids(system_ids=system_ids, workload_ids=workload_ids, deployment_ids=deployment_ids)
    if args.profile not in NETWORK_PROFILES:
        raise SystemExit(f"Unknown network profile: {args.profile}")
    facts = collect_all_host_facts()

    if args.command == "probe":
        print(json.dumps(probe_summary(case_ids=case_ids, network_profile_id=args.profile, facts=facts), indent=2))
        return

    if args.command == "run":
        planned = plan_cases(case_ids=case_ids, network_profile_id=args.profile, facts=facts)
        root = results_root or Path(__file__).resolve().parent / "results" / "remote_gpu"
        results = [run_case(item, network_profile_id=args.profile, facts=facts, results_root=root) for item in planned]
        output_path = write_results(results, results_root=root)
        print(json.dumps({"results_path": str(output_path), "results": [result.to_dict() for result in results]}, indent=2))
        return

    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
