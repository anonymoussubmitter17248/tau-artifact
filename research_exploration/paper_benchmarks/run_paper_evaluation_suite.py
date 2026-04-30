from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from .evaluation_suite_specs import DEFAULT_GROUP_IDS, EVALUATION_GROUPS
from .remote_gpu_runner import collect_all_host_facts, plan_cases, probe_summary, run_case, write_results
from .remote_gpu_specs import CASES, DEFAULT_NETWORK_PROFILE_ID, NETWORK_PROFILES


def _csv_arg(value: str | None, *, default: tuple[str, ...]) -> list[str]:
    if value is None or value.strip() == "":
        return list(default)
    return [item.strip() for item in value.split(",") if item.strip()]


def _validate_groups(group_ids: list[str]) -> None:
    unknown = sorted(set(group_ids) - set(EVALUATION_GROUPS))
    if unknown:
        raise SystemExit(f"Unknown evaluation groups: {', '.join(unknown)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper-facing evaluation suite for TAU, SIGMA, and SHAFT.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="List evaluation groups and their current status.")

    probe = subparsers.add_parser("probe", help="Probe the selected evaluation groups without running the full benchmarks.")
    probe.add_argument("--groups", default=None, help="Comma-separated group ids. Defaults to all groups.")
    probe.add_argument("--profile", default=DEFAULT_NETWORK_PROFILE_ID, help="Remote network profile id.")

    run = subparsers.add_parser("run", help="Run the selected evaluation groups.")
    run.add_argument("--groups", default=None, help="Comma-separated group ids. Defaults to all runnable groups.")
    run.add_argument("--profile", default=DEFAULT_NETWORK_PROFILE_ID, help="Remote network profile id.")
    run.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Directory for remote result JSON and fetched logs. Defaults to the remote GPU suite results directory.",
    )
    return parser


def command_list() -> None:
    payload = {
        group_id: {
            "display_name": spec.display_name,
            "description": spec.description,
            "status": spec.status,
            "remote_case_ids": list(spec.remote_case_ids),
            "local_commands": [command.id for command in spec.local_commands],
            "notes": list(spec.notes),
        }
        for group_id, spec in EVALUATION_GROUPS.items()
    }
    print(json.dumps(payload, indent=2))


def _probe_local_commands(group_ids: list[str]) -> dict[str, object]:
    groups_payload: dict[str, object] = {}
    for group_id in group_ids:
        spec = EVALUATION_GROUPS[group_id]
        command_payload = []
        for command in spec.local_commands:
            missing = [str(path) for path in command.required_paths if not path.exists()]
            command_payload.append(
                {
                    "id": command.id,
                    "cwd": str(command.cwd),
                    "argv": list(command.argv),
                    "status": "ready" if not missing else "blocked",
                    "missing_paths": missing,
                }
            )
        groups_payload[group_id] = command_payload
    return groups_payload


def command_probe(*, group_ids: list[str], profile_id: str) -> None:
    remote_case_ids = sorted({case_id for group_id in group_ids for case_id in EVALUATION_GROUPS[group_id].remote_case_ids})
    facts = collect_all_host_facts() if remote_case_ids else {}
    remote_payload = probe_summary(case_ids=remote_case_ids, network_profile_id=profile_id, facts=facts) if remote_case_ids else {}
    local_payload = _probe_local_commands(group_ids)
    payload = {
        "network_profile_id": profile_id,
        "groups": {
            group_id: {
                "display_name": EVALUATION_GROUPS[group_id].display_name,
                "status": EVALUATION_GROUPS[group_id].status,
                "notes": list(EVALUATION_GROUPS[group_id].notes),
            }
            for group_id in group_ids
        },
        "remote": remote_payload,
        "local": local_payload,
    }
    print(json.dumps(payload, indent=2))


def _run_failure_lines(
    *,
    remote_results: list[object],
    local_results: list[dict[str, object]],
    skipped_groups: list[dict[str, str]],
) -> list[str]:
    lines: list[str] = []
    for result in remote_results:
        case_id = str(getattr(result, "case_id"))
        status = str(getattr(result, "status"))
        reason = getattr(result, "reason")
        if status == "completed":
            continue
        if status == "skipped" and CASES[case_id].skip_reason is not None:
            continue
        suffix = f": {reason}" if reason else ""
        lines.append(f"remote {case_id}: {status}{suffix}")
    for result in local_results:
        returncode = int(result.get("returncode", 0))
        if returncode == 0:
            continue
        lines.append(f"local {result.get('id')}: return code {returncode}")
    for group in skipped_groups:
        lines.append(f"group {group.get('group_id')}: {group.get('reason')}")
    return lines


def command_run(*, group_ids: list[str], profile_id: str, results_root: Path | None) -> None:
    remote_case_ids = []
    local_commands = []
    skipped_groups = []
    for group_id in group_ids:
        spec = EVALUATION_GROUPS[group_id]
        if spec.status == "planned":
            skipped_groups.append({"group_id": group_id, "reason": "planned"})
            continue
        remote_case_ids.extend(spec.remote_case_ids)
        local_commands.extend(spec.local_commands)
    unique_remote_case_ids = []
    seen = set()
    for case_id in remote_case_ids:
        if case_id not in seen:
            unique_remote_case_ids.append(case_id)
            seen.add(case_id)
    facts = collect_all_host_facts() if unique_remote_case_ids else {}
    planned = plan_cases(case_ids=unique_remote_case_ids, network_profile_id=profile_id, facts=facts) if unique_remote_case_ids else []
    root = results_root or (Path(__file__).resolve().parent / "results" / "remote_gpu")
    remote_results = [run_case(item, network_profile_id=profile_id, facts=facts, results_root=root) for item in planned]
    output_path = write_results(remote_results, results_root=root) if remote_results else None

    local_results = []
    for command in local_commands:
        proc = subprocess.run(list(command.argv), cwd=str(command.cwd), text=True, capture_output=True, check=False)
        local_results.append(
            {
                "id": command.id,
                "cwd": str(command.cwd),
                "argv": list(command.argv),
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        )

    payload = {
        "network_profile_id": profile_id,
        "remote_results_path": str(output_path) if output_path is not None else None,
        "remote_results": [result.to_dict() for result in remote_results],
        "local_results": local_results,
        "skipped_groups": skipped_groups,
    }
    print(json.dumps(payload, indent=2))
    failure_lines = _run_failure_lines(
        remote_results=remote_results,
        local_results=local_results,
        skipped_groups=skipped_groups,
    )
    if failure_lines:
        raise SystemExit("Benchmark suite did not fully reproduce:\n  - " + "\n  - ".join(failure_lines))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "list":
        command_list()
        return

    group_ids = _csv_arg(getattr(args, "groups", None), default=DEFAULT_GROUP_IDS)
    _validate_groups(group_ids)
    if getattr(args, "profile", DEFAULT_NETWORK_PROFILE_ID) not in NETWORK_PROFILES:
        raise SystemExit(f"Unknown network profile: {args.profile}")

    if args.command == "probe":
        command_probe(group_ids=group_ids, profile_id=args.profile)
        return
    if args.command == "run":
        command_run(group_ids=group_ids, profile_id=args.profile, results_root=args.results_root)
        return
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
