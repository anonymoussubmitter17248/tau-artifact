from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .remote_gpu_specs import (
    CASES,
    DEFAULT_NETWORK_PROFILE_ID,
    DEPLOYMENTS,
    NETWORK_PROFILES,
    REMOTE_HOSTS,
    SYSTEMS,
    WORKLOADS,
    BenchmarkCaseSpec,
    CollectedFileSpec,
    HostCommandSpec,
    HostPathRequirement,
    NetworkProfile,
    RemoteExecutionSpec,
    RemoteHostSpec,
)


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
DEFAULT_RESULTS_ROOT = Path(os.environ.get("PPML_REMOTE_GPU_RESULTS_ROOT", str(ROOT / "results" / "remote_gpu")))
GPU_WAIT_ENABLED = os.environ.get("PPML_REMOTE_WAIT_FOR_GPU", "1").strip().lower() not in {"0", "false", "no"}
GPU_WAIT_POLL_S = float(os.environ.get("PPML_REMOTE_WAIT_FOR_GPU_POLL_S", "30"))
GPU_WAIT_TIMEOUT_S = int(os.environ.get("PPML_REMOTE_WAIT_FOR_GPU_TIMEOUT_S", str(12 * 3600)))
SYNCED_SYSTEM_ROOTS: set[tuple[str, str, str]] = set()

SYNC_PATHS_BY_SYSTEM: dict[str, tuple[Path, ...]] = {
    "tau": (
        REPO_ROOT / "real_mpc_code" / "benchmark_bert_e2e_subsetprods.py",
        REPO_ROOT / "real_mpc_code" / "benchmark_gpt2_e2e_subsetprods.py",
        REPO_ROOT / "real_mpc_code" / "bert_inference.py",
        REPO_ROOT / "real_mpc_code" / "bit_packing.py",
        REPO_ROOT / "real_mpc_code" / "crypten_compat.py",
        REPO_ROOT / "real_mpc_code" / "distributed_bench.py",
        REPO_ROOT / "real_mpc_code" / "gpt2_inference.py",
        REPO_ROOT / "real_mpc_code" / "layernorm_structured.py",
        REPO_ROOT / "real_mpc_code" / "multiparty_gpt2_scaling.py",
        REPO_ROOT / "real_mpc_code" / "offline_dealer.py",
        REPO_ROOT / "real_mpc_code" / "paper_bench.py",
        REPO_ROOT / "real_mpc_code" / "paper_registry.py",
        REPO_ROOT / "real_mpc_code" / "precision_configs.py",
        REPO_ROOT / "real_mpc_code" / "protocols.py",
        REPO_ROOT / "real_mpc_code" / "radix_softmax.py",
        REPO_ROOT / "real_mpc_code" / "reference.py",
        REPO_ROOT / "real_mpc_code" / "ring_plans.py",
        REPO_ROOT / "real_mpc_code" / "runtime.py",
        REPO_ROOT / "real_mpc_code" / "subsetprods_preproc.py",
        REPO_ROOT / "real_mpc_code" / "task_accuracy.py",
        REPO_ROOT / "scripts" / "prepare_gpt2_model.py",
        REPO_ROOT / "research_exploration" / "selected_layernorm_rsqrt_targets.json",
        REPO_ROOT / "research_exploration" / "selected_quantized_quadratic_gelu_targets.json",
        REPO_ROOT / "research_exploration" / "selected_quantized_quadratic_gelu_targets_layered_gpt2.json",
    ),
}


@dataclass(frozen=True)
class RemoteHostFacts:
    host_id: str
    ssh_target: str
    hostname: str
    ip: str
    default_interface: str
    has_gpu: bool
    has_tc: bool
    has_sudo: bool


@dataclass(frozen=True)
class PlannedRemoteCase:
    case_id: str
    status: str
    reason: str | None
    case: BenchmarkCaseSpec


@dataclass
class RemoteBenchmarkResult:
    case_id: str
    system_id: str
    workload_id: str
    deployment_id: str
    network_profile_id: str
    status: str
    reason: str | None
    started_at: str
    finished_at: str
    duration_s: float
    command: dict[str, Any]
    metrics: dict[str, Any]
    logs: dict[str, str]
    hosts: dict[str, Any]
    repo_url: str
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _timestamp() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _parse_rate_gbps(rate: str) -> float:
    value = str(rate).strip().lower()
    if value.endswith("gbit"):
        return float(value[:-4]) / 8.0
    if value.endswith("mbit"):
        return float(value[:-4]) / 8000.0
    raise ValueError(f"Unsupported bandwidth format: {rate!r}")


def _parse_delay_seconds(delay: str) -> float:
    value = str(delay).strip().lower()
    if value.endswith("ms"):
        return float(value[:-2]) / 1000.0
    if value.endswith("s"):
        return float(value[:-1])
    raise ValueError(f"Unsupported delay format: {delay!r}")


def compute_shaft_formula_candidates(
    *,
    comp_time_s: float,
    comm_gb: float,
    rounds: int,
    profile: NetworkProfile,
) -> dict[str, dict[str, float]]:
    """Return both plausible SHAFT communication models without picking one.

    The public artifact prints `comp time`, `comm byte`, and `round`. The exact
    communication convention behind `comm byte` needs to be validated against the
    measured secure runtime before changing any headline timing formula. This
    helper keeps both candidate models available for analysis:

    - `per_party_bytes`: `comp + comm / bw + rounds * latency`
    - `doubled_bytes`: `comp + 2 * comm / bw + rounds * latency`
    """

    bandwidth_gb_per_s = _parse_rate_gbps(profile.rate or "")
    latency_s = _parse_delay_seconds(profile.delay or "")
    comp_time_s = float(comp_time_s)
    comm_gb = float(comm_gb)
    rounds = int(rounds)
    candidates: dict[str, dict[str, float]] = {}
    for name, multiplier in (("per_party_bytes", 1.0), ("doubled_bytes", 2.0)):
        network_time_s = (multiplier * comm_gb / bandwidth_gb_per_s) + (rounds * latency_s)
        candidates[name] = {
            "comm_multiplier": float(multiplier),
            "bandwidth_gb_per_s": float(bandwidth_gb_per_s),
            "latency_s": float(latency_s),
            "network_time_s": float(network_time_s),
            "total_time_s": float(comp_time_s + network_time_s),
        }
    return candidates


def _inject_shaft_formula_metrics(metrics: dict[str, Any], profile: NetworkProfile) -> None:
    comp_time = metrics.get("reported_comp_time_s")
    comm_gb = metrics.get("reported_comm_gb")
    rounds = metrics.get("reported_rounds")
    if comp_time is None or comm_gb is None or rounds is None:
        return
    candidates = compute_shaft_formula_candidates(
        comp_time_s=float(comp_time),
        comm_gb=float(comm_gb),
        rounds=int(rounds),
        profile=profile,
    )
    formula_variant = "per_party_bytes"
    selected = candidates[formula_variant]
    network_time_s = float(selected["network_time_s"])
    metrics["shaft_formula_variant"] = formula_variant
    metrics["shaft_formula_candidates"] = candidates
    metrics["estimated_network_time_s"] = network_time_s
    metrics["estimated_total_time_s"] = float(selected["total_time_s"])


def _case_dir(results_root: Path, *, case_id: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    case_dir = results_root / stamp / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    return case_dir


def _ssh_command(host: RemoteHostSpec, remote_command: str) -> list[str]:
    return [
        "ssh",
        "-C",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=8",
        "-o",
        "TCPKeepAlive=yes",
        host.ssh_target,
        f"bash -lc {shlex.quote(remote_command)}",
    ]


def _run_ssh(host: RemoteHostSpec, remote_command: str, *, timeout_s: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _ssh_command(host, remote_command),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_s,
        check=False,
    )


def _scp_to(host: RemoteHostSpec, local_path: Path, remote_path: str, *, timeout_s: int = 300) -> None:
    proc = subprocess.run(
        ["scp", "-q", str(local_path), f"{host.ssh_target}:{remote_path}"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to copy {local_path} to {host.id}:{remote_path}: {proc.stdout.strip()}"
        )


def _wait_for_idle_gpu(host: RemoteHostSpec) -> None:
    if not GPU_WAIT_ENABLED:
        return
    command = """
if ! command -v nvidia-smi >/dev/null 2>&1; then
  exit 0
fi
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits || true
"""
    deadline = time.monotonic() + float(GPU_WAIT_TIMEOUT_S)
    while True:
        proc = _run_ssh(host, command, timeout_s=120)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to query GPU occupancy on {host.id}: {proc.stdout.strip()}")
        active_rows = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not active_rows:
            return
        if time.monotonic() > deadline:
            joined = "; ".join(active_rows)
            raise TimeoutError(f"Timed out while waiting for an idle GPU on {host.id}. Active rows: {joined}")
        print(f"[remote-gpu] waiting for {host.id} to become idle: {'; '.join(active_rows)}", flush=True)
        time.sleep(float(GPU_WAIT_POLL_S))


def _spawn_ssh(host: RemoteHostSpec, remote_command: str, *, log_path: Path) -> tuple[subprocess.Popen[str], Any]:
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        _ssh_command(host, remote_command),
        text=True,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    return proc, log_file


def _load_log(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _bool_string(value: str) -> bool:
    return value.strip() == "1"


def collect_host_facts(host_id: str) -> RemoteHostFacts:
    host = REMOTE_HOSTS[host_id]
    probe = """
set -euo pipefail
iface="$(ip route show default | awk '/default/ {print $5; exit}')"
ip_addr=""
if [ -n "$iface" ]; then
  ip_addr="$(ip -o -4 addr show dev "$iface" | awk '{split($4, a, "/"); print a[1]; exit}')"
fi
echo "hostname=$(hostname)"
echo "has_gpu=$(command -v nvidia-smi >/dev/null 2>&1 && echo 1 || echo 0)"
echo "has_tc=$(command -v tc >/dev/null 2>&1 && echo 1 || echo 0)"
echo "has_sudo=$(sudo -n true >/dev/null 2>&1 && echo 1 || echo 0)"
echo "default_interface=${iface:-}"
echo "ip=${ip_addr:-}"
"""
    proc = _run_ssh(host, probe)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to collect host facts from {host.ssh_target}: {proc.stdout.strip()}")
    values: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return RemoteHostFacts(
        host_id=host_id,
        ssh_target=host.ssh_target,
        hostname=values.get("hostname", ""),
        ip=values.get("ip", ""),
        default_interface=values.get("default_interface", ""),
        has_gpu=_bool_string(values.get("has_gpu", "0")),
        has_tc=_bool_string(values.get("has_tc", "0")),
        has_sudo=_bool_string(values.get("has_sudo", "0")),
    )


def collect_all_host_facts() -> dict[str, RemoteHostFacts]:
    return {host_id: collect_host_facts(host_id) for host_id in REMOTE_HOSTS}


def _role_to_host_ids(case: BenchmarkCaseSpec) -> dict[str, str]:
    deployment = DEPLOYMENTS[case.deployment_id]
    mapping = {"primary": deployment.host_ids[0]}
    if len(deployment.host_ids) > 1:
        mapping["secondary"] = deployment.host_ids[1]
    return mapping


def _host_for_role(case: BenchmarkCaseSpec, role: str) -> RemoteHostSpec:
    return REMOTE_HOSTS[_role_to_host_ids(case)[role]]


def _facts_for_role(case: BenchmarkCaseSpec, facts: dict[str, RemoteHostFacts], role: str) -> RemoteHostFacts:
    return facts[_role_to_host_ids(case)[role]]


def _render(template: str, *, case: BenchmarkCaseSpec, facts: dict[str, RemoteHostFacts]) -> str:
    role_ids = _role_to_host_ids(case)
    primary = facts[role_ids["primary"]]
    secondary = facts[role_ids["secondary"]] if "secondary" in role_ids else None
    return template.format(
        primary_host=role_ids["primary"],
        secondary_host=role_ids.get("secondary", ""),
        primary_ip=primary.ip,
        secondary_ip=secondary.ip if secondary is not None else "",
    )


def _path_test_expression(requirement: HostPathRequirement) -> str:
    flag = {
        "exists": "e",
        "dir": "d",
        "file": "f",
        "executable": "x",
    }[requirement.kind]
    return f"test -{flag} {shlex.quote(requirement.path)}"


def _check_requirement(case: BenchmarkCaseSpec, requirement: HostPathRequirement) -> tuple[bool, str]:
    host = _host_for_role(case, requirement.host_role)
    proc = _run_ssh(host, _path_test_expression(requirement), timeout_s=60)
    ok = proc.returncode == 0
    return ok, host.id


def select_case_ids(
    *,
    system_ids: list[str],
    workload_ids: list[str],
    deployment_ids: list[str] | None = None,
) -> list[str]:
    selected: list[str] = []
    deployment_set = set(deployment_ids) if deployment_ids is not None else None
    for case_id, case in CASES.items():
        if case.system_id not in system_ids:
            continue
        if case.workload_id not in workload_ids:
            continue
        if deployment_set is not None and case.deployment_id not in deployment_set:
            continue
        selected.append(case_id)
    return selected


def plan_cases(
    *,
    case_ids: list[str],
    network_profile_id: str,
    facts: dict[str, RemoteHostFacts],
) -> list[PlannedRemoteCase]:
    profile = NETWORK_PROFILES[network_profile_id]
    planned: list[PlannedRemoteCase] = []
    for case_id in case_ids:
        case = CASES[case_id]
        if case.skip_reason is not None:
            planned.append(PlannedRemoteCase(case_id=case_id, status="skipped", reason=case.skip_reason, case=case))
            continue
        if case.execution is None:
            planned.append(
                PlannedRemoteCase(
                    case_id=case_id,
                    status="skipped",
                    reason="Skipped: no execution plan is defined for this benchmark case.",
                    case=case,
                )
            )
            continue

        role_ids = _role_to_host_ids(case)
        host_facts = [facts[host_id] for host_id in role_ids.values()]
        missing_gpu = [host.host_id for host in host_facts if not host.has_gpu]
        if missing_gpu:
            planned.append(
                PlannedRemoteCase(
                    case_id=case_id,
                    status="skipped",
                    reason=f"Skipped: GPU support is missing on {', '.join(missing_gpu)}.",
                    case=case,
                )
            )
            continue

        if profile.id != "none" and case.execution.network_scope != "none":
            blocked_hosts = [host.host_id for host in host_facts if not host.has_tc or not host.has_sudo]
            if blocked_hosts:
                planned.append(
                    PlannedRemoteCase(
                        case_id=case_id,
                        status="skipped",
                        reason=f"Skipped: applying tc requires both `tc` and passwordless sudo on {', '.join(blocked_hosts)}.",
                        case=case,
                    )
                )
                continue
            if case.execution.network_scope == "default_route":
                bad_route_hosts = [host.host_id for host in host_facts if not host.default_interface or not host.ip]
                if bad_route_hosts:
                    planned.append(
                        PlannedRemoteCase(
                            case_id=case_id,
                            status="skipped",
                            reason=f"Skipped: the primary network interface or IP could not be determined on {', '.join(bad_route_hosts)}.",
                            case=case,
                        )
                    )
                    continue

        missing_paths: list[str] = []
        for requirement in case.execution.required_paths:
            ok, host_id = _check_requirement(case, requirement)
            if not ok:
                missing_paths.append(f"{host_id}:{requirement.path}")
        if missing_paths:
            planned.append(
                PlannedRemoteCase(
                    case_id=case_id,
                    status="skipped",
                    reason="Skipped: required paths are missing: " + ", ".join(missing_paths),
                    case=case,
                )
            )
            continue

        planned.append(PlannedRemoteCase(case_id=case_id, status="pending", reason=None, case=case))
    return planned


def _interface_for_scope(scope: str, facts: RemoteHostFacts) -> str:
    if scope == "loopback":
        return "lo"
    if scope == "default_route":
        return facts.default_interface
    return ""


def _apply_network_profile(host: RemoteHostSpec, facts: RemoteHostFacts, profile: NetworkProfile, scope: str) -> None:
    if profile.id == "none" or scope == "none":
        return
    if profile.delay is None or profile.rate is None:
        raise ValueError(f"Profile `{profile.id}` is missing delay or rate.")
    interface = _interface_for_scope(scope, facts)
    if not interface:
        raise ValueError(f"No interface is available for host `{host.id}` and scope `{scope}`.")
    command = (
        f"sudo -n tc qdisc replace dev {shlex.quote(interface)} root handle 1: "
        f"netem delay {shlex.quote(profile.delay)} rate {shlex.quote(profile.rate)}"
    )
    proc = _run_ssh(host, command, timeout_s=120)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to apply tc on {host.id}: {proc.stdout.strip()}")


def _clear_network_profile(host: RemoteHostSpec, facts: RemoteHostFacts, scope: str) -> None:
    if scope == "none":
        return
    interface = _interface_for_scope(scope, facts)
    if not interface:
        return
    command = f"sudo -n tc qdisc del dev {shlex.quote(interface)} root"
    _run_ssh(host, command, timeout_s=120)


def _compose_remote_command(cwd: str, command: str) -> str:
    return f"set -euo pipefail && cd {shlex.quote(cwd)} && {command}"


def _run_host_command(host: RemoteHostSpec, remote_command: str, *, log_path: Path, timeout_s: int) -> int:
    started = time.monotonic()
    proc, log_file = _spawn_ssh(host, remote_command, log_path=log_path)
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                return rc
            if time.monotonic() - started > timeout_s:
                proc.kill()
                proc.wait()
                raise TimeoutError(f"Timed out while waiting for command on {host.id}.")
            time.sleep(0.2)
    finally:
        log_file.close()


def _run_two_host_pair(
    case: BenchmarkCaseSpec,
    execution: RemoteExecutionSpec,
    *,
    facts: dict[str, RemoteHostFacts],
    case_dir: Path,
) -> tuple[int, int, dict[str, str]]:
    primary_host = _host_for_role(case, "primary")
    secondary_host = _host_for_role(case, "secondary")
    primary_cmd = _compose_remote_command(execution.cwd, _render(execution.primary_command or "", case=case, facts=facts))
    secondary_cmd = _compose_remote_command(execution.cwd, _render(execution.secondary_command or "", case=case, facts=facts))
    primary_log = case_dir / f"{primary_host.id}.stdout.log"
    secondary_log = case_dir / f"{secondary_host.id}.stdout.log"
    primary_proc, primary_log_file = _spawn_ssh(primary_host, primary_cmd, log_path=primary_log)
    secondary_proc: subprocess.Popen[str] | None = None
    secondary_log_file: Any = None
    deadline = time.monotonic() + execution.timeout_s
    try:
        time.sleep(execution.start_delay_s)
        secondary_proc, secondary_log_file = _spawn_ssh(secondary_host, secondary_cmd, log_path=secondary_log)
        while True:
            primary_rc = primary_proc.poll()
            secondary_rc = secondary_proc.poll()
            if primary_rc is not None and secondary_rc is not None:
                return primary_rc, secondary_rc, {
                    primary_host.id: str(primary_log),
                    secondary_host.id: str(secondary_log),
                }
            # Fail fast when one side exits unsuccessfully and the peer is still blocked.
            if primary_rc is not None and primary_rc != 0 and secondary_rc is None:
                secondary_proc.kill()
                secondary_proc.wait()
                return primary_rc, secondary_proc.returncode, {
                    primary_host.id: str(primary_log),
                    secondary_host.id: str(secondary_log),
                }
            if secondary_rc is not None and secondary_rc != 0 and primary_rc is None:
                primary_proc.kill()
                primary_proc.wait()
                return primary_proc.returncode, secondary_rc, {
                    primary_host.id: str(primary_log),
                    secondary_host.id: str(secondary_log),
                }
            if time.monotonic() > deadline:
                primary_proc.kill()
                secondary_proc.kill()
                primary_proc.wait()
                secondary_proc.wait()
                raise TimeoutError("Timed out while waiting for paired remote commands.")
            time.sleep(0.2)
    finally:
        primary_log_file.close()
        if secondary_log_file is not None:
            secondary_log_file.close()


def _run_single_host_case(
    case: BenchmarkCaseSpec,
    execution: RemoteExecutionSpec,
    *,
    facts: dict[str, RemoteHostFacts],
    case_dir: Path,
) -> tuple[int, dict[str, str]]:
    primary_host = _host_for_role(case, "primary")
    command = _compose_remote_command(execution.cwd, _render(execution.command or "", case=case, facts=facts))
    log_path = case_dir / f"{primary_host.id}.stdout.log"
    rc = _run_host_command(primary_host, command, log_path=log_path, timeout_s=execution.timeout_s)
    return rc, {primary_host.id: str(log_path)}


def _run_pre_commands(
    case: BenchmarkCaseSpec,
    commands: tuple[HostCommandSpec, ...],
    *,
    facts: dict[str, RemoteHostFacts],
) -> None:
    for item in commands:
        host = _host_for_role(case, item.host_role)
        proc = _run_ssh(
            host,
            _compose_remote_command(case.execution.cwd, _render(item.command, case=case, facts=facts)),
            timeout_s=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Pre-run command failed on {host.id}: {proc.stdout.strip()}")


def _collect_file(
    case: BenchmarkCaseSpec,
    collected: CollectedFileSpec,
    *,
    case_dir: Path,
) -> tuple[str, str] | None:
    host = _host_for_role(case, collected.host_role)
    remote_path = collected.remote_path
    proc = _run_ssh(host, f"cat {shlex.quote(remote_path)}", timeout_s=120)
    if proc.returncode != 0:
        return None
    local_name = f"{host.id}.{collected.label}"
    local_path = case_dir / local_name
    local_path.write_text(proc.stdout, encoding="utf-8")
    return f"{host.id}:{collected.label}", str(local_path)


def _sync_system_sources(case: BenchmarkCaseSpec) -> None:
    if case.execution is None:
        return
    sync_paths = SYNC_PATHS_BY_SYSTEM.get(case.system_id)
    if not sync_paths:
        return
    remote_root = str(case.execution.cwd)
    deployment = DEPLOYMENTS[case.deployment_id]
    for host_id in deployment.host_ids:
        sync_key = (case.system_id, host_id, remote_root)
        if sync_key in SYNCED_SYSTEM_ROOTS:
            continue
        host = REMOTE_HOSTS[host_id]
        for local_path in sync_paths:
            rel = local_path.relative_to(REPO_ROOT)
            remote_path = f"{remote_root}/{rel.as_posix()}"
            remote_dir = str(Path(remote_path).parent)
            mkdir = _run_ssh(host, f"mkdir -p {shlex.quote(remote_dir)}", timeout_s=120)
            if mkdir.returncode != 0:
                raise RuntimeError(f"Failed to create remote directory on {host.id}: {mkdir.stdout.strip()}")
            _scp_to(host, local_path, remote_path, timeout_s=300)
        SYNCED_SYSTEM_ROOTS.add(sync_key)


def _preflight_connectivity(
    case: BenchmarkCaseSpec,
    execution: RemoteExecutionSpec,
    *,
    facts: dict[str, RemoteHostFacts],
    case_dir: Path,
) -> str | None:
    if execution.connectivity_port is None or execution.mode != "two_host_pair":
        return None

    primary_host = _host_for_role(case, "primary")
    secondary_host = _host_for_role(case, "secondary")
    primary_ip = facts[_role_to_host_ids(case)["primary"]].ip
    port = execution.connectivity_port
    listener_log = case_dir / f"{primary_host.id}.connectivity_probe.log"
    listener_cmd = f"""
python3 - <<'PY'
import socket
server = socket.socket()
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", {port}))
server.listen(1)
conn, _ = server.accept()
conn.close()
server.close()
PY
"""
    listener_proc, listener_log_file = _spawn_ssh(
        primary_host,
        f"set -euo pipefail && {listener_cmd.strip()}",
        log_path=listener_log,
    )
    try:
        time.sleep(1.0)
        connect_cmd = f"""
python3 - <<'PY'
import socket
import sys
s = socket.socket()
s.settimeout(3.0)
try:
    s.connect(({primary_ip!r}, {port}))
except OSError as exc:
    print(exc)
    raise SystemExit(1)
else:
    s.close()
PY
"""
        probe = _run_ssh(secondary_host, f"set -euo pipefail && {connect_cmd.strip()}", timeout_s=10)
        if probe.returncode == 0:
            listener_proc.wait(timeout=5)
            return None
        return (
            f"Skipped: direct connectivity from {secondary_host.id} to "
            f"{primary_host.id}:{port} is blocked. Output: {probe.stdout.strip()}"
        )
    finally:
        if listener_proc.poll() is None:
            listener_proc.kill()
            listener_proc.wait()
        listener_log_file.close()


def _parse_key_value_block(text: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    line_patterns = (
        (r"^([A-Za-z ]+)=([0-9]+)\s+us$", "us"),
        (r"^([A-Za-z ]+)=([0-9]+)\s+B\s+\(([0-9.]+)\s+GB\)$", "bytes"),
        (r"^([A-Za-z ]+)=([0-9]+)$", "raw_int"),
    )
    for line in text.splitlines():
        stripped = line.strip()
        for pattern, kind in line_patterns:
            match = re.match(pattern, stripped)
            if match is None:
                continue
            key = match.group(1).strip().lower().replace(" ", "_")
            if kind == "us":
                metrics[f"{key}_us"] = int(match.group(2))
            elif kind == "bytes":
                metrics[f"{key}_bytes"] = int(match.group(2))
                metrics[f"{key}_gb"] = float(match.group(3))
            else:
                metrics[key] = int(match.group(2))
            break
    return metrics


def _summarize_failure(output_by_host: dict[str, str]) -> str | None:
    patterns = (
        r"CUDA error[^\n]*",
        r"torch\.cuda\.OutOfMemoryError:\s*(.+)",
        r"RuntimeError:\s*(.+)",
        r"AssertionError:\s*(.+)",
    )
    for text in output_by_host.values():
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(0).strip()
    return None


def _parse_sigma_text_rows(output_by_host: dict[str, str], patterns: dict[str, str]) -> dict[str, Any]:
    per_host: dict[str, Any] = {}
    for host_id, text in output_by_host.items():
        host_metrics: dict[str, Any] = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, text)
            if match:
                host_metrics[key] = int(match.group(1))
        if host_metrics:
            per_host[host_id] = host_metrics
    metrics: dict[str, Any] = {"per_host": per_host}
    time_candidates = [value["time_us"] for value in per_host.values() if "time_us" in value]
    if time_candidates:
        metrics["max_time_us"] = max(time_candidates)
        metrics["max_time_s"] = max(time_candidates) / 1_000_000.0
    return metrics


def parse_sigma_softmax(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del collected_files
    return _parse_sigma_text_rows(
        stdout_by_host,
        {
            "time_us": r"Time taken=([0-9]+)\s+micros",
            "maxpool_time_us": r"Maxpool time=([0-9]+)\s+micros",
            "comm_bytes": r"Comm=([0-9]+)\s+B",
        },
    )


def parse_sigma_gelu(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del collected_files
    return _parse_sigma_text_rows(
        stdout_by_host,
        {
            "comm_time_us": r"Comm time=([0-9]+)\s+micros",
            "transfer_time_us": r"Transfer time=([0-9]+)\s+micros",
            "time_us": r"Gelu time=([0-9]+)\s+micros",
        },
    )


def parse_sigma_layernorm(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del collected_files
    metrics = _parse_sigma_text_rows(
        stdout_by_host,
        {
            "time_us": r"Layernorm time=([0-9]+)\s+micros",
            "comm_time_us": r"Comm time=([0-9]+)\s+micros",
            "transfer_time_us": r"Transfer time=([0-9]+)\s+micros",
        },
    )
    total_time_ms = []
    online_time_ms = []
    for host_id, text in stdout_by_host.items():
        host_metrics = metrics.setdefault("per_host", {}).setdefault(host_id, {})
        total_match = re.search(r"Total Time \(including Key Read\) = ([0-9.]+) milliseconds", text)
        if total_match:
            value = float(total_match.group(1))
            host_metrics["total_time_ms"] = value
            total_time_ms.append(value)
        online_match = re.search(r"Online Time = ([0-9.]+) milliseconds", text)
        if online_match:
            value = float(online_match.group(1))
            host_metrics["online_time_ms"] = value
            online_time_ms.append(value)
        if "Assertion `0' failed." in text:
            host_metrics["artifact_forced_abort"] = True
    if total_time_ms:
        metrics["max_total_time_ms"] = max(total_time_ms)
        metrics["max_total_time_s"] = max(total_time_ms) / 1000.0
    if online_time_ms:
        metrics["max_online_time_ms"] = max(online_time_ms)
        metrics["max_online_time_s"] = max(online_time_ms) / 1000.0
    return metrics


def parse_sigma_gpt2(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del stdout_by_host
    per_host: dict[str, Any] = {}
    for key, text in collected_files.items():
        host_id, label = key.split(":", 1)
        bucket = per_host.setdefault(host_id, {})
        label_name = label.removesuffix(".txt")
        if label_name == "gpt2":
            label_name = "online"
        bucket[label_name] = _parse_key_value_block(text)
    metrics: dict[str, Any] = {"per_host": per_host}
    total_time_candidates = []
    evaluator_times = []
    for host_data in per_host.values():
        evaluator = host_data.get("evaluator", {})
        if "total_time_us" in evaluator:
            evaluator_times.append(evaluator["total_time_us"])
        online = host_data.get("online", {})
        if "total_time_us" in online:
            total_time_candidates.append(online["total_time_us"])
        elif "total_time" in online:
            # The public GPT2 online.txt files omit the unit suffix on this field
            # even though the values are microsecond-scale counters.
            total_time_candidates.append(int(online["total_time"]))
        if "total_time_us" in evaluator:
            total_time_candidates.append(evaluator["total_time_us"])
    if total_time_candidates:
        metrics["max_total_time_us"] = max(total_time_candidates)
        metrics["max_total_time_s"] = max(total_time_candidates) / 1_000_000.0
    if evaluator_times:
        metrics["max_evaluator_total_time_us"] = max(evaluator_times)
        metrics["max_evaluator_total_time_s"] = max(evaluator_times) / 1_000_000.0
    return metrics


def parse_sigma_transformer(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    return parse_sigma_gpt2(stdout_by_host=stdout_by_host, collected_files=collected_files)


def parse_shaft_softmax(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del collected_files
    text = next(iter(stdout_by_host.values()), "")
    rows = []
    for length, time_s, bytes_mb, rounds in re.findall(
        r"l=([0-9]+)\s+time:\s+([0-9.]+)s,\s+bytes:\s+([0-9.]+)\s+MB,\s+rounds:\s+([0-9]+)",
        text,
    ):
        rows.append(
            {
                "length": int(length),
                "time_s": float(time_s),
                "bytes_mb": float(bytes_mb),
                "rounds": int(rounds),
            }
        )
    metrics: dict[str, Any] = {"rows": rows}
    selected = next((row for row in rows if row["length"] == 128), None)
    if selected is not None:
        metrics["selected_length_128"] = selected
    return metrics


def parse_shaft_gelu(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del collected_files
    text = next(iter(stdout_by_host.values()), "")
    metrics: dict[str, Any] = {}
    match = re.search(r"max error:\s+([0-9.]+),\s+avg error:\s+([0-9.]+)", text)
    if match:
        metrics["max_error"] = float(match.group(1))
        metrics["avg_error"] = float(match.group(2))
    rows = []
    for dim0, dim1, time_s, bytes_mb, rounds in re.findall(
        r"\(([0-9]+),\s+([0-9]+)\)\s+time:\s+([0-9.]+)s,\s+bytes:\s+([0-9.]+)\s+MB,\s+rounds:\s+([0-9]+)",
        text,
    ):
        rows.append(
            {
                "shape": [int(dim0), int(dim1)],
                "time_s": float(time_s),
                "bytes_mb": float(bytes_mb),
                "rounds": int(rounds),
            }
        )
    metrics["rows"] = rows
    selected = next((row for row in rows if row["shape"] == [128, 3072]), None)
    if selected is not None:
        metrics["selected_shape_128x3072"] = selected
    return metrics


def parse_shaft_gpt2(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del collected_files
    text = next(iter(stdout_by_host.values()), "")
    metrics: dict[str, Any] = {}
    match = re.search(r"comp time:\s*([0-9.]+)s", text)
    if match:
        metrics["reported_comp_time_s"] = float(match.group(1))
    match = re.search(r"comm byte:\s*([0-9.]+)\s+GB,\s*round:\s*([0-9]+)", text)
    if match:
        metrics["reported_comm_gb"] = float(match.group(1))
        metrics["reported_rounds"] = int(match.group(2))
    return metrics


def parse_shaft_bert(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del collected_files
    text = next(iter(stdout_by_host.values()), "")
    metrics: dict[str, Any] = {}
    match = re.search(r"comp time:\s*([0-9.]+)s", text)
    if match:
        metrics["reported_comp_time_s"] = float(match.group(1))
    match = re.search(r"comm byte:\s*([0-9.]+)\s+GB,\s*round:\s*([0-9]+)", text)
    if match:
        metrics["reported_comm_gb"] = float(match.group(1))
        metrics["reported_rounds"] = int(match.group(2))
    return metrics


def parse_tau_transformer_e2e(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del stdout_by_host
    per_host: dict[str, Any] = {}
    e2e_candidates: list[float] = []
    online_candidates: list[float] = []
    offline_candidates: list[float] = []
    query_wall_candidates: list[float] = []
    artifact_candidates: list[float] = []
    total_comm_candidates: list[int] = []
    total_transport_comm_candidates: list[int] = []
    total_round_candidates: list[int] = []
    for key, text in collected_files.items():
        host_id, label = key.split(":", 1)
        if not label.endswith(".json"):
            continue
        payload = json.loads(text)
        result = payload["results"][0] if isinstance(payload, dict) and "results" in payload else payload
        host_metrics = {
            "seq_len": int(result["config"]["seq_len"]),
            "truncation_mode": str(result["config"]["truncation_mode"]),
            "private_linear_mode": str(result["config"]["private_linear_mode"]),
            "softmax_mode": str(result["config"].get("softmax_mode", "")),
            "online_preproc_mode": str(result["config"]["online_preproc_mode"]),
            "argmax_match": bool(
                result.get("verification", {}).get(
                    "argmax_match",
                    result.get("verification", {}).get("exact_output_match", False),
                )
            ),
            "top5_match": bool(result.get("verification", {}).get("top5_match", False)),
            "exact_output_match": bool(result.get("verification", {}).get("exact_output_match", False)),
            "mean_abs_output_diff": float(
                result.get("verification", {}).get(
                    "mean_abs_output_diff",
                    result.get("verification", {}).get("mean_abs_logit_diff", 0.0),
                )
            ),
            "max_abs_output_diff": float(
                result.get("verification", {}).get(
                    "max_abs_output_diff",
                    result.get("verification", {}).get("max_abs_logit_diff", 0.0),
                )
            ),
            "offline_time_s": float(result["offline"]["slower_rank_elapsed_s"]),
            "online_time_s": float(result["online"]["online_total_time_s"]["mean_s"]),
            "e2e_time_s": float(result["totals"]["e2e_time_s"]),
            "offline_comm_bytes": int(result["offline"]["communication"]["bytes"]),
            "offline_payload_comm_bytes": int(result["offline"]["communication"].get("payload_bytes", result["offline"]["communication"]["bytes"] // 2)),
            "online_comm_bytes": int(result["online"]["communication"]["bytes"]),
            "online_payload_comm_bytes": int(result["online"]["communication"].get("payload_bytes", result["online"]["communication"]["bytes"] // 2)),
            "total_comm_bytes": int(result["totals"]["communication_bytes_per_party"]),
            "total_transport_comm_bytes": int(result["totals"].get("transport_communication_bytes_per_party", result["totals"]["communication_bytes_per_party"])),
            "offline_rounds": int(result["offline"]["communication"]["rounds"]),
            "online_rounds": int(result["online"]["communication"]["rounds"]),
            "total_rounds": int(result["totals"]["communication_rounds"]),
        }
        if "mean_query_wall_time_s" in result.get("totals", {}):
            host_metrics["mean_query_wall_time_s"] = float(result["totals"]["mean_query_wall_time_s"])
            query_wall_candidates.append(host_metrics["mean_query_wall_time_s"])
        if "artifact_matched_time_s" in result.get("totals", {}):
            host_metrics["artifact_matched_time_s"] = float(result["totals"]["artifact_matched_time_s"])
            artifact_candidates.append(host_metrics["artifact_matched_time_s"])
        if "cold_start_e2e_time_s" in result.get("totals", {}):
            host_metrics["cold_start_e2e_time_s"] = float(result["totals"]["cold_start_e2e_time_s"])
        if "setup_phase" in result:
            host_metrics["setup_total_time_s"] = float(result["setup_phase"].get("setup_total_time_s", 0.0))
            host_metrics["preload_untimed_total_s"] = float(result["setup_phase"].get("preload_untimed_total_s", 0.0))
        if "phase_profile" in result:
            host_metrics["benchmark_command_time_s"] = float(result["phase_profile"].get("benchmark_command_time_s", 0.0))
            host_metrics["residual_unattributed_time_s"] = float(result["phase_profile"].get("residual_unattributed_time_s", 0.0))
        per_host[host_id] = host_metrics
        offline_candidates.append(host_metrics["offline_time_s"])
        online_candidates.append(host_metrics["online_time_s"])
        e2e_candidates.append(host_metrics["e2e_time_s"])
        total_comm_candidates.append(host_metrics["total_comm_bytes"])
        total_transport_comm_candidates.append(host_metrics["total_transport_comm_bytes"])
        total_round_candidates.append(host_metrics["total_rounds"])
    metrics: dict[str, Any] = {"per_host": per_host}
    if offline_candidates:
        metrics["max_offline_time_s"] = max(offline_candidates)
    if online_candidates:
        metrics["max_online_time_s"] = max(online_candidates)
    if e2e_candidates:
        metrics["max_e2e_time_s"] = max(e2e_candidates)
    if query_wall_candidates:
        metrics["max_query_wall_time_s"] = max(query_wall_candidates)
    if artifact_candidates:
        metrics["max_artifact_matched_time_s"] = max(artifact_candidates)
    if total_comm_candidates:
        metrics["max_total_comm_bytes"] = max(total_comm_candidates)
    if total_transport_comm_candidates:
        metrics["max_total_transport_comm_bytes"] = max(total_transport_comm_candidates)
    if total_round_candidates:
        metrics["max_total_rounds"] = max(total_round_candidates)
    return metrics


def parse_tau_gpt2_e2e(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    return parse_tau_transformer_e2e(stdout_by_host=stdout_by_host, collected_files=collected_files)


def parse_tau_multiparty_scaling(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del stdout_by_host
    payload: dict[str, Any] | None = None
    for key, text in collected_files.items():
        if key.endswith(":summary.json"):
            payload = json.loads(text)
            break
    if payload is None:
        return {}
    points = list(payload.get("points", []))
    metrics: dict[str, Any] = {
        "seq_len": int(payload.get("seq_len", 0)),
        "truncation_mode": str(payload.get("truncation_mode", "")),
        "distributed_backend": str(payload.get("distributed_backend", "")),
        "plot_metric": str(payload.get("plot_metric", "")),
        "points": points,
    }
    if points:
        metrics["max_e2e_time_s"] = max(float(point["e2e_time_s"]) for point in points)
        metrics["max_query_wall_time_s"] = max(float(point["query_wall_time_s"]) for point in points)
        metrics["max_communication_gb_per_party"] = max(float(point["communication_gb_per_party"]) for point in points)
    return metrics


def parse_tau_accuracy_json(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del stdout_by_host
    metrics: dict[str, Any] = {"per_host": {}}
    for key, text in collected_files.items():
        host_id, label = key.split(":", 1)
        if not label.endswith(".json"):
            continue
        payload = json.loads(text)
        host_metrics: dict[str, Any] = {
            "task": str(payload.get("task", "")),
        }
        if isinstance(payload.get("results"), dict):
            rows = payload["results"]
            host_metrics["results"] = rows
            if len(rows) == 1:
                only_row = next(iter(rows.values()))
                if isinstance(only_row, dict):
                    host_metrics.update(only_row)
                    if "accuracy" in only_row:
                        host_metrics["accuracy"] = float(only_row["accuracy"])
        if "accuracy" in payload:
            host_metrics["accuracy"] = float(payload["accuracy"])
        if "correct_count" in payload:
            host_metrics["correct_count"] = int(payload["correct_count"])
        if "sample_count" in payload:
            host_metrics["sample_count"] = int(payload["sample_count"])
        metrics["per_host"][host_id] = host_metrics
    accuracy_candidates = [
        float(host_metrics["accuracy"])
        for host_metrics in metrics["per_host"].values()
        if "accuracy" in host_metrics
    ]
    if accuracy_candidates:
        metrics["min_accuracy"] = min(accuracy_candidates)
        metrics["max_accuracy"] = max(accuracy_candidates)
    return metrics


def parse_eval_accuracy_json(*, stdout_by_host: dict[str, str], collected_files: dict[str, str]) -> dict[str, Any]:
    del stdout_by_host
    metrics: dict[str, Any] = {"per_host": {}}
    for key, text in collected_files.items():
        host_id, label = key.split(":", 1)
        if not label.endswith(".json"):
            continue
        payload = json.loads(text)
        host_metrics: dict[str, Any] = {}
        if "eval_accuracy" in payload:
            host_metrics["accuracy"] = float(payload["eval_accuracy"])
        metrics["per_host"][host_id] = host_metrics
    accuracy_candidates = [
        float(host_metrics["accuracy"])
        for host_metrics in metrics["per_host"].values()
        if "accuracy" in host_metrics
    ]
    if accuracy_candidates:
        metrics["min_accuracy"] = min(accuracy_candidates)
        metrics["max_accuracy"] = max(accuracy_candidates)
    return metrics


PARSERS = {
    "sigma_softmax": parse_sigma_softmax,
    "sigma_gelu": parse_sigma_gelu,
    "sigma_layernorm": parse_sigma_layernorm,
    "sigma_gpt2": parse_sigma_gpt2,
    "sigma_transformer": parse_sigma_transformer,
    "shaft_softmax": parse_shaft_softmax,
    "shaft_gelu": parse_shaft_gelu,
    "shaft_gpt2": parse_shaft_gpt2,
    "shaft_bert": parse_shaft_bert,
    "tau_gpt2_e2e": parse_tau_gpt2_e2e,
    "tau_transformer_e2e": parse_tau_transformer_e2e,
    "tau_multiparty_scaling": parse_tau_multiparty_scaling,
    "tau_accuracy_json": parse_tau_accuracy_json,
    "eval_accuracy_json": parse_eval_accuracy_json,
}


def probe_summary(
    *,
    case_ids: list[str],
    network_profile_id: str,
    facts: dict[str, RemoteHostFacts],
) -> dict[str, Any]:
    planned = plan_cases(case_ids=case_ids, network_profile_id=network_profile_id, facts=facts)
    return {
        "generated_at": _timestamp(),
        "network_profile_id": network_profile_id,
        "hosts": {host_id: asdict(host_fact) for host_id, host_fact in facts.items()},
        "cases": [
            {
                "case_id": item.case_id,
                "system_id": item.case.system_id,
                "workload_id": item.case.workload_id,
                "deployment_id": item.case.deployment_id,
                "status": item.status,
                "reason": item.reason,
            }
            for item in planned
        ],
    }


def run_case(
    planned: PlannedRemoteCase,
    *,
    network_profile_id: str,
    facts: dict[str, RemoteHostFacts],
    results_root: Path,
) -> RemoteBenchmarkResult:
    case = planned.case
    system = SYSTEMS[case.system_id]
    deployment = DEPLOYMENTS[case.deployment_id]
    started_at = _timestamp()
    start_perf = time.perf_counter()
    case_dir = _case_dir(results_root, case_id=case.id)
    notes = list(system.notes) + list(deployment.notes) + list(case.notes)

    hosts_payload = {host_id: asdict(facts[host_id]) for host_id in deployment.host_ids}
    if planned.status != "pending" or case.execution is None:
        return RemoteBenchmarkResult(
            case_id=case.id,
            system_id=case.system_id,
            workload_id=case.workload_id,
            deployment_id=case.deployment_id,
            network_profile_id=network_profile_id,
            status=planned.status,
            reason=planned.reason,
            started_at=started_at,
            finished_at=_timestamp(),
            duration_s=0.0,
            command={},
            metrics={},
            logs={},
            hosts=hosts_payload,
            repo_url=system.repo_url,
            notes=notes,
        )

    execution = case.execution
    profile = NETWORK_PROFILES[network_profile_id]
    role_ids = _role_to_host_ids(case)
    command_record: dict[str, Any] = {
        "mode": execution.mode,
        "cwd": execution.cwd,
        "hosts": role_ids,
    }
    logs: dict[str, str] = {}
    collected_files_map: dict[str, str] = {}
    status = "failed"
    reason: str | None = None

    try:
        _sync_system_sources(case)
        for host_id in role_ids.values():
            _wait_for_idle_gpu(REMOTE_HOSTS[host_id])
        if execution.pre_run:
            _run_pre_commands(case, execution.pre_run, facts=facts)

        connectivity_issue = _preflight_connectivity(case, execution, facts=facts, case_dir=case_dir)
        if connectivity_issue is not None:
            return RemoteBenchmarkResult(
                case_id=case.id,
                system_id=case.system_id,
                workload_id=case.workload_id,
                deployment_id=case.deployment_id,
                network_profile_id=network_profile_id,
                status="skipped",
                reason=connectivity_issue,
                started_at=started_at,
                finished_at=_timestamp(),
                duration_s=time.perf_counter() - start_perf,
                command=command_record,
                metrics={},
                logs={},
                hosts=hosts_payload,
                repo_url=system.repo_url,
                notes=notes,
            )

        if profile.id != "none" and execution.network_scope != "none":
            for role, host_id in role_ids.items():
                _apply_network_profile(
                    REMOTE_HOSTS[host_id],
                    facts[host_id],
                    profile,
                    execution.network_scope,
                )

        wall_start = time.perf_counter()
        if execution.mode == "single_host_command":
            if execution.command is None:
                raise ValueError("Missing command for single-host benchmark case.")
            command_record["command"] = _render(execution.command, case=case, facts=facts)
            rc, logs = _run_single_host_case(case, execution, facts=facts, case_dir=case_dir)
            stdout_by_host = {host_id: _load_log(Path(log_path)) for host_id, log_path in logs.items()}
            if rc != 0:
                status = "failed"
                reason = _summarize_failure(stdout_by_host) or f"Remote command exited with status {rc}."
            else:
                status = "completed"
        else:
            if execution.primary_command is None or execution.secondary_command is None:
                raise ValueError("Missing paired commands for two-host benchmark case.")
            command_record["primary_command"] = _render(execution.primary_command, case=case, facts=facts)
            command_record["secondary_command"] = _render(execution.secondary_command, case=case, facts=facts)
            rc_primary, rc_secondary, logs = _run_two_host_pair(case, execution, facts=facts, case_dir=case_dir)
            stdout_by_host = {host_id: _load_log(Path(log_path)) for host_id, log_path in logs.items()}
            if rc_primary != 0 or rc_secondary != 0:
                status = "failed"
                reason = _summarize_failure(stdout_by_host) or f"Remote command exit codes were primary={rc_primary}, secondary={rc_secondary}."
            else:
                status = "completed"
        wall_time_s = time.perf_counter() - wall_start

        for item in execution.collect_files:
            collected = _collect_file(case, item, case_dir=case_dir)
            if collected is not None:
                key, local_path = collected
                collected_files_map[key] = local_path

        parser = PARSERS.get(execution.parser or "")
        metrics = parser(
            stdout_by_host=stdout_by_host,
            collected_files={
                key: Path(path).read_text(encoding="utf-8")
                for key, path in collected_files_map.items()
            },
        ) if parser is not None else {}
        if (
            status == "failed"
            and case.id == "sigma_layernorm_micro"
            and metrics.get("max_total_time_ms") is not None
        ):
            status = "completed"
            reason = None
        if (
            status == "failed"
            and execution.parser == "tau_accuracy_json"
            and metrics.get("per_host")
        ):
            metrics["transport_warning"] = reason
            status = "completed"
            reason = None
        metrics["wall_time_s"] = wall_time_s
        if profile.id != "none" and execution.network_scope != "none":
            metrics["tc_profile"] = {
                "profile_id": profile.id,
                "delay": profile.delay,
                "rate": profile.rate,
                "scope": execution.network_scope,
            }
        if case.system_id == "shaft" and profile.id != "none":
            _inject_shaft_formula_metrics(metrics, profile)
        logs.update({f"collected:{key}": path for key, path in collected_files_map.items()})
    except TimeoutError as exc:
        metrics = {}
        status = "failed"
        reason = str(exc)
    except Exception as exc:  # noqa: BLE001
        metrics = {}
        status = "failed"
        reason = str(exc)
    finally:
        if profile.id != "none" and execution.network_scope != "none":
            for host_id in role_ids.values():
                _clear_network_profile(REMOTE_HOSTS[host_id], facts[host_id], execution.network_scope)

    return RemoteBenchmarkResult(
        case_id=case.id,
        system_id=case.system_id,
        workload_id=case.workload_id,
        deployment_id=case.deployment_id,
        network_profile_id=network_profile_id,
        status=status,
        reason=reason,
        started_at=started_at,
        finished_at=_timestamp(),
        duration_s=time.perf_counter() - start_perf,
        command=command_record,
        metrics=metrics,
        logs=logs,
        hosts=hosts_payload,
        repo_url=system.repo_url,
        notes=notes,
    )


def write_results(results: list[RemoteBenchmarkResult], *, results_root: Path) -> Path:
    results_root.mkdir(parents=True, exist_ok=True)
    output_path = results_root / "remote_gpu_latest_results.json"
    payload = {
        "generated_at": _timestamp(),
        "default_network_profile_id": DEFAULT_NETWORK_PROFILE_ID,
        "results": [result.to_dict() for result in results],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
