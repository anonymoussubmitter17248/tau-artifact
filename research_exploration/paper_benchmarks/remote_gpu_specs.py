from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from real_mpc_code.paper_registry import (
    PAPER_ACCURACY_CASES,
    PAPER_BERT_TIMING_CASES,
    PAPER_GPT2_TIMING_CASES,
    PaperAccuracyCase,
    PaperBertTimingCase,
    PaperGpt2TimingCase,
    secure_runtime_env_string,
)


HostRole = Literal["primary", "secondary"]
ExecutionMode = Literal["single_host_command", "two_host_pair"]
NetworkScope = Literal["none", "loopback", "default_route"]
PathKind = Literal["exists", "dir", "file", "executable"]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class WorkloadSpec:
    id: str
    display_name: str
    description: str


@dataclass(frozen=True)
class SystemSpec:
    id: str
    display_name: str
    description: str
    repo_url: str
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RemoteHostSpec:
    id: str
    ssh_target: str
    display_name: str
    description: str


@dataclass(frozen=True)
class DeploymentSpec:
    id: str
    display_name: str
    description: str
    host_ids: tuple[str, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class NetworkProfile:
    id: str
    display_name: str
    description: str
    delay: str | None = None
    rate: str | None = None


@dataclass(frozen=True)
class HostPathRequirement:
    host_role: HostRole
    path: str
    kind: PathKind = "exists"


@dataclass(frozen=True)
class HostCommandSpec:
    host_role: HostRole
    command: str


@dataclass(frozen=True)
class CollectedFileSpec:
    host_role: HostRole
    remote_path: str
    label: str


@dataclass(frozen=True)
class RemoteExecutionSpec:
    mode: ExecutionMode
    cwd: str
    parser: str | None
    network_scope: NetworkScope = "none"
    timeout_s: int = 7200
    start_delay_s: float = 1.0
    connectivity_port: int | None = None
    command: str | None = None
    primary_command: str | None = None
    secondary_command: str | None = None
    pre_run: tuple[HostCommandSpec, ...] = ()
    required_paths: tuple[HostPathRequirement, ...] = ()
    collect_files: tuple[CollectedFileSpec, ...] = ()


@dataclass(frozen=True)
class BenchmarkCaseSpec:
    id: str
    system_id: str
    workload_id: str
    deployment_id: str
    display_name: str
    description: str
    execution: RemoteExecutionSpec | None = None
    skip_reason: str | None = None
    notes: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()


REMOTE_HOSTS: dict[str, RemoteHostSpec] = {
    "cuda1": RemoteHostSpec(
        id="cuda1",
        ssh_target=_env("TAU_PRIMARY_SSH", "cuda1"),
        display_name=_env("TAU_PRIMARY_LABEL", "cuda1"),
        description="AWS GPU host for remote two-party and localhost-pair baselines.",
    ),
    "cuda2": RemoteHostSpec(
        id="cuda2",
        ssh_target=_env("TAU_SECONDARY_SSH", "cuda2"),
        display_name=_env("TAU_SECONDARY_LABEL", "cuda2"),
        description="AWS GPU host for remote two-party and localhost-pair baselines.",
    ),
}


SYSTEMS: dict[str, SystemSpec] = {
    "tau": SystemSpec(
        id="tau",
        display_name="TAU",
        description="Current measured transformer implementation in this repository.",
        repo_url=f"workspace:{_env('TAU_REMOTE_ROOT', '/home/ec2-user/tau_artifact')}",
        notes=(
            "Runs as a true two-host two-party benchmark on cuda1 and cuda2.",
            "Set TAU_REMOTE_ROOT to the remote checkout path when it differs from the default.",
            "The selected end-to-end runtime path is the baseline secure radix-softmax with the current GPT-2 benchmark harness.",
        ),
    ),
    "sigma": SystemSpec(
        id="sigma",
        display_name="SIGMA",
        description="SIGMA GPU artifact from EzPC.",
        repo_url="https://github.com/mpc-msri/EzPC/tree/master/GPU-MPC/experiments/sigma",
        notes=(
            "The public artifact is GPU-backed and supports a direct two-machine run.",
            "On these L4 hosts, the working install required a SEAL include fix and a configurable GPU mempool reservation.",
        ),
    ),
    "shaft": SystemSpec(
        id="shaft",
        display_name="SHAFT",
        description="SHAFT GPU artifact.",
        repo_url="https://github.com/andeskyl/SHAFT",
        notes=(
            "The public SHAFT scripts launch two local processes on one machine.",
            "For headline timing rows, this suite uses the artifact's own local computation and communication scripts and derives total time from SHAFT's published formula.",
            'The GPT-2 script uses the synthetic prompt `"test" * len_data` rather than an external dataset.',
        ),
    ),
}


WORKLOADS: dict[str, WorkloadSpec] = {
    "softmax_micro": WorkloadSpec(
        id="softmax_micro",
        display_name="Softmax Microbenchmark",
        description="Standalone softmax benchmark using the public artifact entrypoint.",
    ),
    "gelu_micro": WorkloadSpec(
        id="gelu_micro",
        display_name="GeLU Microbenchmark",
        description="Standalone GeLU benchmark using the public artifact entrypoint.",
    ),
    "layernorm_micro": WorkloadSpec(
        id="layernorm_micro",
        display_name="LayerNorm Microbenchmark",
        description="Standalone LayerNorm benchmark when the public artifact exposes one.",
    ),
    "gpt2_small_next_token_64": WorkloadSpec(
        id="gpt2_small_next_token_64",
        display_name="GPT2-Small Next Token (64)",
        description="GPT-2 small with 64 input tokens and one generated token.",
    ),
    "gpt2_small_next_token_64_multiparty": WorkloadSpec(
        id="gpt2_small_next_token_64_multiparty",
        display_name="GPT2-Small Multi-Party Scaling (64)",
        description="GPT-2 small with 64 input tokens, one generated token, and same-host multi-party execution.",
    ),
    "gpt2_small_next_token_128": WorkloadSpec(
        id="gpt2_small_next_token_128",
        display_name="GPT2-Small Next Token (128)",
        description="GPT-2 small with 128 input tokens and one generated token.",
    ),
    "bert_base_encoder_128": WorkloadSpec(
        id="bert_base_encoder_128",
        display_name="BERT-Base Encoder Body (128)",
        description="BERT-base encoder body with 128 hidden-state positions.",
    ),
    "bert_large_encoder_128": WorkloadSpec(
        id="bert_large_encoder_128",
        display_name="BERT-Large Encoder Body (128)",
        description="BERT-large encoder body with 128 hidden-state positions.",
    ),
    "gpt2_lambada_64": WorkloadSpec(
        id="gpt2_lambada_64",
        display_name="GPT2 Lambada Accuracy (64)",
        description="GPT-2 next-word accuracy on Lambada with a 64-token context window.",
    ),
    "gpt2_lambada_128": WorkloadSpec(
        id="gpt2_lambada_128",
        display_name="GPT2 Lambada Accuracy (128)",
        description="GPT-2 next-word accuracy on Lambada with a 128-token context window.",
    ),
    "bert_base_sst2": WorkloadSpec(
        id="bert_base_sst2",
        display_name="BERT-Base SST-2 Accuracy",
        description="BERT-base SST-2 evaluation under the selected TAU nonlinear approximation.",
    ),
    "bert_large_sst2": WorkloadSpec(
        id="bert_large_sst2",
        display_name="BERT-Large SST-2 Accuracy",
        description="BERT-large SST-2 evaluation under the selected TAU nonlinear approximation.",
    ),
}


DEPLOYMENTS: dict[str, DeploymentSpec] = {
    "tau_cuda1_cuda2": DeploymentSpec(
        id="tau_cuda1_cuda2",
        display_name="TAU on cuda1<->cuda2",
        description="True two-host TAU run with party 0 on cuda1 and party 1 on cuda2.",
        host_ids=("cuda1", "cuda2"),
        notes=(
            "Runs the repository benchmark harness directly on the remote checkout.",
        ),
    ),
    "tau_cuda1": DeploymentSpec(
        id="tau_cuda1",
        display_name="TAU on cuda1",
        description="Single-host TAU run on cuda1 for plaintext or task-level evaluation harnesses.",
        host_ids=("cuda1",),
        notes=(
            "Used for single-host task-accuracy evaluation where network shaping is irrelevant.",
        ),
    ),
    "sigma_cuda1_cuda2": DeploymentSpec(
        id="sigma_cuda1_cuda2",
        display_name="Sigma on cuda1<->cuda2",
        description="True two-host Sigma run with party 0 on cuda1 and party 1 on cuda2.",
        host_ids=("cuda1", "cuda2"),
        notes=(
            "Runs party 0 on cuda1 and party 1 on cuda2 over the hosts' primary network interfaces.",
        ),
    ),
    "shaft_cuda1": DeploymentSpec(
        id="shaft_cuda1",
        display_name="SHAFT on cuda1",
        description="One-host local two-party SHAFT run on cuda1.",
        host_ids=("cuda1",),
    ),
    "shaft_cuda2": DeploymentSpec(
        id="shaft_cuda2",
        display_name="SHAFT on cuda2",
        description="One-host local two-party SHAFT run on cuda2.",
        host_ids=("cuda2",),
    ),
    "shaft_cuda1_cuda2": DeploymentSpec(
        id="shaft_cuda1_cuda2",
        display_name="SHAFT on cuda1<->cuda2",
        description="True two-host SHAFT run with party 0 on cuda1 and party 1 on cuda2.",
        host_ids=("cuda1", "cuda2"),
    ),
}


NETWORK_PROFILES: dict[str, NetworkProfile] = {
    "none": NetworkProfile(
        id="none",
        display_name="No Shaping",
        description="Run without applying a tc profile.",
    ),
    "latency_0p5ms_rate_3gbps": NetworkProfile(
        id="latency_0p5ms_rate_3gbps",
        display_name="0.5ms / 3Gbps",
        description="Apply tc shaping with 0.5 ms delay and 3 Gbps rate. The interface is chosen per benchmark case.",
        delay="0.5ms",
        rate="3gbit",
    ),
    "latency_4ms_rate_400mbps": NetworkProfile(
        id="latency_4ms_rate_400mbps",
        display_name="4ms / 400Mbps",
        description="Apply tc shaping with 4 ms delay and 400 Mbit rate. The interface is chosen per benchmark case.",
        delay="4ms",
        rate="400mbit",
    ),
    "latency_40ms_rate_400mbps": NetworkProfile(
        id="latency_40ms_rate_400mbps",
        display_name="40ms / 400Mbps",
        description="Apply tc shaping with 40 ms delay and 400 Mbit rate. The interface is chosen per benchmark case.",
        delay="40ms",
        rate="400mbit",
    ),
}


TAU_REMOTE_ROOT = _env("TAU_REMOTE_ROOT", "/home/ec2-user/tau_artifact")
TAU_REMOTE_PYTHON = _env("TAU_REMOTE_PYTHON", "/home/ec2-user/env/shaft/bin/python")
TAU_REMOTE_TMP = _env("TAU_REMOTE_TMP", "/home/ec2-user/tau_tmp")
TAU_RESULTS_ROOT = f"{TAU_REMOTE_ROOT}/research_exploration/preproc_benchmarks"
TAU_HF_HOME = _env("TAU_HF_HOME", "/home/ec2-user/hf_cache")
TAU_PROMPT_64_IDS = (
    818, 257, 14702, 4917, 11, 5519, 5071, 326, 257, 1402, 19365, 2746, 714, 13446, 3303, 8861,
    981, 23934, 6782, 1973, 3294, 9597, 13, 383, 1080, 21001, 5713, 14174, 37139, 11, 3084, 12,
    3106, 1729, 29127, 5499, 11, 290, 7773, 16524, 662, 36948, 523, 326, 1111, 11824, 290, 32278,
    3520, 8472, 13, 26685, 788, 8630, 262, 1336, 11523, 319, 12653, 36454, 290, 1043, 326, 262,
)

SIGMA_TESTS_ROOT = "/home/ec2-user/EzPC/GPU-MPC/tests/fss"
SIGMA_EXPERIMENT_ROOT = "/home/ec2-user/EzPC/GPU-MPC/experiments/sigma"
SIGMA_OFFLINE_ONLINE = f"{SIGMA_EXPERIMENT_ROOT}/sigma_offline_online"
SIGMA_GPT2_64_CACHE_DIR = f"{SIGMA_EXPERIMENT_ROOT}/cache/gpt2-64"
SIGMA_GPT2_128_CACHE_DIR = f"{SIGMA_EXPERIMENT_ROOT}/cache/gpt2-128"


def _sigma_gpt2_mempool_gb(seq_len: int) -> int:
    return 1 if int(seq_len) <= 64 else 4
SHAFT_UNIT_TEST_ROOT = "/home/ec2-user/SHAFT/examples/unit-test"
SHAFT_TEXT_GEN_ROOT = "/home/ec2-user/SHAFT/examples/text-generation"
SHAFT_TEXT_CLASS_ROOT = "/home/ec2-user/SHAFT/examples/text-classification"
SHAFT_VENV_ACTIVATE = ". /home/ec2-user/env/shaft/bin/activate"
SHAFT_CLEANUP = "pids=$(ps -eo pid,cmd | grep -E 'run_glue_private|run_generation_private' | grep -v grep | sed 's/^ *//' | cut -d' ' -f1 || true); if [ -n \"$pids\" ]; then kill -9 $pids; fi"
TAU_CLEANUP = "pids=$(ps -eo pid,cmd | grep -E 'paper_bench|benchmark_gpt2_e2e_subsetprods|benchmark_bert_e2e_subsetprods|multiparty_gpt2_scaling|task_accuracy' | grep -v grep | sed 's/^ *//' | cut -d' ' -f1 || true); gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr '\n' ' ' || true); all_pids=\"$pids $gpu_pids\"; if [ -n \"$(echo $all_pids | tr -d '[:space:]')\" ]; then kill -9 $all_pids 2>/dev/null || true; fi"
SIGMA_CLEANUP = "pids=$(ps -eo pid,cmd | grep -E '/home/ec2-user/EzPC/GPU-MPC/tests/fss/(softmax|gelu|layernorm)|/home/ec2-user/EzPC/GPU-MPC/experiments/sigma/(sigma|sigma_offline_online)|\\./softmax|\\./gelu|\\./layernorm|\\./sigma|\\./sigma_offline_online' | grep -v grep | sed 's/^ *//' | cut -d' ' -f1 || true); if [ -n \"$pids\" ]; then kill -9 $pids; fi"
TAU_TASK_DEPS = (
    f"mkdir -p {TAU_HF_HOME} && "
    f"if ! {TAU_REMOTE_PYTHON} -c 'import datasets, evaluate' >/dev/null 2>&1; then "
    f"HF_HUB_DISABLE_XET=1 {TAU_REMOTE_PYTHON} -m pip install -q datasets==2.20.0 evaluate==0.4.2 sentencepiece scikit-learn; "
    "fi"
)
TAU_GPT2_MODEL_PREP = (
    f"mkdir -p {TAU_HF_HOME} && cd {TAU_REMOTE_ROOT} && "
    f"HF_HOME={TAU_HF_HOME} HUGGINGFACE_HUB_CACHE={TAU_HF_HOME}/hub HF_HUB_DISABLE_XET=1 "
    f"{TAU_REMOTE_PYTHON} scripts/prepare_gpt2_model.py"
)
SHAFT_TASK_DEPS = (
    f"{SHAFT_VENV_ACTIVATE} && mkdir -p /home/ec2-user/hf_cache && "
    "if ! python -c 'import datasets, evaluate' >/dev/null 2>&1; then "
    "HF_HUB_DISABLE_XET=1 python -m pip install -q datasets==2.20.0 evaluate==0.4.2 sentencepiece scikit-learn; "
    "fi"
)
SIGMA_GPT2_64_CACHE_KEYGEN_PRIMARY = (
    f"mkdir -p {SIGMA_GPT2_64_CACHE_DIR} output/P0 output/P1 && "
    f"if [ ! -f {SIGMA_GPT2_64_CACHE_DIR}/gpt2_inference_key_0.dat ]; then "
    f"SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./sigma_offline_online gpt2 64 0 0 {SIGMA_GPT2_64_CACHE_DIR}/ 127.0.0.1 8; "
    "fi"
)
SIGMA_GPT2_64_CACHE_KEYGEN_SECONDARY = (
    f"mkdir -p {SIGMA_GPT2_64_CACHE_DIR} output/P0 output/P1 && "
    f"if [ ! -f {SIGMA_GPT2_64_CACHE_DIR}/gpt2_inference_key_1.dat ]; then "
    f"SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./sigma_offline_online gpt2 64 0 1 {SIGMA_GPT2_64_CACHE_DIR}/ 127.0.0.1 8; "
    "fi"
)
SIGMA_GPT2_128_CACHE_KEYGEN_PRIMARY = (
    f"mkdir -p {SIGMA_GPT2_128_CACHE_DIR} output/P0 output/P1 && "
    f"if [ ! -f {SIGMA_GPT2_128_CACHE_DIR}/gpt2_inference_key_0.dat ]; then "
    f"SIGMA_MEMPOOL_GB={_sigma_gpt2_mempool_gb(128)} CUDA_VISIBLE_DEVICES=0 ./sigma_offline_online gpt2 128 0 0 {SIGMA_GPT2_128_CACHE_DIR}/ 127.0.0.1 8; "
    "fi"
)
SIGMA_GPT2_128_CACHE_KEYGEN_SECONDARY = (
    f"mkdir -p {SIGMA_GPT2_128_CACHE_DIR} output/P0 output/P1 && "
    f"if [ ! -f {SIGMA_GPT2_128_CACHE_DIR}/gpt2_inference_key_1.dat ]; then "
    f"SIGMA_MEMPOOL_GB={_sigma_gpt2_mempool_gb(128)} CUDA_VISIBLE_DEVICES=0 ./sigma_offline_online gpt2 128 0 1 {SIGMA_GPT2_128_CACHE_DIR}/ 127.0.0.1 8; "
    "fi"
)


def _repeat_prompt_ids(tokens: int) -> tuple[int, ...]:
    repeats = (int(tokens) + len(TAU_PROMPT_64_IDS) - 1) // len(TAU_PROMPT_64_IDS)
    return (TAU_PROMPT_64_IDS * repeats)[: int(tokens)]


def _tau_prompt_remote_path(tokens: int) -> str:
    return f"{TAU_REMOTE_TMP}/paper_eval_gpt2_prompt_{int(tokens)}.json"


def _tau_output_remote_path(rank: int, seq_len: int, truncation_mode: str, private_linear_mode: str) -> str:
    return (
        f"{TAU_REMOTE_TMP}/tau_gpt2_seq{int(seq_len)}_{str(truncation_mode)}_{str(private_linear_mode)}_"
        f"rank{int(rank)}.json"
    )


def _tau_multiparty_remote_path(name: str) -> str:
    return f"{TAU_REMOTE_TMP}/tau_gpt2_multiparty_seq64_{str(name)}"


def _tau_bert_output_remote_path(rank: int, preset: str, truncation_mode: str, private_linear_mode: str) -> str:
    return (
        f"{TAU_REMOTE_TMP}/tau_{str(preset)}_{str(truncation_mode)}_{str(private_linear_mode)}_"
        f"rank{int(rank)}.json"
    )


def _tau_bert_log_remote_path(rank: int, preset: str, truncation_mode: str, private_linear_mode: str) -> str:
    return (
        f"{TAU_REMOTE_TMP}/tau_{str(preset)}_{str(truncation_mode)}_{str(private_linear_mode)}_"
        f"rank{int(rank)}.log"
    )


def _tau_accuracy_output_remote_path(name: str) -> str:
    return f"{TAU_REMOTE_TMP}/{str(name)}.json"


def _with_heartbeat(command: str, *, label: str, interval_s: int = 30) -> str:
    return (
        f"({command}) & pid=$!; "
        f"while sleep {int(interval_s)}; do "
        'kill -0 "$pid" 2>/dev/null || break; '
        f"echo '[heartbeat] {label} still running'; "
        "done; "
        'wait "$pid"'
    )


def _tau_prompt_prepare_command(tokens: int) -> str:
    prompt_tokens = ",".join(str(token) for token in _repeat_prompt_ids(int(tokens)))
    return (
        f"mkdir -p {TAU_REMOTE_TMP} && "
        f"{TAU_REMOTE_PYTHON} -c "
        f"\"import json, pathlib; "
        f"path=pathlib.Path('{_tau_prompt_remote_path(int(tokens))}'); "
        f"path.write_text(json.dumps({{{{'bench': [{prompt_tokens}]}}}}) + '\\n', encoding='utf-8')\""
    )

def _tau_accuracy_max_examples_flag(env_key: str) -> str:
    override = os.environ.get(env_key)
    if override is None or not override.strip():
        return ""
    return f"--max-examples {int(override.strip())} "


def _tau_case_display_mode(private_linear_mode: str, truncation_mode: str) -> str:
    return f"{private_linear_mode}, {truncation_mode}"


def _build_tau_gpt2_case(case: PaperGpt2TimingCase) -> BenchmarkCaseSpec:
    case_id = str(case.case_id)
    workload_id = f"gpt2_small_next_token_{int(case.seq_len)}"
    prompt_path = _tau_prompt_remote_path(int(case.seq_len))
    output0 = _tau_output_remote_path(0, int(case.seq_len), str(case.truncation_mode), str(case.private_linear_mode))
    output1 = _tau_output_remote_path(1, int(case.seq_len), str(case.truncation_mode), str(case.private_linear_mode))
    secure_runtime_env = secure_runtime_env_string(
        small_ltz_dealer_target_bytes=case.small_ltz_dealer_target_bytes,
    )
    base_preproc_cache_dir = (
        f"{TAU_REMOTE_ROOT}/research_exploration/preproc_benchmarks/"
        f"gpt2_seq{int(case.seq_len)}_{str(case.private_linear_mode)}_{str(case.truncation_mode)}_basecache"
    )
    return BenchmarkCaseSpec(
        id=case_id,
        system_id="tau",
        workload_id=workload_id,
        deployment_id="tau_cuda1_cuda2",
        display_name=f"TAU GPT2-Small Next Token ({int(case.seq_len)}) [{_tau_case_display_mode(str(case.private_linear_mode), str(case.truncation_mode))}]",
        description=(
            f"TAU GPT-2 next-token benchmark at {int(case.seq_len)} tokens with "
            f"{str(case.private_linear_mode)} fixed-weight handling and {str(case.truncation_mode)} truncation."
        ),
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=TAU_REMOTE_ROOT,
            parser="tau_gpt2_e2e",
            network_scope="default_route",
            timeout_s=14400,
            start_delay_s=2.0,
            connectivity_port=29521 + (int(case.seq_len) % 100),
            pre_run=(
                HostCommandSpec("primary", TAU_CLEANUP),
                HostCommandSpec("secondary", TAU_CLEANUP),
                HostCommandSpec("primary", TAU_GPT2_MODEL_PREP),
                HostCommandSpec("secondary", TAU_GPT2_MODEL_PREP),
                HostCommandSpec("primary", _tau_prompt_prepare_command(int(case.seq_len))),
                HostCommandSpec("secondary", _tau_prompt_prepare_command(int(case.seq_len))),
            ),
            primary_command=(
                f"mkdir -p {TAU_RESULTS_ROOT} {TAU_REMOTE_TMP} && "
                f"cd {TAU_REMOTE_ROOT} && "
                f"rm -f {output0} && "
                "iface=$(ip -4 -o route get {secondary_ip} | awk '{{for (i = 1; i <= NF; ++i) if ($i == \"dev\") {{print $(i + 1); exit}}}}') && "
                f"NCCL_SOCKET_IFNAME=$iface GLOO_SOCKET_IFNAME=$iface CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 {secure_runtime_env}"
                f"{TAU_REMOTE_PYTHON} -m real_mpc_code.paper_bench transformer-e2e "
                f"--case-id {case_id} "
                "--world-size 2 --rank 0 "
                "--device cuda "
                f"--prompts-path {prompt_path} "
                "--prompt bench "
                f"--base-preproc-cache-dir {base_preproc_cache_dir} "
                "--distributed-backend nccl "
                "--progress "
                "--rendezvous tcp://{primary_ip}:29511 "
                f"--output-json {output0}"
            ),
            secondary_command=(
                f"mkdir -p {TAU_RESULTS_ROOT} {TAU_REMOTE_TMP} && "
                f"cd {TAU_REMOTE_ROOT} && "
                f"rm -f {output1} && "
                "iface=$(ip -4 -o route get {primary_ip} | awk '{{for (i = 1; i <= NF; ++i) if ($i == \"dev\") {{print $(i + 1); exit}}}}') && "
                f"NCCL_SOCKET_IFNAME=$iface GLOO_SOCKET_IFNAME=$iface CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 {secure_runtime_env}"
                f"{TAU_REMOTE_PYTHON} -m real_mpc_code.paper_bench transformer-e2e "
                f"--case-id {case_id} "
                "--world-size 2 --rank 1 "
                "--device cuda "
                f"--prompts-path {prompt_path} "
                "--prompt bench "
                f"--base-preproc-cache-dir {base_preproc_cache_dir} "
                "--distributed-backend nccl "
                "--progress "
                "--rendezvous tcp://{primary_ip}:29511 "
                f"--output-json {output1}"
            ),
            required_paths=(
                HostPathRequirement("primary", TAU_REMOTE_ROOT, "dir"),
                HostPathRequirement("secondary", TAU_REMOTE_ROOT, "dir"),
                HostPathRequirement("primary", TAU_REMOTE_PYTHON, "executable"),
                HostPathRequirement("secondary", TAU_REMOTE_PYTHON, "executable"),
            ),
            collect_files=(
                CollectedFileSpec("primary", output0, "rank0.json"),
                CollectedFileSpec("secondary", output1, "rank1.json"),
            ),
        ),
        notes=(
            "Prompts longer than 128 tokens are synthesized by repeating the benchmark prompt token sequence so the runtime path can be exercised before the final prompt set is fixed.",
            "The current benchmark scope remains next-token output with untimed reveal, matching the selected GPT-2 measurement path.",
            "The paper-facing GPT-2 path runs through the unified paper benchmark CLI and keeps the repeated-query engine semantics unchanged.",
        ),
        tags=("tau", str(case.private_linear_mode), str(case.truncation_mode), str(case.seq_len)),
    )


def _build_tau_gpt2_multiparty_case(*, seq_len: int = 64, world_sizes: tuple[int, ...] = (2, 4, 8, 16)) -> BenchmarkCaseSpec:
    case_id = f"tau_gpt2_seq{int(seq_len)}_multiparty_probabilistic"
    secure_runtime_env = secure_runtime_env_string(small_ltz_dealer_target_bytes=1 << 26)
    output_dir = f"{TAU_RESULTS_ROOT}/multiparty_gpt2_seq{int(seq_len)}_probabilistic"
    summary_path = _tau_multiparty_remote_path("summary.json")
    csv_path = _tau_multiparty_remote_path("points.csv")
    tikz_path = _tau_multiparty_remote_path("plot.tikz")
    world_sizes_arg = ",".join(str(item) for item in world_sizes)
    multiparty_command = (
        f"mkdir -p {TAU_RESULTS_ROOT} {TAU_REMOTE_TMP} {output_dir} && "
        f"cd {TAU_REMOTE_ROOT} && "
        f"rm -f {summary_path} {csv_path} {tikz_path} && "
        f"ACTFUNCTION_ALLOW_SHARED_GPU=1 CUDA_VISIBLE_DEVICES=0 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo "
        f"PYTHONUNBUFFERED=1 {secure_runtime_env}"
        f"{TAU_REMOTE_PYTHON} -m real_mpc_code.multiparty_gpt2_scaling "
        f"--seq-len {int(seq_len)} "
        f"--world-sizes {world_sizes_arg} "
        "--truncation-mode probabilistic "
        "--device cuda "
        "--dealer-device cuda "
        "--generated-output-device cpu "
        "--distributed-backend gloo "
        "--cuda-visible-devices 0 "
        "--online-preproc-mode layer_stream "
        "--max-group-batch-size 8 "
        "--max-dense-lut-batch-size 24 "
        "--max-sign-batch-size 24 "
        "--small-ltz-batch-target-entries 100663296 "
        "--warmup-runs 0 "
        "--benchmark-runs 1 "
        "--fresh-query-runs 1 "
        "--setup-warmup-queries 0 "
        f"--output-dir {output_dir} "
        f"--summary-json {summary_path} "
        f"--csv {csv_path} "
        f"--plot-tikz {tikz_path}"
    )
    return BenchmarkCaseSpec(
        id=case_id,
        system_id="tau",
        workload_id=f"gpt2_small_next_token_{int(seq_len)}_multiparty",
        deployment_id="tau_cuda1",
        display_name=f"TAU GPT2-Small Multi-Party Scaling ({int(seq_len)})",
        description=(
            f"Same-host TAU GPT-2 scaling benchmark at {int(seq_len)} tokens with "
            f"probabilistic truncation and world sizes {world_sizes_arg}."
        ),
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=TAU_REMOTE_ROOT,
            parser="tau_multiparty_scaling",
            network_scope="loopback",
            timeout_s=43200,
            pre_run=(
                HostCommandSpec("primary", TAU_CLEANUP),
                HostCommandSpec("primary", TAU_GPT2_MODEL_PREP),
            ),
            command=_with_heartbeat(multiparty_command, label=f"tau multiparty gpt2 {int(seq_len)}"),
            required_paths=(
                HostPathRequirement("primary", TAU_REMOTE_ROOT, "dir"),
                HostPathRequirement("primary", TAU_REMOTE_PYTHON, "executable"),
            ),
            collect_files=(
                CollectedFileSpec("primary", summary_path, "summary.json"),
                CollectedFileSpec("primary", csv_path, "points.csv"),
                CollectedFileSpec("primary", tikz_path, "plot.tikz"),
            ),
        ),
        notes=(
            "This case launches all parties as local processes on cuda1 and shapes loopback with the selected tc profile.",
            "The benchmark uses probabilistic truncation because local per-share truncation is not the paper-facing n-party truncation protocol.",
            "Consumable preprocessing payloads are pre-generated and reused so the plotted time isolates protocol execution under fixed preprocessing material.",
            "The Gloo transport is used on the loopback interface while online tensor work remains on CUDA.",
        ),
        tags=("tau", "gpt2", "multiparty", "probabilistic", str(seq_len)),
    )


def _build_tau_bert_case(case: PaperBertTimingCase) -> BenchmarkCaseSpec:
    preset_name = str(case.preset)
    output0 = _tau_bert_output_remote_path(0, preset_name, str(case.truncation_mode), str(case.private_linear_mode))
    output1 = _tau_bert_output_remote_path(1, preset_name, str(case.truncation_mode), str(case.private_linear_mode))
    secure_runtime_env = secure_runtime_env_string()
    return BenchmarkCaseSpec(
        id=str(case.case_id),
        system_id="tau",
        workload_id=f"{preset_name.replace('-', '_')}_encoder_128",
        deployment_id="tau_cuda1_cuda2",
        display_name=f"TAU {preset_name.upper()} Encoder (128) [{_tau_case_display_mode(str(case.private_linear_mode), str(case.truncation_mode))}]",
        description=(
            f"TAU BERT encoder-body benchmark for {preset_name} at 128 tokens with "
            f"{str(case.private_linear_mode)} fixed-weight handling and {str(case.truncation_mode)} truncation."
        ),
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=TAU_REMOTE_ROOT,
            parser="tau_transformer_e2e",
            network_scope="default_route",
            timeout_s=21600,
            start_delay_s=2.0,
            connectivity_port=29541 if preset_name == "bert-base" else 29542,
            pre_run=(
                HostCommandSpec("primary", TAU_CLEANUP),
                HostCommandSpec("secondary", TAU_CLEANUP),
            ),
            primary_command=(
                f"mkdir -p {TAU_RESULTS_ROOT} {TAU_REMOTE_TMP} && "
                f"cd {TAU_REMOTE_ROOT} && "
                f"rm -f {output0} && "
                "iface=$(ip -4 -o route get {secondary_ip} | awk '{{for (i = 1; i <= NF; ++i) if ($i == \"dev\") {{print $(i + 1); exit}}}}') && "
                f"NCCL_SOCKET_IFNAME=$iface GLOO_SOCKET_IFNAME=$iface CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 {secure_runtime_env}"
                f"{TAU_REMOTE_PYTHON} -m real_mpc_code.paper_bench transformer-e2e "
                f"--case-id {case.case_id} "
                "--world-size 2 --rank 0 "
                "--device cuda "
                "--distributed-backend nccl "
                "--progress "
                "--rendezvous tcp://{primary_ip}:29531 "
                f"--output-json {output0}"
            ),
            secondary_command=(
                f"mkdir -p {TAU_RESULTS_ROOT} {TAU_REMOTE_TMP} && "
                f"cd {TAU_REMOTE_ROOT} && "
                f"rm -f {output1} && "
                "iface=$(ip -4 -o route get {primary_ip} | awk '{{for (i = 1; i <= NF; ++i) if ($i == \"dev\") {{print $(i + 1); exit}}}}') && "
                f"NCCL_SOCKET_IFNAME=$iface GLOO_SOCKET_IFNAME=$iface CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 {secure_runtime_env}"
                f"{TAU_REMOTE_PYTHON} -m real_mpc_code.paper_bench transformer-e2e "
                f"--case-id {case.case_id} "
                "--world-size 2 --rank 1 "
                "--device cuda "
                "--distributed-backend nccl "
                "--progress "
                "--rendezvous tcp://{primary_ip}:29531 "
                f"--output-json {output1}"
            ),
            required_paths=(
                HostPathRequirement("primary", TAU_REMOTE_ROOT, "dir"),
                HostPathRequirement("secondary", TAU_REMOTE_ROOT, "dir"),
                HostPathRequirement("primary", TAU_REMOTE_PYTHON, "executable"),
                HostPathRequirement("secondary", TAU_REMOTE_PYTHON, "executable"),
            ),
            collect_files=(
                CollectedFileSpec("primary", output0, "rank0.json"),
                CollectedFileSpec("secondary", output1, "rank1.json"),
            ),
        ),
        notes=(
            "The TAU BERT path measures the encoder body on synthetic post-embedding-LayerNorm hidden-state input, matching SIGMA's released encoder-body scope more closely than SHAFT's text-classification artifact.",
            "The current measured instantiation uses the unified paper benchmark CLI while keeping the selected 60-bit local-truncation point unchanged.",
        ),
        tags=("tau", preset_name, str(case.private_linear_mode), str(case.truncation_mode)),
    )


def _build_tau_lambada_case(case: PaperAccuracyCase) -> BenchmarkCaseSpec:
    seq_len = int(case.seq_len or 0)
    output = _tau_accuracy_output_remote_path(str(case.case_id))
    max_examples_flag = _tau_accuracy_max_examples_flag("ACTFUNCTION_TAU_LAMBADA_MAX_EXAMPLES")
    return BenchmarkCaseSpec(
        id=str(case.case_id),
        system_id="tau",
        workload_id=f"gpt2_lambada_{int(seq_len)}",
        deployment_id="tau_cuda1",
        display_name=f"TAU GPT2 Lambada ({int(seq_len)})",
        description=f"Single-host Lambada accuracy evaluation for the selected TAU GPT-2 instantiation with context length {int(seq_len)}.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=TAU_REMOTE_ROOT,
            parser="tau_accuracy_json",
            network_scope="none",
            timeout_s=43200,
            pre_run=(
                HostCommandSpec("primary", TAU_CLEANUP),
                HostCommandSpec("primary", TAU_TASK_DEPS),
                HostCommandSpec("primary", TAU_GPT2_MODEL_PREP),
            ),
            command=(
                f"mkdir -p {TAU_REMOTE_TMP} {TAU_HF_HOME} && "
                f"rm -f {output} && "
                f"HF_HOME={TAU_HF_HOME} HF_DATASETS_CACHE={TAU_HF_HOME}/datasets HUGGINGFACE_HUB_CACHE={TAU_HF_HOME}/hub "
                f"HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONPATH={TAU_REMOTE_ROOT} "
                f"{TAU_REMOTE_PYTHON} -m real_mpc_code.paper_bench task-accuracy "
                f"--case-id {case.case_id} "
                "--dataset-name EleutherAI/lambada_openai "
                "--split test "
                f"{max_examples_flag}"
                "--device cuda "
                f"--output-json {output}"
            ),
            required_paths=(
                HostPathRequirement("primary", TAU_REMOTE_ROOT, "dir"),
                HostPathRequirement("primary", TAU_REMOTE_PYTHON, "executable"),
            ),
            collect_files=(
                CollectedFileSpec("primary", output, "accuracy.json"),
            ),
        ),
        notes=(
            "This is a plaintext reproduction of the current selected GPT-2 nonlinear instantiation on the OpenAI Lambada test split.",
            "The run is single-host because it measures downstream accuracy rather than interactive timing.",
            f"The current evaluation suite uses a batch size of {int(case.batch_size)} on the refreshed accuracy hosts.",
        ),
        tags=("tau", "gpt2", "lambada", str(seq_len)),
    )


def _build_tau_bert_sst2_case(case: PaperAccuracyCase) -> BenchmarkCaseSpec:
    preset_name = str(case.model_id)
    output = _tau_accuracy_output_remote_path(str(case.case_id))
    max_examples_flag = _tau_accuracy_max_examples_flag("ACTFUNCTION_TAU_BERT_SST2_MAX_EXAMPLES")
    return BenchmarkCaseSpec(
        id=str(case.case_id),
        system_id="tau",
        workload_id=f"{preset_name.replace('-', '_')}_sst2",
        deployment_id="tau_cuda1",
        display_name=f"TAU {preset_name.upper()} SST-2",
        description=f"Single-host SST-2 accuracy evaluation for the selected TAU {preset_name} nonlinear instantiation.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=TAU_REMOTE_ROOT,
            parser="tau_accuracy_json",
            network_scope="none",
            timeout_s=43200,
            pre_run=(
                HostCommandSpec("primary", TAU_CLEANUP),
                HostCommandSpec("primary", TAU_TASK_DEPS),
            ),
            command=(
                f"mkdir -p {TAU_REMOTE_TMP} {TAU_HF_HOME} && "
                f"rm -f {output} && "
                f"HF_HOME={TAU_HF_HOME} HF_DATASETS_CACHE={TAU_HF_HOME}/datasets HUGGINGFACE_HUB_CACHE={TAU_HF_HOME}/hub "
                f"HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 PYTHONPATH={TAU_REMOTE_ROOT} "
                f"{TAU_REMOTE_PYTHON} -m real_mpc_code.paper_bench task-accuracy "
                f"--case-id {case.case_id} "
                "--split validation "
                f"{max_examples_flag}"
                "--device cuda "
                f"--output-json {output}"
            ),
            required_paths=(
                HostPathRequirement("primary", TAU_REMOTE_ROOT, "dir"),
                HostPathRequirement("primary", TAU_REMOTE_PYTHON, "executable"),
            ),
            collect_files=(
                CollectedFileSpec("primary", output, "accuracy.json"),
            ),
        ),
        notes=(
            "This is a plaintext reproduction of the current selected BERT nonlinear instantiation on SST-2.",
            "The run is single-host because it measures downstream accuracy rather than interactive timing.",
        ),
        tags=("tau", preset_name, "sst2"),
    )


CASES: dict[str, BenchmarkCaseSpec] = {
    "sigma_softmax_micro": BenchmarkCaseSpec(
        id="sigma_softmax_micro",
        system_id="sigma",
        workload_id="softmax_micro",
        deployment_id="sigma_cuda1_cuda2",
        display_name="SIGMA Softmax Microbenchmark",
        description="SIGMA softmax over two hosts with shape H=128, W=128.",
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=SIGMA_TESTS_ROOT,
            parser="sigma_softmax",
            network_scope="default_route",
            timeout_s=1800,
            start_delay_s=1.0,
            connectivity_port=42003,
            pre_run=(
                HostCommandSpec("primary", SIGMA_CLEANUP),
                HostCommandSpec("secondary", SIGMA_CLEANUP),
            ),
            primary_command="SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./softmax 0 128 128 {secondary_ip}",
            secondary_command="SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./softmax 1 128 128 {primary_ip}",
            required_paths=(
                HostPathRequirement("primary", f"{SIGMA_TESTS_ROOT}/softmax", "executable"),
                HostPathRequirement("secondary", f"{SIGMA_TESTS_ROOT}/softmax", "executable"),
            ),
        ),
        notes=(
            "The chosen shape matches a 128-token causal-attention style softmax test.",
        ),
    ),
    "sigma_gelu_micro": BenchmarkCaseSpec(
        id="sigma_gelu_micro",
        system_id="sigma",
        workload_id="gelu_micro",
        deployment_id="sigma_cuda1_cuda2",
        display_name="SIGMA GeLU Microbenchmark",
        description="SIGMA GeLU over two hosts with N=128*3072.",
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=SIGMA_TESTS_ROOT,
            parser="sigma_gelu",
            network_scope="default_route",
            timeout_s=1800,
            start_delay_s=1.0,
            connectivity_port=42003,
            pre_run=(
                HostCommandSpec("primary", SIGMA_CLEANUP),
                HostCommandSpec("secondary", SIGMA_CLEANUP),
            ),
            primary_command="SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./gelu 0 {secondary_ip} 393216",
            secondary_command="SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./gelu 1 {primary_ip} 393216",
            required_paths=(
                HostPathRequirement("primary", f"{SIGMA_TESTS_ROOT}/gelu", "executable"),
                HostPathRequirement("secondary", f"{SIGMA_TESTS_ROOT}/gelu", "executable"),
            ),
        ),
        notes=(
            "N=393216 corresponds to the GPT2-small MLP activation shape 128x3072.",
        ),
    ),
    "sigma_layernorm_micro": BenchmarkCaseSpec(
        id="sigma_layernorm_micro",
        system_id="sigma",
        workload_id="layernorm_micro",
        deployment_id="sigma_cuda1_cuda2",
        display_name="SIGMA LayerNorm Microbenchmark",
        description="SIGMA LayerNorm over two hosts with shape H=128, W=768.",
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=SIGMA_TESTS_ROOT,
            parser="sigma_layernorm",
            network_scope="default_route",
            timeout_s=1800,
            start_delay_s=1.0,
            connectivity_port=42003,
            pre_run=(
                HostCommandSpec("primary", SIGMA_CLEANUP),
                HostCommandSpec("secondary", SIGMA_CLEANUP),
            ),
            primary_command="SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 timeout -k 5s 120s ./layernorm 0 128 768 {secondary_ip}",
            secondary_command="SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 timeout -k 5s 120s ./layernorm 1 128 768 {primary_ip}",
            required_paths=(
                HostPathRequirement("primary", f"{SIGMA_TESTS_ROOT}/layernorm", "executable"),
                HostPathRequirement("secondary", f"{SIGMA_TESTS_ROOT}/layernorm", "executable"),
            ),
        ),
        notes=(
            "The chosen shape matches 128 tokens with GPT2-small hidden size 768.",
        ),
    ),
    "sigma_gpt2_small_next_token_128": BenchmarkCaseSpec(
        id="sigma_gpt2_small_next_token_128",
        system_id="sigma",
        workload_id="gpt2_small_next_token_128",
        deployment_id="sigma_cuda1_cuda2",
        display_name="SIGMA GPT2-Small Next Token (128)",
        description="SIGMA GPT-2 next-token inference over two hosts with 128 prompt tokens, reusing cached dealer material.",
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=SIGMA_EXPERIMENT_ROOT,
            parser="sigma_gpt2",
            network_scope="default_route",
            timeout_s=7200,
            start_delay_s=2.0,
            connectivity_port=42002,
            primary_command=(
                f"SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./sigma_offline_online "
                f"gpt2 128 1 0 {SIGMA_GPT2_128_CACHE_DIR}/ {{secondary_ip}} 8"
            ),
            secondary_command=(
                f"SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./sigma_offline_online "
                f"gpt2 128 1 1 {SIGMA_GPT2_128_CACHE_DIR}/ {{primary_ip}} 8"
            ),
            pre_run=(
                HostCommandSpec("primary", SIGMA_CLEANUP),
                HostCommandSpec("secondary", SIGMA_CLEANUP),
                HostCommandSpec("primary", SIGMA_GPT2_128_CACHE_KEYGEN_PRIMARY),
                HostCommandSpec("secondary", SIGMA_GPT2_128_CACHE_KEYGEN_SECONDARY),
                HostCommandSpec("primary", "rm -f output/P0/gpt2.txt"),
                HostCommandSpec("secondary", "rm -f output/P1/gpt2.txt"),
            ),
            required_paths=(
                HostPathRequirement("primary", SIGMA_OFFLINE_ONLINE, "executable"),
                HostPathRequirement("secondary", SIGMA_OFFLINE_ONLINE, "executable"),
            ),
            collect_files=(
                CollectedFileSpec("primary", f"{SIGMA_EXPERIMENT_ROOT}/output/P0/gpt2.txt", "online.txt"),
                CollectedFileSpec("secondary", f"{SIGMA_EXPERIMENT_ROOT}/output/P1/gpt2.txt", "online.txt"),
            ),
        ),
        notes=(
            "The public Sigma tree includes `sigma_offline_online`, which separates dealer generation from the timed online run.",
            "The suite populates a persistent per-host key cache on first use and reuses it on later runs.",
            "The suite records wall-clock time and also parses the party-local online metric files.",
        ),
    ),
    "sigma_bert_base_encoder_128": BenchmarkCaseSpec(
        id="sigma_bert_base_encoder_128",
        system_id="sigma",
        workload_id="bert_base_encoder_128",
        deployment_id="sigma_cuda1_cuda2",
        display_name="SIGMA BERT-Base Encoder (128)",
        description="SIGMA BERT-base encoder-body benchmark over two hosts with 128 positions.",
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=SIGMA_EXPERIMENT_ROOT,
            parser="sigma_transformer",
            network_scope="default_route",
            timeout_s=7200,
            start_delay_s=2.0,
            connectivity_port=42012,
            pre_run=(
                HostCommandSpec("primary", SIGMA_CLEANUP),
                HostCommandSpec("secondary", SIGMA_CLEANUP),
                HostCommandSpec("primary", "rm -rf output/P0/models/bert-base-128"),
                HostCommandSpec("secondary", "rm -rf output/P1/models/bert-base-128"),
            ),
            primary_command=_with_heartbeat(
                "SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./sigma bert-base 128 0 {secondary_ip} 8",
                label="sigma bert-base p0",
            ),
            secondary_command=_with_heartbeat(
                "SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./sigma bert-base 128 1 {primary_ip} 8",
                label="sigma bert-base p1",
            ),
            required_paths=(
                HostPathRequirement("primary", f"{SIGMA_EXPERIMENT_ROOT}/sigma", "executable"),
                HostPathRequirement("secondary", f"{SIGMA_EXPERIMENT_ROOT}/sigma", "executable"),
            ),
            collect_files=(
                CollectedFileSpec("primary", f"{SIGMA_EXPERIMENT_ROOT}/output/P0/models/bert-base-128/dealer.txt", "dealer.txt"),
                CollectedFileSpec("primary", f"{SIGMA_EXPERIMENT_ROOT}/output/P0/models/bert-base-128/evaluator.txt", "evaluator.txt"),
                CollectedFileSpec("secondary", f"{SIGMA_EXPERIMENT_ROOT}/output/P1/models/bert-base-128/dealer.txt", "dealer.txt"),
                CollectedFileSpec("secondary", f"{SIGMA_EXPERIMENT_ROOT}/output/P1/models/bert-base-128/evaluator.txt", "evaluator.txt"),
            ),
        ),
    ),
    "sigma_bert_large_encoder_128": BenchmarkCaseSpec(
        id="sigma_bert_large_encoder_128",
        system_id="sigma",
        workload_id="bert_large_encoder_128",
        deployment_id="sigma_cuda1_cuda2",
        display_name="SIGMA BERT-Large Encoder (128)",
        description="SIGMA BERT-large encoder-body benchmark over two hosts with 128 positions.",
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=SIGMA_EXPERIMENT_ROOT,
            parser="sigma_transformer",
            network_scope="default_route",
            timeout_s=10800,
            start_delay_s=2.0,
            connectivity_port=42013,
            pre_run=(
                HostCommandSpec("primary", SIGMA_CLEANUP),
                HostCommandSpec("secondary", SIGMA_CLEANUP),
                HostCommandSpec("primary", "rm -rf output/P0/models/bert-large-128"),
                HostCommandSpec("secondary", "rm -rf output/P1/models/bert-large-128"),
            ),
            primary_command=_with_heartbeat(
                "SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./sigma bert-large 128 0 {secondary_ip} 8",
                label="sigma bert-large p0",
            ),
            secondary_command=_with_heartbeat(
                "SIGMA_MEMPOOL_GB=1 CUDA_VISIBLE_DEVICES=0 ./sigma bert-large 128 1 {primary_ip} 8",
                label="sigma bert-large p1",
            ),
            required_paths=(
                HostPathRequirement("primary", f"{SIGMA_EXPERIMENT_ROOT}/sigma", "executable"),
                HostPathRequirement("secondary", f"{SIGMA_EXPERIMENT_ROOT}/sigma", "executable"),
            ),
            collect_files=(
                CollectedFileSpec("primary", f"{SIGMA_EXPERIMENT_ROOT}/output/P0/models/bert-large-128/dealer.txt", "dealer.txt"),
                CollectedFileSpec("primary", f"{SIGMA_EXPERIMENT_ROOT}/output/P0/models/bert-large-128/evaluator.txt", "evaluator.txt"),
                CollectedFileSpec("secondary", f"{SIGMA_EXPERIMENT_ROOT}/output/P1/models/bert-large-128/dealer.txt", "dealer.txt"),
                CollectedFileSpec("secondary", f"{SIGMA_EXPERIMENT_ROOT}/output/P1/models/bert-large-128/evaluator.txt", "evaluator.txt"),
            ),
        ),
    ),
    "shaft_cuda1_softmax_micro": BenchmarkCaseSpec(
        id="shaft_cuda1_softmax_micro",
        system_id="shaft",
        workload_id="softmax_micro",
        deployment_id="shaft_cuda1",
        display_name="SHAFT Softmax Microbenchmark on cuda1",
        description="SHAFT softmax benchmark on cuda1 using the public local two-party script.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_UNIT_TEST_ROOT,
            parser="shaft_softmax",
            network_scope="loopback",
            timeout_s=1800,
            command=f"{SHAFT_VENV_ACTIVATE} && CUDA_VISIBLE_DEVICES=0 python run_test_softmax.py",
            required_paths=(
                HostPathRequirement("primary", SHAFT_UNIT_TEST_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_UNIT_TEST_ROOT}/run_test_softmax.py", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
    ),
    "shaft_cuda2_softmax_micro": BenchmarkCaseSpec(
        id="shaft_cuda2_softmax_micro",
        system_id="shaft",
        workload_id="softmax_micro",
        deployment_id="shaft_cuda2",
        display_name="SHAFT Softmax Microbenchmark on cuda2",
        description="SHAFT softmax benchmark on cuda2 using the public local two-party script.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_UNIT_TEST_ROOT,
            parser="shaft_softmax",
            network_scope="loopback",
            timeout_s=1800,
            command=f"{SHAFT_VENV_ACTIVATE} && CUDA_VISIBLE_DEVICES=0 python run_test_softmax.py",
            required_paths=(
                HostPathRequirement("primary", SHAFT_UNIT_TEST_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_UNIT_TEST_ROOT}/run_test_softmax.py", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
    ),
    "shaft_cuda1_gelu_micro": BenchmarkCaseSpec(
        id="shaft_cuda1_gelu_micro",
        system_id="shaft",
        workload_id="gelu_micro",
        deployment_id="shaft_cuda1",
        display_name="SHAFT GeLU Microbenchmark on cuda1",
        description="SHAFT GeLU benchmark on cuda1 using the public local two-party script.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_UNIT_TEST_ROOT,
            parser="shaft_gelu",
            network_scope="loopback",
            timeout_s=1800,
            command=f"{SHAFT_VENV_ACTIVATE} && CUDA_VISIBLE_DEVICES=0 python run_test_gelu.py",
            required_paths=(
                HostPathRequirement("primary", SHAFT_UNIT_TEST_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_UNIT_TEST_ROOT}/run_test_gelu.py", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
    ),
    "shaft_cuda2_gelu_micro": BenchmarkCaseSpec(
        id="shaft_cuda2_gelu_micro",
        system_id="shaft",
        workload_id="gelu_micro",
        deployment_id="shaft_cuda2",
        display_name="SHAFT GeLU Microbenchmark on cuda2",
        description="SHAFT GeLU benchmark on cuda2 using the public local two-party script.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_UNIT_TEST_ROOT,
            parser="shaft_gelu",
            network_scope="loopback",
            timeout_s=1800,
            command=f"{SHAFT_VENV_ACTIVATE} && CUDA_VISIBLE_DEVICES=0 python run_test_gelu.py",
            required_paths=(
                HostPathRequirement("primary", SHAFT_UNIT_TEST_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_UNIT_TEST_ROOT}/run_test_gelu.py", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
    ),
    "shaft_cuda1_layernorm_micro": BenchmarkCaseSpec(
        id="shaft_cuda1_layernorm_micro",
        system_id="shaft",
        workload_id="layernorm_micro",
        deployment_id="shaft_cuda1",
        display_name="SHAFT LayerNorm Microbenchmark on cuda1",
        description="Requested LayerNorm benchmark for SHAFT on cuda1.",
        skip_reason="Skipped: the public SHAFT artifact does not expose a standalone LayerNorm microbenchmark entrypoint.",
    ),
    "shaft_cuda2_layernorm_micro": BenchmarkCaseSpec(
        id="shaft_cuda2_layernorm_micro",
        system_id="shaft",
        workload_id="layernorm_micro",
        deployment_id="shaft_cuda2",
        display_name="SHAFT LayerNorm Microbenchmark on cuda2",
        description="Requested LayerNorm benchmark for SHAFT on cuda2.",
        skip_reason="Skipped: the public SHAFT artifact does not expose a standalone LayerNorm microbenchmark entrypoint.",
    ),
    "shaft_cuda1_gpt2_small_next_token_128": BenchmarkCaseSpec(
        id="shaft_cuda1_gpt2_small_next_token_128",
        system_id="shaft",
        workload_id="gpt2_small_next_token_128",
        deployment_id="shaft_cuda1",
        display_name="SHAFT GPT2-Small Next Token (128) on cuda1",
        description="SHAFT GPT-2 next-token inference on cuda1 using the public length-128 communication path.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_TEXT_GEN_ROOT,
            parser="shaft_gpt2",
            network_scope="loopback",
            timeout_s=7200,
            command=f"{SHAFT_VENV_ACTIVATE} && HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 bash test_gpt2_128_comm.sh",
            required_paths=(
                HostPathRequirement("primary", SHAFT_TEXT_GEN_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_GEN_ROOT}/test_gpt2_128_comm.sh", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
        notes=(
            "This suite uses the communication-mode script so localhost tc shaping is actually exercised.",
            "The runner records wall-clock runtime even if the script does not print a dedicated end-to-end time line.",
        ),
    ),
    "shaft_cuda2_gpt2_small_next_token_128": BenchmarkCaseSpec(
        id="shaft_cuda2_gpt2_small_next_token_128",
        system_id="shaft",
        workload_id="gpt2_small_next_token_128",
        deployment_id="shaft_cuda2",
        display_name="SHAFT GPT2-Small Next Token (128) on cuda2",
        description="SHAFT GPT-2 next-token inference on cuda2 using the public length-128 communication path.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_TEXT_GEN_ROOT,
            parser="shaft_gpt2",
            network_scope="loopback",
            timeout_s=7200,
            command=f"{SHAFT_VENV_ACTIVATE} && HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 bash test_gpt2_128_comm.sh",
            required_paths=(
                HostPathRequirement("primary", SHAFT_TEXT_GEN_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_GEN_ROOT}/test_gpt2_128_comm.sh", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
        notes=(
            "This suite uses the communication-mode script so localhost tc shaping is actually exercised.",
            "The runner records wall-clock runtime even if the script does not print a dedicated end-to-end time line.",
        ),
    ),
    "shaft_bert_base_encoder_128": BenchmarkCaseSpec(
        id="shaft_bert_base_encoder_128",
        system_id="shaft",
        workload_id="bert_base_encoder_128",
        deployment_id="shaft_cuda1",
        display_name="SHAFT BERT-Base Encoder (128)",
        description="SHAFT BERT-base model-cost benchmark using the public QNLI computation and communication scripts on one host.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_TEXT_CLASS_ROOT,
            parser="shaft_bert",
            network_scope="loopback",
            timeout_s=14400,
            pre_run=(
                HostCommandSpec("primary", SHAFT_CLEANUP),
                HostCommandSpec("primary", SHAFT_TASK_DEPS),
            ),
            command=f"{SHAFT_VENV_ACTIVATE} && HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 bash test_bert_base_128_comp.sh && HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 bash test_bert_base_128_comm.sh",
            required_paths=(
                HostPathRequirement("primary", SHAFT_TEXT_CLASS_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_CLASS_ROOT}/test_bert_base_128_comp.sh", "file"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_CLASS_ROOT}/test_bert_base_128_comm.sh", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
        notes=(
            "The headline timing should be derived from SHAFT's own formula using the reported comp time, communication, and rounds under the selected network profile.",
        ),
    ),
    "shaft_bert_large_encoder_128": BenchmarkCaseSpec(
        id="shaft_bert_large_encoder_128",
        system_id="shaft",
        workload_id="bert_large_encoder_128",
        deployment_id="shaft_cuda1",
        display_name="SHAFT BERT-Large Encoder (128)",
        description="SHAFT BERT-large model-cost benchmark using the public QNLI computation and communication scripts on one host.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_TEXT_CLASS_ROOT,
            parser="shaft_bert",
            network_scope="loopback",
            timeout_s=21600,
            pre_run=(
                HostCommandSpec("primary", SHAFT_CLEANUP),
                HostCommandSpec("primary", SHAFT_TASK_DEPS),
            ),
            command=f"{SHAFT_VENV_ACTIVATE} && HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 bash test_bert_large_128_comp.sh && HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 bash test_bert_large_128_comm.sh",
            required_paths=(
                HostPathRequirement("primary", SHAFT_TEXT_CLASS_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_CLASS_ROOT}/test_bert_large_128_comp.sh", "file"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_CLASS_ROOT}/test_bert_large_128_comm.sh", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
        notes=(
            "The headline timing should be derived from SHAFT's own formula using the reported comp time, communication, and rounds under the selected network profile.",
        ),
    ),
    "shaft_bert_base_sst2": BenchmarkCaseSpec(
        id="shaft_bert_base_sst2",
        system_id="shaft",
        workload_id="bert_base_sst2",
        deployment_id="shaft_cuda2",
        display_name="SHAFT BERT-base SST-2 Accuracy",
        description="SHAFT BERT-base private SST-2 accuracy using the public artifact script on one host.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_TEXT_CLASS_ROOT,
            parser="eval_accuracy_json",
            network_scope="none",
            timeout_s=43200,
            pre_run=(
                HostCommandSpec("primary", SHAFT_CLEANUP),
                HostCommandSpec("primary", SHAFT_TASK_DEPS),
            ),
            command=(
                f"{SHAFT_VENV_ACTIVATE} && HF_HUB_DISABLE_XET=1 rm -rf {SHAFT_TEXT_CLASS_ROOT}/eval_private/sst2 && "
                "HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=0 python run_glue_private.py "
                "--model_name_or_path andeskyl/bert-base-cased-sst2 "
                "--task_name sst2 "
                "--max_length 128 "
                "--acc "
                "--per_device_eval_batch_size 2 "
                "--output_dir eval_private/sst2/"
            ),
            required_paths=(
                HostPathRequirement("primary", SHAFT_TEXT_CLASS_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_CLASS_ROOT}/test_bert_base_acc.sh", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
            collect_files=(
                CollectedFileSpec("primary", f"{SHAFT_TEXT_CLASS_ROOT}/eval_private/sst2/all_results.json", "accuracy.json"),
            ),
        ),
        notes=(
            "This case uses SHAFT's released private SST-2 evaluation path for BERT-base.",
            "The batch size is kept at 2 on the current 48 GB hosts to avoid CrypTen triple-generation OOMs during the embedding matmul.",
        ),
    ),
}


def _build_sigma_gpt2_case(*, seq_len: int) -> BenchmarkCaseSpec:
    cache_dir = SIGMA_GPT2_64_CACHE_DIR if int(seq_len) == 64 else SIGMA_GPT2_128_CACHE_DIR
    keygen_primary = SIGMA_GPT2_64_CACHE_KEYGEN_PRIMARY if int(seq_len) == 64 else SIGMA_GPT2_128_CACHE_KEYGEN_PRIMARY
    keygen_secondary = SIGMA_GPT2_64_CACHE_KEYGEN_SECONDARY if int(seq_len) == 64 else SIGMA_GPT2_128_CACHE_KEYGEN_SECONDARY
    mempool_gb = _sigma_gpt2_mempool_gb(int(seq_len))
    use_direct_sigma = int(seq_len) >= 64
    sigma_primary_command = (
        f"SIGMA_MEMPOOL_GB={int(mempool_gb)} CUDA_VISIBLE_DEVICES=0 "
        + (
            f"./sigma gpt2 {int(seq_len)} 0 {{secondary_ip}} 64"
            if use_direct_sigma
            else f"./sigma_offline_online gpt2 {int(seq_len)} 1 0 {cache_dir}/ {{secondary_ip}} 8"
        )
    )
    sigma_secondary_command = (
        f"SIGMA_MEMPOOL_GB={int(mempool_gb)} CUDA_VISIBLE_DEVICES=0 "
        + (
            f"./sigma gpt2 {int(seq_len)} 1 {{primary_ip}} 64"
            if use_direct_sigma
            else f"./sigma_offline_online gpt2 {int(seq_len)} 1 1 {cache_dir}/ {{primary_ip}} 8"
        )
    )
    if use_direct_sigma:
        sigma_primary_command = _with_heartbeat(sigma_primary_command, label=f"sigma gpt2 {int(seq_len)} p0")
        sigma_secondary_command = _with_heartbeat(sigma_secondary_command, label=f"sigma gpt2 {int(seq_len)} p1")
    out_dir0 = f"{SIGMA_EXPERIMENT_ROOT}/output/P0/models/gpt2-{int(seq_len)}"
    out_dir1 = f"{SIGMA_EXPERIMENT_ROOT}/output/P1/models/gpt2-{int(seq_len)}"
    return BenchmarkCaseSpec(
        id=f"sigma_gpt2_small_next_token_{int(seq_len)}",
        system_id="sigma",
        workload_id=f"gpt2_small_next_token_{int(seq_len)}",
        deployment_id="sigma_cuda1_cuda2",
        display_name=f"SIGMA GPT2-Small Next Token ({int(seq_len)})",
        description=f"SIGMA GPT-2 next-token inference over two hosts with {int(seq_len)} prompt tokens, reusing cached dealer material.",
        execution=RemoteExecutionSpec(
            mode="two_host_pair",
            cwd=SIGMA_EXPERIMENT_ROOT,
            parser="sigma_gpt2",
            network_scope="default_route",
            timeout_s=7200,
            start_delay_s=2.0,
            connectivity_port=42002,
            primary_command=sigma_primary_command,
            secondary_command=sigma_secondary_command,
            pre_run=(
                HostCommandSpec("primary", SIGMA_CLEANUP),
                HostCommandSpec("secondary", SIGMA_CLEANUP),
                *(() if use_direct_sigma else (
                    HostCommandSpec("primary", keygen_primary),
                    HostCommandSpec("secondary", keygen_secondary),
                )),
                HostCommandSpec(
                    "primary",
                    "rm -f output/P0/gpt2.txt "
                    + (f"&& rm -rf {out_dir0}" if use_direct_sigma else ""),
                ),
                HostCommandSpec(
                    "secondary",
                    "rm -f output/P1/gpt2.txt "
                    + (f"&& rm -rf {out_dir1}" if use_direct_sigma else ""),
                ),
            ),
            required_paths=(
                HostPathRequirement("primary", f"{SIGMA_EXPERIMENT_ROOT}/{'sigma' if use_direct_sigma else 'sigma_offline_online'}", "executable"),
                HostPathRequirement("secondary", f"{SIGMA_EXPERIMENT_ROOT}/{'sigma' if use_direct_sigma else 'sigma_offline_online'}", "executable"),
            ),
            collect_files=(
                *(
                    (
                        CollectedFileSpec("primary", f"{out_dir0}/dealer.txt", "dealer.txt"),
                        CollectedFileSpec("primary", f"{out_dir0}/evaluator.txt", "evaluator.txt"),
                        CollectedFileSpec("secondary", f"{out_dir1}/dealer.txt", "dealer.txt"),
                        CollectedFileSpec("secondary", f"{out_dir1}/evaluator.txt", "evaluator.txt"),
                    )
                    if use_direct_sigma
                    else (
                        CollectedFileSpec("primary", f"{SIGMA_EXPERIMENT_ROOT}/output/P0/gpt2.txt", "online.txt"),
                        CollectedFileSpec("secondary", f"{SIGMA_EXPERIMENT_ROOT}/output/P1/gpt2.txt", "online.txt"),
                    )
                ),
            ),
        ),
        notes=(
            *(
                (
                    "The GPT2 timing cases use the direct `./sigma gpt2` entrypoint so the suite can collect dealer and evaluator timing reports separately.",
                )
                if use_direct_sigma
                else (
                    "The suite populates a persistent per-host key cache on first use and reuses it on later runs.",
                )
            ),
            "The suite records wall-clock time and also parses the party-local metric files.",
        ),
    )


def _build_shaft_gpt2_case(*, host_id: str, seq_len: int) -> BenchmarkCaseSpec:
    alloc_conf = ""
    if int(seq_len) >= 128:
        alloc_conf = "PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 "
    return BenchmarkCaseSpec(
        id=f"shaft_gpt2_small_next_token_{int(seq_len)}",
        system_id="shaft",
        workload_id=f"gpt2_small_next_token_{int(seq_len)}",
        deployment_id=f"shaft_{str(host_id)}",
        display_name=f"SHAFT GPT2-Small Next Token ({int(seq_len)})",
        description=f"SHAFT GPT-2 next-token inference using the public computation and communication scripts on one host.",
        execution=RemoteExecutionSpec(
            mode="single_host_command",
            cwd=SHAFT_TEXT_GEN_ROOT,
            parser="shaft_gpt2",
            network_scope="loopback",
            timeout_s=7200,
            pre_run=(
                HostCommandSpec("primary", SHAFT_CLEANUP),
            ),
            command=f"{SHAFT_VENV_ACTIVATE} && HF_HUB_DISABLE_XET=1 {alloc_conf}CUDA_VISIBLE_DEVICES=0 bash test_gpt2_{int(seq_len)}_comp.sh && HF_HUB_DISABLE_XET=1 {alloc_conf}CUDA_VISIBLE_DEVICES=0 bash test_gpt2_{int(seq_len)}_comm.sh",
            required_paths=(
                HostPathRequirement("primary", SHAFT_TEXT_GEN_ROOT, "dir"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_GEN_ROOT}/test_gpt2_{int(seq_len)}_comp.sh", "file"),
                HostPathRequirement("primary", f"{SHAFT_TEXT_GEN_ROOT}/test_gpt2_{int(seq_len)}_comm.sh", "file"),
                HostPathRequirement("primary", "/home/ec2-user/env/shaft/bin/activate", "file"),
            ),
        ),
        notes=(
            "The headline timing should be derived from SHAFT's own formula using the reported comp time, communication, and rounds under the selected network profile.",
        ),
    )


for _tau_case_cfg in PAPER_GPT2_TIMING_CASES:
    _case = _build_tau_gpt2_case(_tau_case_cfg)
    CASES[_case.id] = _case

_tau_multiparty_case = _build_tau_gpt2_multiparty_case()
CASES[_tau_multiparty_case.id] = _tau_multiparty_case

for _tau_case_cfg in PAPER_BERT_TIMING_CASES:
    _case = _build_tau_bert_case(_tau_case_cfg)
    CASES[_case.id] = _case

for _accuracy_case_cfg in PAPER_ACCURACY_CASES:
    if _accuracy_case_cfg.kind == "bert_sst2":
        _case = _build_tau_bert_sst2_case(_accuracy_case_cfg)
    else:
        _case = _build_tau_lambada_case(_accuracy_case_cfg)
    CASES[_case.id] = _case

for _sigma_seq_len in (64, 128):
    _case = _build_sigma_gpt2_case(seq_len=_sigma_seq_len)
    CASES[_case.id] = _case

for _shaft_seq_len in (64, 128):
    _shaft_host = "cuda1" if int(_shaft_seq_len) <= 64 else "cuda2"
    _case = _build_shaft_gpt2_case(host_id=_shaft_host, seq_len=_shaft_seq_len)
    CASES[_case.id] = _case


DEFAULT_NETWORK_PROFILE_ID = "latency_0p5ms_rate_3gbps"
DEFAULT_SYSTEM_IDS = tuple(SYSTEMS)
DEFAULT_WORKLOAD_IDS = tuple(WORKLOADS)
DEFAULT_DEPLOYMENT_IDS = tuple(DEPLOYMENTS)
DEFAULT_CASE_IDS = tuple(CASES)
