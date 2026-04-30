from __future__ import annotations

import csv
import os
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist

from real_mpc_code.crypten_compat import comm


def json_default(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_distributed_backend(device: torch.device, requested: str) -> str:
    if requested != "auto":
        return str(requested)
    return "nccl" if device.type == "cuda" else "gloo"


def configure_distributed_env(*, rank: int, world_size: int, rendezvous: str, backend: str) -> None:
    os.environ["WORLD_SIZE"] = str(int(world_size))
    os.environ["RANK"] = str(int(rank))
    os.environ["RENDEZVOUS"] = str(rendezvous)
    os.environ["DISTRIBUTED_BACKEND"] = str(backend)


def _cuda_exclusivity_enforced() -> bool:
    return os.environ.get("ACTFUNCTION_ALLOW_SHARED_GPU", "0").strip().lower() in {"0", "false", "no", ""}


def ensure_exclusive_cuda_device(device: torch.device) -> None:
    if device.type != "cuda" or not _cuda_exclusivity_enforced():
        return
    gpu_index = int(device.index) if device.index is not None else int(torch.cuda.current_device())
    try:
        gpu_rows = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        gpu_uuid = None
        for row in csv.reader(gpu_rows):
            if len(row) < 2:
                continue
            if int(row[0].strip()) == gpu_index:
                gpu_uuid = row[1].strip()
                break
        if gpu_uuid is None:
            return
        app_rows = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return
    current_pid = os.getpid()
    contenders: list[str] = []
    for row in csv.reader(app_rows):
        if len(row) < 4:
            continue
        row_gpu_uuid = row[0].strip()
        try:
            row_pid = int(row[1].strip())
        except ValueError:
            continue
        if row_gpu_uuid != gpu_uuid or row_pid == current_pid:
            continue
        process_name = row[2].strip()
        used_memory = row[3].strip()
        contenders.append(f"pid={row_pid} mem={used_memory}MiB cmd={process_name}")
    if contenders:
        joined = "; ".join(contenders)
        raise RuntimeError(
            "selected CUDA device already has another compute process attached; "
            "clear the GPU or set ACTFUNCTION_ALLOW_SHARED_GPU=1 to override. "
            f"device=cuda:{gpu_index} contenders=[{joined}]"
        )


def distributed_barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        # Benchmark-only synchronization should not pollute CrypTen protocol counters.
        dist.barrier(group=getattr(comm.get(), "main_group", None))


def gather_rank_times(elapsed_s: float, *, device: torch.device) -> list[float]:
    if not dist.is_available() or not dist.is_initialized():
        return [float(elapsed_s)]
    backend = str(dist.get_backend()).lower()
    gather_device = device
    if device.type == "cuda" and backend != "nccl":
        gather_device = torch.device("cpu")
    payload = torch.tensor([float(elapsed_s)], dtype=torch.float64, device=gather_device)
    gathered = [torch.empty_like(payload) for _ in range(int(comm.get().get_world_size()))]
    dist.all_gather(gathered, payload, group=getattr(comm.get(), "main_group", None))
    return [float(item.item()) for item in gathered]
