from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.distributed as dist


ROOT = Path(__file__).resolve().parents[1]
VENDORED_CRYPTEN = ROOT / "CrypTen"
if VENDORED_CRYPTEN.exists():
    sys.path.insert(0, str(VENDORED_CRYPTEN))

import crypten  # type: ignore
import crypten.communicator as comm  # type: ignore
from crypten.config import cfg as crypten_cfg  # type: ignore
from crypten.cuda import CUDALongTensor  # type: ignore


def _patch_nccl_seed_sync() -> None:
    if getattr(crypten, "_real_mpc_nccl_seed_patch", False):
        return

    def _sync_seeds(next_seed, local_seed, global_seed):
        backend = str(getattr(comm.get(), "distributed_backend", "")).lower()
        if backend == "nccl" and torch.cuda.is_available():
            seed_sync_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        else:
            seed_sync_device = torch.device("cpu")

        next_seed = next_seed.to(device=seed_sync_device, dtype=torch.long)
        global_seed = global_seed.to(device=seed_sync_device, dtype=torch.long)
        prev_seed = torch.zeros(1, dtype=torch.long, device=seed_sync_device)

        world_size = comm.get().get_world_size()
        rank = comm.get().get_rank()
        if world_size >= 2:
            next_rank = (rank + 1) % world_size
            prev_rank = (next_rank - 2) % world_size
            if backend == "nccl":
                gathered = [torch.zeros_like(next_seed) for _ in range(world_size)]
                dist.all_gather(gathered, next_seed, group=comm.get().main_group)
                prev_seed = gathered[prev_rank]
            else:
                req0 = comm.get().isend(next_seed, next_rank)
                req1 = comm.get().irecv(prev_seed, src=prev_rank)
                req0.wait()
                req1.wait()
        else:
            prev_seed = next_seed

        prev_seed_value = prev_seed.item()
        next_seed_value = next_seed.item()
        global_seed_value = comm.get().broadcast(global_seed, 0).item()

        for device in crypten.generators["prev"].keys():
            crypten.generators["prev"][device].manual_seed(prev_seed_value)
            crypten.generators["next"][device].manual_seed(next_seed_value)
            crypten.generators["local"][device].manual_seed(local_seed)
            crypten.generators["global"][device].manual_seed(global_seed_value)

    crypten._sync_seeds = _sync_seeds
    crypten._real_mpc_nccl_seed_patch = True


_patch_nccl_seed_sync()


__all__ = [
    "CUDALongTensor",
    "comm",
    "crypten",
    "crypten_cfg",
]
