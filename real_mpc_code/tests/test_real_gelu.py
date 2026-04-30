from __future__ import annotations

import queue
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[2]

try:
    import crypten
    from crypten.config import cfg
except ModuleNotFoundError:  # pragma: no cover - local vendored CrypTen fallback
    sys.path.insert(0, str(ROOT / "CrypTen"))
    import crypten  # type: ignore
    from crypten.config import cfg  # type: ignore
import torch

from real_mpc_code.offline_dealer import OfflineDealer
from real_mpc_code.protocols import (
    load_selected_gelu_config,
    pi_gelu_selected_q5_k6,
    preload_selected_gelu_q5_k6,
)
from real_mpc_code.reference import eval_quantized_centered_quadratic_gelu
from real_mpc_code.runtime import PreprocCache, RealMPCSession

RESEARCH = ROOT / "research_exploration"


class RealGELUMultiThreadTest(unittest.TestCase):
    WORLD_SIZE = 2

    def setUp(self) -> None:
        super().setUp()
        if threading.current_thread() != threading.main_thread():
            return
        self.exception_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-gelu-"))

        self.gelu_config = load_selected_gelu_config(RESEARCH / "selected_quantized_quadratic_gelu_targets.json")
        self.x_plain = torch.tensor(
            [[[-3.75, -2.125, -0.5, 0.0, 0.75, 1.5, 3.25]]],
            dtype=torch.float32,
        )
        self.x_encoded = torch.round(self.x_plain * (1 << 12)).to(torch.int64)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=12, total_bits=52, seed=1337)
        dealer.add_shared_tensor("input/x", self.x_encoded, ring_bits=52)
        preload_selected_gelu_q5_k6(
            dealer,
            shape=tuple(self.x_encoded.shape),
            gelu_config=self.gelu_config,
            prefix="gelu",
            ring_bits=52,
            frac_bits=12,
        )
        dealer.save(self.tmpdir)

        self.threads = [Thread(target=self._run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
        for thread in self.threads:
            thread.start()

    def tearDown(self) -> None:
        if threading.current_thread() == threading.main_thread():
            for thread in getattr(self, "threads", []):
                thread.join()
            shutil.rmtree(getattr(self, "tmpdir", Path(".")), ignore_errors=True)
        super().tearDown()

    def _run_party(self, rank: int) -> None:
        try:
            cfg.communicator.verbose = True
            crypten.init_thread(rank, self.WORLD_SIZE)
            session = RealMPCSession(
                frac_bits=12,
                total_bits=52,
                preproc_cache=PreprocCache.load(self.tmpdir, rank),
                truncation_mode="exact",
            )
            x = session.share_from_cache("input/x", frac_bits=12, ring_bits=52, name="x", count_preproc=False)
            out = pi_gelu_selected_q5_k6(session, x, gelu_config=self.gelu_config, prefix="gelu", name="gelu")
            report = session.cost_report()
            revealed = out.reveal_encoded()
            self.result_queue.put((rank, revealed.cpu(), report))
        except Exception:
            self.exception_queue.put(sys.exc_info())

    def test_selected_gelu_matches_reference_and_cost(self) -> None:
        for thread in self.threads:
            thread.join()
        if not self.exception_queue.empty():
            exc_type, exc, tb = self.exception_queue.get()
            raise exc.with_traceback(tb)

        results = [self.result_queue.get() for _ in range(self.WORLD_SIZE)]
        results.sort(key=lambda item: item[0])
        revealed = results[0][1]
        report = results[0][2]

        expected = eval_quantized_centered_quadratic_gelu(
            self.x_encoded,
            gelu_config=self.gelu_config,
            total_bits=52,
        )
        numel = int(self.x_encoded.numel())

        self.assertTrue(torch.equal(revealed, expected))
        self.assertEqual(report["online_rounds"], 7)
        self.assertEqual(report["online_bits_per_party"], 217 * numel)
        self.assertEqual(report["preproc_storage_bits_per_party"], 3360 * numel)


if __name__ == "__main__":
    unittest.main()
