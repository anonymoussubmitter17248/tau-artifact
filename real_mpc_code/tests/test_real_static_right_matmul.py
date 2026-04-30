from __future__ import annotations

import queue
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from threading import Thread

try:
    import crypten
    from crypten.config import cfg
except ModuleNotFoundError:  # pragma: no cover
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "CrypTen"))
    import crypten  # type: ignore
    from crypten.config import cfg  # type: ignore
import torch

from real_mpc_code.offline_dealer import OfflineDealer
from real_mpc_code.runtime import PreprocCache, RealMPCSession


class RealStaticRightMatmulTest(unittest.TestCase):
    WORLD_SIZE = 2
    RING_BITS = 56

    def setUp(self) -> None:
        super().setUp()
        if threading.current_thread() != threading.main_thread():
            return
        self.exception_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="real-static-right-"))
        self.left_plain = torch.tensor([[7, -3, 5], [2, 4, -1]], dtype=torch.int64)
        self.right_plain = torch.tensor([[6, 1], [-2, 3], [4, -5]], dtype=torch.int64)
        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=0, total_bits=self.RING_BITS, seed=111)
        dealer.add_shared_tensor("input/left", self.left_plain, ring_bits=self.RING_BITS)
        dealer.add_shared_tensor("model/right", self.right_plain, ring_bits=self.RING_BITS)
        dealer.add_matmul_triple(
            "matmul",
            left_shape=tuple(self.left_plain.shape),
            right_shape=tuple(self.right_plain.shape),
            ring_bits=self.RING_BITS,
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
                frac_bits=0,
                total_bits=self.RING_BITS,
                preproc_cache=PreprocCache.load(self.tmpdir, rank),
                truncation_mode="local",
            )
            left = session.share_from_cache("input/left", frac_bits=0, ring_bits=self.RING_BITS, count_preproc=False)
            right = session.share_from_cache("model/right", frac_bits=0, ring_bits=self.RING_BITS, count_preproc=False)
            session.prepare_static_right_matmul_preproc(right, preproc_key="matmul")
            session.release_preproc(prefixes=("matmul",), clear_cuda_cache=False)
            session.prepare_static_right_matmul_preproc(preproc_key="matmul")
            offline_report = session.cost_report()
            session.reset_online_stats()
            out = session.matmul_raw_from_preproc_static_right(left, preproc_key="matmul")
            online_report = session.cost_report()
            revealed = out.reveal_encoded()
            self.result_queue.put((rank, revealed.cpu(), offline_report, online_report))
        except Exception:
            self.exception_queue.put(sys.exc_info())

    def test_static_right_matmul_matches_and_shifts_accounting(self) -> None:
        for thread in self.threads:
            thread.join()
        if not self.exception_queue.empty():
            exc_type, exc, tb = self.exception_queue.get()
            raise exc.with_traceback(tb)

        results = [self.result_queue.get() for _ in range(self.WORLD_SIZE)]
        results.sort(key=lambda item: item[0])
        revealed = results[0][1]
        offline_report = results[0][2]
        online_report = results[0][3]

        expected = torch.matmul(self.left_plain, self.right_plain)
        self.assertTrue(torch.equal(revealed, expected))

        left_numel = int(self.left_plain.numel())
        right_numel = int(self.right_plain.numel())
        out_numel = int(expected.numel())
        self.assertEqual(
            int(offline_report["preproc_communication_bits_per_party"]),
            right_numel * self.RING_BITS,
        )
        self.assertEqual(
            int(offline_report["preproc_logical_bits_per_party"]),
            (left_numel + (2 * right_numel) + out_numel) * self.RING_BITS,
        )
        self.assertEqual(int(online_report["online_rounds"]), 1)
        self.assertEqual(
            int(online_report["online_bits_per_party"]),
            left_numel * self.RING_BITS,
        )


if __name__ == "__main__":
    unittest.main()
