from __future__ import annotations

import queue
import shutil
import os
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
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(ROOT / "CrypTen"))
    import crypten  # type: ignore
    from crypten.config import cfg  # type: ignore
import torch

from real_mpc_code.offline_dealer import OfflineDealer
from real_mpc_code.radix_softmax import (
    RealRadixSoftmaxConfig,
    pi_active_radix_softmax_causal_square,
    pi_radix_softmax,
    pi_radix_softmax_causal_square,
    preload_active_radix_softmax,
    preload_radix_softmax,
)
from real_mpc_code.runtime import PreprocCache, RealMPCSession


class RealRadixSoftmaxTest(unittest.TestCase):
    WORLD_SIZE = 2

    def setUp(self) -> None:
        super().setUp()
        if threading.current_thread() != threading.main_thread():
            return
        self.exception_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="real-radix-softmax-"))
        self.config = RealRadixSoftmaxConfig.default(device="cpu")
        base = torch.linspace(-6.0, 6.0, 128, dtype=torch.float32)
        ripple = 0.25 * torch.sin(torch.linspace(0.0, 3.14159 * 4.0, 128, dtype=torch.float32))
        self.rows_plain = (base + ripple).view(1, 1, 128)
        self.rows_encoded = torch.round(self.rows_plain * (1 << 12)).to(torch.int64)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=12, total_bits=52, seed=2026)
        dealer.add_shared_tensor("input/rows", self.rows_encoded, ring_bits=52)
        preload_radix_softmax(dealer, shape=tuple(self.rows_encoded.shape), config=self.config, prefix="softmax")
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
            rows = session.share_from_cache("input/rows", frac_bits=12, ring_bits=52, name="rows", count_preproc=False)
            out = pi_radix_softmax(session, rows, config=self.config, prefix="softmax", name="softmax")
            report = session.cost_report()
            revealed = out.reveal_encoded()
            self.result_queue.put((rank, revealed.cpu(), report))
        except Exception:
            self.exception_queue.put(sys.exc_info())

    def test_real_radix_softmax_matches_plain_reference(self) -> None:
        for thread in self.threads:
            thread.join()
        if not self.exception_queue.empty():
            exc_type, exc, tb = self.exception_queue.get()
            raise exc.with_traceback(tb)

        results = [self.result_queue.get() for _ in range(self.WORLD_SIZE)]
        results.sort(key=lambda item: item[0])
        revealed = results[0][1]
        report = results[0][2]
        expected = self.config.plain_protocol.row_softmax_encoded(self.rows_encoded)

        # The low-storage carry path can shift fixed-point rounding by one encoded unit.
        self.assertLessEqual(int((revealed - expected).abs().max().item()), 1)
        self.assertEqual(report["online_rounds"], 32)
        self.assertEqual(report["online_bits_per_party"], 78965)
        self.assertEqual(report["preproc_storage_bits_per_party"], 1411048)


class RealRadixSoftmaxCausalSquareTest(unittest.TestCase):
    WORLD_SIZE = 2

    def setUp(self) -> None:
        super().setUp()
        if threading.current_thread() != threading.main_thread():
            return
        self.exception_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="real-radix-softmax-square-"))
        self.config = RealRadixSoftmaxConfig.default(device="cpu")
        gen = torch.Generator(device="cpu")
        gen.manual_seed(7)
        self.scores_plain = 2.0 * torch.randn((1, 2, 6, 6), generator=gen, dtype=torch.float32)
        self.scores_encoded = torch.round(self.scores_plain * (1 << 12)).to(torch.int64)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=12, total_bits=52, seed=2027)
        dealer.add_shared_tensor("input/scores", self.scores_encoded, ring_bits=52)
        preload_radix_softmax(dealer, shape=tuple(self.scores_encoded.shape), config=self.config, prefix="softmax_square")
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
            scores = session.share_from_cache("input/scores", frac_bits=12, ring_bits=52, name="scores", count_preproc=False)
            out = pi_radix_softmax_causal_square(session, scores, config=self.config, prefix="softmax_square", name="softmax_square")
            report = session.cost_report()
            revealed = out.reveal_encoded()
            self.result_queue.put((rank, revealed.cpu(), report))
        except Exception:
            self.exception_queue.put(sys.exc_info())

    def test_real_radix_softmax_causal_square_matches_plain_reference(self) -> None:
        for thread in self.threads:
            thread.join()
        if not self.exception_queue.empty():
            exc_type, exc, tb = self.exception_queue.get()
            raise exc.with_traceback(tb)

        results = [self.result_queue.get() for _ in range(self.WORLD_SIZE)]
        results.sort(key=lambda item: item[0])
        revealed = results[0][1]
        expected = torch.zeros_like(self.scores_encoded)
        seq_len = self.scores_encoded.shape[-1]
        for idx in range(seq_len):
            expected[:, :, idx, : idx + 1] = self.config.plain_protocol.row_softmax_encoded(self.scores_encoded[:, :, idx, : idx + 1])

        # Short causal rows are more sensitive to the same encoded-unit rounding.
        self.assertLessEqual(int((revealed - expected).abs().max().item()), 2)


class RealRadixSoftmaxActiveCausalPackedTest(unittest.TestCase):
    WORLD_SIZE = 2

    def setUp(self) -> None:
        super().setUp()
        if threading.current_thread() != threading.main_thread():
            return
        self.previous_packed = os.environ.get("ACTFUNCTION_CAUSAL_PACKED_ATTENTION")
        self.previous_softmax = os.environ.get("ACTFUNCTION_SOFTMAX_MODE")
        os.environ["ACTFUNCTION_CAUSAL_PACKED_ATTENTION"] = "1"
        os.environ["ACTFUNCTION_SOFTMAX_MODE"] = "baseline"
        self.exception_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="real-radix-softmax-active-packed-"))
        self.config = RealRadixSoftmaxConfig.default(device="cpu")
        gen = torch.Generator(device="cpu")
        gen.manual_seed(17)
        self.scores_plain = 2.0 * torch.randn((1, 2, 6, 6), generator=gen, dtype=torch.float32)
        self.scores_encoded = torch.round(self.scores_plain * (1 << 12)).to(torch.int64)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=12, total_bits=52, seed=2028)
        dealer.add_shared_tensor("input/scores", self.scores_encoded, ring_bits=52)
        preload_active_radix_softmax(dealer, shape=tuple(self.scores_encoded.shape), config=self.config, prefix="softmax_square")
        dealer.save(self.tmpdir)

        self.threads = [Thread(target=self._run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
        for thread in self.threads:
            thread.start()

    def tearDown(self) -> None:
        if threading.current_thread() == threading.main_thread():
            for thread in getattr(self, "threads", []):
                thread.join()
            shutil.rmtree(getattr(self, "tmpdir", Path(".")), ignore_errors=True)
            if getattr(self, "previous_packed", None) is None:
                os.environ.pop("ACTFUNCTION_CAUSAL_PACKED_ATTENTION", None)
            else:
                os.environ["ACTFUNCTION_CAUSAL_PACKED_ATTENTION"] = self.previous_packed
            if getattr(self, "previous_softmax", None) is None:
                os.environ.pop("ACTFUNCTION_SOFTMAX_MODE", None)
            else:
                os.environ["ACTFUNCTION_SOFTMAX_MODE"] = self.previous_softmax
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
            scores = session.share_from_cache("input/scores", frac_bits=12, ring_bits=52, name="scores", count_preproc=False)
            out = pi_active_radix_softmax_causal_square(session, scores, config=self.config, prefix="softmax_square", name="softmax_square")
            report = session.cost_report()
            revealed = out.reveal_encoded()
            self.result_queue.put((rank, revealed.cpu(), report))
        except Exception:
            self.exception_queue.put(sys.exc_info())

    def test_active_causal_packed_softmax_matches_plain_reference(self) -> None:
        for thread in self.threads:
            thread.join()
        if not self.exception_queue.empty():
            exc_type, exc, tb = self.exception_queue.get()
            raise exc.with_traceback(tb)

        results = [self.result_queue.get() for _ in range(self.WORLD_SIZE)]
        results.sort(key=lambda item: item[0])
        revealed = results[0][1]
        expected = torch.zeros_like(self.scores_encoded)
        seq_len = self.scores_encoded.shape[-1]
        for idx in range(seq_len):
            expected[:, :, idx, : idx + 1] = self.config.plain_protocol.row_softmax_encoded(self.scores_encoded[:, :, idx, : idx + 1])

        self.assertLessEqual(int((revealed - expected).abs().max().item()), 2)


if __name__ == "__main__":
    unittest.main()
