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
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(ROOT / "CrypTen"))
    import crypten  # type: ignore
    from crypten.config import cfg  # type: ignore
import torch

from real_mpc_code.offline_dealer import OfflineDealer
from real_mpc_code.protocols import pi_truncate_mode_aware
from real_mpc_code.runtime import PreprocCache, RealMPCSession, ars_shift, wrap_signed


def _reset_crypten_thread_state() -> None:
    try:
        crypten.uninit()
    except Exception:
        pass


class RealTruncationModesTest(unittest.TestCase):
    def _run_mul_public_mode(
        self,
        *,
        mode: str,
        world_size: int,
    ) -> tuple[torch.Tensor, dict]:
        tmpdir = Path(tempfile.mkdtemp(prefix=f"real-mpc-trunc-{mode}-"))
        exception_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        x_plain = torch.tensor([[-1.75, -0.5, 0.0], [0.75, 1.25, 2.5]], dtype=torch.float32)
        x_encoded = torch.round(x_plain * (1 << 12)).to(torch.int64)
        const_encoded = int(round(1.5 * (1 << 12)))

        dealer = OfflineDealer(world_size=world_size, frac_bits=12, total_bits=52, seed=20260405)
        dealer.add_shared_tensor("input/x", x_encoded, ring_bits=52)
        dealer.add_ltrand_preproc(
            "mul",
            tuple(x_encoded.shape),
            input_ring_bits=52,
            trunc_bits=12,
            digit_bits=6,
            output_ring_bits=52,
            small_ltz_use_b2a=False,
        )
        dealer.add_prob_trunc_preproc(
            "mul/prob",
            tuple(x_encoded.shape),
            ring_bits=52,
            trunc_bits=12,
        )
        dealer.save(tmpdir)
        _reset_crypten_thread_state()

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, world_size)
                session = RealMPCSession(
                    frac_bits=12,
                    total_bits=52,
                    preproc_cache=PreprocCache.load(tmpdir, rank),
                    truncation_mode=mode,
                )
                x = session.share_from_cache("input/x", frac_bits=12, ring_bits=52, name="x", count_preproc=False)
                out = session.mul_public_encoded(
                    x,
                    const_encoded,
                    constant_frac_bits=12,
                    out_frac_bits=12,
                    prefix="mul",
                    digit_bits=6,
                    name="mul",
                )
                report = session.cost_report()
                revealed = out.reveal_encoded()
                result_queue.put((rank, revealed.cpu(), report))
            except Exception:
                exception_queue.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(world_size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        try:
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(world_size)]
            results.sort(key=lambda item: item[0])
            return results[0][1], results[0][2]
        finally:
            _reset_crypten_thread_state()
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_exact_and_probabilistic_modes_are_consistent(self) -> None:
        exact_revealed, exact_report = self._run_mul_public_mode(mode="exact", world_size=3)
        prob_revealed, prob_report = self._run_mul_public_mode(mode="probabilistic", world_size=3)

        x_encoded = torch.round(torch.tensor([[-1.75, -0.5, 0.0], [0.75, 1.25, 2.5]], dtype=torch.float32) * (1 << 12)).to(torch.int64)
        expected = wrap_signed(
            ars_shift(x_encoded * int(round(1.5 * (1 << 12))), 12),
            52,
            device=x_encoded.device,
        )

        self.assertTrue(torch.equal(exact_revealed, expected))
        self.assertTrue(torch.all(((prob_revealed - expected) == 0) | ((prob_revealed - expected) == 1)))
        self.assertGreater(exact_report["online_rounds"], prob_report["online_rounds"])
        self.assertGreater(exact_report["preproc_storage_bits_per_party"], prob_report["preproc_storage_bits_per_party"])
        self.assertGreater(prob_report["online_rounds"], 0)
        self.assertGreater(prob_report["online_bits_per_party"], 0)

    def test_local_mode_is_explicitly_zero_comm(self) -> None:
        x_encoded = torch.round(torch.tensor([[-1.75, -0.5, 0.0], [0.75, 1.25, 2.5]], dtype=torch.float32) * (1 << 12)).to(torch.int64)
        expected = wrap_signed(
            torch.div(x_encoded * int(round(1.5 * (1 << 12))), 1 << 12, rounding_mode="trunc"),
            52,
            device=x_encoded.device,
        )
        revealed, report = self._run_mul_public_mode(mode="local", world_size=1)

        self.assertEqual(report["online_rounds"], 0)
        self.assertEqual(report["online_bits_per_party"], 0)
        self.assertEqual(report["preproc_storage_bits_per_party"], 0)
        self.assertEqual(tuple(revealed.shape), (2, 3))
        self.assertTrue(torch.equal(revealed, expected))

    def test_z_local_mode_cross_ring_truncation_uses_exact_lift(self) -> None:
        tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-cross-ring-trunc-"))
        exception_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        raw = torch.tensor([[-32768, -8193, -1, 0, 8192, 32767]], dtype=torch.int64)
        dealer = OfflineDealer(world_size=2, frac_bits=12, total_bits=52, seed=20260428)
        dealer.add_shared_tensor("input/raw", raw, ring_bits=36)
        dealer.add_ltrand_preproc(
            "cross",
            tuple(raw.shape),
            input_ring_bits=36,
            trunc_bits=12,
            digit_bits=3,
            output_ring_bits=52,
            small_ltz_use_b2a=True,
        )
        dealer.save(tmpdir)
        _reset_crypten_thread_state()

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, 2)
                session = RealMPCSession(
                    frac_bits=12,
                    total_bits=52,
                    preproc_cache=PreprocCache.load(tmpdir, rank),
                    truncation_mode="local",
                )
                x = session.share_from_cache("input/raw", frac_bits=24, ring_bits=36, name="raw", count_preproc=False)
                out = pi_truncate_mode_aware(
                    session,
                    x,
                    prefix="cross",
                    trunc_bits=12,
                    digit_bits=4,
                    out_frac_bits=12,
                    small_ltz_use_b2a=True,
                    output_ring_bits=52,
                    name="cross",
                )
                result_queue.put((rank, out.reveal_encoded().cpu(), out.ring_bits, session.cost_report()))
            except Exception:
                exception_queue.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        try:
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(2)]
            results.sort(key=lambda item: item[0])
            revealed, ring_bits, report = results[0][1], results[0][2], results[0][3]
            expected = wrap_signed(ars_shift(raw, 12), 52, device=raw.device)
            self.assertEqual(ring_bits, 52)
            self.assertGreater(report["online_rounds"], 0)
            self.assertTrue(torch.equal(revealed, expected))
        finally:
            _reset_crypten_thread_state()
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
