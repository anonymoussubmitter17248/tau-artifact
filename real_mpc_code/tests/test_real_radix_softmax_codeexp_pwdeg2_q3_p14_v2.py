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
from real_mpc_code.radix_softmax import (
    RealRadixSoftmaxConfig,
    pi_radix_softmax_codeexp_pwdeg2_q3_p14_v2,
    preload_radix_softmax_codeexp_pwdeg2_q3_p14_v2,
)
from real_mpc_code.runtime import PreprocCache, RealMPCSession
from research_exploration.radix_softmax import (
    DEFAULT_CODEEXP_CANDIDATE_EVAL,
    EXP8_FLATINV_RADIX_SOFTMAX_PROTOCOL_CONFIG,
    FixedPointCodeExp,
    RadixSoftmaxProtocol,
)


class RealRadixSoftmaxCodeExpPwdeg2Q3P14V2Test(unittest.TestCase):
    WORLD_SIZE = 2

    def setUp(self) -> None:
        super().setUp()
        if threading.current_thread() != threading.main_thread():
            return
        self.exception_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="real-radix-softmax-codeexp-v2-"))
        self.config = RealRadixSoftmaxConfig(
            protocol_config=EXP8_FLATINV_RADIX_SOFTMAX_PROTOCOL_CONFIG,
            plain_protocol=RadixSoftmaxProtocol(EXP8_FLATINV_RADIX_SOFTMAX_PROTOCOL_CONFIG, device="cpu"),
        )
        base = torch.linspace(-6.0, 6.0, 128, dtype=torch.float32)
        ripple = 0.25 * torch.sin(torch.linspace(0.0, 3.14159 * 4.0, 128, dtype=torch.float32))
        self.rows_plain = (base + ripple).view(1, 1, 128)
        self.rows_encoded = torch.round(self.rows_plain * (1 << 12)).to(torch.int64)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=12, total_bits=52, seed=2026)
        dealer.add_shared_tensor("input/rows", self.rows_encoded, ring_bits=52)
        preload_radix_softmax_codeexp_pwdeg2_q3_p14_v2(
            dealer,
            shape=tuple(self.rows_encoded.shape),
            config=self.config,
            prefix="softmax_codeexp_v2",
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

    def _plain_expected(self) -> torch.Tensor:
        protocol = RadixSoftmaxProtocol(self.config.protocol_config, device="cpu")
        protocol.pi_exp_fixed_plain = FixedPointCodeExp.from_candidate_eval(
            DEFAULT_CODEEXP_CANDIDATE_EVAL,
            "pwdeg2_q3_p14",
            input_frac_bits=self.config.protocol_config.input_frac_bits,
            output_frac_bits=self.config.protocol_config.exp_frac_bits,
            device=torch.device("cpu"),
        ).eval
        return protocol.row_softmax_encoded(self.rows_encoded)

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
            out = pi_radix_softmax_codeexp_pwdeg2_q3_p14_v2(
                session,
                rows,
                config=self.config,
                prefix="softmax_codeexp_v2",
                name="softmax_codeexp_v2",
            )
            report = session.cost_report()
            revealed = out.reveal_encoded()
            self.result_queue.put((rank, revealed.cpu(), report))
        except Exception:
            self.exception_queue.put(sys.exc_info())

    def test_real_radix_softmax_codeexp_pwdeg2_q3_p14_v2_matches_plain_reference(self) -> None:
        for thread in self.threads:
            thread.join()
        if not self.exception_queue.empty():
            _, exc, tb = self.exception_queue.get()
            raise exc.with_traceback(tb)

        results = [self.result_queue.get() for _ in range(self.WORLD_SIZE)]
        results.sort(key=lambda item: item[0])
        revealed = results[0][1]
        report = results[0][2]
        expected = self._plain_expected()

        self.assertTrue(torch.equal(revealed, expected))
        self.assertEqual(report["online_rounds"] - report["rounds_by_label"].get("output_reveal", 0), 28)
        self.assertEqual(report["online_bits_per_party"] - report["online_bits_by_label"].get("output_reveal", 0), 56456)
        self.assertEqual(report["preproc_storage_bits_per_party"], 756652)


if __name__ == "__main__":
    unittest.main()
