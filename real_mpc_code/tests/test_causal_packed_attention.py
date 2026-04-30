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
from real_mpc_code.runtime import (
    PreprocCache,
    RealMPCSession,
    pack_causal_square,
    scatter_causal_square,
    wrap_signed,
)


class CausalPackedAttentionMatmulTest(unittest.TestCase):
    WORLD_SIZE = 2

    def setUp(self) -> None:
        super().setUp()
        if threading.current_thread() != threading.main_thread():
            return
        self.exception_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="causal-packed-attn-"))
        self.ring_bits = 52
        self.frac_bits = 12
        batch, heads, seq_len, head_dim = 1, 2, 5, 3
        gen = torch.Generator(device="cpu")
        gen.manual_seed(123)
        self.q = torch.randint(-20, 20, (batch, heads, seq_len, head_dim), generator=gen, dtype=torch.int64)
        self.k_t = torch.randint(-20, 20, (batch, heads, head_dim, seq_len), generator=gen, dtype=torch.int64)
        probs_full = torch.randint(-20, 20, (batch, heads, seq_len, seq_len), generator=gen, dtype=torch.int64)
        self.probs = pack_causal_square(probs_full)
        self.v = torch.randint(-20, 20, (batch, heads, seq_len, head_dim), generator=gen, dtype=torch.int64)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=self.frac_bits, total_bits=self.ring_bits, seed=111)
        dealer.add_shared_tensor("input/q", self.q, ring_bits=self.ring_bits)
        dealer.add_shared_tensor("input/k_t", self.k_t, ring_bits=self.ring_bits)
        dealer.add_shared_tensor("input/probs", self.probs, ring_bits=self.ring_bits)
        dealer.add_shared_tensor("input/v", self.v, ring_bits=self.ring_bits)
        dealer.add_causal_packed_output_matmul_triple("qk", tuple(self.q.shape), tuple(self.k_t.shape), ring_bits=self.ring_bits)
        dealer.add_causal_packed_left_matmul_triple(
            "pv",
            tuple(self.probs.shape),
            tuple(self.v.shape),
            seq_len=seq_len,
            ring_bits=self.ring_bits,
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
                frac_bits=self.frac_bits,
                total_bits=self.ring_bits,
                preproc_cache=PreprocCache.load(self.tmpdir, rank),
                truncation_mode="exact",
            )
            q = session.share_from_cache("input/q", frac_bits=self.frac_bits, ring_bits=self.ring_bits, count_preproc=False)
            k_t = session.share_from_cache("input/k_t", frac_bits=self.frac_bits, ring_bits=self.ring_bits, count_preproc=False)
            probs = session.share_from_cache("input/probs", frac_bits=self.frac_bits, ring_bits=self.ring_bits, count_preproc=False)
            v = session.share_from_cache("input/v", frac_bits=self.frac_bits, ring_bits=self.ring_bits, count_preproc=False)
            qk = session.causal_packed_output_matmul_raw_from_preproc(q, k_t, preproc_key="qk").reveal_encoded()
            pv = session.causal_packed_left_matmul_raw_from_preproc(probs, v, seq_len=int(v.shape[-2]), preproc_key="pv").reveal_encoded()
            self.result_queue.put((rank, qk.cpu(), pv.cpu()))
        except Exception:
            self.exception_queue.put(sys.exc_info())

    def test_causal_packed_attention_matmuls_match_dense_formulas(self) -> None:
        for thread in self.threads:
            thread.join()
        if not self.exception_queue.empty():
            exc_type, exc, tb = self.exception_queue.get()
            raise exc.with_traceback(tb)

        results = [self.result_queue.get() for _ in range(self.WORLD_SIZE)]
        results.sort(key=lambda item: item[0])
        qk, pv = results[0][1], results[0][2]
        expected_qk = wrap_signed(pack_causal_square(torch.matmul(self.q, self.k_t)), self.ring_bits, device=torch.device("cpu"))
        expected_pv = wrap_signed(
            torch.matmul(scatter_causal_square(self.probs, int(self.v.shape[-2])), self.v),
            self.ring_bits,
            device=torch.device("cpu"),
        )
        self.assertTrue(torch.equal(qk, expected_qk))
        self.assertTrue(torch.equal(pv, expected_pv))


if __name__ == "__main__":
    unittest.main()
