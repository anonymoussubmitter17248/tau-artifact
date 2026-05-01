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

from real_mpc_code.gpt2_inference import DEFAULT_MODEL_DIR, RealPublicGPT2LM, load_prompt_token_ids, preload_public_gpt2
from real_mpc_code.offline_dealer import OfflineDealer
from real_mpc_code.runtime import PreprocCache, RealMPCSession


class RealPublicGPT2InferenceTest(unittest.TestCase):
    WORLD_SIZE = 2

    def setUp(self) -> None:
        super().setUp()
        if threading.current_thread() != threading.main_thread():
            return
        self.exception_queue: queue.Queue = queue.Queue()
        self.result_queue: queue.Queue = queue.Queue()
        self.tmpdir = Path(tempfile.mkdtemp(prefix="real-public-gpt2-"))
        prompt_ids = load_prompt_token_ids()
        self.prompt = "In a shocking finding, scientists discovered that"
        self.input_ids = torch.tensor([prompt_ids[self.prompt]], dtype=torch.long)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=12, total_bits=52, seed=404)
        preload_public_gpt2(
            dealer,
            model_dir=DEFAULT_MODEL_DIR,
            input_shape=tuple(self.input_ids.shape),
            prefix="gpt2",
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
            model = RealPublicGPT2LM(session, model_dir=DEFAULT_MODEL_DIR, device="cpu")
            model.prepare_online(input_shape=tuple(self.input_ids.shape), prefix="gpt2")
            session.reset_online_stats()
            logits = model.forward(self.input_ids, prefix="gpt2")
            report = session.cost_report()
            revealed = logits.reveal_encoded()
            self.result_queue.put((rank, revealed.cpu(), report))
        except Exception:
            self.exception_queue.put(sys.exc_info())

    def test_real_public_gpt2_matches_reference(self) -> None:
        for thread in self.threads:
            thread.join()
        if not self.exception_queue.empty():
            exc_type, exc, tb = self.exception_queue.get()
            raise exc.with_traceback(tb)

        results = [self.result_queue.get() for _ in range(self.WORLD_SIZE)]
        results.sort(key=lambda item: item[0])
        revealed = results[0][1]
        report = results[0][2]

        ref_model = RealPublicGPT2LM(None, model_dir=DEFAULT_MODEL_DIR, device="cpu", frac_bits=12, total_bits=52)
        expected = ref_model.forward_reference_encoded(self.input_ids)

        self.assertEqual(
            int(revealed[0, -1].argmax().item()),
            int(expected[0, -1].argmax().item()),
        )
        self.assertEqual(
            set(revealed[0, -1].topk(5).indices.tolist()),
            set(expected[0, -1].topk(5).indices.tolist()),
        )
        diff = (revealed - expected).abs().to(torch.float32) / float(1 << 12)
        self.assertLess(float(diff.mean().item()), 2.1)
        # The low-storage softmax/compare path preserves top-k behavior while moving some fixed-point mass.
        self.assertLess(float(diff.max().item()), 11.6)
        self.assertEqual(report["online_rounds"], 1200)
        self.assertEqual(report["online_bits_per_party"], 172515680)
        self.assertEqual(report["preproc_storage_bits_per_party"], 1103828072)


if __name__ == "__main__":
    unittest.main()
