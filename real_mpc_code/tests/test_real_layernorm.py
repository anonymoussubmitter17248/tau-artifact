from __future__ import annotations

import os
import queue
import shutil
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
import json
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parents[2]

try:
    import crypten
    from crypten.config import cfg
except ModuleNotFoundError:  # pragma: no cover
    try:
        sys.path.insert(0, str(ROOT / "CrypTen"))
        import crypten  # type: ignore
        from crypten.config import cfg  # type: ignore
    except ModuleNotFoundError:  # pragma: no cover
        crypten = None  # type: ignore[assignment]
        cfg = None  # type: ignore[assignment]
import torch

RESEARCH = ROOT / "research_exploration"

if crypten is not None:  # pragma: no branch
    from real_mpc_code.offline_dealer import OfflineDealer
    from real_mpc_code.protocols import pi_layer_norm_selected, pi_rms_norm_selected, preload_selected_layernorm, preload_selected_rmsnorm
    from real_mpc_code.reference import eval_selected_layernorm, eval_selected_layernorm_core, eval_selected_rmsnorm_core
    from real_mpc_code.runtime import PreprocCache, RealMPCSession


@contextmanager
def _temporary_env(name: str, value: str):
    prior = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if prior is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prior


@unittest.skipIf(crypten is None, "crypten is not available in the local test environment")
class RealLayerNormMultiThreadTest(unittest.TestCase):
    WORLD_SIZE = 2

    def setUp(self) -> None:
        super().setUp()
        self.layernorm_config = json.loads((RESEARCH / "selected_layernorm_rsqrt_targets.json").read_text())["0.001"]
        gen = torch.Generator(device="cpu")
        gen.manual_seed(91)
        self.x_plain = torch.randn((2, 3, int(self.layernorm_config["hidden_dim"])), generator=gen, dtype=torch.float32)
        self.gamma_plain = torch.randn((int(self.layernorm_config["hidden_dim"]),), generator=gen, dtype=torch.float32)
        self.beta_plain = torch.randn((int(self.layernorm_config["hidden_dim"]),), generator=gen, dtype=torch.float32)
        self.x_encoded = torch.round(self.x_plain * (1 << 12)).to(torch.int64)
        self.gamma_encoded = torch.round(self.gamma_plain * (1 << 12)).to(torch.int64)
        self.beta_encoded = torch.round(self.beta_plain * (1 << 12)).to(torch.int64)

    def _run_case(
        self,
        *,
        structured_runtime: bool,
        structured_mode: str | None = None,
        fold_affine: bool = False,
        rmsnorm: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-layernorm-"))
        try:
            dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=12, total_bits=52, seed=5151)
            dealer.add_shared_tensor("input/x", self.x_encoded, ring_bits=52)
            if not fold_affine:
                dealer.add_shared_tensor("model/gamma", self.gamma_encoded, ring_bits=52)
                dealer.add_shared_tensor("model/beta", self.beta_encoded, ring_bits=52)
            with _temporary_env("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME", "1" if structured_runtime else "0"):
                with _temporary_env(
                    "ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME_MODE",
                    structured_mode if structured_mode is not None else "",
                ):
                    if rmsnorm:
                        preload_selected_rmsnorm(
                            dealer,
                            shape=tuple(self.x_encoded.shape),
                            rmsnorm_config=self.layernorm_config,
                            prefix="layernorm",
                            ring_bits=52,
                            frac_bits=12,
                            fold_affine=fold_affine,
                        )
                    else:
                        preload_selected_layernorm(
                            dealer,
                            shape=tuple(self.x_encoded.shape),
                            layernorm_config=self.layernorm_config,
                            prefix="layernorm",
                            ring_bits=52,
                            frac_bits=12,
                            fold_affine=fold_affine,
                        )
            dealer.save(tmpdir)

            exception_queue: queue.Queue = queue.Queue()
            result_queue: queue.Queue = queue.Queue()

            def run_party(rank: int) -> None:
                try:
                    cfg.communicator.verbose = True
                    crypten.init_thread(rank, self.WORLD_SIZE)
                    session = RealMPCSession(
                        frac_bits=12,
                        total_bits=52,
                        preproc_cache=PreprocCache.load(tmpdir, rank),
                        truncation_mode="exact",
                    )
                    x = session.share_from_cache("input/x", frac_bits=12, ring_bits=52, name="x", count_preproc=False)
                    if fold_affine:
                        gamma = None
                        beta = None
                    else:
                        gamma = session.share_from_cache("model/gamma", frac_bits=12, ring_bits=52, name="gamma", count_preproc=False)
                        beta = session.share_from_cache("model/beta", frac_bits=12, ring_bits=52, name="beta", count_preproc=False)
                    with _temporary_env("ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME", "1" if structured_runtime else "0"):
                        with _temporary_env(
                            "ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME_MODE",
                            structured_mode if structured_mode is not None else "",
                        ):
                            if rmsnorm:
                                out = pi_rms_norm_selected(
                                    session,
                                    x,
                                    gamma,
                                    beta,
                                    rmsnorm_config=self.layernorm_config,
                                    prefix="layernorm",
                                    eps=float(self.layernorm_config["eps"]),
                                    name="layernorm",
                                    fold_affine=fold_affine,
                                )
                            else:
                                out = pi_layer_norm_selected(
                                    session,
                                    x,
                                    gamma,
                                    beta,
                                    layernorm_config=self.layernorm_config,
                                    prefix="layernorm",
                                    eps=float(self.layernorm_config["eps"]),
                                    name="layernorm",
                                    fold_affine=fold_affine,
                                )
                    report = session.cost_report()
                    revealed = out.reveal_encoded()
                    result_queue.put((rank, revealed.cpu(), report))
                except Exception:
                    exception_queue.put(sys.exc_info())

            threads = [Thread(target=run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(self.WORLD_SIZE)]
            results.sort(key=lambda item: item[0])
            return results[0][1], results[0][2]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_selected_layernorm_matches_reference(self) -> None:
        expected = eval_selected_layernorm(
            self.x_encoded,
            self.gamma_encoded,
            self.beta_encoded,
            layernorm_config=self.layernorm_config,
            total_bits=52,
        )
        flat_revealed, flat_report = self._run_case(structured_runtime=False)
        structured_revealed, structured_report = self._run_case(structured_runtime=True)

        self.assertTrue(torch.equal(flat_revealed, expected))
        self.assertTrue(torch.equal(structured_revealed, expected))
        self.assertEqual(structured_revealed.shape, flat_revealed.shape)
        self.assertGreater(flat_report["online_rounds"], 0)
        self.assertGreater(structured_report["online_rounds"], 0)

    def test_two_stage_structured_mode_matches_reference(self) -> None:
        expected = eval_selected_layernorm(
            self.x_encoded,
            self.gamma_encoded,
            self.beta_encoded,
            layernorm_config=self.layernorm_config,
            total_bits=52,
        )
        revealed, _report = self._run_case(structured_runtime=True, structured_mode="normalized_two_stage")
        self.assertTrue(torch.equal(revealed, expected))

    def test_folded_layernorm_matches_core_reference(self) -> None:
        expected = eval_selected_layernorm_core(
            self.x_encoded,
            layernorm_config=self.layernorm_config,
            total_bits=52,
        )
        revealed, report = self._run_case(structured_runtime=True, structured_mode="normalized_two_stage", fold_affine=True)
        self.assertTrue(torch.equal(revealed, expected))
        self.assertGreater(report["online_rounds"], 0)

    def test_folded_rmsnorm_matches_core_reference(self) -> None:
        expected = eval_selected_rmsnorm_core(
            self.x_encoded,
            rmsnorm_config=self.layernorm_config,
            total_bits=52,
        )
        revealed, report = self._run_case(
            structured_runtime=True,
            structured_mode="normalized_two_stage",
            fold_affine=True,
            rmsnorm=True,
        )
        self.assertTrue(torch.equal(revealed, expected))
        self.assertGreater(report["online_rounds"], 0)

if __name__ == "__main__":
    unittest.main()
