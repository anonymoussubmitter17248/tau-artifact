from __future__ import annotations

import queue
import shutil
import sys
import tempfile
import threading
import unittest
from contextlib import nullcontext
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
from real_mpc_code.protocols import load_b2a_preproc, load_ltrand_preproc, load_small_lut_preproc, pi_ltz, pi_truncate
from real_mpc_code.runtime import PreprocCache, RealMPCSession, RealReducedTensor, ars_shift, wrap_signed, wrap_unsigned
from real_mpc_code.subsetprods_preproc import (
    direct_bucket_lut_table,
    direct_sign_table,
    direct_small_ltz_table,
    ltrand_subsetprods_mult_count,
    ltrand_subsetprods_open_count,
    ltrand_subsetprods_round_count,
    materialize_ltrand_preproc_from_subsetprods,
    materialize_sign_preproc_bundle_from_subsetprods,
    materialize_multiselectinterval_threshold_lut_from_subsetprods,
    materialize_point_selector_from_subsetprods,
    materialize_subsetprods_from_resources,
    multiselectinterval_bucket_public_vector,
    multiselectinterval_threshold_payload_public_vectors,
    point_to_shifted_dense_payload_local,
    preload_multiselectinterval_threshold_lut_resources,
    preload_ltrand_subsetprods_resources,
    preload_point_selector_resources,
    preload_sign_subsetprods_resources_from_clear_mask,
    preload_subsetprods_resources,
    SignSubsetProdsSpec,
    _packed_gather_batched_preproc_payloads,
    subset_products_from_public_mask,
    subsetprods_open_count,
    subsetprods_mult_count,
    subsetprods_to_point_local,
    subsetprods_to_signs_local,
    subsetprods_to_sparse_diff_payload_local,
    subsetprods_to_small_ltz_local,
)


class PackedPreprocPayloadTests(unittest.TestCase):
    def test_packed_gather_returns_every_tensor_in_batch(self) -> None:
        class FakeSession:
            world_size = 2

            def _can_use_packed_open_collective(self, *, device: torch.device) -> bool:
                return True

            def _all_gather_packed_bytes(self, payload: torch.Tensor) -> torch.Tensor:
                return torch.stack([payload, torch.zeros_like(payload)], dim=0)

            def timed(self, _label: str, device: torch.device):
                return nullcontext()

            def record_debug_counter(self, *_args, **_kwargs) -> None:
                return None

        tensors = [
            torch.tensor([1, 2, 7, 0], dtype=torch.int64),
            torch.tensor([[3, 4], [5, 6]], dtype=torch.int64),
        ]
        outputs = _packed_gather_batched_preproc_payloads(
            FakeSession(),
            tensors,
            ring_bits_by_tensor=[3, 4],
            prefer_small_dtype_by_tensor=[False, False],
        )
        self.assertIsNotNone(outputs)
        assert outputs is not None
        self.assertEqual(len(outputs), len(tensors))
        for actual, expected, ring_bits in zip(outputs, tensors, [3, 4]):
            self.assertTrue(torch.equal(actual, wrap_unsigned(expected, ring_bits, device=expected.device)))


class SubsetProductTransformTests(unittest.TestCase):
    def test_subsetprods_to_point_matches_direct_point_vector(self) -> None:
        for bit_width in range(1, 6):
            for mask in range(1 << bit_width):
                subset_products = torch.tensor(subset_products_from_public_mask(mask, bit_width), dtype=torch.int64)
                actual = subsetprods_to_point_local(
                    subset_products,
                    bit_width=bit_width,
                    ring_bits=8,
                ).tolist()
                expected = [1 if idx == mask else 0 for idx in range(1 << bit_width)]
                self.assertEqual(actual, expected)

    def test_subsetprods_to_signs_matches_direct_table(self) -> None:
        for bit_width in range(1, 6):
            for mask in range(1 << bit_width):
                subset_products = torch.tensor(subset_products_from_public_mask(mask, bit_width), dtype=torch.int64)
                actual = subsetprods_to_signs_local(
                    subset_products,
                    bit_width=bit_width,
                    ring_bits=8,
                ).tolist()
                self.assertEqual(actual, direct_sign_table(mask, bit_width))

    def test_subsetprods_to_small_ltz_matches_direct_table(self) -> None:
        for compare_ring_bits in range(2, 6):
            for shift in range(1 << compare_ring_bits):
                subset_products = torch.tensor(subset_products_from_public_mask(shift, compare_ring_bits), dtype=torch.int64)
                actual = subsetprods_to_small_ltz_local(
                    subset_products,
                    compare_ring_bits=compare_ring_bits,
                    ring_bits=7,
                ).tolist()
                self.assertEqual(actual, direct_small_ltz_table(shift, compare_ring_bits))
                actual_bits = wrap_unsigned(
                    subsetprods_to_small_ltz_local(
                        wrap_signed(subset_products, 1, device=torch.device("cpu")),
                        compare_ring_bits=compare_ring_bits,
                        ring_bits=1,
                    ),
                    1,
                    device=torch.device("cpu"),
                ).tolist()
                self.assertEqual(actual_bits, direct_small_ltz_table(shift, compare_ring_bits))

    def test_multiselectinterval_threshold_payload_matches_direct_shift(self) -> None:
        thresholds = [0, 6, 12, 18, 24, 30, 36, 42]
        public_vectors = multiselectinterval_threshold_payload_public_vectors(8, thresholds, device=torch.device("cpu"))
        for mask in range(256):
            subset_products = torch.tensor(subset_products_from_public_mask(mask, 8), dtype=torch.int64)
            actual = subsetprods_to_sparse_diff_payload_local(
                subset_products,
                bit_width=8,
                public_vectors=public_vectors,
                ring_bits=1,
            )
            shifted = torch.remainder(torch.arange(256, dtype=torch.int64) - mask, 256)
            expected = public_vectors.index_select(-1, shifted.to(torch.long))
            self.assertTrue(torch.equal(torch.remainder(actual, 2), expected))

    def test_multiselectinterval_bucket_payload_matches_direct_shift(self) -> None:
        thresholds = [0, 6, 12, 18, 24, 30, 36, 42]
        public_vector = multiselectinterval_bucket_public_vector(8, thresholds, device=torch.device("cpu"))
        for mask in range(256):
            subset_products = torch.tensor(subset_products_from_public_mask(mask, 8), dtype=torch.int64)
            actual = subsetprods_to_sparse_diff_payload_local(
                subset_products,
                bit_width=8,
                public_vectors=public_vector,
                ring_bits=5,
            ).tolist()
            self.assertEqual(actual, direct_bucket_lut_table(mask, 8, thresholds))

    def test_dense_payload_matches_direct_shift(self) -> None:
        public_values = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
        for mask in range(4):
            point_vector = torch.tensor([1 if idx == mask else 0 for idx in range(4)], dtype=torch.int64)
            actual = point_to_shifted_dense_payload_local(
                point_vector,
                public_values=public_values,
                ring_bits=16,
            ).tolist()
            expected = torch.roll(public_values, shifts=mask, dims=0).tolist()
            self.assertEqual(actual, expected)


class RealSubsetProdsPrepTest(unittest.TestCase):
    WORLD_SIZE = 2

    def _run_subsetprods_materialization(self) -> tuple[dict, torch.Tensor, torch.Tensor]:
        tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-subsetprods-"))
        exception_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=0, total_bits=16, seed=20260408)
        preload_subsetprods_resources(
            dealer,
            "subset",
            (1,),
            bit_width=8,
            mask_ring_bits=8,
            output_ring_bits=9,
        )
        dealer.save(tmpdir)

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, self.WORLD_SIZE)
                session = RealMPCSession(
                    frac_bits=0,
                    total_bits=16,
                    preproc_cache=PreprocCache.load(tmpdir, rank),
                )
                materialized = materialize_subsetprods_from_resources(
                    session,
                    "subset",
                    shape=(1,),
                    bit_width=8,
                    mask_ring_bits=8,
                    output_ring_bits=9,
                )
                report = session.cost_report()
                mask = materialized.mask.reveal_unsigned(label="subset_mask_reveal")
                subset_products = RealReducedTensor(
                    session,
                    materialized.subset_products,
                    ring_bits=9,
                    frac_bits=0,
                ).reveal_unsigned(label="subset_products_reveal")
                result_queue.put((rank, report, mask.cpu(), subset_products.cpu()))
            except Exception:
                exception_queue.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        try:
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(self.WORLD_SIZE)]
            results.sort(key=lambda item: item[0])
            return results[0][1], results[0][2], results[0][3]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_subsetprods_preprocessing_matches_theory_and_output(self) -> None:
        report, mask, subset_products = self._run_subsetprods_materialization()
        expected_mults = subsetprods_mult_count(8)
        expected_bits = subsetprods_open_count(8) * 9

        self.assertEqual(report["secure_mults"], expected_mults)
        self.assertEqual(report["online_rounds"], 3)
        self.assertEqual(report["online_bits_per_party"], expected_bits)
        self.assertEqual(report["rounds_by_label"], {"prep_subsetprods_mul": 3})
        self.assertEqual(report["online_bits_by_label"], {"prep_subsetprods_mul": expected_bits})
        self.assertEqual(report["secure_mults_by_label"], {"prep_subsetprods_mul": expected_mults})

        public_mask = int(mask.item())
        expected_subset_products = torch.tensor(
            subset_products_from_public_mask(public_mask, 8),
            dtype=torch.int64,
        ).view(1, -1)
        self.assertTrue(torch.equal(subset_products, expected_subset_products))


class RealLTRandSubsetProdsIntegrationTest(unittest.TestCase):
    WORLD_SIZE = 2

    def _run_ltz_with_generated_preproc(self) -> tuple[dict, dict, torch.Tensor]:
        tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-ltz-subsetprods-"))
        exception_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        ring_bits = 6
        values_unsigned = torch.arange(1 << ring_bits, dtype=torch.int64)
        values_signed = wrap_signed(values_unsigned, ring_bits, device=values_unsigned.device)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=0, total_bits=ring_bits, seed=20260409)
        dealer.add_shared_tensor("input/z", values_signed, ring_bits=ring_bits)
        preload_ltrand_subsetprods_resources(
            dealer,
            "ltz_outer",
            tuple(values_signed.shape),
            input_ring_bits=ring_bits,
            trunc_bits=ring_bits - 1,
            digit_bits=2,
            output_ring_bits=1,
            small_ltz_use_b2a=False,
            include_small_ltz=True,
        )
        dealer.add_b2a_preproc("ltz_final_b2a", tuple(values_signed.shape), output_ring_bits=ring_bits)
        dealer.save(tmpdir)

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, self.WORLD_SIZE)
                session = RealMPCSession(
                    frac_bits=0,
                    total_bits=ring_bits,
                    preproc_cache=PreprocCache.load(tmpdir, rank),
                )
                z = session.share_from_cache("input/z", frac_bits=0, ring_bits=ring_bits, name="z", count_preproc=False)
                materialize_ltrand_preproc_from_subsetprods(
                    session,
                    "ltz_outer",
                    shape=tuple(values_signed.shape),
                    input_ring_bits=ring_bits,
                    trunc_bits=ring_bits - 1,
                    digit_bits=2,
                    output_ring_bits=1,
                    small_ltz_use_b2a=False,
                    include_small_ltz=True,
                )
                preproc_report = session.cost_report()
                session.reset_online_stats()
                ltrand_preproc = load_ltrand_preproc(
                    session,
                    "ltz_outer",
                    input_ring_bits=ring_bits,
                    trunc_bits=ring_bits - 1,
                    digit_bits=2,
                    output_ring_bits=1,
                    frac_bits=0,
                    out_frac_bits=0,
                    small_ltz_use_b2a=False,
                    include_small_ltz=True,
                )
                final_b2a = load_b2a_preproc(session, "ltz_final_b2a", output_ring_bits=ring_bits, out_frac_bits=0)
                out = pi_ltz(session, z, preproc=ltrand_preproc, final_b2a_preproc=final_b2a, name="ltz")
                online_report = session.cost_report()
                revealed = out.reveal_encoded()
                result_queue.put((rank, preproc_report, online_report, revealed.cpu()))
            except Exception:
                exception_queue.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        try:
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(self.WORLD_SIZE)]
            results.sort(key=lambda item: item[0])
            return results[0][1], results[0][2], results[0][3]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_sign_tables_from_clear_mask_match_direct_table(self) -> None:
        tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-sign-subsetprods-"))
        exception_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        spec = SignSubsetProdsSpec(
            prefix="exp/q/sign_src_0",
            output_key="exp/q/sign_table_0",
            shape=(1,),
            digit_bit_width=4,
            compare_ring_bits=3,
            mask_ring_bits=17,
        )
        clear_mask = torch.tensor([13], dtype=torch.int64)

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=0, total_bits=17, seed=20260410)
        preload_sign_subsetprods_resources_from_clear_mask(
            dealer,
            spec,
            clear_mask,
            bit_offset=0,
        )
        dealer.save(tmpdir)

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, self.WORLD_SIZE)
                session = RealMPCSession(
                    frac_bits=0,
                    total_bits=17,
                    preproc_cache=PreprocCache.load(tmpdir, rank),
                )
                materialize_sign_preproc_bundle_from_subsetprods(session, [spec])
                table = session.share_from_cache(
                    spec.output_key,
                    frac_bits=0,
                    ring_bits=spec.compare_ring_bits,
                    reduced=True,
                ).reveal_signed(label="fixed_mask_sign_table_reveal")
                result_queue.put((rank, table.cpu()))
            except Exception:
                exception_queue.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        try:
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(self.WORLD_SIZE)]
            results.sort(key=lambda item: item[0])
            actual = results[0][1].reshape(-1).tolist()
            self.assertEqual(actual, direct_sign_table(int(clear_mask.item()), 4))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_generated_ltrand_preproc_drives_ltz_correctly(self) -> None:
        preproc_report, online_report, revealed = self._run_ltz_with_generated_preproc()
        expected = (wrap_signed(torch.arange(64, dtype=torch.int64), 6, device=torch.device("cpu")) < 0).to(torch.int64)
        expected_secure_mults = revealed.numel() * ltrand_subsetprods_mult_count(5, 2, include_small_ltz=True)
        expected_preproc_rounds = ltrand_subsetprods_round_count(5, 2, include_small_ltz=True)
        expected_preproc_bits = revealed.numel() * (
            subsetprods_open_count(2) * 4
            + subsetprods_open_count(2) * 4
            + subsetprods_open_count(1) * 4
            + subsetprods_open_count(4) * 1
        )

        self.assertEqual(preproc_report["secure_mults"], expected_secure_mults)
        self.assertEqual(preproc_report["online_rounds"], expected_preproc_rounds)
        self.assertEqual(preproc_report["online_bits_per_party"], expected_preproc_bits)
        self.assertEqual(preproc_report["secure_mults_by_label"], {"prep_subsetprods_mul": expected_secure_mults})
        self.assertEqual(preproc_report["rounds_by_label"], {"prep_subsetprods_mul": expected_preproc_rounds})
        self.assertEqual(preproc_report["online_bits_by_label"], {"prep_subsetprods_mul": expected_preproc_bits})

        self.assertTrue(torch.equal(revealed, expected))
        self.assertEqual(online_report["online_rounds"], 3)
        self.assertEqual(online_report["online_bits_per_party"], 64 * (6 + 4 + 1))


class RealMultiSelectIntervalThresholdLUTPrepTest(unittest.TestCase):
    WORLD_SIZE = 2

    def _run_threshold_lut_materialization(self) -> tuple[dict, torch.Tensor, torch.Tensor]:
        tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-multiselect-threshold-"))
        exception_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        thresholds = [0, 6, 12, 18, 24, 30, 36, 42]

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=0, total_bits=16, seed=20260411)
        preload_multiselectinterval_threshold_lut_resources(
            dealer,
            "threshold_lut",
            (2,),
            input_ring_bits=8,
            output_ring_bits=1,
        )
        dealer.save(tmpdir)

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, self.WORLD_SIZE)
                session = RealMPCSession(
                    frac_bits=0,
                    total_bits=16,
                    preproc_cache=PreprocCache.load(tmpdir, rank),
                )
                materialize_multiselectinterval_threshold_lut_from_subsetprods(
                    session,
                    "threshold_lut",
                    shape=(2,),
                    input_ring_bits=8,
                    thresholds=thresholds,
                    output_ring_bits=1,
                )
                report = session.cost_report()
                preproc = load_small_lut_preproc(
                    session,
                    "threshold_lut",
                    input_ring_bits=8,
                    output_ring_bits=1,
                    out_frac_bits=0,
                )
                shift = preproc.shift_mask.reveal_unsigned(label="multiselect_threshold_shift")
                table = session.open_unsigned(
                    RealReducedTensor(session, preproc.lut_table, ring_bits=1, frac_bits=0),
                    ring_bits=1,
                    label="multiselect_threshold_table",
                )
                result_queue.put((rank, report, shift.cpu(), table.cpu()))
            except Exception:
                exception_queue.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        try:
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(self.WORLD_SIZE)]
            results.sort(key=lambda item: item[0])
            return results[0][1], results[0][2], results[0][3]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_generated_multiselectinterval_threshold_lut_matches_theory_and_table(self) -> None:
        report, shift, table = self._run_threshold_lut_materialization()
        thresholds = [0, 6, 12, 18, 24, 30, 36, 42]
        public_vectors = multiselectinterval_threshold_payload_public_vectors(8, thresholds, device=torch.device("cpu"))
        expected_mults = 2 * subsetprods_mult_count(8)
        expected_bits = 2 * subsetprods_open_count(8) * 1

        self.assertEqual(report["secure_mults"], expected_mults)
        self.assertEqual(report["online_rounds"], 3)
        self.assertEqual(report["online_bits_per_party"], expected_bits)
        self.assertEqual(report["rounds_by_label"], {"prep_subsetprods_mul": 3})
        self.assertEqual(report["online_bits_by_label"], {"prep_subsetprods_mul": expected_bits})
        self.assertEqual(report["secure_mults_by_label"], {"prep_subsetprods_mul": expected_mults})

        for idx, mask in enumerate(shift.tolist()):
            shifted = torch.remainder(torch.arange(256, dtype=torch.int64) - int(mask), 256)
            expected_table = public_vectors.index_select(-1, shifted.to(torch.long))
            self.assertTrue(torch.equal(table[idx], expected_table))

    def test_generated_point_selector_materializes_shift_mask_and_selector(self) -> None:
        tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-point-selector-"))
        exception_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        input_ring_bits = 4
        domain = 1 << input_ring_bits

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=0, total_bits=16, seed=20260427)
        preload_point_selector_resources(
            dealer,
            "selector",
            (2,),
            input_ring_bits=input_ring_bits,
        )
        dealer.save(tmpdir)

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, self.WORLD_SIZE)
                session = RealMPCSession(
                    frac_bits=0,
                    total_bits=16,
                    preproc_cache=PreprocCache.load(tmpdir, rank),
                )
                materialize_point_selector_from_subsetprods(
                    session,
                    "selector",
                    shape=(2,),
                    input_ring_bits=input_ring_bits,
                )
                shift = session.share_from_cache(
                    "selector/shift_mask",
                    frac_bits=0,
                    ring_bits=input_ring_bits,
                    reduced=True,
                ).reveal_unsigned(label="point_selector_shift_reveal")
                selector = session.open_unsigned(
                    RealReducedTensor(
                        session,
                        session.preproc_tensor("selector/selector_neg_shift", ring_bits=1),
                        ring_bits=1,
                        frac_bits=0,
                    ),
                    ring_bits=1,
                    label="point_selector_table_reveal",
                )
                result_queue.put((rank, shift.cpu(), selector.cpu()))
            except Exception:
                exception_queue.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        try:
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(self.WORLD_SIZE)]
            results.sort(key=lambda item: item[0])
            _, shift, selector = results[0]
            expected = torch.zeros((2, domain), dtype=torch.int64)
            expected.scatter_(1, torch.remainder(-shift.to(torch.int64), domain).view(2, 1), 1)
            self.assertTrue(torch.equal(selector.to(torch.int64), expected))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class RealTruncateSubsetProdsB2ATest(unittest.TestCase):
    WORLD_SIZE = 2

    def _run_truncate_with_generated_preproc(self) -> tuple[dict, dict, torch.Tensor]:
        tmpdir = Path(tempfile.mkdtemp(prefix="real-mpc-trunc-subsetprods-"))
        exception_queue: queue.Queue = queue.Queue()
        result_queue: queue.Queue = queue.Queue()
        ring_bits = 8
        trunc_bits = 4
        values_signed = torch.tensor(
            [[-50, -17, -1, 0], [1, 7, 15, 31]],
            dtype=torch.int64,
        )

        dealer = OfflineDealer(world_size=self.WORLD_SIZE, frac_bits=0, total_bits=ring_bits, seed=20260410)
        dealer.add_shared_tensor("input/x", values_signed, ring_bits=ring_bits)
        preload_ltrand_subsetprods_resources(
            dealer,
            "trunc_outer",
            tuple(values_signed.shape),
            input_ring_bits=ring_bits,
            trunc_bits=trunc_bits,
            digit_bits=2,
            output_ring_bits=ring_bits,
            small_ltz_use_b2a=True,
            include_small_ltz=True,
        )
        dealer.save(tmpdir)

        def _run_party(rank: int) -> None:
            try:
                cfg.communicator.verbose = True
                crypten.init_thread(rank, self.WORLD_SIZE)
                session = RealMPCSession(
                    frac_bits=0,
                    total_bits=ring_bits,
                    preproc_cache=PreprocCache.load(tmpdir, rank),
                )
                x = session.share_from_cache("input/x", frac_bits=0, ring_bits=ring_bits, name="x", count_preproc=False)
                materialize_ltrand_preproc_from_subsetprods(
                    session,
                    "trunc_outer",
                    shape=tuple(values_signed.shape),
                    input_ring_bits=ring_bits,
                    trunc_bits=trunc_bits,
                    digit_bits=2,
                    output_ring_bits=ring_bits,
                    small_ltz_use_b2a=True,
                    include_small_ltz=True,
                )
                preproc_report = session.cost_report()
                session.reset_online_stats()
                preproc = load_ltrand_preproc(
                    session,
                    "trunc_outer",
                    input_ring_bits=ring_bits,
                    trunc_bits=trunc_bits,
                    digit_bits=2,
                    output_ring_bits=ring_bits,
                    frac_bits=0,
                    out_frac_bits=0,
                    small_ltz_use_b2a=True,
                    include_small_ltz=True,
                )
                out = pi_truncate(session, x, preproc=preproc, name="trunc")
                online_report = session.cost_report()
                revealed = out.reveal_encoded()
                result_queue.put((rank, preproc_report, online_report, revealed.cpu()))
            except Exception:
                exception_queue.put(sys.exc_info())

        threads = [Thread(target=_run_party, args=(rank,)) for rank in range(self.WORLD_SIZE)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        try:
            if not exception_queue.empty():
                exc_type, exc, tb = exception_queue.get()
                raise exc.with_traceback(tb)
            results = [result_queue.get() for _ in range(self.WORLD_SIZE)]
            results.sort(key=lambda item: item[0])
            return results[0][1], results[0][2], results[0][3]
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_generated_ltrand_preproc_supports_b2a_small_ltz_and_tensor_shapes(self) -> None:
        preproc_report, online_report, revealed = self._run_truncate_with_generated_preproc()
        values_signed = torch.tensor([[-50, -17, -1, 0], [1, 7, 15, 31]], dtype=torch.int64)
        expected = wrap_signed(ars_shift(values_signed, 4), 8, device=values_signed.device)
        expected_secure_mults = values_signed.numel() * ltrand_subsetprods_mult_count(4, 2, include_small_ltz=True)
        expected_preproc_rounds = ltrand_subsetprods_round_count(4, 2, include_small_ltz=True)
        expected_preproc_bits = values_signed.numel() * (
            subsetprods_open_count(2) * 3
            + subsetprods_open_count(2) * 3
            + subsetprods_open_count(3) * 1
        )

        self.assertEqual(preproc_report["secure_mults"], expected_secure_mults)
        self.assertEqual(preproc_report["online_rounds"], expected_preproc_rounds)
        self.assertEqual(preproc_report["online_bits_per_party"], expected_preproc_bits)
        self.assertEqual(preproc_report["rounds_by_label"], {"prep_subsetprods_mul": expected_preproc_rounds})
        self.assertEqual(preproc_report["online_bits_by_label"], {"prep_subsetprods_mul": expected_preproc_bits})
        self.assertEqual(preproc_report["secure_mults_by_label"], {"prep_subsetprods_mul": expected_secure_mults})

        self.assertTrue(torch.equal(revealed, expected))
        self.assertEqual(tuple(revealed.shape), (2, 4))
        self.assertEqual(online_report["online_rounds"], 3)
        self.assertEqual(online_report["online_bits_per_party"], values_signed.numel() * (8 + 3 + 1))


if __name__ == "__main__":
    unittest.main()
