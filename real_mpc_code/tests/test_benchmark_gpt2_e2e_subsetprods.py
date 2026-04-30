from __future__ import annotations

import unittest
from collections import ChainMap
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import torch

try:
    from real_mpc_code.benchmark_gpt2_e2e_subsetprods import (
        _GroupedSmallLTZBatch,
        ROOT,
        _base_preproc_cache_meta,
        _clone_preproc_payload,
        _effective_payload_bytes_from_communicator,
        _finalize_grouped_small_ltz_batch_outputs,
        _is_forbidden_nonlinear_exact_ltrand,
        _is_remaining_local_ltrand,
        _make_grouped_small_ltz_batches,
        _make_small_ltz_resource_payloads,
        _make_small_ltz_materialization_waves,
        _small_ltz_generated_payload_bytes,
        _split_small_ltz_generated_specs,
        _SubsetprodsE2EBaseDealer,
        _materialize_grouped_small_ltz_batches,
        _theoretical_communication_bytes_from_report,
    )
    _IMPORT_ERROR = None
except ModuleNotFoundError as exc:  # pragma: no cover - exercised in lean test envs
    _GroupedSmallLTZBatch = None  # type: ignore[assignment]
    _materialize_grouped_small_ltz_batches = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc
try:
    from real_mpc_code.subsetprods_preproc import SmallLTZSubsetProdsSpec
except ModuleNotFoundError:  # pragma: no cover - exercised in lean test envs
    @dataclass(frozen=True)
    class SmallLTZSubsetProdsSpec:
        prefix: str
        shape: tuple[int, ...]
        compare_ring_bits: int
        output_ring_bits: int
        table_ring_bits: int

try:
    from real_mpc_code.radix_softmax import RealRadixSoftmaxConfig, preload_radix_softmax
except ModuleNotFoundError:  # pragma: no cover - exercised in lean test envs
    RealRadixSoftmaxConfig = None  # type: ignore[assignment]
    preload_radix_softmax = None  # type: ignore[assignment]


class _FakePreprocCache:
    def __init__(self) -> None:
        self.payload: dict[str, object] = {}

    def set(self, key: str, value: torch.Tensor, *, ring_bits: int) -> None:
        self.payload[key] = value.clone()


class _FakeSession:
    def __init__(self) -> None:
        self.preproc_cache = _FakePreprocCache()
        self.released_prefixes: list[str] = []

    def release_preproc(self, *, prefixes: list[str], clear_cuda_cache: bool) -> None:
        self.released_prefixes.extend(str(prefix) for prefix in prefixes)


class GroupedSmallLTZBatchTests(unittest.TestCase):
    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_local_and_probabilistic_modes_do_not_keep_softmax_refine_exact_ltrand(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            self.assertFalse(_is_remaining_local_ltrand("gpt2/layer0/attn/softmax/refine_tr"))
            self.assertFalse(_is_remaining_local_ltrand("gpt2/layer0/attn/softmax_codeexp/refine/tr"))
            self.assertTrue(_is_forbidden_nonlinear_exact_ltrand("gpt2/layer0/attn/softmax/refine_tr"))
            self.assertTrue(_is_forbidden_nonlinear_exact_ltrand("gpt2/layer0/attn/softmax_codeexp/refine/tr"))

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_legacy_softmax_refine_mode_keeps_exact_ltrand(self) -> None:
        with patch.dict("os.environ", {"ACTFUNCTION_SOFTMAX_REFINE_TRUNC_IMPL": "legacy_exact"}, clear=False):
            self.assertTrue(_is_remaining_local_ltrand("gpt2/layer0/attn/softmax/refine_tr"))
            self.assertTrue(_is_remaining_local_ltrand("gpt2/layer0/attn/softmax_codeexp/refine/tr"))
            self.assertFalse(_is_forbidden_nonlinear_exact_ltrand("gpt2/layer0/attn/softmax/refine_tr"))
            self.assertFalse(_is_forbidden_nonlinear_exact_ltrand("gpt2/layer0/attn/softmax_codeexp/refine/tr"))

    @unittest.skipIf(_IMPORT_ERROR is not None or RealRadixSoftmaxConfig is None, "softmax benchmark helpers unavailable")
    def test_radix_softmax_preload_skips_refine_exact_ltrand_outside_exact_mode(self) -> None:
        config = RealRadixSoftmaxConfig.default(device="cpu")
        prefixes_by_mode: dict[str, list[str]] = {}
        with patch.dict("os.environ", {}, clear=False):
            for mode in ("local", "probabilistic"):
                dealer = _SubsetprodsE2EBaseDealer(
                    world_size=2,
                    frac_bits=12,
                    total_bits=56 if mode == "local" else 52,
                    device="cpu",
                    payload_device="cpu",
                    seed=123,
                    truncation_mode=mode,
                )
                preload_radix_softmax(
                    dealer,
                    shape=(1, 1, 128),
                    config=config,
                    prefix="gpt2/layer0/attn/softmax",
                )
                prefixes_by_mode[mode] = [spec.prefix for spec in dealer.ltrand_specs]
        for mode, prefixes in prefixes_by_mode.items():
            self.assertFalse(any(prefix.endswith("/refine_tr") for prefix in prefixes), msg=mode)

    @unittest.skipIf(_IMPORT_ERROR is not None or RealRadixSoftmaxConfig is None, "softmax benchmark helpers unavailable")
    def test_radix_softmax_preload_keeps_refine_exact_ltrand_in_legacy_mode(self) -> None:
        config = RealRadixSoftmaxConfig.default(device="cpu")
        prefixes_by_mode: dict[str, list[str]] = {}
        with patch.dict("os.environ", {"ACTFUNCTION_SOFTMAX_REFINE_TRUNC_IMPL": "legacy_exact"}, clear=False):
            for mode in ("local", "probabilistic"):
                dealer = _SubsetprodsE2EBaseDealer(
                    world_size=2,
                    frac_bits=12,
                    total_bits=56 if mode == "local" else 52,
                    device="cpu",
                    payload_device="cpu",
                    seed=123,
                    truncation_mode=mode,
                )
                preload_radix_softmax(
                    dealer,
                    shape=(1, 1, 128),
                    config=config,
                    prefix="gpt2/layer0/attn/softmax",
                )
                prefixes_by_mode[mode] = [spec.prefix for spec in dealer.ltrand_specs]
        for mode, prefixes in prefixes_by_mode.items():
            self.assertTrue(any(prefix.endswith("/refine_tr") for prefix in prefixes), msg=mode)

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_base_preproc_cache_meta_tracks_layernorm_runtime_mode(self) -> None:
        common = dict(
            world_size=2,
            frac_bits=12,
            total_bits=56,
            truncation_mode="local",
            model_dir=ROOT / "research_exploration" / "models" / "gpt2",
            gelu_path=ROOT / "research_exploration" / "selected_quantized_quadratic_gelu_targets.json",
            layernorm_path=ROOT / "research_exploration" / "selected_layernorm_rsqrt_targets.json",
            input_shape=(1, 128),
            prefix="gpt2",
            model_weight_visibility="private",
            output_positions=1,
        )
        with patch.dict("os.environ", {}, clear=False):
            default_meta = _base_preproc_cache_meta(**common)
        with patch.dict("os.environ", {"ACTFUNCTION_LAYERNORM_STRUCTURED_RUNTIME": "0"}, clear=False):
            flat_meta = _base_preproc_cache_meta(**common)
        with patch.dict("os.environ", {"ACTFUNCTION_INSECURE_PLAINTEXT_LAYERNORM": "1"}, clear=False):
            insecure_meta = _base_preproc_cache_meta(**common)

        self.assertNotEqual(default_meta, flat_meta)
        self.assertNotEqual(default_meta, insecure_meta)
        self.assertIn("protocols_py_mtime_ns", default_meta)
        self.assertIn("layernorm_structured_py_mtime_ns", default_meta)

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_clone_preproc_payload_reuses_static_tensors(self) -> None:
        raw = torch.arange(4, dtype=torch.int64)
        compact = {"compact_preproc_tensor": True, "tensor": torch.arange(3, dtype=torch.uint8)}
        payload = {
            "raw": raw,
            "compact": compact,
            "meta": ("x", 1),
        }

        cloned = _clone_preproc_payload(payload)

        self.assertIsInstance(cloned, ChainMap)
        self.assertIs(cloned["raw"], raw)
        self.assertIs(cloned["compact"], compact)
        self.assertIs(cloned["compact"]["tensor"], compact["tensor"])
        cloned["extra"] = 7
        self.assertNotIn("extra", payload)

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_effective_payload_bytes_and_theory_helpers(self) -> None:
        self.assertEqual(
            _effective_payload_bytes_from_communicator({"bytes": 200, "payload_bytes": 120}),
            120,
        )
        self.assertEqual(
            _effective_payload_bytes_from_communicator({"bytes": 200}),
            100,
        )
        self.assertEqual(
            _theoretical_communication_bytes_from_report(
                {
                    "online_bits_per_party": 13,
                    "preproc_communication_bits_per_party": 10,
                }
            ),
            3,
        )

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_materialize_grouped_small_ltz_batches_fuses_generated_specs(self) -> None:
        session = _FakeSession()

        grouped_spec = SmallLTZSubsetProdsSpec(
            prefix="grouped",
            shape=(2, 3),
            compare_ring_bits=3,
            output_ring_bits=3,
            table_ring_bits=1,
        )
        output_specs = [
            SmallLTZSubsetProdsSpec(prefix="out0", shape=(3,), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
            SmallLTZSubsetProdsSpec(prefix="out1", shape=(3,), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
        ]
        chunk_specs = (
            SmallLTZSubsetProdsSpec(prefix="chunk0", shape=(2,), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
            SmallLTZSubsetProdsSpec(prefix="chunk1", shape=(1,), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
        )
        chunked_output = SmallLTZSubsetProdsSpec(prefix="chunked", shape=(3,), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1)
        batches = [
            _GroupedSmallLTZBatch(generated_specs=(grouped_spec,), output_specs=output_specs),
            _GroupedSmallLTZBatch(generated_specs=chunk_specs, output_specs=[chunked_output], split_axis=0),
        ]

        captured_specs: list[SmallLTZSubsetProdsSpec] = []

        def _fake_materialize(_session, specs, *, mul_label: str = "prep_subsetprods_mul") -> None:
            del mul_label
            captured_specs.extend(specs)
            for spec in specs:
                shape = tuple(int(dim) for dim in spec.shape)
                count = int(torch.tensor(shape).prod().item())
                shift = torch.arange(count, dtype=torch.int64).reshape(shape)
                table = torch.bitwise_and(shift + 1, 1)
                _session.preproc_cache.payload[f"{spec.prefix}/shift_mask"] = shift
                _session.preproc_cache.payload[f"{spec.prefix}/ltz_table"] = table

        with patch(
            "real_mpc_code.benchmark_gpt2_e2e_subsetprods.materialize_small_ltz_preproc_bundle_from_subsetprods",
            side_effect=_fake_materialize,
        ):
            _materialize_grouped_small_ltz_batches(session, batches)

        self.assertEqual([spec.prefix for spec in captured_specs], ["grouped", "chunk0", "chunk1"])
        self.assertTrue(torch.equal(session.preproc_cache.payload["out0/shift_mask"], torch.tensor([0, 1, 2], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out1/shift_mask"], torch.tensor([3, 4, 5], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["chunked/shift_mask"], torch.tensor([0, 1, 0], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out0/ltz_table"], torch.tensor([1, 0, 1], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out1/ltz_table"], torch.tensor([0, 1, 0], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["chunked/ltz_table"], torch.tensor([1, 0, 1], dtype=torch.int64)))
        self.assertEqual(session.released_prefixes, ["grouped", "chunk0", "chunk1"])

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_make_grouped_small_ltz_batches_respects_small_ltz_batch_cap(self) -> None:
        specs = [
            SmallLTZSubsetProdsSpec(
                prefix=f"group/spec_{idx}",
                shape=(128,),
                compare_ring_bits=7,
                output_ring_bits=1,
                table_ring_bits=1,
            )
            for idx in range(5000)
        ]

        grouped = _make_grouped_small_ltz_batches(
            specs,
            prefix="grouped",
            max_batch_size=4096,
            target_table_entries=6144 * 128 * (1 << 7),
        )

        self.assertEqual(len(grouped), 2)
        self.assertEqual(grouped[0].generated_specs[0].shape, (4096, 128))
        self.assertEqual(len(grouped[0].output_specs), 4096)
        self.assertEqual(grouped[1].generated_specs[0].shape, (904, 128))
        self.assertEqual(len(grouped[1].output_specs), 904)

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_small_ltz_materialization_waves_respect_payload_cap(self) -> None:
        specs = [
            SmallLTZSubsetProdsSpec(
                prefix=f"group/spec_{idx}",
                shape=(4,),
                compare_ring_bits=7,
                output_ring_bits=1,
                table_ring_bits=1,
            )
            for idx in range(3)
        ]
        grouped = _make_grouped_small_ltz_batches(
            specs,
            prefix="grouped",
            max_batch_size=1,
            target_table_entries=1 << 20,
        )
        self.assertEqual(len(grouped), 3)
        batch_payload_bytes = _small_ltz_generated_payload_bytes(grouped[0].generated_specs[0])
        waves = _make_small_ltz_materialization_waves(
            grouped,
            target_entries=1 << 30,
            target_payload_bytes=batch_payload_bytes,
        )
        self.assertEqual(len(waves), 3)
        self.assertTrue(all(len(wave) == 1 for wave in waves))

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_make_small_ltz_resource_payloads_merges_chunked_target_rank_shards(self) -> None:
        specs = [
            SmallLTZSubsetProdsSpec(
                prefix=f"group/spec_{idx}",
                shape=(4,),
                compare_ring_bits=7,
                output_ring_bits=1,
                table_ring_bits=1,
            )
            for idx in range(2)
        ]

        class _FakeDealer:
            def __init__(self, *, world_size: int, target_rank: int | None = None, **_: object) -> None:
                self.world_size = int(world_size)
                self.target_rank = target_rank
                self.chunk_specs: list[SmallLTZSubsetProdsSpec] = []

            def export_payloads(self):
                if self.target_rank is not None:
                    return {
                        f"{spec.prefix}/tensor": {
                            "compact_preproc_tensor": True,
                            "tensor": torch.tensor([len(spec.prefix)], dtype=torch.int8),
                        }
                        for spec in self.chunk_specs
                    }
                return [
                    {
                        f"{spec.prefix}/tensor": {
                            "compact_preproc_tensor": True,
                            "tensor": torch.tensor([rank + len(spec.prefix)], dtype=torch.int8),
                        }
                        for spec in self.chunk_specs
                    }
                    for rank in range(self.world_size)
                ]

        def _fake_preload(dealer: _FakeDealer, spec_chunk: list[SmallLTZSubsetProdsSpec]) -> None:
            dealer.chunk_specs = list(spec_chunk)

        with patch(
            "real_mpc_code.benchmark_gpt2_e2e_subsetprods._chunk_small_ltz_specs_for_dealer",
            return_value=[[specs[0]], [specs[1]]],
        ), patch(
            "real_mpc_code.benchmark_gpt2_e2e_subsetprods.OfflineDealer",
            _FakeDealer,
        ), patch(
            "real_mpc_code.benchmark_gpt2_e2e_subsetprods.preload_small_ltz_subsetprods_resources_bundle",
            _fake_preload,
        ):
            payload = _make_small_ltz_resource_payloads(
                world_size=2,
                specs=specs,
                seed=123,
                dealer_device="cpu",
                payload_device="cpu",
                target_rank=0,
            )

        self.assertEqual(set(payload), {f"{specs[0].prefix}/tensor", f"{specs[1].prefix}/tensor"})

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_split_small_ltz_generated_specs_bisects_multi_axis_until_payload_fits(self) -> None:
        output_spec = SmallLTZSubsetProdsSpec(
            prefix="gpt2/ln/huge",
            shape=(1, 12, 64, 64, 4),
            compare_ring_bits=20,
            output_ring_bits=1,
            table_ring_bits=1,
        )
        generated_specs, generated_slices = _split_small_ltz_generated_specs(
            output_spec=output_spec,
            prefix="gpt2/ln/huge",
            target_table_entries=100_663_296,
            target_payload_bytes=1 << 30,
        )

        self.assertGreater(len(generated_specs), 64)
        self.assertEqual(len(generated_specs), len(generated_slices))
        for spec in generated_specs:
            self.assertLessEqual(_small_ltz_generated_payload_bytes(spec), 1 << 30)
        coverage = [0 for _ in output_spec.shape]
        for spec, ranges in zip(generated_specs, generated_slices):
            self.assertEqual(tuple(spec.shape), tuple(int(end) - int(start) for start, end in ranges))
            for axis, (start, end) in enumerate(ranges):
                coverage[axis] = max(coverage[axis], int(end))
        self.assertEqual(tuple(coverage), tuple(int(dim) for dim in output_spec.shape))

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_make_grouped_small_ltz_batches_splits_multi_output_batches_by_payload(self) -> None:
        specs = [
            SmallLTZSubsetProdsSpec(
                prefix=f"group/spec_{idx}",
                shape=(12, 1, 64, 4),
                compare_ring_bits=20,
                output_ring_bits=1,
                table_ring_bits=1,
            )
            for idx in range(8)
        ]
        with patch.dict("os.environ", {"ACTFUNCTION_SMALL_LTZ_DEALER_TARGET_BYTES": str(1 << 28)}, clear=False):
            grouped = _make_grouped_small_ltz_batches(
                specs,
                prefix="grouped",
                max_batch_size=4096,
                target_table_entries=100_663_296,
            )

        self.assertGreater(len(grouped), 1)
        self.assertTrue(all(len(batch.output_specs) == 1 for batch in grouped))
        self.assertTrue(any(batch.generated_slices is not None for batch in grouped))
        for batch in grouped:
            for spec in batch.generated_specs:
                self.assertLessEqual(_small_ltz_generated_payload_bytes(spec), 1 << 28)

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_make_grouped_small_ltz_batches_splits_single_output_slice_batches_by_total_payload(self) -> None:
        specs = [
            SmallLTZSubsetProdsSpec(
                prefix="group/spec_0",
                shape=(12, 1, 64, 4),
                compare_ring_bits=20,
                output_ring_bits=1,
                table_ring_bits=1,
            )
        ]
        with patch.dict("os.environ", {"ACTFUNCTION_SMALL_LTZ_DEALER_TARGET_BYTES": str(1 << 28)}, clear=False):
            grouped = _make_grouped_small_ltz_batches(
                specs,
                prefix="grouped",
                max_batch_size=4096,
                target_table_entries=100_663_296,
            )

        self.assertGreater(len(grouped), 1)
        self.assertTrue(all(len(batch.output_specs) == 1 for batch in grouped))
        self.assertTrue(all(batch.generated_slices is not None for batch in grouped))
        for batch in grouped:
            total_payload_bytes = sum(_small_ltz_generated_payload_bytes(spec) for spec in batch.generated_specs)
            self.assertLessEqual(total_payload_bytes, 1 << 28)

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_materialize_grouped_small_ltz_batches_reassembles_slice_chunks(self) -> None:
        session = _FakeSession()
        generated_specs = (
            SmallLTZSubsetProdsSpec(prefix="chunk0", shape=(2, 3), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
            SmallLTZSubsetProdsSpec(prefix="chunk1", shape=(2, 3), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
        )
        output_spec = SmallLTZSubsetProdsSpec(prefix="out", shape=(4, 3), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1)
        batch = _GroupedSmallLTZBatch(
            generated_specs=generated_specs,
            output_specs=[output_spec],
            generated_slices=(
                ((0, 2), (0, 3)),
                ((2, 4), (0, 3)),
            ),
        )

        def _fake_materialize(_session, specs, *, mul_label: str = "prep_subsetprods_mul") -> None:
            del mul_label
            for idx, spec in enumerate(specs):
                shape = tuple(int(dim) for dim in spec.shape)
                value = torch.full(shape, idx + 1, dtype=torch.int64)
                _session.preproc_cache.payload[f"{spec.prefix}/shift_mask"] = value
                _session.preproc_cache.payload[f"{spec.prefix}/ltz_table"] = value

        with patch(
            "real_mpc_code.benchmark_gpt2_e2e_subsetprods.materialize_small_ltz_preproc_bundle_from_subsetprods",
            side_effect=_fake_materialize,
        ):
            _materialize_grouped_small_ltz_batches(session, [batch])

        expected = torch.tensor(
            [[1, 1, 1], [1, 1, 1], [2, 2, 2], [2, 2, 2]],
            dtype=torch.int64,
        )
        self.assertTrue(torch.equal(session.preproc_cache.payload["out/shift_mask"], expected))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out/ltz_table"], expected))

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_materialize_grouped_small_ltz_batches_reassembles_multi_output_slice_chunks(self) -> None:
        session = _FakeSession()
        generated_specs = (
            SmallLTZSubsetProdsSpec(prefix="chunk0", shape=(2, 3), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
            SmallLTZSubsetProdsSpec(prefix="chunk1", shape=(1, 3), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
        )
        output_specs = [
            SmallLTZSubsetProdsSpec(prefix="out0", shape=(3,), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
            SmallLTZSubsetProdsSpec(prefix="out1", shape=(3,), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
            SmallLTZSubsetProdsSpec(prefix="out2", shape=(3,), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),
        ]
        batch = _GroupedSmallLTZBatch(
            generated_specs=generated_specs,
            output_specs=output_specs,
            generated_slices=(
                ((0, 2), (0, 3)),
                ((2, 3), (0, 3)),
            ),
        )

        def _fake_materialize(_session, specs, *, mul_label: str = "prep_subsetprods_mul") -> None:
            del mul_label
            for idx, spec in enumerate(specs):
                shape = tuple(int(dim) for dim in spec.shape)
                value = torch.full(shape, idx + 1, dtype=torch.int64)
                table = torch.full((*shape, 2), idx + 1, dtype=torch.int64)
                _session.preproc_cache.payload[f"{spec.prefix}/shift_mask"] = value
                _session.preproc_cache.payload[f"{spec.prefix}/ltz_table"] = table

        with patch(
            "real_mpc_code.benchmark_gpt2_e2e_subsetprods.materialize_small_ltz_preproc_bundle_from_subsetprods",
            side_effect=_fake_materialize,
        ):
            _materialize_grouped_small_ltz_batches(session, [batch])

        self.assertTrue(torch.equal(session.preproc_cache.payload["out0/shift_mask"], torch.tensor([1, 1, 1], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out1/shift_mask"], torch.tensor([1, 1, 1], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out2/shift_mask"], torch.tensor([2, 2, 2], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out0/ltz_table"], torch.tensor([[1, 1], [1, 1], [1, 1]], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out1/ltz_table"], torch.tensor([[1, 1], [1, 1], [1, 1]], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out2/ltz_table"], torch.tensor([[2, 2], [2, 2], [2, 2]], dtype=torch.int64)))

    @unittest.skipIf(_IMPORT_ERROR is not None, f"benchmark helpers unavailable: {_IMPORT_ERROR}")
    def test_finalize_grouped_small_ltz_batch_outputs_accumulates_partial_slice_batches(self) -> None:
        session = _FakeSession()
        output_spec = SmallLTZSubsetProdsSpec(prefix="out", shape=(4, 3), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1)
        chunk0 = _GroupedSmallLTZBatch(
            generated_specs=(SmallLTZSubsetProdsSpec(prefix="chunk0", shape=(2, 3), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),),
            output_specs=[output_spec],
            generated_slices=(((0, 2), (0, 3)),),
        )
        chunk1 = _GroupedSmallLTZBatch(
            generated_specs=(SmallLTZSubsetProdsSpec(prefix="chunk1", shape=(2, 3), compare_ring_bits=3, output_ring_bits=3, table_ring_bits=1),),
            output_specs=[output_spec],
            generated_slices=(((2, 4), (0, 3)),),
        )
        session.preproc_cache.payload["chunk0/shift_mask"] = torch.tensor([[1, 1, 1], [1, 1, 1]], dtype=torch.int64)
        session.preproc_cache.payload["chunk0/ltz_table"] = torch.tensor([[[1, 1], [1, 1], [1, 1]], [[1, 1], [1, 1], [1, 1]]], dtype=torch.int64)
        _finalize_grouped_small_ltz_batch_outputs(session, chunk0)
        self.assertTrue(torch.equal(session.preproc_cache.payload["out/shift_mask"], torch.tensor([[1, 1, 1], [1, 1, 1], [0, 0, 0], [0, 0, 0]], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out/ltz_table"], torch.tensor([[[1, 1], [1, 1], [1, 1]], [[1, 1], [1, 1], [1, 1]], [[0, 0], [0, 0], [0, 0]], [[0, 0], [0, 0], [0, 0]]], dtype=torch.int64)))
        session.preproc_cache.payload["chunk1/shift_mask"] = torch.tensor([[2, 2, 2], [2, 2, 2]], dtype=torch.int64)
        session.preproc_cache.payload["chunk1/ltz_table"] = torch.tensor([[[2, 2], [2, 2], [2, 2]], [[2, 2], [2, 2], [2, 2]]], dtype=torch.int64)
        _finalize_grouped_small_ltz_batch_outputs(session, chunk1)
        self.assertTrue(torch.equal(session.preproc_cache.payload["out/shift_mask"], torch.tensor([[1, 1, 1], [1, 1, 1], [2, 2, 2], [2, 2, 2]], dtype=torch.int64)))
        self.assertTrue(torch.equal(session.preproc_cache.payload["out/ltz_table"], torch.tensor([[[1, 1], [1, 1], [1, 1]], [[1, 1], [1, 1], [1, 1]], [[2, 2], [2, 2], [2, 2]], [[2, 2], [2, 2], [2, 2]]], dtype=torch.int64)))

if __name__ == "__main__":
    unittest.main()
