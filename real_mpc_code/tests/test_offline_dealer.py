import unittest

try:
    import torch
    from real_mpc_code.offline_dealer import OfflineDealer
    from real_mpc_code.runtime import _unpack_compact_preproc_tensor, wrap_unsigned
    from real_mpc_code.subsetprods_preproc import preload_ltrand_subsetprods_resources, preload_subsetprods_resources
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - exercised in environments without CrypTen
    torch = None
    OfflineDealer = None
    _unpack_compact_preproc_tensor = None
    wrap_unsigned = None
    preload_ltrand_subsetprods_resources = None
    preload_subsetprods_resources = None
    _IMPORT_ERROR = exc


def _payload_tensor(payload: dict[str, object], key: str):
    value = payload[key]
    tensor = _unpack_compact_preproc_tensor(value)
    if tensor is None:
        raise TypeError(f"payload key {key} did not contain a compact tensor")
    return tensor.to(torch.int64)


class OfflineDealerOuterMulTargetRankTests(unittest.TestCase):
    @unittest.skipIf(_IMPORT_ERROR is not None, f"offline dealer unavailable: {_IMPORT_ERROR}")
    def _reconstruct_unsigned_share(
        self,
        payload0: dict[str, object],
        payload1: dict[str, object],
        *,
        key: str,
        ring_bits: int,
    ):
        share0 = wrap_unsigned(_payload_tensor(payload0, key), int(ring_bits), device="cpu")
        share1 = wrap_unsigned(_payload_tensor(payload1, key), int(ring_bits), device="cpu")
        return wrap_unsigned(share0 + share1, int(ring_bits), device="cpu")

    @unittest.skipIf(_IMPORT_ERROR is not None, f"offline dealer unavailable: {_IMPORT_ERROR}")
    def test_target_rank_outer_mul_triple_reconstructs_ring1(self) -> None:
        common = dict(world_size=2, frac_bits=0, total_bits=16, device="cpu", payload_device="cpu", seed=123)
        dealer0 = OfflineDealer(target_rank=0, **common)
        dealer1 = OfflineDealer(target_rank=1, **common)
        dealer0.add_outer_mul_triple("triple", (3,), lower_count=4, upper_count=5, ring_bits=1)
        dealer1.add_outer_mul_triple("triple", (3,), lower_count=4, upper_count=5, ring_bits=1)
        payload0 = dealer0.export_payloads()
        payload1 = dealer1.export_payloads()
        a = self._reconstruct_unsigned_share(payload0, payload1, key="triple/a", ring_bits=1)
        b = self._reconstruct_unsigned_share(payload0, payload1, key="triple/b", ring_bits=1)
        c = self._reconstruct_unsigned_share(payload0, payload1, key="triple/c", ring_bits=1)
        expected = torch.bitwise_and(b.unsqueeze(-1), a.unsqueeze(-2)).reshape(3, 20)
        self.assertTrue(torch.equal(c, expected))

    @unittest.skipIf(_IMPORT_ERROR is not None, f"offline dealer unavailable: {_IMPORT_ERROR}")
    def test_target_rank_outer_mul_triple_reconstructs_wide_ring(self) -> None:
        common = dict(world_size=2, frac_bits=0, total_bits=16, device="cpu", payload_device="cpu", seed=456)
        dealer0 = OfflineDealer(target_rank=0, **common)
        dealer1 = OfflineDealer(target_rank=1, **common)
        dealer0.add_outer_mul_triple("triple", (2,), lower_count=3, upper_count=4, ring_bits=7)
        dealer1.add_outer_mul_triple("triple", (2,), lower_count=3, upper_count=4, ring_bits=7)
        payload0 = dealer0.export_payloads()
        payload1 = dealer1.export_payloads()
        a = self._reconstruct_unsigned_share(payload0, payload1, key="triple/a", ring_bits=7)
        b = self._reconstruct_unsigned_share(payload0, payload1, key="triple/b", ring_bits=7)
        c = self._reconstruct_unsigned_share(payload0, payload1, key="triple/c", ring_bits=7)
        expected = wrap_unsigned((b.unsqueeze(-1) * a.unsqueeze(-2)).reshape(2, 12), 7, device="cpu")
        self.assertTrue(torch.equal(c, expected))

    @unittest.skipIf(_IMPORT_ERROR is not None, f"offline dealer unavailable: {_IMPORT_ERROR}")
    def test_subsetprod_leaf_stores_single_ring1_randbit(self) -> None:
        dealer = OfflineDealer(world_size=2, frac_bits=0, total_bits=16, device="cpu", payload_device="cpu", seed=789)
        preload_subsetprods_resources(
            dealer,
            "leaf",
            (3,),
            bit_width=1,
            mask_ring_bits=7,
            output_ring_bits=3,
        )
        payloads = dealer.export_payloads()
        payload0 = payloads[0]
        payload1 = payloads[1]
        self.assertIn("leaf/randbit/mask_bit_arith", payload0)
        self.assertNotIn("leaf/randbit_mask/mask_bit_arith", payload0)
        self.assertNotIn("leaf/randbit_output/mask_bit_arith", payload0)
        stored = self._reconstruct_unsigned_share(
            payload0,
            payload1,
            key="leaf/randbit/mask_bit_arith",
            ring_bits=3,
        )
        self.assertTrue(torch.all((stored == 0) | (stored == 1)))

    @unittest.skipIf(_IMPORT_ERROR is not None, f"offline dealer unavailable: {_IMPORT_ERROR}")
    def test_ltrand_preload_stores_single_r1_share(self) -> None:
        dealer = OfflineDealer(world_size=2, frac_bits=0, total_bits=16, device="cpu", payload_device="cpu", seed=321)
        preload_ltrand_subsetprods_resources(
            dealer,
            "lt",
            (2, 3),
            input_ring_bits=8,
            trunc_bits=4,
            digit_bits=2,
            output_ring_bits=8,
            small_ltz_use_b2a=True,
            include_small_ltz=True,
        )
        payload0 = dealer.export_payloads()[0]
        self.assertIn("lt/ideal_r1_mask", payload0)
        self.assertIn("lt/ideal_r1_output", payload0)
        self.assertNotIn("lt/ideal_r1", payload0)
        self.assertIn("lt/ideal_rhigh", payload0)
        stored_r1 = _payload_tensor(payload0, "lt/ideal_r1_output")
        self.assertEqual(tuple(stored_r1.shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
