from __future__ import annotations

import unittest

import torch

from real_mpc_code.bit_packing import (
    pack_unsigned_values,
    packed_num_bytes,
    reduce_packed_unsigned_values,
    should_exact_pack_transport,
    unpack_unsigned_values,
)


class RuntimePackingTests(unittest.TestCase):
    def test_roundtrip_varied_ring_widths(self) -> None:
        for ring_bits in (1, 2, 4, 7, 8, 9, 12, 16, 31, 56, 57):
            values = torch.arange(257, dtype=torch.int64)
            values = torch.bitwise_and(values * 37 + 11, (1 << ring_bits) - 1)
            packed = pack_unsigned_values(values, ring_bits)
            self.assertEqual(int(packed.numel()), packed_num_bytes(int(values.numel()), ring_bits))
            unpacked = unpack_unsigned_values(packed, num_values=int(values.numel()), ring_bits=ring_bits)
            self.assertTrue(torch.equal(unpacked, values), msg=f"ring_bits={ring_bits}")

    def test_roundtrip_large_counts_cross_chunk_boundaries(self) -> None:
        for ring_bits in (9, 12, 31, 56, 57):
            count = 20011
            values = torch.arange(count, dtype=torch.int64)
            values = torch.bitwise_and(values * 1315423911 + 2654435761, (1 << ring_bits) - 1)
            packed = pack_unsigned_values(values, ring_bits)
            self.assertEqual(int(packed.numel()), packed_num_bytes(count, ring_bits))
            unpacked = unpack_unsigned_values(packed, num_values=count, ring_bits=ring_bits)
            self.assertTrue(torch.equal(unpacked, values), msg=f"ring_bits={ring_bits}")

    def test_reduce_packed_unsigned_values_matches_unpack_then_add(self) -> None:
        for ring_bits in (1, 2, 4, 8):
            count = 4099
            values = []
            for rank_idx in range(3):
                value = torch.arange(count, dtype=torch.int64)
                value = torch.bitwise_and(value * (37 + rank_idx * 13) + (11 + rank_idx), (1 << ring_bits) - 1)
                values.append(value)
            gathered = torch.stack([pack_unsigned_values(value, ring_bits) for value in values], dim=0)
            reduced_packed = reduce_packed_unsigned_values(gathered, ring_bits)
            self.assertIsNotNone(reduced_packed)
            unpacked = unpack_unsigned_values(reduced_packed, num_values=count, ring_bits=ring_bits)
            expected = torch.zeros(count, dtype=torch.int64)
            for value in values:
                expected = torch.bitwise_and(expected + value, (1 << ring_bits) - 1)
            self.assertTrue(torch.equal(unpacked, expected), msg=f"ring_bits={ring_bits}")

    def test_exact_preproc_packing_selection_matches_expected_tradeoff(self) -> None:
        self.assertTrue(should_exact_pack_transport(num_values=4096, element_size=1, ring_bits=2))
        self.assertTrue(should_exact_pack_transport(num_values=4096, element_size=1, ring_bits=4))
        self.assertFalse(should_exact_pack_transport(num_values=4096, element_size=1, ring_bits=5))
        self.assertFalse(should_exact_pack_transport(num_values=4096, element_size=1, ring_bits=6))
        self.assertTrue(should_exact_pack_transport(num_values=4096, element_size=4, ring_bits=9))
        self.assertTrue(should_exact_pack_transport(num_values=4096, element_size=4, ring_bits=10))
        self.assertFalse(should_exact_pack_transport(num_values=4096, element_size=8, ring_bits=56))
