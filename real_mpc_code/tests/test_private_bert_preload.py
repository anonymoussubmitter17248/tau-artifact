from __future__ import annotations

import unittest

from real_mpc_code.bert_inference import preload_private_bert
from real_mpc_code.offline_dealer import OfflineDealer


class PrivateBERTPreloadTest(unittest.TestCase):
    def test_secret_shared_preload_uses_masked_right_fixed_linears(self) -> None:
        dealer = OfflineDealer(world_size=2, frac_bits=12, total_bits=56, seed=123)
        preload_private_bert(
            dealer,
            preset="bert-base",
            input_shape=(1, 8),
            prefix="bert",
        )

        keys = set(dealer.caches[0].payload)
        expected_present = {
            "bert/layer0/query/matmul/a",
            "bert/layer0/query/matmul/b",
            "bert/layer0/query/matmul/base",
            "bert/layer0/query/matmul/masked_right",
            "bert/layer0/key/matmul/a",
            "bert/layer0/key/matmul/b",
            "bert/layer0/key/matmul/base",
            "bert/layer0/key/matmul/masked_right",
            "bert/layer0/value/matmul/a",
            "bert/layer0/value/matmul/b",
            "bert/layer0/value/matmul/base",
            "bert/layer0/value/matmul/masked_right",
            "bert/layer0/attn_out/matmul/a",
            "bert/layer0/attn_out/matmul/b",
            "bert/layer0/attn_out/matmul/base",
            "bert/layer0/attn_out/matmul/masked_right",
            "bert/layer0/ffn_in/matmul/a",
            "bert/layer0/ffn_in/matmul/b",
            "bert/layer0/ffn_in/matmul/base",
            "bert/layer0/ffn_in/matmul/masked_right",
            "bert/layer0/ffn_out/matmul/a",
            "bert/layer0/ffn_out/matmul/b",
            "bert/layer0/ffn_out/matmul/base",
            "bert/layer0/ffn_out/matmul/masked_right",
        }
        expected_absent = {
            "bert/layer0/query/matmul/c",
            "bert/layer0/key/matmul/c",
            "bert/layer0/value/matmul/c",
            "bert/layer0/attn_out/matmul/c",
            "bert/layer0/ffn_in/matmul/c",
            "bert/layer0/ffn_out/matmul/c",
        }

        self.assertTrue(expected_present.issubset(keys))
        self.assertTrue(expected_absent.isdisjoint(keys))


if __name__ == "__main__":
    unittest.main()
