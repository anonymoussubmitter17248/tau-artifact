from __future__ import annotations

import unittest

from real_mpc_code.gpt2_inference import DEFAULT_MODEL_DIR, preload_private_gpt2
from real_mpc_code.offline_dealer import OfflineDealer


class PrivateGPT2PreloadTest(unittest.TestCase):
    def test_secret_shared_preload_uses_masked_right_fixed_linears(self) -> None:
        dealer = OfflineDealer(world_size=2, frac_bits=12, total_bits=56, seed=123)
        preload_private_gpt2(
            dealer,
            model_dir=DEFAULT_MODEL_DIR,
            input_shape=(1, 8),
            prefix="gpt2",
            output_positions=1,
        )

        keys = set(dealer.caches[0].payload)
        expected_present = {
            "gpt2/layer0/qkv/matmul/a",
            "gpt2/layer0/qkv/matmul/b",
            "gpt2/layer0/qkv/matmul/base",
            "gpt2/layer0/qkv/matmul/masked_right",
            "gpt2/layer0/attn_proj/matmul/a",
            "gpt2/layer0/attn_proj/matmul/b",
            "gpt2/layer0/attn_proj/matmul/base",
            "gpt2/layer0/attn_proj/matmul/masked_right",
            "gpt2/layer0/mlp_fc/matmul/a",
            "gpt2/layer0/mlp_fc/matmul/b",
            "gpt2/layer0/mlp_fc/matmul/base",
            "gpt2/layer0/mlp_fc/matmul/masked_right",
            "gpt2/layer0/mlp_proj/matmul/a",
            "gpt2/layer0/mlp_proj/matmul/b",
            "gpt2/layer0/mlp_proj/matmul/base",
            "gpt2/layer0/mlp_proj/matmul/masked_right",
            "gpt2/lm_head/matmul/a",
            "gpt2/lm_head/matmul/b",
            "gpt2/lm_head/matmul/base",
            "gpt2/lm_head/matmul/masked_right",
        }
        expected_absent = {
            "gpt2/layer0/qkv/matmul/c",
            "gpt2/layer0/attn_proj/matmul/c",
            "gpt2/layer0/mlp_fc/matmul/c",
            "gpt2/layer0/mlp_proj/matmul/c",
            "gpt2/lm_head/matmul/c",
        }

        self.assertTrue(expected_present.issubset(keys))
        self.assertTrue(expected_absent.isdisjoint(keys))


if __name__ == "__main__":
    unittest.main()
