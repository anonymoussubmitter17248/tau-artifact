from __future__ import annotations

import unittest

try:
    import torch
    from real_mpc_code.bert_inference import synthetic_bert_input_encoded
except ModuleNotFoundError:  # pragma: no cover - environment-dependent test skip
    torch = None
    synthetic_bert_input_encoded = None


@unittest.skipIf(torch is None, "torch is not installed in the default local python")
class BertInputGenerationTests(unittest.TestCase):
    def test_post_embedding_layernorm_input_is_centered_per_token(self) -> None:
        frac_bits = 12
        encoded = synthetic_bert_input_encoded(
            preset="bert-large",
            batch_size=2,
            seq_len=8,
            frac_bits=frac_bits,
            total_bits=60,
            device="cpu",
            seed=20260413,
            std=0.25,
            input_mode="post_embedding_layernorm",
        )
        decoded = encoded.to(torch.float32) / float(1 << frac_bits)
        token_means = decoded.mean(dim=-1)
        token_vars = decoded.var(dim=-1, unbiased=False)
        self.assertLess(float(token_means.abs().max().item()), 5e-3)
        self.assertLess(float((token_vars - 1.0).abs().max().item()), 2e-2)

    def test_raw_and_post_layernorm_modes_differ(self) -> None:
        kwargs = dict(
            preset="bert-base",
            batch_size=1,
            seq_len=4,
            frac_bits=12,
            total_bits=60,
            device="cpu",
            seed=20260413,
            std=0.25,
        )
        raw = synthetic_bert_input_encoded(**kwargs, input_mode="raw")
        normalized = synthetic_bert_input_encoded(**kwargs, input_mode="post_embedding_layernorm")
        self.assertFalse(torch.equal(raw, normalized))


if __name__ == "__main__":
    unittest.main()
