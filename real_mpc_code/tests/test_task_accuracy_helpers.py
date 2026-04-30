from __future__ import annotations

import math
import unittest

try:
    import torch
    from real_mpc_code.task_accuracy import apply_public_prefix_masked_softmax
except ModuleNotFoundError:  # pragma: no cover - environment-dependent test skip
    torch = None
    apply_public_prefix_masked_softmax = None


@unittest.skipIf(torch is None, "torch is not installed in the default local python")
class TaskAccuracyHelpersTest(unittest.TestCase):
    def test_public_prefix_masked_softmax_zeros_masked_suffix(self) -> None:
        rows = torch.tensor(
            [
                [2.0, 0.0, -10000.0, -10000.0],
                [1.0, -1.0, -2.0, -3.0],
            ],
            dtype=torch.float64,
        )

        out = apply_public_prefix_masked_softmax(
            rows,
            row_softmax_fn=lambda x: torch.softmax(x, dim=-1),
            mask_threshold=-1.0e4,
        )

        expected_prefix = torch.softmax(torch.tensor([2.0, 0.0]), dim=-1)
        self.assertAlmostEqual(float(out[0, 0]), float(expected_prefix[0]), places=6)
        self.assertAlmostEqual(float(out[0, 1]), float(expected_prefix[1]), places=6)
        self.assertEqual(float(out[0, 2]), 0.0)
        self.assertEqual(float(out[0, 3]), 0.0)
        self.assertAlmostEqual(float(out[0].sum()), 1.0, places=6)
        self.assertTrue(torch.allclose(out[1], torch.softmax(rows[1], dim=-1).to(torch.float32), atol=1e-6))

    def test_public_prefix_masked_softmax_is_batch_stable(self) -> None:
        masked_row = torch.tensor([[1.5, 0.5, -10000.0, -10000.0]], dtype=torch.float64)
        reference = apply_public_prefix_masked_softmax(
            masked_row,
            row_softmax_fn=lambda x: torch.softmax(x, dim=-1),
            mask_threshold=-1.0e4,
        )[0]
        batched = apply_public_prefix_masked_softmax(
            torch.cat([masked_row, torch.tensor([[3.0, 2.0, 1.0, 0.0]], dtype=torch.float64)], dim=0),
            row_softmax_fn=lambda x: torch.softmax(x, dim=-1),
            mask_threshold=-1.0e4,
        )[0]
        self.assertTrue(torch.allclose(reference, batched, atol=1e-6))

    def test_public_prefix_masked_softmax_uniform_on_empty_row(self) -> None:
        rows = torch.full((1, 4), -10000.0, dtype=torch.float64)
        out = apply_public_prefix_masked_softmax(
            rows,
            row_softmax_fn=lambda x: torch.softmax(x, dim=-1),
            mask_threshold=-1.0e4,
        )
        self.assertTrue(torch.allclose(out, torch.full_like(out, 0.25), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
