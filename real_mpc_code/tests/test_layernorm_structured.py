from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch

from real_mpc_code.layernorm_structured import (
    layernorm_structured_metadata,
    layernorm_structured_runtime_mode,
    layernorm_structured_runtime_enabled,
    structured_interval_index,
)


ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research_exploration"


def _threshold_payload(bit_width: int, thresholds: tuple[int, ...]) -> torch.Tensor:
    size = 1 << int(bit_width)
    values = torch.arange(size, dtype=torch.int64)
    return (values.unsqueeze(0) >= torch.tensor(thresholds, dtype=torch.int64).unsqueeze(-1)).to(torch.int64)


class StructuredLayerNormMetadataTest(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        self.config = json.loads((RESEARCH / "selected_layernorm_rsqrt_targets.json").read_text())["0.001"]
        self.metadata = layernorm_structured_metadata(self.config)

    def test_selected_config_uses_structured_runtime_path(self) -> None:
        self.assertTrue(layernorm_structured_runtime_enabled(self.config))
        self.assertEqual(layernorm_structured_runtime_mode(override=None), "normalized_two_stage")
        with self.assertRaises(ValueError):
            layernorm_structured_runtime_mode(override="normalized_lut")
        self.assertEqual(self.metadata.exponent_compare_digit_bits, 4)
        self.assertEqual(self.metadata.norm_compare_digit_bits, 3)
        self.assertEqual(self.metadata.normalize_trunc_digit_bits, int(self.config["trunc_digit_bits"]))
        self.assertEqual(self.metadata.norm_lut_base_code, int(self.config["normalized_breakpoints_code"][0]))
        self.assertEqual(self.metadata.norm_lut_input_bits, 12)

    def test_merged_thresholds_compress_structured_coefficients(self) -> None:
        self.assertEqual(len(self.metadata.merged_coeffs_q12), len(self.metadata.merged_thresholds) + 1)
        self.assertLess(len(self.metadata.merged_thresholds), len(self.config["breakpoints_code"]))
        self.assertEqual(self.metadata.merged_thresholds[0], int(self.config["breakpoints_code"][0]))

    def test_norm_lut_threshold_payload_matches_exact_threshold_bits(self) -> None:
        payload = _threshold_payload(self.metadata.norm_lut_input_bits, self.metadata.norm_lut_thresholds)
        thresholds = tuple(int(value) for value in self.config["normalized_breakpoints_code"][1:-1])
        for code in range(int(self.config["normalized_breakpoints_code"][0]), int(self.config["normalized_breakpoints_code"][-1])):
            offset = code - int(self.metadata.norm_lut_base_code)
            expected = [1 if code >= threshold else 0 for threshold in thresholds]
            actual = payload[:, offset].tolist()
            self.assertEqual(actual, expected, msg=f"threshold payload mismatch for normalized code={code}")

    def test_structured_coefficients_match_flat_segments(self) -> None:
        normalized_breakpoints = tuple(int(value) for value in self.config["normalized_breakpoints_code"])
        exponent_index = {exp_idx: idx for idx, exp_idx in enumerate(self.metadata.exponent_values)}
        for segment in self.config["segments"]:
            expected = int(segment["coefficients_q12"][0])
            for code in (
                int(segment["left_code"]),
                int(segment["center_code"]),
                int(segment["right_code"]) - 1,
            ):
                exp_idx = max(0, int(code).bit_length() - int(self.config["quantized_frac_bits"]) - 1)
                norm_code = int(code) >> exp_idx
                region_idx = structured_interval_index(normalized_breakpoints, norm_code)
                self.assertEqual(
                    self.metadata.coeff_table_q12[exponent_index[exp_idx]][region_idx],
                    expected,
                    msg=f"structured coefficient mismatch for code={code}",
                )

    def test_selected_scale_mul_plus_trunc_matches_secret_shift(self) -> None:
        exponent_index = {exp_idx: idx for idx, exp_idx in enumerate(self.metadata.exponent_values)}
        shift = int(self.metadata.exponent_scale_frac_bits)
        max_product = 0
        for segment in self.config["segments"]:
            for code in (
                int(segment["left_code"]),
                int(segment["center_code"]),
                int(segment["right_code"]) - 1,
            ):
                exp_idx = max(0, int(code).bit_length() - int(self.config["quantized_frac_bits"]) - 1)
                scale = int(self.metadata.exponent_scale_coeffs[exponent_index[exp_idx]])
                product = int(code) * scale
                max_product = max(max_product, product)
                self.assertEqual(product >> shift, int(code) >> exp_idx)
        self.assertLess(max_product.bit_length(), 55)


if __name__ == "__main__":
    unittest.main()
