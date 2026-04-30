from __future__ import annotations

import argparse
import os
import unittest
from unittest import mock

from real_mpc_code.ring_plans import apply_ring_plan_to_args
from real_mpc_code.precision_configs import retarget_gelu_config, retarget_layernorm_config

try:
    import torch

    from real_mpc_code.gpt2_inference import _attention_scale_shift_bits, _scale_attention_scores_plain
    from real_mpc_code.runtime import trunc_div_power_of_two, wrap_signed

    _TORCH_IMPORT_ERROR = None
except ModuleNotFoundError as exc:  # pragma: no cover - exercised in lean test envs
    torch = None  # type: ignore[assignment]
    _attention_scale_shift_bits = None  # type: ignore[assignment]
    _scale_attention_scores_plain = None  # type: ignore[assignment]
    trunc_div_power_of_two = None  # type: ignore[assignment]
    wrap_signed = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc


class RingPlanTests(unittest.TestCase):
    def test_f12_ring36_plan_overrides_width_but_preserves_fraction(self) -> None:
        args = argparse.Namespace(ring_plan="f12_ring36", truncation_mode="local", frac_bits=16, total_bits=56)

        plan = apply_ring_plan_to_args(args)

        self.assertEqual(plan.name, "f12_ring36")
        self.assertEqual(args.frac_bits, 12)
        self.assertEqual(args.total_bits, 36)

    def test_f12_ring52_plan_overrides_width_but_preserves_fraction(self) -> None:
        args = argparse.Namespace(ring_plan="f12_ring52", truncation_mode="local", frac_bits=16, total_bits=56)

        plan = apply_ring_plan_to_args(args)

        self.assertEqual(plan.name, "f12_ring52")
        self.assertEqual(args.frac_bits, 12)
        self.assertEqual(args.total_bits, 52)

    def test_f10_ring_plans_override_width_and_fraction(self) -> None:
        for plan_name, expected_ring in (("f10_ring48", 48), ("f10_ring32", 32), ("f10_ring30", 30)):
            args = argparse.Namespace(ring_plan=plan_name, truncation_mode="local", frac_bits=12, total_bits=56)

            plan = apply_ring_plan_to_args(args)

            self.assertEqual(plan.name, plan_name)
            self.assertEqual(args.frac_bits, 10)
            self.assertEqual(args.total_bits, expected_ring)

    def test_f12_ring36_plan_is_local_truncation_only(self) -> None:
        args = argparse.Namespace(ring_plan="f12_ring36", truncation_mode="exact", frac_bits=12, total_bits=52)

        with self.assertRaises(ValueError):
            apply_ring_plan_to_args(args)

    def test_f12_ring36_plan_rejects_deferred_layernorm_override(self) -> None:
        args = argparse.Namespace(ring_plan="f12_ring36", truncation_mode="local", frac_bits=12, total_bits=56)

        with mock.patch.dict(os.environ, {"ACTFUNCTION_LAYERNORM_DEFER_INNER_FINAL_TRUNC": "1"}):
            with self.assertRaises(ValueError):
                apply_ring_plan_to_args(args)

    def test_f10_retargets_selected_nonlinearity_configs(self) -> None:
        gelu = {
            "input_frac_bits": 12,
            "quantized_frac_bits": 5,
            "trunc_bits": 7,
            "segments": [{"center_code": 0, "coefficients_q12": [4, -8, 12]}],
        }
        gelu10 = retarget_gelu_config(gelu, frac_bits=10)
        self.assertEqual(gelu10["input_frac_bits"], 10)
        self.assertEqual(gelu10["trunc_bits"], 5)
        self.assertEqual(gelu10["segments"][0]["coefficients_q12"], [1, -2, 3])

        layernorm = {
            "frac_bits": 12,
            "rsqrt_input_frac_bits": 24,
            "quantized_frac_bits": 12,
            "trunc_bits": 12,
            "compare_ring_bits": 37,
            "breakpoints_code": [4096, 8192],
            "normalized_breakpoints_code": [4096, 8192],
            "segments": [
                {"left_code": 4096, "right_code": 8192, "center_code": 6144, "coefficients_q12": [2048]},
            ],
        }
        layernorm10 = retarget_layernorm_config(layernorm, frac_bits=10, ring_bits=30)
        self.assertEqual(layernorm10["frac_bits"], 10)
        self.assertEqual(layernorm10["rsqrt_input_frac_bits"], 20)
        self.assertEqual(layernorm10["trunc_bits"], 10)
        self.assertEqual(layernorm10["breakpoints_code"], [1024, 2048])
        self.assertEqual(layernorm10["segments"][0]["coefficients_q12"], [512])
        self.assertLessEqual(layernorm10["compare_ring_bits"], 30)

    @unittest.skipIf(_TORCH_IMPORT_ERROR is not None, f"torch unavailable: {_TORCH_IMPORT_ERROR}")
    def test_attention_scale_uses_dyadic_shift_for_head_dim_64(self) -> None:
        self.assertEqual(_attention_scale_shift_bits(64), 3)
        self.assertIsNone(_attention_scale_shift_bits(80))

    @unittest.skipIf(_TORCH_IMPORT_ERROR is not None, f"torch unavailable: {_TORCH_IMPORT_ERROR}")
    def test_dyadic_attention_scale_keeps_f12_metadata_value(self) -> None:
        scores_raw = torch.tensor([-3 * (1 << 15), 0, 5 * (1 << 15)], dtype=torch.int64)
        out = _scale_attention_scores_plain(
            scores_raw,
            scale_encoded=int(round((1.0 / 8.0) * (1 << 12))),
            scale_shift_bits=3,
            frac_bits=12,
            ring_bits=36,
            device=torch.device("cpu"),
        )
        expected = wrap_signed(trunc_div_power_of_two(scores_raw, 12 + 3), 36, device=torch.device("cpu"))

        self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
