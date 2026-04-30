from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from real_mpc_code.paper_registry import (  # noqa: E402
    ACCOUNTING_BERT_TRUNCATION_MODES,
    ACCOUNTING_DEFAULT_LINEAR_MODE,
    APPROVED_BERT_PRESETS,
    PaperBertTimingCase,
)
from research_exploration.current_protocol_cost_workbook_model import (  # noqa: E402
    FRAC_BITS,
    PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
    PUBLIC_SCALE_TRUNC_DIGIT_BITS,
    DEFAULT_BERT_GELU_PATH,
    DEFAULT_BERT_LAYERNORM_PATH,
    Metrics,
    _load_selected_gelu_bundle,
    batched_dot_square_eval,
    batched_mul_vector_scalar_eval,
    bert_fixed_private_linear_eval,
    bert_ring_bits_for_mode,
    build_bert_encoder_model,
    build_selected_bert_layernorm_config,
    gelu_config_poly_degree,
    gelu_formula_metrics,
    get_bert_preset as accounting_bert_preset,
    selected_layernorm_private_eval,
    selected_softmax_eval,
    shared_matmul_with_trunc_eval,
    static_right_matmul_raw_eval,
)

REPORT_JSON = ROOT / "research_exploration" / "bert_accounting_alignment.json"
REPORT_MD = ROOT / "research_exploration" / "bert_accounting_alignment.md"
RUNTIME_PATH = ROOT / "real_mpc_code" / "runtime.py"
BERT_RUNTIME_PATH = ROOT / "real_mpc_code" / "bert_inference.py"
BERT_BENCH_PATH = ROOT / "real_mpc_code" / "benchmark_bert_e2e_subsetprods.py"


def _metrics_dict(metrics: Metrics) -> dict[str, int]:
    return {
        "rounds": int(metrics.rounds),
        "online_bits": int(metrics.online_bits),
        "preproc_storage_bits": int(metrics.preproc_storage_bits),
        "preproc_comm_bits": int(metrics.preproc_comm_bits),
    }


def _sum_metrics(items: list[Metrics]) -> Metrics:
    total = Metrics(0, 0, 0, 0)
    for item in items:
        total += item
    return total


def _scale(metrics: Metrics, count: int) -> Metrics:
    return metrics.scale(int(count))


def _independent_runtime_plan_metrics(*, preset: str, seq_len: int, truncation_mode: str, linear_mode: str) -> tuple[Metrics, list[dict[str, object]]]:
    accounting_spec = accounting_bert_preset(preset)

    ring_bits = bert_ring_bits_for_mode(truncation_mode)

    hidden = int(accounting_spec.hidden_size)
    intermediate = int(accounting_spec.intermediate_size)
    layers = int(accounting_spec.num_hidden_layers)
    heads = int(accounting_spec.num_attention_heads)
    head_dim = hidden // heads
    hidden_numel = int(seq_len) * hidden
    ffn_numel = int(seq_len) * intermediate
    attn_scores_left = heads * int(seq_len) * head_dim
    attn_scores_right = heads * head_dim * int(seq_len)
    attn_scores_out = heads * int(seq_len) * int(seq_len)
    attn_value_right = heads * int(seq_len) * head_dim
    attn_value_out = heads * int(seq_len) * head_dim

    layernorm_config = build_selected_bert_layernorm_config(
        DEFAULT_BERT_LAYERNORM_PATH,
        hidden_size=hidden,
        eps=float(accounting_spec.layer_norm_epsilon),
    )
    gelu_config, _ = _load_selected_gelu_bundle(DEFAULT_BERT_GELU_PATH)

    layernorm_vec = selected_layernorm_private_eval(
        vector_count=int(seq_len),
        ring_bits=ring_bits,
        trunc_mode=truncation_mode,
        final_trunc_mode=truncation_mode,
        layernorm_config=layernorm_config,
        fold_affine=True,
    )
    softmax_call = selected_softmax_eval(
        seq_len=int(seq_len),
        ring_bits=ring_bits,
        trunc_mode=truncation_mode,
        heads=heads,
    )
    gelu_call = gelu_formula_metrics(
        scalar_count=ffn_numel,
        ring_bits=ring_bits,
        compare_ring_bits=int(gelu_config["compare_ring_bits"]),
        compare_digit_bits=int(gelu_config["compare_digit_bits"]),
        trunc_mode=truncation_mode,
        threshold_count=len(gelu_config["breakpoints_code"]),
        poly_degree=gelu_config_poly_degree(gelu_config),
        trunc_bits=int(gelu_config["trunc_bits"]),
        trunc_digit_bits=int(gelu_config["trunc_digit_bits_direct"]),
    )

    component_specs: list[tuple[str, int, Metrics]] = [
        (
            "Query projection",
            layers,
            bert_fixed_private_linear_eval(
                hidden_numel,
                hidden * hidden,
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
        ),
        (
            "Key projection",
            layers,
            bert_fixed_private_linear_eval(
                hidden_numel,
                hidden * hidden,
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
        ),
        (
            "Value projection",
            layers,
            bert_fixed_private_linear_eval(
                hidden_numel,
                hidden * hidden,
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
        ),
        (
            "Attention scores",
            layers,
            shared_matmul_with_trunc_eval(
                attn_scores_left,
                attn_scores_right,
                attn_scores_out,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                trunc_bits=2 * FRAC_BITS,
                digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
                small_ltz_use_b2a=False,
            ),
        ),
        ("Softmax square", layers, softmax_call),
        (
            "Attention @ V",
            layers,
            shared_matmul_with_trunc_eval(
                attn_scores_out,
                attn_value_right,
                attn_value_out,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                trunc_bits=FRAC_BITS,
                digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
                small_ltz_use_b2a=False,
            ),
        ),
        (
            "Attention output projection",
            layers,
            bert_fixed_private_linear_eval(
                hidden_numel,
                hidden * hidden,
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
        ),
        ("LayerNorm (after attention)", layers, layernorm_vec),
        (
            "FFN up projection",
            layers,
            bert_fixed_private_linear_eval(
                hidden_numel,
                hidden * intermediate,
                ffn_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
        ),
        ("GeLU", layers, gelu_call),
        (
            "FFN down projection",
            layers,
            bert_fixed_private_linear_eval(
                ffn_numel,
                intermediate * hidden,
                hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
            ),
        ),
        ("LayerNorm (after FFN)", layers, layernorm_vec),
    ]
    rows = [
        {
            "component": component,
            "count": int(count),
            "per_call": _metrics_dict(per_call),
            "total": _metrics_dict(_scale(per_call, count)),
        }
        for component, count, per_call in component_specs
    ]
    total = _sum_metrics([_scale(per_call, count) for _component, count, per_call in component_specs])
    return total, rows


def _fixed_linear_shape_totals(*, preset: str, seq_len: int) -> dict[str, int]:
    spec = accounting_bert_preset(preset)
    hidden = int(spec.hidden_size)
    intermediate = int(spec.intermediate_size)
    layers = int(spec.num_hidden_layers)
    hidden_numel = int(seq_len) * hidden
    ffn_numel = int(seq_len) * intermediate
    per_layer = [
        (hidden_numel, hidden * hidden, hidden_numel),
        (hidden_numel, hidden * hidden, hidden_numel),
        (hidden_numel, hidden * hidden, hidden_numel),
        (hidden_numel, hidden * hidden, hidden_numel),
        (hidden_numel, hidden * intermediate, ffn_numel),
        (ffn_numel, intermediate * hidden, hidden_numel),
    ]
    return {
        "static_right_specs": 6 * layers,
        "left_numel": layers * sum(item[0] for item in per_layer),
        "right_numel": layers * sum(item[1] for item in per_layer),
        "out_numel": layers * sum(item[2] for item in per_layer),
    }


def _source_invariant_checks() -> dict[str, object]:
    runtime_text = RUNTIME_PATH.read_text()
    bert_text = BERT_RUNTIME_PATH.read_text()
    bench_text = BERT_BENCH_PATH.read_text()
    checks = {
        "runtime_offline_static_right_open_label": 'label="beaver_matmul_static_right"' in runtime_text,
        "runtime_online_static_left_open_label": 'label="beaver_matmul_static_left"' in runtime_text,
        "runtime_static_right_c_not_counted_as_online_material": 'preproc_tensor(f"{preproc_key}/c", ring_bits=ring_bits, count_preproc=False)' in runtime_text,
        "runtime_records_base_and_masked_right": '_record_preproc_tensor_use(\n            base_key' in runtime_text and '_record_preproc_tensor_use(\n            masked_right_key' in runtime_text,
        "bert_preload_collects_static_right_specs": "dealer.add_masked_right_matmul_preproc(" in bert_text,
        "bert_runtime_prepares_static_right_specs": "prepare_static_right_matmul_preproc(" in bert_text,
        "bert_query_key_value_ffn_in_use_norm_input_ring": 'linear_name in {"query", "key", "value", "ffn_in"}' in bert_text,
        "bench_generates_static_right_payloads_per_query": "_make_static_right_matmul_resource_payloads(" in bench_text,
        "bench_reports_effective_transport_and_theoretical_bytes": all(
            needle in bench_text
            for needle in (
                "effective_communication_bytes_per_party",
                "transport_communication_bytes_per_party",
                "theoretical_communication_bytes_per_party",
            )
        ),
        "bench_theoretical_bytes_include_offline_and_online_preproc": all(
            needle in bench_text
            for needle in (
                "offline_theoretical_comm_bytes = _theoretical_communication_bytes_from_report(offline_report)",
                "online_theoretical_comm_bits = int(last_online_report.get(\"online_bits_per_party\", 0)) + max(0, online_preproc_comm_bits)",
            )
        ),
        "bench_checks_generated_key_set": "missing_generated_keys = sorted(expected_keys - generated_keys)" in bench_text
        and "excess_generated_keys = sorted(generated_keys - expected_keys)" in bench_text,
    }
    return {
        "checks": checks,
        "match": all(checks.values()),
    }


def _static_right_raw_check(*, preset: str, seq_len: int, ring_bits: int) -> dict[str, object]:
    totals = _fixed_linear_shape_totals(preset=preset, seq_len=seq_len)
    metrics = static_right_matmul_raw_eval(
        totals["left_numel"],
        totals["right_numel"],
        totals["out_numel"],
        ring_bits,
    )
    expected = {
        "rounds": 1,
        "online_bits": totals["left_numel"] * ring_bits,
        "preproc_storage_bits": (totals["left_numel"] + 2 * totals["right_numel"] + totals["out_numel"]) * ring_bits,
        "preproc_comm_bits": totals["right_numel"] * ring_bits,
    }
    actual = _metrics_dict(metrics)
    return {
        "shape_totals": totals,
        "expected": expected,
        "actual": actual,
        "match": expected == actual,
    }


def _case_check(case) -> dict[str, object]:
    expected_ring_bits = bert_ring_bits_for_mode(case.truncation_mode)
    if int(case.total_bits) != expected_ring_bits:
        return {"case_id": case.case_id, "match": False, "reason": f"expected total_bits={expected_ring_bits}, found {case.total_bits}"}
    if str(case.private_linear_mode) != "secret_shared":
        return {"case_id": case.case_id, "match": False, "reason": f"expected secret_shared private linears, found {case.private_linear_mode}"}
    model = build_bert_encoder_model(
        preset=case.preset,
        seq_len=case.seq_len,
        truncation_mode=case.truncation_mode,
        linear_mode="secret_shared",
    )
    independent_total, independent_rows = _independent_runtime_plan_metrics(
        preset=case.preset,
        seq_len=case.seq_len,
        truncation_mode=case.truncation_mode,
        linear_mode="secret_shared",
    )
    model_total = _metrics_dict(model.totals)
    independent_total_dict = _metrics_dict(independent_total)
    static_right_check = _static_right_raw_check(
        preset=case.preset,
        seq_len=case.seq_len,
        ring_bits=expected_ring_bits,
    )
    component_matches = []
    for model_row, independent_row in zip(model.rows, independent_rows, strict=True):
        component_matches.append(
            {
                "component": model_row.component,
                "match": model_row.component == independent_row["component"]
                and int(model_row.count) == int(independent_row["count"])
                and _metrics_dict(model_row.per_call) == independent_row["per_call"]
                and _metrics_dict(model_row.total) == independent_row["total"],
                "model": {
                    "component": model_row.component,
                    "count": int(model_row.count),
                    "per_call": _metrics_dict(model_row.per_call),
                    "total": _metrics_dict(model_row.total),
                },
                "independent": independent_row,
            }
        )
    all_component_matches = all(item["match"] for item in component_matches)
    return {
        "case_id": case.case_id,
        "preset": case.preset,
        "seq_len": case.seq_len,
        "truncation_mode": case.truncation_mode,
        "linear_mode": "secret_shared",
        "ring_bits": expected_ring_bits,
        "model_total": model_total,
        "independent_total": independent_total_dict,
        "static_right_raw": static_right_check,
        "component_matches": component_matches,
        "match": model_total == independent_total_dict and bool(static_right_check["match"]) and all_component_matches,
    }


def _validation_cases() -> list[PaperBertTimingCase]:
    cases: list[PaperBertTimingCase] = []
    for preset in APPROVED_BERT_PRESETS:
        for truncation_mode in ACCOUNTING_BERT_TRUNCATION_MODES:
            cases.append(
                PaperBertTimingCase(
                    case_id=f"tau_{preset}_encoder_secret_shared_{truncation_mode}",
                    preset=preset,
                    truncation_mode=truncation_mode,
                    total_bits=bert_ring_bits_for_mode(truncation_mode),
                    input_std=0.25,
                    dealer_device="cuda",
                    private_linear_mode=ACCOUNTING_DEFAULT_LINEAR_MODE,
                )
            )
    return cases


def _markdown_report(report: dict[str, object]) -> str:
    lines = [
        "# BERT Accounting Alignment Report",
        "",
        "This report checks the paper-facing BERT encoder-body accounting before expensive reruns.",
        "",
        "## Result",
        "",
        f"- BERT accounting checks: {'PASS' if report['all_checks_pass'] else 'FAIL'}",
        "",
        "## Cases",
        "",
        "| Case | Storage GB | Offline comm. GB | Online comm. GB | Rounds | Check |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for item in report["cases"]:
        total = item["model_total"]
        lines.append(
            "| {case_id} | {storage:.3f} | {offline:.3f} | {online:.3f} | {rounds} | {status} |".format(
                case_id=item["case_id"],
                storage=total["preproc_storage_bits"] / (8 * 10**9),
                offline=total["preproc_comm_bits"] / (8 * 10**9),
                online=total["online_bits"] / (8 * 10**9),
                rounds=total["rounds"],
                status="PASS" if item["match"] else "FAIL",
            )
        )
    lines.extend(
        [
            "",
            "## Static Fixed-Weight Matmul",
            "",
            "The strict secret-shared fixed-weight path is checked as: offline open `F = W-B`; cache `base = C + AF`; online open `E = X-A`; output `base + EB + EF = XW`.",
            "The accounting used here is one online opening of the left operand, one offline opening of the right operand, and stored online material `A`, `B`, `F`, and `base`.",
            "",
            "## Runtime Reporting",
            "",
            f"- Source-level runtime and benchmark reporting checks: {'PASS' if report['source_invariants']['match'] else 'FAIL'}",
            "- The fresh timing rerun must still compare `effective_communication_bytes_per_party`, `transport_communication_bytes_per_party`, and `theoretical_communication_bytes_per_party` from the produced JSON.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    validation_cases = _validation_cases()
    cases = [_case_check(case) for case in validation_cases]
    source_invariants = _source_invariant_checks()
    report = {
        "cases": cases,
        "bert_accounting_validation_cases": [asdict(case) for case in validation_cases],
        "source_invariants": source_invariants,
        "all_checks_pass": all(item["match"] for item in cases) and bool(source_invariants["match"]),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    REPORT_MD.write_text(_markdown_report(report) + "\n")
    print(json.dumps(report, indent=2))
    if not report["all_checks_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
