from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_exploration.build_nonlinearity_cost_workbook import (
    Cell,
    app_xml,
    blank_row,
    cell_ref,
    content_types_xml,
    core_xml,
    f,
    n,
    root_rels_xml,
    s,
    section_title_row,
    styles_xml,
    workbook_rels_xml,
    write_sheet_xml,
)
from research_exploration.current_protocol_cost_workbook_model import (
    BERT_LOCAL_RING_BITS,
    CURRENT_WORKBOOK_PATH,
    DEFAULT_BERT_GELU_PATH,
    DEFAULT_BERT_LAYERNORM_PATH,
    DEFAULT_GELU_PATH,
    DEFAULT_LAYERNORM_PATH,
    FFN_DIM,
    FRAC_BITS,
    HEADS,
    HEAD_DIM,
    HIDDEN_DIM,
    LAYERS,
    LINEAR_MODES,
    LOCAL_SUPPORTED_SEQ_LENS,
    Metrics,
    EXP_TAU_COMPARE_DIGIT_BITS,
    PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
    PUBLIC_SCALE_TRUNC_DIGIT_BITS,
    SELECTED_SOFTMAX_REFINE_TRUNC_IMPL,
    SOFTMAX_BUCKET_COUNT as MODEL_SOFTMAX_BUCKET_COUNT,
    THRESHOLD_SMALL_LTZ_DIGIT_BITS,
    VOCAB_SIZE,
    _load_selected_gelu_bundle,
    _softmax_count_ring_bits,
    _softmax_bucket_alpha_frac_bits,
    _softmax_bucket_threshold_count,
    batched_dot_square_eval,
    batched_mul_vector_scalar_eval,
    batched_mul_vector_scalar_vector_eval,
    bert_fixed_private_linear_eval,
    build_bert_encoder_model,
    build_combo_model,
    build_selected_bert_layernorm_config,
    causal_attention_entry_count,
    dense_lut_selector_preproc_comm_eval,
    dense_lut_selector_preproc_scratch_eval,
    effective_layernorm_final_trunc_mode,
    exact_reduced_trunc_eval,
    exact_trunc_digit_bits,
    fixed_private_linear_eval,
    gelu_config_poly_degree,
    gelu_layer_compare_counts,
    gelu_formula_metrics,
    get_bert_preset,
    load_selected_layernorm_config,
    mode_aware_trunc_eval,
    ring_bits_for_mode,
    selected_softmax_eval,
    shared_matmul_with_trunc_eval,
    shared_outer_stacked_lt_batched_eval,
    sign_preproc_comm_eval,
    sign_preproc_scratch_eval,
    small_ltz_preproc_comm_eval,
    small_ltz_preproc_scratch_eval,
    subsetprods_open_count,
)
from real_mpc_code.paper_registry import (
    ACCOUNTING_BERT_TRUNCATION_MODES,
    ACCOUNTING_DEFAULT_LINEAR_MODE,
    ACCOUNTING_DEFAULT_SEQ_LEN,
    ACCOUNTING_DEFAULT_TRUNCATION_MODE,
    ACCOUNTING_SELECTED_BREAKDOWN_SEQ_LENS,
    APPROVED_BERT_PRESETS,
)


TRUNCATION_MODES = ("exact", "probabilistic", "local")

REFINE_TR_DIGIT_BITS = 3
EXP_BRANCH_DIGIT_BITS = 4
DENOM_BUCKET_DIGIT_BITS = 4
DENOM_MANTISSA_TR_DIGIT_BITS = 4
FLAT_INV_DIGIT_BITS = 4
FINAL_TRUNC_DIGIT_BITS = 4
SOFTMAX_BUCKET_COUNT = 8

SELECTED_LAYERNORM_HIDDEN_DIM = 768
SELECTED_LAYERNORM_MEAN_INV_FRAC_BITS = 15
SELECTED_LAYERNORM_MEAN_TRUNC_DIGIT_BITS = 5
SELECTED_LAYERNORM_TRUNC_BITS = 12
SELECTED_LAYERNORM_TRUNC_DIGIT_BITS = 6
SELECTED_LAYERNORM_COMPARE_RING_BITS = 37
SELECTED_LAYERNORM_COMPARE_DIGIT_BITS = 6
SELECTED_LAYERNORM_FINAL_TRUNC_DIGIT_BITS = 6
SELECTED_LAYERNORM_THRESHOLD_COUNT = 320
SELECTED_LAYERNORM_STRUCTURED_EXP_THRESHOLD_COUNT = 20
SELECTED_LAYERNORM_STRUCTURED_EXP_COMPARE_RING_BITS = 37
SELECTED_LAYERNORM_STRUCTURED_EXP_COMPARE_DIGIT_BITS = 4
SELECTED_LAYERNORM_STRUCTURED_NORM_TRUNC_BITS = 23
SELECTED_LAYERNORM_STRUCTURED_NORM_TRUNC_DIGIT_BITS = 6
SELECTED_LAYERNORM_STRUCTURED_NORM_THRESHOLD_COUNT = 15
SELECTED_LAYERNORM_STRUCTURED_NORM_COMPARE_RING_BITS = 15
SELECTED_LAYERNORM_STRUCTURED_NORM_COMPARE_DIGIT_BITS = 3
SELECTED_LAYERNORM_STRUCTURED_NORM_REGION_COUNT = 16
_SELECTED_GELU_CONFIG, _SELECTED_GELU_LAYER_CONFIGS = _load_selected_gelu_bundle(DEFAULT_GELU_PATH)
SELECTED_GELU_TRUNC_BITS = int(_SELECTED_GELU_CONFIG["trunc_bits"])
SELECTED_GELU_TRUNC_DIGIT_BITS = int(_SELECTED_GELU_CONFIG["trunc_digit_bits_direct"])
SELECTED_GELU_THRESHOLD_COUNT = len(_SELECTED_GELU_CONFIG["breakpoints_code"])
SELECTED_GELU_POLY_DEGREE = gelu_config_poly_degree(_SELECTED_GELU_CONFIG)


@dataclass(frozen=True)
class ComboRecord:
    seq_len: int
    truncation_mode: str
    linear_mode: str
    ring_bits: int
    final_layernorm_trunc_mode: str
    protocol_rounds: int
    protocol_online_bits: int
    protocol_preproc_storage_bits: int
    protocol_preproc_comm_bits: int
    benchmark_rounds: int
    benchmark_online_bits: int


@dataclass(frozen=True)
class BertRecord:
    preset: str
    seq_len: int
    truncation_mode: str
    linear_mode: str
    ring_bits: int
    final_layernorm_trunc_mode: str
    protocol_rounds: int
    protocol_online_bits: int
    protocol_preproc_storage_bits: int
    protocol_preproc_comm_bits: int
    benchmark_rounds: int
    benchmark_online_bits: int


@dataclass(frozen=True)
class FormulaBlock:
    key: str
    signature: str
    rounds_text: str
    online_text: str
    storage_text: str
    comm_text: str
    formula_builder: callable
    lambda_params: tuple[str, ...]
    notes: str


@dataclass(frozen=True)
class BreakdownStep:
    point: str
    component: str
    component_count: int
    step: str
    function: str
    args: tuple[str, ...]
    formulas: tuple[str, str, str, str]
    per_call: Metrics
    notes: str


def _combo_records() -> list[ComboRecord]:
    out: list[ComboRecord] = []
    for seq_len in LOCAL_SUPPORTED_SEQ_LENS:
        for truncation_mode in TRUNCATION_MODES:
            for linear_mode in LINEAR_MODES:
                model = build_combo_model(seq_len=seq_len, truncation_mode=truncation_mode, linear_mode=linear_mode)
                out.append(
                    ComboRecord(
                        seq_len=seq_len,
                        truncation_mode=truncation_mode,
                        linear_mode=linear_mode,
                        ring_bits=int(model.ring_bits),
                        final_layernorm_trunc_mode=str(model.layernorm_final_trunc_mode),
                        protocol_rounds=int(model.totals.rounds),
                        protocol_online_bits=int(model.totals.online_bits),
                        protocol_preproc_storage_bits=int(model.totals.preproc_storage_bits),
                        protocol_preproc_comm_bits=int(model.totals.preproc_comm_bits),
                        benchmark_rounds=int(model.totals.rounds) + 1,
                        benchmark_online_bits=int(model.totals.online_bits) + VOCAB_SIZE * int(model.ring_bits),
                    )
                )
    return out


def _bert_records() -> list[BertRecord]:
    out: list[BertRecord] = []
    for preset in APPROVED_BERT_PRESETS:
        for truncation_mode in ACCOUNTING_BERT_TRUNCATION_MODES:
            model = build_bert_encoder_model(
                preset=preset,
                seq_len=128,
                truncation_mode=truncation_mode,
                linear_mode=ACCOUNTING_DEFAULT_LINEAR_MODE,
            )
            out.append(
                BertRecord(
                    preset=str(model.preset),
                    seq_len=int(model.seq_len),
                    truncation_mode=str(model.truncation_mode),
                    linear_mode=str(model.linear_mode),
                    ring_bits=int(model.ring_bits),
                    final_layernorm_trunc_mode=str(model.layernorm_final_trunc_mode),
                    protocol_rounds=int(model.totals.rounds),
                    protocol_online_bits=int(model.totals.online_bits),
                    protocol_preproc_storage_bits=int(model.totals.preproc_storage_bits),
                    protocol_preproc_comm_bits=int(model.totals.preproc_comm_bits),
                    benchmark_rounds=int(model.totals.rounds) + 1,
                    benchmark_online_bits=int(model.totals.online_bits) + int(get_bert_preset(model.preset).hidden_size) * int(model.ring_bits),
                )
            )
    return out


def _subsetprods_choose_expr(max_bits: int = 32) -> str:
    values = ",".join(str(subsetprods_open_count(bits)) for bits in range(1, max_bits + 1))
    return f'_xlfn.LAMBDA(_xlpm.bits,IF(OR(_xlpm.bits<1,_xlpm.bits>{max_bits}),NA(),CHOOSE(_xlpm.bits,{values})))'


HELPER_DEFINED_NAMES = {
    "DigitCount": '_xlfn.LAMBDA(_xlpm.bits,_xlpm.digit_bits,IF(OR(_xlpm.bits<=0,_xlpm.digit_bits<=0),0,ROUNDUP(_xlpm.bits/_xlpm.digit_bits,0)))',
    "DigitLast": '_xlfn.LAMBDA(_xlpm.bits,_xlpm.digit_bits,IF(DigitCount(_xlpm.bits,_xlpm.digit_bits)=0,0,_xlpm.bits-(DigitCount(_xlpm.bits,_xlpm.digit_bits)-1)*_xlpm.digit_bits))',
    "HelperBits": '_xlfn.LAMBDA(_xlpm.bits,_xlpm.digit_bits,IF(DigitCount(_xlpm.bits,_xlpm.digit_bits)=0,0,DigitCount(_xlpm.bits,_xlpm.digit_bits)+1))',
    "DigitSum": '_xlfn.LAMBDA(_xlpm.bits,_xlpm.digit_bits,IF(DigitCount(_xlpm.bits,_xlpm.digit_bits)=0,0,((DigitCount(_xlpm.bits,_xlpm.digit_bits)-1)*2^_xlpm.digit_bits)+2^DigitLast(_xlpm.bits,_xlpm.digit_bits)))',
    "SubsetProdsOpenCount": _subsetprods_choose_expr(),
    "PrepSubsetProdsMults": '_xlfn.LAMBDA(_xlpm.input_bits,IF(_xlpm.input_bits<=0,0,2^_xlpm.input_bits-_xlpm.input_bits-1))',
    "PrepSubsetProdsTripleTerms": '_xlfn.LAMBDA(_xlpm.input_bits,IF(_xlpm.input_bits<=1,0,LET(_xlpm.left,ROUNDUP(_xlpm.input_bits/2,0),_xlpm.right,_xlpm.input_bits-_xlpm.left,_xlpm.left_terms,2^_xlpm.left-1,_xlpm.right_terms,2^_xlpm.right-1,PrepSubsetProdsTripleTerms(_xlpm.left)+PrepSubsetProdsTripleTerms(_xlpm.right)+_xlpm.left_terms+_xlpm.right_terms+_xlpm.left_terms*_xlpm.right_terms)))',
    "PrepSubsetProdsRounds": '_xlfn.LAMBDA(_xlpm.input_bits,IF(_xlpm.input_bits<=1,0,ROUNDUP(LOG(_xlpm.input_bits,2),0)))',
    "PrepProdsToPointAdds": '_xlfn.LAMBDA(_xlpm.input_bits,IF(_xlpm.input_bits<=0,0,_xlpm.input_bits*2^(_xlpm.input_bits-1)))',
}


def _lambda_expression(params: tuple[str, ...], expr: str) -> str:
    import re

    out = str(expr)
    for param in sorted(params, key=len, reverse=True):
        out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(param)}(?![A-Za-z0-9_])", f"_xlpm.{param}", out)
    if params:
        args = ",".join(f"_xlpm.{param}" for param in params)
        return f"_xlfn.LAMBDA({args},{out})"
    return f"_xlfn.LAMBDA({out})"


def _metric_fn_name(block: FormulaBlock, metric: str) -> str:
    return f"{block.key}_{metric}"


def _book_workbook_xml(sheet_names: list[str]) -> bytes:
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    root = ET.Element("workbook", xmlns=ns, attrib={"xmlns:r": rel_ns})
    sheets_el = ET.SubElement(root, "sheets")
    for idx, name in enumerate(sheet_names, start=1):
        ET.SubElement(sheets_el, "sheet", name=name, sheetId=str(idx), attrib={f"{{{rel_ns}}}id": f"rId{idx}"})
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _write_workbook(path: Path, sheets: dict[str, list[list[Cell]]], blocks: dict[str, FormulaBlock]) -> None:
    sheet_names = list(sheets.keys())
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml(len(sheet_names)))
        zf.writestr("_rels/.rels", root_rels_xml())
        zf.writestr("xl/workbook.xml", _book_workbook_xml(sheet_names))
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml(len(sheet_names)))
        zf.writestr("xl/styles.xml", styles_xml())
        zf.writestr("docProps/core.xml", core_xml())
        zf.writestr("docProps/app.xml", app_xml(sheet_names))
        for idx, name in enumerate(sheet_names, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", write_sheet_xml(sheets[name]))


def _ltrand_direct_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    c = _helper_bits_inline(r["ell"], r["digit_bits"])
    digit_sum = _digit_sum_inline(r["ell"], r["digit_bits"])
    scratch = _ltrand_scratch_formula(r["M"], r["ell"], r["digit_bits"], r["m_out"], r["k_in"])
    return (
        f'=IF(OR({r["M"]}=0,{r["k_in"]}=0,{r["ell"]}=0,{r["m_out"]}=0),0,2)',
        f'={r["M"]}*{r["k_in"]} + {r["M"]}*({c})',
        f'={r["M"]}*({r["k_in"]} + 2*{r["m_out"]} + ({c})*({digit_sum})) + {r["M"]}*(({c}) + {r["m_out"]}*2^({c})) + {scratch}',
        '=0',
    )


def _ltrand_low_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    c = _helper_bits_inline(r["ell"], r["digit_bits"])
    digit_sum = _digit_sum_inline(r["ell"], r["digit_bits"])
    scratch = _ltrand_scratch_formula(r["M"], r["ell"], r["digit_bits"], "1", r["k_in"])
    return (
        f'=IF(OR({r["M"]}=0,{r["k_in"]}=0,{r["ell"]}=0,{r["m_out"]}=0),0,3)',
        f'={r["M"]}*{r["k_in"]} + {r["M"]}*({c}) + {r["M"]}',
        f'={r["M"]}*({r["k_in"]} + 2*{r["m_out"]} + ({c})*({digit_sum})) + {r["M"]}*(({c}) + 2^({c}) + 1 + {r["m_out"]}) + {scratch}',
        f'=LTRandLocalComm_comm({r["M"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]},1,1)',
    )


def _ltrand_dispatch_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF({r["storage_mode"]}="low",LTRandLow_rounds({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]}),LTRandDirect_rounds({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]}))',
        f'=IF({r["storage_mode"]}="low",LTRandLow_online({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]}),LTRandDirect_online({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]}))',
        f'=IF({r["storage_mode"]}="low",LTRandLow_storage({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]}),LTRandDirect_storage({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]}))',
        f'=IF({r["storage_mode"]}="low",LTRandLow_comm({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]}),LTRandDirect_comm({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["m_out"]}))',
    )


def _ltrand_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    c = f"HelperBits({r['ell']},{r['digit_bits']})"
    digit_rep = f"((DigitCount({r['ell']},{r['digit_bits']})-1)*SubsetProdsOpenCount({r['digit_bits']}) + SubsetProdsOpenCount(DigitLast({r['ell']},{r['digit_bits']})))"
    return (
        '=0',
        '=0',
        '=0',
        f'=IF(OR({r["M"]}=0,{r["ell"]}=0),0,{r["M"]}*{c}*{digit_rep} + IF({r["include_small"]},{r["M"]}*SubsetProdsOpenCount({c})*IF({r["use_b2a"]},1,{r["m_out"]}),0))',
    )


def _small_ltz_low_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    scratch = _subsetprods_scratch_formula(r["M"], r["compare_bits"], r["compare_bits"], "1")
    return (
        f'=IF(OR({r["M"]}=0,{r["compare_bits"]}=0,{r["k_out"]}=0),0,2)',
        f'={r["M"]}*{r["compare_bits"]} + {r["M"]}',
        f'={r["M"]}*({r["compare_bits"]} + 2^{r["compare_bits"]} + 1 + {r["k_out"]}) + {scratch}',
        '=0',
    )


def _small_ltz_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', f'={r["M"]}*SubsetProdsOpenCount({r["compare_bits"]})*{r["table_bits"]}')


def _sign_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', f'={r["M"]}*SubsetProdsOpenCount({r["digit_bits"]})*{r["compare_bits"]}')


def _dense_lut_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', f'={r["M"]}*SubsetProdsOpenCount({r["input_bits"]})*{r["k_out"]}')


def _dense_lut_selector_b2a_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    domain = f'2^{r["input_bits"]}'
    scratch = _subsetprods_scratch_formula(r["M"], r["input_bits"], r["input_bits"], "1")
    return (
        f'=IF(OR({r["M"]}=0,{r["input_bits"]}=0,{r["k_out"]}=0),0,2)',
        f'={r["M"]}*({r["input_bits"]}+{domain})',
        f'={r["M"]}*({r["input_bits"]}+{domain}+{domain}*(1+{r["k_out"]})) + {scratch}',
        f'=DenseLUTSelectorB2AComm_comm({r["M"]},{r["input_bits"]})',
    )


def _exp_factor_selector_b2a_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    base = _dense_lut_selector_b2a_formula({"M": r["M"], "input_bits": "4", "k_out": r["k_in"]})
    return (
        base[0],
        f'=2*({base[1].lstrip("=")})',
        f'=2*({base[2].lstrip("=")})',
        f'=2*({base[3].lstrip("=")})',
    )


def _exp_tau_selector_compare_batched_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    compare = _direct_shared_outer_interval_formula(
        {
            "T": r["M"],
            "threshold_count": "1",
            "compare_bits": "9",
            "digit_bits": str(EXP_TAU_COMPARE_DIGIT_BITS),
            "k_out": r["k_in"],
        }
    )
    selectors = _exp_factor_selector_b2a_formula({"M": r["M"], "k_in": r["k_in"]})
    return (
        f'=MAX({compare[0].lstrip("=")},{selectors[0].lstrip("=")})',
        _sum_formula_parts(compare[1], selectors[1]),
        _sum_formula_parts(compare[2], selectors[2]),
        _sum_formula_parts(compare[3], selectors[3]),
    )


def _dense_lut_selector_b2a_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', f'={r["M"]}*SubsetProdsOpenCount({r["input_bits"]})')


def _digit_count_inline(bits: str, digit_bits: str) -> str:
    return f'IF(OR(({bits})<=0,({digit_bits})<=0),0,ROUNDUP((({bits})/({digit_bits})),0))'


def _digit_last_inline(bits: str, digit_bits: str) -> str:
    digit_count = _digit_count_inline(bits, digit_bits)
    return f'IF(({digit_count})=0,0,({bits})-((({digit_count})-1)*({digit_bits})))'


def _helper_bits_inline(bits: str, digit_bits: str) -> str:
    digit_count = _digit_count_inline(bits, digit_bits)
    return f'IF(({digit_count})=0,0,({digit_count})+1)'


def _digit_sum_inline(bits: str, digit_bits: str) -> str:
    digit_count = _digit_count_inline(bits, digit_bits)
    digit_last = _digit_last_inline(bits, digit_bits)
    return f'IF(({digit_count})=0,0,((({digit_count})-1)*2^({digit_bits}))+2^({digit_last}))'


def _exact_trunc_digit_bits_inline(bits: str, digit_bits: str) -> str:
    return f'IF(({bits})=12,3,IF(OR(({bits})=7,({bits})=15,({bits})=18,({bits})=24,({bits})=25),4,({digit_bits})))'


def _digit_mult_sum_named(bits: str, digit_bits: str) -> str:
    return f'((DigitCount({bits},{digit_bits})-1)*PrepSubsetProdsMults({digit_bits}) + PrepSubsetProdsMults(DigitLast({bits},{digit_bits})))'


def _digit_triple_terms_sum_named(bits: str, digit_bits: str) -> str:
    return f'((DigitCount({bits},{digit_bits})-1)*PrepSubsetProdsTripleTerms({digit_bits}) + PrepSubsetProdsTripleTerms(DigitLast({bits},{digit_bits})))'


def _subsetprods_scratch_formula(m: str, bit_width: str, mask_bits: str, output_bits: str) -> str:
    leaf = f'({m})*({bit_width})*(({output_bits})+IF(({mask_bits})=({output_bits}),0,({mask_bits})))'
    triples = f'({m})*({output_bits})*PrepSubsetProdsTripleTerms({bit_width})'
    return f'({leaf}) + ({triples})'


def _ltrand_scratch_formula(m: str, ell: str, digit_bits: str, small_table_bits: str, input_bits: str) -> str:
    c = f"HelperBits({ell},{digit_bits})"
    digit_triples = _digit_triple_terms_sum_named(ell, digit_bits)
    ideal = f'({m})*(({input_bits})+2*({small_table_bits}))'
    digit_leaves = f'({m})*({ell})*(({c})+IF(({input_bits})=({c}),0,({input_bits})))'
    small_leaves = f'({m})*({c})*(({small_table_bits})+IF(({c})=({small_table_bits}),0,({c})))'
    triples = f'({m})*(({c})*({digit_triples}) + ({small_table_bits})*PrepSubsetProdsTripleTerms({c}))'
    return f'({ideal}) + ({digit_leaves}) + ({small_leaves}) + ({triples})'


def _ltrand_outer_scratch_formula(m: str, ell: str, digit_bits: str, input_bits: str) -> str:
    c = f"HelperBits({ell},{digit_bits})"
    digit_triples = _digit_triple_terms_sum_named(ell, digit_bits)
    ideal = f'({m})*(({input_bits})+2)'
    digit_leaves = f'({m})*({ell})*(({c})+IF(({input_bits})=({c}),0,({input_bits})))'
    triples = f'({m})*({c})*({digit_triples})'
    return f'({ideal}) + ({digit_leaves}) + ({triples})'


def _subsetprods_open_count_inline(bits: str, max_bits: int = 32) -> str:
    values = ",".join(str(subsetprods_open_count(idx)) for idx in range(1, max_bits + 1))
    return f'IF(OR(({bits})<1,({bits})>{max_bits}),0,CHOOSE(({bits}),{values}))'


def _direct_ltrand_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    c = _helper_bits_inline(r["ell"], r["digit_bits"])
    digit_count = _digit_count_inline(r["ell"], r["digit_bits"])
    digit_last = _digit_last_inline(r["ell"], r["digit_bits"])
    digit_rep = f'(({digit_count}-1)*{_subsetprods_open_count_inline(r["digit_bits"])} + {_subsetprods_open_count_inline(digit_last)})'
    return (
        '=0',
        '=0',
        '=0',
        f'=IF(OR({r["M"]}=0,{r["ell"]}=0),0,{r["M"]}*({c})*({digit_rep}) + IF({r["include_small"]},{r["M"]}*({_subsetprods_open_count_inline(c)})*IF({r["use_b2a"]},1,{r["m_out"]}),0))',
    )


def _direct_small_ltz_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', f'={r["M"]}*({_subsetprods_open_count_inline(r["compare_bits"])})*{r["table_bits"]}')


def _direct_sign_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', f'={r["M"]}*({_subsetprods_open_count_inline(r["digit_bits"])})*{r["compare_bits"]}')


def _direct_dense_lut_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', f'={r["M"]}*({_subsetprods_open_count_inline(r["input_bits"])})*{r["k_out"]}')


def _direct_dense_lut_selector_b2a_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    domain = f'2^({r["input_bits"]})'
    scratch = _subsetprods_scratch_formula(r["M"], r["input_bits"], r["input_bits"], "1")
    return (
        f'=IF(OR({r["M"]}=0,{r["input_bits"]}=0,{r["k_out"]}=0),0,2)',
        f'={r["M"]}*({r["input_bits"]}+{domain})',
        f'={r["M"]}*({r["input_bits"]}+{domain}+{domain}*(1+{r["k_out"]})) + {scratch}',
        f'={r["M"]}*({_subsetprods_open_count_inline(r["input_bits"])})',
    )


def _direct_dense_lut_selector_b2a_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', f'={r["M"]}*({_subsetprods_open_count_inline(r["input_bits"])})')


def _sum_formula_parts(*parts: str) -> str:
    clean = [part.lstrip("=") for part in parts if part]
    if not clean:
        return "=0"
    return "=" + " + ".join(f"({part})" for part in clean)


def _direct_tr_reduced_exact_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    digit_bits = _exact_trunc_digit_bits_inline(r["ell"], r["digit_bits"])
    low = _ltrand_low_formula({"M": r["M"], "k_in": r["k_in"], "ell": r["ell"], "digit_bits": digit_bits, "m_out": r["k_out"]})
    comm = _direct_ltrand_local_comm_formula({"M": r["M"], "ell": r["ell"], "digit_bits": digit_bits, "m_out": r["k_out"], "include_small": "1", "use_b2a": "1"})
    return low[0], low[1], low[2], comm[3]


def _direct_trunc_exact_direct_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    direct = _ltrand_direct_formula({"M": r["M"], "k_in": r["k_in"], "ell": r["ell"], "digit_bits": r["digit_bits"], "m_out": r["k_in"]})
    comm = _direct_ltrand_local_comm_formula({"M": r["M"], "ell": r["ell"], "digit_bits": r["digit_bits"], "m_out": r["k_in"], "include_small": "1", "use_b2a": "0"})
    return direct[0], direct[1], direct[2], comm[3]


def _direct_trunc_exact_low_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    low = _ltrand_low_formula({"M": r["M"], "k_in": r["k_in"], "ell": r["ell"], "digit_bits": r["digit_bits"], "m_out": r["k_in"]})
    comm = _direct_ltrand_local_comm_formula({"M": r["M"], "ell": r["ell"], "digit_bits": r["digit_bits"], "m_out": r["k_in"], "include_small": "1", "use_b2a": "1"})
    return low[0], low[1], low[2], comm[3]


def _tr_reduced_exact_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    digit_bits = _exact_trunc_digit_bits_inline(r["ell"], r["digit_bits"])
    return (
        f'=LTRandLow_rounds({r["M"]},{r["k_in"]},{r["ell"]},{digit_bits},{r["k_out"]})',
        f'=LTRandLow_online({r["M"]},{r["k_in"]},{r["ell"]},{digit_bits},{r["k_out"]})',
        f'=LTRandLow_storage({r["M"]},{r["k_in"]},{r["ell"]},{digit_bits},{r["k_out"]})',
        f'=LTRandLow_comm({r["M"]},{r["k_in"]},{r["ell"]},{digit_bits},{r["k_out"]})',
    )


def _tr_alias_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=TRReducedExact_rounds({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_out"]})',
        f'=TRReducedExact_online({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_out"]})',
        f'=TRReducedExact_storage({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_out"]})',
        f'=TRReducedExact_comm({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_out"]})',
    )


def _trunc_exact_direct_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=LTRandDirect_rounds({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_in"]})',
        f'=LTRandDirect_online({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_in"]})',
        f'=LTRandDirect_storage({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_in"]})',
        f'=LTRandDirect_comm({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_in"]})',
    )


def _trunc_exact_low_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=LTRandLow_rounds({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_in"]})',
        f'=LTRandLow_online({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_in"]})',
        f'=LTRandLow_storage({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_in"]})',
        f'=LTRandLow_comm({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["k_in"]})',
    )


def _prob_trunc_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["M"]}=0,{r["k_in"]}=0),0,1)',
        f'={r["M"]}*{r["k_in"]}',
        f'=2*{r["M"]}*{r["k_in"]}',
        '=0',
    )


def _local_trunc_formula(_r: dict[str, str]) -> tuple[str, str, str, str]:
    return ('=0', '=0', '=0', '=0')


def _mode_trunc_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    digit_bits = _exact_trunc_digit_bits_inline(r["ell"], r["digit_bits"])
    return (
        f'=IF({r["mode"]}="local",LocalTrunc_rounds({r["M"]},{r["k_in"]}),IF({r["mode"]}="probabilistic",ProbTrunc_rounds({r["M"]},{r["k_in"]}),TruncExactLow_rounds({r["M"]},{r["k_in"]},{r["ell"]},{digit_bits})))',
        f'=IF({r["mode"]}="local",LocalTrunc_online({r["M"]},{r["k_in"]}),IF({r["mode"]}="probabilistic",ProbTrunc_online({r["M"]},{r["k_in"]}),TruncExactLow_online({r["M"]},{r["k_in"]},{r["ell"]},{digit_bits})))',
        f'=IF({r["mode"]}="local",LocalTrunc_storage({r["M"]},{r["k_in"]}),IF({r["mode"]}="probabilistic",ProbTrunc_storage({r["M"]},{r["k_in"]}),TruncExactLow_storage({r["M"]},{r["k_in"]},{r["ell"]},{digit_bits})))',
        f'=IF({r["mode"]}="local",LocalTrunc_comm({r["M"]},{r["k_in"]}),IF({r["mode"]}="probabilistic",ProbTrunc_comm({r["M"]},{r["k_in"]}),TruncExactLow_comm({r["M"]},{r["k_in"]},{r["ell"]},{digit_bits})))',
    )


def _trunc_alias_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=ModeTrunc_rounds({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},{r["use_b2a"]})',
        f'=ModeTrunc_online({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},{r["use_b2a"]})',
        f'=ModeTrunc_storage({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},{r["use_b2a"]})',
        f'=ModeTrunc_comm({r["M"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},{r["use_b2a"]})',
    )


def _shared_outer_interval_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    c = f"HelperBits({r['compare_bits']}-1,{r['digit_bits']})"
    outer_ell = f'{r["compare_bits"]}-1'
    helper_m = f'{r["threshold_count"]}*{r["T"]}'
    scratch = (
        f'{_ltrand_outer_scratch_formula(r["T"], outer_ell, r["digit_bits"], r["compare_bits"])}'
        f' + {_subsetprods_scratch_formula(helper_m, c, c, "1")}'
    )
    return (
        f'=IF(OR({r["T"]}=0,{r["threshold_count"]}=0),0,3)',
        f'={r["T"]}*{r["compare_bits"]} + {r["threshold_count"]}*{r["T"]}*{c} + {r["threshold_count"]}*{r["T"]}',
        f'={r["T"]}*{r["compare_bits"]} + 2*{r["T"]} + {r["T"]}*{c}*DigitSum({r["compare_bits"]}-1,{r["digit_bits"]}) + {r["threshold_count"]}*{r["T"]}*({c}+2^{c}) + {r["threshold_count"]}*{r["T"]}*(1+{r["k_out"]}) + {scratch}',
        f'=SharedOuterIntervalLocalComm_comm({r["T"]},{r["threshold_count"]},{r["compare_bits"]},{r["digit_bits"]})',
    )


def _shared_outer_interval_local_comm_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    c = f"HelperBits({r['compare_bits']}-1,{r['digit_bits']})"
    return (
        '=0',
        '=0',
        '=0',
        f'=LTRandLocalComm_comm({r["T"]},{r["compare_bits"]}-1,{r["digit_bits"]},1,0,0)+{r["threshold_count"]}*SmallLTZLocalComm_comm({r["T"]},{c},1)',
    )


def _direct_shared_outer_interval_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    c = _helper_bits_inline(f'{r["compare_bits"]}-1', r["digit_bits"])
    digit_sum = _digit_sum_inline(f'{r["compare_bits"]}-1', r["digit_bits"])
    outer_ell = f'{r["compare_bits"]}-1'
    helper_m = f'{r["threshold_count"]}*{r["T"]}'
    scratch = (
        f'{_ltrand_outer_scratch_formula(r["T"], outer_ell, r["digit_bits"], r["compare_bits"])}'
        f' + {_subsetprods_scratch_formula(helper_m, c, c, "1")}'
    )
    outer_comm = _direct_ltrand_local_comm_formula(
        {
            "M": r["T"],
            "ell": f'{r["compare_bits"]}-1',
            "digit_bits": r["digit_bits"],
            "m_out": "1",
            "include_small": "0",
            "use_b2a": "0",
        }
    )[3].lstrip("=")
    helper_comm = _direct_small_ltz_local_comm_formula(
        {
            "M": f'{r["threshold_count"]}*{r["T"]}',
            "compare_bits": c,
            "table_bits": "1",
        }
    )[3].lstrip("=")
    return (
        f'=IF(OR({r["T"]}=0,{r["threshold_count"]}=0),0,3)',
        f'={r["T"]}*{r["compare_bits"]} + {r["threshold_count"]}*{r["T"]}*({c}) + {r["threshold_count"]}*{r["T"]}',
        f'={r["T"]}*{r["compare_bits"]} + 2*{r["T"]} + {r["T"]}*({c})*({digit_sum}) + {r["threshold_count"]}*{r["T"]}*(({c})+2^({c})) + {r["threshold_count"]}*{r["T"]}*(1+{r["k_out"]}) + {scratch}',
        f'={outer_comm} + {helper_comm}',
    )
    

def _tiny_interval_table_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    scratch = _subsetprods_scratch_formula(r["M"], r["input_bits"], r["input_bits"], r["k_out"])
    return (
        f'=IF(OR({r["M"]}=0,{r["input_bits"]}=0,{r["k_out"]}=0),0,1)',
        f'={r["M"]}*{r["input_bits"]}',
        f'={r["M"]}*({r["input_bits"]} + {r["payload_numel"]}*{r["k_out"]}*2^{r["input_bits"]}) + {scratch}',
        f'=DenseLUTLocalComm_comm({r["M"]},{r["input_bits"]},{r["k_out"]},{r["payload_numel"]})',
    )


def _point_select_tiny_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    scratch = _subsetprods_scratch_formula(r["M"], r["input_bits"], r["input_bits"], r["k_out"])
    return (
        f'=IF(OR({r["M"]}=0,{r["input_bits"]}=0,{r["k_out"]}=0),0,1)',
        f'={r["M"]}*{r["input_bits"]}',
        f'={r["M"]}*({r["input_bits"]} + {r["payload_numel"]}*{r["k_out"]}*2^{r["input_bits"]}) + {scratch}',
        f'=DenseLUTLocalComm_comm({r["M"]},{r["input_bits"]},{r["k_out"]},{r["payload_numel"]})',
    )


def _point_select_tiny_bits_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    scratch = _subsetprods_scratch_formula(r["M"], r["input_bits"], r["input_bits"], "1")
    return (
        f'=IF(OR({r["M"]}=0,{r["input_bits"]}=0,{r["payload_numel"]}=0,{r["k_out"]}=0),0,2)',
        f'={r["M"]}*({r["input_bits"]}+{r["payload_numel"]})',
        f'={r["M"]}*({r["input_bits"]}+{r["payload_numel"]}*2^{r["input_bits"]}+{r["payload_numel"]}*(1+{r["k_out"]})) + {scratch}',
        f'=DenseLUTLocalComm_comm({r["M"]},{r["input_bits"]},1,{r["payload_numel"]})',
    )


def _select_interval_outer_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=SharedOuterInterval_rounds({r["T"]},{r["threshold_count"]},{r["compare_bits"]},{r["digit_bits"]},{r["k_out"]})',
        f'=SharedOuterInterval_online({r["T"]},{r["threshold_count"]},{r["compare_bits"]},{r["digit_bits"]},{r["k_out"]})',
        f'=SharedOuterInterval_storage({r["T"]},{r["threshold_count"]},{r["compare_bits"]},{r["digit_bits"]},{r["k_out"]})',
        f'=SharedOuterIntervalLocalComm_comm({r["T"]},{r["threshold_count"]},{r["compare_bits"]},{r["digit_bits"]})',
    )


def _softmax_refine_threshold_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=PointSelectTinyBits_rounds({r["M"]},{r["compare_bits"]},{r["bucket_count"]},{r["count_bits"]})',
        f'=PointSelectTinyBits_online({r["M"]},{r["compare_bits"]},{r["bucket_count"]},{r["count_bits"]})',
        f'=PointSelectTinyBits_storage({r["M"]},{r["compare_bits"]},{r["bucket_count"]},{r["count_bits"]})',
        f'=PointSelectTinyBits_comm({r["M"]},{r["compare_bits"]},{r["bucket_count"]},{r["count_bits"]})',
    )


def _softmax_refine_bucket_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    scratch = _subsetprods_scratch_formula(f'{r["row_count"]}*{r["bucket_count"]}', r["count_bits"], r["count_bits"], "1")
    direct_comm = _direct_small_ltz_local_comm_formula(
        {
            "M": f'{r["row_count"]}*{r["bucket_count"]}',
            "compare_bits": r["count_bits"],
            "table_bits": "1",
        }
    )[3]
    return (
        f'=IF(OR({r["row_count"]}=0,{r["bucket_count"]}=0),0,3)',
        f'={r["row_count"]}*{r["bucket_count"]}*({r["count_bits"]}+1)',
        f'={r["row_count"]}*{r["bucket_count"]}*({r["count_bits"]}+2^{r["count_bits"]}+1+{r["k_in"]}) + {scratch}',
        direct_comm,
    )


def _select_interval_tiny_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=SelectIntervalTinyTable_rounds({r["M"]},{r["input_bits"]},{r["k_out"]},{r["payload_numel"]})',
        f'=SelectIntervalTinyTable_online({r["M"]},{r["input_bits"]},{r["k_out"]},{r["payload_numel"]})',
        f'=SelectIntervalTinyTable_storage({r["M"]},{r["input_bits"]},{r["k_out"]},{r["payload_numel"]})',
        f'=SelectIntervalTinyTable_comm({r["M"]},{r["input_bits"]},{r["k_out"]},{r["payload_numel"]})',
    )


def _matmul_secret_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["L"]}=0,{r["R"]}=0,{r["O"]}=0,{r["k_in"]}=0),0,1)',
        f'=({r["L"]}+{r["R"]})*{r["k_in"]}',
        f'=({r["L"]}+{r["R"]}+{r["O"]})*{r["k_in"]}',
        '=0',
    )


def _matmul_owner_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["L"]}=0,{r["O"]}=0,{r["k_in"]}=0),0,1)',
        f'={r["L"]}*{r["k_in"]}',
        f'=({r["L"]}+{r["O"]})*{r["k_in"]}',
        f'=({r["L"]}+{r["O"]})*{r["k_in"]}',
    )


def _matmul_static_right_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["L"]}=0,{r["R"]}=0,{r["O"]}=0,{r["k_in"]}=0),0,1)',
        f'={r["L"]}*{r["k_in"]}',
        f'=({r["L"]}+2*{r["R"]}+{r["O"]})*{r["k_in"]}',
        f'={r["R"]}*{r["k_in"]}',
    )


def _mul_owner_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return _matmul_owner_formula(r)


def _mul_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["M"]}=0,{r["k_in"]}=0),0,1)',
        f'=2*{r["M"]}*{r["k_in"]}',
        f'=3*{r["M"]}*{r["k_in"]}',
        '=0',
    )


def _mul3_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["M"]}=0,{r["k_in"]}=0),0,1)',
        f'=3*{r["M"]}*{r["k_in"]}',
        f'=7*{r["M"]}*{r["k_in"]}',
        '=0',
    )


def _mul_mixed_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["M"]}=0,{r["k_in"]}=0),0,1)',
        f'=(({r["pairs"]}*2)+({r["triples"]}*3))*{r["M"]}*{r["k_in"]}',
        f'=(({r["pairs"]}*3)+({r["triples"]}*7))*{r["M"]}*{r["k_in"]}',
        '=0',
    )


def _dot_square_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["M"]}=0,{r["vec_len"]}=0,{r["k_in"]}=0),0,1)',
        f'={r["M"]}*{r["vec_len"]}*{r["k_in"]}',
        f'={r["M"]}*({r["vec_len"]}+1)*{r["k_in"]}',
        '=0',
    )


def _vec_scalar_vec_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["M"]}=0,{r["vec_len"]}=0,{r["k_in"]}=0),0,1)',
        f'={r["M"]}*((2*{r["vec_len"]}*{r["k_in"]})+{r["k_in"]})',
        f'={r["M"]}*((6*{r["vec_len"]}*{r["k_in"]})+{r["k_in"]})',
        '=0',
    )


def _vec_scalar_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF(OR({r["M"]}=0,{r["vec_len"]}=0,{r["k_in"]}=0),0,1)',
        f'={r["M"]}*(({r["vec_len"]}*{r["k_in"]})+{r["k_in"]})',
        f'={r["M"]}*((2*{r["vec_len"]}*{r["k_in"]})+{r["k_in"]})',
        '=0',
    )


def _threshold_lut8_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=PointSelectTinyBits_rounds({r["M"]},8,4,{r["count_bits"]})',
        f'=PointSelectTinyBits_online({r["M"]},8,4,{r["count_bits"]})',
        f'=PointSelectTinyBits_storage({r["M"]},8,4,{r["count_bits"]})',
        f'=PointSelectTinyBits_comm({r["M"]},8,4,{r["count_bits"]})',
    )


def _exp_batchtr_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    sign3_scratch = _subsetprods_scratch_formula(r["M"], "4", "17", "3")
    sign4_scratch = _subsetprods_scratch_formula(r["M"], "4", "17", "4")
    ltz3_scratch = _subsetprods_scratch_formula(r["M"], "3", "3", "1")
    ltz4_scratch = _subsetprods_scratch_formula(r["M"], "4", "4", "1")
    return (
        f'=IF({r["M"]}=0,0,3)',
        f'={r["M"]}*26',
        f'={r["M"]}*(17 + (9 + 3*32) + (5 + 4*48) + (3 + 2^3 + 1 + 9) + (4 + 2^4 + 1 + 5)) + 2*({sign3_scratch}) + 3*({sign4_scratch}) + ({ltz3_scratch}) + ({ltz4_scratch})',
        f'=2*SignLocalComm_comm({r["M"]},4,3) + 3*SignLocalComm_comm({r["M"]},4,4) + SmallLTZLocalComm_comm({r["M"]},3,1) + SmallLTZLocalComm_comm({r["M"]},4,1)',
    )


def _direct_exp_batchtr_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    sign3 = _direct_sign_local_comm_formula({"M": r["M"], "digit_bits": "4", "compare_bits": "3"})[3].lstrip("=")
    sign4 = _direct_sign_local_comm_formula({"M": r["M"], "digit_bits": "4", "compare_bits": "4"})[3].lstrip("=")
    ltz3 = _direct_small_ltz_local_comm_formula({"M": r["M"], "compare_bits": "3", "table_bits": "1"})[3].lstrip("=")
    ltz4 = _direct_small_ltz_local_comm_formula({"M": r["M"], "compare_bits": "4", "table_bits": "1"})[3].lstrip("=")
    sign3_scratch = _subsetprods_scratch_formula(r["M"], "4", "17", "3")
    sign4_scratch = _subsetprods_scratch_formula(r["M"], "4", "17", "4")
    ltz3_scratch = _subsetprods_scratch_formula(r["M"], "3", "3", "1")
    ltz4_scratch = _subsetprods_scratch_formula(r["M"], "4", "4", "1")
    return (
        f'=IF({r["M"]}=0,0,3)',
        f'={r["M"]}*26',
        f'={r["M"]}*(17 + (9 + 3*32) + (5 + 4*48) + (3 + 2^3 + 1 + 9) + (4 + 2^4 + 1 + 5)) + 2*({sign3_scratch}) + 3*({sign4_scratch}) + ({ltz3_scratch}) + ({ltz4_scratch})',
        f'=2*({sign3}) + 3*({sign4}) + ({ltz3}) + ({ltz4})',
    )


def _mixed_lookup_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    ltz_scratch = _subsetprods_scratch_formula(r["M"], "9", "9", "1")
    dense_scratch = _subsetprods_scratch_formula(r["M"], "4", "4", r["k_in"])
    return (
        f'=IF({r["M"]}=0,0,3)',
        f'={r["M"]}*(9+4+4)+{r["M"]}',
        f'={r["M"]}*(9+2^9+1+{r["k_in"]}) + 2*{r["M"]}*(4+{r["k_in"]}*2^4) + ({ltz_scratch}) + 2*({dense_scratch})',
        f'=SmallLTZLocalComm_comm({r["M"]},9,1) + 2*DenseLUTLocalComm_comm({r["M"]},4,{r["k_in"]},1)',
    )


def _direct_mixed_lookup_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    ltz = _direct_small_ltz_local_comm_formula({"M": r["M"], "compare_bits": "9", "table_bits": "1"})[3].lstrip("=")
    dense = _direct_dense_lut_local_comm_formula({"M": r["M"], "input_bits": "4", "k_out": r["k_in"], "payload_numel": "1"})[3].lstrip("=")
    ltz_scratch = _subsetprods_scratch_formula(r["M"], "9", "9", "1")
    dense_scratch = _subsetprods_scratch_formula(r["M"], "4", "4", r["k_in"])
    return (
        f'=IF({r["M"]}=0,0,3)',
        f'={r["M"]}*(9+4+4)+{r["M"]}',
        f'={r["M"]}*(9+2^9+1+{r["k_in"]}) + 2*{r["M"]}*(4+{r["k_in"]}*2^4) + ({ltz_scratch}) + 2*({dense_scratch})',
        f'=({ltz}) + 2*({dense})',
    )


def _mixed_lookup_selector_b2a_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF({r["M"]}=0,0,2)',
        f'=SmallLTZLow_online({r["M"]},9,{r["k_in"]}) + 2*DenseLUTSelectorB2A_online({r["M"]},4,{r["k_in"]})',
        f'=SmallLTZLow_storage({r["M"]},9,{r["k_in"]}) + 2*DenseLUTSelectorB2A_storage({r["M"]},4,{r["k_in"]})',
        f'=SmallLTZLocalComm_comm({r["M"]},9,1) + 2*DenseLUTSelectorB2AComm_comm({r["M"]},4)',
    )


def _direct_mixed_lookup_selector_b2a_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    ltz = _direct_small_ltz_local_comm_formula({"M": r["M"], "compare_bits": "9", "table_bits": "1"})[3].lstrip("=")
    dense = _direct_dense_lut_selector_b2a_comm_formula({"M": r["M"], "input_bits": "4"})[3].lstrip("=")
    ltz_scratch = _subsetprods_scratch_formula(r["M"], "9", "9", "1")
    dense_scratch = _subsetprods_scratch_formula(r["M"], "4", "4", "1")
    return (
        f'=IF({r["M"]}=0,0,2)',
        f'={r["M"]}*(9+1) + 2*{r["M"]}*(4+2^4)',
        f'={r["M"]}*(9+2^9+1+{r["k_in"]}) + 2*{r["M"]}*(4+2^4+2^4*(1+{r["k_in"]})) + ({ltz_scratch}) + 2*({dense_scratch})',
        f'=({ltz}) + 2*({dense})',
    )


def _lt_arithmetic_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=SharedOuterInterval_rounds({r["M"]},1,{r["k_in"]},{r["digit_bits"]},{r["k_out"]})',
        f'=SharedOuterInterval_online({r["M"]},1,{r["k_in"]},{r["digit_bits"]},{r["k_out"]})',
        f'=SharedOuterInterval_storage({r["M"]},1,{r["k_in"]},{r["digit_bits"]},{r["k_out"]})',
        f'=SharedOuterInterval_comm({r["M"]},1,{r["k_in"]},{r["digit_bits"]},{r["k_out"]})',
    )


def _lt_alias_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=LTArithmetic_rounds({r["M"]},{r["k_in"]},{r["digit_bits"]},{r["k_out"]})',
        f'=LTArithmetic_online({r["M"]},{r["k_in"]},{r["digit_bits"]},{r["k_out"]})',
        f'=LTArithmetic_storage({r["M"]},{r["k_in"]},{r["digit_bits"]},{r["k_out"]})',
        f'=LTArithmetic_comm({r["M"]},{r["k_in"]},{r["digit_bits"]},{r["k_out"]})',
    )


def _fixed_private_linear_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=IF({r["linear_mode"]}="model_owner_preproc",MulOwner_rounds({r["L"]},{r["O"]},{r["k_in"]}),MatMulStaticRight_rounds({r["L"]},{r["R"]},{r["O"]},{r["k_in"]})) + Trunc_rounds({r["O"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},0)',
        f'=IF({r["linear_mode"]}="model_owner_preproc",MulOwner_online({r["L"]},{r["O"]},{r["k_in"]}),MatMulStaticRight_online({r["L"]},{r["R"]},{r["O"]},{r["k_in"]})) + Trunc_online({r["O"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},0)',
        f'=IF({r["linear_mode"]}="model_owner_preproc",MulOwner_storage({r["L"]},{r["O"]},{r["k_in"]}),MatMulStaticRight_storage({r["L"]},{r["R"]},{r["O"]},{r["k_in"]})) + Trunc_storage({r["O"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},0)',
        f'=IF({r["linear_mode"]}="model_owner_preproc",MulOwner_comm({r["L"]},{r["O"]},{r["k_in"]}),0) + Trunc_comm({r["O"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},0)',
    )


def _shared_matmul_with_trunc_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=MatMulSecret_rounds({r["L"]},{r["R"]},{r["O"]},{r["k_in"]}) + Trunc_rounds({r["O"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},{r["use_b2a"]})',
        f'=MatMulSecret_online({r["L"]},{r["R"]},{r["O"]},{r["k_in"]}) + Trunc_online({r["O"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},{r["use_b2a"]})',
        f'=MatMulSecret_storage({r["L"]},{r["R"]},{r["O"]},{r["k_in"]}) + Trunc_storage({r["O"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},{r["use_b2a"]})',
        f'=Trunc_comm({r["O"]},{r["k_in"]},{r["ell"]},{r["digit_bits"]},{r["mode"]},{r["use_b2a"]})',
    )


def _gelu_selected_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    mul_rounds = "Mul_rounds" if SELECTED_GELU_POLY_DEGREE <= 1 else "MulMixed_rounds"
    mul_online = "Mul_online" if SELECTED_GELU_POLY_DEGREE <= 1 else "MulMixed_online"
    mul_storage = "Mul_storage" if SELECTED_GELU_POLY_DEGREE <= 1 else "MulMixed_storage"
    mul_args = f'{r["M"]},{r["k_in"]}' if SELECTED_GELU_POLY_DEGREE <= 1 else f'{r["M"]},{r["k_in"]},1,1'
    return (
        f'=Trunc_rounds({r["M"]},{r["k_in"]},{SELECTED_GELU_TRUNC_BITS},{SELECTED_GELU_TRUNC_DIGIT_BITS},{r["mode"]},0) + SelectIntervalOuter_rounds({r["M"]},{SELECTED_GELU_THRESHOLD_COUNT},{r["compare_bits"]},{r["compare_digit_bits"]},{r["k_in"]}) + {mul_rounds}({mul_args})',
        f'=Trunc_online({r["M"]},{r["k_in"]},{SELECTED_GELU_TRUNC_BITS},{SELECTED_GELU_TRUNC_DIGIT_BITS},{r["mode"]},0) + SelectIntervalOuter_online({r["M"]},{SELECTED_GELU_THRESHOLD_COUNT},{r["compare_bits"]},{r["compare_digit_bits"]},{r["k_in"]}) + {mul_online}({mul_args})',
        f'=Trunc_storage({r["M"]},{r["k_in"]},{SELECTED_GELU_TRUNC_BITS},{SELECTED_GELU_TRUNC_DIGIT_BITS},{r["mode"]},0) + SelectIntervalOuter_storage({r["M"]},{SELECTED_GELU_THRESHOLD_COUNT},{r["compare_bits"]},{r["compare_digit_bits"]},{r["k_in"]}) + {mul_storage}({mul_args})',
        f'=Trunc_comm({r["M"]},{r["k_in"]},{SELECTED_GELU_TRUNC_BITS},{SELECTED_GELU_TRUNC_DIGIT_BITS},{r["mode"]},0) + SelectIntervalOuter_comm({r["M"]},{SELECTED_GELU_THRESHOLD_COUNT},{r["compare_bits"]},{r["compare_digit_bits"]},{r["k_in"]})',
    )


def _layernorm_selected_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    structured_norm_mode = f'IF({r["mode"]}="local","probabilistic",{r["mode"]})'
    names = ("rounds", "online", "storage", "comm")
    parts: list[list[str]] = [[] for _ in range(4)]
    for idx, suffix in enumerate(names):
        parts[idx].extend(
            [
                f'=Trunc_{suffix}({r["M"]},{r["k_in"]},{SELECTED_LAYERNORM_MEAN_INV_FRAC_BITS},{SELECTED_LAYERNORM_MEAN_TRUNC_DIGIT_BITS},{r["mode"]},0)',
                f'=DotSquare_{suffix}({r["M"]},{SELECTED_LAYERNORM_HIDDEN_DIM},{r["k_in"]})' if suffix != "comm" else "",
                f'=Trunc_{suffix}({r["M"]},{r["k_in"]},{SELECTED_LAYERNORM_TRUNC_BITS},{SELECTED_LAYERNORM_TRUNC_DIGIT_BITS},{r["mode"]},0)',
                f'=SelectIntervalOuter_{suffix}({r["M"]},{SELECTED_LAYERNORM_STRUCTURED_EXP_THRESHOLD_COUNT},{SELECTED_LAYERNORM_STRUCTURED_EXP_COMPARE_RING_BITS},{SELECTED_LAYERNORM_STRUCTURED_EXP_COMPARE_DIGIT_BITS},{r["k_in"]})',
                f'=Mul_{suffix}({r["M"]},{r["k_in"]})' if suffix != "comm" else f'=Mul_comm({r["M"]},{r["k_in"]})',
                f'=Trunc_{suffix}({r["M"]},{r["k_in"]},{SELECTED_LAYERNORM_STRUCTURED_NORM_TRUNC_BITS},{SELECTED_LAYERNORM_STRUCTURED_NORM_TRUNC_DIGIT_BITS},{structured_norm_mode},0)',
                f'=SelectIntervalOuter_{suffix}({r["M"]},{SELECTED_LAYERNORM_STRUCTURED_NORM_THRESHOLD_COUNT},{SELECTED_LAYERNORM_STRUCTURED_NORM_COMPARE_RING_BITS},{SELECTED_LAYERNORM_STRUCTURED_NORM_COMPARE_DIGIT_BITS},{r["k_in"]})',
                f'=Mul_{suffix}({r["M"]}*{SELECTED_LAYERNORM_STRUCTURED_NORM_REGION_COUNT},{r["k_in"]})' if suffix != "comm" else f'=Mul_comm({r["M"]}*{SELECTED_LAYERNORM_STRUCTURED_NORM_REGION_COUNT},{r["k_in"]})',
                f'=VecScalar_{suffix}({r["M"]},{SELECTED_LAYERNORM_HIDDEN_DIM},{r["k_in"]})' if suffix != "comm" else "",
                f'=Trunc_{suffix}({r["M"]}*{SELECTED_LAYERNORM_HIDDEN_DIM},{r["k_in"]},{FRAC_BITS},{SELECTED_LAYERNORM_FINAL_TRUNC_DIGIT_BITS},{r["final_mode"]},0)',
            ]
        )
    return tuple(_sum_formula_parts(*entry) for entry in parts)  # type: ignore[return-value]


def _rmsnorm_selected_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    structured_norm_mode = f'IF({r["mode"]}="local","probabilistic",{r["mode"]})'
    names = ("rounds", "online", "storage", "comm")
    parts: list[list[str]] = [[] for _ in range(4)]
    for idx, suffix in enumerate(names):
        parts[idx].extend(
            [
                f'=DotSquare_{suffix}({r["M"]},{SELECTED_LAYERNORM_HIDDEN_DIM},{r["k_in"]})' if suffix != "comm" else "",
                f'=Trunc_{suffix}({r["M"]},{r["k_in"]},{SELECTED_LAYERNORM_TRUNC_BITS},{SELECTED_LAYERNORM_TRUNC_DIGIT_BITS},{r["mode"]},0)',
                f'=SelectIntervalOuter_{suffix}({r["M"]},{SELECTED_LAYERNORM_STRUCTURED_EXP_THRESHOLD_COUNT},{SELECTED_LAYERNORM_STRUCTURED_EXP_COMPARE_RING_BITS},{SELECTED_LAYERNORM_STRUCTURED_EXP_COMPARE_DIGIT_BITS},{r["k_in"]})',
                f'=Mul_{suffix}({r["M"]},{r["k_in"]})' if suffix != "comm" else f'=Mul_comm({r["M"]},{r["k_in"]})',
                f'=Trunc_{suffix}({r["M"]},{r["k_in"]},{SELECTED_LAYERNORM_STRUCTURED_NORM_TRUNC_BITS},{SELECTED_LAYERNORM_STRUCTURED_NORM_TRUNC_DIGIT_BITS},{structured_norm_mode},0)',
                f'=SelectIntervalOuter_{suffix}({r["M"]},{SELECTED_LAYERNORM_STRUCTURED_NORM_THRESHOLD_COUNT},{SELECTED_LAYERNORM_STRUCTURED_NORM_COMPARE_RING_BITS},{SELECTED_LAYERNORM_STRUCTURED_NORM_COMPARE_DIGIT_BITS},{r["k_in"]})',
                f'=Mul_{suffix}({r["M"]}*{SELECTED_LAYERNORM_STRUCTURED_NORM_REGION_COUNT},{r["k_in"]})' if suffix != "comm" else f'=Mul_comm({r["M"]}*{SELECTED_LAYERNORM_STRUCTURED_NORM_REGION_COUNT},{r["k_in"]})',
                f'=VecScalar_{suffix}({r["M"]},{SELECTED_LAYERNORM_HIDDEN_DIM},{r["k_in"]})' if suffix != "comm" else "",
                f'=Trunc_{suffix}({r["M"]}*{SELECTED_LAYERNORM_HIDDEN_DIM},{r["k_in"]},{FRAC_BITS},{SELECTED_LAYERNORM_FINAL_TRUNC_DIGIT_BITS},{r["final_mode"]},0)',
            ]
        )
    return tuple(_sum_formula_parts(*entry) for entry in parts)  # type: ignore[return-value]


def _softmax_baseline_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return _direct_softmax_selected_formula(r)


def _gelu_alias_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=GeLUSelected_rounds({r["M"]},{r["k_in"]},{r["mode"]},{r["compare_bits"]},{r["compare_digit_bits"]})',
        f'=GeLUSelected_online({r["M"]},{r["k_in"]},{r["mode"]},{r["compare_bits"]},{r["compare_digit_bits"]})',
        f'=GeLUSelected_storage({r["M"]},{r["k_in"]},{r["mode"]},{r["compare_bits"]},{r["compare_digit_bits"]})',
        f'=GeLUSelected_comm({r["M"]},{r["k_in"]},{r["mode"]},{r["compare_bits"]},{r["compare_digit_bits"]})',
    )


def _layernorm_alias_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=LayerNormSelected_rounds({r["M"]},{r["k_in"]},{r["mode"]},{r["final_mode"]},{r["compare_bits"]},{r["compare_digit_bits"]},{r["private_gamma"]})',
        f'=LayerNormSelected_online({r["M"]},{r["k_in"]},{r["mode"]},{r["final_mode"]},{r["compare_bits"]},{r["compare_digit_bits"]},{r["private_gamma"]})',
        f'=LayerNormSelected_storage({r["M"]},{r["k_in"]},{r["mode"]},{r["final_mode"]},{r["compare_bits"]},{r["compare_digit_bits"]},{r["private_gamma"]})',
        f'=LayerNormSelected_comm({r["M"]},{r["k_in"]},{r["mode"]},{r["final_mode"]},{r["compare_bits"]},{r["compare_digit_bits"]},{r["private_gamma"]})',
    )


def _rmsnorm_alias_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=RMSNormSelected_rounds({r["M"]},{r["k_in"]},{r["mode"]},{r["final_mode"]},{r["compare_bits"]},{r["compare_digit_bits"]})',
        f'=RMSNormSelected_online({r["M"]},{r["k_in"]},{r["mode"]},{r["final_mode"]},{r["compare_bits"]},{r["compare_digit_bits"]})',
        f'=RMSNormSelected_storage({r["M"]},{r["k_in"]},{r["mode"]},{r["final_mode"]},{r["compare_bits"]},{r["compare_digit_bits"]})',
        f'=RMSNormSelected_comm({r["M"]},{r["k_in"]},{r["mode"]},{r["final_mode"]},{r["compare_bits"]},{r["compare_digit_bits"]})',
    )


def _softmax_alias_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        f'=RadixSoftmaxBaseline_rounds({r["seq_len"]},{r["k_in"]},{r["mode"]})',
        f'=RadixSoftmaxBaseline_online({r["seq_len"]},{r["k_in"]},{r["mode"]})',
        f'=RadixSoftmaxBaseline_storage({r["seq_len"]},{r["k_in"]},{r["mode"]})',
        f'=RadixSoftmaxBaseline_comm({r["seq_len"]},{r["k_in"]},{r["mode"]})',
    )


BLOCKS: dict[str, FormulaBlock] = {
    "LTRand": FormulaBlock("LTRand", "LTRand(M,k_in,ell,digit_bits,m_out,storage_mode)", "dispatch to direct/low", "dispatch to direct/low", "dispatch to direct/low", "dispatch to direct/low specialized preprocessing communication", _ltrand_dispatch_formula, ("M", "k_in", "ell", "digit_bits", "m_out", "storage_mode"), "Paper-facing LTRand wrapper with explicit direct and low-storage modes."),
    "LTRandDirect": FormulaBlock("LTRandDirect", "LTRandDirect(M,k_in,ell,digit_bits,m_out)", "2", "M*k_in + M*c", "M*(k_in + 2*m_out + c*digit_sum) + M*(c + m_out*2^c)", "0", _ltrand_direct_formula, ("M", "k_in", "ell", "digit_bits", "m_out"), "Base masked-opening primitive in direct mode."),
    "LTRandLow": FormulaBlock("LTRandLow", "LTRandLow(M,k_in,ell,digit_bits,m_out)", "3", "M*k_in + M*c + M", "M*(k_in + 2*m_out + c*digit_sum) + M*(c + 2^c + 1 + m_out)", "0", _ltrand_low_formula, ("M", "k_in", "ell", "digit_bits", "m_out"), "Base masked-opening primitive in low-storage mode."),
    "LTRandLocalComm": FormulaBlock("LTRandLocalComm", "LTRandLocalComm(M,ell,digit_bits,m_out,include_small,use_b2a)", "0", "0", "0", "subset-products communication", _ltrand_local_comm_formula, ("M", "ell", "digit_bits", "m_out", "include_small", "use_b2a"), "Non-exempt preprocessing communication needed to materialize specialized LTRand helper tables."),
    "TR": FormulaBlock("TR", "TR(M,k_in,ell,digit_bits,k_out)", "LTRandDirect", "LTRandDirect", "LTRandDirect", "LTRand helper communication", _tr_alias_formula, ("M", "k_in", "ell", "digit_bits", "k_out"), "Paper-facing reduced-ring truncation."),
    "TRReducedExact": FormulaBlock("TRReducedExact", "TRReducedExact(M,k_in,ell,digit_bits,k_out)", "LTRandLow", "LTRandLow", "LTRandLow", "LTRand helper communication", _tr_reduced_exact_formula, ("M", "k_in", "ell", "digit_bits", "k_out"), "Exact reduced-ring truncation built from low-storage LTRand."),
    "Trunc": FormulaBlock("Trunc", "Trunc(M,k_in,ell,digit_bits,mode,use_b2a)", "mode dispatch", "mode dispatch", "mode dispatch", "mode dispatch", _trunc_alias_formula, ("M", "k_in", "ell", "digit_bits", "mode", "use_b2a"), "Paper-facing exact / probabilistic / local truncation wrapper."),
    "TruncExactDirect": FormulaBlock("TruncExactDirect", "TruncExactDirect(M,k_in,ell,digit_bits)", "LTRandDirect", "LTRandDirect", "LTRandDirect", "LTRand helper communication", _trunc_exact_direct_formula, ("M", "k_in", "ell", "digit_bits"), "Exact same-ring truncation in direct mode."),
    "TruncExactLow": FormulaBlock("TruncExactLow", "TruncExactLow(M,k_in,ell,digit_bits)", "LTRandLow", "LTRandLow", "LTRandLow", "LTRand helper communication", _trunc_exact_low_formula, ("M", "k_in", "ell", "digit_bits"), "Exact same-ring truncation in low-storage mode."),
    "ProbTrunc": FormulaBlock("ProbTrunc", "ProbTrunc(M,k_in)", "1", "M*k_in", "2*M*k_in", "0", _prob_trunc_formula, ("M", "k_in"), "Probabilistic truncation."),
    "LocalTrunc": FormulaBlock("LocalTrunc", "LocalTrunc(M,k_in)", "0", "0", "0", "0", _local_trunc_formula, ("M", "k_in"), "Local truncation, modeled as free in the current accounting."),
    "ModeTrunc": FormulaBlock("ModeTrunc", "ModeTrunc(M,k_in,ell,digit_bits,mode,use_b2a)", "mode dispatch", "mode dispatch", "mode dispatch", "mode dispatch", _mode_trunc_formula, ("M", "k_in", "ell", "digit_bits", "mode", "use_b2a"), "Mode-aware same-ring truncation wrapper."),
    "LT": FormulaBlock("LT", "LT(M,k_in,digit_bits,k_out)", "3", "batched public-threshold compare", "batched public-threshold compare", "helper-table communication", _lt_alias_formula, ("M", "k_in", "digit_bits", "k_out"), "Paper-facing arithmetic less-than against one public threshold."),
    "LTArithmetic": FormulaBlock("LTArithmetic", "LTArithmetic(M,k_in,digit_bits,k_out)", "3", "batched public-threshold compare", "batched public-threshold compare", "helper-table communication", _lt_arithmetic_formula, ("M", "k_in", "digit_bits", "k_out"), "Arithmetic less-than against one public threshold."),
    "SelectIntervalOuter": FormulaBlock("SelectIntervalOuter", "SelectIntervalOuter(T,threshold_count,compare_bits,digit_bits,k_out)", "3", "batched public-threshold compare", "batched public-threshold compare", "helper-table communication", _select_interval_outer_formula, ("T", "threshold_count", "compare_bits", "digit_bits", "k_out"), "Paper-facing interval selection with one masked opening reused across thresholds."),
    "SharedOuterInterval": FormulaBlock("SharedOuterInterval", "SharedOuterInterval(T,threshold_count,compare_bits,digit_bits,k_out)", "3", "T*compare_bits + threshold_count*T*c + threshold_count*T", "one masked opening + small-domain helper tables + B2A payloads", "LTRand helper communication + threshold_count*small_ltz helper communication", _shared_outer_interval_formula, ("T", "threshold_count", "compare_bits", "digit_bits", "k_out"), "Interval selection with one masked opening reused across thresholds."),
    "SharedOuterIntervalLocalComm": FormulaBlock("SharedOuterIntervalLocalComm", "SharedOuterIntervalLocalComm(T,threshold_count,compare_bits,digit_bits)", "0", "0", "0", "subset-products communication", _shared_outer_interval_local_comm_formula, ("T", "threshold_count", "compare_bits", "digit_bits"), "Non-exempt preprocessing communication for interval selection with reused masked opening."),
    "SelectIntervalTinyTable": FormulaBlock("SelectIntervalTinyTable", "SelectIntervalTinyTable(M,input_bits,k_out,payload_numel)", "1", "M*input_bits", "M*(input_bits + payload_numel*k_out*2^input_bits)", "dense-LUT preprocessing communication", _tiny_interval_table_formula, ("M", "input_bits", "k_out", "payload_numel"), "Small-domain masked table evaluation. The paper's dealer-free preprocessing formulas are exposed separately via PrepSubsetProdsMults, PrepSubsetProdsRounds, and PrepProdsToPointAdds."),
    "SelectIntervalTiny": FormulaBlock("SelectIntervalTiny", "SelectIntervalTiny(M,input_bits,k_out,payload_numel)", "1", "M*input_bits", "masked table size only", "dense-LUT preprocessing communication", _select_interval_tiny_formula, ("M", "input_bits", "k_out", "payload_numel"), "Paper-facing small-domain interval-selection wrapper."),
    "PointSelectTiny": FormulaBlock("PointSelectTiny", "PointSelectTiny(M,input_bits,k_out,payload_numel)", "1", "M*input_bits", "M*(input_bits + payload_numel*k_out*2^input_bits)", "dense-LUT preprocessing communication", _point_select_tiny_formula, ("M", "input_bits", "k_out", "payload_numel"), "Paper-facing small-domain point-selected table."),
    "PointSelectTinyBits": FormulaBlock("PointSelectTinyBits", "PointSelectTinyBits(M,input_bits,payload_numel,k_out)", "2", "M*(input_bits+payload_numel)", "M*(input_bits + payload_numel*2^input_bits + payload_numel*(1+k_out))", "dense-LUT preprocessing communication", _point_select_tiny_bits_formula, ("M", "input_bits", "payload_numel", "k_out"), "Small-domain point-selected bit table followed by one B2A lift per output bit."),
    "SmallLTZLow": FormulaBlock("SmallLTZLow", "SmallLTZLow(M,compare_bits,k_out)", "2", "M*compare_bits + M", "M*(compare_bits + 2^compare_bits + 1 + k_out)", "0", _small_ltz_low_formula, ("M", "compare_bits", "k_out"), "Low-storage small-LTZ helper."),
    "SmallLTZLocalComm": FormulaBlock("SmallLTZLocalComm", "SmallLTZLocalComm(M,compare_bits,table_bits)", "0", "0", "0", "subset-products communication", _small_ltz_local_comm_formula, ("M", "compare_bits", "table_bits"), "Non-exempt preprocessing communication for small-LTZ tables."),
    "SignLocalComm": FormulaBlock("SignLocalComm", "SignLocalComm(M,digit_bits,compare_bits)", "0", "0", "0", "subset-products communication", _sign_local_comm_formula, ("M", "digit_bits", "compare_bits"), "Non-exempt preprocessing communication for sign tables."),
    "DenseLUTLocalComm": FormulaBlock("DenseLUTLocalComm", "DenseLUTLocalComm(M,input_bits,k_out,payload_numel)", "0", "0", "0", "subset-products communication", _dense_lut_local_comm_formula, ("M", "input_bits", "k_out", "payload_numel"), "Non-exempt preprocessing communication for small dense LUTs."),
    "DenseLUTSelectorB2A": FormulaBlock("DenseLUTSelectorB2A", "DenseLUTSelectorB2A(M,input_bits,k_out)", "2", "M*(input_bits+2^input_bits)", "M*(input_bits+2^input_bits+2^input_bits*(1+k_out))", "selector point-vector preprocessing communication", _dense_lut_selector_b2a_formula, ("M", "input_bits", "k_out"), "Small dense LUT via a point selector and parallel B2A on the selector bits."),
    "DenseLUTSelectorB2AComm": FormulaBlock("DenseLUTSelectorB2AComm", "DenseLUTSelectorB2AComm(M,input_bits)", "0", "0", "0", "subset-products communication", _dense_lut_selector_b2a_comm_formula, ("M", "input_bits"), "Non-exempt preprocessing communication for a selector point vector."),
    "ExpFactorSelectorB2A": FormulaBlock("ExpFactorSelectorB2A", "ExpFactorSelectorB2A(M,k_in)", "2", "2*DenseLUTSelectorB2A_online(M,4,k_in)", "2*DenseLUTSelectorB2A_storage(M,4,k_in)", "2*DenseLUTSelectorB2A communication", _exp_factor_selector_b2a_formula, ("M", "k_in"), "Two 4-bit selector-B2A lookups for exponent factors."),
    "ExpTauSelectorCompareBatched": FormulaBlock("ExpTauSelectorCompareBatched", "ExpTauSelectorCompareBatched(M,k_in)", "max SelectIntervalOuter/selector rounds", "SelectIntervalOuter + two selector lookups", "SelectIntervalOuter + two selector lookups", "interval-selection + selector preprocessing communication", _exp_tau_selector_compare_batched_formula, ("M", "k_in"), "Batched exponent tau comparison and the high/low factor selector lookups."),
    "Mul": FormulaBlock("Mul", "Mul(M,k_in)", "1", "2*M*k_in", "3*M*k_in", "0", _mul_formula, ("M", "k_in"), "Standard Beaver multiplication."),
    "MulOwner": FormulaBlock("MulOwner", "MulOwner(L,O,k_in)", "1", "L*k_in", "(L+O)*k_in", "(L+O)*k_in", _mul_owner_formula, ("L", "O", "k_in"), "Owner-mode fixed-weight multiply used by the client/server variant."),
    "Mul3": FormulaBlock("Mul3", "Mul3(M,k_in)", "1", "3*M*k_in", "7*M*k_in", "0", _mul3_formula, ("M", "k_in"), "Three-input Beaver multiplication."),
    "MulMixed": FormulaBlock("MulMixed", "MulMixed(M,k_in,pairs,triples)", "1", "((2*pairs)+(3*triples))*M*k_in", "((3*pairs)+(7*triples))*M*k_in", "0", _mul_mixed_formula, ("M", "k_in", "pairs", "triples"), "One fused round containing pair and triple terms."),
    "MatMulSecret": FormulaBlock("MatMulSecret", "MatMulSecret(L,R,O,k_in)", "1", "(L+R)*k_in", "(L+R+O)*k_in", "0", _matmul_secret_formula, ("L", "R", "O", "k_in"), "Matrix Beaver multiplication for secret-shared operands."),
    "MatMulStaticRight": FormulaBlock("MatMulStaticRight", "MatMulStaticRight(L,R,O,k_in)", "1", "L*k_in", "(L+2*R+O)*k_in", "R*k_in", _matmul_static_right_formula, ("L", "R", "O", "k_in"), "Strict fixed-weight linear with an offline masked-right opening under generic Beaver preprocessing."),
    "MatMulOwner": FormulaBlock("MatMulOwner", "MatMulOwner(L,O,k_in)", "1", "L*k_in", "(L+O)*k_in", "(L+O)*k_in", _matmul_owner_formula, ("L", "O", "k_in"), "Client/server owner-mode fixed-weight preprocessing and online open-left path."),
    "DotSquare": FormulaBlock("DotSquare", "DotSquare(M,vec_len,k_in)", "1", "M*vec_len*k_in", "M*(vec_len+1)*k_in", "0", _dot_square_formula, ("M", "vec_len", "k_in"), "Structured dot-square gadget."),
    "VecScalarVec": FormulaBlock("VecScalarVec", "VecScalarVec(M,vec_len,k_in)", "1", "M*(2*vec_len*k_in + k_in)", "M*(6*vec_len*k_in + k_in)", "0", _vec_scalar_vec_formula, ("M", "vec_len", "k_in"), "Structured vector-scalar-vector multiply."),
    "VecScalar": FormulaBlock("VecScalar", "VecScalar(M,vec_len,k_in)", "1", "M*(vec_len*k_in + k_in)", "M*(2*vec_len*k_in + k_in)", "0", _vec_scalar_formula, ("M", "vec_len", "k_in"), "Structured vector-scalar multiply."),
    "ThresholdLUT8": FormulaBlock("ThresholdLUT8", "ThresholdLUT8(M,count_bits)", "2", "M*(8+4)", "M*(8 + 4*2^8 + 4*(1+count_bits))", "dense-LUT preprocessing communication", _threshold_lut8_formula, ("M", "count_bits"), "Legacy helper label for the selected 8-bit threshold-hit point LUT."),
    "SoftmaxRefineThreshold": FormulaBlock("SoftmaxRefineThreshold", "SoftmaxRefineThreshold(M,bucket_count,compare_bits,count_bits)", "2", "point-selected small LUT + B2A", "point-selected small LUT + B2A", "dense-LUT preprocessing communication", _softmax_refine_threshold_formula, ("M", "bucket_count", "compare_bits", "count_bits"), "Selected radix-softmax refine-threshold point-LUT batch."),
    "SoftmaxRefineBucket": FormulaBlock("SoftmaxRefineBucket", "SoftmaxRefineBucket(row_count,bucket_count,count_bits,k_in)", "3", "row_count*bucket_count*(count_bits+1)", "row_count*bucket_count*(count_bits+2^count_bits+1+k_in)", "small-LTZ preprocessing communication", _softmax_refine_bucket_formula, ("row_count", "bucket_count", "count_bits", "k_in"), "Selected radix-softmax refine bucket selection."),
    "ExpBatchTR17Split": FormulaBlock("ExpBatchTR17Split", "ExpBatchTR17Split(M)", "3", "M*26", "M*(17 + (9+3*32) + (5+4*48) + (3+2^3+1+9) + (4+2^4+1+5))", "sign + low-storage small-LTZ preprocessing communication", _exp_batchtr_formula, ("M",), "Selected exponent integer extraction primitive with low-storage carry tables."),
    "MixedLookup944": FormulaBlock("MixedLookup944", "MixedLookup944(M,k_in)", "3", "M*(9+4+4)+M", "M*(9+2^9+1+k_in)+2*M*(4+k_in*2^4)", "small-LTZ + dense-LUT preprocessing communication", _mixed_lookup_formula, ("M", "k_in"), "Direct dense-table materialization for the exponent mixed lookup."),
    "MixedLookup944SelectorB2A": FormulaBlock("MixedLookup944SelectorB2A", "MixedLookup944SelectorB2A(M,k_in)", "2", "M*(10+2*(4+16))", "M*(9+2^9+1+k_in)+2*M*(4+2^4+2^4*(1+k_in))", "small-LTZ + selector-LUT preprocessing communication", _mixed_lookup_selector_b2a_formula, ("M", "k_in"), "Selected selector-B2A materialization for the exponent mixed lookup."),
    "FixedPrivateLinear": FormulaBlock("FixedPrivateLinear", "FixedPrivateLinear(L,R,O,k_in,mode,linear_mode,ell,digit_bits)", "secret/shared or owner raw + trunc", "composed", "composed", "owner-only preproc comm", _fixed_private_linear_formula, ("L", "R", "O", "k_in", "mode", "linear_mode", "ell", "digit_bits"), "Private fixed-weight linear layer in either strict secret-shared or owner mode."),
    "SharedMatMulWithTrunc": FormulaBlock("SharedMatMulWithTrunc", "SharedMatMulWithTrunc(L,R,O,k_in,mode,ell,digit_bits,use_b2a)", "matmul + trunc", "composed", "composed", "truncation helper communication", _shared_matmul_with_trunc_formula, ("L", "R", "O", "k_in", "mode", "ell", "digit_bits", "use_b2a"), "Shared matmul followed by mode-aware truncation."),
    "GeLU": FormulaBlock("GeLU", "GeLU(M,k_in,mode,compare_bits,compare_digit_bits)", "selected GeLU", "composed", "composed", "truncation + interval preprocessing communication", _gelu_alias_formula, ("M", "k_in", "mode", "compare_bits", "compare_digit_bits"), "Paper-facing selected GeLU instantiation."),
    "GeLUSelected": FormulaBlock("GeLUSelected", "GeLUSelected(M,k_in,mode,compare_bits,compare_digit_bits)", "mode trunc + interval selection + selected affine evaluation", "composed", "composed", "truncation + interval preprocessing communication", _gelu_selected_formula, ("M", "k_in", "mode", "compare_bits", "compare_digit_bits"), "Selected quantized centered GeLU family."),
    "LayerNorm": FormulaBlock("LayerNorm", "LayerNorm(M,k_in,mode,final_mode,compare_bits,compare_digit_bits,private_gamma)", "selected structured LayerNorm", "composed", "composed", "truncation + interval preprocessing communication", _layernorm_alias_formula, ("M", "k_in", "mode", "final_mode", "compare_bits", "compare_digit_bits", "private_gamma"), "Paper-facing selected LayerNorm instantiation."),
    "LayerNormSelected": FormulaBlock("LayerNormSelected", "LayerNormSelected(M,k_in,mode,final_mode,compare_bits,compare_digit_bits,private_gamma)", "selected folded structured point", "composed", "composed", "truncation + interval preprocessing communication", _layernorm_selected_formula, ("M", "k_in", "mode", "final_mode", "compare_bits", "compare_digit_bits", "private_gamma"), "Selected folded structured LayerNorm point."),
    "RMSNorm": FormulaBlock("RMSNorm", "RMSNorm(M,k_in,mode,final_mode,compare_bits,compare_digit_bits)", "selected structured RMSNorm", "composed", "composed", "truncation + interval preprocessing communication", _rmsnorm_alias_formula, ("M", "k_in", "mode", "final_mode", "compare_bits", "compare_digit_bits"), "Paper-facing selected RMSNorm instantiation."),
    "RMSNormSelected": FormulaBlock("RMSNormSelected", "RMSNormSelected(M,k_in,mode,final_mode,compare_bits,compare_digit_bits)", "selected folded structured point without centering", "composed", "composed", "truncation + interval preprocessing communication", _rmsnorm_selected_formula, ("M", "k_in", "mode", "final_mode", "compare_bits", "compare_digit_bits"), "Selected folded structured RMSNorm point."),
    "RadixSoftmax": FormulaBlock("RadixSoftmax", "RadixSoftmax(seq_len,k_in,mode)", "selected radix softmax", "composed", "composed", "specialized preprocessing communication", _softmax_alias_formula, ("seq_len", "k_in", "mode"), "Paper-facing selected secure RadixSoftmax instantiation."),
    "RadixSoftmaxBaseline": FormulaBlock("RadixSoftmaxBaseline", "RadixSoftmaxBaseline(seq_len,k_in,mode)", "selected radix softmax", "composed", "composed", "specialized preprocessing communication", _softmax_baseline_formula, ("seq_len", "k_in", "mode"), "Selected secure radix softmax."),
}


@dataclass(frozen=True)
class PlaygroundBlock:
    key: str
    params: tuple[str, ...]
    defaults: tuple[str | int, ...]
    formula_builder: callable
    section4_map: str
    notes: str


def _strip_eq(expr: str) -> str:
    return str(expr).lstrip("=")


def _wrap_direct_dispatch(
    selector: str,
    true_formula: str,
    false_formula: str,
) -> str:
    return f'=IF({selector},{_strip_eq(true_formula)},{_strip_eq(false_formula)})'


def _direct_mode_trunc_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    local = _local_trunc_formula({"M": r["M"], "k_in": r["k_in"]})
    prob = _prob_trunc_formula({"M": r["M"], "k_in": r["k_in"]})
    digit_bits = _exact_trunc_digit_bits_inline(r["ell"], r["digit_bits"])
    low = _direct_trunc_exact_low_formula(
        {"M": r["M"], "k_in": r["k_in"], "ell": r["ell"], "digit_bits": digit_bits}
    )
    out = []
    for idx in range(4):
        out.append(
            f'=IF({r["mode"]}="local",{_strip_eq(local[idx])},'
            f'IF({r["mode"]}="probabilistic",{_strip_eq(prob[idx])},{_strip_eq(low[idx])}))'
        )
    return tuple(out)  # type: ignore[return-value]


def _direct_ltrand_low_playground_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    low = _ltrand_low_formula(r)
    comm = _direct_ltrand_local_comm_formula(
        {
            "M": r["M"],
            "ell": r["ell"],
            "digit_bits": r["digit_bits"],
            "m_out": r["m_out"],
            "include_small": "1",
            "use_b2a": "1",
        }
    )
    return low[0], low[1], low[2], comm[3]


def _direct_ltrand_direct_playground_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    direct = _ltrand_direct_formula(r)
    comm = _direct_ltrand_local_comm_formula(
        {
            "M": r["M"],
            "ell": r["ell"],
            "digit_bits": r["digit_bits"],
            "m_out": r["m_out"],
            "include_small": "1",
            "use_b2a": "0",
        }
    )
    return direct[0], direct[1], direct[2], comm[3]


def _direct_lt_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return _direct_shared_outer_interval_formula(
        {
            "T": r["M"],
            "threshold_count": "1",
            "compare_bits": r["k_in"],
            "digit_bits": r["digit_bits"],
            "k_out": r["k_out"],
        }
    )


def _direct_select_interval_tiny_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    base = _tiny_interval_table_formula(r)
    comm = _direct_dense_lut_local_comm_formula(
        {
            "M": r["M"],
            "input_bits": r["input_bits"],
            "k_out": r["k_out"],
            "payload_numel": r["payload_numel"],
        }
    )
    return base[0], base[1], base[2], comm[3]


def _direct_point_select_tiny_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    base = _point_select_tiny_formula(r)
    comm = _direct_dense_lut_local_comm_formula(
        {
            "M": r["M"],
            "input_bits": r["input_bits"],
            "k_out": r["k_out"],
            "payload_numel": r["payload_numel"],
        }
    )
    return base[0], base[1], base[2], comm[3]


def _direct_point_select_tiny_bits_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    base = _point_select_tiny_bits_formula(r)
    comm = _direct_dense_lut_local_comm_formula(
        {
            "M": r["M"],
            "input_bits": r["input_bits"],
            "k_out": "1",
            "payload_numel": r["payload_numel"],
        }
    )
    return base[0], base[1], base[2], comm[3]


def _direct_threshold_lut8_playground_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return _direct_point_select_tiny_bits_formula(
        {"M": r["M"], "input_bits": "8", "payload_numel": "4", "k_out": r["count_bits"]}
    )


def _direct_softmax_refine_threshold_playground_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    return _direct_point_select_tiny_bits_formula(
        {
            "M": r["M"],
            "input_bits": r["compare_bits"],
            "payload_numel": r["bucket_count"],
            "k_out": r["count_bits"],
        }
    )


def _direct_gelu_selected_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    trunc = _direct_mode_trunc_formula(
        {
            "M": r["M"],
            "k_in": r["k_in"],
            "ell": str(SELECTED_GELU_TRUNC_BITS),
            "digit_bits": str(SELECTED_GELU_TRUNC_DIGIT_BITS),
            "mode": r["mode"],
            "use_b2a": "0",
        }
    )
    interval = _direct_shared_outer_interval_formula(
        {
            "T": r["M"],
            "threshold_count": str(SELECTED_GELU_THRESHOLD_COUNT),
            "compare_bits": r["compare_bits"],
            "digit_bits": r["compare_digit_bits"],
            "k_out": r["k_in"],
        }
    )
    mixed = (
        _mul_formula({"M": r["M"], "k_in": r["k_in"]})
        if SELECTED_GELU_POLY_DEGREE <= 1
        else _mul_mixed_formula({"M": r["M"], "k_in": r["k_in"], "pairs": "1", "triples": "1"})
    )
    return tuple(_sum_formula_parts(trunc[idx], interval[idx], mixed[idx]) for idx in range(4))  # type: ignore[return-value]


def _direct_layernorm_selected_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    mean_trunc = _direct_mode_trunc_formula(
        {
            "M": r["M"],
            "k_in": r["k_in"],
            "ell": str(SELECTED_LAYERNORM_MEAN_INV_FRAC_BITS),
            "digit_bits": str(SELECTED_LAYERNORM_MEAN_TRUNC_DIGIT_BITS),
            "mode": r["mode"],
            "use_b2a": "0",
        }
    )
    dot_square = _dot_square_formula(
        {"M": r["M"], "vec_len": str(SELECTED_LAYERNORM_HIDDEN_DIM), "k_in": r["k_in"]}
    )
    rsqrt_trunc = _direct_mode_trunc_formula(
        {
            "M": r["M"],
            "k_in": r["k_in"],
            "ell": str(SELECTED_LAYERNORM_TRUNC_BITS),
            "digit_bits": str(SELECTED_LAYERNORM_TRUNC_DIGIT_BITS),
            "mode": r["mode"],
            "use_b2a": "0",
        }
    )
    exp_interval = _direct_shared_outer_interval_formula(
        {
            "T": r["M"],
            "threshold_count": str(SELECTED_LAYERNORM_STRUCTURED_EXP_THRESHOLD_COUNT),
            "compare_bits": str(SELECTED_LAYERNORM_STRUCTURED_EXP_COMPARE_RING_BITS),
            "digit_bits": str(SELECTED_LAYERNORM_STRUCTURED_EXP_COMPARE_DIGIT_BITS),
            "k_out": r["k_in"],
        }
    )
    norm_mul = _mul_formula({"M": r["M"], "k_in": r["k_in"]})
    structured_norm_mode = f'IF({r["mode"]}="local","probabilistic",{r["mode"]})'
    norm_trunc = _direct_mode_trunc_formula(
        {
            "M": r["M"],
            "k_in": r["k_in"],
            "ell": str(SELECTED_LAYERNORM_STRUCTURED_NORM_TRUNC_BITS),
            "digit_bits": str(SELECTED_LAYERNORM_STRUCTURED_NORM_TRUNC_DIGIT_BITS),
            "mode": structured_norm_mode,
            "use_b2a": "0",
        }
    )
    norm_interval = _direct_shared_outer_interval_formula(
        {
            "T": r["M"],
            "threshold_count": str(SELECTED_LAYERNORM_STRUCTURED_NORM_THRESHOLD_COUNT),
            "compare_bits": str(SELECTED_LAYERNORM_STRUCTURED_NORM_COMPARE_RING_BITS),
            "digit_bits": str(SELECTED_LAYERNORM_STRUCTURED_NORM_COMPARE_DIGIT_BITS),
            "k_out": r["k_in"],
        }
    )
    coeff_select = _mul_formula({"M": f'{r["M"]}*{SELECTED_LAYERNORM_STRUCTURED_NORM_REGION_COUNT}', "k_in": r["k_in"]})
    vec_scalar = _vec_scalar_formula(
        {"M": r["M"], "vec_len": str(SELECTED_LAYERNORM_HIDDEN_DIM), "k_in": r["k_in"]}
    )
    vector_term = vec_scalar
    final_trunc = _direct_mode_trunc_formula(
        {
            "M": f'{r["M"]}*{SELECTED_LAYERNORM_HIDDEN_DIM}',
            "k_in": r["k_in"],
            "ell": str(FRAC_BITS),
            "digit_bits": str(SELECTED_LAYERNORM_FINAL_TRUNC_DIGIT_BITS),
            "mode": r["final_mode"],
            "use_b2a": "0",
        }
    )
    return tuple(
        _sum_formula_parts(
            mean_trunc[idx],
            dot_square[idx],
            rsqrt_trunc[idx],
            exp_interval[idx],
            norm_mul[idx],
            norm_trunc[idx],
            norm_interval[idx],
            coeff_select[idx],
            vector_term[idx],
            final_trunc[idx],
        )
        for idx in range(4)
    )  # type: ignore[return-value]


def _direct_softmax_selected_formula(r: dict[str, str]) -> tuple[str, str, str, str]:
    seq = r["seq_len"]
    k = r["k_in"]
    mode = r["mode"]
    tensor = f"{HEADS}*{seq}*({seq}+1)/2"
    rows = f"{HEADS}*{seq}"
    count_bits = f"MAX(2,ROUNDUP(LOG(MAX(2,{seq}+1),2),0)+1)"
    bucket_thresholds = f"MAX(1,ROUNDUP(LOG(MAX(1,{seq}*2^18),2),0)-1)"
    denom_bits = f"MAX(2,INT(LOG(MAX(1,{seq}*2^18),2))+2)"
    alpha_frac = f"MAX(0,3*({bucket_thresholds}+1)-18)"
    final_shift = f"18+12+({alpha_frac})-12"

    parts = [
        _direct_mode_trunc_formula(
            {"M": tensor, "k_in": "20", "ell": "12", "digit_bits": str(REFINE_TR_DIGIT_BITS), "mode": mode, "use_b2a": "0"}
        ),
        _direct_shared_outer_interval_formula(
            {
                "T": tensor,
                "threshold_count": str(MODEL_SOFTMAX_BUCKET_COUNT),
                "compare_bits": "8",
                "digit_bits": str(THRESHOLD_SMALL_LTZ_DIGIT_BITS),
                "k_out": count_bits,
            }
        ),
        _softmax_refine_bucket_formula(
            {"row_count": rows, "bucket_count": str(MODEL_SOFTMAX_BUCKET_COUNT), "count_bits": count_bits, "k_in": k}
        ),
        _direct_exp_batchtr_formula({"M": tensor}),
        _exp_tau_selector_compare_batched_formula({"M": tensor, "k_in": k}),
        _mul_formula({"M": tensor, "k_in": k}),
        _direct_mode_trunc_formula(
            {
                "M": tensor,
                "k_in": k,
                "ell": "18",
                "digit_bits": str(EXP_BRANCH_DIGIT_BITS),
                "mode": mode,
                "use_b2a": "1",
            }
        ),
        _mul_formula({"M": tensor, "k_in": k}),
        _direct_shared_outer_interval_formula(
            {
                "T": rows,
                "threshold_count": bucket_thresholds,
                "compare_bits": denom_bits,
                "digit_bits": str(DENOM_BUCKET_DIGIT_BITS),
                "k_out": k,
            }
        ),
        _mul_formula({"M": rows, "k_in": k}),
        _direct_mode_trunc_formula(
            {
                "M": rows,
                "k_in": k,
                "ell": alpha_frac,
                "digit_bits": str(DENOM_MANTISSA_TR_DIGIT_BITS),
                "mode": mode,
                "use_b2a": "1",
            }
        ),
        _direct_mode_trunc_formula(
            {
                "M": rows,
                "k_in": k,
                "ell": "18",
                "digit_bits": str(DENOM_MANTISSA_TR_DIGIT_BITS),
                "mode": mode,
                "use_b2a": "1",
            }
        ),
        _mul3_formula({"M": tensor, "k_in": k}),
        _direct_mode_trunc_formula(
            {
                "M": tensor,
                "k_in": k,
                "ell": final_shift,
                "digit_bits": str(FINAL_TRUNC_DIGIT_BITS),
                "mode": mode,
                "use_b2a": "1",
            }
        ),
    ]
    return tuple(_sum_formula_parts(*(part[idx] for part in parts)) for idx in range(4))  # type: ignore[return-value]


def _playground_rows() -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    rows.append(section_title_row("Protocol Formula Playground"))
    rows.append(
        [
            s(
                "Editable, Google-Sheets-friendly formulas. Change the Value cells; the four metric columns use direct formulas only, with no custom workbook functions or Excel LAMBDA names."
            )
        ]
    )
    rows.append([s("Blank parameters are unused for that row. `payload_numel` is the number of payload coordinates returned by one lookup.")])
    rows.append(blank_row(23))
    rows.append(
        [
            s("Function"),
            s("Section 4 map"),
            s("Param 1"),
            s("Value 1"),
            s("Param 2"),
            s("Value 2"),
            s("Param 3"),
            s("Value 3"),
            s("Param 4"),
            s("Value 4"),
            s("Param 5"),
            s("Value 5"),
            s("Param 6"),
            s("Value 6"),
            s("Param 7"),
            s("Value 7"),
            s("Param 8"),
            s("Value 8"),
            s("Rounds"),
            s("Online bits"),
            s("Preproc storage bits"),
            s("Preproc comm bits"),
            s("Notes"),
        ]
    )
    blocks = [
        PlaygroundBlock("LTRandDirect", ("M", "k_in", "ell", "digit_bits", "m_out"), (64, 52, 15, 5, 52), _direct_ltrand_direct_playground_formula, "LTRand + PrepSubsetProds helper tables", "Direct masked-opening form with full-width ModLTZ helper generation communication."),
        PlaygroundBlock("LTRandLow", ("M", "k_in", "ell", "digit_bits", "m_out"), (64, 52, 15, 5, 52), _direct_ltrand_low_playground_formula, "LTRand + PrepSubsetProds helper tables", "Low-storage masked-opening form with one-bit ModLTZ helper generation communication and B2A."),
        PlaygroundBlock("TRReducedExact", ("M", "k_in", "ell", "digit_bits", "k_out"), (64, 20, 12, 4, 8), _direct_tr_reduced_exact_formula, "TR from LTRand", "Exact reduced-ring truncation."),
        PlaygroundBlock("ModeTrunc", ("M", "k_in", "ell", "digit_bits", "mode", "use_b2a"), (64, 56, 12, 4, "local", 0), _direct_mode_trunc_formula, "Trunc from LTRand, or local/probabilistic arithmetic mode", "Set mode to exact, probabilistic, or local; use_b2a is 0/1."),
        PlaygroundBlock("LT", ("M", "k_in", "digit_bits", "k_out"), (64, 16, 4, 56), _direct_lt_formula, "LT via one masked opening reused across threshold tests", "One public-threshold less-than."),
        PlaygroundBlock("SelectIntervalOuter", ("T", "threshold_count", "compare_bits", "digit_bits", "k_out"), (64, 7, 13, 6, 56), _direct_shared_outer_interval_formula, "IntervalSelect with one masked opening + ModLTZ/LT + B2A", "Interval selection with one masked opening reused across thresholds."),
        PlaygroundBlock("SelectIntervalTiny", ("M", "input_bits", "k_out", "payload_numel"), (64, 8, 56, 4), _direct_select_interval_tiny_formula, "Small-domain point-selected table", "Small-domain interval-map wrapper."),
        PlaygroundBlock("PointSelectTiny", ("M", "input_bits", "k_out", "payload_numel"), (64, 4, 56, 1), _direct_point_select_tiny_formula, "PrepPoint/EvalPoint + arithmetic table", "Table entries live directly in the output ring."),
        PlaygroundBlock("PointSelectTinyBits", ("M", "input_bits", "payload_numel", "k_out"), (64, 8, 4, 9), _direct_point_select_tiny_bits_formula, "PrepPoint/EvalPoint + Z_2 table + B2A", "Bit-output specialization; k_out is the B2A output ring width."),
        PlaygroundBlock("SmallLTZLow", ("M", "compare_bits", "k_out"), (64, 8, 9), _small_ltz_low_formula, "ModLTZ tiny helper from PrepSubsetProds", "Low-storage online small-LTZ helper."),
        PlaygroundBlock("SmallLTZLocalComm", ("M", "compare_bits", "table_bits"), (64, 8, 1), _direct_small_ltz_local_comm_formula, "PrepSubsetProds", "Preprocessing communication to generate a small-LTZ table."),
        PlaygroundBlock("SignLocalComm", ("M", "digit_bits", "compare_bits"), (64, 4, 4), _direct_sign_local_comm_formula, "PrepSubsetProds", "Preprocessing communication to generate Sign tables."),
        PlaygroundBlock("DenseLUTLocalComm", ("M", "input_bits", "k_out", "payload_numel"), (64, 8, 1, 4), _direct_dense_lut_local_comm_formula, "PrepPoint/EvalPoint table preprocessing", "Preprocessing communication for small dense point tables."),
        PlaygroundBlock("DenseLUTSelectorB2A", ("M", "input_bits", "k_out"), (64, 4, 56), _direct_dense_lut_selector_b2a_formula, "PrepPoint/EvalPoint + B2A selector", "Small dense LUT via selector-bit conversion."),
        PlaygroundBlock("Mul", ("M", "k_in"), (64, 56), _mul_formula, "Standard Beaver multiplication", "Generic arithmetic multiplication."),
        PlaygroundBlock("Mul3", ("M", "k_in"), (64, 56), _mul3_formula, "Standard Beaver triple-style arithmetic", "Three-input multiplication."),
        PlaygroundBlock("MulMixed", ("M", "k_in", "pairs", "triples"), (64, 56, 1, 1), _mul_mixed_formula, "Standard Beaver arithmetic", "One fused arithmetic round with pair and triple products."),
        PlaygroundBlock("MatMulSecret", ("L", "R", "O", "k_in"), (49152, 49152, 49152, 56), _matmul_secret_formula, "Matrix Beaver multiplication", "Secret-shared matrix multiplication."),
        PlaygroundBlock("MatMulStaticRight", ("L", "R", "O", "k_in"), (49152, 589824, 49152, 56), _matmul_static_right_formula, "Matrix Beaver multiplication", "Strict fixed-weight linear with static right operand."),
        PlaygroundBlock("DotSquare", ("M", "vec_len", "k_in"), (128, 768, 56), _dot_square_formula, "Standard Beaver arithmetic", "Structured dot square."),
        PlaygroundBlock("VecScalarVec", ("M", "vec_len", "k_in"), (128, 768, 56), _vec_scalar_vec_formula, "Standard Beaver arithmetic", "Vector-scalar-vector multiply."),
        PlaygroundBlock("VecScalar", ("M", "vec_len", "k_in"), (128, 768, 56), _vec_scalar_formula, "Standard Beaver arithmetic", "Vector-scalar multiply."),
        PlaygroundBlock("ThresholdLUT8", ("M", "count_bits"), (196608, 9), _direct_threshold_lut8_playground_formula, "PointSelectTinyBits", "Legacy label for four 8-bit threshold-hit payload bits."),
        PlaygroundBlock("SoftmaxRefineThreshold", ("M", "bucket_count", "compare_bits", "count_bits"), (196608, 4, 8, 9), _direct_softmax_refine_threshold_playground_formula, "PointSelectTinyBits", "Softmax-specific point-selected threshold-hit batch."),
        PlaygroundBlock("SoftmaxRefineBucket", ("row_count", "bucket_count", "count_bits", "k_in"), (1536, 4, 9, 56), _softmax_refine_bucket_formula, "Small-domain ModLTZ/LT + B2A", "Indicator from threshold-hit count."),
        PlaygroundBlock("ExpBatchTR17Split", ("M",), (196608,), _direct_exp_batchtr_formula, "Sign + low-storage ModLTZ tables", "Exponent integer extraction."),
        PlaygroundBlock("MixedLookup944", ("M", "k_in"), (196608, 56), _direct_mixed_lookup_formula, "Small-domain ModLTZ/LT + two PointSelectTiny lookups", "Direct dense-table 9/4/4 exponent lookup."),
        PlaygroundBlock("MixedLookup944SelectorB2A", ("M", "k_in"), (196608, 56), _direct_mixed_lookup_selector_b2a_formula, "Small-domain ModLTZ/LT + two selector-B2A point lookups", "Selected selector-B2A exponent lookup."),
        PlaygroundBlock("ExpTauSelectorCompareBatched", ("M", "k_in"), (196608, 56), _exp_tau_selector_compare_batched_formula, "Shared-outer compare + two selector-B2A point lookups", "Selected exponent tau and high/low factor selection."),
        PlaygroundBlock("GeLUSelected", ("M", "k_in", "mode", "compare_bits", "compare_digit_bits"), (393216, 56, "local", 13, 6), _direct_gelu_selected_formula, "Trunc + IntervalSelect + Beaver arithmetic", "Selected GeLU composition; default matches one GPT2-128 GeLU compare-ring group."),
        PlaygroundBlock("LayerNormSelected", ("M", "k_in", "mode", "final_mode", "compare_bits", "compare_digit_bits", "private_gamma"), (128, 56, "local", "probabilistic", 37, 6, 1), _direct_layernorm_selected_formula, "Trunc + IntervalSelect + Beaver arithmetic", "Selected LayerNorm composition."),
        PlaygroundBlock("RadixSoftmaxBaseline", ("seq_len", "k_in", "mode"), (128, 56, "local"), _direct_softmax_selected_formula, "TR/Trunc + batched threshold compares + selector LUTs + Beaver arithmetic", "Selected radix-softmax composition."),
    ]
    for block in blocks:
        row_idx = len(rows) + 1
        cells: list[Cell] = [s(block.key), s(block.section4_map)]
        formula_refs: dict[str, str] = {}
        for param_idx in range(8):
            if param_idx < len(block.params):
                param = block.params[param_idx]
                value = block.defaults[param_idx]
                value_col = 4 + 2 * param_idx
                formula_refs[param] = cell_ref(row_idx, value_col)
                cells.append(s(param))
                cells.append(s(value) if isinstance(value, str) else n(value))
            else:
                cells.append(s(""))
                cells.append(s(""))
        formulas = block.formula_builder(formula_refs)
        cells.extend([f(0, formulas[0]), f(0, formulas[1]), f(0, formulas[2]), f(0, formulas[3]), s(block.notes)])
        rows.append(cells)
    return rows


def _library_sheet() -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    rows.append(section_title_row("Protocol Abstraction Library"))
    rows.append([s("This sheet is the concise paper-facing abstraction catalog. Alias rows and internal bookkeeping-only helper rows are intentionally collapsed here; the active workbook totals still come from the instantiated Protocol Breakdown sheets.")])
    rows.append(blank_row(8))
    rows.append([s("Helper"), s("Signature / Meaning"), s("Notes")])
    rows.append([s("DigitCount"), s("DigitCount(bits,digit_bits)"), s("Number of base-B digits in the low part.")])
    rows.append([s("DigitLast"), s("DigitLast(bits,digit_bits)"), s("Width of the last digit.")])
    rows.append([s("HelperBits"), s("HelperBits(bits,digit_bits)"), s("Compressed helper ring width c = ceil(bits/digit_bits)+1.")])
    rows.append([s("DigitSum"), s("DigitSum(bits,digit_bits)"), s("Sum of per-digit LUT domain sizes in the LTRand outer layer.")])
    rows.append([s("SubsetProdsOpenCount"), s("SubsetProdsOpenCount(bits)"), s("Subset-products opening count used by local preprocessing communication formulas.")])
    rows.append([s("PrepSubsetProdsMults"), s("PrepSubsetProdsMults(input_bits)"), s("Paper small-domain helper: secure multiplication count 2^a-a-1.")])
    rows.append([s("PrepSubsetProdsRounds"), s("PrepSubsetProdsRounds(input_bits)"), s("Paper small-domain helper: secure multiplication rounds ceil(log2 a).")])
    rows.append([s("PrepProdsToPointAdds"), s("PrepProdsToPointAdds(input_bits)"), s("Paper small-domain helper: local additions a*2^(a-1) for PrepProdsToPoint.")])
    rows.append(blank_row(8))
    rows.append([s("Function"), s("Signature"), s("Rounds formula"), s("Online formula"), s("Preproc storage formula"), s("Preproc comm formula"), s("Notes")])
    ordered = [
        "LTRand",
        "TR",
        "Trunc",
        "LT",
        "SelectIntervalOuter",
        "SelectIntervalTiny",
        "PointSelectTiny",
        "Mul",
        "Mul3",
        "MulMixed",
        "MatMulSecret",
        "MatMulStaticRight",
        "DotSquare",
        "VecScalarVec",
        "VecScalar",
        "ThresholdLUT8",
        "SoftmaxRefineThreshold",
        "SoftmaxRefineBucket",
        "ExpBatchTR17Split",
        "MixedLookup944",
        "MixedLookup944SelectorB2A",
        "ExpFactorSelectorB2A",
        "ExpTauSelectorCompareBatched",
        "FixedPrivateLinear",
        "SharedMatMulWithTrunc",
        "GeLU",
        "LayerNorm",
        "RMSNorm",
        "RadixSoftmax",
    ]
    for key in ordered:
        block = BLOCKS[key]
        rows.append([s(block.key), s(block.signature), s(block.rounds_text), s(block.online_text), s(block.storage_text), s(block.comm_text), s(block.notes)])
    return rows


def _selected_trunc_fn_and_formula(numel: str, ring_bits: str, trunc_bits: str, digit_bits: str, mode: str, use_b2a: str) -> tuple[str, tuple[str, str, str, str]]:
    if mode == "local":
        return "LocalTrunc", _local_trunc_formula({"M": numel, "k_in": ring_bits})
    if mode == "probabilistic":
        return "ProbTrunc", _prob_trunc_formula({"M": numel, "k_in": ring_bits})
    try:
        effective_digit_bits = str(exact_trunc_digit_bits(int(trunc_bits), int(digit_bits)))
    except ValueError:
        effective_digit_bits = _exact_trunc_digit_bits_inline(trunc_bits, digit_bits)
    return "TruncExactLow", _direct_trunc_exact_low_formula({"M": numel, "k_in": ring_bits, "ell": trunc_bits, "digit_bits": effective_digit_bits})


def _breakdown_fixed_private_linear_steps(
    point: str,
    component: str,
    count: int,
    *,
    left_numel: int,
    right_numel: int,
    out_numel: int,
    ring_bits: int,
    trunc_mode: str,
    linear_mode: str,
    trunc_bits: int = FRAC_BITS,
    charge_static_right_offline_comm: bool = False,
) -> list[BreakdownStep]:
    args = (str(left_numel), str(right_numel), str(out_numel), str(ring_bits), f'"{trunc_mode}"', f'"{linear_mode}"', str(trunc_bits), str(PUBLIC_LINEAR_TRUNC_DIGIT_BITS))
    trunc_fn, trunc_formulas = _selected_trunc_fn_and_formula(args[2], args[3], args[6], args[7], trunc_mode, "0")
    if linear_mode == "model_owner_preproc":
        raw = _mul_owner_formula({"L": args[0], "O": args[2], "k_in": args[3]})
    else:
        static = _matmul_static_right_formula({"L": args[0], "R": args[1], "O": args[2], "k_in": args[3]})
        raw = static if charge_static_right_offline_comm else (static[0], static[1], static[2], "=0")
    formulas = (
        _sum_formula_parts(raw[0], trunc_formulas[0]),
        _sum_formula_parts(raw[1], trunc_formulas[1]),
        _sum_formula_parts(raw[2], trunc_formulas[2]),
        _sum_formula_parts(raw[3], trunc_formulas[3]),
    )
    metrics = (
        bert_fixed_private_linear_eval(
            left_numel,
            right_numel,
            out_numel,
            ring_bits=ring_bits,
            trunc_mode=trunc_mode,
            linear_mode=linear_mode,
        )
        if charge_static_right_offline_comm and trunc_bits == FRAC_BITS
        else fixed_private_linear_eval(
            left_numel,
            right_numel,
            out_numel,
            ring_bits=ring_bits,
            trunc_mode=trunc_mode,
            linear_mode=linear_mode,
            trunc_bits=trunc_bits,
        )
    )
    return [BreakdownStep(point, component, count, "linear", "FixedPrivateLinear", args, formulas, metrics, f"Selected fixed-weight linear using {linear_mode}.")]


def _breakdown_shared_matmul_steps(point: str, component: str, count: int, *, left_numel: int, right_numel: int, out_numel: int, ring_bits: int, trunc_mode: str, trunc_bits: int, digit_bits: int, small_ltz_use_b2a: bool, notes: str) -> list[BreakdownStep]:
    args = (str(left_numel), str(right_numel), str(out_numel), str(ring_bits), f'"{trunc_mode}"', str(trunc_bits), str(digit_bits), "1" if small_ltz_use_b2a else "0")
    trunc_fn, trunc_formulas = _selected_trunc_fn_and_formula(args[2], args[3], args[5], args[6], trunc_mode, args[7])
    raw = _matmul_secret_formula({"L": args[0], "R": args[1], "O": args[2], "k_in": args[3]})
    formulas = (
        _sum_formula_parts(raw[0], trunc_formulas[0]),
        _sum_formula_parts(raw[1], trunc_formulas[1]),
        _sum_formula_parts(raw[2], trunc_formulas[2]),
        _sum_formula_parts(raw[3], trunc_formulas[3]),
    )
    return [BreakdownStep(point, component, count, "shared matmul + trunc", "SharedMatMulWithTrunc", args, formulas, shared_matmul_with_trunc_eval(left_numel, right_numel, out_numel, ring_bits=ring_bits, trunc_mode=trunc_mode, trunc_bits=trunc_bits, digit_bits=digit_bits, small_ltz_use_b2a=small_ltz_use_b2a), notes)]


def _breakdown_gelu_steps(
    point: str,
    component: str,
    count: int,
    *,
    scalar_count: int,
    ring_bits: int,
    trunc_mode: str,
    compare_bits: int,
    compare_digit_bits: int,
    threshold_count: int = SELECTED_GELU_THRESHOLD_COUNT,
    trunc_bits: int = SELECTED_GELU_TRUNC_BITS,
    trunc_digit_bits: int = SELECTED_GELU_TRUNC_DIGIT_BITS,
    poly_degree: int = SELECTED_GELU_POLY_DEGREE,
) -> list[BreakdownStep]:
    trunc_fn, trunc_formulas = _selected_trunc_fn_and_formula(str(scalar_count), str(ring_bits), str(trunc_bits), str(trunc_digit_bits), trunc_mode, "0")
    interval_formulas = _direct_shared_outer_interval_formula({"T": str(scalar_count), "threshold_count": str(threshold_count), "compare_bits": str(compare_bits), "digit_bits": str(compare_digit_bits), "k_out": str(ring_bits)})
    interval_metrics = shared_outer_stacked_lt_batched_eval(scalar_numel=scalar_count, threshold_count=threshold_count, compare_ring_bits=compare_bits, compare_digit_bits=compare_digit_bits, output_ring_bits=ring_bits)
    if poly_degree <= 1:
        mixed_formulas = _mul_formula({"M": str(scalar_count), "k_in": str(ring_bits)})
        mixed_metrics = Metrics(1, 2 * scalar_count * ring_bits, 3 * scalar_count * ring_bits, 0)
        mixed_step = "affine evaluation"
        mixed_fn = "Mul"
        mixed_params = (str(scalar_count), str(ring_bits))
        mixed_notes = "Centered affine evaluation in one Beaver round."
    else:
        mixed_formulas = _mul_mixed_formula({"M": str(scalar_count), "k_in": str(ring_bits), "pairs": "1", "triples": "1"})
        mixed_metrics = Metrics(1, 5 * scalar_count * ring_bits, 10 * scalar_count * ring_bits, 0)
        mixed_step = "degree-2 centered polynomial evaluation"
        mixed_fn = "MulMixed"
        mixed_params = (str(scalar_count), str(ring_bits), "1", "1")
        mixed_notes = "Degree-2 centered polynomial evaluation in one fused mixed Beaver round."
    return [
        BreakdownStep(point, component, count, "center input truncation", trunc_fn, (str(scalar_count), str(ring_bits), str(trunc_bits), str(trunc_digit_bits), f'"{trunc_mode}"', "0"), trunc_formulas, mode_aware_trunc_eval(scalar_count, ring_bits, trunc_bits, trunc_digit_bits, trunc_mode, small_ltz_use_b2a=False), "Q12-to-Q6 truncation for the selected affine GeLU."),
        BreakdownStep(point, component, count, "interval select", "SelectIntervalOuter", (str(scalar_count), str(threshold_count), str(compare_bits), str(compare_digit_bits), str(ring_bits)), interval_formulas, interval_metrics, "Selected GeLU interval selection with one masked opening reused across thresholds."),
        BreakdownStep(point, component, count, mixed_step, mixed_fn, mixed_params, mixed_formulas, mixed_metrics, mixed_notes),
    ]


def _breakdown_layernorm_steps(point: str, component: str, count: int, *, vector_count: int, ring_bits: int, trunc_mode: str, final_trunc_mode: str, layernorm_config: dict[str, object], defer_final_trunc: bool = False) -> list[BreakdownStep]:
    from real_mpc_code.layernorm_structured import layernorm_structured_metadata

    hidden_dim = int(layernorm_config["hidden_dim"])
    metadata = layernorm_structured_metadata(layernorm_config)
    structured_norm_trunc_mode = "probabilistic" if str(trunc_mode) == "local" else str(trunc_mode)
    rows = [
        BreakdownStep(point, component, count, "mean truncation", *_layernorm_trunc_step_args(vector_count, ring_bits, int(layernorm_config["mean_inv_frac_bits"]), int(layernorm_config["mean_trunc_digit_bits"]), trunc_mode, "0"), notes="Mean reciprocal rescale truncation."),
        BreakdownStep(point, component, count, "dot square", "DotSquare", (str(vector_count), str(hidden_dim), str(ring_bits)), _dot_square_formula({"M": str(vector_count), "vec_len": str(hidden_dim), "k_in": str(ring_bits)}), batched_dot_square_eval(vector_count, hidden_dim, ring_bits), "Folded dot-square."),
        BreakdownStep(point, component, count, "rsqrt truncation", *_layernorm_trunc_step_args(vector_count, ring_bits, int(layernorm_config["trunc_bits"]), int(layernorm_config["trunc_digit_bits"]), trunc_mode, "0"), notes="Folded input truncation before reciprocal-square-root selection."),
        BreakdownStep(point, component, count, "power-of-two interval select", "SelectIntervalOuter", (str(vector_count), str(len(metadata.exponent_thresholds)), str(metadata.exponent_compare_ring_bits), str(metadata.exponent_compare_digit_bits), str(ring_bits)), _direct_shared_outer_interval_formula({"T": str(vector_count), "threshold_count": str(len(metadata.exponent_thresholds)), "compare_bits": str(metadata.exponent_compare_ring_bits), "digit_bits": str(metadata.exponent_compare_digit_bits), "k_out": str(ring_bits)}), shared_outer_stacked_lt_batched_eval(scalar_numel=vector_count, threshold_count=len(metadata.exponent_thresholds), compare_ring_bits=int(metadata.exponent_compare_ring_bits), compare_digit_bits=int(metadata.exponent_compare_digit_bits), output_ring_bits=ring_bits), "Select the power-of-two interval used to normalize the reciprocal-square-root input."),
        BreakdownStep(point, component, count, "normalize folded value multiply", "Mul", (str(vector_count), str(ring_bits)), _mul_formula({"M": str(vector_count), "k_in": str(ring_bits)}), Metrics(1, vector_count * 2 * ring_bits, vector_count * 3 * ring_bits, 0), "Multiply by the selected power-of-two scale before truncating."),
        BreakdownStep(point, component, count, "normalize folded value truncation", *_layernorm_trunc_step_args(vector_count, ring_bits, int(metadata.exponent_scale_frac_bits), int(metadata.normalize_trunc_digit_bits), structured_norm_trunc_mode, "0"), notes=f"Under local mode this uses probabilistic truncation to preserve the secret-sharing distribution."),
        BreakdownStep(point, component, count, "normalized interval select", "SelectIntervalOuter", (str(vector_count), str(len(metadata.norm_thresholds)), str(metadata.norm_compare_ring_bits), str(metadata.norm_compare_digit_bits), str(ring_bits)), _direct_shared_outer_interval_formula({"T": str(vector_count), "threshold_count": str(len(metadata.norm_thresholds)), "compare_bits": str(metadata.norm_compare_ring_bits), "digit_bits": str(metadata.norm_compare_digit_bits), "k_out": str(ring_bits)}), shared_outer_stacked_lt_batched_eval(scalar_numel=vector_count, threshold_count=len(metadata.norm_thresholds), compare_ring_bits=int(metadata.norm_compare_ring_bits), compare_digit_bits=int(metadata.norm_compare_digit_bits), output_ring_bits=ring_bits), "Select the normalized interval after the power-of-two rescaling."),
        BreakdownStep(point, component, count, "coefficient mask multiply", "Mul", (str(vector_count * int(metadata.norm_region_count)), str(ring_bits)), _mul_formula({"M": str(vector_count * int(metadata.norm_region_count)), "k_in": str(ring_bits)}), Metrics(1, vector_count * int(metadata.norm_region_count) * 2 * ring_bits, vector_count * int(metadata.norm_region_count) * 3 * ring_bits, 0), "Securely combine the exponent-selected coefficient row with the normalized-region mask."),
    ]
    rows.append(BreakdownStep(point, component, count, "final vector-scalar", "VecScalar", (str(vector_count), str(hidden_dim), str(ring_bits)), _vec_scalar_formula({"M": str(vector_count), "vec_len": str(hidden_dim), "k_in": str(ring_bits)}), batched_mul_vector_scalar_eval(vector_count, hidden_dim, ring_bits), "Apply the selected reciprocal-square-root value to the normalized vector."))
    if not defer_final_trunc:
        rows.append(BreakdownStep(point, component, count, "final truncation", *_layernorm_trunc_step_args(vector_count * hidden_dim, ring_bits, FRAC_BITS, int(layernorm_config["final_trunc_digit_bits"]), final_trunc_mode, "0"), notes=f"Final truncation under effective mode {final_trunc_mode}."))
    return rows


def _layernorm_trunc_step_args(numel: int, ring_bits: int, trunc_bits: int, digit_bits: int, mode: str, use_b2a: str, *, notes: str = "") -> tuple[str, tuple[str, ...], tuple[str, str, str, str], Metrics]:
    fn, formulas = _selected_trunc_fn_and_formula(str(numel), str(ring_bits), str(trunc_bits), str(digit_bits), mode, use_b2a)
    metrics = mode_aware_trunc_eval(numel, ring_bits, trunc_bits, digit_bits, mode, small_ltz_use_b2a=(use_b2a == "1"))
    return fn, (str(numel), str(ring_bits), str(trunc_bits), str(digit_bits), f'"{mode}"', use_b2a), formulas, metrics


def _breakdown_softmax_steps(
    point: str,
    component: str,
    count: int,
    *,
    seq_len: int,
    ring_bits: int,
    trunc_mode: str,
    refine_trunc_impl: str,
    heads: int = HEADS,
    causal: bool = True,
) -> list[BreakdownStep]:
    heads = int(heads)
    tensor_numel = causal_attention_entry_count(seq_len, heads=heads) if bool(causal) else heads * seq_len * seq_len
    row_count = heads * seq_len
    count_bits = _softmax_count_ring_bits(seq_len)
    bucket_thresholds = _softmax_bucket_threshold_count(seq_len)
    denom_bits = max(2, int((seq_len * (1 << 18)).bit_length()) + 1)
    alpha_frac_bits = _softmax_bucket_alpha_frac_bits(seq_len)
    final_shift = 18 + alpha_frac_bits
    rows: list[BreakdownStep] = []
    if refine_trunc_impl == "legacy_exact":
        rows.append(BreakdownStep(point, component, count, "refine surrogate truncation", "TRReducedExact", (str(tensor_numel), "20", "12", str(REFINE_TR_DIGIT_BITS), "8"), _direct_tr_reduced_exact_formula({"M": str(tensor_numel), "k_in": "20", "ell": "12", "digit_bits": str(REFINE_TR_DIGIT_BITS), "k_out": "8"}), exact_reduced_trunc_eval(tensor_numel, 20, 12, REFINE_TR_DIGIT_BITS, 8), "Reduced exact refine truncation to q8."))  # noqa: E501
    else:
        trunc_fn, trunc_formulas = _selected_trunc_fn_and_formula(str(tensor_numel), "20", "12", str(REFINE_TR_DIGIT_BITS), trunc_mode, "0")
        rows.append(BreakdownStep(point, component, count, "refine surrogate truncation", trunc_fn, (str(tensor_numel), "20", "12", str(REFINE_TR_DIGIT_BITS), f'"{trunc_mode}"', "0"), trunc_formulas, mode_aware_trunc_eval(tensor_numel, 20, 12, REFINE_TR_DIGIT_BITS, trunc_mode, small_ltz_use_b2a=False), "Mode-aware refine truncation."))  # noqa: E501
    rows.extend(
        [
            BreakdownStep(point, component, count, "refine threshold compare", "SelectIntervalOuter", (str(tensor_numel), str(MODEL_SOFTMAX_BUCKET_COUNT), "8", str(THRESHOLD_SMALL_LTZ_DIGIT_BITS), str(count_bits)), _direct_shared_outer_interval_formula({"T": str(tensor_numel), "threshold_count": str(MODEL_SOFTMAX_BUCKET_COUNT), "compare_bits": "8", "digit_bits": str(THRESHOLD_SMALL_LTZ_DIGIT_BITS), "k_out": str(count_bits)}), shared_outer_stacked_lt_batched_eval(scalar_numel=tensor_numel, threshold_count=MODEL_SOFTMAX_BUCKET_COUNT, compare_ring_bits=8, compare_digit_bits=THRESHOLD_SMALL_LTZ_DIGIT_BITS, output_ring_bits=count_bits), "Shared-outer threshold indicators after reducing to eight signed bits."),  # noqa: E501
            BreakdownStep(point, component, count, "refine bucket select", "SoftmaxRefineBucket", (str(row_count), str(MODEL_SOFTMAX_BUCKET_COUNT), str(count_bits), str(ring_bits)), _softmax_refine_bucket_formula({"row_count": str(row_count), "bucket_count": str(MODEL_SOFTMAX_BUCKET_COUNT), "count_bits": str(count_bits), "k_in": str(ring_bits)}), Metrics(3, row_count * MODEL_SOFTMAX_BUCKET_COUNT * (count_bits + 1), row_count * MODEL_SOFTMAX_BUCKET_COUNT * (count_bits + (1 << count_bits) + 1 + ring_bits) + small_ltz_preproc_scratch_eval(shape_numel=row_count * MODEL_SOFTMAX_BUCKET_COUNT, compare_ring_bits=count_bits, table_ring_bits=1), small_ltz_preproc_comm_eval(shape_numel=row_count * MODEL_SOFTMAX_BUCKET_COUNT, compare_ring_bits=count_bits, table_ring_bits=1)), "Refine bucket selection."),  # noqa: E501
            BreakdownStep(point, component, count, "exponent integer extraction", "ExpBatchTR17Split", (str(tensor_numel),), _direct_exp_batchtr_formula({"M": str(tensor_numel)}), _softmax_exp_batchtr_metrics(tensor_numel), "Exponent integer extraction with low-storage carry tables."),  # noqa: E501
            BreakdownStep(point, component, count, "exp tau and factor lookup", "ExpTauSelectorCompareBatched", (str(tensor_numel), str(ring_bits)), _exp_tau_selector_compare_batched_formula({"M": str(tensor_numel), "k_in": str(ring_bits)}), _softmax_exp_tau_selector_metrics(tensor_numel, ring_bits), "Batched tau comparison plus high/low selector-B2A factor lookups."),  # noqa: E501
            BreakdownStep(point, component, count, "exp factor multiply", "Mul", (str(tensor_numel), str(ring_bits)), _mul_formula({"M": str(tensor_numel), "k_in": str(ring_bits)}), Metrics(1, 2 * tensor_numel * ring_bits, 3 * tensor_numel * ring_bits, 0), "Exponent factor multiply."),
            BreakdownStep(point, component, count, "exp branch truncation", *_softmax_trunc_step_args(tensor_numel, ring_bits, 18, EXP_BRANCH_DIGIT_BITS, trunc_mode, "1"), notes="Branch truncation in the exponent path."),
            BreakdownStep(point, component, count, "saturation keep multiply", "Mul", (str(tensor_numel), str(ring_bits)), _mul_formula({"M": str(tensor_numel), "k_in": str(ring_bits)}), Metrics(1, 2 * tensor_numel * ring_bits, 3 * tensor_numel * ring_bits, 0), "Saturation keep multiply."),
            BreakdownStep(point, component, count, "denominator scale select", "SelectIntervalOuter", (str(row_count), str(bucket_thresholds), str(denom_bits), str(DENOM_BUCKET_DIGIT_BITS), str(ring_bits)), _direct_shared_outer_interval_formula({"T": str(row_count), "threshold_count": str(bucket_thresholds), "compare_bits": str(denom_bits), "digit_bits": str(DENOM_BUCKET_DIGIT_BITS), "k_out": str(ring_bits)}), shared_outer_stacked_lt_batched_eval(scalar_numel=row_count, threshold_count=bucket_thresholds, compare_ring_bits=denom_bits, compare_digit_bits=DENOM_BUCKET_DIGIT_BITS, output_ring_bits=ring_bits), "Select the denominator normalization scale."),  # noqa: E501
            BreakdownStep(point, component, count, "mantissa multiply", "Mul", (str(row_count), str(ring_bits)), _mul_formula({"M": str(row_count), "k_in": str(ring_bits)}), Metrics(1, 2 * row_count * ring_bits, 3 * row_count * ring_bits, 0), "Mantissa multiply."),
            BreakdownStep(point, component, count, "mantissa truncation", *_softmax_trunc_step_args(row_count, ring_bits, alpha_frac_bits, DENOM_MANTISSA_TR_DIGIT_BITS, trunc_mode, "1"), notes="Mantissa truncation."),
            BreakdownStep(point, component, count, "affine seed truncation", *_softmax_trunc_step_args(row_count, ring_bits, 18, DENOM_MANTISSA_TR_DIGIT_BITS, trunc_mode, "1"), notes="Affine seed alignment."),
            BreakdownStep(point, component, count, "final triple multiply", "Mul3", (str(tensor_numel), str(ring_bits)), _mul3_formula({"M": str(tensor_numel), "k_in": str(ring_bits)}), Metrics(1, 3 * tensor_numel * ring_bits, 7 * tensor_numel * ring_bits, 0), "Final triple multiply."),
            BreakdownStep(point, component, count, "final truncation", *_softmax_trunc_step_args(tensor_numel, ring_bits, final_shift, FINAL_TRUNC_DIGIT_BITS, trunc_mode, "1"), notes="Final truncation back to Q12."),
        ]
    )
    return rows


def _softmax_trunc_step_args(numel: int, ring_bits: int, trunc_bits: int, digit_bits: int, mode: str, use_b2a: str, *, notes: str = "") -> tuple[str, tuple[str, ...], tuple[str, str, str, str], Metrics]:
    fn, formulas = _selected_trunc_fn_and_formula(str(numel), str(ring_bits), str(trunc_bits), str(digit_bits), mode, use_b2a)
    metrics = mode_aware_trunc_eval(numel, ring_bits, trunc_bits, digit_bits, mode, small_ltz_use_b2a=(use_b2a == "1"))
    return fn, (str(numel), str(ring_bits), str(trunc_bits), str(digit_bits), f'"{mode}"', use_b2a), formulas, metrics


def _softmax_exp_batchtr_metrics(tensor_numel: int) -> Metrics:
    return Metrics(
        rounds=3,
        online_bits=tensor_numel * 26,
        preproc_storage_bits=(
            tensor_numel * (17 + (9 + 3 * 32) + (5 + 4 * 48) + (3 + (1 << 3) + 1 + 9) + (4 + (1 << 4) + 1 + 5))
            + 2 * sign_preproc_scratch_eval(shape_numel=tensor_numel, digit_bit_width=4, compare_ring_bits=3, mask_ring_bits=17)
            + 3 * sign_preproc_scratch_eval(shape_numel=tensor_numel, digit_bit_width=4, compare_ring_bits=4, mask_ring_bits=17)
            + small_ltz_preproc_scratch_eval(shape_numel=tensor_numel, compare_ring_bits=3, table_ring_bits=1)
            + small_ltz_preproc_scratch_eval(shape_numel=tensor_numel, compare_ring_bits=4, table_ring_bits=1)
        ),
        preproc_comm_bits=(
            2 * sign_preproc_comm_eval(shape_numel=tensor_numel, digit_bit_width=4, compare_ring_bits=3)
            + 3 * sign_preproc_comm_eval(shape_numel=tensor_numel, digit_bit_width=4, compare_ring_bits=4)
            + small_ltz_preproc_comm_eval(shape_numel=tensor_numel, compare_ring_bits=3, table_ring_bits=1)
            + small_ltz_preproc_comm_eval(shape_numel=tensor_numel, compare_ring_bits=4, table_ring_bits=1)
        ),
    )


def _softmax_exp_tau_selector_metrics(tensor_numel: int, ring_bits: int) -> Metrics:
    compare = shared_outer_stacked_lt_batched_eval(
        scalar_numel=tensor_numel,
        threshold_count=1,
        compare_ring_bits=9,
        compare_digit_bits=EXP_TAU_COMPARE_DIGIT_BITS,
        output_ring_bits=ring_bits,
    )
    selectors = Metrics(
        rounds=2,
        online_bits=2 * tensor_numel * (4 + (1 << 4)),
        preproc_storage_bits=(
            2 * tensor_numel * (4 + (1 << 4) + (1 << 4) * (1 + ring_bits))
            + 2 * dense_lut_selector_preproc_scratch_eval(shape_numel=tensor_numel, input_ring_bits=4)
        ),
        preproc_comm_bits=2 * dense_lut_selector_preproc_comm_eval(shape_numel=tensor_numel, input_ring_bits=4),
    )
    return Metrics(
        rounds=max(compare.rounds, selectors.rounds),
        online_bits=compare.online_bits + selectors.online_bits,
        preproc_storage_bits=compare.preproc_storage_bits + selectors.preproc_storage_bits,
        preproc_comm_bits=compare.preproc_comm_bits + selectors.preproc_comm_bits,
    )


def _combo_breakdown_steps(seq_len: int, truncation_mode: str, linear_mode: str) -> list[BreakdownStep]:
    ring_bits = ring_bits_for_mode(truncation_mode)
    final_ln_mode = effective_layernorm_final_trunc_mode(truncation_mode, "auto")
    point = f"GPT2 seq={seq_len}, mode={truncation_mode}, linear={linear_mode}"
    layernorm_config = load_selected_layernorm_config(DEFAULT_LAYERNORM_PATH)
    defer_inner_layernorm_final_trunc = truncation_mode == "local"
    inner_linear_trunc_bits = 3 * FRAC_BITS if defer_inner_layernorm_final_trunc else FRAC_BITS
    attention_scores_numel = causal_attention_entry_count(seq_len)
    steps: list[BreakdownStep] = []
    steps.extend(_breakdown_layernorm_steps(point, "LayerNorm (attn pre)", LAYERS, vector_count=seq_len, ring_bits=ring_bits, trunc_mode=truncation_mode, final_trunc_mode=final_ln_mode, layernorm_config=layernorm_config, defer_final_trunc=defer_inner_layernorm_final_trunc))
    steps.extend(_breakdown_fixed_private_linear_steps(point, "QKV projection", LAYERS, left_numel=seq_len * HIDDEN_DIM, right_numel=HIDDEN_DIM * (3 * HIDDEN_DIM), out_numel=seq_len * (3 * HIDDEN_DIM), ring_bits=ring_bits, trunc_mode=truncation_mode, linear_mode=linear_mode, trunc_bits=inner_linear_trunc_bits))
    steps.extend(_breakdown_shared_matmul_steps(point, "Attention scores", LAYERS, left_numel=HEADS * seq_len * HEAD_DIM, right_numel=HEADS * HEAD_DIM * seq_len, out_numel=attention_scores_numel, ring_bits=ring_bits, trunc_mode=truncation_mode, trunc_bits=24, digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS, small_ltz_use_b2a=True, notes="Secret QK^T matmul with public causal packing before the public scale truncation."))  # noqa: E501
    steps.extend(_breakdown_softmax_steps(point, "Softmax square", LAYERS, seq_len=seq_len, ring_bits=ring_bits, trunc_mode=truncation_mode, refine_trunc_impl=SELECTED_SOFTMAX_REFINE_TRUNC_IMPL))
    steps.extend(_breakdown_shared_matmul_steps(point, "Attention @ V", LAYERS, left_numel=attention_scores_numel, right_numel=HEADS * seq_len * HEAD_DIM, out_numel=HEADS * seq_len * HEAD_DIM, ring_bits=ring_bits, trunc_mode=truncation_mode, trunc_bits=FRAC_BITS, digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS, small_ltz_use_b2a=True, notes="Secret P@V matmul with public causal-packed probability entries and mode-aware truncation."))  # noqa: E501
    steps.extend(_breakdown_fixed_private_linear_steps(point, "Attention output projection", LAYERS, left_numel=seq_len * HIDDEN_DIM, right_numel=HIDDEN_DIM * HIDDEN_DIM, out_numel=seq_len * HIDDEN_DIM, ring_bits=ring_bits, trunc_mode=truncation_mode, linear_mode=linear_mode))
    steps.extend(_breakdown_layernorm_steps(point, "LayerNorm (mlp pre)", LAYERS, vector_count=seq_len, ring_bits=ring_bits, trunc_mode=truncation_mode, final_trunc_mode=final_ln_mode, layernorm_config=layernorm_config, defer_final_trunc=defer_inner_layernorm_final_trunc))
    steps.extend(_breakdown_fixed_private_linear_steps(point, "MLP up projection", LAYERS, left_numel=seq_len * HIDDEN_DIM, right_numel=HIDDEN_DIM * FFN_DIM, out_numel=seq_len * FFN_DIM, ring_bits=ring_bits, trunc_mode=truncation_mode, linear_mode=linear_mode, trunc_bits=inner_linear_trunc_bits))
    for compare_bits, group_count in sorted(gelu_layer_compare_counts().items()):
        steps.extend(_breakdown_gelu_steps(point, f"GeLU (compare ring {int(compare_bits)})", int(group_count), scalar_count=seq_len * FFN_DIM, ring_bits=ring_bits, trunc_mode=truncation_mode, compare_bits=int(compare_bits), compare_digit_bits=6))
    steps.extend(_breakdown_fixed_private_linear_steps(point, "MLP down projection", LAYERS, left_numel=seq_len * FFN_DIM, right_numel=FFN_DIM * HIDDEN_DIM, out_numel=seq_len * HIDDEN_DIM, ring_bits=ring_bits, trunc_mode=truncation_mode, linear_mode=linear_mode))
    steps.extend(_breakdown_layernorm_steps(point, "Final LayerNorm", 1, vector_count=seq_len, ring_bits=ring_bits, trunc_mode=truncation_mode, final_trunc_mode=final_ln_mode, layernorm_config=layernorm_config))
    steps.extend(_breakdown_fixed_private_linear_steps(point, "LM head", 1, left_numel=HIDDEN_DIM, right_numel=HIDDEN_DIM * VOCAB_SIZE, out_numel=VOCAB_SIZE, ring_bits=ring_bits, trunc_mode=truncation_mode, linear_mode=linear_mode))
    return steps


def _bert_breakdown_steps(preset: str, seq_len: int, truncation_mode: str, linear_mode: str, ring_bits: int | None = None) -> list[BreakdownStep]:
    spec = get_bert_preset(preset)
    ring_bits = BERT_LOCAL_RING_BITS if ring_bits is None else int(ring_bits)
    point = f"{spec.id} seq={seq_len}, mode={truncation_mode}, linear={linear_mode}"
    hidden = int(spec.hidden_size)
    intermediate = int(spec.intermediate_size)
    layers = int(spec.num_hidden_layers)
    heads = int(spec.num_attention_heads)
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
        eps=float(spec.layer_norm_epsilon),
    )
    gelu_config, _ = _load_selected_gelu_bundle(DEFAULT_BERT_GELU_PATH)
    steps: list[BreakdownStep] = []
    for component in ("Query projection", "Key projection", "Value projection"):
        steps.extend(
            _breakdown_fixed_private_linear_steps(
                point,
                component,
                layers,
                left_numel=hidden_numel,
                right_numel=hidden * hidden,
                out_numel=hidden_numel,
                ring_bits=ring_bits,
                trunc_mode=truncation_mode,
                linear_mode=linear_mode,
                charge_static_right_offline_comm=True,
            )
        )
    steps.extend(
        _breakdown_shared_matmul_steps(
            point,
            "Attention scores",
            layers,
            left_numel=attn_scores_left,
            right_numel=attn_scores_right,
            out_numel=attn_scores_out,
            ring_bits=ring_bits,
            trunc_mode=truncation_mode,
            trunc_bits=2 * FRAC_BITS,
            digit_bits=PUBLIC_SCALE_TRUNC_DIGIT_BITS,
            small_ltz_use_b2a=False,
            notes="Secret QK^T matmul plus public scale truncation.",
        )
    )
    steps.extend(_breakdown_softmax_steps(point, "Softmax square", layers, seq_len=seq_len, ring_bits=ring_bits, trunc_mode=truncation_mode, refine_trunc_impl=SELECTED_SOFTMAX_REFINE_TRUNC_IMPL, heads=heads, causal=False))
    steps.extend(
        _breakdown_shared_matmul_steps(
            point,
            "Attention @ V",
            layers,
            left_numel=attn_scores_out,
            right_numel=attn_value_right,
            out_numel=attn_value_out,
            ring_bits=ring_bits,
            trunc_mode=truncation_mode,
            trunc_bits=FRAC_BITS,
            digit_bits=PUBLIC_LINEAR_TRUNC_DIGIT_BITS,
            small_ltz_use_b2a=False,
            notes="Secret P@V matmul with mode-aware truncation.",
        )
    )
    steps.extend(
        _breakdown_fixed_private_linear_steps(
            point,
            "Attention output projection",
            layers,
            left_numel=hidden_numel,
            right_numel=hidden * hidden,
            out_numel=hidden_numel,
            ring_bits=ring_bits,
            trunc_mode=truncation_mode,
            linear_mode=linear_mode,
            charge_static_right_offline_comm=True,
        )
    )
    steps.extend(_breakdown_layernorm_steps(point, "LayerNorm (after attention)", layers, vector_count=seq_len, ring_bits=ring_bits, trunc_mode=truncation_mode, final_trunc_mode=truncation_mode, layernorm_config=layernorm_config))
    steps.extend(
        _breakdown_fixed_private_linear_steps(
            point,
            "FFN up projection",
            layers,
            left_numel=hidden_numel,
            right_numel=hidden * intermediate,
            out_numel=ffn_numel,
            ring_bits=ring_bits,
            trunc_mode=truncation_mode,
            linear_mode=linear_mode,
            charge_static_right_offline_comm=True,
        )
    )
    steps.extend(
        _breakdown_gelu_steps(
            point,
            "GeLU",
            layers,
            scalar_count=ffn_numel,
            ring_bits=ring_bits,
            trunc_mode=truncation_mode,
            compare_bits=int(gelu_config["compare_ring_bits"]),
            compare_digit_bits=int(gelu_config["compare_digit_bits"]),
            threshold_count=len(gelu_config["breakpoints_code"]),
            trunc_bits=int(gelu_config["trunc_bits"]),
            trunc_digit_bits=int(gelu_config["trunc_digit_bits_direct"]),
            poly_degree=gelu_config_poly_degree(gelu_config),
        )
    )
    steps.extend(
        _breakdown_fixed_private_linear_steps(
            point,
            "FFN down projection",
            layers,
            left_numel=ffn_numel,
            right_numel=intermediate * hidden,
            out_numel=hidden_numel,
            ring_bits=ring_bits,
            trunc_mode=truncation_mode,
            linear_mode=linear_mode,
            charge_static_right_offline_comm=True,
        )
    )
    steps.extend(_breakdown_layernorm_steps(point, "LayerNorm (after FFN)", layers, vector_count=seq_len, ring_bits=ring_bits, trunc_mode=truncation_mode, final_trunc_mode=truncation_mode, layernorm_config=layernorm_config))
    return steps


def _protocol_breakdown_rows() -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    rows.append(section_title_row("Protocol Breakdown"))
    rows.append([s("These rows are auto-generated from the current GPT-2 workbook model. They are the actual primitive/composed steps that feed the visible component totals. Filter by seq_len/truncation_mode/linear_mode to inspect a selected point such as 64/local/secret_shared or 128/local/secret_shared.")])
    rows.append(blank_row(20))
    rows.append([s("seq_len"), s("truncation_mode"), s("linear_mode"), s("point"), s("component"), s("component_count"), s("step"), s("function"), s("Param1"), s("Param2"), s("Param3"), s("Param4"), s("Param5"), s("Param6"), s("per_call_rounds"), s("per_call_online_bits"), s("per_call_preproc_storage_bits"), s("per_call_preproc_comm_bits"), s("total_rounds"), s("total_online_bits"), s("total_preproc_storage_bits"), s("total_preproc_comm_bits"), s("notes")])
    current_row = 5
    for seq_len in LOCAL_SUPPORTED_SEQ_LENS:
        for truncation_mode in TRUNCATION_MODES:
            for linear_mode in LINEAR_MODES:
                for step in _combo_breakdown_steps(seq_len, truncation_mode, linear_mode):
                    rows.append(
                        [
                            n(seq_len),
                            s(truncation_mode),
                            s(linear_mode),
                            s(step.point),
                            s(step.component),
                            n(step.component_count),
                            s(step.step),
                            s(step.function),
                            s(step.args[0] if len(step.args) > 0 else ""),
                            s(step.args[1] if len(step.args) > 1 else ""),
                            s(step.args[2] if len(step.args) > 2 else ""),
                            s(step.args[3] if len(step.args) > 3 else ""),
                            s(step.args[4] if len(step.args) > 4 else ""),
                            s(step.args[5] if len(step.args) > 5 else ""),
                            f(step.per_call.rounds, step.formulas[0]),
                            f(step.per_call.online_bits, step.formulas[1]),
                            f(step.per_call.preproc_storage_bits, step.formulas[2]),
                            f(step.per_call.preproc_comm_bits, step.formulas[3]),
                            f(step.per_call.rounds * step.component_count, f"=F{current_row}*O{current_row}"),
                            f(step.per_call.online_bits * step.component_count, f"=F{current_row}*P{current_row}"),
                            f(step.per_call.preproc_storage_bits * step.component_count, f"=F{current_row}*Q{current_row}"),
                            f(step.per_call.preproc_comm_bits * step.component_count, f"=F{current_row}*R{current_row}"),
                            s(step.notes),
                        ]
                    )
                    current_row += 1
    return rows


def _selected_point_breakdown_rows(seq_len: int, truncation_mode: str = "local", linear_mode: str = "secret_shared") -> list[list[Cell]]:
    model = build_combo_model(seq_len=seq_len, truncation_mode=truncation_mode, linear_mode=linear_mode)
    steps = _combo_breakdown_steps(seq_len, truncation_mode, linear_mode)
    first_data_row = 8
    last_data_row = first_data_row + len(steps) - 1
    rows: list[list[Cell]] = []
    title = f"GPT2 {seq_len} Breakdown ({truncation_mode}, {linear_mode})"
    point = f"GPT2 seq={seq_len}, mode={truncation_mode}, linear={linear_mode}"
    rows.append([s(title)] + blank_row(23) + [s("Selected-point totals"), s("Value")])
    rows.append([s(f"This sheet is the paper-facing selected-point breakdown for {point}. The rows below are the actual instantiated primitive/composed steps used to aggregate the GPT-2 component totals for this point.")] + blank_row(23) + [s("protocol_rounds"), f(model.totals.rounds, f"=SUM(S{first_data_row}:S{last_data_row})")])
    rows.append(blank_row(24) + [s("protocol_online_bits"), f(model.totals.online_bits, f"=SUM(T{first_data_row}:T{last_data_row})")])
    rows.append(blank_row(24) + [s("protocol_preproc_storage_bits"), f(model.totals.preproc_storage_bits, f"=SUM(U{first_data_row}:U{last_data_row})")])
    rows.append(blank_row(24) + [s("protocol_preproc_comm_bits"), f(model.totals.preproc_comm_bits, f"=SUM(V{first_data_row}:V{last_data_row})")])
    rows.append(blank_row(25))
    rows.append([s("seq_len"), s("truncation_mode"), s("linear_mode"), s("point"), s("component"), s("component_count"), s("step"), s("function"), s("Param1"), s("Param2"), s("Param3"), s("Param4"), s("Param5"), s("Param6"), s("per_call_rounds"), s("per_call_online_bits"), s("per_call_preproc_storage_bits"), s("per_call_preproc_comm_bits"), s("total_rounds"), s("total_online_bits"), s("total_preproc_storage_bits"), s("total_preproc_comm_bits"), s("notes")])
    current_row = 8
    for step in steps:
        rows.append(
            [
                n(seq_len),
                s(truncation_mode),
                s(linear_mode),
                s(step.point),
                s(step.component),
                n(step.component_count),
                s(step.step),
                s(step.function),
                s(step.args[0] if len(step.args) > 0 else ""),
                s(step.args[1] if len(step.args) > 1 else ""),
                s(step.args[2] if len(step.args) > 2 else ""),
                s(step.args[3] if len(step.args) > 3 else ""),
                s(step.args[4] if len(step.args) > 4 else ""),
                s(step.args[5] if len(step.args) > 5 else ""),
                f(step.per_call.rounds, step.formulas[0]),
                f(step.per_call.online_bits, step.formulas[1]),
                f(step.per_call.preproc_storage_bits, step.formulas[2]),
                f(step.per_call.preproc_comm_bits, step.formulas[3]),
                f(step.per_call.rounds * step.component_count, f"=F{current_row}*O{current_row}"),
                f(step.per_call.online_bits * step.component_count, f"=F{current_row}*P{current_row}"),
                f(step.per_call.preproc_storage_bits * step.component_count, f"=F{current_row}*Q{current_row}"),
                f(step.per_call.preproc_comm_bits * step.component_count, f"=F{current_row}*R{current_row}"),
                s(step.notes),
            ]
        )
        current_row += 1
    return rows


def _bert_breakdown_header() -> list[Cell]:
    return [s("preset"), s("seq_len"), s("truncation_mode"), s("linear_mode"), s("point"), s("component"), s("component_count"), s("step"), s("function"), s("Param1"), s("Param2"), s("Param3"), s("Param4"), s("Param5"), s("Param6"), s("per_call_rounds"), s("per_call_online_bits"), s("per_call_preproc_storage_bits"), s("per_call_preproc_comm_bits"), s("total_rounds"), s("total_online_bits"), s("total_preproc_storage_bits"), s("total_preproc_comm_bits"), s("notes")]


def _bert_breakdown_rows(records: list[BertRecord]) -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    rows.append(section_title_row("BERT Protocol Breakdown"))
    rows.append([s("These rows are auto-generated from the same protocol formula library as the GPT-2 workbook. The selected BERT paper rows use secret-shared fixed weights, full attention squares, and local truncation.")])
    rows.append(blank_row(21))
    rows.append(_bert_breakdown_header())
    current_row = 5
    for record in records:
        for step in _bert_breakdown_steps(record.preset, record.seq_len, record.truncation_mode, record.linear_mode, ring_bits=record.ring_bits):
            rows.append(
                [
                    s(record.preset),
                    n(record.seq_len),
                    s(record.truncation_mode),
                    s(record.linear_mode),
                    s(step.point),
                    s(step.component),
                    n(step.component_count),
                    s(step.step),
                    s(step.function),
                    s(step.args[0] if len(step.args) > 0 else ""),
                    s(step.args[1] if len(step.args) > 1 else ""),
                    s(step.args[2] if len(step.args) > 2 else ""),
                    s(step.args[3] if len(step.args) > 3 else ""),
                    s(step.args[4] if len(step.args) > 4 else ""),
                    s(step.args[5] if len(step.args) > 5 else ""),
                    f(step.per_call.rounds, step.formulas[0]),
                    f(step.per_call.online_bits, step.formulas[1]),
                    f(step.per_call.preproc_storage_bits, step.formulas[2]),
                    f(step.per_call.preproc_comm_bits, step.formulas[3]),
                    f(step.per_call.rounds * step.component_count, f"=G{current_row}*P{current_row}"),
                    f(step.per_call.online_bits * step.component_count, f"=G{current_row}*Q{current_row}"),
                    f(step.per_call.preproc_storage_bits * step.component_count, f"=G{current_row}*R{current_row}"),
                    f(step.per_call.preproc_comm_bits * step.component_count, f"=G{current_row}*S{current_row}"),
                    s(step.notes),
                ]
            )
            current_row += 1
    return rows


def _selected_bert_breakdown_rows(record: BertRecord) -> list[list[Cell]]:
    model = build_bert_encoder_model(
        preset=record.preset,
        seq_len=record.seq_len,
        truncation_mode=record.truncation_mode,
        linear_mode=record.linear_mode,
        ring_bits_override=record.ring_bits,
    )
    steps = _bert_breakdown_steps(record.preset, record.seq_len, record.truncation_mode, record.linear_mode, ring_bits=record.ring_bits)
    first_data_row = 8
    last_data_row = first_data_row + len(steps) - 1
    rows: list[list[Cell]] = []
    title = f"{record.preset} {record.seq_len} Breakdown ({record.truncation_mode}, {record.linear_mode})"
    rows.append([s(title)] + blank_row(24) + [s("Selected-point totals"), s("Value")])
    rows.append([s("This sheet is the paper-facing selected-point breakdown for the BERT encoder-body timing row. It uses the same primitive formulas as the GPT-2 breakdown sheets.")] + blank_row(24) + [s("protocol_rounds"), f(model.totals.rounds, f"=SUM(T{first_data_row}:T{last_data_row})")])
    rows.append(blank_row(25) + [s("protocol_online_bits"), f(model.totals.online_bits, f"=SUM(U{first_data_row}:U{last_data_row})")])
    rows.append(blank_row(25) + [s("protocol_preproc_storage_bits"), f(model.totals.preproc_storage_bits, f"=SUM(V{first_data_row}:V{last_data_row})")])
    rows.append(blank_row(25) + [s("protocol_preproc_comm_bits"), f(model.totals.preproc_comm_bits, f"=SUM(W{first_data_row}:W{last_data_row})")])
    rows.append(blank_row(26))
    rows.append(_bert_breakdown_header())
    current_row = first_data_row
    for step in steps:
        rows.append(
            [
                s(record.preset),
                n(record.seq_len),
                s(record.truncation_mode),
                s(record.linear_mode),
                s(step.point),
                s(step.component),
                n(step.component_count),
                s(step.step),
                s(step.function),
                s(step.args[0] if len(step.args) > 0 else ""),
                s(step.args[1] if len(step.args) > 1 else ""),
                s(step.args[2] if len(step.args) > 2 else ""),
                s(step.args[3] if len(step.args) > 3 else ""),
                s(step.args[4] if len(step.args) > 4 else ""),
                s(step.args[5] if len(step.args) > 5 else ""),
                f(step.per_call.rounds, step.formulas[0]),
                f(step.per_call.online_bits, step.formulas[1]),
                f(step.per_call.preproc_storage_bits, step.formulas[2]),
                f(step.per_call.preproc_comm_bits, step.formulas[3]),
                f(step.per_call.rounds * step.component_count, f"=G{current_row}*P{current_row}"),
                f(step.per_call.online_bits * step.component_count, f"=G{current_row}*Q{current_row}"),
                f(step.per_call.preproc_storage_bits * step.component_count, f"=G{current_row}*R{current_row}"),
                f(step.per_call.preproc_comm_bits * step.component_count, f"=G{current_row}*S{current_row}"),
                s(step.notes),
            ]
        )
        current_row += 1
    return rows


def _bert_component_header() -> list[Cell]:
    return [
        s("preset"),
        s("seq_len"),
        s("truncation_mode"),
        s("linear_mode"),
        s("component"),
        s("count"),
        s("per_call_rounds"),
        s("per_call_online_bits"),
        s("per_call_preproc_storage_bits"),
        s("per_call_preproc_comm_bits"),
        s("total_rounds"),
        s("total_online_bits"),
        s("total_preproc_storage_bits"),
        s("total_preproc_comm_bits"),
        s("notes"),
        s("ring_bits"),
        s("effective_final_layernorm_trunc"),
    ]


def _bert_component_rows(records: list[BertRecord]) -> list[list[Cell]]:
    rows: list[list[Cell]] = [_bert_component_header()]
    current_row = 2
    for record in records:
        model = build_bert_encoder_model(
            preset=record.preset,
            seq_len=record.seq_len,
            truncation_mode=record.truncation_mode,
            linear_mode=record.linear_mode,
            ring_bits_override=record.ring_bits,
        )
        for component in model.rows:
            total = component.total
            key_formula = (
                f"'BERT Breakdown'!$A:$A,A{current_row},"
                f"'BERT Breakdown'!$B:$B,B{current_row},"
                f"'BERT Breakdown'!$C:$C,C{current_row},"
                f"'BERT Breakdown'!$D:$D,D{current_row},"
                f"'BERT Breakdown'!$F:$F,E{current_row}"
            )
            rows.append(
                [
                    s(record.preset),
                    n(record.seq_len),
                    s(record.truncation_mode),
                    s(record.linear_mode),
                    s(component.component),
                    n(component.count),
                    f(component.per_call.rounds, f"=SUMIFS('BERT Breakdown'!$P:$P,{key_formula})"),
                    f(component.per_call.online_bits, f"=SUMIFS('BERT Breakdown'!$Q:$Q,{key_formula})"),
                    f(component.per_call.preproc_storage_bits, f"=SUMIFS('BERT Breakdown'!$R:$R,{key_formula})"),
                    f(component.per_call.preproc_comm_bits, f"=SUMIFS('BERT Breakdown'!$S:$S,{key_formula})"),
                    f(total.rounds, f"=SUMIFS('BERT Breakdown'!$T:$T,{key_formula})"),
                    f(total.online_bits, f"=SUMIFS('BERT Breakdown'!$U:$U,{key_formula})"),
                    f(total.preproc_storage_bits, f"=SUMIFS('BERT Breakdown'!$V:$V,{key_formula})"),
                    f(total.preproc_comm_bits, f"=SUMIFS('BERT Breakdown'!$W:$W,{key_formula})"),
                    s(component.notes),
                    n(record.ring_bits),
                    s(record.final_layernorm_trunc_mode),
                ]
            )
            current_row += 1
    return rows


def _bert_totals_rows(records: list[BertRecord]) -> list[list[Cell]]:
    rows: list[list[Cell]] = [
        [
            s("preset"),
            s("seq_len"),
            s("truncation_mode"),
            s("linear_mode"),
            s("ring_bits"),
            s("effective_final_layernorm_trunc"),
            s("protocol_rounds"),
            s("protocol_online_bits"),
            s("protocol_preproc_storage_bits"),
            s("protocol_preproc_comm_bits"),
            s("benchmark_rounds"),
            s("benchmark_online_bits"),
            s("benchmark_preproc_storage_bits"),
            s("benchmark_preproc_comm_bits"),
            s("protocol_online_bytes"),
            s("protocol_preproc_storage_bytes"),
            s("protocol_preproc_comm_bytes"),
            s("benchmark_online_bytes"),
            s("benchmark_preproc_storage_bytes"),
            s("benchmark_preproc_comm_bytes"),
        ]
    ]
    for idx, record in enumerate(records, start=2):
        preset_ref = cell_ref(idx, 1)
        seq_ref = cell_ref(idx, 2)
        trunc_ref = cell_ref(idx, 3)
        linear_ref = cell_ref(idx, 4)
        key_formula = (
            f"'BERT Components'!$A:$A,{preset_ref},"
            f"'BERT Components'!$B:$B,{seq_ref},"
            f"'BERT Components'!$C:$C,{trunc_ref},"
            f"'BERT Components'!$D:$D,{linear_ref}"
        )
        rows.append(
            [
                s(record.preset),
                n(record.seq_len),
                s(record.truncation_mode),
                s(record.linear_mode),
                n(record.ring_bits),
                s(record.final_layernorm_trunc_mode),
                f(record.protocol_rounds, f"=SUMIFS('BERT Components'!$K:$K,{key_formula})"),
                f(record.protocol_online_bits, f"=SUMIFS('BERT Components'!$L:$L,{key_formula})"),
                f(record.protocol_preproc_storage_bits, f"=SUMIFS('BERT Components'!$M:$M,{key_formula})"),
                f(record.protocol_preproc_comm_bits, f"=SUMIFS('BERT Components'!$N:$N,{key_formula})"),
                f(record.benchmark_rounds, f"=G{idx}+1"),
                f(record.benchmark_online_bits, f"=H{idx}+IF(A{idx}=\"bert-base\",768,1024)*E{idx}"),
                f(record.protocol_preproc_storage_bits, f"=I{idx}"),
                f(record.protocol_preproc_comm_bits, f"=J{idx}"),
                f(record.protocol_online_bits / 8.0, f"=H{idx}/8"),
                f(record.protocol_preproc_storage_bits / 8.0, f"=I{idx}/8"),
                f(record.protocol_preproc_comm_bits / 8.0, f"=J{idx}/8"),
                f(record.benchmark_online_bits / 8.0, f"=L{idx}/8"),
                f(record.protocol_preproc_storage_bits / 8.0, f"=M{idx}/8"),
                f(record.protocol_preproc_comm_bits / 8.0, f"=N{idx}/8"),
            ]
        )
    return rows


def _bert_summary_sheet(records: list[BertRecord]) -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    rows.append(section_title_row("Current BERT Protocol Costs"))
    rows.append([s("BERT rows are generated from the same primitive formula library as GPT-2, with dimensions supplied by the selected BERT preset.")])
    rows.append(blank_row(8))
    rows.append([s("Preset"), s("Seq len"), s("Mode"), s("Linear mode"), s("Benchmark rounds"), s("Benchmark online GB"), s("Preproc storage GB"), s("Preproc comm GB")])
    for idx, record in enumerate(records, start=5):
        rows.append(
            [
                s(record.preset),
                n(record.seq_len),
                s(record.truncation_mode),
                s(record.linear_mode),
                f(record.benchmark_rounds, f'=SUMIFS(\'BERT Totals\'!$K:$K,\'BERT Totals\'!$A:$A,A{idx},\'BERT Totals\'!$B:$B,B{idx},\'BERT Totals\'!$C:$C,C{idx},\'BERT Totals\'!$D:$D,D{idx})'),
                f(record.benchmark_online_bits / (8 * 10**9), f'=SUMIFS(\'BERT Totals\'!$L:$L,\'BERT Totals\'!$A:$A,A{idx},\'BERT Totals\'!$B:$B,B{idx},\'BERT Totals\'!$C:$C,C{idx},\'BERT Totals\'!$D:$D,D{idx})/(8*10^9)'),
                f(record.protocol_preproc_storage_bits / (8 * 10**9), f'=SUMIFS(\'BERT Totals\'!$I:$I,\'BERT Totals\'!$A:$A,A{idx},\'BERT Totals\'!$B:$B,B{idx},\'BERT Totals\'!$C:$C,C{idx},\'BERT Totals\'!$D:$D,D{idx})/(8*10^9)'),
                f(record.protocol_preproc_comm_bits / (8 * 10**9), f'=SUMIFS(\'BERT Totals\'!$J:$J,\'BERT Totals\'!$A:$A,A{idx},\'BERT Totals\'!$B:$B,B{idx},\'BERT Totals\'!$C:$C,C{idx},\'BERT Totals\'!$D:$D,D{idx})/(8*10^9)'),
            ]
        )
    return rows


def _q(value: str) -> str:
    return str(value).strip('"')


def _gs_mode_trunc_formula(args: tuple[str, ...]) -> tuple[str, str, str, str]:
    m, k, ell, digit_bits, mode, use_b2a = args
    return (
        f'=MODE_TRUNC_ROUNDS({m},{k},{ell},{digit_bits},{mode},{use_b2a})',
        f'=MODE_TRUNC_ONLINE({m},{k},{ell},{digit_bits},{mode},{use_b2a})',
        f'=MODE_TRUNC_STORAGE({m},{k},{ell},{digit_bits},{mode},{use_b2a})',
        f'=MODE_TRUNC_OFFLINE_COMM({m},{k},{ell},{digit_bits},{mode},{use_b2a})',
    )


def _gs_formula_for_step(step: BreakdownStep) -> tuple[str, tuple[str, str, str, str]]:
    args = step.args
    fn = step.function
    if fn in {"LocalTrunc", "ProbTrunc", "TruncExactDirect", "TruncExactLow", "ModeTrunc"}:
        return "MODE_TRUNC_*", _gs_mode_trunc_formula(args)
    if fn == "TRReducedExact":
        m, k_in, ell, digit_bits, k_out = args
        return "TR_REDUCED_EXACT_*", (
            f'=TR_REDUCED_EXACT_ROUNDS({m},{k_in},{ell},{digit_bits},{k_out})',
            f'=TR_REDUCED_EXACT_ONLINE({m},{k_in},{ell},{digit_bits},{k_out})',
            f'=TR_REDUCED_EXACT_STORAGE({m},{k_in},{ell},{digit_bits},{k_out})',
            f'=TR_REDUCED_EXACT_OFFLINE_COMM({m},{k_in},{ell},{digit_bits},{k_out})',
        )
    if fn == "SelectIntervalOuter":
        m, threshold_count, compare_bits, digit_bits, k_out = args
        return "SELECT_INTERVAL_OUTER_*", (
            f'=SELECT_INTERVAL_OUTER_ROUNDS({m},{threshold_count},{compare_bits},{digit_bits},{k_out})',
            f'=SELECT_INTERVAL_OUTER_ONLINE({m},{threshold_count},{compare_bits},{digit_bits},{k_out})',
            f'=SELECT_INTERVAL_OUTER_STORAGE({m},{threshold_count},{compare_bits},{digit_bits},{k_out})',
            f'=SELECT_INTERVAL_OUTER_OFFLINE_COMM({m},{threshold_count},{compare_bits},{digit_bits},{k_out})',
        )
    if fn == "SoftmaxRefineThreshold":
        m, bucket_count, compare_bits, count_bits = args
        return "SELECT_INTERVAL_TINY_BITS_*", (
            f'=SELECT_INTERVAL_TINY_BITS_ROUNDS({m},{compare_bits},{bucket_count},{count_bits})',
            f'=SELECT_INTERVAL_TINY_BITS_ONLINE({m},{compare_bits},{bucket_count},{count_bits})',
            f'=SELECT_INTERVAL_TINY_BITS_STORAGE({m},{compare_bits},{bucket_count},{count_bits})',
            f'=SELECT_INTERVAL_TINY_BITS_OFFLINE_COMM({m},{compare_bits},{bucket_count},{count_bits})',
        )
    if fn == "SoftmaxRefineBucket":
        row_count, bucket_count, count_bits, k_in = args
        m = f"({row_count}*{bucket_count})"
        return "SMALL_LTZ_BITS_*", (
            f'=SMALL_LTZ_BITS_ROUNDS({m},{count_bits},{k_in})+1',
            f'=SMALL_LTZ_BITS_ONLINE({m},{count_bits},{k_in})',
            f'=SMALL_LTZ_BITS_STORAGE({m},{count_bits},{k_in})',
            f'=SMALL_LTZ_BITS_OFFLINE_COMM({m},{count_bits},{k_in})',
        )
    if fn == "ExpBatchTR17Split":
        (m,) = args
        return "Sign + low-storage SmallLTZ", (
            f'=IF({m}=0,0,3)',
            f'={m}*17 + SMALL_LTZ_BITS_ONLINE({m},3,9) + SMALL_LTZ_BITS_ONLINE({m},4,5)',
            f'={m}*17 + ({m}*9 + 2*SIGN_TABLE_STORAGE({m},4,3)) + ({m}*5 + 3*SIGN_TABLE_STORAGE({m},4,4)) + SMALL_LTZ_BITS_STORAGE({m},3,9) + SMALL_LTZ_BITS_STORAGE({m},4,5)',
            f'=2*SIGN_TABLE_OFFLINE_COMM({m},4,3) + 3*SIGN_TABLE_OFFLINE_COMM({m},4,4) + SMALL_LTZ_BITS_OFFLINE_COMM({m},3,9) + SMALL_LTZ_BITS_OFFLINE_COMM({m},4,5)',
        )
    if fn == "MixedLookup944":
        m, k_in = args
        return "SMALL_LTZ_BITS + 2*DENSE_LUT_DIRECT", (
            f'=IF({m}=0,0,3)',
            f'=SMALL_LTZ_BITS_ONLINE({m},9,{k_in}) + 2*DENSE_LUT_DIRECT_ONLINE({m},4,{k_in},1)',
            f'=SMALL_LTZ_BITS_STORAGE({m},9,{k_in}) + 2*DENSE_LUT_DIRECT_STORAGE({m},4,{k_in},1)',
            f'=SMALL_LTZ_BITS_OFFLINE_COMM({m},9,{k_in}) + 2*DENSE_LUT_DIRECT_OFFLINE_COMM({m},4,{k_in},1)',
        )
    if fn == "MixedLookup944SelectorB2A":
        m, k_in = args
        return "SMALL_LTZ_BITS + 2*DENSE_LUT_SELECTOR_B2A", (
            f'=IF({m}=0,0,2)',
            f'=SMALL_LTZ_BITS_ONLINE({m},9,{k_in}) + 2*DENSE_LUT_SELECTOR_B2A_ONLINE({m},4,{k_in})',
            f'=SMALL_LTZ_BITS_STORAGE({m},9,{k_in}) + 2*DENSE_LUT_SELECTOR_B2A_STORAGE({m},4,{k_in})',
            f'=SMALL_LTZ_BITS_OFFLINE_COMM({m},9,{k_in}) + 2*DENSE_LUT_SELECTOR_B2A_OFFLINE_COMM({m},4,{k_in})',
        )
    if fn == "ExpTauSelectorCompareBatched":
        m, k_in = args
        return "SELECT_INTERVAL_OUTER + 2*DENSE_LUT_SELECTOR_B2A", (
            f'=MAX(SELECT_INTERVAL_OUTER_ROUNDS({m},1,9,{EXP_TAU_COMPARE_DIGIT_BITS},{k_in}),EXP_FACTOR_SELECTOR_B2A_ROUNDS({m},{k_in}))',
            f'=SELECT_INTERVAL_OUTER_ONLINE({m},1,9,{EXP_TAU_COMPARE_DIGIT_BITS},{k_in}) + EXP_FACTOR_SELECTOR_B2A_ONLINE({m},{k_in})',
            f'=SELECT_INTERVAL_OUTER_STORAGE({m},1,9,{EXP_TAU_COMPARE_DIGIT_BITS},{k_in}) + EXP_FACTOR_SELECTOR_B2A_STORAGE({m},{k_in})',
            f'=SELECT_INTERVAL_OUTER_OFFLINE_COMM({m},1,9,{EXP_TAU_COMPARE_DIGIT_BITS},{k_in}) + EXP_FACTOR_SELECTOR_B2A_OFFLINE_COMM({m},{k_in})',
        )
    if fn == "Mul":
        m, k_in = args
        return "MUL_*", (
            f'=MUL_ROUNDS({m},{k_in})',
            f'=MUL_ONLINE({m},{k_in})',
            f'=MUL_STORAGE({m},{k_in})',
            f'=MUL_OFFLINE_COMM({m},{k_in})',
        )
    if fn == "Mul3":
        m, k_in = args
        return "MUL3_*", (
            f'=MUL3_ROUNDS({m},{k_in})',
            f'=MUL3_ONLINE({m},{k_in})',
            f'=MUL3_STORAGE({m},{k_in})',
            f'=MUL3_OFFLINE_COMM({m},{k_in})',
        )
    if fn == "MulMixed":
        m, k_in, pair_count, triple_count = args
        return "MUL_MIXED_*", (
            f'=MUL_MIXED_ROUNDS({m},{k_in},{pair_count},{triple_count})',
            f'=MUL_MIXED_ONLINE({m},{k_in},{pair_count},{triple_count})',
            f'=MUL_MIXED_STORAGE({m},{k_in},{pair_count},{triple_count})',
            f'=MUL_MIXED_OFFLINE_COMM({m},{k_in},{pair_count},{triple_count})',
        )
    if fn == "DotSquare":
        m, vec_len, k_in = args
        return "DOT_SQUARE_*", (
            f'=DOT_SQUARE_ROUNDS({m},{vec_len},{k_in})',
            f'=DOT_SQUARE_ONLINE({m},{vec_len},{k_in})',
            f'=DOT_SQUARE_STORAGE({m},{vec_len},{k_in})',
            f'=DOT_SQUARE_OFFLINE_COMM({m},{vec_len},{k_in})',
        )
    if fn == "VecScalarVec":
        m, vec_len, k_in = args
        return "VEC_SCALAR_VEC_*", (
            f'=VEC_SCALAR_VEC_ROUNDS({m},{vec_len},{k_in})',
            f'=VEC_SCALAR_VEC_ONLINE({m},{vec_len},{k_in})',
            f'=VEC_SCALAR_VEC_STORAGE({m},{vec_len},{k_in})',
            f'=VEC_SCALAR_VEC_OFFLINE_COMM({m},{vec_len},{k_in})',
        )
    if fn == "VecScalar":
        m, vec_len, k_in = args
        return "VEC_SCALAR_*", (
            f'=VEC_SCALAR_ROUNDS({m},{vec_len},{k_in})',
            f'=VEC_SCALAR_ONLINE({m},{vec_len},{k_in})',
            f'=VEC_SCALAR_STORAGE({m},{vec_len},{k_in})',
            f'=VEC_SCALAR_OFFLINE_COMM({m},{vec_len},{k_in})',
        )
    if fn == "SharedMatMulWithTrunc":
        left, right, out, k_in, mode, ell, digit_bits, use_b2a = args
        return "MATMUL_SECRET_* + MODE_TRUNC_*", (
            f'=MATMUL_SECRET_ROUNDS({left},{right},{out},{k_in}) + MODE_TRUNC_ROUNDS({out},{k_in},{ell},{digit_bits},{mode},{use_b2a})',
            f'=MATMUL_SECRET_ONLINE({left},{right},{out},{k_in}) + MODE_TRUNC_ONLINE({out},{k_in},{ell},{digit_bits},{mode},{use_b2a})',
            f'=MATMUL_SECRET_STORAGE({left},{right},{out},{k_in}) + MODE_TRUNC_STORAGE({out},{k_in},{ell},{digit_bits},{mode},{use_b2a})',
            f'=MODE_TRUNC_OFFLINE_COMM({out},{k_in},{ell},{digit_bits},{mode},{use_b2a})',
        )
    if fn == "FixedPrivateLinear":
        left, right, out, k_in, mode, linear_mode, ell, digit_bits = args
        static_comm = "0" if _q(linear_mode) == "secret_shared" else f"MATMUL_STATIC_RIGHT_OFFLINE_COMM({left},{right},{out},{k_in})"
        return "MATMUL_STATIC_RIGHT_* + MODE_TRUNC_*", (
            f'=MATMUL_STATIC_RIGHT_ROUNDS({left},{right},{out},{k_in}) + MODE_TRUNC_ROUNDS({out},{k_in},{ell},{digit_bits},{mode},0)',
            f'=MATMUL_STATIC_RIGHT_ONLINE({left},{right},{out},{k_in}) + MODE_TRUNC_ONLINE({out},{k_in},{ell},{digit_bits},{mode},0)',
            f'=MATMUL_STATIC_RIGHT_STORAGE({left},{right},{out},{k_in}) + MODE_TRUNC_STORAGE({out},{k_in},{ell},{digit_bits},{mode},0)',
            f'={static_comm} + MODE_TRUNC_OFFLINE_COMM({out},{k_in},{ell},{digit_bits},{mode},0)',
        )
    raise ValueError(f"no Google Sheets manual formula for {fn}: {step}")


def _gpt2_manual_audit_rows(seq_len: int = ACCOUNTING_DEFAULT_SEQ_LEN, truncation_mode: str = ACCOUNTING_DEFAULT_TRUNCATION_MODE, linear_mode: str = ACCOUNTING_DEFAULT_LINEAR_MODE) -> list[list[Cell]]:
    model = build_combo_model(seq_len=seq_len, truncation_mode=truncation_mode, linear_mode=linear_mode)
    steps = _combo_breakdown_steps(seq_len, truncation_mode, linear_mode)
    first_data_row = 9
    last_data_row = first_data_row + len(steps) - 1
    rows: list[list[Cell]] = []
    rows.append([s("GPT2 Manual Audit")])
    rows.append([s("This sheet expands the selected GPT2 point using Google Sheets custom functions from section4_google_sheets_cost_functions.gs plus explicit common-MPC helpers in that same library.")])
    rows.append([s("Selected seq_len"), n(seq_len), s("truncation_mode"), s(truncation_mode), s("linear_mode"), s(linear_mode), s("ring_bits"), n(ring_bits_for_mode(truncation_mode))])
    rows.append([s("Install/paste the .gs library into Google Sheets before relying on recalculation. Cached values are written from the current Python workbook model for comparison.")])
    rows.append(blank_row(23) + [s("Manual totals"), s("Workbook totals"), s("Delta")])
    rows.append(blank_row(23) + [f(model.totals.online_bits, f"=SUM(N{first_data_row}:N{last_data_row})"), f(model.totals.online_bits, f"=SUM(R{first_data_row}:R{last_data_row})"), f(0, "=X6-Y6")])
    rows.append(blank_row(23) + [f(model.totals.preproc_storage_bits, f"=SUM(O{first_data_row}:O{last_data_row})"), f(model.totals.preproc_storage_bits, f"=SUM(S{first_data_row}:S{last_data_row})"), f(0, "=X7-Y7")])
    rows.append([s("component"), s("component_count"), s("step"), s("source expansion"), s("function"), s("Param1"), s("Param2"), s("Param3"), s("Param4"), s("Param5"), s("Param6"), s("per_call_online_bits"), s("per_call_preproc_storage_bits"), s("total_online_bits"), s("total_preproc_storage_bits"), s("total_preproc_comm_bits"), s("workbook_total_online_bits"), s("workbook_total_storage_bits"), s("workbook_total_comm_bits"), s("online_delta"), s("storage_delta"), s("comm_delta"), s("notes")])
    current_row = first_data_row
    for step in steps:
        expansion, formulas = _gs_formula_for_step(step)
        rows.append(
            [
                s(step.component),
                n(step.component_count),
                s(step.step),
                s(expansion),
                s(step.function),
                s(step.args[0] if len(step.args) > 0 else ""),
                s(step.args[1] if len(step.args) > 1 else ""),
                s(step.args[2] if len(step.args) > 2 else ""),
                s(step.args[3] if len(step.args) > 3 else ""),
                s(step.args[4] if len(step.args) > 4 else ""),
                s(step.args[5] if len(step.args) > 5 else ""),
                f(step.per_call.online_bits, formulas[1]),
                f(step.per_call.preproc_storage_bits, formulas[2]),
                f(step.per_call.online_bits * step.component_count, f"=B{current_row}*L{current_row}"),
                f(step.per_call.preproc_storage_bits * step.component_count, f"=B{current_row}*M{current_row}"),
                f(step.per_call.preproc_comm_bits * step.component_count, f"=B{current_row}*({formulas[3].lstrip('=')})"),
                n(step.per_call.online_bits * step.component_count),
                n(step.per_call.preproc_storage_bits * step.component_count),
                n(step.per_call.preproc_comm_bits * step.component_count),
                f(0, f"=N{current_row}-Q{current_row}"),
                f(0, f"=O{current_row}-R{current_row}"),
                f(0, f"=P{current_row}-S{current_row}"),
                s(step.notes),
            ]
        )
        current_row += 1
    rows.append(
        [s("Total")]
        + blank_row(15)
        + [
            f(model.totals.online_bits, f"=SUM(Q{first_data_row}:Q{last_data_row})"),
            f(model.totals.preproc_storage_bits, f"=SUM(R{first_data_row}:R{last_data_row})"),
            f(model.totals.preproc_comm_bits, f"=SUM(S{first_data_row}:S{last_data_row})"),
        ]
        + blank_row(4)
    )
    rows.append(
        blank_row(16)
        + [
            f(model.totals.online_bits / (8 * 10**9), f"=Q{last_data_row + 1}/(8*10^9)"),
            f(model.totals.preproc_storage_bits / (8 * 10**9), f"=R{last_data_row + 1}/(8*10^9)"),
            f(model.totals.preproc_comm_bits / (8 * 10**9), f"=S{last_data_row + 1}/(8*10^9)"),
        ]
        + blank_row(4)
    )
    return rows


def _component_header() -> list[Cell]:
    return [
        s("seq_len"),
        s("truncation_mode"),
        s("linear_mode"),
        s("component"),
        s("count"),
        s("per_call_rounds"),
        s("per_call_online_bits"),
        s("per_call_preproc_storage_bits"),
        s("per_call_preproc_comm_bits"),
        s("total_rounds"),
        s("total_online_bits"),
        s("total_preproc_storage_bits"),
        s("total_preproc_comm_bits"),
        s("notes"),
        s("ring_bits"),
        s("effective_final_layernorm_trunc"),
    ]


def _component_cache_rows(records: list[ComboRecord]) -> list[list[Cell]]:
    rows: list[list[Cell]] = [_component_header()]
    for record in records:
        model = build_combo_model(seq_len=record.seq_len, truncation_mode=record.truncation_mode, linear_mode=record.linear_mode)
        for component in model.rows:
            total = component.total
            rows.append(
                [
                    n(record.seq_len),
                    s(record.truncation_mode),
                    s(record.linear_mode),
                    s(component.component),
                    n(component.count),
                    n(component.per_call.rounds),
                    n(component.per_call.online_bits),
                    n(component.per_call.preproc_storage_bits),
                    n(component.per_call.preproc_comm_bits),
                    n(total.rounds),
                    n(total.online_bits),
                    n(total.preproc_storage_bits),
                    n(total.preproc_comm_bits),
                    s(component.notes),
                    n(record.ring_bits),
                    s(record.final_layernorm_trunc_mode),
                ]
            )
    return rows


def _component_formulas(row_idx: int, component: str) -> tuple[str, str, str, str]:
    seq = cell_ref(row_idx, 1)
    trunc = cell_ref(row_idx, 2)
    linear = cell_ref(row_idx, 3)
    ring = cell_ref(row_idx, 15)
    final_ln = cell_ref(row_idx, 16)
    if component in {"LayerNorm (attn pre)", "LayerNorm (mlp pre)", "Final LayerNorm"}:
        return (
            f'=LayerNorm_rounds({seq},{ring},{trunc},{final_ln},{SELECTED_LAYERNORM_COMPARE_RING_BITS},{SELECTED_LAYERNORM_COMPARE_DIGIT_BITS},1)',
            f'=LayerNorm_online({seq},{ring},{trunc},{final_ln},{SELECTED_LAYERNORM_COMPARE_RING_BITS},{SELECTED_LAYERNORM_COMPARE_DIGIT_BITS},1)',
            f'=LayerNorm_storage({seq},{ring},{trunc},{final_ln},{SELECTED_LAYERNORM_COMPARE_RING_BITS},{SELECTED_LAYERNORM_COMPARE_DIGIT_BITS},1)',
            f'=LayerNorm_comm({seq},{ring},{trunc},{final_ln},{SELECTED_LAYERNORM_COMPARE_RING_BITS},{SELECTED_LAYERNORM_COMPARE_DIGIT_BITS},1)',
        )
    if component == "QKV projection":
        return (
            f'=FixedPrivateLinear_rounds({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{3*HIDDEN_DIM},{seq}*{3*HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_online({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{3*HIDDEN_DIM},{seq}*{3*HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_storage({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{3*HIDDEN_DIM},{seq}*{3*HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_comm({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{3*HIDDEN_DIM},{seq}*{3*HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
        )
    if component == "Attention scores":
        causal = f"{HEADS}*{seq}*({seq}+1)/2"
        return (
            f'=SharedMatMulWithTrunc_rounds({HEADS}*{seq}*{HEAD_DIM},{HEADS}*{HEAD_DIM}*{seq},{causal},{ring},{trunc},{2*FRAC_BITS},{PUBLIC_SCALE_TRUNC_DIGIT_BITS},1)',
            f'=SharedMatMulWithTrunc_online({HEADS}*{seq}*{HEAD_DIM},{HEADS}*{HEAD_DIM}*{seq},{causal},{ring},{trunc},{2*FRAC_BITS},{PUBLIC_SCALE_TRUNC_DIGIT_BITS},1)',
            f'=SharedMatMulWithTrunc_storage({HEADS}*{seq}*{HEAD_DIM},{HEADS}*{HEAD_DIM}*{seq},{causal},{ring},{trunc},{2*FRAC_BITS},{PUBLIC_SCALE_TRUNC_DIGIT_BITS},1)',
            f'=SharedMatMulWithTrunc_comm({HEADS}*{seq}*{HEAD_DIM},{HEADS}*{HEAD_DIM}*{seq},{causal},{ring},{trunc},{2*FRAC_BITS},{PUBLIC_SCALE_TRUNC_DIGIT_BITS},1)',
        )
    if component == "Softmax square":
        return (
            f'=RadixSoftmax_rounds({seq},{ring},{trunc})',
            f'=RadixSoftmax_online({seq},{ring},{trunc})',
            f'=RadixSoftmax_storage({seq},{ring},{trunc})',
            f'=RadixSoftmax_comm({seq},{ring},{trunc})',
        )
    if component == "Attention @ V":
        causal = f"{HEADS}*{seq}*({seq}+1)/2"
        return (
            f'=SharedMatMulWithTrunc_rounds({causal},{HEADS}*{seq}*{HEAD_DIM},{HEADS}*{seq}*{HEAD_DIM},{ring},{trunc},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS},1)',
            f'=SharedMatMulWithTrunc_online({causal},{HEADS}*{seq}*{HEAD_DIM},{HEADS}*{seq}*{HEAD_DIM},{ring},{trunc},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS},1)',
            f'=SharedMatMulWithTrunc_storage({causal},{HEADS}*{seq}*{HEAD_DIM},{HEADS}*{seq}*{HEAD_DIM},{ring},{trunc},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS},1)',
            f'=SharedMatMulWithTrunc_comm({causal},{HEADS}*{seq}*{HEAD_DIM},{HEADS}*{seq}*{HEAD_DIM},{ring},{trunc},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS},1)',
        )
    if component == "Attention output projection":
        return (
            f'=FixedPrivateLinear_rounds({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{HIDDEN_DIM},{seq}*{HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_online({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{HIDDEN_DIM},{seq}*{HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_storage({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{HIDDEN_DIM},{seq}*{HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_comm({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{HIDDEN_DIM},{seq}*{HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
        )
    if component == "MLP up projection":
        return (
            f'=FixedPrivateLinear_rounds({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{FFN_DIM},{seq}*{FFN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_online({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{FFN_DIM},{seq}*{FFN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_storage({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{FFN_DIM},{seq}*{FFN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_comm({seq}*{HIDDEN_DIM},{HIDDEN_DIM}*{FFN_DIM},{seq}*{FFN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
        )
    if component.startswith("GeLU (compare ring "):
        compare_bits = int(component.split("compare ring ", 1)[1].rstrip(")"))
        return (
            f'=GeLU_rounds({seq}*{FFN_DIM},{ring},{trunc},{compare_bits},6)',
            f'=GeLU_online({seq}*{FFN_DIM},{ring},{trunc},{compare_bits},6)',
            f'=GeLU_storage({seq}*{FFN_DIM},{ring},{trunc},{compare_bits},6)',
            f'=GeLU_comm({seq}*{FFN_DIM},{ring},{trunc},{compare_bits},6)',
        )
    if component == "MLP down projection":
        return (
            f'=FixedPrivateLinear_rounds({seq}*{FFN_DIM},{FFN_DIM}*{HIDDEN_DIM},{seq}*{HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_online({seq}*{FFN_DIM},{FFN_DIM}*{HIDDEN_DIM},{seq}*{HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_storage({seq}*{FFN_DIM},{FFN_DIM}*{HIDDEN_DIM},{seq}*{HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_comm({seq}*{FFN_DIM},{FFN_DIM}*{HIDDEN_DIM},{seq}*{HIDDEN_DIM},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
        )
    if component == "LM head":
        return (
            f'=FixedPrivateLinear_rounds({HIDDEN_DIM},{HIDDEN_DIM}*{VOCAB_SIZE},{VOCAB_SIZE},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_online({HIDDEN_DIM},{HIDDEN_DIM}*{VOCAB_SIZE},{VOCAB_SIZE},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_storage({HIDDEN_DIM},{HIDDEN_DIM}*{VOCAB_SIZE},{VOCAB_SIZE},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
            f'=FixedPrivateLinear_comm({HIDDEN_DIM},{HIDDEN_DIM}*{VOCAB_SIZE},{VOCAB_SIZE},{ring},{trunc},{linear},{FRAC_BITS},{PUBLIC_LINEAR_TRUNC_DIGIT_BITS})',
        )
    raise ValueError(f"unsupported component {component}")


def _component_rows(records: list[ComboRecord]) -> list[list[Cell]]:
    rows: list[list[Cell]] = [_component_header()]
    current_row = 2
    for record in records:
        model = build_combo_model(seq_len=record.seq_len, truncation_mode=record.truncation_mode, linear_mode=record.linear_mode)
        for component in model.rows:
            total = component.total
            key_formula = (
                f"'Protocol Breakdown'!$A:$A,A{current_row},"
                f"'Protocol Breakdown'!$B:$B,B{current_row},"
                f"'Protocol Breakdown'!$C:$C,C{current_row},"
                f"'Protocol Breakdown'!$E:$E,D{current_row}"
            )
            rows.append(
                [
                    n(record.seq_len),
                    s(record.truncation_mode),
                    s(record.linear_mode),
                    s(component.component),
                    n(component.count),
                    f(component.per_call.rounds, f"=SUMIFS('Protocol Breakdown'!$O:$O,{key_formula})"),
                    f(component.per_call.online_bits, f"=SUMIFS('Protocol Breakdown'!$P:$P,{key_formula})"),
                    f(component.per_call.preproc_storage_bits, f"=SUMIFS('Protocol Breakdown'!$Q:$Q,{key_formula})"),
                    f(component.per_call.preproc_comm_bits, f"=SUMIFS('Protocol Breakdown'!$R:$R,{key_formula})"),
                    f(total.rounds, f"=SUMIFS('Protocol Breakdown'!$S:$S,{key_formula})"),
                    f(total.online_bits, f"=SUMIFS('Protocol Breakdown'!$T:$T,{key_formula})"),
                    f(total.preproc_storage_bits, f"=SUMIFS('Protocol Breakdown'!$U:$U,{key_formula})"),
                    f(total.preproc_comm_bits, f"=SUMIFS('Protocol Breakdown'!$V:$V,{key_formula})"),
                    s(component.notes),
                    n(record.ring_bits),
                    s(record.final_layernorm_trunc_mode),
                ]
            )
            current_row += 1
    return rows


def _combo_header() -> list[Cell]:
    return [
        s("seq_len"),
        s("truncation_mode"),
        s("linear_mode"),
        s("ring_bits"),
        s("effective_final_layernorm_trunc"),
        s("protocol_rounds"),
        s("protocol_online_bits"),
        s("protocol_preproc_storage_bits"),
        s("protocol_preproc_comm_bits"),
        s("benchmark_rounds"),
        s("benchmark_online_bits"),
        s("benchmark_preproc_storage_bits"),
        s("benchmark_preproc_comm_bits"),
        s("protocol_online_bytes"),
        s("protocol_preproc_storage_bytes"),
        s("protocol_preproc_comm_bytes"),
        s("benchmark_online_bytes"),
        s("benchmark_preproc_storage_bytes"),
        s("benchmark_preproc_comm_bytes"),
    ]


def _combo_rows(records: list[ComboRecord]) -> list[list[Cell]]:
    rows: list[list[Cell]] = [_combo_header()]
    for idx, record in enumerate(records, start=2):
        seq_ref = cell_ref(idx, 1)
        trunc_ref = cell_ref(idx, 2)
        linear_ref = cell_ref(idx, 3)
        protocol_rounds_formula = f"=SUMIFS('Combo Components'!$J:$J,'Combo Components'!$A:$A,{seq_ref},'Combo Components'!$B:$B,{trunc_ref},'Combo Components'!$C:$C,{linear_ref})"
        protocol_online_formula = f"=SUMIFS('Combo Components'!$K:$K,'Combo Components'!$A:$A,{seq_ref},'Combo Components'!$B:$B,{trunc_ref},'Combo Components'!$C:$C,{linear_ref})"
        protocol_storage_formula = f"=SUMIFS('Combo Components'!$L:$L,'Combo Components'!$A:$A,{seq_ref},'Combo Components'!$B:$B,{trunc_ref},'Combo Components'!$C:$C,{linear_ref})"
        protocol_comm_formula = f"=SUMIFS('Combo Components'!$M:$M,'Combo Components'!$A:$A,{seq_ref},'Combo Components'!$B:$B,{trunc_ref},'Combo Components'!$C:$C,{linear_ref})"
        rows.append(
            [
                n(record.seq_len),
                s(record.truncation_mode),
                s(record.linear_mode),
                n(record.ring_bits),
                s(record.final_layernorm_trunc_mode),
                f(record.protocol_rounds, protocol_rounds_formula),
                f(record.protocol_online_bits, protocol_online_formula),
                f(record.protocol_preproc_storage_bits, protocol_storage_formula),
                f(record.protocol_preproc_comm_bits, protocol_comm_formula),
                f(record.benchmark_rounds, f"=F{idx}+1"),
                f(record.benchmark_online_bits, f"=G{idx}+{VOCAB_SIZE}*D{idx}"),
                f(record.protocol_preproc_storage_bits, f"=H{idx}"),
                f(record.protocol_preproc_comm_bits, f"=I{idx}"),
                f(record.protocol_online_bits / 8.0, f"=G{idx}/8"),
                f(record.protocol_preproc_storage_bits / 8.0, f"=H{idx}/8"),
                f(record.protocol_preproc_comm_bits / 8.0, f"=I{idx}/8"),
                f(record.benchmark_online_bits / 8.0, f"=K{idx}/8"),
                f(record.protocol_preproc_storage_bits / 8.0, f"=L{idx}/8"),
                f(record.protocol_preproc_comm_bits / 8.0, f"=M{idx}/8"),
            ]
        )
    return rows


def _summary_metric_row(label: str, value_col: str, cached_value: int, config_rows: dict[str, int], row_idx: int) -> list[Cell]:
    seq_ref = cell_ref(config_rows["seq_len"], 2)
    trunc_ref = cell_ref(config_rows["truncation_mode"], 2)
    linear_ref = cell_ref(config_rows["linear_mode"], 2)
    combo_formula = f"SUMIFS('Combo Totals'!${value_col}:${value_col},'Combo Totals'!$A:$A,{seq_ref},'Combo Totals'!$B:$B,{trunc_ref},'Combo Totals'!$C:$C,{linear_ref})"
    selected_z_map = {
        "F": "'GPT2 128 Breakdown'!$Z$2",
        "G": "'GPT2 128 Breakdown'!$Z$3",
        "H": "'GPT2 128 Breakdown'!$Z$4",
        "I": "'GPT2 128 Breakdown'!$Z$5",
        "J": "'GPT2 128 Breakdown'!$Z$2+1",
        "K": f"'GPT2 128 Breakdown'!$Z$3+{VOCAB_SIZE}*B9",
        "L": "'GPT2 128 Breakdown'!$Z$4",
        "M": "'GPT2 128 Breakdown'!$Z$5",
    }
    selected_64_z_map = {
        "F": "'GPT2 64 Breakdown'!$Z$2",
        "G": "'GPT2 64 Breakdown'!$Z$3",
        "H": "'GPT2 64 Breakdown'!$Z$4",
        "I": "'GPT2 64 Breakdown'!$Z$5",
        "J": "'GPT2 64 Breakdown'!$Z$2+1",
        "K": f"'GPT2 64 Breakdown'!$Z$3+{VOCAB_SIZE}*B9",
        "L": "'GPT2 64 Breakdown'!$Z$4",
        "M": "'GPT2 64 Breakdown'!$Z$5",
    }
    formula = (
        f'=IF(AND({trunc_ref}="local",{linear_ref}="secret_shared"),'
        f'IF({seq_ref}=64,{selected_64_z_map[value_col]},{selected_z_map[value_col]}),'
        f'{combo_formula})'
    )
    gb_cell = s("")
    if value_col in {"G", "H", "I", "K", "L", "M"}:
        gb_cell = f(cached_value / (8 * 10**9), f"=B{row_idx}/(8*10^9)")
    return [s(label), f(cached_value, formula), gb_cell]


def _summary_component_row(row_idx: int, component: str, config_rows: dict[str, int], default_model) -> list[Cell]:
    seq_ref = cell_ref(config_rows["seq_len"], 2)
    trunc_ref = cell_ref(config_rows["truncation_mode"], 2)
    linear_ref = cell_ref(config_rows["linear_mode"], 2)
    component_ref = cell_ref(row_idx, 1)

    def sumifs_formula(col: str) -> str:
        return f"=SUMIFS('Combo Components'!${col}:${col},'Combo Components'!$A:$A,{seq_ref},'Combo Components'!$B:$B,{trunc_ref},'Combo Components'!$C:$C,{linear_ref},'Combo Components'!$D:$D,{component_ref})"

    def selected_formula(col: str, *, count: bool = False) -> str:
        if count:
            return (
                f'=IF(AND({trunc_ref}="local",{linear_ref}="secret_shared"),'
                f'IF({seq_ref}=64,MAXIFS(\'GPT2 64 Breakdown\'!$F:$F,\'GPT2 64 Breakdown\'!$E:$E,{component_ref}),MAXIFS(\'GPT2 128 Breakdown\'!$F:$F,\'GPT2 128 Breakdown\'!$E:$E,{component_ref})),'
                f'MAXIFS(\'Combo Components\'!$E:$E,\'Combo Components\'!$A:$A,{seq_ref},\'Combo Components\'!$B:$B,{trunc_ref},\'Combo Components\'!$C:$C,{linear_ref},\'Combo Components\'!$D:$D,{component_ref}))'
            )
        sheet_col = {"J": "S", "K": "T", "L": "U", "M": "V"}[col]
        return (
            f'=IF(AND({trunc_ref}="local",{linear_ref}="secret_shared"),'
            f'IF({seq_ref}=64,SUMIFS(\'GPT2 64 Breakdown\'!${sheet_col}:${sheet_col},\'GPT2 64 Breakdown\'!$E:$E,{component_ref}),SUMIFS(\'GPT2 128 Breakdown\'!${sheet_col}:${sheet_col},\'GPT2 128 Breakdown\'!$E:$E,{component_ref})),'
            f'SUMIFS(\'Combo Components\'!${col}:${col},\'Combo Components\'!$A:$A,{seq_ref},\'Combo Components\'!$B:$B,{trunc_ref},\'Combo Components\'!$C:$C,{linear_ref},\'Combo Components\'!$D:$D,{component_ref}))'
        )

    row = next(item for item in default_model.rows if item.component == component)
    total = row.total
    return [s(component), f(row.count, selected_formula("E", count=True)), f(total.rounds, selected_formula("J")), f(total.online_bits, selected_formula("K")), f(total.preproc_storage_bits, selected_formula("L")), f(total.preproc_comm_bits, selected_formula("M"))]


def _summary_sheet(records: list[ComboRecord]) -> list[list[Cell]]:
    default_record = next(
        item
        for item in records
        if item.seq_len == ACCOUNTING_DEFAULT_SEQ_LEN
        and item.truncation_mode == ACCOUNTING_DEFAULT_TRUNCATION_MODE
        and item.linear_mode == ACCOUNTING_DEFAULT_LINEAR_MODE
    )
    default_model = build_combo_model(
        seq_len=ACCOUNTING_DEFAULT_SEQ_LEN,
        truncation_mode=ACCOUNTING_DEFAULT_TRUNCATION_MODE,
        linear_mode=ACCOUNTING_DEFAULT_LINEAR_MODE,
    )
    component_names = [row.component for row in default_model.rows]
    rows: list[list[Cell]] = []
    rows.append(section_title_row("Current GPT-2 Protocol Costs"))
    rows.append([s("Interactive summary. The workbook totals are derived from the protocol abstraction library, then aggregated through the component rows below.")])
    rows.append(blank_row(3))
    rows.append([s("Config")])
    rows.append([s("Key"), s("Value"), s("Allowed / Notes")])
    rows.append([s("seq_len"), n(ACCOUNTING_DEFAULT_SEQ_LEN), s("64 or 128")])
    rows.append([s("truncation_mode"), s(ACCOUNTING_DEFAULT_TRUNCATION_MODE), s("exact, probabilistic, local")])
    rows.append([s("linear_mode"), s(ACCOUNTING_DEFAULT_LINEAR_MODE), s("secret_shared, model_owner_preproc (legacy insecure experiment)")])
    rows.append([s("ring_bits"), f(56, '=IF(B7="local",56,52)'), s("56 for local; 52 for exact/probabilistic")])
    rows.append([s("effective_final_layernorm_trunc"), f(0, '=IF(B7="local","probabilistic",B7)'), s("Matches the current benchmark harness behavior")])
    rows.append([s("output_positions"), n(1), s("Current next-token benchmark point")])
    rows.append(blank_row(3))
    rows.append([s("Totals"), s("Value"), s("GB")])
    config_rows = {"seq_len": 6, "truncation_mode": 7, "linear_mode": 8}
    summary_metrics = [
        ("Protocol rounds", "F", default_record.protocol_rounds),
        ("Protocol online bits / party", "G", default_record.protocol_online_bits),
        ("Protocol preproc storage bits / party", "H", default_record.protocol_preproc_storage_bits),
        ("Protocol preproc communication bits / party", "I", default_record.protocol_preproc_comm_bits),
        ("Benchmark rounds", "J", default_record.benchmark_rounds),
        ("Benchmark online bits / party", "K", default_record.benchmark_online_bits),
        ("Benchmark preproc storage bits / party", "L", default_record.protocol_preproc_storage_bits),
        ("Benchmark preproc communication bits / party", "M", default_record.protocol_preproc_comm_bits),
    ]
    for label, value_col, cached_value in summary_metrics:
        rows.append(_summary_metric_row(label, value_col, cached_value, config_rows, len(rows) + 1))
    rows.append(blank_row(6))
    rows.append([s("Active component breakdown")])
    rows.append([s("Component"), s("Count"), s("Rounds"), s("Online bits"), s("Preproc storage bits"), s("Preproc communication bits")])
    for component in component_names:
        rows.append(_summary_component_row(len(rows) + 1, component, config_rows, default_model))
    return rows


def _notes_sheet(records: list[ComboRecord]) -> list[list[Cell]]:
    rows: list[list[Cell]] = []
    rows.append(section_title_row("Notes"))
    rows.append([s("The workbook is now driven by the Protocol Breakdown sheet: primitive and composed protocol steps are instantiated per supported GPT-2 configuration, Combo Components sums those step rows by component, Combo Totals sums components, and Summary selects a configuration interactively.")])
    rows.append([s("The Abstraction Library sheet is intentionally concise and paper-facing: alias rows and bookkeeping-only helper rows are hidden there even though the selected-point breakdown sheets still expose the instantiated algebra actually being summed.")])
    rows.append([s("The Formula Playground sheet gives editable Google-Sheets-friendly rows for the main primitives and selected composed helpers. Its metric cells use direct formulas only, not custom named functions or Excel LAMBDA formulas.")])
    rows.append([s("For direct paper-point inspection, use the dedicated selected-point GPT2 breakdown sheets driven by the shared paper registry.")])
    rows.append([s("The BERT sheets are generated from the same primitive formula library and use the BERT dimensions and timing cases from the shared paper registry.")])
    rows.append([s("For portability, the active calculation path uses standard spreadsheet formulas only. The Abstraction Library remains the semantic catalog of the primitives, while the Protocol Breakdown sheet is the formula-driven instantiated source of truth.")])
    rows.append([s("Protocol totals exclude the final logits reveal. Benchmark totals add one next-token reveal of 50,257 logits at the selected ring width.")])
    rows.append([s("Preprocessing storage is logical bits per party and includes every object consumed during the online phase plus transient generic triples consumed while generating subset-products tables.")])
    rows.append([s("Preprocessing communication is protocol communication sent per party under the current accounting rule: charge every transfer needed to materialize preprocessing except generic Beaver triples, matrix triples, shared random integers / values, and shared random bits.")])
    rows.append([s("In the strict `secret_shared` fixed-weight linear path, the parties open the masked right operand offline, cache the derived base term, and then open only the left operand online. This preserves total protocol communication while shifting the fixed-weight linear split from online communication into offline communication and storage.")])
    rows.append([s("The small-domain interval table variant is included because it appears in the paper abstraction, but the selected GPT-2 path mainly uses interval selection with one masked opening reused across thresholds plus dedicated lookup helpers.")])
    rows.append(blank_row(2))
    rows.append([s("Supported truncation modes"), s(", ".join(TRUNCATION_MODES))])
    rows.append([s("Supported linear modes"), s(", ".join(LINEAR_MODES))])
    rows.append([s("Validated combo rows"), n(len(records))])
    return rows


def build_workbook(path: Path = CURRENT_WORKBOOK_PATH) -> Path:
    records = _combo_records()
    bert_records = _bert_records()
    selected_seq_lens = tuple(int(value) for value in ACCOUNTING_SELECTED_BREAKDOWN_SEQ_LENS)
    bert_record_by_preset = {
        record.preset: record
        for record in bert_records
        if record.truncation_mode == ACCOUNTING_DEFAULT_TRUNCATION_MODE
    }
    sheets = {
        "Summary": _summary_sheet(records),
        "BERT Summary": _bert_summary_sheet(bert_records),
        "Abstraction Library": _library_sheet(),
        "Formula Playground": _playground_rows(),
        "Protocol Breakdown": _protocol_breakdown_rows(),
        "GPT2 64 Breakdown": _selected_point_breakdown_rows(selected_seq_lens[0], ACCOUNTING_DEFAULT_TRUNCATION_MODE, ACCOUNTING_DEFAULT_LINEAR_MODE),
        "GPT2 128 Breakdown": _selected_point_breakdown_rows(selected_seq_lens[1], ACCOUNTING_DEFAULT_TRUNCATION_MODE, ACCOUNTING_DEFAULT_LINEAR_MODE),
        "BERT Base Breakdown": _selected_bert_breakdown_rows(bert_record_by_preset["bert-base"]),
        "BERT Large Breakdown": _selected_bert_breakdown_rows(bert_record_by_preset["bert-large"]),
        "GPT2 Manual Audit": _gpt2_manual_audit_rows(selected_seq_lens[1], ACCOUNTING_DEFAULT_TRUNCATION_MODE, ACCOUNTING_DEFAULT_LINEAR_MODE),
        "BERT Breakdown": _bert_breakdown_rows(bert_records),
        "BERT Totals": _bert_totals_rows(bert_records),
        "BERT Components": _bert_component_rows(bert_records),
        "Combo Totals": _combo_rows(records),
        "Combo Components": _component_rows(records),
        "Notes": _notes_sheet(records),
    }
    _write_workbook(Path(path), sheets, BLOCKS)
    return Path(path)


def main() -> None:
    path = build_workbook()
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
