from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_exploration.build_current_protocol_cost_workbook import build_workbook
from research_exploration.current_protocol_cost_workbook_model import VOCAB_SIZE, build_bert_encoder_model, build_combo_model, get_bert_preset
from real_mpc_code.paper_registry import (
    ACCOUNTING_BERT_TRUNCATION_MODES,
    ACCOUNTING_DEFAULT_LINEAR_MODE,
    ACCOUNTING_DEFAULT_TRUNCATION_MODE,
    APPROVED_BERT_PRESETS,
)


NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
ACTIVE_FORMULA_SHEETS = (
    "Protocol Breakdown",
    "GPT2 64 Breakdown",
    "GPT2 128 Breakdown",
    "BERT Base Breakdown",
    "BERT Large Breakdown",
    "BERT Breakdown",
    "BERT Components",
    "BERT Totals",
    "BERT Summary",
    "Combo Components",
    "Combo Totals",
    "Summary",
)
MANUAL_AUDIT_SHEET = "GPT2 Manual Audit"
GOOGLE_SHEETS_FUNCTIONS = ROOT / "research_exploration" / "section4_google_sheets_cost_functions.gs"
EXCEL_BUILTINS = {
    "ABS",
    "AND",
    "CHOOSE",
    "IF",
    "LOG",
    "MAX",
    "MIN",
    "NA",
    "OR",
    "ROUNDUP",
    "SUM",
    "SUMIFS",
}


def _sheet_cells(path: Path, sheet_name: str) -> dict[str, tuple[str | None, str | None, str | None]]:
    with ZipFile(path) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        rid = None
        for sheet in wb.find(f"{NS}sheets"):
            if sheet.attrib["name"] == sheet_name:
                rid = sheet.attrib[f"{REL_NS}id"]
                break
        if rid is None:
            raise KeyError(f"missing sheet {sheet_name}")
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root:
                shared_strings.append("".join((t.text or "") for t in si.iter(f"{NS}t")))
        sheet_xml = ET.fromstring(zf.read("xl/" + rel_map[rid]))
        out: dict[str, tuple[str | None, str | None, str | None]] = {}
        for cell in sheet_xml.iter(f"{NS}c"):
            ref = cell.attrib["r"]
            cell_type = cell.attrib.get("t")
            formula = cell.find(f"{NS}f")
            value = cell.find(f"{NS}v")
            inline = None
            if cell_type == "inlineStr":
                inline = "".join((t.text or "") for t in cell.iter(f"{NS}t"))
            elif cell_type == "s" and value is not None:
                inline = shared_strings[int(value.text)]
            out[ref] = (cell_type, inline if inline is not None else (value.text if value is not None else None), formula.text if formula is not None else None)
        return out


def _defined_names(path: Path) -> set[str]:
    with ZipFile(path) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        defined = wb.find(f"{NS}definedNames")
        if defined is None:
            return set()
        return {node.attrib["name"] for node in defined.findall(f"{NS}definedName")}


def _sheet_formulas(path: Path, sheet_name: str) -> list[str]:
    with ZipFile(path) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        rid = None
        for sheet in wb.find(f"{NS}sheets"):
            if sheet.attrib["name"] == sheet_name:
                rid = sheet.attrib[f"{REL_NS}id"]
                break
        if rid is None:
            raise KeyError(f"missing sheet {sheet_name}")
        sheet_xml = ET.fromstring(zf.read("xl/" + rel_map[rid]))
        formulas: list[str] = []
        for cell in sheet_xml.iter(f"{NS}c"):
            formula = cell.find(f"{NS}f")
            if formula is not None and formula.text is not None:
                formulas.append(formula.text)
        return formulas


def _assert_no_defined_name_calls(path: Path, sheet_name: str, names: set[str]) -> None:
    formulas = _sheet_formulas(path, sheet_name)
    leaked: list[str] = []
    for formula in formulas:
        for name in names:
            if f"{name}(" in formula:
                leaked.append(formula)
                break
    if leaked:
        raise AssertionError(f"{sheet_name} still depends on defined-name formulas: {leaked[:3]}")


def _assert_equal(actual, expected, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected}, got {actual}")


def _google_sheets_function_names(path: Path) -> set[str]:
    return set(re.findall(r"function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", path.read_text()))


def _formula_call_names(formulas: list[str]) -> set[str]:
    out: set[str] = set()
    for formula in formulas:
        for name in re.findall(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*\(", formula):
            if name.startswith("_xlfn") or name.startswith("_xlpm"):
                continue
            out.add(name)
    return out


def _assert_manual_audit_google_sheets_compatible(path: Path) -> dict[str, object]:
    cells = _sheet_cells(path, MANUAL_AUDIT_SHEET)
    functions = _google_sheets_function_names(GOOGLE_SHEETS_FUNCTIONS)
    formulas = _sheet_formulas(path, MANUAL_AUDIT_SHEET)
    calls = _formula_call_names(formulas)
    missing = sorted(calls - EXCEL_BUILTINS - functions)
    if missing:
        raise AssertionError(f"{MANUAL_AUDIT_SHEET} calls functions missing from {GOOGLE_SHEETS_FUNCTIONS.name}: {missing}")

    checked_delta_rows = 0
    nonzero: list[tuple[int, list[str | None]]] = []
    for row in range(1, 1000):
        refs = [f"{col}{row}" for col in ("T", "U", "V")]
        if not any(ref in cells for ref in refs):
            continue
        values = [cells.get(ref, (None, None, None))[1] for ref in refs]
        try:
            numeric = [int(float(value)) for value in values]
        except (TypeError, ValueError):
            continue
        checked_delta_rows += 1
        if any(numeric):
            nonzero.append((row, values))
    if nonzero:
        raise AssertionError(f"{MANUAL_AUDIT_SHEET} has nonzero cached deltas: {nonzero[:10]}")
    return {
        "manual_audit_delta_rows": checked_delta_rows,
        "manual_audit_custom_functions": sorted(calls - EXCEL_BUILTINS),
    }


def main() -> None:
    workbook_path = build_workbook()
    combo_cells = _sheet_cells(workbook_path, "Combo Totals")
    bert_cells = _sheet_cells(workbook_path, "BERT Totals")
    bert_selected_sheets = {
        "bert-base": _sheet_cells(workbook_path, "BERT Base Breakdown"),
        "bert-large": _sheet_cells(workbook_path, "BERT Large Breakdown"),
    }
    summary_cells = _sheet_cells(workbook_path, "Summary")
    names = _defined_names(workbook_path)
    if names:
        raise AssertionError(f"workbook should not carry Excel-only defined names anymore: {sorted(names)[:10]}")
    for sheet_name in ACTIVE_FORMULA_SHEETS:
        _assert_no_defined_name_calls(workbook_path, sheet_name, names)

    row = 2
    for seq_len in (64, 128):
        for truncation_mode in ("exact", "probabilistic", "local"):
            for linear_mode in ("secret_shared", "model_owner_preproc"):
                model = build_combo_model(
                    seq_len=seq_len,
                    truncation_mode=truncation_mode,
                    linear_mode=linear_mode,
                )
                expected = {
                    "A": str(seq_len),
                    "B": truncation_mode,
                    "C": linear_mode,
                    "D": str(model.ring_bits),
                    "E": model.layernorm_final_trunc_mode,
                    "F": str(model.totals.rounds),
                    "G": str(model.totals.online_bits),
                    "H": str(model.totals.preproc_storage_bits),
                    "I": str(model.totals.preproc_comm_bits),
                    "J": str(model.totals.rounds + 1),
                    "K": str(model.totals.online_bits + VOCAB_SIZE * model.ring_bits),
                    "L": str(model.totals.preproc_storage_bits),
                    "M": str(model.totals.preproc_comm_bits),
                }
                for col, expected_value in expected.items():
                    ref = f"{col}{row}"
                    cell_type, value, formula = combo_cells[ref]
                    _assert_equal(value, expected_value, f"{ref} cached value")
                    if col in {"F", "G", "H", "I", "J", "K", "L", "M"} and formula is None:
                        raise AssertionError(f"{ref} is missing its workbook formula")
                row += 1

    bert_row = 2
    validated_bert_rows = 0
    for preset in APPROVED_BERT_PRESETS:
        for truncation_mode in ACCOUNTING_BERT_TRUNCATION_MODES:
            model = build_bert_encoder_model(
                preset=preset,
                seq_len=128,
                truncation_mode=truncation_mode,
                linear_mode=ACCOUNTING_DEFAULT_LINEAR_MODE,
            )
            expected = {
                "A": model.preset,
                "B": str(model.seq_len),
                "C": model.truncation_mode,
                "D": model.linear_mode,
                "E": str(model.ring_bits),
                "F": model.layernorm_final_trunc_mode,
                "G": str(model.totals.rounds),
                "H": str(model.totals.online_bits),
                "I": str(model.totals.preproc_storage_bits),
                "J": str(model.totals.preproc_comm_bits),
                "K": str(model.totals.rounds + 1),
                "L": str(model.totals.online_bits + int(get_bert_preset(model.preset).hidden_size) * model.ring_bits),
                "M": str(model.totals.preproc_storage_bits),
                "N": str(model.totals.preproc_comm_bits),
            }
            for col, expected_value in expected.items():
                ref = f"{col}{bert_row}"
                cell_type, value, formula = bert_cells[ref]
                _assert_equal(value, expected_value, f"{ref} cached BERT value")
                if col in {"G", "H", "I", "J", "K", "L", "M", "N"} and formula is None:
                    raise AssertionError(f"{ref} is missing its BERT workbook formula")
            if truncation_mode == ACCOUNTING_DEFAULT_TRUNCATION_MODE:
                selected_cells = bert_selected_sheets[model.preset]
                selected_expectations = {
                    "AA2": str(model.totals.rounds),
                    "AA3": str(model.totals.online_bits),
                    "AA4": str(model.totals.preproc_storage_bits),
                    "AA5": str(model.totals.preproc_comm_bits),
                }
                for ref, expected_value in selected_expectations.items():
                    cell_type, value, formula = selected_cells[ref]
                    _assert_equal(value, expected_value, f"{ref} cached selected BERT value")
                    if formula is None:
                        raise AssertionError(f"{ref} is missing its selected BERT workbook formula")
            bert_row += 1
            validated_bert_rows += 1

    default_model = build_combo_model(seq_len=128, truncation_mode="local", linear_mode="secret_shared")
    summary_expectations = {
        "B14": str(default_model.totals.rounds),
        "B15": str(default_model.totals.online_bits),
        "B16": str(default_model.totals.preproc_storage_bits),
        "B17": str(default_model.totals.preproc_comm_bits),
        "B18": str(default_model.totals.rounds + 1),
        "B19": str(default_model.totals.online_bits + VOCAB_SIZE * default_model.ring_bits),
        "B20": str(default_model.totals.preproc_storage_bits),
        "B21": str(default_model.totals.preproc_comm_bits),
    }
    for ref, expected_value in summary_expectations.items():
        cell_type, value, formula = summary_cells[ref]
        _assert_equal(value, expected_value, f"{ref} cached value")
        if formula is None:
            raise AssertionError(f"{ref} is missing its workbook formula")

    manual_audit = _assert_manual_audit_google_sheets_compatible(workbook_path)
    report = {
        "workbook": str(workbook_path),
        "validated_combo_rows": 12,
        "validated_bert_rows": validated_bert_rows,
        "active_formula_sheets": list(ACTIVE_FORMULA_SHEETS),
        "defined_name_count": 0,
        **manual_audit,
        "default_summary": {
            "seq_len": 128,
            "truncation_mode": "local",
            "linear_mode": "secret_shared",
            "benchmark_online_bits": int(summary_expectations["B19"]),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
