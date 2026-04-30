from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from xml.etree import ElementTree as ET


def col_letter(index: int) -> str:
    out: list[str] = []
    current = int(index)
    while current > 0:
        current, rem = divmod(current - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def cell_ref(row: int, col: int) -> str:
    return f"{col_letter(col)}{row}"


@dataclass
class Cell:
    kind: str
    value: str | int | float
    formula: str | None = None


def s(value: str) -> Cell:
    return Cell("str", value)


def n(value: int | float) -> Cell:
    return Cell("num", value)


def f(value: int | float, formula: str) -> Cell:
    return Cell("formula", value, formula)


def section_title_row(title: str) -> list[Cell]:
    return [s(title)]


def blank_row(width: int = 1) -> list[Cell]:
    return [s("") for _ in range(int(width))]


def write_sheet_xml(rows: list[list[Cell]]) -> bytes:
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    root = ET.Element("worksheet", xmlns=ns)
    sheet_data = ET.SubElement(root, "sheetData")
    for row_idx, row in enumerate(rows, start=1):
        row_el = ET.SubElement(sheet_data, "row", r=str(row_idx))
        for col_idx, cell in enumerate(row, start=1):
            if cell.kind == "str" and cell.value == "":
                continue
            c = ET.SubElement(row_el, "c", r=cell_ref(row_idx, col_idx))
            if cell.kind == "str":
                c.set("t", "inlineStr")
                is_el = ET.SubElement(c, "is")
                t_el = ET.SubElement(is_el, "t")
                t_el.text = str(cell.value)
            elif cell.kind == "num":
                ET.SubElement(c, "v").text = str(cell.value)
            elif cell.kind == "formula":
                ET.SubElement(c, "f").text = str(cell.formula).lstrip("=")
                ET.SubElement(c, "v").text = str(cell.value)
            else:
                raise ValueError(f"unknown cell kind {cell.kind}")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def workbook_rels_xml(sheet_count: int) -> bytes:
    ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    root = ET.Element("Relationships", xmlns=ns)
    for idx in range(1, int(sheet_count) + 1):
        ET.SubElement(
            root,
            "Relationship",
            Id=f"rId{idx}",
            Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
            Target=f"worksheets/sheet{idx}.xml",
        )
    ET.SubElement(
        root,
        "Relationship",
        Id=f"rId{int(sheet_count) + 1}",
        Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles",
        Target="styles.xml",
    )
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def root_rels_xml() -> bytes:
    ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    root = ET.Element("Relationships", xmlns=ns)
    ET.SubElement(
        root,
        "Relationship",
        Id="rId1",
        Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
        Target="xl/workbook.xml",
    )
    ET.SubElement(
        root,
        "Relationship",
        Id="rId2",
        Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties",
        Target="docProps/core.xml",
    )
    ET.SubElement(
        root,
        "Relationship",
        Id="rId3",
        Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties",
        Target="docProps/app.xml",
    )
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def content_types_xml(sheet_count: int) -> bytes:
    ns = "http://schemas.openxmlformats.org/package/2006/content-types"
    root = ET.Element("Types", xmlns=ns)
    ET.SubElement(
        root,
        "Default",
        Extension="rels",
        ContentType="application/vnd.openxmlformats-package.relationships+xml",
    )
    ET.SubElement(root, "Default", Extension="xml", ContentType="application/xml")
    ET.SubElement(
        root,
        "Override",
        PartName="/xl/workbook.xml",
        ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
    )
    ET.SubElement(
        root,
        "Override",
        PartName="/xl/styles.xml",
        ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml",
    )
    ET.SubElement(
        root,
        "Override",
        PartName="/docProps/core.xml",
        ContentType="application/vnd.openxmlformats-package.core-properties+xml",
    )
    ET.SubElement(
        root,
        "Override",
        PartName="/docProps/app.xml",
        ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml",
    )
    for idx in range(1, int(sheet_count) + 1):
        ET.SubElement(
            root,
            "Override",
            PartName=f"/xl/worksheets/sheet{idx}.xml",
            ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml",
        )
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def styles_xml() -> bytes:
    xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="1">
    <font><sz val="11"/><color theme="1"/><name val="Calibri"/><family val="2"/></font>
  </fonts>
  <fills count="2">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
  </fills>
  <borders count="1">
    <border><left/><right/><top/><bottom/><diagonal/></border>
  </borders>
  <cellStyleXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0"/>
  </cellStyleXfs>
  <cellXfs count="1">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
  </cellXfs>
  <cellStyles count="1">
    <cellStyle name="Normal" xfId="0" builtinId="0"/>
  </cellStyles>
</styleSheet>
"""
    return xml.encode("utf-8")


def core_xml() -> bytes:
    ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>Nonlinearity MPC Cost Workbook</dc:title>
  <dc:creator>Codex</dc:creator>
  <cp:lastModifiedBy>Codex</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{ts}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{ts}</dcterms:modified>
</cp:coreProperties>
"""
    return xml.encode("utf-8")


def app_xml(sheet_names: list[str]) -> bytes:
    titles = "".join(f"<vt:lpstr>{name}</vt:lpstr>" for name in sheet_names)
    xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Codex</Application>
  <HeadingPairs>
    <vt:vector size="2" baseType="variant">
      <vt:variant><vt:lpstr>Worksheets</vt:lpstr></vt:variant>
      <vt:variant><vt:i4>{len(sheet_names)}</vt:i4></vt:variant>
    </vt:vector>
  </HeadingPairs>
  <TitlesOfParts>
    <vt:vector size="{len(sheet_names)}" baseType="lpstr">{titles}</vt:vector>
  </TitlesOfParts>
</Properties>
"""
    return xml.encode("utf-8")
