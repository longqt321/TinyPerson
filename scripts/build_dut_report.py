#!/usr/bin/env python3
"""Build a DUT-formatted academic report (.docx and .pdf) from a Markdown source file.

All report content, cover metadata, and abbreviation entries are read from the Markdown
file (YAML frontmatter + Markdown body). This script is strictly responsible for
document structure, DUT QĐ 209/QĐ-ĐHBK styling, AST parsing, Word OMML math,
synchronized numbering, internal clickable navigation, and PDF export.
"""

from __future__ import annotations

import argparse
import copy
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import frontmatter
import roman
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree
from markdown_it import MarkdownIt
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MD_PATH = ROOT_DIR / "docs/report/course_report_vi.md"
DEFAULT_TEMPLATE_PATH = ROOT_DIR / "docs/report/templates/dut_reference.docx"
BUILD_TIMESTAMP = datetime(2000, 1, 1, tzinfo=UTC)
SOURCE_DATE_EPOCH = "946684800"

FONT = "Times New Roman"
BODY = Pt(13)
LINE = 1.3
H1 = Pt(14)
H2 = Pt(13)
H3 = Pt(13)
CAPTION = Pt(13)
TABLE_TXT = Pt(11.5)

CAP_FIG_RE = re.compile(r"^(?:\*\*)?Hình\s+((?:\d+|[A-Z])\.\d+)\s*[:—–.-]\s*(.+?)(?:\*\*)?$")
CAP_TAB_RE = re.compile(r"^(?:\*\*)?Bảng\s+((?:\d+|[A-Z])\.\d+)\s*[:—–.-]\s*(.+?)(?:\*\*)?$")
DISPLAY_EQ_RE = re.compile(r"^\$\$(.*?)\$\$(?:\s*\(([\d.]+)\))?\s*$", re.DOTALL)


class ReportMetadata:
    def __init__(
        self,
        *,
        university: str = "",
        institution: str = "",
        faculty: str = "",
        report_type: str = "BÁO CÁO ĐỒ ÁN MÔN HỌC",
        major: str = "",
        logo: str = "",
        title: str = "",
        short_title: str = "",
        course: str = "",
        academic_year: str = "",
        advisor: str = "",
        students: list[str] | None = None,
        location_date: str = "",
        keywords: str = "",
        abbreviations: list[tuple[str, str]] | None = None,
    ) -> None:
        self.university = university
        self.institution = institution
        self.faculty = faculty
        self.report_type = report_type
        self.major = major
        self.logo = logo
        self.title = title
        self.short_title = short_title
        self.course = course
        self.academic_year = academic_year
        self.advisor = advisor
        self.students = students or []
        self.location_date = location_date
        self.keywords = keywords
        self.abbreviations = abbreviations or []

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReportMetadata:
        raw_abbr = data.get("abbreviations") or []
        abbrs: list[tuple[str, str]] = []
        for item in raw_abbr:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                abbrs.append((str(item[0]), str(item[1])))
            elif isinstance(item, dict):
                for k, v in item.items():
                    abbrs.append((str(k), str(v)))
        return cls(
            university=str(data.get("university", "")),
            institution=str(data.get("institution", "")),
            faculty=str(data.get("faculty", "")),
            report_type=str(data.get("report_type", "BÁO CÁO ĐỒ ÁN MÔN HỌC")),
            major=str(data.get("major", "")),
            logo=str(data.get("logo", "")),
            title=str(data.get("title", "")),
            short_title=str(data.get("short_title", data.get("title", ""))),
            course=str(data.get("course", "")),
            academic_year=str(data.get("academic_year", "")),
            advisor=str(data.get("advisor", "")),
            students=[str(s) for s in (data.get("students") or [])],
            location_date=str(data.get("location_date", "")),
            keywords=str(data.get("keywords", "")),
            abbreviations=abbrs,
        )


# ---------------------------------------------------------------------------
# Batch Pandoc LaTeX -> Native Word OMML converter
# ---------------------------------------------------------------------------

def build_omml_cache(md_text: str) -> dict[str, etree._Element]:
    """Convert every unique inline `$...$` and display `$$...$$` formula in md_text into `m:oMath`."""
    display_pattern = r"^\$\$(.*?)\$\$(?:[ \t]*\([\d.]+\))?[ \t]*$"
    display_flags = re.MULTILINE | re.DOTALL
    display_exprs = [m.group(1).strip() for m in re.finditer(display_pattern, md_text, display_flags)]
    cleaned = re.sub(display_pattern, "", md_text, flags=display_flags)
    inline_exprs = [m.group(1).strip() for m in re.finditer(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", cleaned)]

    unique: list[str] = []
    seen: set[str] = set()
    for expr in display_exprs + inline_exprs:
        norm = re.sub(r"\\tag\{[^}]*\}", "", expr).strip()
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(norm)

    if not unique:
        return {}

    probe_md = "\n\n".join(f"EQMARK_{idx}_START ${expr}$ EQMARK_{idx}_END" for idx, expr in enumerate(unique)) + "\n"
    with tempfile.TemporaryDirectory(prefix="dut-omml-") as tmp:
        out_docx = Path(tmp) / "omml_bank.docx"
        subprocess.run(
            ["pandoc", "-f", "markdown+tex_math_dollars", "-t", "docx", "-o", str(out_docx)],
            input=probe_md.encode("utf-8"),
            check=True,
        )
        with zipfile.ZipFile(out_docx) as zf:
            xml_bytes = zf.read("word/document.xml")

    root = etree.fromstring(xml_bytes)
    ns = {
        "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
        "m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
    }
    cache: dict[str, etree._Element] = {}
    for p in root.findall(".//w:body/w:p", ns):
        full_txt = "".join(t.text or "" for t in p.findall(".//w:t", ns))
        m_idx = re.search(r"EQMARK_(\d+)_START", full_txt)
        omath = p.find(".//m:oMath", ns)
        if m_idx is not None and omath is not None:
            cache[unique[int(m_idx.group(1))]] = copy.deepcopy(omath)
    return cache


# ---------------------------------------------------------------------------
# Low-level OpenXML formatting & navigation helpers
# ---------------------------------------------------------------------------

BLACK = RGBColor(0, 0, 0)


def _strip_theme_attrs(r_pr) -> None:
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is not None:
        for attr in ("asciiTheme", "hAnsiTheme", "cstheme", "eastAsiaTheme"):
            r_fonts.attrib.pop(qn(f"w:{attr}"), None)
    color = r_pr.find(qn("w:color"))
    if color is not None:
        for attr in ("themeColor", "themeShade", "themeTint"):
            color.attrib.pop(qn(f"w:{attr}"), None)


def set_font(run, size=BODY, bold: bool = False, italic: bool = False, font_name: str = FONT) -> None:
    run.font.name = font_name
    run.font.size = size
    run.font.color.rgb = BLACK
    run.bold = bold
    run.italic = italic
    r_pr = run._element.get_or_add_rPr()
    _strip_theme_attrs(r_pr)
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        r_fonts.set(qn(f"w:{attr}"), font_name)


def append_omml(paragraph, expr: str, omml_cache: dict[str, etree._Element], size=BODY) -> None:
    norm = re.sub(r"\\tag\{[^}]*\}", "", expr).strip()
    omath = omml_cache.get(norm)
    if omath is not None:
        cloned = copy.deepcopy(omath)
        sz_val = str(int(size.pt * 2))
        for rpr in cloned.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rPr"):
            for tag in ("sz", "szCs"):
                el = rpr.find(qn(f"w:{tag}"))
                if el is None:
                    el = OxmlElement(f"w:{tag}")
                    rpr.append(el)
                el.set(qn("w:val"), sz_val)
        paragraph._p.append(cloned)
    else:
        r = paragraph.add_run(expr)
        set_font(r, size=size, italic=True)


def add_rich_runs(
    paragraph,
    text: str,
    omml_cache: dict[str, etree._Element],
    *,
    size=BODY,
    bold: bool = False,
    italic: bool = False,
) -> None:
    """Parse inline **bold**, *italic*, `code`, and $LaTeX$ into styled Word runs + OMML."""
    token_re = re.compile(
        r"(\$\$.*?\$\$|\$[^$\n]+?\$|\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`\n]+`|\[[^\]]+\]\([^)]+\))"
    )
    for part in token_re.split(text):
        if not part:
            continue
        if part.startswith("$$") and part.endswith("$$") and len(part) > 4:
            append_omml(paragraph, part[2:-2], omml_cache, size=size)
        elif part.startswith("$") and part.endswith("$") and len(part) > 2:
            append_omml(paragraph, part[1:-1], omml_cache, size=size)
        elif part.startswith("**") and part.endswith("**"):
            add_rich_runs(paragraph, part[2:-2], omml_cache, size=size, bold=True, italic=italic)
        elif part.startswith("*") and part.endswith("*"):
            add_rich_runs(paragraph, part[1:-1], omml_cache, size=size, bold=bold, italic=True)
        elif part.startswith("`") and part.endswith("`"):
            r = paragraph.add_run(part[1:-1])
            set_font(r, size=size, bold=bold, italic=italic)
        elif part.startswith("[") and "](" in part and part.endswith(")"):
            label = part[1 : part.index("](")]
            r = paragraph.add_run(label)
            set_font(r, size=size, bold=bold, italic=italic)
        else:
            r = paragraph.add_run(part)
            set_font(r, size=size, bold=bold, italic=italic)


def para(
    doc,
    text: str = "",
    omml_cache: dict[str, etree._Element] | None = None,
    *,
    size=BODY,
    bold: bool = False,
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before=None,
    space_after=None,
    line: float = LINE,
    indent=None,
    style_name: str | None = None,
):
    p = doc.add_paragraph(style=style_name) if style_name else doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(0) if space_before is None else space_before
    pf.space_after = Pt(6) if space_after is None else space_after
    pf.line_spacing = line
    if indent:
        pf.first_line_indent = indent
    if text:
        add_rich_runs(p, text, omml_cache or {}, size=size, bold=bold, italic=italic)
    return p


def heading_anchor(index: int) -> str:
    return f"heading_{index:04d}"


def caption_anchor(kind: str, number: str) -> str:
    prefix = "figure" if kind == "Hình" else "table"
    return f"{prefix}_{number.replace('.', '_')}"


def caption_bookmark_id(kind: str, number: str) -> int:
    major_str, minor_str = number.split(".", maxsplit=1)
    major = int(major_str) if major_str.isdigit() else (100 + ord(major_str.upper()))
    return (100000 if kind == "Hình" else 200000) + major * 1000 + int(minor_str)


def add_bookmark(paragraph, name: str, bookmark_id: int) -> None:
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bookmark_id))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bookmark_id))
    p_pr = paragraph._p.pPr
    paragraph._p.insert(1 if p_pr is not None else 0, start)
    paragraph._p.append(end)


def wrap_paragraph_as_hyperlink(paragraph, anchor: str) -> None:
    """Wrap all runs and math nodes inside a paragraph into a single clickable internal hyperlink."""
    p_el = paragraph._p
    p_pr = p_el.pPr
    children = [child for child in list(p_el) if child is not p_pr]
    if not children:
        return

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("w:anchor"), anchor)
    hyperlink.set(qn("w:history"), "1")
    for child in children:
        if child.tag == qn("w:r"):
            r_pr = child.find(qn("w:rPr"))
            if r_pr is None:
                r_pr = OxmlElement("w:rPr")
                child.insert(0, r_pr)
            if r_pr.find(qn("w:color")) is None:
                color = OxmlElement("w:color")
                color.set(qn("w:val"), "000000")
                r_pr.append(color)
            if r_pr.find(qn("w:u")) is None:
                underline = OxmlElement("w:u")
                underline.set(qn("w:val"), "none")
                r_pr.append(underline)
        p_el.remove(child)
        hyperlink.append(child)
    p_el.append(hyperlink)


def configure_styles(doc) -> None:
    """Ensure DUT QĐ 209/QĐ-ĐHBK styles, black color, and outline levels are enforced."""
    for s_name in ("Normal", "Heading 1", "Heading 2", "Heading 3", "Caption", "Title", "Subtitle"):
        if s_name not in doc.styles:
            continue
        st = doc.styles[s_name]
        if hasattr(st, "font"):
            st.font.name = FONT
            st.font.color.rgb = BLACK
            r_pr = st.element.get_or_add_rPr()
            _strip_theme_attrs(r_pr)
            r_fonts = r_pr.find(qn("w:rFonts"))
            if r_fonts is None:
                r_fonts = OxmlElement("w:rFonts")
                r_pr.append(r_fonts)
            for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
                r_fonts.set(qn(f"w:{attr}"), FONT)

    normal = doc.styles["Normal"]
    normal.font.size = BODY
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = LINE

    for style_name, outline_level, size, bold, italic, sp_b, sp_a in (
        ("Heading 1", 0, H1, True, False, Pt(12), Pt(12)),
        ("Heading 2", 1, H2, True, False, Pt(12), Pt(6)),
        ("Heading 3", 2, H3, True, True, Pt(10), Pt(4)),
    ):
        style = doc.styles[style_name]
        style.font.size = size
        style.font.bold = bold
        style.font.italic = italic
        style.paragraph_format.space_before = sp_b
        style.paragraph_format.space_after = sp_a
        style.paragraph_format.line_spacing = 1.2
        style.paragraph_format.keep_with_next = True
        if style_name == "Heading 1":
            style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_pr = style.element.get_or_add_pPr()
        for existing in p_pr.findall(qn("w:outlineLvl")):
            p_pr.remove(existing)
        outline = OxmlElement("w:outlineLvl")
        outline.set(qn("w:val"), str(outline_level))
        p_pr.append(outline)


configure_heading_styles = configure_styles


def ensure_reference_template(template_path: Path) -> Path:
    """Create or refresh the reusable DUT reference .docx template with enforced styles."""
    template_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document(str(template_path)) if template_path.is_file() else Document()
    configure_styles(doc)
    doc.save(str(template_path))
    return template_path


def normalize_docx_zip(path: Path) -> None:
    normalized = path.with_suffix(path.suffix + ".normalized")
    with (
        zipfile.ZipFile(path, "r") as source_zip,
        zipfile.ZipFile(normalized, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as target_zip,
    ):
        for name in sorted(source_zip.namelist()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o600 << 16
            target_zip.writestr(
                info,
                source_zip.read(name),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    normalized.replace(path)


def add_display_equation(doc, expr: str, eq_num: str | None, omml_cache: dict[str, etree._Element]) -> None:
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tbl_pr = t._tbl.tblPr
    tbl_pr.append(
        parse_xml(
            '<w:tblBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)

    widths = [Cm(14.0), Cm(2.0)]
    grid = t._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths, strict=True):
            gc.set(qn("w:w"), str(int(w.twips)))

    row = t.rows[0]
    for cell, w in zip(row.cells, widths, strict=True):
        cell.width = w
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_w = OxmlElement("w:tcW")
        tc_w.set(qn("w:w"), str(int(w.twips)))
        tc_w.set(qn("w:type"), "dxa")
        tc_pr.append(tc_w)

    p_eq = row.cells[0].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(4)
    p_eq.paragraph_format.space_after = Pt(4)
    append_omml(p_eq, expr, omml_cache, size=BODY)

    p_num = row.cells[1].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(4)
    p_num.paragraph_format.space_after = Pt(4)
    if eq_num:
        r = p_num.add_run(f"({eq_num})")
        set_font(r, size=BODY)


def add_page_number_field(p, size=None, italic: bool = False) -> None:
    if size is None:
        size = Pt(10)
    r1 = p.add_run()
    set_font(r1, size=size, italic=italic)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    r1._r.append(fld1)

    r2 = p.add_run()
    set_font(r2, size=size, italic=italic)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r2._r.append(instr)

    r3 = p.add_run()
    set_font(r3, size=size, italic=italic)
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "end")
    r3._r.append(fld2)


def set_page_numbering(section, fmt: str = "decimal", start: int = 1) -> None:
    sect_pr = section._sectPr
    for old in sect_pr.findall(qn("w:pgNumType")):
        sect_pr.remove(old)
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:fmt"), fmt)
    pg_num.set(qn("w:start"), str(start))
    sect_pr.append(pg_num)


def clear_footer(section) -> None:
    section.footer.is_linked_to_previous = False
    for p in list(section.footer.paragraphs)[1:]:
        p._element.getparent().remove(p._element)
    section.footer.paragraphs[0].text = ""


def set_table_borders_dut(t) -> None:
    tbl_pr = t._tbl.tblPr
    for old in tbl_pr.findall(qn("w:tblBorders")):
        tbl_pr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, sz in (
        ("top", "10"),
        ("bottom", "10"),
        ("insideH", "4"),
        ("left", "0"),
        ("right", "0"),
        ("insideV", "0"),
    ):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if sz != "0" else "none")
        if sz != "0":
            el.set(qn("w:sz"), sz)
            el.set(qn("w:color"), "1F2937")
        borders.append(el)
    tbl_pr.append(borders)


def add_caption(
    doc,
    caption: str,
    kind: str,
    omml_cache: dict[str, etree._Element],
    *,
    anchor: str | None = None,
    bookmark_id: int | None = None,
):
    clean = caption.replace("**", "").strip()
    clean = re.sub(rf"^{kind}\s+((?:\d+|[A-Z])\.\d+)\s*[:—–.-]\s*", rf"{kind} \1. ", clean)
    label, sep, rest = clean.partition(". ")
    p = para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=Pt(8), line=1.15, size=CAPTION)
    r_lbl = p.add_run(label + (". " if sep else ""))
    set_font(r_lbl, size=CAPTION, bold=True)
    if rest:
        add_rich_runs(p, rest, omml_cache, size=CAPTION, bold=False, italic=False)
    if anchor is not None and bookmark_id is not None:
        add_bookmark(p, anchor, bookmark_id)
    return p


def add_table(doc, header: list[str], rows: list[list[str]], caption: str | None, omml_cache: dict[str, etree._Element]):
    if caption:
        match = CAP_TAB_RE.match(caption.strip())
        anchor = caption_anchor("Bảng", match.group(1)) if match else None
        bookmark_id = caption_bookmark_id("Bảng", match.group(1)) if match else None
        p_cap = add_caption(
            doc,
            caption,
            "Bảng",
            omml_cache,
            anchor=anchor,
            bookmark_id=bookmark_id,
        )
        p_cap.paragraph_format.space_before = Pt(8)
        p_cap.paragraph_format.space_after = Pt(4)
        p_cap.paragraph_format.keep_with_next = True

    ncols = len(header)
    t = doc.add_table(rows=len(rows) + 1, cols=ncols)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    set_table_borders_dut(t)

    tbl_pr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)

    total_twips = int(Cm(16.0).twips)
    col_chars = [
        max([len(re.sub(r"[*$\\{}]", "", header[c]))] + [len(re.sub(r"[*$\\{}]", "", r[c])) for r in rows] + [4])
        for c in range(ncols)
    ]
    max_ch = 22 if ncols >= 8 else 34
    col_chars = [min(max(ch, 5), max_ch) for ch in col_chars]
    col_chars[0] = max(col_chars[0], 24 if ncols >= 8 else 14)
    s_chars = sum(col_chars)
    col_twips = [int(total_twips * ch / s_chars) for ch in col_chars]
    col_twips[-1] += total_twips - sum(col_twips)

    grid = t._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w_tw in zip(grid.findall(qn("w:gridCol")), col_twips, strict=True):
            gc.set(qn("w:w"), str(w_tw))

    font_sz = Pt(9.5) if ncols >= 8 else (Pt(10.5) if ncols >= 6 else TABLE_TXT)
    for r_idx, row_vals in enumerate([header, *rows]):
        is_hdr = r_idx == 0
        row_obj = t.rows[r_idx]
        tr_pr = row_obj._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if is_hdr:
            tr_pr.append(OxmlElement("w:tblHeader"))

        for c_idx, val in enumerate(row_vals):
            cell = row_obj.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = OxmlElement("w:tcW")
            tc_w.set(qn("w:w"), str(col_twips[c_idx]))
            tc_w.set(qn("w:type"), "dxa")
            tc_pr.append(tc_w)
            tc_pr.append(
                parse_xml(
                    '<w:tcMar xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    '<w:top w:w="50" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/>'
                    '<w:left w:w="65" w:type="dxa"/><w:right w:w="65" w:type="dxa"/>'
                    "</w:tcMar>"
                )
            )
            if is_hdr:
                tc_pr.append(
                    parse_xml(
                        '<w:shd xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:fill="F3F4F6"/>'
                    )
                )
                b_bot = parse_xml(
                    '<w:tcBorders xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    '<w:bottom w:val="single" w:sz="8" w:color="1F2937"/>'
                    "</w:tcBorders>"
                )
                tc_pr.append(b_bot)

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_rich_runs(p, val.strip(), omml_cache, size=font_sz, bold=is_hdr)

    para(doc, "", space_after=Pt(4), line=1.0)


def add_figure(doc, path: str, caption: str, omml_cache: dict[str, etree._Element]) -> None:
    p_img = Path(path)
    if not p_img.is_absolute():
        p_img = ROOT_DIR / p_img
    if not p_img.is_file():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    try:
        from PIL import Image

        with Image.open(p_img) as im:
            w, h = im.size
        ratio = h / max(w, 1)
    except (OSError, ValueError):
        ratio = 0.6
    width_cm = 15.8 if ratio <= 0.85 else (14.5 if ratio <= 1.15 else 13.0)
    p.add_run().add_picture(str(p_img), width=Cm(width_cm))

    match = CAP_FIG_RE.match(caption.strip())
    anchor = caption_anchor("Hình", match.group(1)) if match else None
    bookmark_id = caption_bookmark_id("Hình", match.group(1)) if match else None
    add_caption(doc, caption, "Hình", omml_cache, anchor=anchor, bookmark_id=bookmark_id)


# ---------------------------------------------------------------------------
# Cover, TOC, Lists, Algorithms & Abbreviations (Driven by Metadata & AST)
# ---------------------------------------------------------------------------

def _set_page_borders(section, *, enabled: bool) -> None:
    sect_pr = section._sectPr
    for old in sect_pr.findall(qn("w:pgBorders")):
        sect_pr.remove(old)
    pg_borders = OxmlElement("w:pgBorders")
    pg_borders.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        if enabled:
            el.set(qn("w:val"), "double")
            el.set(qn("w:sz"), "12")
            el.set(qn("w:space"), "24")
            el.set(qn("w:color"), "1F2937")
        else:
            el.set(qn("w:val"), "none")
        pg_borders.append(el)
    sect_pr.append(pg_borders)


def build_cover(doc, meta: ReportMetadata) -> None:
    _set_page_borders(doc.sections[0], enabled=True)
    for org_line, sp_after in (
        (meta.university, Pt(2)),
        (meta.institution, Pt(2)),
        (meta.faculty, Pt(8)),
    ):
        if org_line:
            para(doc, org_line, size=Pt(14), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.2, space_after=sp_after)

    if meta.logo:
        logo_path = ROOT_DIR / meta.logo if not Path(meta.logo).is_absolute() else Path(meta.logo)
        if logo_path.is_file():
            p_logo = doc.add_paragraph()
            p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_logo.paragraph_format.space_before = Pt(12)
            p_logo.paragraph_format.space_after = Pt(20)
            p_logo.add_run().add_picture(str(logo_path), width=Cm(3.0))

    para(doc, meta.report_type, size=Pt(20), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.2, space_after=Pt(6))
    if meta.major:
        para(doc, meta.major, size=Pt(13), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.2, space_after=Pt(28))

    para(doc, "ĐỀ TÀI:", size=Pt(14), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.2, space_after=Pt(6))
    para(doc, meta.title, size=Pt(16.5), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.35, space_after=Pt(48))

    info_rows: list[tuple[str, str, bool]] = []
    if meta.course:
        info_rows.append(("Môn học:", meta.course, False))
    if meta.academic_year:
        info_rows.append(("Năm học:", meta.academic_year, False))
    if meta.advisor:
        info_rows.append(("Người hướng dẫn:", meta.advisor, True))
    for s_idx, student in enumerate(meta.students):
        info_rows.append(("Sinh viên thực hiện:" if s_idx == 0 else "", student, True))

    for label, value, val_bold in info_rows:
        p = para(doc, "", align=WD_ALIGN_PARAGRAPH.LEFT, space_after=Pt(4), line=1.3)
        p.paragraph_format.left_indent = Cm(2.8)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(7.6))
        if label:
            r_lbl = p.add_run(label)
            set_font(r_lbl, bold=True)
        p.add_run("\t")
        r_val = p.add_run(value)
        set_font(r_val, bold=val_bold)

    if meta.location_date:
        para(
            doc,
            meta.location_date,
            size=Pt(13),
            bold=True,
            align=WD_ALIGN_PARAGRAPH.CENTER,
            line=1.2,
            space_before=Pt(120),
            space_after=Pt(0),
        )


def plain_toc_text(text: str) -> str:
    s = re.sub(r"[$*`]", "", text)
    s = s.replace(r"\times", "×").replace(r"\mathrm{IoU}", "IoU")
    s = re.sub(r"_\{([^}]+)\}", r"\1", s)
    s = re.sub(r"_(\d+)", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def format_heading_display(level: int, text: str) -> str:
    if level == 2:
        match = re.match(r"^(\d+)\.\s+(.*)$", text)
        if match:
            return f"Chương {match.group(1)}: {match.group(2).strip()}"
    return text


def validate_heading_numbering(source: str | list[tuple[int, str]]) -> None:
    if isinstance(source, str):
        body_md = frontmatter.loads(source).content
        headings = [(blk[1], blk[2]) for blk in parse_md_ast(body_md) if blk[0] == "h" and blk[1] in (2, 3, 4)]
    else:
        headings = source
    chapters: list[int] = []
    current_chapter: int | None = None
    current_section: tuple[int, int] | None = None
    section_counts: dict[int, int] = {}
    subsection_counts: dict[tuple[int, int], int] = {}
    appendices: list[str] = []

    for level, title in headings:
        if level == 2:
            chapter_match = re.match(r"^(\d+)\.\s+", title)
            if not chapter_match:
                current_chapter = None
                current_section = None
                continue
            chapter = int(chapter_match.group(1))
            expected = len(chapters) + 1
            if chapter != expected:
                raise ValueError(f"Chapter numbering error: expected {expected}, found {chapter} in {title!r}")
            chapters.append(chapter)
            current_chapter = chapter
            current_section = None
            section_counts[chapter] = 0
            continue

        if level == 3:
            app_match = re.match(r"^Phụ lục\s+([A-Z])\b", title)
            if app_match:
                letter = app_match.group(1)
                expected_letter = chr(ord("A") + len(appendices))
                if letter != expected_letter:
                    raise ValueError(f"Appendix numbering error: expected {expected_letter}, found {letter}")
                appendices.append(letter)
                continue

        numeric_match = re.match(r"^(\d+(?:\.\d+)+)\.\s+", title)
        if not numeric_match:
            continue
        parts = tuple(int(part) for part in numeric_match.group(1).split("."))
        if level == 3:
            if len(parts) != 2 or current_chapter is None or parts[0] != current_chapter:
                raise ValueError(f"Section numbering error: {title!r}")
            section_counts[current_chapter] += 1
            if parts[1] != section_counts[current_chapter]:
                raise ValueError(f"Section numbering error: expected {current_chapter}.{section_counts[current_chapter]}, found {parts[0]}.{parts[1]} in {title!r}")
            current_section = (parts[0], parts[1])
            subsection_counts[current_section] = 0
        elif level == 4:
            if len(parts) != 3 or current_section is None or parts[:2] != current_section:
                raise ValueError(f"Subsection numbering error: {title!r}")
            subsection_counts[current_section] += 1
            if parts[2] != subsection_counts[current_section]:
                raise ValueError(f"Subsection numbering error: {title!r}")


def build_toc(
    doc,
    entries: list[tuple[int, str]],
    page_map: dict[Any, Any] | None = None,
    front_map: dict[str, str] | None = None,
    omml_cache: dict[str, etree._Element] | None = None,
    front_titles: list[str] | None = None,
) -> None:
    if omml_cache is None:
        omml_cache = {}
    if front_titles is None:
        front_titles = ["DANH MỤC HÌNH VẼ", "DANH MỤC BẢNG BIỂU", "DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT"]
    para(doc, "MỤC LỤC", size=Pt(14), bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=Pt(0), space_after=Pt(10), line=1.2)
    for index, f_item in enumerate(front_titles, start=1):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = LINE
        pf.space_after = Pt(2)
        pf.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r_lbl = p.add_run(f_item)
        set_font(r_lbl, bold=True)
        pg = (front_map or {}).get(f_item)
        if pg:
            r_tab = p.add_run("\t" + pg)
            set_font(r_tab, bold=True)
        wrap_paragraph_as_hyperlink(p, f"frontmatter_{index}")

    for index, (level, entry) in enumerate(entries, start=1):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.line_spacing = LINE
        pf.space_after = Pt(2)
        pf.left_indent = Cm(0.0 if level == 2 else (0.6 if level == 3 else 1.2))
        pf.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        add_rich_runs(p, entry, omml_cache, size=BODY, bold=(level == 2))
        pg = (page_map or {}).get(index)
        if pg is None and page_map is not None:
            pg = page_map.get(entry)
        if pg is not None:
            r_tab = p.add_run("\t" + str(pg))
            set_font(r_tab, bold=(level == 2))
        wrap_paragraph_as_hyperlink(p, heading_anchor(index))
    doc.add_page_break()


def build_lists(
    doc,
    fig_caps: list[tuple[str, str]],
    tab_caps: list[tuple[str, str]],
    fig_map: dict[str, str] | None,
    tab_map: dict[str, str] | None,
    omml_cache: dict[str, etree._Element],
) -> None:
    for index, (title, caps, pmap, prefix) in enumerate((
        ("DANH MỤC HÌNH VẼ", fig_caps, fig_map, "Hình"),
        ("DANH MỤC BẢNG BIỂU", tab_caps, tab_map, "Bảng"),
    ), start=1):
        p_title = para(
            doc,
            title,
            size=Pt(14),
            bold=True,
            align=WD_ALIGN_PARAGRAPH.CENTER,
            space_before=Pt(0),
            space_after=Pt(4),
            line=1.05,
        )
        add_bookmark(p_title, f"frontmatter_{index}", 4000 + index)
        for num, text in caps:
            clean_cap = text.replace("**", "").strip()
            if ":" in clean_cap and len(clean_cap.split(":", 1)[0].strip()) >= 20:
                clean_cap = clean_cap.split(":", 1)[0].strip()
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.05
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
            p.paragraph_format.left_indent = Cm(1.8)
            p.paragraph_format.first_line_indent = Cm(-1.8)
            p.paragraph_format.right_indent = Cm(0.9)
            r_lbl = p.add_run(f"{prefix} {num}. ")
            set_font(r_lbl, size=Pt(12), bold=True)
            add_rich_runs(p, clean_cap, omml_cache, size=Pt(12))
            pg = (pmap or {}).get(f"{prefix} {num}.")
            if pg is not None:
                r_tab = p.add_run("\t" + str(pg))
                set_font(r_tab, size=Pt(12))
            wrap_paragraph_as_hyperlink(p, caption_anchor(prefix, num))
        doc.add_page_break()


def _parse_algorithm_steps(step_lines: list[str]) -> list[tuple[int, str]]:
    """Compute structural indentation levels from block keywords instead of raw space checks."""
    result: list[tuple[int, str]] = []
    depth = 0
    for raw in step_lines:
        stripped = raw.strip()
        if re.match(r"^\d+:\s*\*{0,2}kết thúc\b", stripped, re.IGNORECASE):
            depth = max(0, depth - 1)
        result.append((depth, stripped))
        if re.search(r"\b(thực hiện|thì)\s*$", stripped, re.IGNORECASE) or (
            re.match(r"^\d+:\s*\*{0,2}(với mỗi|nếu|trong khi)\b", stripped, re.IGNORECASE)
        ):
            depth += 1
    return result


def add_algorithm_box(doc, code_text: str, omml_cache: dict[str, etree._Element]) -> None:
    """Render an algorithm block as a 3-rule academic table with structural indentation and OMML."""
    lines = [ln.rstrip() for ln in code_text.splitlines() if ln.strip()]
    if not lines:
        return
    title_line = lines[0]
    io_lines = [ln.strip() for ln in lines[1:] if ln.strip().startswith(("Đầu vào:", "Đầu ra:", "Input:", "Output:"))]
    step_lines = [ln for ln in lines[1:] if ln.strip() not in io_lines]

    t = doc.add_table(rows=3 if io_lines else 2, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tbl_pr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, sz, val in (
        ("top", "12", "single"),
        ("bottom", "12", "single"),
        ("insideH", "4", "single"),
        ("left", "0", "none"),
        ("right", "0", "none"),
        ("insideV", "0", "none"),
    ):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), sz)
        el.set(qn("w:color"), "1F2937")
        borders.append(el)
    tbl_pr.append(borders)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    grid = t._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc in grid.findall(qn("w:gridCol")):
            gc.set(qn("w:w"), str(int(Cm(16.0).twips)))

    def _prep_cell(cell, *, is_hdr: bool = False):
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_w = OxmlElement("w:tcW")
        tc_w.set(qn("w:w"), str(int(Cm(16.0).twips)))
        tc_w.set(qn("w:type"), "dxa")
        tc_pr.append(tc_w)
        tc_pr.append(
            parse_xml(
                '<w:tcMar xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:top w:w="70" w:type="dxa"/><w:bottom w:w="70" w:type="dxa"/>'
                '<w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/>'
                "</w:tcMar>"
            )
        )
        if is_hdr:
            tc_pr.append(
                parse_xml('<w:shd xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:fill="F3F4F6"/>')
            )

    _prep_cell(t.rows[0].cells[0], is_hdr=True)
    p0 = t.rows[0].cells[0].paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.line_spacing = 1.15
    lbl, sep, rest = title_line.partition(":")
    r_lbl = p0.add_run(lbl + (":" if sep else ""))
    set_font(r_lbl, size=Pt(12), bold=True)
    if rest:
        add_rich_runs(p0, rest, omml_cache, size=Pt(12), bold=False)

    row_idx = 1
    if io_lines:
        cell_io = t.rows[row_idx].cells[0]
        _prep_cell(cell_io)
        for i, ioln in enumerate(io_lines):
            pi = cell_io.paragraphs[0] if i == 0 else cell_io.add_paragraph()
            pi.paragraph_format.space_before = Pt(0)
            pi.paragraph_format.space_after = Pt(2 if i + 1 < len(io_lines) else 0)
            pi.paragraph_format.line_spacing = 1.15
            ilbl, isep, irest = ioln.partition(":")
            ri = pi.add_run(ilbl + (":" if isep else ""))
            set_font(ri, size=Pt(11.5), bold=True)
            if irest:
                add_rich_runs(pi, irest, omml_cache, size=Pt(11.5))
        row_idx += 1

    cell_steps = t.rows[row_idx].cells[0]
    _prep_cell(cell_steps)
    parsed_steps = _parse_algorithm_steps(step_lines)
    for i, (depth, step_txt) in enumerate(parsed_steps):
        ps = cell_steps.paragraphs[0] if i == 0 else cell_steps.add_paragraph()
        ps.paragraph_format.space_before = Pt(0)
        ps.paragraph_format.space_after = Pt(2 if i + 1 < len(parsed_steps) else 0)
        ps.paragraph_format.line_spacing = 1.15
        ps.paragraph_format.left_indent = Cm(0.2 + 0.6 * depth)
        m_num = re.match(r"^(\d+:\s*)(.*)$", step_txt)
        if m_num:
            rn = ps.add_run(m_num.group(1))
            set_font(rn, size=Pt(11.5), bold=True)
            add_rich_runs(ps, m_num.group(2), omml_cache, size=Pt(11.5))
        else:
            add_rich_runs(ps, step_txt, omml_cache, size=Pt(11.5))

    para(doc, "", space_after=Pt(4), line=1.0)


def build_abbreviations(doc, meta: ReportMetadata) -> None:
    if not meta.abbreviations:
        return
    p_title = para(
        doc,
        "DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT",
        size=Pt(14),
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=Pt(0),
        space_after=Pt(12),
        line=1.2,
    )
    add_bookmark(p_title, "frontmatter_3", 4003)
    t = doc.add_table(rows=len(meta.abbreviations) + 1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    set_table_borders_dut(t)
    tbl_pr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)

    widths = [Cm(4.5), Cm(11.5)]
    grid = t._tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths, strict=True):
            gc.set(qn("w:w"), str(int(w.twips)))

    for r_idx, (abbr, desc) in enumerate([("Ký hiệu / Từ viết tắt", "Giải nghĩa đầy đủ"), *meta.abbreviations]):
        is_hdr = r_idx == 0
        row = t.rows[r_idx]
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if is_hdr:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for c_idx, val in enumerate((abbr, desc)):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = OxmlElement("w:tcW")
            tc_w.set(qn("w:w"), str(int(widths[c_idx].twips)))
            tc_w.set(qn("w:type"), "dxa")
            tc_pr.append(tc_w)
            tc_pr.append(
                parse_xml(
                    '<w:tcMar xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    '<w:top w:w="50" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/>'
                    '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>'
                    "</w:tcMar>"
                )
            )
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            set_font(r, size=Pt(12), bold=(is_hdr or c_idx == 0))


# ---------------------------------------------------------------------------
# AST-based Markdown Parser (markdown-it-py)
# ---------------------------------------------------------------------------

def tight_ranges(text: str) -> str:
    return re.sub(r"(\d)\s+([–-])\s+(\d)", r"\1\2\3", text)


def _inline_token_to_md(token, math_stash: list[str] | None = None) -> str:
    """Reconstruct raw inline markdown/LaTeX from a markdown-it inline token."""
    if not token.children:
        return token.content
    out: list[str] = []
    for ch in token.children:
        if ch.type == "text":
            out.append(ch.content)
        elif ch.type == "code_inline":
            out.append(f"`{ch.content.replace(_PIPE_PLACEHOLDER, '|')}`")
        elif ch.type == "math_inline":
            out.append(f"${ch.content}$")
        elif ch.type == "math_inline_double":
            out.append(f"$${ch.content}$$")
        elif ch.type == "softbreak" or ch.type == "hardbreak":
            out.append(" ")
        elif ch.type == "em_open" or ch.type == "em_close":
            out.append("*")
        elif ch.type == "strong_open" or ch.type == "strong_close":
            out.append("**")
        elif ch.type == "image":
            alt = ch.content or ""
            src = ch.attrs.get("src", "")
            out.append(f"![{alt}]({src})")
        elif ch.type == "link_open":
            out.append("[")
        elif ch.type == "link_close":
            out.append("]()")
        else:
            out.append(ch.content)
    return _restore_math("".join(out), math_stash or [])


_PIPE_PLACEHOLDER = "\uE000"


_MATH_START = "\uE001"
_MATH_END = "\uE002"


def _preprocess_md_for_ast(md_text: str) -> tuple[str, list[str]]:
    """Isolate display equations onto separate blocks and shield inline $...$ from emphasis rules."""
    math_stash: list[str] = []
    out_lines: list[str] = []
    in_fence = False
    display_line_re = re.compile(r"^\s*(\$\$.*?\$\$(?:\s*\([\d.]+\))?)\s*$")

    for ln in md_text.splitlines():
        s = ln.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            out_lines.append(ln)
            continue
        if in_fence:
            out_lines.append(ln)
            continue

        if display_line_re.match(ln):
            if out_lines and out_lines[-1].strip():
                out_lines.append("")
            idx = len(math_stash)
            math_stash.append(s)
            out_lines.append(f"{_MATH_START}{idx}{_MATH_END}")
            out_lines.append("")
            continue

        if s.startswith("|") and s.endswith("|") and "`" in ln:
            ln = re.sub(r"`([^`]+)`", lambda m: "`" + m.group(1).replace("|", _PIPE_PLACEHOLDER) + "`", ln)

        def _stash_math(match: re.Match[str]) -> str:
            idx = len(math_stash)
            math_stash.append(match.group(0))
            return f"{_MATH_START}{idx}{_MATH_END}"

        ln = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)", _stash_math, ln)
        out_lines.append(ln)

    return "\n".join(out_lines) + ("\n" if md_text.endswith("\n") else ""), math_stash


def _restore_math(text: str, math_stash: list[str]) -> str:
    if not math_stash or _MATH_START not in text:
        return text
    return re.sub(
        rf"{_MATH_START}(\d+){_MATH_END}",
        lambda m: math_stash[int(m.group(1))],
        text,
    )


def parse_md_ast(md_text: str) -> list[tuple]:
    """Parse Markdown body into structured blocks using markdown-it-py AST."""
    prepared, math_stash = _preprocess_md_for_ast(md_text)
    md = MarkdownIt("commonmark").enable("table")
    tokens = md.parse(prepared)

    blocks: list[tuple] = []
    i = 0
    n = len(tokens)
    list_stack: list[tuple[str, int]] = []  # (type: 'bullet'|'ordered', counter)

    while i < n:
        tok = tokens[i]

        if tok.type == "heading_open":
            level = int(tok.tag[1:])
            inline_tok = tokens[i + 1]
            title = tight_ranges(_inline_token_to_md(inline_tok, math_stash).strip())
            blocks.append(("h", level, title))
            i += 3
            continue

        if tok.type == "math_block":
            content = tok.content.strip()
            blocks.append(("eq", content, None))
            i += 1
            continue

        if tok.type == "fence":
            info = (tok.info or "").strip().lower()
            if info == "algorithm":
                blocks.append(("algorithm", tok.content.rstrip()))
            else:
                blocks.append(("code", tok.content.rstrip()))
            i += 1
            continue

        if tok.type == "bullet_list_open":
            list_stack.append(("bullet", 0))
            i += 1
            continue

        if tok.type == "bullet_list_close":
            if list_stack:
                list_stack.pop()
            i += 1
            continue

        if tok.type == "ordered_list_open":
            start = int(tok.attrs.get("start", 1))
            list_stack.append(("ordered", start - 1))
            i += 1
            continue

        if tok.type == "ordered_list_close":
            if list_stack:
                list_stack.pop()
            i += 1
            continue

        if tok.type == "list_item_open":
            depth = max(1, len(list_stack))
            ltype, counter = list_stack[-1] if list_stack else ("bullet", 0)
            if ltype == "ordered":
                counter += 1
                list_stack[-1] = (ltype, counter)
                prefix = f"{counter}. "
            else:
                prefix = "• " if depth == 1 else "– "

            # Collect inline paragraphs directly inside this list_item
            j = i + 1
            item_parts: list[str] = []
            while j < n and tokens[j].type != "list_item_close":
                if tokens[j].type in ("bullet_list_open", "ordered_list_open"):
                    break
                if tokens[j].type == "inline":
                    item_parts.append(tight_ranges(_inline_token_to_md(tokens[j], math_stash).strip()))
                j += 1
            if item_parts:
                blocks.append(("item", depth, prefix + " ".join(item_parts)))
            i = j if (j < n and tokens[j].type in ("bullet_list_open", "ordered_list_open")) else (j + 1)
            continue

        if tok.type == "table_open":
            header: list[str] = []
            rows: list[list[str]] = []
            in_head = False
            cur_row: list[str] = []
            j = i + 1
            while j < n and tokens[j].type != "table_close":
                tj = tokens[j]
                if tj.type == "thead_open":
                    in_head = True
                elif tj.type == "thead_close":
                    in_head = False
                elif tj.type == "tr_open":
                    cur_row = []
                elif tj.type == "tr_close":
                    if in_head:
                        header = cur_row
                    else:
                        rows.append(cur_row)
                elif tj.type == "inline":
                    cur_row.append(tight_ranges(_inline_token_to_md(tj, math_stash).strip()))
                j += 1

            pending_caption = None
            if blocks and blocks[-1][0] == "p" and CAP_TAB_RE.match(blocks[-1][1].strip()):
                pending_caption = blocks.pop()[1]
            blocks.append(("table", pending_caption, header, rows))
            i = j + 1
            continue

        if tok.type == "paragraph_open":
            inline_tok = tokens[i + 1]
            raw_text = tight_ranges(_inline_token_to_md(inline_tok, math_stash).strip())
            m_eq = DISPLAY_EQ_RE.match(raw_text)
            if m_eq:
                blocks.append(("eq", m_eq.group(1).strip(), m_eq.group(2)))
            elif raw_text:
                blocks.append(("p", raw_text))
            i += 3
            continue

        i += 1

    return blocks


def parse_md(md_text: str) -> list[tuple]:
    """Backward-compatible wrapper around `parse_md_ast` with strict fence/table checks."""
    fence_count = sum(1 for ln in md_text.splitlines() if ln.strip().startswith("```"))
    if fence_count % 2 != 0:
        raise ValueError("Unclosed fenced code block")
    lines = md_text.splitlines()
    for idx in range(len(lines) - 1):
        cur, nxt = lines[idx].strip(), lines[idx + 1].strip()
        if cur.startswith("|") and cur.endswith("|") and nxt.startswith("|") and nxt.endswith("|"):
            cols_cur = len([c for c in cur.strip("|").split("|")])
            sep_cells = [c.strip() for c in nxt.strip("|").split("|")]
            if any(re.search(r"[^:\s-]", c) for c in sep_cells):
                # Only treat as invalid separator if it's the 2nd row of a header-like block
                if idx == 0 or not lines[idx - 1].strip().startswith("|"):
                    raise ValueError("Invalid Markdown table separator")
            elif len(sep_cells) != cols_cur:
                raise ValueError("Invalid Markdown table separator")

    out: list[tuple] = []
    for blk in parse_md_ast(md_text):
        if blk[0] == "item":
            out.append(("item", blk[2]))
        else:
            out.append(blk)
    return out


# ---------------------------------------------------------------------------
# Page number extraction using pypdf (Outline + Page text)
# ---------------------------------------------------------------------------

def to_roman_lower(n: int) -> str:
    return roman.toRoman(n).lower()


def _flatten_outline(reader: PdfReader, items: list[Any], out: list[tuple[str, int]]) -> None:
    for item in items:
        if isinstance(item, list):
            _flatten_outline(reader, item, out)
        else:
            try:
                pg_num = reader.get_destination_page_number(item) + 1
                out.append((str(item.title).strip(), pg_num))
            except (KeyError, TypeError, ValueError):
                continue


def find_heading_pages(
    pdf_path: Path,
    entries: list[tuple[int, str]],
    fig_caps: list[tuple[str, str]],
    tab_caps: list[tuple[str, str]],
    front_titles: list[str],
    short_title: str,
) -> tuple[dict[int, str], dict[str, str], dict[str, str], dict[str, str]]:
    reader = PdfReader(str(pdf_path))
    npages = len(reader.pages)

    outline_items: list[tuple[str, int]] = []
    if reader.outline:
        _flatten_outline(reader, reader.outline, outline_items)

    page_texts: dict[int, str] = {}
    body_start: int | None = None
    front_map: dict[str, str] = {}

    for pg in range(2, npages + 1):
        txt = subprocess.run(
            ["pdftotext", "-f", str(pg), "-l", str(pg), "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        page_texts[pg] = txt
        if body_start is None:
            if short_title[:32] and short_title[:32] in txt:
                body_start = pg
            else:
                roman_idx = pg - 1  # page 1 = cover, page 2 = i
                if "MỤC LỤC" not in txt:
                    for f_head in front_titles:
                        if f_head not in front_map and re.search(rf"^\s*{re.escape(f_head)}\s*$", txt, re.MULTILINE):
                            front_map[f_head] = to_roman_lower(roman_idx)
                continue

    if body_start is None:
        # Fallback: first heading in outline
        if outline_items:
            body_start = min(pg for _, pg in outline_items)
        else:
            body_start = 2

    offset = body_start - 1
    page_map: dict[int, str] = {}
    outline_idx = 0

    for idx, (_lvl, entry) in enumerate(entries, start=1):
        plain = plain_toc_text(entry)
        probe = plain[:32].strip()
        # Try outline match in sequential order first
        matched_pg: int | None = None
        for k in range(outline_idx, len(outline_items)):
            otitle, opg = outline_items[k]
            if opg >= body_start and (plain_toc_text(otitle).startswith(probe[:20]) or probe[:20] in plain_toc_text(otitle)):
                matched_pg = opg
                outline_idx = k + 1
                break
        if matched_pg is None:
            for pg in range(body_start, npages + 1):
                norm_txt = re.sub(r"\s+", " ", page_texts.get(pg, ""))
                if probe and probe in norm_txt:
                    matched_pg = pg
                    break
        if matched_pg is not None:
            page_map[idx] = str(matched_pg - offset)

    fig_map: dict[str, str] = {}
    for num, _ in fig_caps:
        key = f"Hình {num}."
        for pg in range(body_start, npages + 1):
            if re.search(rf"^\s*{re.escape(key)}\s+", page_texts.get(pg, ""), re.MULTILINE):
                fig_map[key] = str(pg - offset)
                break

    tab_map: dict[str, str] = {}
    for num, _ in tab_caps:
        key = f"Bảng {num}."
        for pg in range(body_start, npages + 1):
            if re.search(rf"^\s*{re.escape(key)}\s+", page_texts.get(pg, ""), re.MULTILINE):
                tab_map[key] = str(pg - offset)
                break

    return page_map, fig_map, tab_map, front_map


# ---------------------------------------------------------------------------
# Document rendering & PDF export
# ---------------------------------------------------------------------------

def render_docx(
    md_body: str,
    meta: ReportMetadata,
    omml_cache: dict[str, etree._Element],
    entries: list[tuple[int, str]],
    fig_caps: list[tuple[str, str]],
    tab_caps: list[tuple[str, str]],
    out_docx: Path,
    template_path: Path,
    page_map: dict[int, str] | None = None,
    fig_map: dict[str, str] | None = None,
    tab_map: dict[str, str] | None = None,
    front_map: dict[str, str] | None = None,
) -> None:
    doc = Document(str(ensure_reference_template(template_path)))
    # Clear any placeholder paragraphs in template while keeping defined styles
    for p in list(doc.paragraphs):
        p._element.getparent().remove(p._element)
    configure_styles(doc)

    properties = doc.core_properties
    properties.created = BUILD_TIMESTAMP
    properties.modified = BUILD_TIMESTAMP
    properties.title = meta.title
    properties.subject = meta.course
    properties.author = "; ".join(meta.students)
    properties.last_modified_by = "; ".join(meta.students)
    properties.keywords = meta.keywords

    front_titles: list[str] = []
    if fig_caps:
        front_titles.append("DANH MỤC HÌNH VẼ")
    if tab_caps:
        front_titles.append("DANH MỤC BẢNG BIỂU")
    if meta.abbreviations:
        front_titles.append("DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT")

    # Section 0: Cover page
    cover = doc.sections[0]
    cover.page_width, cover.page_height = Cm(21.0), Cm(29.7)
    cover.left_margin, cover.right_margin = Cm(3.0), Cm(2.0)
    cover.top_margin, cover.bottom_margin = Cm(2.5), Cm(2.5)
    cover.header_distance, cover.footer_distance = Cm(1.6), Cm(1.6)
    build_cover(doc, meta)

    # Section 1: Front matter (lowerRoman i, ii, iii...)
    front = doc.add_section(WD_SECTION.NEW_PAGE)
    front.page_width, front.page_height = Cm(21.0), Cm(29.7)
    front.left_margin, front.right_margin = Cm(3.0), Cm(2.0)
    front.top_margin, front.bottom_margin = Cm(2.5), Cm(2.5)
    front.header_distance, front.footer_distance = Cm(1.6), Cm(1.6)
    set_page_numbering(front, "lowerRoman", 1)
    _set_page_borders(front, enabled=False)
    front.header.is_linked_to_previous = False
    clear_footer(front)
    fp = front.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_field(fp, size=Pt(10))

    build_toc(doc, entries, page_map, front_map, omml_cache, front_titles)
    build_lists(doc, fig_caps, tab_caps, fig_map, tab_map, omml_cache)
    build_abbreviations(doc, meta)

    # Section 2: Main body (decimal restarting at 1)
    body = doc.add_section(WD_SECTION.NEW_PAGE)
    body.page_width, body.page_height = Cm(21.0), Cm(29.7)
    body.left_margin, body.right_margin = Cm(3.0), Cm(2.0)
    body.top_margin, body.bottom_margin = Cm(2.5), Cm(2.5)
    body.header_distance, body.footer_distance = Cm(1.6), Cm(1.6)
    set_page_numbering(body, "decimal", 1)
    _set_page_borders(body, enabled=False)

    body.header.is_linked_to_previous = False
    hp = body.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = hp.add_run(meta.short_title)
    set_font(hr, size=Pt(10), italic=False)

    clear_footer(body)
    bp = body.footer.paragraphs[0]
    bp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer_parts: list[str] = []
    if meta.students:
        footer_parts.append(f"Sinh viên thực hiện: {', '.join(meta.students)}")
    if meta.advisor:
        footer_parts.append(f"GVHD: {meta.advisor}")
    if footer_parts:
        r_ft = bp.add_run(", ".join(footer_parts))
        set_font(r_ft, size=Pt(10), italic=True)
        bp.add_run().add_break()
    add_page_number_field(bp, size=Pt(10))

    blocks = parse_md_ast(md_body)
    heading_counter = 0
    is_first_h1 = True
    pending_fig: tuple[str, str] | None = None

    for blk in blocks:
        kind = blk[0]
        if kind == "h":
            level, text = blk[1], blk[2]
            if level in (2, 3, 4):
                heading_counter += 1
                anchor = heading_anchor(heading_counter)
                bookmark_id = heading_counter
            else:
                anchor = None
                bookmark_id = None

            if level == 2:
                display_text = format_heading_display(level, text)
                if not is_first_h1:
                    doc.add_page_break()
                is_first_h1 = False
                p_h1 = para(
                    doc,
                    display_text,
                    omml_cache,
                    size=H1,
                    bold=True,
                    align=WD_ALIGN_PARAGRAPH.CENTER,
                    space_before=Pt(12),
                    space_after=Pt(12),
                    line=1.2,
                    style_name="Heading 1",
                )
                if anchor is not None and bookmark_id is not None:
                    add_bookmark(p_h1, anchor, bookmark_id)
                p_h1.paragraph_format.keep_with_next = True
            elif level == 3:
                heading = para(
                    doc,
                    text,
                    omml_cache,
                    size=H2,
                    bold=True,
                    align=WD_ALIGN_PARAGRAPH.LEFT,
                    space_before=Pt(12),
                    space_after=Pt(6),
                    line=1.2,
                    style_name="Heading 2",
                )
                if anchor is not None and bookmark_id is not None:
                    add_bookmark(heading, anchor, bookmark_id)
                heading.paragraph_format.keep_with_next = True
            else:
                heading = para(
                    doc,
                    text,
                    omml_cache,
                    size=H3,
                    bold=True,
                    italic=True,
                    align=WD_ALIGN_PARAGRAPH.LEFT,
                    space_before=Pt(10),
                    space_after=Pt(4),
                    line=1.2,
                    style_name="Heading 3",
                )
                if anchor is not None and bookmark_id is not None:
                    add_bookmark(heading, anchor, bookmark_id)
                heading.paragraph_format.keep_with_next = True

        elif kind == "eq":
            add_display_equation(doc, blk[1], blk[2], omml_cache)

        elif kind == "p":
            text = blk[1]
            m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", text)
            if m_img:
                pending_fig = (m_img.group(2), m_img.group(1))
                continue
            m_cf = CAP_FIG_RE.match(text)
            if m_cf and pending_fig is not None:
                add_figure(doc, pending_fig[0], text, omml_cache)
                pending_fig = None
                continue
            if re.match(r"^\[\d+\]\s", text):
                p_ref = para(doc, text, omml_cache, space_after=Pt(3), align=WD_ALIGN_PARAGRAPH.JUSTIFY)
                p_ref.paragraph_format.left_indent = Cm(1.0)
                p_ref.paragraph_format.first_line_indent = Cm(-1.0)
            elif text.startswith(("*Ghi chú:", "Trong đó:")):
                para(doc, text, omml_cache, space_after=Pt(6), indent=Cm(0.0))
            else:
                para(doc, text, omml_cache, indent=Cm(1.0))

        elif kind == "table":
            add_table(doc, blk[2], blk[3], blk[1], omml_cache)

        elif kind == "algorithm":
            add_algorithm_box(doc, blk[1], omml_cache)

        elif kind == "code":
            for ln in blk[1].splitlines():
                p_cd = para(doc, "", space_after=Pt(0), line=1.05, align=WD_ALIGN_PARAGRAPH.LEFT)
                p_cd.paragraph_format.left_indent = Cm(1.0)
                r = p_cd.add_run(ln if ln else " ")
                set_font(r, size=Pt(10.5), font_name="Courier New")
            para(doc, "", space_after=Pt(6), line=1.0)

        elif kind == "item":
            depth, item_text = blk[1], blk[2]
            p_it = para(doc, item_text, omml_cache, space_after=Pt(3))
            p_it.paragraph_format.left_indent = Cm(1.0 + 0.6 * (depth - 1) + 0.5)
            p_it.paragraph_format.first_line_indent = Cm(-0.5)

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    normalize_docx_zip(out_docx)


def convert_docx_to_pdf(docx_path: Path, pdf_out: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="dut-lo-") as tmp:
        profile = (Path(tmp) / "lo-profile").as_uri()
        subprocess.run(
            [
                "libreoffice",
                "--headless",
                f"-env:UserInstallation={profile}",
                "--convert-to",
                "pdf:writer_pdf_Export",
                "--outdir",
                tmp,
                str(docx_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "SOURCE_DATE_EPOCH": SOURCE_DATE_EPOCH},
        )
        generated = Path(tmp) / (docx_path.stem + ".pdf")
        pdf_out.parent.mkdir(parents=True, exist_ok=True)
        pdf_out.write_bytes(generated.read_bytes())


def build_report(
    md_path: Path,
    out_docx: Path,
    out_pdf: Path,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    *,
    pass1_only: bool = False,
) -> tuple[int, int, int]:
    post = frontmatter.load(str(md_path))
    meta = ReportMetadata.from_dict(dict(post.metadata))
    md_body = post.content

    blocks = parse_md_ast(md_body)
    raw_headings = [(blk[1], blk[2]) for blk in blocks if blk[0] == "h" and blk[1] in (2, 3, 4)]
    validate_heading_numbering(raw_headings)
    print("[dut-build] Heading numbering validated.", flush=True)

    entries = [(lvl, format_heading_display(lvl, txt)) for lvl, txt in raw_headings]
    fig_caps = [(m.group(1), m.group(2)) for blk in blocks if blk[0] == "p" and (m := CAP_FIG_RE.match(blk[1]))]
    tab_caps: list[tuple[str, str]] = []
    for blk in blocks:
        if blk[0] == "table" and blk[1]:
            m_tab = CAP_TAB_RE.match(blk[1].strip())
            if m_tab:
                tab_caps.append((m_tab.group(1), m_tab.group(2)))

    print("[dut-build] Converting LaTeX formulas to native Word OMML via Pandoc...", flush=True)
    omml_cache = build_omml_cache(md_body)
    print(f"[dut-build] Cached {len(omml_cache)} unique native OMML equations.", flush=True)

    front_titles: list[str] = []
    if fig_caps:
        front_titles.append("DANH MỤC HÌNH VẼ")
    if tab_caps:
        front_titles.append("DANH MỤC BẢNG BIỂU")
    if meta.abbreviations:
        front_titles.append("DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT")

    render_docx(md_body, meta, omml_cache, entries, fig_caps, tab_caps, out_docx, template_path)
    if pass1_only:
        print(f"[dut-build] Saved pass-1 {out_docx}")
        return len(entries), len(fig_caps), len(tab_caps)

    convert_docx_to_pdf(out_docx, out_pdf)
    page_map, fig_map, tab_map, front_map = find_heading_pages(
        out_pdf, entries, fig_caps, tab_caps, front_titles, meta.short_title
    )

    render_docx(
        md_body, meta, omml_cache, entries, fig_caps, tab_caps, out_docx, template_path,
        page_map, fig_map, tab_map, front_map,
    )
    convert_docx_to_pdf(out_docx, out_pdf)
    print(
        f"[dut-build] Completed 2-pass DUT build -> {out_docx} & {out_pdf} | "
        f"TOC={len(page_map)}/{len(entries)}, Figs={len(fig_map)}/{len(fig_caps)}, Tabs={len(tab_map)}/{len(tab_caps)}",
        flush=True,
    )
    return len(entries), len(fig_caps), len(tab_caps)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build DUT-formatted .docx and .pdf report from Markdown.")
    parser.add_argument("--input", type=Path, default=DEFAULT_MD_PATH, help="Input Markdown file with YAML frontmatter.")
    parser.add_argument("--output-docx", type=Path, default=None, help="Output .docx path.")
    parser.add_argument("--output-pdf", type=Path, default=None, help="Output .pdf path.")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_PATH, help="Reference .docx style template.")
    parser.add_argument("--pass1-only", action="store_true", help="Only run Pass 1 (.docx without page-number sync).")
    args = parser.parse_args(argv)

    out_docx = args.output_docx or args.input.with_suffix(".docx")
    out_pdf = args.output_pdf or args.input.with_suffix(".pdf")
    build_report(args.input, out_docx, out_pdf, args.template, pass1_only=args.pass1_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
