"""Tests for the Markdown-driven DUT report builder (structure, numbering, and navigation)."""

from __future__ import annotations

import sys
import zipfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import frontmatter
from lxml import etree
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SPEC = spec_from_file_location("build_dut_report", ROOT / "scripts/build_dut_report.py")
if SPEC is None or SPEC.loader is None:
    raise ImportError("Cannot load scripts/build_dut_report.py")
BUILDER = module_from_spec(SPEC)
sys.modules[SPEC.name] = BUILDER
SPEC.loader.exec_module(BUILDER)

CAP_FIG_RE = BUILDER.CAP_FIG_RE
CAP_TAB_RE = BUILDER.CAP_TAB_RE
build_report = BUILDER.build_report
parse_md_ast = BUILDER.parse_md_ast
validate_heading_numbering = BUILDER.validate_heading_numbering

MD_PATH = ROOT / "docs/report/course_report_vi.md"
BUILDER_PATH = ROOT / "scripts/build_dut_report.py"


def test_builder_has_no_hardcoded_report_content() -> None:
    src = BUILDER_PATH.read_text(encoding="utf-8")
    for forbidden in ("Trần Đức Long", "Phan Thị Thảo Tiên", "Huỳnh Hữu Hùng", "ABBREVIATIONS = ["):
        assert forbidden not in src, f"Hardcoded report content found in builder: {forbidden!r}"


def test_markdown_ast_headings_and_appendix_tables() -> None:
    post = frontmatter.load(str(MD_PATH))
    assert post.metadata.get("title")
    assert post.metadata.get("abbreviations")

    blocks = parse_md_ast(post.content)
    headings = [(blk[1], blk[2]) for blk in blocks if blk[0] == "h" and blk[1] in (2, 3, 4)]
    validate_heading_numbering(headings)

    tab_nums = [
        m.group(1)
        for blk in blocks
        if blk[0] == "table" and blk[1] and (m := CAP_TAB_RE.match(blk[1].strip()))
    ]
    assert "A.1" in tab_nums
    assert "B.1" in tab_nums
    assert "B.2" in tab_nums

    fig_nums = [
        m.group(1)
        for blk in blocks
        if blk[0] == "p" and (m := CAP_FIG_RE.match(blk[1]))
    ]
    assert len(fig_nums) >= 14


def test_generated_docx_navigation_and_pdf_outlines(tmp_path: Path) -> None:
    out_docx = tmp_path / "test_report.docx"
    out_pdf = tmp_path / "test_report.pdf"
    n_toc, n_figs, n_tabs = build_report(MD_PATH, out_docx, out_pdf)
    assert n_toc >= 40
    assert n_figs >= 14
    assert n_tabs >= 15

    with zipfile.ZipFile(out_docx) as zf:
        root = etree.fromstring(zf.read("word/document.xml"))
        styles_root = etree.fromstring(zf.read("word/styles.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    qn_name = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}name"
    bookmarks = {el.get(qn_name) for el in root.findall(".//w:bookmarkStart", ns)}
    anchors = {el.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}anchor") for el in root.findall(".//w:hyperlink", ns)}
    assert anchors, "Expected clickable hyperlinks in TOC/Lists"
    missing = anchors - bookmarks
    assert not missing, f"Broken internal hyperlink anchors: {missing}"

    for st in styles_root.findall(".//w:style", ns):
        sid = st.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}styleId")
        if sid in ("Normal", "Heading1", "Heading2", "Heading3", "Caption"):
            for color_el in st.findall(".//w:color", ns):
                assert "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}themeColor" not in color_el.attrib

    reader = PdfReader(str(out_pdf))
    assert reader.outline, "Expected PDF outline bookmarks for fast navigation"
    cover_text = reader.pages[0].extract_text() or ""
    assert cover_text.count("Sinh viên thực hiện:") == 1
    full_pdf_text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
    for broken_tok in ("\\boldsymbol", "\\mathrm", "\\mathbf", "*{", "}*"):
        assert broken_tok not in full_pdf_text, f"Broken math token {broken_tok!r} found in PDF"
    link_count = sum(
        1
        for page in reader.pages[:6]
        for annot in (page.get("/Annots") or [])
        if annot.get_object().get("/Subtype") == "/Link"
    )
    assert link_count >= n_toc + n_figs + n_tabs
