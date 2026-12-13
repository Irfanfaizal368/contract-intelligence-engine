import io

import pytest

from cie.chunking import chunk_document
from cie.errors import DocumentParseError, NoExtractableText, UnsupportedFileType
from cie.parsing import parse_document

from .conftest import SAMPLES


def test_pdf_has_pages_and_offsets():
    data = (SAMPLES / "paxmedica_master_services_agreement.pdf").read_bytes()
    doc = parse_document("msa.pdf", data)
    assert doc.page_count == 5
    chunks = chunk_document(doc)
    assert chunks[-1].page_end == 5
    for c in chunks:
        assert doc.text[c.start : c.end] == c.text
        assert len(c.text) <= 1200


def test_docx_parses():
    doc = parse_document("tm.docx", (SAMPLES / "arconic_trademark_license_agreement.docx").read_bytes())
    assert "TRADEMARK LICENSE AGREEMENT" in doc.text


def test_line_headings_become_sections():
    doc = parse_document("saas.txt", (SAMPLES / "adversarial_saas_agreement.txt").read_bytes())
    sections = [c.section for c in chunk_document(doc, min_chars=50)]
    assert any("> 8.2 Each party" in s for s in sections)
    assert any(s.startswith("10. Governing Law") for s in sections)


def test_inline_headings_split_flattened_text():
    text = (
        "1. Definitions. "
        + "Terms have meanings. " * 3
        + "2. Term. "
        + "This lasts two years. " * 3
        + "3. Termination. "
        + "Either party may end it. " * 3
    ).encode()
    chunks = chunk_document(parse_document("a.txt", text), min_chars=10)
    assert [c.section.split()[0] for c in chunks] == ["1.", "2.", "3."]


def test_long_section_is_windowed_with_overlap():
    sentence = "The supplier shall deliver goods on time and in good condition. "
    doc = parse_document("a.txt", ("1. Delivery. " + sentence * 60).encode())
    chunks = chunk_document(doc, max_chars=500)
    assert len(chunks) > 3
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[1].start < chunks[0].end  # one-sentence overlap


@pytest.mark.parametrize(
    "name,data,exc",
    [
        ("a.exe", b"MZ....", UnsupportedFileType),
        ("a.txt", b"", NoExtractableText),
        ("a.txt", b"   \n  ", NoExtractableText),
        ("a.pdf", b"not a pdf at all", DocumentParseError),
        ("a.pdf", b"%PDF-1.4 garbage", DocumentParseError),
        ("a.docx", b"PK broken", DocumentParseError),
    ],
)
def test_bad_inputs(name, data, exc):
    with pytest.raises(exc):
        parse_document(name, data)


def test_scanned_pdf_without_text_is_rejected():
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.rect(100, 100, 200, 200, fill=1)  # an "image" page with no text layer
    c.showPage()
    c.save()
    with pytest.raises(NoExtractableText):
        parse_document("scan.pdf", buf.getvalue())


def test_encrypted_pdf_is_rejected():
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(SAMPLES / "paxmedica_master_services_agreement.pdf")
    writer = PdfWriter()
    for p in reader.pages:
        writer.add_page(p)
    writer.encrypt("secret")
    buf = io.BytesIO()
    writer.write(buf)
    with pytest.raises(DocumentParseError, match="password"):
        parse_document("locked.pdf", buf.getvalue())
