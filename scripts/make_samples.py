"""Build demo contracts from the CUAD test set (CC BY 4.0, The Atticus Project).

Usage: python scripts/make_samples.py path/to/cuad/test.json
Writes one PDF, one DOCX and one TXT contract to samples/.
"""

import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from cie.chunking import _boundaries

PICKS = {
    "PAXMEDICA,INC_07_02_2020-EX-10.12-Master Service Agreement": "paxmedica_master_services_agreement.pdf",
    "ArconicRolledProductsCorp_20191217_10-12B_EX-2.7_11923804_EX-2.7_Trademark License Agreement": "arconic_trademark_license_agreement.docx",
    "LohaCompanyltd_20191209_F-1_EX-10.16_11917878_EX-10.16_Supply Agreement": "lohas_supply_contract.txt",
}
OUT = Path(__file__).resolve().parent.parent / "samples"


def paragraphs(text: str) -> list[str]:
    b = _boundaries(text) + [len(text)]
    return [text[s:e].strip() for s, e in zip(b, b[1:]) if text[s:e].strip()]


def write_pdf(path: Path, title: str, paras: list[str]):
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = [Paragraph(escape(title), styles["Title"])]
    for p in paras:
        story += [Paragraph(escape(p), styles["BodyText"]), Spacer(1, 4)]
    SimpleDocTemplate(str(path), pagesize=LETTER, title=title).build(story)


def write_docx(path: Path, title: str, paras: list[str]):
    import docx

    d = docx.Document()
    d.add_heading(title, level=1)
    for p in paras:
        d.add_paragraph(p)
    d.save(str(path))


def main(test_json: str):
    data = {d["title"]: d["paragraphs"][0]["context"] for d in json.load(open(test_json))["data"]}
    OUT.mkdir(exist_ok=True)
    for title, name in PICKS.items():
        paras = paragraphs(data[title])
        path = OUT / name
        if name.endswith(".pdf"):
            write_pdf(path, title.split("-")[-1].strip(), paras)
        elif name.endswith(".docx"):
            write_docx(path, title.split("_")[-1].strip(), paras)
        else:
            path.write_text("\n\n".join(paras) + "\n")
        print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
