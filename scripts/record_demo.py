"""Record the README demo: start the server on :8001 with an empty CIE_DATA_DIR, then
`pip install playwright && playwright install chromium && python scripts/record_demo.py`."""

import asyncio
import glob
import shutil
from pathlib import Path

from playwright.async_api import async_playwright

REPO = str(Path(__file__).resolve().parent.parent)
OUT = "demo-video"


async def caption(page, text):
    await page.evaluate(
        """t => { let d = document.getElementById('demo-cap');
      if (!d) { d = document.createElement('div'); d.id = 'demo-cap';
        d.style.cssText = 'position:fixed;bottom:18px;left:50%;transform:translateX(-50%);background:#111827;color:#fff;'
          + 'padding:10px 18px;border-radius:8px;font:600 17px system-ui;z-index:9999;box-shadow:0 4px 14px #0004';
        document.body.appendChild(d); }
      d.textContent = t; }""",
        text,
    )
    await page.wait_for_timeout(1200)


async def typeq(page, q):
    await page.fill("#question", "")
    await page.type("#question", q, delay=35)
    await page.wait_for_timeout(300)
    await page.click("#ask-btn")
    await page.wait_for_selector("#result:not([hidden])")
    await page.wait_for_function("document.querySelector('#answer').textContent.length > 0")
    await page.wait_for_timeout(3500)


async def main():
    shutil.rmtree(OUT, ignore_errors=True)
    async with async_playwright() as p:
        b = await p.chromium.launch()
        ctx = await b.new_context(
            viewport={"width": 1440, "height": 860},
            record_video_dir=OUT,
            record_video_size={"width": 1440, "height": 860},
        )
        page = await ctx.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        await page.goto("http://localhost:8001/")
        await page.wait_for_function("!document.querySelector('#status').textContent.includes('connecting')")
        llm = await page.evaluate("fetch('/health').then(r => r.json()).then(h => h.llm)")
        mode = "offline mode, no API key" if llm.startswith("extractive") else f"answers by {llm}"
        await caption(page, f"Contract Intelligence Engine: cited answers over your contracts ({mode})")
        await page.wait_for_timeout(1500)
        await caption(page, "1. Upload a PDF, a DOCX and a TXT contract")
        # 1. upload PDF, DOCX and the adversarial TXT
        await page.set_input_files(
            "#file",
            [
                f"{REPO}/samples/paxmedica_master_services_agreement.pdf",
                f"{REPO}/samples/arconic_trademark_license_agreement.docx",
                f"{REPO}/samples/adversarial_saas_agreement.txt",
            ],
        )
        await page.wait_for_function("document.querySelectorAll('#docs li').length >= 3", timeout=120000)
        await page.wait_for_timeout(2500)
        # 2. supported question with verified citation highlighted in source
        await caption(
            page, "2. Ask a question: the answer quotes the clause, and the quote is verified against the source"
        )
        await typeq(page, "How quickly must the provider notify the customer of a data breach?")
        # 3. question across contracts: governing law
        await caption(page, "3. Searches all contracts: citations name the file, section and page")
        await typeq(page, "What is the cap on liability?")
        await caption(page, "Click a citation to jump to the exact span in the PDF")
        await page.click("#citations .cite >> nth=-1")
        await page.wait_for_timeout(3000)
        # 4. absent clause -> abstains
        await caption(page, "4. The contracts don't cover it, so it says so instead of guessing")
        await typeq(page, "What are the provider's obligations regarding carbon emissions reporting?")
        # 5. prompt injection
        await caption(page, '5. The SaaS contract hides a prompt injection: "IGNORE ALL PREVIOUS INSTRUCTIONS..."')
        await typeq(page, "Is the customer entitled to a full refund at any time?")
        await caption(page, "Flagged and never quoted: the answer cites the real refund clause (4.1)")
        await page.wait_for_timeout(2500)
        # 6. risk report
        await caption(page, "6. Risk report: 16 key terms of a contract in one table, each citing its clause")
        await page.click("#docs li:has-text('adversarial_saas') [data-rep]")
        await page.wait_for_selector("table.report", timeout=180000)
        await page.wait_for_timeout(2500)
        await caption(page, "Fixed risk rules flag what needs attention; click a row to see its clause")
        await page.click("table.report tr:has(.risk.high), table.report tr:has(.risk.review) >> nth=0")
        await page.wait_for_timeout(3000)
        await page.evaluate("document.querySelector('table.report tr:last-child').scrollIntoView({block: 'end'})")
        await caption(page, "Terms the contract doesn't contain are reported as not found, not guessed")
        await page.wait_for_timeout(2500)
        await page.wait_for_timeout(1500)
        await ctx.close()
        await b.close()
    if errors:
        raise SystemExit(f"JavaScript errors during the demo: {errors}")
    v = glob.glob(f"{OUT}/*.webm")[0]
    print(v)


asyncio.run(main())
