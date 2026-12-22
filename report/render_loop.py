"""Build vector Figure 2 with D2 0.12.0 and Edge (or Chromium via Playwright).
uv run --isolated --no-project --with playwright python report/render_loop.py
Set D2_BIN to the portable d2 executable when it is outside PATH.
"""
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from playwright.sync_api import sync_playwright

base = Path(__file__).resolve().parent
with TemporaryDirectory() as tmp, sync_playwright() as pw:
    svg = Path(tmp) / "loop.svg"
    subprocess.run([os.environ.get("D2_BIN", "d2"), "--layout", "elk", "--pad", "8",
                    str(base / "assay_loop.d2"), str(svg)], check=True)
    _, _, width, height = map(int, ElementTree.parse(svg).getroot().get("viewBox").split())
    edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    browser = pw.chromium.launch(channel="msedge" if edge.exists() else None)
    page = browser.new_page(viewport={"width": width, "height": height})
    page.set_content("<style>@page{margin:0}body{margin:0}svg{display:block}</style>" +
                     svg.read_text(encoding="utf-8").split("?>")[-1])
    page.evaluate("document.fonts.ready")
    page.pdf(path=str(base / "generated/assay_loop.pdf"), print_background=True,
             width=f"{width}px", height=f"{height}px", page_ranges="1")
    browser.close()
