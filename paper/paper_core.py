#!/usr/bin/env python3
"""
Shared Data Loader, Book Typography CSS, Math Markup Helpers, and Cross-Platform Headless PDF Compiler
for the Standalone Research Paper:
  "Constructive Analysis of the 4D SU(3) Yang-Mills Crossover Window beta in [5.4, 6.2]:
   Balaban Multiscale Matching, Tomboulis Character-Positive RG Flows, Complex-beta Fisher Zeros,
   and Spectral Mass Gap Bounds"
by H. Pavliuk (2026).

Zero hardcoded numerical results: reads all three deterministic engine JSON artifacts directly.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def sha64(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_all_engine_data(root: Path) -> dict:
    """Load all deterministic verification & live IBM hardware JSONs and portable relative figure paths."""
    paths = {
        "e1": root / "engine1_su3_characters_tomboulis_rg/results_engine1_su3_tomboulis_rg.json",
        "e2": root / "engine2_balaban_kp_matching_bounds/results_engine2_balaban_kp_bounds.json",
        "e3": root / "engine3_4d_su3_mc_fisher_zeros/results_engine3_4d_su3_mc_zeros.json",
        "e4": root / "engine4_quantum_su3_circuit/results_engine4_quantum_su3_circuit.json",
        "hw1": root / "engine4_quantum_su3_circuit/results_ibm_hardware_su3.json",
        "hw2": root / "engine4_quantum_su3_circuit/results_ibm_boundary_5whys.json",
    }
    fig_rels = {
        "f1": "engine1_su3_characters_tomboulis_rg/fig_engine1_su3_tomboulis_rg.png",
        "f2": "engine2_balaban_kp_matching_bounds/fig_engine2_balaban_kp_bounds.png",
        "f3": "engine3_4d_su3_mc_fisher_zeros/fig_engine3_4d_su3_mc_zeros.png",
        "f4": "engine4_quantum_su3_circuit/fig_engine4_quantum_su3_circuit.png",
        "f5": "engine4_quantum_su3_circuit/fig_ibm_hardware_su3.png",
        "f6": "engine4_quantum_su3_circuit/fig_ibm_boundary_5whys.png",
    }
    figs = {}
    for fk, rel in fig_rels.items():
        if not (root / rel).exists():
            raise FileNotFoundError(f"Missing verified figure: {root / rel}")
        figs[fk] = f"../{rel}"

    data = {}
    shas = {}
    shas_full = {}
    for k, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing verified JSON: {p}")
        data[k] = json.loads(p.read_text(encoding="utf-8"))
        shas[k] = sha16(p)
        shas_full[k] = sha64(p)
    return {"d": data, "sha": shas, "sha_full": shas_full, "fig": figs, "paths": paths}


def frac(num: str, den: str) -> str:
    return f'<span class="frac"><span class="num">{num}</span><span class="den">{den}</span></span>'


def sqrt_box(expr: str) -> str:
    return f'<span class="sqrt-wrap"><span class="sqrt-sym">&radic;</span><span class="sqrt-body">{expr}</span></span>'


def big_br(ch: str) -> str:
    return f'<span class="big-br">{ch}</span>'


def op_lim(sym: str, top: str, bot: str) -> str:
    return (
        f'<span class="op-wrap">'
        f'<span class="op-top">{top}</span>'
        f'<span class="op-sym">{sym}</span>'
        f'<span class="op-bot">{bot}</span>'
        f'</span>'
    )


def eq_block(expr: str, eq_num: str) -> str:
    return (
        f'<div class="eq-row">'
        f'<div class="eq-main">{expr}</div>'
        f'<div class="eq-num">({eq_num})</div>'
        f'</div>'
    )


def book_css(running_header: str, page_word: str) -> str:
    return f"""
  @page {{
    size: A4;
    margin: 23mm 21mm 23mm 21mm;
    @top-left {{
      content: "{running_header}";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.6pt;
      color: #607285;
      letter-spacing: 0.25px;
      border-bottom: 0.5pt solid #d0dae4;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @top-right {{
      content: "H. Pavliuk (2026)";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.6pt;
      color: #607285;
      border-bottom: 0.5pt solid #d0dae4;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @bottom-center {{
      content: "{page_word} " counter(page) " / " counter(pages);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8.4pt;
      color: #4f6275;
    }}
  }}
  @page :first {{
    margin: 19mm 19mm 19mm 19mm;
    @top-left {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
    @bottom-center {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    font-size: 10.8pt;
    line-height: 1.56;
    color: #1a222b;
    max-width: 900px;
    margin: 0 auto;
    padding: 0;
  }}

  .title-page {{
    min-height: 252mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 14mm 8mm 8mm 8mm;
    border-top: 6px solid #0d253f;
    border-bottom: 4px solid #1b4f72;
    background: linear-gradient(180deg, #f7fafd 0%, #ffffff 35%, #ffffff 100%);
    page-break-after: always;
  }}
  .tp-kicker {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.8pt;
    font-weight: 700;
    letter-spacing: 2.0px;
    text-transform: uppercase;
    color: #1b4f72;
    margin-bottom: 12px;
  }}
  .tp-title {{
    font-size: 21.5pt;
    line-height: 1.22;
    font-weight: 700;
    color: #0d253f;
    margin: 0 0 12px 0;
  }}
  .tp-subtitle {{
    font-size: 11.8pt;
    line-height: 1.42;
    color: #344e67;
    font-style: italic;
    margin: 0 0 22px 0;
    padding-bottom: 16px;
    border-bottom: 1.8px solid #c9d8e6;
  }}
  .tp-author-block {{ margin: 14px 0 20px 0; }}
  .tp-author {{ font-size: 13.5pt; font-weight: 700; color: #102a43; margin-bottom: 4px; }}
  .tp-affil {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 9.2pt; color: #486581; }}
  .tp-master-preview {{
    background: #f0f5fa;
    border: 1.2px solid #b8cde0;
    border-left: 4.5px solid #0d253f;
    border-radius: 4px;
    padding: 12px 15px;
    margin: 18px 0;
  }}
  .tp-master-label {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.8pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.1px;
    color: #1b4f72;
    margin-bottom: 6px;
  }}
  .tp-meta-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px 16px;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.4pt;
    color: #334e68;
    border-top: 1px solid #d9e2ec;
    padding-top: 12px;
  }}
  .tp-meta-grid strong {{ color: #0d253f; }}
  .tp-local-banner {{
    background: #fff8e1;
    border: 1px solid #e6b800;
    border-left: 4px solid #b26a00;
    padding: 7px 11px;
    margin-top: 12px;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.2pt;
    color: #5d3a00;
  }}

  .chapter-start {{ page-break-before: always; }}
  .ch-header {{
    border-bottom: 2px solid #0d253f;
    margin-bottom: 13px;
    padding-bottom: 5px;
    page-break-after: avoid;
  }}
  .ch-num {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.3pt;
    font-weight: 700;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    color: #1b4f72;
    margin-bottom: 3px;
  }}
  .ch-title {{
    font-size: 15.8pt;
    font-weight: 700;
    color: #0d253f;
    line-height: 1.24;
    margin: 0;
  }}
  h2 {{
    font-size: 12.0pt;
    color: #102a43;
    margin: 15px 0 6px 0;
    border-bottom: 0.8px solid #d4dfe8;
    padding-bottom: 2px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.5pt;
    color: #1b4f72;
    margin: 11px 0 4px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 8px 0; text-align: justify; hyphens: auto; }}
  ul, ol {{ margin: 4px 0 9px 0; padding-left: 20px; }}
  li {{ margin-bottom: 4px; text-align: justify; }}

  .box {{
    background: #f8fbfe;
    border: 1px solid #cddbe8;
    border-left: 3.5px solid #1b4f72;
    border-radius: 3px;
    padding: 9px 13px;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  .note-box {{
    background: #f4f9f6;
    border: 1px solid #c3decb;
    border-left: 3.5px solid #2e7d32;
    border-radius: 3px;
    padding: 9px 13px;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  .note-box .box-title {{ color: #1b5e20; }}
  .theorem-box {{
    background: #f5f7fb;
    border: 1.2px solid #b5c6dc;
    border-left: 4px solid #163a63;
    border-radius: 3px;
    padding: 10px 14px;
    margin: 12px 0;
    page-break-inside: avoid;
  }}
  .theorem-box .box-title {{ color: #163a63; }}
  .proof-box {{
    background: #fcfdff;
    border-left: 2.2px solid #8aa4bf;
    padding: 6px 14px;
    margin: 7px 0 13px 4px;
    font-size: 10.1pt;
  }}
  .qed {{ float: right; font-weight: 700; color: #163a63; }}
  .nogo-box {{
    background: #fff7f7;
    border: 1px solid #f2c6c6;
    border-left: 4px solid #b71c1c;
    border-radius: 3px;
    padding: 9px 13px;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  .nogo-box .box-title {{ color: #9c1a1a; }}
  .open-box {{
    background: #fffcf2;
    border: 1px solid #ead8a4;
    border-left: 4px solid #b26a00;
    border-radius: 3px;
    padding: 9px 13px;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  .open-box .box-title {{ color: #8c5200; }}
  .box-title {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin-bottom: 5px;
    color: #0d253f;
  }}

  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 9px 0;
    padding: 3px 6px;
    page-break-inside: avoid;
  }}
  .eq-main {{
    flex: 1;
    text-align: center;
    font-family: "Cambria Math", "Georgia", serif;
    font-size: 10.5pt;
    line-height: 1.35;
    color: #0e1a26;
  }}
  .eq-num {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.6pt;
    color: #52677c;
    margin-left: 10px;
    white-space: nowrap;
  }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 2px;
    font-size: 0.92em;
    line-height: 1.15;
  }}
  .frac .num {{ border-bottom: 1px solid #1a222b; padding: 0 3px 1px 3px; }}
  .frac .den {{ padding: 1px 3px 0 3px; }}
  .big-br {{ font-size: 1.5em; font-weight: 300; vertical-align: middle; padding: 0 2px; color: #102a43; }}
  .sqrt-wrap {{ display: inline-flex; align-items: stretch; vertical-align: middle; margin: 0 2px; }}
  .sqrt-sym {{ font-size: 1.4em; line-height: 1.0; display: flex; align-items: center; padding-right: 1px; }}
  .sqrt-body {{ display: inline-block; border-top: 1px solid #1a222b; padding: 2px 3px 0 3px; }}
  .op-wrap {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 3px;
    line-height: 1.0;
  }}
  .op-sym {{ font-size: 1.6em; line-height: 0.95; }}
  .op-top, .op-bot {{ font-size: 0.68em; color: #243b53; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0 12px 0;
    font-size: 8.4pt;
    font-family: "Segoe UI", Arial, sans-serif;
    page-break-inside: avoid;
  }}
  table.long-table {{ page-break-inside: auto; }}
  table.long-table tr {{ page-break-inside: avoid; page-break-after: auto; }}
  th, td {{
    border: 1px solid #c5d4e2;
    padding: 4.5px 6px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #102a43;
    color: #ffffff;
    font-weight: 600;
    font-size: 8.1pt;
  }}
  tr:nth-child(even) td {{ background: #f7fafd; }}

  figure {{
    margin: 11px 0 13px 0;
    padding: 6px;
    border: 1px solid #d4dfe8;
    border-radius: 3px;
    background: #ffffff;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    max-height: 148mm;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  figcaption {{
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 8.1pt;
    color: #3b4f63;
    margin-top: 5px;
    text-align: left;
    line-height: 1.38;
  }}

  .tag {{
    display: inline-block;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 7.1pt;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 3px;
    white-space: nowrap;
  }}
  .t-thm {{ background: #e3f2fd; color: #0d47a1; }}
  .t-der {{ background: #e8f5e9; color: #1b5e20; }}
  .t-mc  {{ background: #fff3e0; color: #b25e00; }}
  .t-nogo {{ background: #ffebee; color: #b71c1c; }}
  .t-open {{ background: #f3e5f5; color: #6a1b9a; }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.5pt;
    background: #eef3f8;
    padding: 0.5px 3.5px;
    border-radius: 2.5px;
    color: #102a43;
  }}
  .bib-list {{ font-size: 8.5pt; line-height: 1.42; padding-left: 22px; }}
  .bib-list li {{ margin-bottom: 4px; }}
"""


def _find_headless_browser() -> Path:
    for exe in ("msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(exe)
        if found:
            return Path(found)
    pf86 = os.environ.get("ProgramFiles(x86)", "")
    pf64 = os.environ.get("ProgramFiles", "")
    candidates = [
        Path(pf86) / "Microsoft/Edge/Application/msedge.exe" if pf86 else None,
        Path(pf64) / "Microsoft/Edge/Application/msedge.exe" if pf64 else None,
        Path(pf64) / "Google/Chrome/Application/chrome.exe" if pf64 else None,
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
    ]
    for cand in candidates:
        if cand is not None and cand.exists():
            return cand
    raise FileNotFoundError("No Chromium/Edge executable found for headless PDF compilation.")


def compile_html_to_pdf(html_path: Path, pdf_path: Path) -> int:
    browser = _find_headless_browser()
    with tempfile.TemporaryDirectory(prefix="su3_balaban_pdf_") as tmp_profile:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--disable-extensions",
            "--no-first-run",
            f"--user-data-dir={tmp_profile}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size < 10000:
            raise RuntimeError(
                f"Headless PDF print failed (rc={res.returncode}): {res.stderr[:400]}"
            )
    return pdf_path.stat().st_size
