"""Render ds_report.md -> styled HTML -> PDF (headless Edge)."""
import base64
import subprocess
from pathlib import Path
import markdown

ROOT = Path(r"C:\Users\adith\Desktop\i")
md_text = (ROOT / "ds_report.md").read_text(encoding="utf-8")

# embed the charts inline so the PDF is self-contained
charts = [
    ("01_performance_overview.png", "Figure 1 — Performance and behaviour by sentiment regime"),
    ("02_distribution_diagnostics.png", "Figure 2 — Distributional diagnostics justifying non-parametric tests"),
    ("03_trader_archetypes.png", "Figure 3 — Trader archetypes (KMeans, k=3)"),
    ("04_feature_importance.png", "Figure 4 — Out-of-sample predictors of a profitable day"),
    ("05_timeline.png", "Figure 5 — Sentiment regime vs aggregate daily PnL over time"),
]
figs = ["\n\n---\n\n# Appendix — Figures\n"]
for fn, cap in charts:
    p = ROOT / "outputs" / fn
    if p.exists():
        b64 = base64.b64encode(p.read_bytes()).decode()
        figs.append(f'<figure><img src="data:image/png;base64,{b64}">'
                    f'<figcaption>{cap}</figcaption></figure>')
md_text += "\n".join(figs)

body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "toc"])

CSS = """
@page { size: A4; margin: 16mm 14mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-size: 10.2pt;
       line-height: 1.5; color: #1a1a1a; max-width: 100%; }
h1 { font-size: 19pt; color: #0d2b45; border-bottom: 2.5px solid #0d2b45;
     padding-bottom: 5px; margin-top: 22px; }
h1:first-child { margin-top: 0; }
h2 { font-size: 14pt; color: #14507a; margin-top: 20px;
     border-bottom: 1px solid #d0d7de; padding-bottom: 3px; }
h3 { font-size: 11.5pt; color: #14507a; margin-top: 15px; }
table { border-collapse: collapse; width: 100%; margin: 11px 0; font-size: 8.9pt;
        page-break-inside: avoid; }
th { background: #0d2b45; color: #fff; padding: 6px 8px; text-align: left;
     font-weight: 600; }
td { padding: 5px 8px; border-bottom: 1px solid #e1e4e8; }
tr:nth-child(even) td { background: #f6f8fa; }
code { background: #f0f3f6; padding: 1px 4px; border-radius: 3px;
       font-family: Consolas, monospace; font-size: 9pt; }
pre { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 5px;
      padding: 9px; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { border-left: 4px solid #14507a; margin: 11px 0; padding: 7px 14px;
             background: #f0f6fb; color: #24292f; }
strong { color: #0d2b45; }
hr { border: none; border-top: 1px solid #d0d7de; margin: 20px 0; }
figure { margin: 16px 0; page-break-inside: avoid; text-align: center; }
figure img { max-width: 100%; border: 1px solid #d0d7de; border-radius: 4px; }
figcaption { font-size: 8.6pt; color: #57606a; margin-top: 5px; font-style: italic; }
ol, ul { padding-left: 22px; }
li { margin: 3px 0; }
"""

html = f"<!DOCTYPE html><html><head><meta charset='utf-8'>" \
       f"<title>Trader Performance vs Bitcoin Market Sentiment</title>" \
       f"<style>{CSS}</style></head><body>{body}</body></html>"

html_path = ROOT / "ds_report.html"
html_path.write_text(html, encoding="utf-8")

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
pdf_path = ROOT / "ds_report.pdf"
subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}", html_path.as_uri()],
               check=True, timeout=180)
print(f"HTML: {html_path}")
print(f"PDF : {pdf_path}  ({pdf_path.stat().st_size/1024:.0f} KB)")
