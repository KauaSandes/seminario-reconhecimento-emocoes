"""Converte um Markdown para PDF A4 e conta as páginas (limite do relatório).

Uso: python scripts/count_readme_pages.py [--readme CAMINHO] [--keep-pdf CAMINHO]
                                          [--keep-html CAMINHO] [--limit 5]
Código de saída: 0 se conseguiu contar, 2 se não há conversor disponível.
"""
from __future__ import annotations

import argparse
import html as html_lib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]
PLACEHOLDER_CM = 6

CSS = """
@page { size: A4; margin: 2.5cm }
html { font-family: %(font)s, "Liberation Serif", serif; font-size: 12pt; line-height: 1.15 }
body { margin: 0 }
p, li { margin: 0 0 0.5em 0 }
img { max-width: 100%%; height: auto }
table { border-collapse: collapse; font-size: 10pt; margin: 0 0 0.5em 0 }
th, td { border: 0.5pt solid #000; padding: 2pt 4pt }
pre, code { font-family: "Courier New", monospace; font-size: 10pt }
pre { white-space: pre-wrap; word-wrap: break-word }
.missing-img { height: %(ph)dcm; border: 0.5pt dashed #888; box-sizing: border-box }
"""


def render_html(md_text: str, base_dir: Path, font: str) -> tuple[str, list[str]]:
    """Markdown -> HTML; troca imagens inexistentes por retângulo de 6 cm."""
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": True}).enable("table").enable("strikethrough")
    body = md.render(md_text)
    missing: list[str] = []

    def fix(match: re.Match) -> str:
        tag = match.group(0)
        src_m = re.search(r"""src\s*=\s*["']([^"']*)["']""", tag)
        if not src_m:
            return tag
        src = html_lib.unescape(src_m.group(1))
        if re.match(r"^(https?:|data:|file:)", src):
            return tag
        path = (base_dir / src).resolve()
        if not path.is_file():
            missing.append(src)
            return '<div class="missing-img"></div>'
        return tag.replace(src_m.group(0), f'src="{path.as_uri()}"')

    body = re.sub(r"<img\b[^>]*>", fix, body, flags=re.I)
    css = CSS % {"font": f'"{font}"', "ph": PLACEHOLDER_CM}
    doc = (f'<!doctype html><html><head><meta charset="utf-8"><style>{css}</style>'
           f"</head><body>{body}</body></html>")
    return doc, missing


def find_chrome() -> str | None:
    for name in ("chrome", "msedge", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return next((p for p in CHROME_PATHS if os.path.isfile(p)), None)


def print_playwright(html_path: Path, pdf_path: Path) -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto(html_path.as_uri())
            page.pdf(path=str(pdf_path), prefer_css_page_size=True, print_background=True)
            browser.close()
        return pdf_path.is_file()
    except Exception:
        return False


def print_chrome(html_path: Path, pdf_path: Path, tmp: Path) -> bool:
    chrome = find_chrome()
    if not chrome:
        return False
    cmd = [chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           f"--user-data-dir={tmp / 'chrome-profile'}",
           f"--print-to-pdf={pdf_path}", html_path.as_uri()]
    try:
        subprocess.run(cmd, check=False, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return pdf_path.is_file() and pdf_path.stat().st_size > 0


def try_pandoc(readme: Path, pdf_path: Path, font: str) -> bool:
    if not shutil.which("pandoc"):
        return False
    cmd = ["pandoc", str(readme), "-o", str(pdf_path), "-V", "geometry:margin=2.5cm",
           "-V", "fontsize=12pt", "-V", "papersize=a4", "-V", "linestretch=1.15",
           "-V", f"mainfont={font}", "--resource-path", str(readme.parent)]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and pdf_path.is_file()


def count_pages(pdf_path: Path) -> int:
    try:
        import fitz
    except ImportError:
        data = pdf_path.read_bytes()
        return len(re.findall(rb"/Type\s*/Page(?![s\w])", data))
    with fitz.open(pdf_path) as doc:
        return doc.page_count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--readme", type=Path, default=ROOT / "README.md")
    ap.add_argument("--keep-pdf", type=Path)
    ap.add_argument("--keep-html", type=Path)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--font", default="Times New Roman")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    readme = args.readme.resolve()
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        pdf = tmp / "out.pdf"
        html_path = tmp / "out.html"
        html_doc, missing = render_html(readme.read_text(encoding="utf-8"), readme.parent, args.font)
        html_path.write_text(html_doc, encoding="utf-8")
        if missing:
            print(f"AVISO: {len(missing)} imagem(ns) não encontrada(s); "
                  f"reservados {PLACEHOLDER_CM} cm cada:", file=sys.stderr)
            for m in missing:
                print(f"  - {m}", file=sys.stderr)

        # pandoc não reserva espaço para imagens ausentes: só vale sem faltas
        ok = ((not missing and try_pandoc(readme, pdf, args.font))
              or print_playwright(html_path, pdf) or print_chrome(html_path, pdf, tmp))
        if not ok:
            print("Nenhum conversor disponível (pandoc, playwright ou Chrome/Edge).", file=sys.stderr)
            return 2

        pages = count_pages(pdf)
        if args.keep_pdf:
            shutil.copyfile(pdf, args.keep_pdf)
        if args.keep_html:
            shutil.copyfile(html_path, args.keep_html)

    diff = args.limit - pages
    tail = f"sobram {diff}" if diff >= 0 else f"passa do limite em {-diff}"
    print(f"{readme.name}: {pages} páginas (limite {args.limit}; {tail})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
