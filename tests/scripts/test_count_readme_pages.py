import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "count_readme_pages.py"


def run(tmp_path, text, *extra):
    md = tmp_path / "doc.md"
    md.write_text(text, encoding="utf-8")
    r = subprocess.run([sys.executable, str(SCRIPT), "--readme", str(md), *extra],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8")
    if r.returncode == 2:
        pytest.skip("nenhum conversor de PDF disponível")
    assert r.returncode == 0, r.stderr
    return r


def pages(r):
    return int(r.stdout.split(":")[1].split()[0])


def test_short_is_one_page(tmp_path):
    assert pages(run(tmp_path, "# Oi\n\nTexto curto.\n")) == 1


def test_long_has_more_pages(tmp_path):
    text = "\n\n".join(f"Parágrafo {i} " + "texto " * 40 for i in range(300))
    r = run(tmp_path, text)
    assert pages(r) > 5
    assert "passa do limite" in r.stdout


def test_missing_image_warns(tmp_path):
    r = run(tmp_path, '![x](nao/existe.png)\n\n<img src="outra.png" width="100">\n')
    assert "nao/existe.png" in r.stderr and "outra.png" in r.stderr
    assert pages(r) == 1


def test_table_ok(tmp_path):
    r = run(tmp_path, "| a | b |\n|---|---|\n| 1 | 2 |\n")
    assert pages(r) == 1


def test_keep_pdf(tmp_path):
    out = tmp_path / "saida.pdf"
    run(tmp_path, "texto\n", "--keep-pdf", str(out))
    assert out.read_bytes().startswith(b"%PDF")
