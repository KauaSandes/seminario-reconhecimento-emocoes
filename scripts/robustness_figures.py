"""Figuras e tabela de robustez (val) a partir dos JSONs do contrato.

    python scripts/robustness_figures.py [--results-dir reports/experiments/robustez_val]
        [--clean-dir results] [--methods resnet18 cnn_scratch] [--out-dir reports/figures]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import degrade  # noqa: E402

KINDS = tuple(k for k in degrade.LEVELS if k != "none")
# nível de referência (limpo) à esquerda e rótulo do eixo, por tipo
CLEAN_LEVEL = {"noise": 0, "blur": 1, "resolution": 48}
XLABEL = {"noise": "ruído gaussiano (σ)", "blur": "desfoque gaussiano (ksize)",
          "resolution": "resolução (px, volta a 48)"}
TITLE = {"noise": "ruído", "blur": "desfoque", "resolution": "resolução"}


def load_table(results_dir, clean_dir, methods) -> list[dict]:
    """Linhas {method, degradation, kind, level, x, accuracy, f1_macro}.

    O limpo entra uma vez por tipo (``kind``) como ponto de referência, com degradation "none".
    """
    rows = []
    for m in methods:
        clean = Path(clean_dir) / f"{m}_fer2013_val_none_0.json"
        files = [clean] + sorted(Path(results_dir).glob(f"{m}_fer2013_val_*.json"))
        for f in files:
            if not f.exists():
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            if r["method"] != m or r["split"] != "val" or (f != clean and r["degradation"] == "none"):
                continue
            for k in (KINDS if r["degradation"] == "none" else (r["degradation"],)):
                x = CLEAN_LEVEL[k] if r["degradation"] == "none" else r["level"]
                rows.append({"method": m, "degradation": r["degradation"], "kind": k, "level": r["level"],
                             "x": x, "accuracy": r["accuracy"], "f1_macro": r["f1_macro"]})
    return rows


def _table_md(rows, methods) -> str:
    conds = [("limpo", "none", 0)] + [(f"{k} {lvl}", k, lvl) for k in KINDS for lvl in degrade.LEVELS[k]]
    out = ["| método | condição | acurácia | F1 macro |", "|---|---|---|---|"]
    for m in methods:
        for name, k, lvl in conds:
            r = next((r for r in rows if r["method"] == m and r["degradation"] == k and r["level"] == lvl), None)
            if r:
                out.append(f"| {m} | {name} | {r['accuracy']:.3f} | {r['f1_macro']:.3f} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> list[Path]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="reports/experiments/robustez_val")
    p.add_argument("--clean-dir", default="results")
    p.add_argument("--methods", nargs="+", default=["resnet18", "cnn_scratch"])
    p.add_argument("--out-dir", default="reports/figures")
    a = p.parse_args(argv)
    rows = load_table(a.results_dir, a.clean_dir, a.methods)
    if not rows:
        raise SystemExit("nenhum JSON encontrado")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in KINDS:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, (key, name) in zip(axes, (("accuracy", "acurácia"), ("f1_macro", "F1 macro"))):
            for m in a.methods:
                pts = sorted((r["x"], r[key]) for r in rows if r["method"] == m and r["kind"] == k)
                if pts:
                    ax.plot(*zip(*pts), marker="o", label=m)
            ax.set(xlabel=XLABEL[k], ylabel=name, title=f"{name} × {TITLE[k]} (val)")
            ax.grid(alpha=0.3)
        axes[0].legend()
        fig.tight_layout()
        path = out / f"robustez_val_{k}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    md = out / "robustez_val_tabela.md"
    md.write_text(_table_md(rows, a.methods), encoding="utf-8")
    return paths + [md]


if __name__ == "__main__":
    main()
