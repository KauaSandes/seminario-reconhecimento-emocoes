"""Comparação Frente A × Frente B: tabela, robustez (val e teste) e matriz de confusão, a partir dos JSONs.

    python scripts/classic_report.py

Entram todos os métodos que tiverem JSON, inclusive os da Frente A: rode de novo depois do teste
das redes para atualizar a tabela e a Figura 1 do README.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common import data, degrade  # noqa: E402

DESCRIPTOR = {"pixels": "Pixels", "hog": "HOG", "gabor": "Gabor", "lbp": "LBP", "dct": "DCT"}
CLASSIFIER = {"linearsvc": "SVM linear", "rbfsvc": "SVM RBF (PCA)", "knn": "k-NN"}
FIXED = {"majority": "Classe majoritária", "cnn_scratch": "CNN do zero", "resnet18": "ResNet-18"}
KINDS = tuple(k for k in degrade.LEVELS if k != "none")
CLEAN_X = {"noise": 0, "blur": 1, "resolution": 48}
XLABEL = {"noise": "ruído gaussiano (σ)", "blur": "desfoque (núcleo)", "resolution": "resolução (px)"}


def label(method: str) -> str:
    if method in FIXED:
        return FIXED[method]
    d, _, c = method.partition("_")
    return f"{DESCRIPTOR.get(d, d)} + {CLASSIFIER.get(c, c)}"


def load(results_dir: Path) -> dict[tuple[str, str, str, int], dict]:
    out = {}
    for f in sorted(results_dir.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["dataset"] == "fer2013":
            out[(r["method"], r["split"], r["degradation"], r["level"])] = r
    return out


def _pct(r: dict | None) -> str:
    return "—" if r is None else f"{100 * r['accuracy']:.1f}%".replace(".", ",")


def _f1(r: dict | None) -> str:
    return "—" if r is None else f"{r['f1_macro']:.3f}".replace(".", ",")


def comparison_table(records: dict) -> str:
    methods = sorted({k[0] for k in records},
                     key=lambda m: records.get((m, "val", "none", 0), {}).get("f1_macro", 0.0))
    out = ["| Método | Acurácia (teste) | F1 macro (teste) | Acurácia (val.) | F1 macro (val.) | Inferência (ms) |",
           "|---|---|---|---|---|---|"]
    for m in methods:
        te, va = records.get((m, "test", "none", 0)), records.get((m, "val", "none", 0))
        ms = (te or va or {}).get("inference_ms_per_img", 0.0)
        out.append(f"| {label(m)} | {_pct(te)} | {_f1(te)} | {_pct(va)} | {_f1(va)} | "
                   f"{f'{ms:.2f}'.replace('.', ',')} |")
    return "\n".join(out) + "\n"


def robustness(records: dict, out: Path, split: str) -> None:
    """Acurácia × nível de cada degradação. Redes neurais tracejadas, clássicos em linha cheia."""
    methods = [m for m in sorted({k[0] for k in records}, key=label)
               if (m, split, "none", 0) in records
               and any((m, split, k, lvl) in records for k in KINDS for lvl in degrade.LEVELS[k])]
    if not methods:
        return
    name = "teste" if split == "test" else "validação"
    fig, axes = plt.subplots(1, len(KINDS), figsize=(4.6 * len(KINDS), 4.6), sharey=True)
    for ax, kind in zip(axes, KINDS):
        for i, m in enumerate(methods):
            pts = [(CLEAN_X[kind], records[(m, split, "none", 0)]["accuracy"])]
            pts += [(lvl, records[(m, split, kind, lvl)]["accuracy"])
                    for lvl in degrade.LEVELS[kind] if (m, split, kind, lvl) in records]
            is_cnn = records[(m, split, "none", 0)]["track"] == "cnn"
            ax.plot(*zip(*sorted(pts)), marker="s" if is_cnn else "o", ms=4, label=label(m),
                    color=plt.cm.tab10(i % 10), linestyle="--" if is_cnn else "-", linewidth=2 if is_cnn else 1.3)
        ax.set(xlabel=XLABEL[kind])
        ax.grid(alpha=0.3)
        if kind == "resolution":
            ax.invert_xaxis()  # a degradação cresce para a direita, como nos outros dois
    axes[0].set_ylabel(f"acurácia ({name})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out / f"robustez_fer2013_{split}.png", dpi=150)
    plt.close(fig)

    conds = [("limpo", "none", 0)] + [(f"{k} {lvl}", k, lvl) for k in KINDS for lvl in degrade.LEVELS[k]]
    lines = ["| Método | " + " | ".join(c[0] for c in conds) + " |", "|---" * (len(conds) + 1) + "|"]
    for m in methods:
        lines.append(f"| {label(m)} | " + " | ".join(_pct(records.get((m, split, k, l))) for _, k, l in conds) + " |")
    (out / f"robustez_fer2013_{split}_tabela.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def confusion(records: dict, out: Path) -> None:
    classic = [r for (m, split, kind, _), r in records.items()
               if split == "test" and kind == "none" and r["track"] == "classic"]
    if not classic:
        return
    best = max(classic, key=lambda r: r["f1_macro"])
    cm = np.array(best["confusion_matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7), data.EMOTIONS, rotation=45, ha="right")
    ax.set_yticks(range(7), data.EMOTIONS)
    ax.set(xlabel="previsto", ylabel="verdadeiro", title=f"{label(best['method'])} (teste)")
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="fração da classe verdadeira")
    fig.tight_layout()
    fig.savefig(out / "confusao_classico_test.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--extra-dirs", type=Path, nargs="*",
                   default=[REPO_ROOT / "reports" / "experiments" / "robustez_val"],
                   help="outras pastas de JSONs (padrão: a robustez na validação das duas frentes)")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "figures")
    a = p.parse_args(argv)
    records = load(a.results_dir)
    for d in a.extra_dirs:
        records.update(load(d) if d.is_dir() else {})
    if not records:
        raise SystemExit("nenhum JSON em " + str(a.results_dir))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    table = comparison_table(records)
    (a.out_dir / "comparacao_fer2013.md").write_text(table, encoding="utf-8")
    for split in ("val", "test"):
        robustness(records, a.out_dir, split)
    confusion(records, a.out_dir)
    sys.stdout.buffer.write(table.encode("utf-8"))


if __name__ == "__main__":
    main()
