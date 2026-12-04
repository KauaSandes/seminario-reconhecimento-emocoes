"""Escolhe os parâmetros dos descritores na validação (LinearSVC com C fixo). Nunca carrega o teste.

    python scripts/classic_sweep.py

Grava ``reports/experiments/classic_val/descritores.csv``. O melhor de cada descritor vira o valor
padrão em ``src/classic/features.py``.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from src.classic.features import FEATURES  # noqa: E402
from src.classic.models import build_model  # noqa: E402
from src.classic.preprocess import preprocess  # noqa: E402
from src.common import data  # noqa: E402
from src.common.utils import ensure_utf8_stdio, set_seed  # noqa: E402

VARIANTS = [("gabor", {"grid": g}) for g in (1, 4, 6)] \
    + [("lbp", {"grid": g}) for g in (4, 6, 8, 12)] \
    + [("dct", {"n_coefs": n}) for n in (50, 100, 200, 400, 800)]
C = 0.01


def run(name: str, params: dict) -> dict:
    set_seed(42)
    Xtr, ytr, _ = data.load_fer2013("train")
    Xva, yva, _ = data.load_fer2013("val")
    t0 = time.perf_counter()
    Ftr, Fva = FEATURES[name](preprocess(Xtr), **params), FEATURES[name](preprocess(Xva), **params)
    model = build_model("linearsvc", {"C": C}, n_samples=len(Ftr), n_features=Ftr.shape[1], seed=42).fit(Ftr, ytr)
    pred = model.predict(Fva)
    row = {"features": name, "params": " ".join(f"{k}={v}" for k, v in params.items()), "dims": Ftr.shape[1],
           "accuracy": round(float(accuracy_score(yva, pred)), 4),
           "f1_macro": round(float(f1_score(yva, pred, average="macro", zero_division=0)), 4),
           "seconds": round(time.perf_counter() - t0, 1)}
    print(row, flush=True)
    return row


def main() -> None:
    ensure_utf8_stdio()
    data.load_fer2013("val")  # monta o cache uma vez, antes de abrir os processos
    rows = Parallel(n_jobs=4)(delayed(run)(n, p) for n, p in VARIANTS)
    out = REPO_ROOT / "reports" / "experiments" / "classic_val" / "descritores.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
