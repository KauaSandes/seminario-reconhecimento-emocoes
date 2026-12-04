"""Avaliação final dos métodos clássicos no teste da FER-2013: limpo e os 8 níveis de degradação.

    python -m src.classic.evaluate --split val                        # robustez na validação (8 níveis)
    python -m src.classic.evaluate --i-know-this-is-the-final-test   # teste: limpo + 8 níveis, uma vez só

O teste é usado uma única vez por método (CLAUDE.md, seção 5): sem a flag nada é carregado, e um
método que já tem JSON de teste é recusado. Os métodos e os hiperparâmetros saem só da validação:
os JSONs em ``results/`` e os logs em ``reports/experiments/classic_val/``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.classic.features import FEATURES
from src.classic.models import build_model
from src.classic.preprocess import preprocess
from src.classic.train_classic import LOG_DIR, _load
from src.common import data, degrade
from src.common.metrics import RESULTS_DIR, evaluate, save_results
from src.common.utils import ensure_utf8_stdio, set_seed

DESCRIPTORS = ("hog", "gabor", "lbp", "dct")
CLASSIFIERS = ("linearsvc", "rbfsvc", "knn")
DEGRADED = [(k, lvl) for k in degrade.LEVELS if k != "none" for lvl in degrade.LEVELS[k]]
RUNS = [("none", 0)] + DEGRADED
VAL_ROBUSTNESS_DIR = data.REPO_ROOT / "reports" / "experiments" / "robustez_val"


def select_methods(results_dir: Path | str) -> list[str]:
    """Métodos que vão ao teste, escolhidos pelo F1 macro da validação.

    Linhas de base, HOG + SVM linear, o melhor classificador de cada descritor e o k-NN do melhor descritor.
    """
    def f1(method: str) -> float | None:
        path = Path(results_dir) / f"{method}_fer2013_val_none_0.json"
        return json.loads(path.read_text(encoding="utf-8"))["f1_macro"] if path.is_file() else None

    chosen = [m for m in ("majority", "pixels_linearsvc", "hog_linearsvc") if f1(m) is not None]
    best = {}
    for d in DESCRIPTORS:
        scores = {f"{d}_{c}": f1(f"{d}_{c}") for c in CLASSIFIERS}
        scores = {m: v for m, v in scores.items() if v is not None}
        if scores:
            winner = max(scores, key=scores.get)
            best[d] = scores[winner]
            if winner not in chosen:
                chosen.append(winner)
    if best:
        knn = f"{max(best, key=best.get)}_knn"
        if f1(knn) is not None and knn not in chosen:
            chosen.append(knn)
    return chosen


def _save(args, method: str, track: str, y, pred, kind: str, level: int, train_time: float, ms: float) -> None:
    rec = evaluate(y, pred, {"method": method, "track": track, "dataset": "fer2013", "split": args.split,
                             "degradation": kind, "level": level, "train_time_s": train_time,
                             "inference_ms_per_img": ms, "seed": args.seed})
    save_results(rec, args.results_dir)
    print(f"{method:18s} {kind:10s} {level:<3d} acc={rec['accuracy']:.4f} f1_macro={rec['f1_macro']:.4f}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("val", "test"), default="test",
                   help="val: só os 8 níveis degradados (o limpo vem do treino); test: limpo + 8 níveis")
    p.add_argument("--i-know-this-is-the-final-test", action="store_true")
    p.add_argument("--methods", nargs="+", default=None, help="padrão: os escolhidos na validação")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", help="aceito por convenção; os clássicos rodam em CPU")
    p.add_argument("--results-dir", type=Path, default=None,
                   help="padrão: results/ no teste e reports/experiments/robustez_val/ na validação")
    p.add_argument("--log-dir", type=Path, default=LOG_DIR)
    p.add_argument("--csv-path", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--cache-path", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--splits-csv", type=Path, default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    ensure_utf8_stdio()
    is_test = args.split == "test"
    if is_test and not args.i_know_this_is_the_final_test:
        p.error("o teste é usado uma única vez: confirme com --i-know-this-is-the-final-test")
    if not is_test and args.i_know_this_is_the_final_test:
        p.error("--i-know-this-is-the-final-test só vale com --split test")
    if args.results_dir is None:
        args.results_dir = RESULTS_DIR if is_test else VAL_ROBUSTNESS_DIR

    # A escolha usa os JSONs da validação limpa, que ficam junto dos do teste (results/).
    methods = args.methods or select_methods(args.results_dir if is_test else RESULTS_DIR)
    done = [m for m in methods if (args.results_dir / f"{m}_fer2013_test_none_0.json").exists()]
    if is_test and done:
        p.error(f"já têm resultado no teste e não rodam de novo: {done}")
    # Confere todos os logs antes de carregar o teste.
    logs = {m: json.loads((args.log_dir / f"{m}.json").read_text(encoding="utf-8")) for m in methods if m != "majority"}

    set_seed(args.seed)
    Xtr, ytr = _load("train", args)
    runs = RUNS if is_test else DEGRADED
    Xte, yte = _load(args.split, args)
    degraded = {run: degrade.apply_degradation(Xte, *run, seed=args.seed) for run in runs}
    print(f"treino {len(Xtr)}, {args.split} {len(Xte)}, métodos: {methods}", flush=True)

    if "majority" in methods:
        majority = int(np.bincount(ytr, minlength=data.NUM_CLASSES).argmax())
        for kind, level in runs:
            _save(args, "majority", "baseline", yte, np.full_like(yte, majority), kind, level, 0.0, 0.0)

    # Agrupa por descritor para extrair as características uma vez só.
    groups: dict[tuple[str, bool], list[str]] = {}
    for m, log in logs.items():
        groups.setdefault((log["features"], log["preprocess"]), []).append(m)
    for (name, use_prep), members in groups.items():
        def featurize(X, name=name, use_prep=use_prep):
            return FEATURES[name](preprocess(X) if use_prep else X)

        t0 = time.perf_counter()
        Ftr = featurize(Xtr)
        feat_time = time.perf_counter() - t0
        test_features = {}
        for run in runs:
            t0 = time.perf_counter()
            test_features[run] = (featurize(degraded[run]), time.perf_counter() - t0)
        for m in members:
            log = logs[m]
            model = build_model(log["model"], log["best"], n_samples=len(Ftr), n_features=Ftr.shape[1],
                                seed=args.seed, max_iter=log["max_iter"])
            t0 = time.perf_counter()
            model.fit(Ftr, ytr)
            train_time = feat_time + time.perf_counter() - t0
            for kind, level in runs:
                F, t_feat = test_features[(kind, level)]
                t0 = time.perf_counter()
                pred = model.predict(F)
                ms = 1000 * (t_feat + time.perf_counter() - t0) / len(F)
                _save(args, m, "baseline" if name == "pixels" else "classic", yte, pred, kind, level, train_time, ms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
