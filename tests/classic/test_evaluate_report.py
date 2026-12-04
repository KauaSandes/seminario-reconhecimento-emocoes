"""Avaliação final no teste e tabela comparativa (dados sintéticos)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.classic import evaluate, train_classic
from src.common import data
from src.common.metrics import evaluate as make_record, save_results

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import classic_report  # noqa: E402

from tests.classic.test_classic import fer  # noqa: E402,F401  (fixture com a FER sintética)


def _fake(out, method, f1_hits, split="val", degradation="none", level=0, track="classic"):
    """Grava um JSON com ``f1_hits`` acertos em 7: mais acertos, F1 maior."""
    y = np.arange(7)
    pred = np.where(y < f1_hits, y, (y + 1) % 7)
    meta = {"method": method, "track": track, "dataset": "fer2013", "split": split, "degradation": degradation,
            "level": level, "train_time_s": 1.0, "inference_ms_per_img": 0.5, "seed": 42}
    save_results(make_record(y, pred, meta), out)


def test_select_methods_uses_the_best_val_classifier_of_each_descriptor(tmp_path):
    for method, hits in [("majority", 1), ("pixels_linearsvc", 2), ("hog_linearsvc", 3), ("hog_rbfsvc", 4),
                         ("gabor_linearsvc", 5), ("gabor_rbfsvc", 6), ("gabor_knn", 2), ("lbp_knn", 3),
                         ("lbp_linearsvc", 2), ("dct_rbfsvc", 4), ("resnet18", 7)]:
        _fake(tmp_path, method, hits)
    assert evaluate.select_methods(tmp_path) == [
        "majority", "pixels_linearsvc", "hog_linearsvc", "hog_rbfsvc", "gabor_rbfsvc", "lbp_knn",
        "dct_rbfsvc", "gabor_knn"]  # o k-NN do melhor descritor entra por último


def _train(fer, results, logs, *extra):
    assert train_classic.main([*fer, *extra, "--results-dir", str(results), "--log-dir", str(logs)]) == 0


def test_final_test_needs_the_flag_and_runs_only_once(fer, tmp_path, monkeypatch):
    results, logs = tmp_path / "results", tmp_path / "logs"
    _train(fer, results, logs, "--model", "majority")
    _train(fer, results, logs, "--features", "lbp", "--model", "knn")
    loaded = []
    real = data.load_fer2013
    monkeypatch.setattr(data, "load_fer2013", lambda split, *a, **k: (loaded.append(split), real(split, *a, **k))[1])
    args = [*fer, "--results-dir", str(results), "--log-dir", str(logs), "--methods", "majority", "lbp_knn"]

    with pytest.raises(SystemExit):
        evaluate.main(args)
    assert loaded == []

    assert evaluate.main([*args, "--i-know-this-is-the-final-test"]) == 0
    files = sorted(results.glob("lbp_knn_fer2013_test_*.json"))
    assert len(files) == 9 and len(list(results.glob("majority_fer2013_test_*.json"))) == 9
    before = files[0].read_text(encoding="utf-8")

    with pytest.raises(SystemExit):
        evaluate.main([*args, "--i-know-this-is-the-final-test"])
    assert files[0].read_text(encoding="utf-8") == before


def test_report_writes_table_and_figures(tmp_path):
    results, out = tmp_path / "results", tmp_path / "fig"
    for m, hits in [("majority", 1), ("lbp_knn", 3)]:
        _fake(results, m, hits)
        _fake(results, m, hits, split="test")
        _fake(results, m, hits - 1, split="test", degradation="noise", level=10)
    classic_report.main(["--results-dir", str(results), "--out-dir", str(out)])
    table = (out / "comparacao_fer2013.md").read_text(encoding="utf-8")
    assert "| LBP + k-NN |" in table and "| Classe majoritária |" in table
    assert "42,9%" in table  # 3 acertos em 7
    assert (out / "robustez_fer2013_test.png").is_file()
    assert (out / "robustez_fer2013_test_tabela.md").is_file()
    assert (out / "confusao_classico_test.png").is_file()


def test_val_robustness_writes_the_8_degraded_levels_and_never_loads_test(fer, tmp_path, monkeypatch):
    results, logs, robust = tmp_path / "results", tmp_path / "logs", tmp_path / "robust"
    _train(fer, results, logs, "--features", "dct", "--model", "knn")
    loaded = []
    real = data.load_fer2013
    monkeypatch.setattr(data, "load_fer2013", lambda split, *a, **k: (loaded.append(split), real(split, *a, **k))[1])
    args = [*fer, "--split", "val", "--results-dir", str(robust), "--log-dir", str(logs), "--methods", "dct_knn"]
    assert evaluate.main(args) == 0
    assert "test" not in loaded
    names = sorted(f.name for f in robust.glob("*.json"))
    assert len(names) == 8 and "dct_knn_fer2013_val_none_0.json" not in names
    assert evaluate.main(args) == 0  # validação pode repetir


def test_report_merges_frente_a_val_robustness(tmp_path):
    results, robust, out = tmp_path / "results", tmp_path / "robust", tmp_path / "fig"
    for m, hits, track in [("lbp_knn", 3, "classic"), ("resnet18", 6, "cnn")]:
        _fake(results, m, hits, track=track)
        _fake(robust, m, hits - 1, degradation="blur", level=5, track=track)
    classic_report.main(["--results-dir", str(results), "--extra-dirs", str(robust), "--out-dir", str(out)])
    table = (out / "robustez_fer2013_val_tabela.md").read_text(encoding="utf-8")
    assert "| ResNet-18 |" in table and "| LBP + k-NN |" in table
    assert (out / "robustez_fer2013_val.png").is_file()
