import json

import pytest

from scripts import robustez_val_provisorio as R
from scripts import robustness_figures as F
from src.cnn.models import build_model, save_checkpoint
from src.common import degrade, metrics

DEGRADED = [(k, lvl) for k in degrade.LEVELS if k != "none" for lvl in degrade.LEVELS[k]]


def base(tmp_path, *extra):
    ckpt = tmp_path / "cnn_scratch.pt"
    save_checkpoint(ckpt, build_model("cnn_scratch", pretrained=False), name="cnn_scratch", size=None,
                    epoch=1, val_loss=1.0, history=[], args={})
    return ["--checkpoint", str(ckpt), "--device", "cpu", "--workers", "0",
            "--results-dir", str(tmp_path / "out"), *extra]


def test_val_degraded_written_and_patch_restored(fake_data, tmp_path):
    original = metrics._check_meta
    recs = R.main(base(tmp_path))
    files = sorted((tmp_path / "out").glob("*.json"))
    assert len(files) == len(DEGRADED) == len(recs)
    got = set()
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        assert r["split"] == "val" and 0.0 <= r["accuracy"] <= 1.0
        got.add((r["degradation"], r["level"]))
    assert got == set(DEGRADED)
    assert metrics._check_meta is original  # o monkeypatch não vaza
    meta = {"method": "x", "track": "cnn", "dataset": "fer2013", "split": "val", "degradation": "noise",
            "level": 10, "train_time_s": 0, "inference_ms_per_img": 0, "seed": 42}
    with pytest.raises(ValueError):
        metrics._check_meta(meta)


def test_test_split_refused(fake_data, tmp_path):
    with pytest.raises(SystemExit):
        R.main(base(tmp_path, "--split", "test", "--i-know-this-is-the-final-test"))
    assert not list((tmp_path / "out").glob("*.json"))


def test_figures(tmp_path):
    res, clean = tmp_path / "res", tmp_path / "clean"
    res.mkdir()
    clean.mkdir()
    methods = ["resnet18", "cnn_scratch"]
    for m in methods:
        for k, lvl in [("none", 0)] + DEGRADED:
            d = clean if k == "none" else res
            (d / f"{m}_fer2013_val_{k}_{lvl}.json").write_text(json.dumps(
                {"method": m, "split": "val", "degradation": k, "level": lvl, "accuracy": 0.5, "f1_macro": 0.4}))
    assert len(F.load_table(res, clean, methods)) == 2 * (len(DEGRADED) + len(F.KINDS))
    out = tmp_path / "fig"
    F.main(["--results-dir", str(res), "--clean-dir", str(clean), "--out-dir", str(out)])
    assert {p.name for p in out.iterdir()} == {"robustez_val_noise.png", "robustez_val_blur.png",
                                               "robustez_val_resolution.png", "robustez_val_tabela.md"}
    assert "| resnet18 | limpo | 0.500 | 0.400 |" in (out / "robustez_val_tabela.md").read_text(encoding="utf-8")
