import json

import pytest

from src.cnn import evaluate as E
from src.cnn.models import build_model, save_checkpoint
from src.common import degrade
from src.common.metrics import validate_record

N_DEG = sum(len(degrade.LEVELS[k]) for k in degrade.LEVELS if k != "none")

# src/common/metrics.py ainda recusa degradação com split "val" (só aceita "test"); strict=True
# avisa quando a Frente B liberar, para tirar a marca.
val_degraded = pytest.mark.xfail(raises=ValueError, strict=True, reason="common.metrics só aceita degradação no teste")


def make_ckpt(tmp_path, name="cnn_scratch", size=None, args=None):
    path = tmp_path / f"{name}.pt"
    save_checkpoint(path, build_model(name, pretrained=False), name=name, size=size, epoch=1,
                    val_loss=1.0, history=[], args=args or {})
    return str(path)


def run(tmp_path, ckpt, *extra):
    out = tmp_path / "out"
    recs = E.main(["--checkpoint", ckpt, "--workers", "0", "--device", "cpu", "--results-dir", str(out), *extra])
    return recs, sorted(out.glob("*.json"))


def test_val_clean_rejected(fake_data, tmp_path):
    with pytest.raises(SystemExit):  # o val limpo já vem do treino
        run(tmp_path, make_ckpt(tmp_path))


def test_resnet_mode_and_record(fake_data, tmp_path):
    recs, files = run(tmp_path, make_ckpt(tmp_path, "resnet18", 112), "--split", "test",
                      "--i-know-this-is-the-final-test", "--batch-size", "16", "--limit-batches", "1")
    validate_record(json.loads(files[0].read_text(encoding="utf-8")))
    assert recs[0]["method"] == "resnet18" and recs[0]["track"] == "cnn" and len(files) == N_DEG + 1


@val_degraded
def test_val_single_degradation(fake_data, tmp_path):
    recs, _ = run(tmp_path, make_ckpt(tmp_path), "--degradation", "noise", "--level", "10")
    assert (recs[0]["degradation"], recs[0]["level"]) == ("noise", 10)


@val_degraded
def test_val_all_degradations(fake_data, tmp_path):
    recs, files = run(tmp_path, make_ckpt(tmp_path), "--all-degradations")
    assert len(files) == N_DEG == len(recs)
    assert {(r["degradation"], r["level"]) for r in recs} == set(E.all_degraded())
    assert all(r["split"] == "val" for r in recs)


def test_test_requires_flag(fake_data, tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, make_ckpt(tmp_path), "--split", "test")


def test_test_runs_clean_plus_all(fake_data, tmp_path):
    recs, files = run(tmp_path, make_ckpt(tmp_path), "--split", "test", "--i-know-this-is-the-final-test")
    assert len(files) == N_DEG + 1
    assert all(r["split"] == "test" for r in recs)
    assert {(r["degradation"], r["level"]) for r in recs} == {("none", 0), *E.all_degraded()}


@pytest.mark.parametrize("extra", [
    ["--degradation", "noise"],
    ["--level", "10"],
    ["--degradation", "noise", "--level", "7"],
    ["--degradation", "noise", "--level", "10", "--all-degradations"],
    ["--i-know-this-is-the-final-test"],
    ["--split", "test", "--i-know-this-is-the-final-test", "--all-degradations"],
    ["--split", "test", "--i-know-this-is-the-final-test", "--degradation", "noise", "--level", "10"],
])
def test_invalid_combinations(fake_data, tmp_path, extra):
    with pytest.raises(SystemExit):
        run(tmp_path, make_ckpt(tmp_path), *extra)


def test_train_time_from_checkpoint(fake_data, tmp_path):
    t = ["--split", "test", "--i-know-this-is-the-final-test", "--limit-batches", "1"]
    recs, _ = run(tmp_path, make_ckpt(tmp_path, args={"train_time_s": 12.5}), *t)
    assert recs[0]["train_time_s"] == 12.5
    recs, _ = run(tmp_path, make_ckpt(tmp_path), *t)
    assert recs[0]["train_time_s"] == 0.0


def test_val_clean_with_tta(fake_data, tmp_path):
    recs, files = run(tmp_path, make_ckpt(tmp_path), "--tta")
    validate_record(json.loads(files[0].read_text(encoding="utf-8")))
    assert recs[0]["method"] == "cnn_scratch_tta" and recs[0]["split"] == "val" and len(files) == 1
