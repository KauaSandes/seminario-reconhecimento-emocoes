import json

import pytest
import torch
from torch import nn

from src.cnn import engine
from src.cnn.datasets import make_loaders
from src.cnn.models import load_checkpoint
from src.cnn.train_resnet import main as main_resnet
from src.cnn.train_scratch import main as main_scratch
from src.common.metrics import validate_record


def _setup(lr, model):
    loaders = make_loaders("small", 32, 0, splits=("train", "val"))
    return loaders, torch.optim.Adam(model.parameters(), lr=lr), nn.CrossEntropyLoss()


def _linear():
    return nn.Sequential(nn.Flatten(), nn.Linear(2304, 7))


def test_fit_two_epochs_restores_best(fake_data):
    model = _linear()
    loaders, opt, crit = _setup(1e-2, model)
    r = engine.fit(model, loaders.train, loaders.val, crit, opt, "cpu", 2, 5, log=lambda *_: None)
    assert len(r["history"]) == 2
    _, _, loss, _ = engine.predict(model, loaders.val, "cpu", crit)
    assert abs(loss - r["best_val_loss"]) < 1e-5


def test_fit_early_stop(fake_data):
    model = _linear()
    loaders, opt, crit = _setup(0.0, model)  # lr=0: a perda de val nunca melhora
    r = engine.fit(model, loaders.train, loaders.val, crit, opt, "cpu", 10, 2, log=lambda *_: None)
    assert len(r["history"]) == 3 and r["best_epoch"] == 1


def test_fit_diverged_raises(fake_data):
    model = _linear()
    loaders, opt, _ = _setup(1e-2, model)
    nan_loss = lambda out, y: out.sum() * float("nan")  # noqa: E731
    with pytest.raises(RuntimeError, match="divergiu"):
        engine.fit(model, loaders.train, loaders.val, nan_loss, opt, "cpu", 2, 5, log=lambda *_: None)


def test_make_scheduler():
    opt = torch.optim.Adam(_linear().parameters(), lr=0.1)
    sl = torch.optim.lr_scheduler
    assert engine.make_scheduler("none", opt, 5) is None
    assert isinstance(engine.make_scheduler("plateau", opt, 5), sl.ReduceLROnPlateau)
    assert isinstance(engine.make_scheduler("cosine", opt, 5), sl.CosineAnnealingLR)
    with pytest.raises(ValueError):
        engine.make_scheduler("xyz", opt, 5)


def _lrs(name, epochs, monkeypatch=None):
    model = _linear()
    loaders, opt, crit = _setup(0.1, model)
    if monkeypatch:  # perda de val constante: nunca melhora
        monkeypatch.setattr(engine, "val_epoch", lambda *a: (1.0, 0.5))
    sched = engine.make_scheduler(name, opt, epochs)
    r = engine.fit(model, loaders.train, loaders.val, crit, opt, "cpu", epochs, 99, max_batches=1,
                   log=lambda *_: None, scheduler=sched)
    return [h["lr"] for h in r["history"]]


def test_fit_lr_cosine(fake_data):
    lrs = _lrs("cosine", 4)
    assert lrs[0] == pytest.approx(0.1) and lrs[1] < lrs[0] and lrs[3] < lrs[2] < lrs[1]


def test_fit_lr_plateau_halves(fake_data, monkeypatch):
    # melhora na época 1, depois 3 épocas ruins (> patience=2): lr cai na época 5
    assert _lrs("plateau", 5, monkeypatch) == pytest.approx([0.1] * 4 + [0.05])


def test_fit_lr_constant_without_scheduler(fake_data):
    assert _lrs("none", 3) == [0.1] * 3


def _check(tmp_path, name):
    rec = json.loads(next((tmp_path / "res").glob(f"{name}_*.json")).read_text())
    validate_record(rec)
    assert rec["split"] == "val"
    _, ckpt = load_checkpoint(tmp_path / "ck" / f"{name}.pt")
    assert ckpt["name"] == name


COMMON = ["--epochs", "1", "--limit-batches", "2", "--workers", "0", "--device", "cpu"]


def test_main_scratch(fake_data, tmp_path):
    main_scratch(COMMON + ["--ckpt-dir", str(tmp_path / "ck"), "--results-dir", str(tmp_path / "res")])
    _check(tmp_path, "cnn_scratch")


def test_main_resnet(fake_data, tmp_path):
    main_resnet(COMMON + ["--size", "112", "--no-pretrained", "--head-epochs", "1",
                          "--ckpt-dir", str(tmp_path / "ck"), "--results-dir", str(tmp_path / "res")])
    _check(tmp_path, "resnet18")


def test_checkpoint_train_time_and_scheduler(fake_data, tmp_path):
    main_scratch(COMMON + ["--scheduler", "cosine", "--ckpt-dir", str(tmp_path / "ck"),
                           "--results-dir", str(tmp_path / "res")])
    _, ckpt = load_checkpoint(tmp_path / "ck" / "cnn_scratch.pt")
    assert isinstance(ckpt["args"]["train_time_s"], float) and ckpt["args"]["train_time_s"] > 0
    assert ckpt["args"]["scheduler"] == "cosine"


def test_label_smoothing_and_erasing_flags(fake_data, tmp_path):
    main_scratch(COMMON + ["--label-smoothing", "0.1", "--erasing", "0.5", "--ckpt-dir", str(tmp_path / "ck"),
                           "--results-dir", str(tmp_path / "res")])
    _, ckpt = load_checkpoint(tmp_path / "ck" / "cnn_scratch.pt")
    assert (ckpt["args"]["label_smoothing"], ckpt["args"]["erasing"]) == (0.1, 0.5)


def test_predict_tta_matches_flip_average(fake_data):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(48 * 48, 7))
    loader = make_loaders("small", 8, 0, 42, splits=("val",)).val
    y, p, loss, _ = engine.predict(model, loader, "cpu", nn.CrossEntropyLoss(), tta=True)
    x, _ = next(iter(loader))
    with torch.no_grad():
        avg = (model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)) / 2
    assert (p[:len(x)] == avg.argmax(1).numpy()).all() and loss is not None and loss > 0


def test_fit_keep_last_runs_all_epochs(fake_data):
    model = _linear()
    loaders, opt, crit = _setup(0.0, model)  # lr=0: a perda nunca melhora, mas keep_last não para cedo
    r = engine.fit(model, loaders.train, loaders.val, crit, opt, "cpu", epochs=4, patience=1,
                   max_batches=1, log=lambda *_: None, keep_last=True)
    assert len(r["history"]) == 4 and r["best_epoch"] == 4
