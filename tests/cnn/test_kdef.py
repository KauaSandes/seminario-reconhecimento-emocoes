"""Testes do carregador do KDEF e do experimento do nojo (KDEF falso, CPU, sem rede)."""
from __future__ import annotations

import functools
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import skimage.data

from src.cnn import exp_kdef_nojo, kdef
from src.common import data as common_data
from src.common.metrics import REPO_ROOT, validate_record

FAKE_FILES = ["AF01DIS.JPG", "AF01DIHL.JPG", "AF01DIFL.JPG", "BM02HAS.JPG", "AM03NES.JPG",
              "BF04ANHL.JPG", "AF05SAS.JPG", "AF06SUS.JPG", "AF07AFS.JPG"]


def test_parse_kdef_name():
    info = kdef.parse_kdef_name("AF01DIS.JPG")
    assert info == {"session": "A", "gender": "F", "identity": "01", "emotion": "DI",
                    "angle": "S", "subject": "F01"}
    info = kdef.parse_kdef_name("bm35affr.jpg")
    assert (info["session"], info["gender"], info["identity"], info["emotion"], info["angle"]) == \
        ("B", "M", "35", "AF", "FR")
    assert kdef.parse_kdef_name("AF01DIHL.jpeg")["angle"] == "HL"
    for bad in ["._AF01DIS.JPG", ".DS_Store", "AF01DIS.png", "AF36DIS.JPG", "AF00DIS.JPG",
                "CF01DIS.JPG", "AF01XXS.JPG", "AF01DIX.JPG", "foto.jpg"]:
        assert kdef.parse_kdef_name(bad) is None, bad


def test_parse_afraid_vs_session_gender():
    # o "AF" do início é sessão+gênero; a emoção AF fica nas posições 5-6
    assert kdef.parse_kdef_name("AF01AFS.JPG")["emotion"] == "AF"
    assert kdef.parse_kdef_name("AF01NES.JPG")["emotion"] == "NE"


@pytest.fixture(scope="module")
def fake_img() -> np.ndarray:
    g = cv2.cvtColor(skimage.data.astronaut(), cv2.COLOR_RGB2GRAY)
    x, y, w, h = 177, 66, 95, 95  # rosto detectado no astronauta
    crop = g[max(y - int(w * .8), 0):y + int(h * 1.8), max(x - int(w * .8), 0):x + int(w * 1.8)]
    return cv2.resize(crop, (562, 762))


@pytest.fixture
def fake_kdef(tmp_path, fake_img):
    root = tmp_path / "kdef_fake" / "KDEF"
    (root / "AF01").mkdir(parents=True)
    for name in FAKE_FILES:
        ok, buf = cv2.imencode(".jpg", fake_img)
        (root / "AF01" / name).write_bytes(buf.tobytes())
    ok, buf = cv2.imencode(".jpg", np.full((762, 562), 128, np.uint8))  # sem rosto
    (root / "AF01" / "BF09HAS.JPG").write_bytes(buf.tobytes())
    (root / "AF01" / "readme.txt").write_text("fora do padrão")
    (root / "AF01" / "._AF01DIS.JPG").write_bytes(b"lixo")
    return root


def test_load_kdef_shapes_labels_filter_cache(fake_kdef, tmp_path):
    cache = tmp_path / "cache"
    X, y, subj, stats = kdef.load_kdef(fake_kdef, cache_dir=cache)  # ângulos S, HL, HR
    assert X.dtype == np.uint8 and X.shape == (len(y), 48, 48)
    assert y.dtype == np.int64 and len(subj) == len(y)
    # 8 imagens S/HL/HR com nome válido e rosto (FL fica de fora) + 1 sem rosto
    assert stats["files"] == 9 and stats["no_face"] == 1 and stats["used"] == len(y) == 8
    assert stats["by_angle"] == {"HL": 2, "S": 6}
    assert stats["by_emotion"]["DI"] == 2
    assert int((y == 1).sum()) == 2 and int((y == 2).sum()) == 1 and int((y == 6).sum()) == 1
    assert set(subj) >= {"F01", "M02"}

    # cache usado e reusado
    assert len(list(cache.glob("*.npz"))) == 1
    X2, y2, s2, stats2 = kdef.load_kdef(fake_kdef, cache_dir=cache)
    assert np.array_equal(X, X2) and np.array_equal(y, y2) and np.array_equal(subj, s2)
    assert stats2 == stats

    # filtro de ângulo e de emoção
    _, y3, _, st3 = kdef.load_kdef(fake_kdef, angles=("FL",), cache_dir=cache)
    assert list(y3) == [1] and st3["by_angle"] == {"FL": 1}
    _, y4, _, _ = kdef.load_kdef(fake_kdef, emotions=["DI"], cache_dir=cache)
    assert set(y4) == {1}


def test_load_kdef_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="kdef.se"):
        kdef.load_kdef(tmp_path / "nao_existe", cache_dir=tmp_path / "c")
    (tmp_path / "vazio").mkdir()
    with pytest.raises(FileNotFoundError):
        kdef.load_kdef(tmp_path / "vazio", cache_dir=tmp_path / "c")


def _snapshot(path: Path) -> set:
    return {p for p in path.rglob("*") if "__pycache__" not in p.parts}


def _run(argv_extra, tmp_path, monkeypatch, calls):
    real = common_data.load_fer2013

    def spy(split, *a, **k):
        calls.append(split)
        return real(split, *a, **k)

    monkeypatch.setattr(common_data, "load_fer2013", spy)
    # o cache do KDEF vai para o tmp, nunca para data/processed
    monkeypatch.setattr(exp_kdef_nojo, "load_kdef",
                        functools.partial(kdef.load_kdef, cache_dir=tmp_path / "kdef_cache"))
    out = tmp_path / "out"
    exp_kdef_nojo.main(["--epochs", "1", "--limit-batches", "2", "--batch-size", "16", "--device", "cpu",
                        "--out-dir", str(out), *argv_extra])
    return out


def test_experiment_all_conditions(fake_data, fake_kdef, tmp_path, monkeypatch):
    before = {d: _snapshot(REPO_ROOT / d) for d in ("results", "data", "reports")
              if (REPO_ROOT / d).exists()}
    calls: list = []
    out = _run(["--kdef-root", str(fake_kdef)], tmp_path, monkeypatch, calls)
    jsons = sorted(out.glob("*.json"))
    assert len(jsons) == 5
    for p in jsons:
        rec = json.loads(p.read_text(encoding="utf-8"))
        validate_record(rec)
        assert rec["split"] == "val" and rec["dataset"] == "fer2013"
    assert (out / "resumo.md").read_text(encoding="utf-8").count("cnn_scratch") >= 1
    assert "test" not in calls
    assert not list(out.glob("*.png"))
    for d, snap in before.items():
        assert _snapshot(REPO_ROOT / d) == snap, d


def test_experiment_without_kdef(fake_data, tmp_path, monkeypatch):
    calls: list = []
    out = _run(["--kdef-root", str(tmp_path / "nada")], tmp_path, monkeypatch, calls)
    names = sorted(p.name for p in out.glob("*.json"))
    assert len(names) == 2
    assert any("fer_balance" in n for n in names) and not any("kdef" in n for n in names)
    assert "puladas" in (out / "resumo.md").read_text(encoding="utf-8")
    assert "test" not in calls


def test_experiment_sampler_cosine_resnet_head(fake_data, fake_kdef, tmp_path, monkeypatch, capsys):
    """Receita final do Kauã: sampler + cosine + fase da cabeça; fer_balance é pulada."""
    calls: list = []
    out = _run(["--kdef-root", str(fake_kdef), "--model", "resnet18", "--no-pretrained", "--size", "112",
                "--balance", "sampler", "--scheduler", "cosine", "--head-epochs", "1", "--epochs", "2",
                "--lr", "1e-4"], tmp_path, monkeypatch, calls)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*.json"))]
    assert len(recs) == 4
    for rec in recs:
        validate_record(rec)
        assert rec["method"].startswith("resnet18_") and rec["method"].endswith("_sampler")
    assert not any("fer_balance" in r["method"] for r in recs)
    text = (out / "resumo.md").read_text(encoding="utf-8")
    assert "balance=sampler" in text and "scheduler=cosine" in text and "fer_balance (pesos" in text
    log = capsys.readouterr().out
    assert "epoca 1 (cabeca)" in log and "epoca 2:" in log and "lr=1.00e-04" in log
    assert "test" not in calls


def test_cache_not_reused_when_root_or_file_changes(fake_kdef, tmp_path, fake_img):
    import shutil
    cache = tmp_path / "cache"
    kdef.load_kdef(fake_kdef, cache_dir=cache)
    other = tmp_path / "outra_raiz"
    shutil.copytree(fake_kdef, other)
    kdef.load_kdef(other, cache_dir=cache)
    assert len(list(cache.glob("*.npz"))) == 2  # raiz diferente: cache novo
    # arquivo alterado (tamanho diferente) na mesma raiz: cache novo
    ok, buf = cv2.imencode(".jpg", fake_img, [cv2.IMWRITE_JPEG_QUALITY, 30])
    (other / "AF01" / "AF01DIS.JPG").write_bytes(buf.tobytes())
    kdef.load_kdef(other, cache_dir=cache)
    assert len(list(cache.glob("*.npz"))) == 3
    kdef.load_kdef(other, cache_dir=cache, min_size=(90, 90))  # min_size diferente
    assert len(list(cache.glob("*.npz"))) == 4


def test_epoch_chosen_by_plain_ce(monkeypatch):
    import torch
    seen = []
    real = exp_kdef_nojo.engine.val_epoch

    def spy(model, loader, criterion, *a, **k):
        seen.append(criterion)
        return real(model, loader, criterion, *a, **k)

    monkeypatch.setattr(exp_kdef_nojo.engine, "val_epoch", spy)
    x = torch.randn(32, 1, 48, 48)
    y = torch.arange(32) % 7
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=16)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48 * 48, 7))
    heavy = torch.nn.CrossEntropyLoss(weight=torch.tensor([1e-3, 1e3, 1, 1, 1, 1, 1.]))
    r = exp_kdef_nojo.fit_unweighted_val(model, loader, loader, heavy, torch.optim.Adam(model.parameters()),
                                         "cpu", 2, 2, log=lambda *_: None)
    assert seen and all(c.weight is None for c in seen)
    assert r["best_epoch"] in (1, 2)
