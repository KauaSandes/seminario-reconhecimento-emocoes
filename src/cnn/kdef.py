"""Carregador do KDEF (Karolinska Directed Emotional Faces) para o experimento do nojo.

Experimento à parte: o KDEF NÃO faz parte do contrato de dados e nunca entra em validação
nem teste. As imagens ficam em ``data/raw/kdef/`` (fora do git; a licença proíbe redistribuir).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

from src.cnn.demo_logic import DEFAULT_MARGIN, crop_face, largest_box
from src.common.metrics import REPO_ROOT
from src.common.utils import detect_faces

KDEF_TO_FER: dict[str, int] = {"AN": 0, "DI": 1, "AF": 2, "HA": 3, "SA": 4, "SU": 5, "NE": 6}
ANGLES = ("S", "HL", "HR", "FL", "FR")
DEFAULT_ROOT = REPO_ROOT / "data" / "raw" / "kdef"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "processed"

# <sessão A|B><gênero F|M><id 01-35><emoção><ângulo>.JPG
_NAME_RE = re.compile(r"^([AB])([FM])(0[1-9]|[12][0-9]|3[0-5])(AF|AN|DI|HA|NE|SA|SU)(S|HL|HR|FL|FR)\.jpe?g$",
                      re.IGNORECASE)


def parse_kdef_name(name: str) -> dict | None:
    """Decompõe o nome oficial de um arquivo do KDEF; ``None`` se fora do padrão."""
    m = _NAME_RE.match(Path(name).name)
    if m is None:
        return None
    session, gender, identity, emotion, angle = (g.upper() for g in m.groups())
    return {"session": session, "gender": gender, "identity": identity, "emotion": emotion,
            "angle": angle, "subject": gender + identity}


def _read_gray(path: Path) -> np.ndarray | None:
    # imdecode + fromfile: cv2.imread falha com caminhos não ASCII no Windows
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def _count(values) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


def load_kdef(root=DEFAULT_ROOT, angles=("S", "HL", "HR"), emotions=None, margin=DEFAULT_MARGIN,
              cache_dir=DEFAULT_CACHE_DIR, use_cache=True, min_size=(80, 80)):
    """Lê o KDEF, recorta o maior rosto (Viola-Jones) e devolve ``(X, y, subjects, stats)``.

    X uint8 [N, 48, 48]; y int64 na ordem de rótulos da FER-2013; subjects str [N] (ex.: "F01").
    ``emotions``: códigos KDEF a manter (padrão: todos). Imagens sem rosto são descartadas e contadas.
    """
    root = Path(root)
    angles = tuple(a.upper() for a in angles)
    emo_set = None if emotions is None else {e.upper() for e in emotions}
    emo_tag = "all" if emo_set is None else "-".join(sorted(emo_set))

    valid = [(p, parse_kdef_name(p.name)) for p in sorted(root.rglob("*"))] if root.is_dir() else []
    valid = [(p, info) for p, info in valid if info is not None and p.is_file()]
    if not valid:
        raise FileNotFoundError(
            f"KDEF não encontrado em {root}. Peça o acesso em https://kdef.se/download-2/register "
            "e extraia o zip em data/raw/kdef/.")
    files = [(p, info) for p, info in valid
             if info["angle"] in angles and (emo_set is None or info["emotion"] in emo_set)]

    # assinatura: raiz resolvida, min_size, margem, filtros e lista de arquivos (nome e tamanho)
    sig = hashlib.sha256(json.dumps(
        [str(root.resolve()), list(min_size), f"{margin:.4f}", list(angles), emo_tag,
         [[p.relative_to(root).as_posix(), p.stat().st_size] for p, _ in files]]).encode()).hexdigest()
    cache = Path(cache_dir) / f"kdef_{'-'.join(angles)}_m{margin:.3f}_{emo_tag}_{sig[:12]}.npz"

    if use_cache and cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["signature"]) == sig:
                X, y, subjects = z["X"], z["y"].astype(np.int64), z["subjects"].astype(str)
                stats = {"files": int(z["files"]), "used": len(y), "no_face": int(z["no_face"]),
                         "by_emotion": _count(z["emotions"].astype(str)),
                         "by_angle": _count(z["angle_codes"].astype(str))}
                return X, y, subjects, stats

    imgs, labels, subjects, emos, angs, no_face = [], [], [], [], [], 0
    for p, info in files:
        gray = _read_gray(p)
        box = None if gray is None else largest_box(detect_faces(gray, min_size=min_size))
        if box is None:
            no_face += 1
            continue
        imgs.append(crop_face(gray, box, margin))
        labels.append(KDEF_TO_FER[info["emotion"]])
        subjects.append(info["subject"])
        emos.append(info["emotion"])
        angs.append(info["angle"])

    X = np.stack(imgs).astype(np.uint8) if imgs else np.zeros((0, 48, 48), dtype=np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    subj = np.asarray(subjects, dtype=str)
    stats = {"files": len(files), "used": len(y), "no_face": no_face,
             "by_emotion": _count(emos), "by_angle": _count(angs)}
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, signature=sig, X=X, y=y, subjects=subj, files=len(files), no_face=no_face,
                            emotions=np.asarray(emos, dtype=str), angle_codes=np.asarray(angs, dtype=str))
    return X, y, subj, stats
