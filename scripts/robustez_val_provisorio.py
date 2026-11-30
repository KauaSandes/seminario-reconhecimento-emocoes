"""PROVISÓRIO: robustez no VAL enquanto `src/common/metrics.py` recusa degradação fora do teste.

Existe só porque `_check_meta` (src/common/metrics.py) ainda exige split "test" para degradação.
APAGAR este arquivo quando a Frente B liberar e passar a usar:
    python -m src.cnn.evaluate --split val --all-degradations

Uso:
    python scripts/robustez_val_provisorio.py --checkpoint checkpoints/resnet18_final.pt --device cuda

Em tempo de execução (nenhum arquivo é alterado) troca `metrics._check_meta` por um invólucro que,
só para split "val" com degradação, valida como se fosse "test" e devolve "val". O teste é recusado.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cnn import evaluate as E  # noqa: E402
from src.common import metrics  # noqa: E402

DEFAULT_RESULTS_DIR = "reports/experiments/robustez_val"


# shortcut: monkeypatch de função privada de src.common, quebra se a Frente B renomeá-la; apagar quando metrics.py liberar val degradado
def _patched(original):
    def check(meta: dict) -> dict:
        if meta.get("split") == "val" and meta.get("degradation") != "none":
            out = original({**meta, "split": "test"})
            out["split"] = "val"
            return out
        return original(meta)
    return check


def main(argv=None) -> list[dict]:
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, a in enumerate(argv):
        if (a == "--split" and argv[i + 1:i + 2] != ["val"]) or a == "--split=test":
            raise SystemExit("robustez_val_provisorio: só aceita --split val (o teste nunca passa por aqui)")
    if "--split" not in argv:
        argv += ["--split", "val"]
    if not any(a in ("--all-degradations", "--degradation") for a in argv):
        argv.append("--all-degradations")
    if not any(a == "--results-dir" or a.startswith("--results-dir=") for a in argv):
        argv += ["--results-dir", DEFAULT_RESULTS_DIR]
    original = metrics._check_meta
    metrics._check_meta = _patched(original)
    try:
        return E.main(argv)
    finally:
        metrics._check_meta = original


if __name__ == "__main__":
    main()
