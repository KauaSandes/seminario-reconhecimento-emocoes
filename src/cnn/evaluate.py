"""Avalia um checkpoint da Frente A e grava os JSONs do contrato (``results/``).

    python -m src.cnn.evaluate --checkpoint ... --degradation noise --level 10            # val degradado (o val limpo já vem do treino)
    python -m src.cnn.evaluate --checkpoint ... --all-degradations                        # val, todos os níveis
    python -m src.cnn.evaluate --checkpoint ... --split test --i-know-this-is-the-final-test

``--split val`` exige degradação (limpo sobrescreveria o JSON do treino), exceto com ``--tta``.
``--tta`` (média com a imagem espelhada) grava como método ``<nome>_tta``.
O teste é usado uma única vez por método: ``--split test`` sempre roda o teste limpo e todos
os níveis de degradação de uma vez. Dados, degradações e métricas vêm de ``src.common``.
"""
from __future__ import annotations

import argparse

import torch

from src.cnn.datasets import make_loaders
from src.cnn.engine import predict
from src.cnn.models import load_checkpoint
from src.common import degrade
from src.common.metrics import evaluate, save_results
from src.common.utils import set_seed

DEGRADATIONS = tuple(k for k in degrade.LEVELS if k != "none")


def all_degraded() -> list[tuple[str, int]]:
    return [(k, lvl) for k in DEGRADATIONS for lvl in degrade.LEVELS[k]]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--degradation", choices=DEGRADATIONS)
    p.add_argument("--level", type=int)
    p.add_argument("--all-degradations", action="store_true")
    p.add_argument("--i-know-this-is-the-final-test", action="store_true")
    p.add_argument("--tta", action="store_true", help="média com a imagem espelhada; método <nome>_tta")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--limit-batches", type=int, default=None)
    return p


def main(argv=None) -> list[dict]:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.degradation is None) != (args.level is None):
        parser.error("--degradation e --level devem vir juntos")
    if args.all_degradations and args.degradation:
        parser.error("--all-degradations não combina com --degradation")
    if args.split == "test":
        if not args.i_know_this_is_the_final_test:
            parser.error("--split test exige --i-know-this-is-the-final-test (teste usado uma única vez)")
        if args.degradation or args.all_degradations:
            parser.error("--split test sempre roda o teste limpo + todos os níveis; não use --degradation/--all-degradations")
    elif not (args.degradation or args.all_degradations or args.tta):
        parser.error("--split val exige --degradation/--level, --all-degradations ou --tta: o val limpo já vem do treino")
    if args.split == "val" and args.i_know_this_is_the_final_test:
        parser.error("--i-know-this-is-the-final-test só vale com --split test")
    if args.degradation:
        try:
            degrade.validate_level(args.degradation, args.level)
        except ValueError as e:
            parser.error(str(e))

    if args.split == "test":
        runs = [("none", 0)] + all_degraded()
    elif args.all_degradations:
        runs = all_degraded()
    else:
        runs = [(args.degradation or "none", args.level or 0)]

    set_seed(args.seed)
    model, ckpt = load_checkpoint(args.checkpoint, args.device)
    amp = torch.device(args.device).type == "cuda" and not args.no_amp
    records = []
    for kind, level in runs:
        loaders = make_loaders(ckpt["mode"], args.batch_size, args.workers, args.seed, size=ckpt["size"],
                               augment=False, degradation=kind, level=level, splits=(args.split,))
        y, p, _, ms = predict(model, getattr(loaders, args.split), args.device, amp=amp,
                              max_batches=args.limit_batches, tta=args.tta)
        method = f"{ckpt['name']}_tta" if args.tta else ckpt["name"]
        rec = evaluate(y, p, {"method": method, "track": "cnn", "dataset": "fer2013", "split": args.split,
                              "degradation": kind, "level": level,
                              "train_time_s": float(ckpt["args"].get("train_time_s", 0.0)),
                              "inference_ms_per_img": ms, "seed": args.seed})
        path = save_results(rec, args.results_dir)
        print(f"{kind:10s} nivel={level:<3d} acc={rec['accuracy']:.4f} f1_macro={rec['f1_macro']:.4f} -> {path}")
        records.append(rec)
    return records


if __name__ == "__main__":
    main()
