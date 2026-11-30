"""Experimento à parte: KDEF no treino ajuda o nojo na validação da FER-2013?

``python -m src.cnn.exp_kdef_nojo``. Treina em condições diferentes (só FER, FER com pesos de
classe, FER + nojo do KDEF, FER + KDEF inteiro, só KDEF), sempre avalia na validação da FER-2013
(nunca no teste) e grava os JSONs e o ``resumo.md`` em ``reports/experiments/kdef_nojo/``,
nunca em ``results/``. Nenhuma imagem do KDEF é gravada (licença).

Para comparar com a configuração final do Kauã (ResNet-18 com amostragem balanceada e cosine),
use ``--balance sampler --scheduler cosine --head-epochs 3``: a amostragem vale em todas as
condições (pesos calculados sobre o treino de cada uma) e ``fer_balance`` (pesos na perda) é
pulada, porque as duas correções não devem ser combinadas.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.cnn import engine
from src.cnn.datasets import FERDataset, class_weight_tensor, seed_worker
from src.cnn.kdef import ANGLES, DEFAULT_ROOT, load_kdef
from src.cnn.models import MODELS, build_model, set_backbone_trainable
from src.common import clean as common_clean
from src.common import data as common_data
from src.common.metrics import REPO_ROOT, evaluate, save_results
from src.common.utils import ensure_utf8_stdio, set_seed

CONDITIONS = ("fer", "fer_balance", "fer_kdef_di", "fer_kdef_all", "kdef_only")
NEEDS_KDEF = ("fer_kdef_di", "fer_kdef_all", "kdef_only")
DISGUST = 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--model", choices=list(MODELS), default="cnn_scratch")
    p.add_argument("--size", type=int, choices=(112, 224), default=224)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--balance", choices=("none", "sampler"), default="none",
                   help="sampler: WeightedRandomSampler no treino de cada condição (fer_balance é pulada)")
    p.add_argument("--scheduler", choices=("none", "plateau", "cosine"), default="none")
    p.add_argument("--head-epochs", type=int, default=0,
                   help="épocas só da camada final antes da rede inteira (só resnet18; o Kauã usa 3)")
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit-batches", type=int, default=None)
    p.add_argument("--angles", nargs="+", choices=ANGLES, default=["S", "HL", "HR"])
    p.add_argument("--kdef-root", default=str(DEFAULT_ROOT))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "reports" / "experiments" / "kdef_nojo"))
    return p


def _domain_row(name: str, X: np.ndarray) -> str:
    sharp = float(np.mean([cv2.Laplacian(im, cv2.CV_64F).var() for im in X]))
    return f"| {name} | {len(X)} | {X.mean():.1f} | {X.std():.1f} | {sharp:.1f} |"


def _disgust_metrics(rec: dict) -> tuple[float, float, float]:
    cm = np.asarray(rec["confusion_matrix"], dtype=float)
    tp = cm[DISGUST, DISGUST]
    recall = tp / cm[DISGUST].sum() if cm[DISGUST].sum() else 0.0
    precision = tp / cm[:, DISGUST].sum() if cm[:, DISGUST].sum() else 0.0
    return rec["f1_per_class"][DISGUST], float(recall), float(precision)


def fit_unweighted_val(model, train_loader, val_loader, criterion, optimizer, device, epochs, patience,
                       scaler=None, max_batches=None, log=print, scheduler=None, start_epoch=1) -> dict:
    """Como ``engine.fit``, mas a época é escolhida pela CE simples na validação.

    O critério da condição (possivelmente ponderado) vale só no treino; assim a regra de parada
    antecipada e de restauração do melhor estado é a mesma nas 5 condições.
    """
    val_criterion = torch.nn.CrossEntropyLoss()
    history, best_loss, best_epoch, best_state, bad = [], float("inf"), 1, None, 0
    best_epoch = start_epoch
    for epoch in range(start_epoch, start_epoch + epochs):
        lr = optimizer.param_groups[0]["lr"]
        tl = engine.train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, max_batches)
        vl, va = engine.val_epoch(model, val_loader, val_criterion, device, scaler is not None, max_batches)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(vl)
        elif scheduler is not None:
            scheduler.step()
        history.append({"epoch": epoch, "train_loss": tl, "val_loss": vl, "val_acc": va, "lr": lr})
        log(f"epoca {epoch}: train_loss={tl:.4f} val_loss={vl:.4f} val_acc={va:.4f} lr={lr:.2e}")
        if vl < best_loss:
            best_loss, best_epoch, bad = vl, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"parada antecipada na epoca {epoch}")
                break
    if best_state is None:
        raise RuntimeError("treino divergiu: perda de validação não finita em todas as épocas; "
                           "reduza --lr ou use --no-amp")
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "best_val_loss": best_loss, "history": history}


def run_condition(cond, args, X_fer, y_fer, kdef, val_loader):
    """Treina uma condição e devolve (registro, dados da linha do resumo)."""
    mode = MODELS[args.model]
    size = args.size if mode == "resnet" else None
    X, y = X_fer, y_fer
    if cond == "fer_kdef_di":
        keep = kdef[1] == DISGUST
        X, y = np.concatenate([X_fer, kdef[0][keep]]), np.concatenate([y_fer, kdef[1][keep]])
    elif cond == "fer_kdef_all":
        X, y = np.concatenate([X_fer, kdef[0]]), np.concatenate([y_fer, kdef[1]])
    elif cond == "kdef_only":
        X, y = kdef[0], kdef[1]

    set_seed(args.seed)  # todas as condições partem do mesmo estado
    ds = FERDataset("train", mode, augment=True, size=size, seed=args.seed, images=X, labels=y)
    g = torch.Generator().manual_seed(args.seed)
    common = dict(batch_size=args.batch_size, generator=g, drop_last=True, num_workers=args.workers,
                  worker_init_fn=seed_worker, persistent_workers=args.workers > 0)
    if args.balance == "sampler":  # mesmo esquema do make_loaders(balance="sampler")
        w = class_weight_tensor(ds.labels)
        sampler = WeightedRandomSampler(w[ds.labels].double(), num_samples=len(ds), replacement=True,
                                        generator=g)
        loader = DataLoader(ds, sampler=sampler, **common)
    else:
        loader = DataLoader(ds, shuffle=True, **common)
    weight = None
    if cond == "fer_balance":
        weight = torch.as_tensor(common_clean.class_weights(y), dtype=torch.float32).to(args.device)
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    model = build_model(args.model, pretrained=not args.no_pretrained).to(args.device)

    use_amp = torch.device(args.device).type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    t0 = time.perf_counter()
    head = args.head_epochs if mode == "resnet" else 0
    if head:  # fase 1 do train_resnet: só a camada final
        set_backbone_trainable(model, False)
        opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=args.lr_head)
        for epoch in range(1, head + 1):
            tl = engine.train_one_epoch(model, loader, criterion, opt, args.device, scaler, args.limit_batches)
            print(f"epoca {epoch} (cabeca): train_loss={tl:.4f}")
        set_backbone_trainable(model, True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = engine.make_scheduler(args.scheduler, opt, args.epochs)
    r = fit_unweighted_val(model, loader, val_loader, criterion, opt, args.device, args.epochs,
                           args.patience, scaler, max_batches=args.limit_batches, scheduler=sched,
                           start_epoch=head + 1)
    train_time = time.perf_counter() - t0
    yt, yp, _, ms = engine.predict(model, val_loader, args.device, amp=scaler is not None, max_batches=args.limit_batches)
    suffix = "_sampler" if args.balance == "sampler" else ""
    meta = {"method": f"{args.model}_{cond}{suffix}", "track": "cnn", "dataset": "fer2013", "split": "val",
            "degradation": "none", "level": 0, "train_time_s": train_time,
            "inference_ms_per_img": ms, "seed": args.seed}
    rec = evaluate(yt, yp, meta)
    save_results(rec, args.out_dir)
    return rec, {"n": len(y), "n_di": int((y == DISGUST).sum()), "epoch": r["best_epoch"]}


def summary_markdown(args, rows, kdef_stats, domain_lines, skipped) -> str:
    out = [f"# KDEF e o nojo (validação da FER-2013, modelo {args.model}, seed {args.seed})", "",
           f"Configuração: balance={args.balance}, scheduler={args.scheduler}, épocas da cabeça="
           f"{args.head_epochs if MODELS[args.model] == 'resnet' else 0}, lr={args.lr}, "
           f"épocas={args.epochs}, paciência={args.patience}"
           + (f", tamanho={args.size}" if MODELS[args.model] == "resnet" else "") + ".", "",
           "Época escolhida pela perda de validação não ponderada (CE simples) em todas as condições.", "",
           "| condição | imgs treino | nojos treino | acurácia | F1 macro | F1 nojo | recall nojo "
           "| precisão nojo | época |", "|---|---|---|---|---|---|---|---|---|"]
    for cond, rec, info in rows:
        f1, rc, pr = _disgust_metrics(rec)
        out.append(f"| {cond} | {info['n']} | {info['n_di']} | {rec['accuracy']:.4f} | {rec['f1_macro']:.4f} "
                   f"| {f1:.4f} | {rc:.4f} | {pr:.4f} | {info['epoch']} |")
    if skipped:
        out += ["", "Condições puladas: " + "; ".join(f"{c} ({why})" for c, why in skipped) + "."]
    if kdef_stats:
        out += ["", "## KDEF", "",
                f"- arquivos considerados: {kdef_stats['files']}, usados: {kdef_stats['used']}, "
                f"sem rosto: {kdef_stats['no_face']}",
                f"- por emoção: {kdef_stats['by_emotion']}", f"- por ângulo: {kdef_stats['by_angle']}"]
    if domain_lines:
        out += ["", "## Domínio (48x48)", "", "| base | imagens | média | desvio | nitidez (var. Laplaciano) |",
                "|---|---|---|---|---|", *domain_lines]
    return "\n".join(out) + "\n"


def main(argv=None):
    ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = MODELS[args.model]
    size = args.size if mode == "resnet" else None

    X_fer, y_fer, _ = common_data.load_fer2013("train")
    val_ds = FERDataset("val", mode, augment=False, size=size, seed=args.seed)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    kdef = kdef_stats = None
    if any(c in NEEDS_KDEF for c in args.conditions):
        try:
            Xk, yk, sk, kdef_stats = load_kdef(args.kdef_root, angles=tuple(args.angles))
            kdef = (Xk, yk, sk)
        except FileNotFoundError as e:
            print(f"AVISO: {e}\nAs condições com KDEF serão puladas.")

    rows, skipped = [], []
    for cond in args.conditions:
        if cond in NEEDS_KDEF and kdef is None:
            skipped.append((cond, "KDEF ausente"))
            print(f"AVISO: condição {cond} pulada (KDEF ausente).")
            continue
        if cond == "fer_balance" and args.balance == "sampler":
            skipped.append((cond, "pesos na perda não se combinam com o sampler"))
            print("AVISO: fer_balance pulada (pesos na perda não se combinam com --balance sampler).")
            continue
        print(f"== condição {cond} ==")
        rec, info = run_condition(cond, args, X_fer, y_fer, kdef, val_loader)
        rows.append((cond, rec, info))
        print(f"{cond}: acc={rec['accuracy']:.4f} f1_macro={rec['f1_macro']:.4f} "
              f"f1_nojo={rec['f1_per_class'][DISGUST]:.4f}")

    domain = []
    if kdef is not None and len(kdef[0]):
        domain = [_domain_row("KDEF", kdef[0]), _domain_row("FER-2013 treino", X_fer)]
    text = summary_markdown(args, rows, kdef_stats, domain, skipped)
    (out_dir / "resumo.md").write_text(text, encoding="utf-8")
    print(text)
    return rows


if __name__ == "__main__":
    main()
