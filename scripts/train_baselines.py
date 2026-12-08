"""Train the classical baselines under the QTrans protocol."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import BASELINES  # noqa: E402
from src.tokenizer import build_vocab, encode  # noqa: E402
from scripts.train_qtrans import batches, load_split  # noqa: E402


@torch.no_grad()
def evaluate(model, x, y, bs, device):
    model.eval()
    tot, correct, preds, labels = 0.0, 0, [], []
    for xb, yb in batches(x, y, bs, False, device):
        out = model(xb)["logits"]
        tot += F.cross_entropy(out, yb, reduction="sum").item()
        p = out.argmax(-1)
        correct += int((p == yb).sum())
        preds.append(p.cpu()); labels.append(yb.cpu())
    pred = torch.cat(preds).numpy(); lab = torch.cat(labels).numpy()
    return tot / len(y), correct / len(y), f1_score(lab, pred, average="macro")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mr", "cr", "mpqa"])
    ap.add_argument("--model", required=True, choices=list(BASELINES))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=3e-2)
    ap.add_argument("--label-smoothing", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    data = json.loads((ROOT / "data" / "processed" / f"{args.dataset}.json").read_text(encoding="utf-8"))
    vocab = build_vocab([t for t, _ in data["train"]])
    xtr, ytr = load_split(args.dataset, vocab, "train")
    xva, yva = load_split(args.dataset, vocab, "valid")
    xte, yte = load_split(args.dataset, vocab, "test")

    model = BASELINES[args.model]().to(device)
    print(f"{args.model} {args.dataset} params={model.count_parameters()}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = {"val_ce": 1e9, "epoch": 0}
    hist = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, correct, seen = 0.0, 0, 0
        for xb, yb in batches(xtr, ytr, args.batch, True, device):
            logits = model(xb)["logits"]
            loss = F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(yb); correct += int((logits.argmax(-1) == yb).sum()); seen += len(yb)
        sched.step()
        val_ce, val_acc, _ = evaluate(model, xva, yva, args.batch, device)
        test_ce, test_acc, test_f1 = evaluate(model, xte, yte, args.batch, device)
        hist.append({"epoch": ep, "train_loss": tot / seen, "train_acc": correct / seen,
                     "val_ce": val_ce, "val_acc": val_acc, "test_ce": test_ce,
                     "test_acc": test_acc, "test_f1": test_f1})
        if val_ce < best["val_ce"]:
            best = {"val_ce": val_ce, "epoch": ep, "test_acc": test_acc, "test_f1": test_f1}
        if ep % 20 == 0:
            print(f"  ep{ep:3d} val_ce={val_ce:.3f} test_acc={test_acc:.3f} "
                  f"best_ep={best['epoch']} ({time.time()-t0:.0f}s)", flush=True)

    outdir = ROOT / args.out; outdir.mkdir(parents=True, exist_ok=True)
    stem = f"baseline_{args.model}_{args.dataset}_seed{args.seed}"
    with open(outdir / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "dataset": args.dataset, "seed": args.seed,
                   "params": model.count_parameters(), "best": best, "history": hist}, f, indent=2)
    print(f"BEST {args.model} {args.dataset} ep={best['epoch']} test_acc={best['test_acc']:.4f} "
          f"f1={best['test_f1']:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
