"""Summarise every run under results/ into one table."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

rows = []
for p in sorted(RES.rglob("*.json")):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    best = d.get("best", {})
    if "test_acc" not in best:
        continue
    rows.append({
        "run": p.parent.name + "/" + p.stem,
        "dataset": d.get("dataset", "?"),
        "model": d.get("model", "qtrans"),
        "params": d.get("params", "?"),
        "epochs": len(d.get("history", [])),
        "best_ep": best.get("epoch"),
        "test_acc": best.get("test_acc"),
        "test_f1": best.get("test_f1"),
    })

print(f"{'run':38s} {'model':9s} {'params':>7s} {'ep':>4s} {'best':>5s} {'acc':>6s} {'f1':>6s}")
for r in sorted(rows, key=lambda x: (x["dataset"], -x["test_acc"])):
    print(f"{r['run']:38s} {r['model']:9s} {str(r['params']):>7s} {r['epochs']:4d} "
          f"{str(r['best_ep']):>5s} {r['test_acc']:6.3f} {r['test_f1']:6.3f}")
