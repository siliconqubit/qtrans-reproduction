"""Reproduce the full QTrans experiment grid (paper Tab. V).

    python scripts/reproduce_all.py --stage data
    python scripts/reproduce_all.py --stage qtrans --datasets mr
    python scripts/reproduce_all.py --stage baselines
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["data", "qtrans", "baselines", "all"])
    ap.add_argument("--datasets", nargs="*", default=["mr", "cr", "mpqa"])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.stage in ("data", "all"):
        run([PY, "src/data.py"])
    if args.stage in ("qtrans", "all"):
        for d in args.datasets:
            run([PY, "scripts/train_qtrans.py", "--dataset", d,
                 "--epochs", str(args.epochs), "--seed", str(args.seed),
                 "--out", "results/qtrans"])
    if args.stage in ("baselines", "all"):
        for d in args.datasets:
            for m in ("tiny", "bilstm", "textcnn"):
                run([PY, "scripts/train_baselines.py", "--dataset", d, "--model", m,
                     "--epochs", str(args.epochs), "--seed", str(args.seed),
                     "--out", "results/baselines"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
