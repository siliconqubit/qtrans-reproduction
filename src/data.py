"""Dataset construction for the QTrans reproduction.

Sources
-------
MR   : Pang & Lee rt-polarity (Cornell), 5331 pos + 5331 neg.
CR   : Hu & Liu customer reviews, via HF ``SetFit/cr`` (3770 reviews).
MPQA : SentEval MPQA opinion corpus, via HF ``ssadeghi/SentEval_MPQA`` (10606).

Protocol (paper Sec. IV-A)
--------------------------
1. remove duplicate texts,
2. stratified 70 / 15 / 15 split,
3. downsample the majority class of *each split* to a strict 1:1 ratio.

The resulting sizes must match Tab. II of the paper:
    MR 7462/1598/1600, CR 1910/410/410, MPQA 3334/716/714.
"""
from __future__ import annotations

import json
import random
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MR_URL = "https://www.cs.cornell.edu/people/pabo/movie-review-data/rt-polaritydata.tar.gz"


# --------------------------------------------------------------------------- #
# raw loaders -> list[(text, label)]
# --------------------------------------------------------------------------- #
def _read_lines(path: Path) -> list[str]:
    """Read a latin-1 text file splitting ONLY on newlines.

    ``str.splitlines()`` also splits on \\x0b, \\x0c, \\x1c-\\x1e, \\x85 and
    \\u2028, which occur inside MR sentences and inflate the corpus.
    """
    raw = path.read_bytes().decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")
    return [ln.strip() for ln in raw.split("\n") if ln.strip()]


def load_mr() -> list[tuple[str, int]]:
    tar = RAW / "rt-polaritydata.tar.gz"
    if not tar.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MR_URL, tar)
    out_dir = RAW / "rt-polarity"
    if not (out_dir / "rt-polarity.neg").exists():
        with tarfile.open(tar) as t:
            t.extractall(out_dir)
    root = next(p for p in out_dir.rglob("rt-polarity.neg")).parent
    neg = _read_lines(root / "rt-polarity.neg")
    pos = _read_lines(root / "rt-polarity.pos")
    return [(t, 1) for t in pos] + [(t, 0) for t in neg]


def load_cr() -> list[tuple[str, int]]:
    from datasets import load_dataset

    d = load_dataset("SetFit/cr")
    rows = []
    for sp in d:
        for r in d[sp]:
            rows.append((r["text"].strip(), int(r["label"])))
    return rows


def load_mpqa() -> list[tuple[str, int]]:
    from datasets import load_dataset

    d = load_dataset("ssadeghi/SentEval_MPQA")
    sp = list(d.keys())[0]
    rows = []
    for r in d[sp]:
        t = r.get("text")
        if t is None:
            continue
        rows.append((str(t).strip(), int(r["label"])))
    return rows


SOURCES = {"mr": load_mr, "cr": load_cr, "mpqa": load_mpqa}
EXPECTED = {"mr": (7462, 1598, 1600), "cr": (1910, 410, 410), "mpqa": (3334, 716, 714)}


# --------------------------------------------------------------------------- #
def dedupe(rows: list[tuple[str, int]]) -> list[tuple[str, int]]:
    seen, out = set(), []
    for t, y in rows:
        if not t or t in seen:
            continue
        seen.add(t)
        out.append((t, y))
    return out


def stratified_split(rows, seed: int):
    """70/15/15 stratified split, deterministic given the seed."""
    from sklearn.model_selection import train_test_split

    y = [r[1] for r in rows]
    tr, rest = train_test_split(rows, test_size=0.30, stratify=y, random_state=seed)
    y_rest = [r[1] for r in rest]
    va, te = train_test_split(rest, test_size=0.50, stratify=y_rest, random_state=seed)
    return tr, va, te


def balance(rows, seed: int):
    """Downsample the majority class to a strict 1:1 ratio."""
    rng = random.Random(seed)
    pos = [r for r in rows if r[1] == 1]
    neg = [r for r in rows if r[1] == 0]
    k = min(len(pos), len(neg))
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = pos[:k] + neg[:k]
    rng.shuffle(out)
    return out


def build(name: str, seed: int = 42) -> dict[str, list]:
    rows = dedupe(SOURCES[name]())
    tr, va, te = stratified_split(rows, seed)
    tr, va, te = balance(tr, seed), balance(va, seed + 1), balance(te, seed + 2)
    return {"train": tr, "valid": va, "test": te}


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in ("mr", "cr", "mpqa"):
        data = build(name)
        with open(PROC / f"{name}.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        sizes = tuple(len(data[s]) for s in ("train", "valid", "test"))
        summary[name] = sizes
        exp = EXPECTED[name]
        print(f"{name:5s} sizes={sizes} expected={exp} "
              f"delta={tuple(a-b for a,b in zip(sizes,exp))}")
    (PROC / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
