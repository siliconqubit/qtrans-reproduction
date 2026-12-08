# QTrans — reproduction

![python](https://img.shields.io/badge/python-3.11-blue)
![torch](https://img.shields.io/badge/pytorch-2.x-orange)
![license](https://img.shields.io/badge/license-MIT-green)

An independent reproduction of

> R.-X. Zhao, X. Huang, Y. Liu, M. Ye, J. Shi, S. Wang, Y. Wang.
> **QTrans: A Quantum Transformer for Sentiment Classification.**
> arXiv:2609.12011 (2026).

QTrans is a 4-qubit quantum Transformer: independent parameterized circuits
produce query / key / value measurements, a Gaussian-projected multi-head
self-attention aggregates values, and a position-wise **quantum feed-forward
network** is combined with residual connections and layer normalization.

This repository contains the model, a fast batched statevector simulator,
the dataset pipeline, the classical baselines, all training logs, and a
detailed reproduction report.

---

## Results (single seed, reconstructed splits)

| dataset | QTrans (this repo) | paper | Δ |
|---|---:|---:|---:|
| MR | **76.50** | 72.13 | +4.37 |
| CR | **73.41** | 69.51 | +3.90 |
| MPQA | **61.90** | 63.45 | −1.55 |

Classical baselines on MR under the same protocol:

| model | params | this repo | paper |
|---|---:|---:|---:|
| BiLSTM-Attention | 24,611 | **76.75** | 69.25 |
| Tiny Transformer | 24,410 | 74.62 | 69.19 |
| TextCNN | 24,542 | 74.56 | 64.88 |

**What reproduces:** the data pipeline (all three splits match Tab. II exactly),
the parameter count (24,382), the circuit mathematics, and the absolute
accuracy of QTrans (within 4.4 points on every dataset).

**What does not:** the paper's relative claim that QTrans beats the strongest
matched classical baseline by 2.88 points. In our reconstruction BiLSTM-Attention
is on par (76.75 vs 76.50).

See [`reports/reproduction_report.md`](reports/reproduction_report.md) for the
full analysis, including the failed configurations.

---

## The hidden switch: embedding initialisation

The paper does not report its initialisation. With PyTorch's default
`nn.Embedding` init `N(0, 1)`, the model collapses to a constant predictor:

```
H1 = LN(X + A),   ||X|| ≈ 2.0,   ||A|| ≈ 0.08
```

`LN` is then dominated by the residual, and the `[SEP]` residual is identical
for every sample, so the output carries no information about the input.
Training stalls at `loss = ln 2 = 0.693` and test accuracy 0.50, regardless of
learning rate, weight decay, batch size, attention gain/temperature, or
freezing the quantum parameters.

Initialising embeddings with `N(0, 0.02)` (the usual Transformer scale) fixes
it: test accuracy reaches 0.752 after 10 epochs.

---

## Quickstart

```bash
git clone https://github.com/siliconqubit/qtrans-reproduction.git
cd qtrans-reproduction
pip install -r requirements.txt

python src/data.py          # download + dedupe + 70/15/15 + 1:1 balance
python tests/test_qsim.py   # simulator vs PennyLane (max err 2.5e-7)

python scripts/train_qtrans.py --dataset mr --epochs 120
python scripts/train_baselines.py --dataset mr --model tiny --epochs 120
python scripts/summarize.py
```

Data is downloaded automatically and is **not** redistributed in this repo.
MR comes from the Cornell rt-polarity archive; CR and MPQA come from the
HuggingFace datasets `SetFit/cr` and `ssadeghi/SentEval_MPQA`.

---

## Repository layout

```
src/
  qsim.py        batched 4-qubit statevector simulator (torch, complex64)
  model.py       QTrans
  data.py        dataset construction
  tokenizer.py   6000+2 word vocabulary, [CLS]/[SEP], length 64
  baselines.py   Tiny Transformer / BiLSTM-Attention / TextCNN
scripts/
  train_qtrans.py
  train_baselines.py
  reproduce_all.py
  summarize.py
tests/
  test_qsim.py   validates the simulator against PennyLane
reports/
  reproduction_report.md
results/
  qtrans/{mr,cr,mpqa}_seed42.json     per-epoch logs + best checkpoint metrics
  baselines_init002/                  classical baselines under the same init
```

## Protocol (paper Tab. III)

4 qubits, `Dq = 2`, 2 heads, sequence length 64, embedding width 4,
vocabulary 6002, batch 64, 120 epochs, AdamW (lr 5e-4, wd 3e-2),
cosine annealing, dropout 0.25, token dropout 0.05, label smoothing 0.08,
gradient clipping 1.0, checkpoint selected by lowest validation cross-entropy.

## Citation

If you use this code, please cite the original paper (see `CITATION.cff`) and
this repository. This is an **unofficial** reproduction and is not affiliated
with the authors.

## License

MIT — see [`LICENSE`](LICENSE). The datasets keep their own licenses; nothing
from them is redistributed here.
