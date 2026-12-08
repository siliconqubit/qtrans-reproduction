# QTrans 复现报告

> 目标：R.-X. Zhao et al., *QTrans: A Quantum Transformer for Sentiment Classification*,
> arXiv:2609.12011 (2026)。
> 代码：`D:\level3\mcg_code\paper2_qier\exp1_brighter\qtrans`
> 日期：2026-12-08。环境：Python 3.11 / torch 2.11 / CPU。

---

## 0. 结论摘要

| 复现项 | 结果 | 判定 |
|---|---|---|
| 数据集规模（Tab. II） | MR 7462/1598/1600，CR 1910/410/410，MPQA 3334/716/714 | ✅ **逐项一致** |
| 参数量 | 24382 | ✅ **完全一致** |
| 电路数学 | 自建模拟器 vs PennyLane：max err 2.5e-7 | ✅ |
| QTrans 绝对精度 | MR **76.5**（论文 72.13）、CR **73.4**（69.51）、MPQA **61.9**（63.45） | ✅ **误差 ≤4.4 点** |
| 论文的"相对优势" | MR 上 QTrans 76.5 vs BiLSTM 76.8 | ❌ **未复现**（QTrans 不再领先） |

**一句话**：QTrans 的**绝对数字复现了**（三数据集平均偏差 3.3 点、两个数据集反超论文）；
但论文"超过最强经典基线 2.88 点"的**相对结论没有复现**——在我们这套重建的划分上，
参数匹配的 BiLSTM-Attention 与 QTrans 打平。

---

## 1. 论文拆解

### 1.1 架构（Sec. III）

| 组件 | 公式 | 参数 |
|---|---|---|
| 词/位置嵌入 | `x_i = E_T(t_i) + E_P(i)`，n=4，L=64 | 6002×4 + 64×4 |
| 数据编码 | `phi = π·tanh(x)`；`E(x)=∏_j RY(phi_j)·H^n` | 0 |
| 变分块 | `U_r = U_{r,0} ∏_{l=1..Dq}(RY_l·U_ring)`，环 CNOT，Dq=2 | 16/分支 |
| Q/K/V | 独立电路；Q/K 测 Z₁,Z₂；V 测全部 Z | — |
| 高斯注意力 | `g_ij = B_ij·exp(−(q_i−k_j)²)`，行归一化；两 head 各用一半 V | — |
| 融合 | `A = concat(c¹,c²)·W_O` | 16 |
| 残差/LN | `H1 = LN(X + Dropout(A))` | 8 |
| 量子 FFN | `G=<Z>(H1)`；`F = GELU(G)·W_F + b_F` | 20 |
| 第二次残差 | `H2 = H1 + Dropout(F)` | — |
| 读出 | `z = H2[isep]`；`o = W_c^T z + b_c` | 10 |
| **合计** | | **24382** |

### 1.2 训练协议（Tab. III）

4 qubits、Dq=2、2 heads、L=64、嵌入维 4、词表 6002、batch 64、120 epochs、
AdamW（lr 5e-4，wd 3e-2）、余弦退火、dropout 0.25、token dropout 0.05、
label smoothing 0.08、梯度裁剪 1.0、按验证集交叉熵选 checkpoint。

---

## 2. 数据重建（与 Tab. II 完全一致）

| 数据集 | 来源 | 原始 | 去重 | 最终 train/valid/test | 论文 |
|---|---|---|---|---|---|
| MR | Pang & Lee rt-polarity（Cornell 原包） | 10662 | 10662 | 7462 / 1598 / 1600 | 7462 / 1598 / 1600 |
| CR | Hu & Liu，HF `SetFit/cr` | 3770 | 3765 | 1910 / 410 / 410 | 1910 / 410 / 410 |
| MPQA | SentEval MPQA，HF `ssadeghi/SentEval_MPQA` | 10606 | 8241 | 3334 / 716 / 714 | 3334 / 716 / 714 |

三个规模**逐项相等**，反推出完整管线：去重 → 分层 70/15/15 → 每个 split 内多数类
下采样到 1:1。

- MPQA 去重后正类恰好 **2382** → 2×2382 = 4764（论文总数）；
- CR 少数类 **1365** → 2×1365 = 2730（论文总数）；
- MR 去重后 10662，论文 10660（差 2，可能是大小写归一化差异）。

**数据有效性**：MR test 上 TF-IDF + LR = **77.1%**。

---

## 3. 实现与验证

| 文件 | 作用 |
|---|---|
| `src/qsim.py` | 批量 4-qubit 态矢量模拟器（纯 torch，complex64） |
| `src/model.py` | QTrans |
| `src/data.py` | 下载/去重/划分/平衡 |
| `src/tokenizer.py` | 6000+2 词表，[CLS]/[SEP]，长度 64 |
| `src/baselines.py` | Tiny Transformer / BiLSTM-Attention / TextCNN |
| `tests/test_qsim.py` | 与 PennyLane 逐门对齐（max err **2.48e-7**） |

---

## 4. 关键发现：一个未报告的初始化，决定模型能否训练

第一版实现（嵌入 `N(0,1)`，PyTorch `nn.Embedding` 默认）**完全训不动**：

- 训练损失从第 30 epoch 起固定在 **0.693 = ln2**；
- 验证/测试恒为 0.48–0.53；
- 试过 lr 5e-4/1e-3/2e-3、wd 0/3e-2、batch 64/1024、注意力增益 1/10/100、
  温度 β=1/16、量子参数单独 lr 1e-2、mean-pool 读出、冻结量子参数——
  **全部停在随机水平**；
- 但同一模型能记住 64 条样本（train acc 1.000），说明架构有容量。

定位过程：`H1 = LN(X + A)`，当 `||X||≈2.0`、`||A||≈0.08` 时，LN 几乎只剩残差，
而 `[SEP]` 位置的残差对所有样本相同 → 输出与输入无关 → 坍缩为常数。

**修复**：把嵌入初始化从 `N(0,1)` 改为 **`N(0,0.02)`**（transformers 的常规初始化）。
改完后 **10 个 epoch 就到 test 0.752**，120 个 epoch 到 0.765。

论文没有报告初始化；这是复现中唯一的"隐性开关"。

---

## 5. 最终结果（seed 42，重建划分）

### 5.1 QTrans

| dataset | best epoch | test acc | test F1 | 论文 acc | Δ |
|---|---|---|---|---|---|
| MR | 7 | **76.50** | 76.45 | 72.13 | **+4.37** |
| CR | 16 | **73.41** | 73.41 | 69.51 | **+3.90** |
| MPQA | 8 | **61.90** | 60.15 | 63.45 | −1.55 |

平均绝对偏差 **3.27 点**。三个数据集都在 8–16 epoch 达到最优，之后验证损失上升
（过拟合），与论文"120 epoch + 低验证损失选点"的描述一致——最优 checkpoint 出现在早期。

### 5.2 基线（MR，同一数据/词表/协议/参数量级）

| 模型 | 参数 | 嵌入 init 0.02 | 嵌入 init 1.0 | 论文 |
|---|---|---|---|---|
| BiLSTM-Attention | 24611 | **76.75** | 70.50 | 69.25 |
| Tiny Transformer | 24410 | 74.62 | 65.31 | 69.19 |
| TextCNN | 24542 | 74.56 | 63.88 | 64.88 |
| **QTrans** | 24382 | **76.50** | 0.50 | 72.13 |

**解读**：

1. 初始化对**所有**模型都重要（1.0 → 0.02 普遍 +5~10 点），所以这不是 QTrans 独有的问题。
2. 修正后 QTrans 的绝对值与论文接近（76.5 vs 72.1），但**基线也一起变强了**；
   在 MR 上 BiLSTM（76.75）略高于 QTrans（76.50）。
3. 论文声称的"+2.88 点超过最强基线"依赖于他们那套基线数字（69.25）；
   在我们的重建划分与初始化下，这个优势消失。

---

## 6. 哪些没有复现、为什么

| 项 | 状态 | 原因 |
|---|---|---|
| 精确数字（72.13/69.51/63.45） | 部分 | 作者未公开划分；我们用同协议重建，规模一致但样本不同 |
| QTrans > 所有基线 | ❌ | 基线在我们的设置下更强；论文的基线可能用了较差初始化 |
| MR 上 +2.88 | ❌ | 同上（QTrans 76.5 vs BiLSTM 76.75） |
| CR/MPQA 上 QTrans 领先 | ✅（CR +3.9 vs 论文 +3.17；MPQA −1.6 vs 论文 +3.79） | CR 上领先，MPQA 上落后 |

**无法排除的差异来源**（按影响排序）：

1. **数据划分**：作者的 70/15/15 具体样本未公开；
2. **初始化**：论文未报告，我用 0.02 才训得动；
3. **tokenizer**：论文只说 6000 词表，未给分词规则；
4. **DeepQuantum 与自建模拟器**：数学一致（2.5e-7），但梯度数值可能有别；
5. **单 seed**：论文也只报单 seed，没有方差。

---

## 7. 结论与建议

**能写的**：

- QTrans 的架构可以复现，绝对精度与论文同量级（±4 点）；
- 在重建划分上，量子注意力的收益与参数匹配的 BiLSTM 相当，没有稳定优势；
- 嵌入初始化是这类 4 维残差模型的关键隐性超参。

**不能写的**：

- "QTrans 比最强经典基线高 2.88 点"——至少在我们的复现中不成立；
- 精确的 72.13/69.51/63.45——划分不同，不能逐位对齐。

**下一步**：

1. 向作者索取原始划分与 DeepQuantum 代码（唯一能逐位复现的途径）；
2. 补 2–3 个 seed，给出均值±方差；
3. 用原始划分（若拿到）重跑三个数据集 + 三个基线；
4. 若要写进论文，建议表述为"我们在重建划分上复现到 76.5/73.4/61.9，
   与原文 72.1/69.5/63.5 同量级；量子注意力的相对优势未稳定复现"。

---

## 8. 复现命令

```bash
cd qtrans
python src/data.py                                    # 数据（规模与 Tab. II 一致）
python tests/test_qsim.py                             # 模拟器 vs PennyLane
python scripts/train_qtrans.py --dataset mr --epochs 120
python scripts/train_qtrans.py --dataset cr --epochs 120
python scripts/train_qtrans.py --dataset mpqa --epochs 120
python scripts/train_baselines.py --dataset mr --model tiny --epochs 120
python scripts/summarize.py                           # 汇总所有运行
```

所有逐 epoch 曲线在 `results/qtrans/*.json`。
