"""QTrans: Gaussian-projected quantum multi-head self-attention + quantum FFN.

Faithful implementation of
    R.-X. Zhao et al., "QTrans: A Quantum Transformer for Sentiment Classification",
    arXiv:2609.12011 (2026).

Structure (paper Sec. III):
    x_i = E_T(t_i) + E_P(i)                     embedding width n = qubits = 4
    phi = pi * tanh(x)                          angle encoding
    E(x) = (prod_j RY(phi_j)) H^n               data encoding
    U_r  = U_{r,0} prod_{l=1..Dq} (RY_l  U_ring)  strongly-entangling ansatz
    z^r  = <Z_j>                                measurements
    alpha_ij = mask_ij exp(-(q_i-k_j)^2) / sum
    c_i = sum_j alpha_ij v_j                    two heads split v into halves
    A = concat(c1,c2) W_O
    H1 = LN(X + Dropout(A))
    F  = GELU(G) W_F + b_F,  G = <Z>(H1)        quantum FFN
    H2 = H1 + Dropout(F)
    o  = W_c^T Dropout(H2[isep]) + b_c
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .qsim import branch


class QTrans(nn.Module):
    def __init__(self, vocab_size: int = 6002, n_qubits: int = 4, dq: int = 2,
                 seq_len: int = 64, n_heads: int = 2, dropout: float = 0.25,
                 token_dropout: float = 0.05, pad_id: int = 0, attn_gain: float = 10.0,
                 attn_beta: float = 1.0, readout: str = "sep"):
        super().__init__()
        assert n_qubits % n_heads == 0
        self.n = n_qubits
        self.dq = dq
        self.heads = n_heads
        self.pad_id = pad_id
        # The paper does not report the W_O initialisation.  With the standard
        # xavier init the attention output has norm ~0.08 against a residual
        # norm of ~2, so LN(X + A) is dominated by X and the model collapses to
        # a constant predictor.  ``attn_gain`` restores a comparable scale.
        self.attn_gain = attn_gain
        self.attn_beta = attn_beta
        self.readout = readout
        self.tok = nn.Embedding(vocab_size, n_qubits, padding_idx=pad_id)
        self.pos = nn.Embedding(seq_len, n_qubits)
        # N(0,1) init: phi = pi*tanh(x) then spans (-pi, pi) with a useful spread
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[pad_id].zero_()

        # quantum parameters: {x0[n], y0[n], layers[dq, n]} per branch
        self.qp = nn.ParameterDict()
        for r in ("q", "k", "v", "f"):
            p = torch.empty(2 * n_qubits + dq * n_qubits).uniform_(-0.1, 0.1)
            self.qp[r] = nn.Parameter(p)

        self.WO = nn.Parameter(torch.empty(n_qubits, n_qubits))
        self.WF = nn.Parameter(torch.empty(n_qubits, n_qubits))
        self.bF = nn.Parameter(torch.zeros(n_qubits))
        nn.init.xavier_uniform_(self.WO)
        nn.init.xavier_uniform_(self.WF)

        self.ln = nn.LayerNorm(n_qubits)
        self.Wc = nn.Parameter(torch.empty(n_qubits, 2))
        self.bc = nn.Parameter(torch.zeros(2))
        nn.init.xavier_uniform_(self.Wc)

        self.dropout = dropout
        self.token_dropout = token_dropout

    # ------------------------------------------------------------------ #
    def _theta(self, r: str) -> dict:
        p = self.qp[r]
        n, dq = self.n, self.dq
        x0 = p[:n]
        y0 = p[n:2 * n]
        layers = p[2 * n:].reshape(dq, n)
        return {"x0": x0, "y0": y0, "layers": layers}

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None,
                return_attn: bool = False):
        B, L = tokens.shape
        device = tokens.device
        if mask is None:
            mask = tokens != self.pad_id
        m = mask.to(torch.bool)

        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        x = self.tok(tokens) + self.pos(pos)                    # [B,L,n]
        if self.training and self.token_dropout > 0:
            x = F.dropout(x, self.token_dropout)

        flat = x.reshape(B * L, self.n)
        zq = branch(flat, self._theta("q"), self.n, self.dq).reshape(B, L, self.n)
        zk = branch(flat, self._theta("k"), self.n, self.dq).reshape(B, L, self.n)
        zv = branch(flat, self._theta("v"), self.n, self.dq).reshape(B, L, self.n)

        q = [zq[..., h] for h in range(self.heads)]
        k = [zk[..., h] for h in range(self.heads)]
        vs = torch.split(zv, self.n // self.heads, dim=-1)

        # causal + padding mask: j <= i and both valid
        idx = torch.arange(L, device=device)
        causal = (idx[None, :] <= idx[:, None]).unsqueeze(0).expand(B, L, L)
        valid = (m[:, :, None] & m[:, None, :])
        mask_b = (valid & causal).to(x.dtype)

        heads = []
        attn = None
        for h in range(self.heads):
            d2 = self.attn_beta * (q[h][:, :, None] - k[h][:, None, :]).pow(2)
            g = torch.exp(-d2) * mask_b
            alpha = g / g.sum(-1, keepdim=True).clamp_min(1e-9)
            if h == 0:
                attn = alpha
            heads.append(torch.einsum("bij,bjv->biv", alpha, vs[h]))
        C = torch.cat(heads, dim=-1)                            # [B,L,n]
        A = self.attn_gain * (C @ self.WO)

        H1 = self.ln(x + F.dropout(A, self.dropout, self.training))

        g = branch(H1.reshape(B * L, self.n), self._theta("f"), self.n, self.dq)
        G = g.reshape(B, L, self.n)
        Fq = F.gelu(G) @ self.WF + self.bF
        H2 = H1 + F.dropout(Fq, self.dropout, self.training)

        if self.readout == "mean":
            mm = m.to(H2.dtype).unsqueeze(-1)
            z = (H2 * mm).sum(1) / mm.sum(1).clamp_min(1.0)
        else:
            isep = m.sum(1) - 1
            z = H2[torch.arange(B, device=device), isep]
        logits = F.dropout(z, self.dropout, self.training) @ self.Wc + self.bc
        out = {"logits": logits, "H2": H2}
        if return_attn:
            out["attn"] = attn
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

