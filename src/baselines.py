"""Lightweight classical baselines from the paper (Tab. IV/V).

All three use the same 4-dimensional token embeddings, sequence length, data
splits, batch size, epochs, optimizer, label smoothing and token dropout as
QTrans, and are parameter-matched to within ~1%.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Emb(nn.Module):
    def __init__(self, vocab_size=6002, n=4, seq_len=64, pad_id=0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, n, padding_idx=pad_id)
        self.pos = nn.Embedding(seq_len, n)
        self.pad_id = pad_id
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.tok.weight[pad_id].zero_()

    def forward(self, tokens):
        B, L = tokens.shape
        pos = torch.arange(L, device=tokens.device).unsqueeze(0)
        return self.tok(tokens) + self.pos(pos), tokens != self.pad_id


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size=6002, n=4, heads=2, seq_len=64, dropout=0.25, pad_id=0):
        super().__init__()
        self.emb = _Emb(vocab_size, n, seq_len, pad_id)
        self.attn = nn.MultiheadAttention(n, heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(n)
        self.ff = nn.Sequential(nn.Linear(n, n), nn.GELU(), nn.Linear(n, n))
        self.ln2 = nn.LayerNorm(n)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(n, 2)

    def forward(self, tokens):
        x, m = self.emb(tokens)
        key_pad = ~m
        a, _ = self.attn(x, x, x, key_padding_mask=key_pad, need_weights=False)
        h = self.ln1(x + self.drop(a))
        h = self.ln2(h + self.drop(self.ff(h)))
        isep = m.sum(1) - 1
        z = h[torch.arange(len(tokens)), isep]
        return {"logits": self.head(self.drop(z))}

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BiLSTMAttention(nn.Module):
    def __init__(self, vocab_size=6002, n=4, seq_len=64, dropout=0.25, pad_id=0):
        super().__init__()
        self.emb = _Emb(vocab_size, n, seq_len, pad_id)
        self.lstm = nn.LSTM(n, n, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * n, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * n, 2)

    def forward(self, tokens):
        x, m = self.emb(tokens)
        h, _ = self.lstm(x * m.unsqueeze(-1))
        score = self.att(h).squeeze(-1).masked_fill(~m, -1e9)
        w = torch.softmax(score, -1)
        z = torch.einsum("bl,bld->bd", w, h)
        return {"logits": self.head(self.drop(z))}

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TextCNN(nn.Module):
    def __init__(self, vocab_size=6002, n=4, seq_len=64, dropout=0.25, pad_id=0, n_filters=4):
        super().__init__()
        self.emb = _Emb(vocab_size, n, seq_len, pad_id)
        self.convs = nn.ModuleList([nn.Conv1d(n, n_filters, k, padding=k // 2) for k in (3, 5, 7)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(n_filters * len(self.convs), 2)

    def forward(self, tokens):
        x, m = self.emb(tokens)
        h = (x * m.unsqueeze(-1)).transpose(1, 2)
        feats = [F.relu(c(h)).max(-1).values for c in self.convs]
        z = torch.cat(feats, -1)
        return {"logits": self.head(self.drop(z))}

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


BASELINES = {"tiny": TinyTransformer, "bilstm": BiLSTMAttention, "textcnn": TextCNN}


