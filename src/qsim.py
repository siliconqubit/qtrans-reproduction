"""Batched 4-qubit statevector simulator in pure PyTorch.

The paper's toy circuits (n=4, Dq=2) are evaluated for every token of every
sample, so a per-gate PennyLane QNode is far too slow.  This module implements
the exact same gates as batched tensor operations and is validated against
PennyLane in ``tests/test_qsim.py``.

State layout: ``state[N, 2**n]`` complex64, big-endian (qubit 0 = MSB).
"""
from __future__ import annotations

import math

import torch

I2 = torch.eye(2, dtype=torch.complex64)


def _h() -> torch.Tensor:
    return torch.tensor([[1, 1], [1, -1]], dtype=torch.complex64) / math.sqrt(2)


def _rx(t: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -1j * s], -1),
                        torch.stack([-1j * s, c], -1)], -2)


def _ry(t: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s], -1),
                        torch.stack([s, c], -1)], -2)


def apply_1q(state: torch.Tensor, mat: torch.Tensor, q: int, n: int) -> torch.Tensor:
    """Apply a (possibly batched) 2x2 matrix to qubit ``q``.

    ``mat`` is either [2,2] or [N,2,2].
    """
    N = state.shape[0]
    s = state.reshape(N, 2 ** q, 2, 2 ** (n - q - 1))
    mat = mat.to(state.dtype)
    if mat.dim() == 2:
        out = torch.einsum("nabc,db->nadc", s, mat)
    else:
        out = torch.einsum("nabc,ndb->nadc", s, mat)
    return out.reshape(N, 2 ** n)


def _cnot_perm(n: int, c: int, t: int) -> torch.Tensor:
    """Permutation pi with CNOT|b> = |pi(b)>; returns the gather index."""
    idx = torch.arange(2 ** n)
    bits = [(idx >> (n - 1 - k)) & 1 for k in range(n)]
    nb = bits[t] ^ bits[c]
    out = idx.clone()
    mask = bits[c].bool()
    out[mask] = (idx[mask] & ~(1 << (n - 1 - t))) | (nb[mask] << (n - 1 - t))
    # out[b] = pi(b); need new[pi(b)] = old[b]  ->  gather at inv
    inv = torch.empty_like(out)
    inv[out] = idx
    return inv


def apply_cnot(state: torch.Tensor, c: int, t: int, n: int) -> torch.Tensor:
    return state[:, _cnot_perm(n, c, t)]


def ring_edges(n: int) -> list[tuple[int, int]]:
    return [(i, (i + 1) % n) for i in range(n)]


def init_state(N: int, n: int, device="cpu") -> torch.Tensor:
    s = torch.zeros(N, 2 ** n, dtype=torch.complex64, device=device)
    s[:, 0] = 1.0
    return s


def z_expectations(state: torch.Tensor, n: int) -> torch.Tensor:
    """<Z_q> for every qubit, shape [N, n]."""
    p = state.abs().pow(2)
    N = state.shape[0]
    big = p.reshape([N] + [2] * n)
    out = []
    for q in range(n):
        axis = q + 1
        p0 = big.select(axis, 0).sum(dim=tuple(range(1, n)))
        p1 = big.select(axis, 1).sum(dim=tuple(range(1, n)))
        out.append(p0 - p1)
    return torch.stack(out, -1)


def branch(x: torch.Tensor, theta: dict, n: int = 4, dq: int = 2) -> torch.Tensor:
    """Run one QTrans branch circuit and return <Z> on all qubits.

    x     : [N, n] classical token features
    theta : {'x0': [n], 'y0': [n], 'layers': [dq, n]}
    """
    N = x.shape[0]
    phi = math.pi * torch.tanh(x)
    state = init_state(N, n, x.device)
    H = _h().to(x.device)
    for q in range(n):
        state = apply_1q(state, H, q, n)
    for q in range(n):
        state = apply_1q(state, _ry(phi[:, q]), q, n)
    # U_{r,0} = prod_j RY(theta_y) RX(theta_x)  (RX applied first)
    for q in range(n):
        state = apply_1q(state, _rx(theta["x0"][q].expand(N)), q, n)
    for q in range(n):
        state = apply_1q(state, _ry(theta["y0"][q].expand(N)), q, n)
    for layer in range(dq):
        for (c, t) in ring_edges(n):
            state = apply_cnot(state, c, t, n)
        for q in range(n):
            state = apply_1q(state, _ry(theta["layers"][layer][q].expand(N)), q, n)
    return z_expectations(state, n)
