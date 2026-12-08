"""Validate the fast simulator against PennyLane on the exact QTrans circuits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pennylane as qml  # noqa: E402

from src.qsim import branch, ring_edges  # noqa: E402


def penrylane_branch(x, th, n=4, dq=2):
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circ(xx):
        for q in range(n):
            qml.Hadamard(wires=q)
        for q in range(n):
            qml.RY(np.pi * torch.tanh(xx[:, q]), wires=q)
        for q in range(n):
            qml.RX(th["x0"][q], wires=q)
        for q in range(n):
            qml.RY(th["y0"][q], wires=q)
        for layer in range(dq):
            for (c, t) in ring_edges(n):
                qml.CNOT(wires=[c, t])
            for q in range(n):
                qml.RY(th["layers"][layer][q], wires=q)
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]

    return torch.stack(circ(torch.as_tensor(x, dtype=torch.float32)), -1)


def main() -> None:
    torch.manual_seed(0)
    n, dq, N = 4, 2, 7
    x = torch.randn(N, n) * 1.5
    th = {
        "x0": torch.randn(n) * 0.7,
        "y0": torch.randn(n) * 0.7,
        "layers": torch.randn(dq, n) * 0.7,
    }
    fast = branch(x, th, n, dq)
    ref = penrylane_branch(x, th, n, dq)
    err = (fast - ref).abs().max().item()
    print(f"max |<Z>_fast - <Z>_pennylane| = {err:.3e}")
    assert err < 1e-5, "simulator mismatch"


if __name__ == "__main__":
    main()
