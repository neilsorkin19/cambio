"""Small NumPy policy/value network for Cambio self-play experiments.

The model consumes the 48-element observation vector returned by
``cambio_neural.features``.  Its three policy outputs are probabilities of
choosing action 1 for draw source, play/swap, and call/wait respectively; the
shared value output estimates the focal player's probability of finishing
round-lowest (ties count as a win).
"""

from __future__ import annotations

import json
from math import exp
from pathlib import Path

import numpy as np


INPUTS = 48
HEADS = ("draw", "play", "call")
_HEAD_INDEX = {name: i for i, name in enumerate(HEADS)}


def _head_indices(heads, n=None):
    """Convert head names or indices into a checked integer array."""
    values = np.asarray(heads, dtype=object)
    if values.ndim == 0:
        value = values.item()
        if isinstance(value, str):
            if value not in _HEAD_INDEX:
                raise ValueError(f"unknown policy head: {value!r}")
            idx = _HEAD_INDEX[value]
        else:
            idx = int(value)
        if idx not in range(len(HEADS)):
            raise ValueError(f"head must be one of {HEADS} or indices 0..2")
        return np.full(n if n is not None else 1, idx, dtype=np.int64)

    flat = values.reshape(-1)
    result = np.empty(len(flat), dtype=np.int64)
    for i, value in enumerate(flat):
        if isinstance(value, str):
            if value not in _HEAD_INDEX:
                raise ValueError(f"unknown policy head: {value!r}")
            result[i] = _HEAD_INDEX[value]
        else:
            result[i] = int(value)
    if np.any((result < 0) | (result >= len(HEADS))):
        raise ValueError(f"head must be one of {HEADS} or indices 0..2")
    if n is not None and len(result) != n:
        raise ValueError("one policy head is required per input row")
    return result


def _sigmoid(z):
    # Clipping avoids overflow while preserving useful gradients at saturation.
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _as_x(x):
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
        was_single = True
    elif arr.ndim == 2:
        was_single = False
    else:
        raise ValueError("x must be a 48-element vector or a batch of vectors")
    if arr.shape[1] != INPUTS:
        raise ValueError(f"expected {INPUTS} features per row, got {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain only finite values")
    return arr, was_single


class PolicyValue:
    """A 48→32→16 shared MLP with three policy heads and one value head."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / INPUTS), (INPUTS, 32)).astype(np.float32)
        self.b1 = np.zeros(32, dtype=np.float32)
        self.w2 = rng.normal(0, np.sqrt(2 / 32), (32, 16)).astype(np.float32)
        self.b2 = np.zeros(16, dtype=np.float32)
        self.wp = rng.normal(0, np.sqrt(1 / 16), (16, 3)).astype(np.float32)
        self.bp = np.zeros(3, dtype=np.float32)
        self.wv = rng.normal(0, np.sqrt(1 / 16), (16, 1)).astype(np.float32)
        self.bv = np.zeros(1, dtype=np.float32)

    def _forward(self, x):
        z1 = x @ self.w1 + self.b1
        h1 = np.maximum(z1, 0)
        z2 = h1 @ self.w2 + self.b2
        h2 = np.maximum(z2, 0)
        policy_logits = h2 @ self.wp + self.bp
        value_logits = (h2 @ self.wv + self.bv)[:, 0]
        return z1, h1, z2, h2, policy_logits, value_logits

    def evaluate(self, x):
        """Return all three policy probabilities and the value estimate.

        For one feature vector returns ``(array(3), float)``. For a batch,
        returns ``(array(n, 3), array(n))``.
        """
        arr, single = _as_x(x)
        _, _, _, _, logits, value_logits = self._forward(arr)
        policies = _sigmoid(logits)
        values = _sigmoid(value_logits)
        if single:
            return policies[0], float(values[0])
        return policies, values

    def predict(self, x, head):
        """Return ``(P(action 1), P(round-lowest win))`` for a named/indexed head.

        ``head`` may be one head for all rows or one head per input row. Scalar
        outputs are returned for a single input; batch outputs are arrays.
        """
        if isinstance(x, np.ndarray) and x.shape == (INPUTS,) and type(head) is int and 0 <= head < len(HEADS):
            h1 = np.maximum(x @ self.w1 + self.b1, 0)
            h2 = np.maximum(h1 @ self.w2 + self.b2, 0)
            logits = (float(h2 @ self.wp[:, head] + self.bp[head]),
                      float(h2 @ self.wv[:, 0] + self.bv[0]))
            return tuple(1 / (1 + exp(-max(-30., min(30., z)))) for z in logits)
        arr, single = _as_x(x)
        _, _, _, _, logits, value_logits = self._forward(arr)
        ids = _head_indices(head, len(arr))
        probs = _sigmoid(logits[np.arange(len(arr)), ids])
        values = _sigmoid(value_logits)
        if single:
            return float(probs[0]), float(values[0])
        return probs, values

    def fit(self, x, heads, pi, outcomes, epochs=10, seed=0, batch_size=128,
            learning_rate=0.01, value_weight=1.0, l2=1e-5):
        """Train from policy soft labels and round outcomes with mini-batch SGD.

        Each row trains the indicated binary policy head against ``pi`` and
        trains the shared value against ``outcomes``. Inputs and targets are
        kept in memory; this is intended for the small replay datasets used in
        pilot self-play runs. Returns flat JSON-compatible diagnostics.
        """
        arr, _ = _as_x(x)
        n = len(arr)
        if not n:
            raise ValueError("fit requires at least one training row")
        ids = _head_indices(heads, n)
        policy_targets = np.asarray(pi, dtype=np.float32).reshape(-1)
        value_targets = np.asarray(outcomes, dtype=np.float32).reshape(-1)
        if len(policy_targets) != n or len(value_targets) != n:
            raise ValueError("x, heads, pi, and outcomes must have the same row count")
        if (not np.all(np.isfinite(policy_targets)) or
                not np.all(np.isfinite(value_targets)) or
                np.any((policy_targets < 0) | (policy_targets > 1)) or
                np.any((value_targets < 0) | (value_targets > 1))):
            raise ValueError("pi and outcomes must be finite probabilities in [0, 1]")
        epochs = int(epochs)
        batch_size = max(1, int(batch_size))
        if epochs < 1 or learning_rate <= 0 or value_weight < 0 or l2 < 0:
            raise ValueError("epochs and learning_rate must be positive; weights nonnegative")

        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                ix = order[start:start + batch_size]
                xb, hb = arr[ix], ids[ix]
                pt, vt = policy_targets[ix], value_targets[ix]
                z1, h1, z2, h2, plogits, vlogits = self._forward(xb)
                p = _sigmoid(plogits[np.arange(len(ix)), hb])
                v = _sigmoid(vlogits)

                # BCE logits gradients, with a sparse update for the observed
                # action head on each row.
                dpol = np.zeros_like(plogits)
                dpol[np.arange(len(ix)), hb] = (p - pt) / len(ix)
                dval = value_weight * (v - vt) / len(ix)
                dwp = h2.T @ dpol + l2 * self.wp
                dbp = dpol.sum(axis=0)
                dwv = h2.T @ dval[:, None] + l2 * self.wv
                dbv = np.array([dval.sum()], dtype=np.float32)
                dh2 = dpol @ self.wp.T + dval[:, None] @ self.wv.T
                dz2 = dh2 * (z2 > 0)
                dw2 = h1.T @ dz2 + l2 * self.w2
                db2 = dz2.sum(axis=0)
                dh1 = dz2 @ self.w2.T
                dz1 = dh1 * (z1 > 0)
                dw1 = xb.T @ dz1 + l2 * self.w1
                db1 = dz1.sum(axis=0)
                lr = float(learning_rate)
                self.w1 -= lr * dw1
                self.b1 -= lr * db1
                self.w2 -= lr * dw2
                self.b2 -= lr * db2
                self.wp -= lr * dwp
                self.bp -= lr * dbp
                self.wv -= lr * dwv
                self.bv -= lr * dbv

        # Report losses and simple calibration/accuracy summaries on the
        # supplied rows so a pilot runner can compare training runs cheaply.
        _, _, _, _, logits, value_logits = self._forward(arr)
        selected = logits[np.arange(n), ids]
        pred_pi = _sigmoid(selected)
        pred_value = _sigmoid(value_logits)
        eps = 1e-7
        policy_loss = -np.mean(policy_targets * np.log(np.clip(pred_pi, eps, 1)) +
                               (1 - policy_targets) * np.log(np.clip(1 - pred_pi, eps, 1)))
        value_loss = -np.mean(value_targets * np.log(np.clip(pred_value, eps, 1)) +
                              (1 - value_targets) * np.log(np.clip(1 - pred_value, eps, 1)))
        return {
            "examples": int(n), "epochs": epochs,
            "policy_loss": float(policy_loss), "value_loss": float(value_loss),
            "policy_brier": float(np.mean((pred_pi - policy_targets) ** 2)),
            "value_brier": float(np.mean((pred_value - value_targets) ** 2)),
            "policy_accuracy": float(np.mean((pred_pi >= 0.5) == (policy_targets >= 0.5))),
            "value_accuracy": float(np.mean((pred_value >= 0.5) == (value_targets >= 0.5))),
            "head_counts": {name: int(np.sum(ids == i)) for i, name in enumerate(HEADS)},
        }

    def save(self, path):
        """Write model weights and format metadata as a portable JSON file."""
        payload = {
            "format": "cambio-policy-value-v1", "inputs": INPUTS,
            "hidden": [32, 16], "heads": list(HEADS),
            "weights": {name: getattr(self, name).tolist()
                        for name in ("w1", "b1", "w2", "b2", "wp", "bp", "wv", "bv")},
        }
        Path(path).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Load a model written by :meth:`save`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "cambio-policy-value-v1" or payload.get("inputs") != INPUTS:
            raise ValueError("unsupported or incompatible Cambio policy/value model")
        if tuple(payload.get("heads", ())) != HEADS:
            raise ValueError("model policy head order does not match this implementation")
        model = cls(seed=0)
        expected = {"w1": (48, 32), "b1": (32,), "w2": (32, 16), "b2": (16,),
                    "wp": (16, 3), "bp": (3,), "wv": (16, 1), "bv": (1,)}
        for name, shape in expected.items():
            arr = np.asarray(payload["weights"][name], dtype=np.float32)
            if arr.shape != shape or not np.all(np.isfinite(arr)):
                raise ValueError(f"invalid weights for {name}")
            setattr(model, name, arr)
        return model

