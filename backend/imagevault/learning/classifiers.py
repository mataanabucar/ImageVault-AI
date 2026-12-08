"""Lightweight trainable classifiers over frozen, unit-normalized SigLIP embeddings (numpy only).

* ``LogReg``     multinomial logistic regression, L2, per-sample weights, optional fixed prior offsets
                 (``prior``: log of the trusted zero-shot root scores => the model learns *corrections*).
* ``Prototype``  weighted class means, cosine softmax.
* ``KNN``        weighted cosine k-nearest-neighbour vote.

Every model exposes ``fit(X, y, w, prior=None)``, ``proba(X, prior=None)`` and ``to_state() / from_state``.
Abstention is decided outside the model (``decide``). Probabilities are model outputs, not measured
probabilities of correctness.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

EPS = 1e-6


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def balance_weights(y: np.ndarray, w: np.ndarray, power: float = 0.5) -> np.ndarray:
    """Down-weight dominant classes: each class's weight is scaled by (mean class mass / class mass)^power,
    so 1,000 garment examples cannot drown 5 screenshots; power 0.5 avoids over-amplifying rare noise."""
    out = w.astype(np.float64).copy()
    classes = np.unique(y)
    mass = {c: out[y == c].sum() for c in classes}
    mean = np.mean(list(mass.values()))
    for c in classes:
        if mass[c] > 0:
            out[y == c] *= (mean / mass[c]) ** power
    return out * (w.sum() / max(out.sum(), EPS))


class LogReg:
    algo = "logreg"

    def __init__(self, classes: list[str], l2: float = 1.0, steps: int = 300, lr: float = 0.1,
                 use_prior: bool = False, scale: float = 10.0):
        self.classes, self.l2, self.steps, self.lr = list(classes), l2, steps, lr
        self.use_prior, self.scale = use_prior, scale
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def _logits(self, X, prior):
        z = self.scale * (X @ self.W) + self.b
        if self.use_prior and prior is not None:
            z = z + prior
        return z

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, prior: np.ndarray | None = None) -> "LogReg":
        n, d = X.shape
        k = len(self.classes)
        idx = {c: i for i, c in enumerate(self.classes)}
        Y = np.zeros((n, k))
        Y[np.arange(n), [idx[c] for c in y]] = 1
        self.W, self.b = np.zeros((d, k)), np.zeros(k)
        sw = w / max(w.sum(), EPS)
        mW, vW, mb, vb = (np.zeros_like(self.W), np.zeros_like(self.W), np.zeros_like(self.b), np.zeros_like(self.b))
        b1, b2 = 0.9, 0.999
        for t in range(1, self.steps + 1):          # full-batch Adam: n is small (hundreds to a few thousand)
            P = _softmax(self._logits(X, prior))
            G = (P - Y) * sw[:, None]
            gW = self.scale * (X.T @ G) + self.l2 * self.W / max(n, 1)
            gb = G.sum(axis=0)
            if self.use_prior:    # an unpenalized bias could silently cancel the trusted prior for whole classes
                gb = gb + self.l2 * self.b / max(n, 1)
            mW, vW = b1 * mW + (1 - b1) * gW, b2 * vW + (1 - b2) * gW ** 2
            mb, vb = b1 * mb + (1 - b1) * gb, b2 * vb + (1 - b2) * gb ** 2
            self.W -= self.lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + 1e-8)
            self.b -= self.lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + 1e-8)
        return self

    def proba(self, X: np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
        return _softmax(self._logits(X, prior))

    def to_state(self) -> dict:
        return {"algo": self.algo, "classes": self.classes, "l2": self.l2, "use_prior": self.use_prior,
                "scale": self.scale, "W": self.W, "b": self.b}


class Prototype:
    algo = "prototype"

    def __init__(self, classes: list[str], temp: float = 30.0):
        self.classes, self.temp = list(classes), temp
        self.P: np.ndarray | None = None
        self.present: np.ndarray | None = None

    def fit(self, X, y, w, prior=None):
        d = X.shape[1]
        self.P = np.zeros((len(self.classes), d))
        self.present = np.zeros(len(self.classes), bool)
        for i, c in enumerate(self.classes):
            m = y == c
            if m.any():
                v = (X[m] * w[m, None]).sum(axis=0)
                self.P[i] = v / max(np.linalg.norm(v), EPS)
                self.present[i] = True
        return self

    def proba(self, X, prior=None):
        z = self.temp * (X @ self.P.T)
        z[:, ~self.present] = -1e9
        return _softmax(z)

    def to_state(self):
        return {"algo": self.algo, "classes": self.classes, "temp": self.temp, "P": self.P, "present": self.present}


class KNN:
    algo = "knn"

    def __init__(self, classes: list[str], k: int = 7, temp: float = 20.0):
        self.classes, self.k, self.temp = list(classes), k, temp
        self.X = self.y = self.w = None

    def fit(self, X, y, w, prior=None):
        self.X, self.w = X, w
        idx = {c: i for i, c in enumerate(self.classes)}
        self.y = np.array([idx[c] for c in y])
        return self

    def proba(self, X, prior=None):
        S = X @ self.X.T
        k = min(self.k, S.shape[1])
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        out = np.full((X.shape[0], len(self.classes)), 1e-3)
        for r in range(X.shape[0]):
            for j in top[r]:
                out[r, self.y[j]] += self.w[j] * np.exp(self.temp * (S[r, j] - 1))
        return out / out.sum(axis=1, keepdims=True)

    def to_state(self):
        return {"algo": self.algo, "classes": self.classes, "k": self.k, "temp": self.temp, "X": self.X,
                "y": self.y, "w": self.w}


ALGOS = {"logreg": LogReg, "prototype": Prototype, "knn": KNN}


def make(algo: str, classes: list[str], **kw):
    if algo == "logreg_prior":
        return LogReg(classes, use_prior=True, **kw)
    return ALGOS[algo](classes, **kw)


def dumps(model) -> bytes:
    st = model.to_state()
    arrays = {k: v for k, v in st.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in st.items() if not isinstance(v, np.ndarray)}
    buf = io.BytesIO()
    np.savez_compressed(buf, __meta__=np.array([__import__("json").dumps(meta)]), **arrays)
    return buf.getvalue()


def loads(blob: bytes):
    import json
    z = np.load(io.BytesIO(blob), allow_pickle=False)
    meta = json.loads(str(z["__meta__"][0]))
    algo = meta.pop("algo")
    classes = meta.pop("classes")
    if algo == "logreg":
        m = LogReg(classes, l2=meta["l2"], use_prior=meta["use_prior"], scale=meta["scale"])
        m.W, m.b = z["W"], z["b"]
    elif algo == "prototype":
        m = Prototype(classes, temp=meta["temp"])
        m.P, m.present = z["P"], z["present"]
    else:
        m = KNN(classes, k=meta["k"], temp=meta["temp"])
        m.X, m.y, m.w = z["X"], z["y"], z["w"]
    return m


# ----------------------------------------------------------------------------- decisions
@dataclass
class Decision:
    label: str            # class or "review" (abstained)
    top: str
    p: float
    margin: float


def decide(probs: np.ndarray, classes: list[str], min_p: float = 0.5, min_margin: float = 0.15) -> list[Decision]:
    out = []
    for row in probs:
        o = np.argsort(-row)
        p1, p2 = float(row[o[0]]), float(row[o[1]]) if len(o) > 1 else 0.0
        top = classes[o[0]]
        out.append(Decision(top if (p1 >= min_p and p1 - p2 >= min_margin) else "review", top, p1, p1 - p2))
    return out


def prior_matrix(root_scores: list[dict], classes: list[str]) -> np.ndarray:
    """Trusted zero-shot root scores -> log offsets (fixed, not learned)."""
    M = np.array([[max(float(rs.get(c, 0.0) or 0.0), 1e-4) for c in classes] for rs in root_scores])
    return np.log(M)
