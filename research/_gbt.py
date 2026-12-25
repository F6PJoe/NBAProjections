"""Tiny gradient-boosted trees (numpy only), absolute-error loss: median-seeking, like our average miss."""
import numpy as np
class GBT:
    def __init__(s, n=250, depth=4, lr=.06, leaf=150, bins=48, seed=0, sub=.6, fsub=.5): s.__dict__.update(locals()); s.T = []
    def bin(s, X): return np.stack([np.searchsorted(e, X[:, j], side="right") for j, e in enumerate(s.E)], 1).astype(np.int64)
    def fit(s, X, y, Xv=None, yv=None, off=None):
        r = np.random.default_rng(s.seed); s.E = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, s.bins)[1:-1])) for j in range(X.shape[1])]
        B = s.bin(X); P = np.zeros(len(y)); Bv = s.bin(Xv) if Xv is not None else None; Pv = np.zeros(len(yv)) if Xv is not None else None; s.curve = []; s.imp = np.zeros(X.shape[1])
        for t in range(s.n):
            res = y - P; g = np.sign(res); I = r.random(len(y)) < s.sub; fs = r.choice(X.shape[1], int(X.shape[1] * s.fsub), replace=False)
            node = np.zeros(len(y), np.int64); tree = []
            for d in range(s.depth):
                K = 2 ** d; best = [(1e-9, -1, 0)] * K
                for j in fs:
                    k = node[I] * s.bins + B[I, j]; G = np.bincount(k, g[I], K * s.bins).reshape(K, -1).cumsum(1); C = np.bincount(k, minlength=K * s.bins).reshape(K, -1).cumsum(1)
                    GT, CT = G[:, -1:], C[:, -1:]; ok = (C >= s.leaf) & (CT - C >= s.leaf)
                    gain = np.where(ok, G ** 2 / np.maximum(C, 1) + (GT - G) ** 2 / np.maximum(CT - C, 1) - GT ** 2 / np.maximum(CT, 1), 0); b = gain.argmax(1)
                    for q in range(K):
                        if gain[q, b[q]] > best[q][0]: best[q] = (gain[q, b[q]], j, b[q])
                for b in best:
                    if b[1] >= 0: s.imp[b[1]] += b[0]
                f = np.array([b[1] for b in best]); c = np.array([b[2] for b in best]); tree.append((f, c)); node = s.step(B, node, f, c)
            L = np.zeros(2 ** s.depth); o = np.argsort(node[I], kind="stable"); nn, rr = node[I][o], res[I][o]
            for q, v in zip(*(lambda u, i: (u, np.split(rr, i[1:])))(*np.unique(nn, return_index=True))): L[q] = np.median(v) * len(v) / (len(v) + 50)
            L *= s.lr; s.T.append((tree, L)); P += L[node]
            if Bv is not None: Pv += s.one(Bv, tree, L); s.curve.append(np.abs(yv - Pv).mean())
        return s
    def step(s, B, node, f, c): j = f[node]; return node * 2 + ((j >= 0) & (B[np.arange(len(B)), np.maximum(j, 0)] > c[node]))
    def one(s, B, tree, L):
        n = np.zeros(len(B), np.int64)
        for f, c in tree: n = s.step(B, n, f, c)
        return L[n]
    def predict(s, X, k=None): B = s.bin(X); return sum(s.one(B, t, L) for t, L in s.T[:k])
