# -*- coding: utf-8 -*-
"""从拟合参数构建 HOI 超图，并计算 Betti 数（单纯复形近似）。"""
from dataclasses import dataclass, field
from itertools import combinations
from .core import SPECIES, legendre, map_v

@dataclass
class Edge:
    tail: tuple
    head: str
    order: int
    weight: float
    sign: int
    qmin: float
    qmax: float

    def label(self):
        return "%s→%s" % ("+".join(self.tail), self.head)

def build_edges(theta, model, grid=21):
    """把每个 Q 函数在观测范围上的均值/极值变成一条超边。"""
    ps = model.unpack(theta)
    edges = []
    for j, sp in enumerate(SPECIES):
        o1, o2 = (j + 1) % 3, (j + 2) % 3
        pairs = [
            (ps[j]["c1"], SPECIES[o1], (SPECIES[o1],), 2),
            (ps[j]["c2"], SPECIES[o2], (SPECIES[o2],), 2),
            (ps[j]["ch"], None, tuple(sorted([SPECIES[o1], SPECIES[o2]])), 3),
        ]
        for coefs, single, tail, order in pairs:
            key = tail[0] if order == 2 else "".join(tail)
            lo, hi = model.ranges[key]
            vals = []
            for i in range(grid):
                x = lo + (hi - lo) * i / (grid - 1)
                v = map_v(x, lo, hi)
                P = legendre(v, model.order)
                vals.append(sum(coefs[m] * P[m] for m in range(model.order)))
            mean = sum(vals) / len(vals)
            weight = sum(abs(v) for v in vals) / len(vals)
            sign = 1 if mean > 0.02 else (-1 if mean < -0.02 else 0)
            edges.append(Edge(tail=tail, head=sp, order=order, weight=weight,
                              sign=sign, qmin=min(vals), qmax=max(vals)))
    return edges

# ---------------------------------------------------------------- 同调

def _simplices(edges, nodes=None):
    sims = set()
    if nodes:
        for v in nodes:
            sims.add((v,))
    for e in edges:
        if e.sign == 0:
            continue
        sims.add(tuple(sorted(set(e.tail) | {e.head})))
    changed = True
    while changed:
        changed = False
        for s in list(sims):
            if len(s) <= 1:
                continue
            for k in range(1, len(s)):
                for face in combinations(s, k):
                    if face not in sims:
                        sims.add(face); changed = True
    return sims

def _gf2_rank(rows, ncols):
    rows = list(rows); rank = 0
    for col in range(ncols):
        pivot = None
        for r in range(rank, len(rows)):
            if (rows[r] >> col) & 1:
                pivot = r; break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(len(rows)):
            if r != rank and ((rows[r] >> col) & 1):
                rows[r] ^= rows[rank]
        rank += 1
    return rank

def betti(edges, max_dim=3, nodes=None):
    sims = _simplices(edges, nodes)
    by = {}
    for s in sims:
        by.setdefault(len(s) - 1, set()).add(s)
    for d in range(max_dim + 1):
        by.setdefault(d, set())

    def boundary(d):
        cols = sorted(by[d]); rows = sorted(by[d - 1])
        mat = []
        for r in rows:
            bits = 0
            for j, s in enumerate(cols):
                if set(r).issubset(set(s)):
                    bits |= (1 << j)
            mat.append(bits)
        return mat

    ranks = {d: _gf2_rank(boundary(d), len(by[d])) for d in range(1, max_dim + 1)}
    ranks[max_dim + 1] = 0
    out = {d: (len(by[d]) - ranks.get(d, 0)) - ranks.get(d + 1, 0) for d in range(max_dim + 1)}
    return out, {d: len(by[d]) for d in range(max_dim + 1)}

def persistence_sweep(edges, steps=10, max_dim=2):
    """按权重阈值扫描：每个阈值下算一次 Betti。粗粒度条码。"""
    if not edges:
        return []
    wmax = max(e.weight for e in edges)
    out = []
    for k in range(steps + 1):
        thr = wmax * k / steps
        sub = [e for e in edges if e.weight >= thr]
        b, _ = betti(sub, max_dim)
        out.append((round(thr, 4), b.get(0, 0), b.get(1, 0), b.get(2, 0)))
    return out
