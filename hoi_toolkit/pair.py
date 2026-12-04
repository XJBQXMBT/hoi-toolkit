# -*- coding: utf-8 -*-
"""把「一对关系」当作对象来建模，补上四叶树缺失的那个面。

问题
----
四叶树 (m, ((k,l), j)) 的边界有四个面：

    ((k,l), j)   主动三元，估得出来
    (m, (k,j))   被动三元，估得出来
    (m, (k,l))   ← 没有焦点物种，估不出来
    (m, (k,l))   （与上一行同形，共四个面）

少了它，四链不"允许"，β₄ 恒为 0。这不是代码 bug，而是"以焦点为中心"的建模
天然看不见"一对关系本身"。

解决办法：不需要新假设
----------------------
令 z_{kl}(t) = y_k(t) · y_l(t)，则

    d log z_{kl}/dt = d log y_k/dt + d log y_l/dt = g_k + g_l

也就是说，"一对关系"的增长率就是两个物种比增长率之和——由个体动力学直接推出。
于是可以像拟合单个物种那样，拟合"一对关系"对第三个物种的响应：

    g_{kl}(t) ≈ a + Σ_{m∉{k,l}} c_m · ŷ_m(t)

得到的 c_m 就是树 (m, (k,l)) 的系数，语义是"m 如何调节 k 与 l 这一对关系"。
"""
from __future__ import annotations

from itertools import combinations

from .linalg import ridge


def _standardize(col):
    n = len(col)
    m = sum(col) / n
    s = (sum((x - m) ** 2 for x in col) / n) ** 0.5
    if s < 1e-12:
        return [0.0] * n, 0.0
    return [(x - m) / s for x in col], s


def _growth(ds, k):
    y = ds.matrix[k]
    out = []
    for t in range(len(ds.times) - 1):
        dt = ds.times[t + 1] - ds.times[t]
        if dt <= 0:
            continue
        g = (y[t + 1] - y[t]) / dt / max(y[t], 1e-6)
        out.append(max(min(g, 5.0), -5.0))
    return out


def pair_trees(ds, lam=1.0, min_effect=0.10):
    """返回 [((m, (k,l)), coef)]——"m 调节 k-l 这一对关系"。

    系数来自对 g_k + g_l 的回归，不需要额外假设。
    """
    n = len(ds)
    growth = [_growth(ds, k) for k in range(n)]
    out = []

    for k, l in combinations(range(n), 2):
        g_pair = [a + b for a, b in zip(growth[k], growth[l])]
        others = [m for m in range(n) if m not in (k, l)]
        if not others:
            continue
        feats = [_standardize(ds.matrix[m][:len(g_pair)])[0] for m in others]
        X = [[1.0] + [f[t] for f in feats] for t in range(len(g_pair))]
        beta = ridge(X, g_pair, lam)
        for i, m in enumerate(others):
            c = beta[1 + i]
            if abs(c) >= min_effect:
                out.append(((ds.labels[m], (ds.labels[k], ds.labels[l])), c))
    return out


def completion_stats(ds, edges, pair_coefs, brackets="all"):
    """统计加上"关系对象"之后，四叶树有多少棵四个面齐全。"""
    from .pipeline import edges_to_trees, weighted
    from .intcomplex import boundary, leaves

    trees = edges_to_trees(edges, brackets)
    trees += pair_coefs
    report = {}
    for mode in ("pos", "neg", "mixed"):
        wt = weighted(trees, mode)
        active = set(wt)
        four = [t for t in wt if leaves(t) == 4]
        full = sum(1 for t in four if all(f in active for f in boundary(t)))
        report[mode] = (len(four), full)
    return report
