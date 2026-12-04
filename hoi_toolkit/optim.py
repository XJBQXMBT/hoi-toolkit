# -*- coding: utf-8 -*-
"""零依赖的 Nelder-Mead 单纯形优化 + 「粗网格 → 局部精修」工具。

为什么单独成一个模块
--------------------
`model.py` 原先用三参数粗网格拟合独立增长 a(1-(y/k)^r)：
a ∈ {-0.3,0,0.3,0.6,0.9,1.2}、k ∈ {0.6..1.6}×ymax、r ∈ {0.5,1,1.5,2,3}。
网格步长太大，拟合出的 a 与真值差 9–15%，残差里残留的独立增长会被
相互作用项吸收，**连符号都能翻**。这里给出网格起点 + 单纯形精修。
"""
from __future__ import annotations


def nelder_mead(f, x0, steps, max_iter=800, tol=1e-10):
    """标准 Nelder-Mead。返回 (最优点, 最优值)。"""
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        p = list(x0)
        p[i] += steps[i]
        simplex.append(p)
    vals = [f(p) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + tol):
            break

        cen = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]

        xr = [cen[j] + (cen[j] - simplex[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [cen[j] + 2.0 * (cen[j] - simplex[-1][j]) for j in range(n)]
            fe = f(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = [cen[j] + 0.5 * (simplex[-1][j] - cen[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = [(simplex[i][j] + simplex[0][j]) / 2 for j in range(n)]
                    vals[i] = f(simplex[i])

    best = min(range(n + 1), key=lambda i: vals[i])
    return simplex[best], vals[best]


def refine(f, x0, steps, bounds=None, max_iter=400):
    """在 x0 附近精修；bounds 为 [(lo, hi)]，越界返回 inf。"""
    if bounds is None:
        return nelder_mead(f, x0, steps, max_iter)

    def penalized(p):
        for v, (lo, hi) in zip(p, bounds):
            if v < lo or v > hi:
                return float("inf")
        return f(p)

    p, v = nelder_mead(penalized, x0, steps, max_iter)
    if v == float("inf"):
        return list(x0), f(list(x0))
    return p, v
