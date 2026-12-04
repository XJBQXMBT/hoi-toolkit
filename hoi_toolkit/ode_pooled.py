# -*- coding: utf-8 -*-
"""完整 ODE 的跨株汇总拟合。

为什么必须换掉线性近似
----------------------
线性近似直接在共培养数据上回归比增长率，于是"独立增长"和"相互作用"抢同一份信号，
符号会被饱和效应带反。本模块改成两步：

1. **独立增长**：从**单培养**数据拟合每株自己的 a、k、r（不掺任何相互作用）；
2. **相互作用**：固定 a、k、r，在共培养数据上用**完整 ODE 轨迹**拟合
   跨株共享的系数。

模型（焦点物种 j，第 i 株）：

    dy_j/dt = a_ij·y_j·(1-(y_j/k_ij)^r_ij) + y_j·Σ_g c_{j,g}·Π_{k∈g} y_k

其中 c_{j,g} 只与物种有关、与菌株无关（这才是"共享"），
而 a、k、r 每株不同（不同菌株生长能力本就不同）。
"""
from __future__ import annotations

import math
from itertools import combinations

from .linalg import solve


# ---------------------------------------------------------------- 数值

def rk4(f, y0, times, nsub=4):
    ys = [y0]
    y = y0
    for i in range(len(times) - 1):
        h = (times[i + 1] - times[i]) / nsub
        for s in range(nsub):
            t = times[i] + s * h
            k1 = f(t, y)
            k2 = f(t + h / 2, y + h / 2 * k1)
            k3 = f(t + h / 2, y + h / 2 * k2)
            k4 = f(t + h, y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            y = max(min(y, 80.0), 0.0)
        ys.append(y)
    return ys


def nelder_mead(f, x0, steps, max_iter=300, tol=1e-9):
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
        if abs(vals[-1] - vals[0]) < tol:
            break
        centroid = [sum(simplex[i][j] for i in range(n)) / n for j in range(n)]
        xr = [centroid[j] + (centroid[j] - simplex[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr < vals[0]:
            xe = [centroid[j] + 2 * (centroid[j] - simplex[-1][j]) for j in range(n)]
            fe = f(xe)
            simplex[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = [centroid[j] + 0.5 * (simplex[-1][j] - centroid[j]) for j in range(n)]
            fc = f(xc)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    simplex[i] = [simplex[0][j] + 0.5 * (simplex[i][j] - simplex[0][j])
                                  for j in range(n)]
                    vals[i] = f(simplex[i])
    best = min(range(n + 1), key=lambda i: vals[i])
    return simplex[best], vals[best]


# ---------------------------------------------------------------- 独立增长

def fit_independent(y, times, nsub=4):
    """从单培养曲线拟合 a、k、r（先网格后局部搜索）。"""
    def loss(p):
        a, k, r = p[0], max(abs(p[1]), 1e-3), max(min(abs(p[2]), 6.0), 0.1)
        sim = rk4(lambda t, v: a * v * (1 - (min(max(v, 1e-9) / k, 1e6)) ** r),
                  y[0], times, nsub)
        return sum((a1 - b1) ** 2 for a1, b1 in zip(y, sim))

    ymax = max(max(y), 1e-6)
    best = None
    for a0 in (0.2, 0.6):
        for kf in (1.0, 1.4):
            for r0 in (1.0, 1.5):
                p, v = nelder_mead(loss, [a0, kf * ymax, r0],
                                   [0.1, 0.1 * ymax, 0.2], 80)
                if best is None or v < best[1]:
                    best = (p, v)
    return best[0], best[1]


# ---------------------------------------------------------------- 共享相互作用

def legendre(v, order=3):
    P = [1.0, v]
    for n in range(1, order - 1):
        P.append(((2 * n + 1) * v * P[n] - n * P[n - 1]) / (n + 1))
    return P[:order]


def simulate_focal(y0, times, base, covs, coefs, nsub=4, stats=None, order=1):
    """给定 a,k,r 与协变量轨迹，积分焦点物种。

    coefs 的键是 combo，值是长度 order 的列表（Legendre 系数）。
    stats 给出每个 combo 的中心与尺度，用于把乘积映射到 [-1,1]。
    """
    a, k, r = base
    terms = list(coefs.keys())

    def rhs(t, v):
        vi = max(v, 1e-9)
        val = a * vi * (1 - (min(vi / k, 1e6)) ** r)
        dep = 0.0
        for combo in terms:
            prod = 1.0
            for idx in combo:
                prod *= max(_interp(times, covs[idx], t), 1e-9)
            if stats and combo in stats:
                m, sd = stats[combo]
                vv = 0.0 if sd <= 0 else max(min((prod - m) / sd, 1e3), -1e3)
            else:
                vv = prod
            P = legendre(vv, order)
            q = sum(coefs[combo][i] * P[i] for i in range(order))
            dep += q * prod
        return val + vi * dep

    return rk4(rhs, y0, times, nsub)


def _interp(times, vals, t):
    if t <= times[0]:
        return vals[0]
    if t >= times[-1]:
        return vals[-1]
    for i in range(len(times) - 1):
        if times[i] <= t <= times[i + 1]:
            span = times[i + 1] - times[i]
            w = 0.0 if span <= 0 else (t - times[i]) / span
            return vals[i] * (1 - w) + vals[i + 1] * w
    return vals[-1]


def fit_shared(units, bases, focal, n_terms=2, lam=1e-3, max_iter=400, order=1):
    """在所有单元上拟合共享的相互作用系数。

    units: [ [species][time] ] 每个单元
    bases: [ (a,k,r) ] 每个单元焦点物种的独立增长参数
    focal: 焦点物种下标
    n_terms: 2 = 只用单伙伴；3 = 再加"伙伴乘积"项
    """
    T = len(units[0][0])
    times = list(range(T))
    nsp = len(units[0])
    others = [k for k in range(nsp) if k != focal]

    combos = [(k,) for k in others]
    if n_terms >= 3 and len(others) >= 2:
        combos.append(tuple(others))

    # 每个 combo 的全局中心/尺度，用于把乘积映射到合理区间
    stats = {}
    for c in combos:
        vals = []
        for u in units:
            for t in times:
                prod = 1.0
                for k in c:
                    prod *= max(u[k][t], 1e-9)
                vals.append(prod)
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
        stats[c] = (m, sd)

    n_par = len(combos) * order

    def unpack(vec):
        return {c: [vec[i * order + j] for j in range(order)]
                for i, c in enumerate(combos)}

    def loss(vec):
        coefs = unpack(vec)
        total = 0.0
        for u, base in zip(units, bases):
            y = u[focal]
            sim = simulate_focal(y[0], times, base, u, coefs, stats=stats, order=order)
            total += sum((a - b) ** 2 for a, b in zip(y, sim))
        return total + lam * sum(v * v for v in vec)

    x0 = [0.0] * n_par
    scale = 1e-3 if order == 1 else 0.02
    x, v = nelder_mead(loss, x0, [scale] * n_par, max_iter)
    return {c: unpack(x)[c] for c in combos}, v


def r2_of(units, bases, focal, coefs, stats=None, order=1):
    """共享系数下的拟合优度（相对各单元均值）。"""
    T = len(units[0][0])
    times = list(range(T))
    ss_res = ss_tot = 0.0
    for u, base in zip(units, bases):
        y = u[focal]
        sim = simulate_focal(y[0], times, base, u, coefs, stats=stats, order=order)
        ss_res += sum((a - b) ** 2 for a, b in zip(y, sim))
        m = sum(y) / len(y)
        ss_tot += sum((a - m) ** 2 for a in y)
    return 1 - ss_res / ss_tot if ss_tot else 0.0
