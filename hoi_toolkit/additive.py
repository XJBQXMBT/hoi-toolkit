# -*- coding: utf-8 -*-
"""按作者 R 代码的真实结构实现：加性依赖项 + 时间基底。

作者 Co-culutural.R 的核心三行：

    miu1 <- ode(y=state, times, func=Lorenz, parms=c(r1,a1,k1))     # 逻辑斯蒂
    miu2 <- ode.sovle.ind(effect, para=c_1..c_k, ...)               # 依赖项，单独积分
    miu  <- rowSums(cbind(miu1, miu2[,2]))                          # 两者相加

而 ode.sovle.ind 的导数形式是

    d(miu2)/dt = Q(t) · P(t),     Q(t) = Σ_m c_m · L_m(t)

于是

    y(t) = logistic(t; a,k,r) + Σ_m c_m · B_m(t),
    B_m(t) = ∫_0^t L_m(s)·P(s) ds

要点（与论文正文不同，但与代码一致）：
1. **加性**，不是乘性 y·Q；
2. Q 是**时间**的光滑函数，不是丰度的函数；
3. 固定 (a,k,r) 后，模型对 c **线性**，可直接最小二乘求解。

这正是之前用乘性形式只得到 2% 改善的原因。
"""
from __future__ import annotations

import math

from .linalg import ridge


def logistic_curve(a, k, r, y0, times, nsub=8):
    """逻辑斯蒂轨迹 a·y·(1-(y/k)^r)。"""
    y = y0
    out = [y]
    for i in range(len(times) - 1):
        h = (times[i + 1] - times[i]) / nsub
        for _ in range(nsub):
            def f(v):
                vv = max(v, 1e-9)
                return a * vv * (1 - (min(vv / max(k, 1e-9), 1e6)) ** r)
            k1 = f(y)
            k2 = f(y + h / 2 * k1)
            k3 = f(y + h / 2 * k2)
            k4 = f(y + h * k3)
            y = max(min(y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), 1e3), 0.0)
        out.append(y)
    return out


def legendre_time(times, order=3):
    """作者 Legendre.model11 的等价实现（映射到 [-1,1] 后逐阶计算）。"""
    lo, hi = min(times), max(times)
    ti = [-1.0 + 2.0 * (t - lo) / (hi - lo) if hi > lo else 0.0 for t in times]
    cols = [[1.0] * len(times)]
    if order >= 2:
        cols.append([3.0 * v for v in ti])                     # 0.5*(6v)
    if order >= 3:
        cols.append([0.5 * (15 * v * v - 3) for v in ti])
    if order >= 4:
        cols.append([0.125 * (140 * v ** 3 - 60 * v) for v in ti])
    return cols[:order]


def additive_basis(times, partner, order=3, nsub=None):
    """B_m(t) = ∫_{t_0}^{t} L_m(s)·P(s) ds。

    P 与 L 都只在采样点上已知，按**分段线性**处理；此时梯形公式是精确的，
    所以每个区间只用两个端点：

        B_m(t_{i+1}) = B_m(t_i) + (t_{i+1}-t_i)/2 · (L_m P |_i + L_m P |_{i+1})

    注意这里是**累积**积分：B_m(t_{i+1}) 必须继承 B_m(t_i)。
    早期版本把每个区间从 0 重新累加，导致 B₀ 恒等于 1（而不是 t），
    所有加性模型的结果都因此失效——已由 `test_additive_basis` 捕获。
    """
    L = legendre_time(times, order)
    n = len(times)
    B = [[0.0] * n for _ in range(order)]

    for m in range(order):
        prod = [L[m][i] * partner[i] for i in range(n)]
        acc = 0.0
        B[m][0] = 0.0
        for i in range(n - 1):
            h = times[i + 1] - times[i]
            acc += 0.5 * h * (prod[i] + prod[i + 1])
            B[m][i + 1] = acc
    return B


def fit_coefs(logistic, B, y, lam=1e-6):
    """固定 logistic，最小二乘（带极小岭）求加性系数。"""
    n = len(y)
    X = [[B[m][i] for m in range(len(B))] for i in range(n)]
    resid = [y[i] - logistic[i] for i in range(n)]
    return ridge(X, resid, lam)


def fit_strain(y, partner, times, base, order=3, lam=1e-6):
    """单株：用给定 (a,k,r) 解加性系数，并返回预测与 R²。"""
    a, k, r = base
    lg = logistic_curve(a, k, r, y[0], times)
    B = additive_basis(times, partner, order)
    c = fit_coefs(lg, B, y, lam)
    pred = [lg[i] + sum(c[m] * B[m][i] for m in range(len(c))) for i in range(len(y))]
    m = sum(y) / len(y)
    ss_tot = sum((v - m) ** 2 for v in y)
    r2 = 1 - sum((u - v) ** 2 for u, v in zip(y, pred)) / ss_tot if ss_tot else 0.0
    return c, pred, r2


def fit_shared(units, partners, bases, times, order=3, lam=1e-6):
    """跨单元共享加性系数（每株的 a,k,r 固定）。"""
    n = len(times)
    rows, ys = [], []
    for u, p, base in zip(units, partners, bases):
        lg = logistic_curve(base[0], base[1], base[2], u[0], times)
        B = additive_basis(times, p, order)
        for i in range(n):
            rows.append([B[m][i] for m in range(order)])
            ys.append(u[i] - lg[i])
    return ridge(rows, ys, lam)


# ---------------------------------------------------------------- partial pooling

def _strain_system(units_y, partners, bases, times, order=3):
    """预计算每株的 B（T×order）与 r = y - logistic。"""
    systems = []
    for y, p, base in zip(units_y, partners, bases):
        lg = logistic_curve(base[0], base[1], base[2], y[0], times)
        B = additive_basis(times, p, order)
        X = [[B[m][i] for m in range(order)] for i in range(len(y))]
        r = [y[i] - lg[i] for i in range(len(y))]
        systems.append((X, r))
    return systems


def _solve_small(A, b):
    """3×3 左右的小型线性方程组。"""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c and abs(M[r][c]) > 1e-15:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def _fit_one(X, r, mu, lam):
    p = len(mu)
    BtB = [[sum(row[i] * row[j] for row in X) for j in range(p)] for i in range(p)]
    Btr = [sum(row[i] * rv for row, rv in zip(X, r)) for i in range(p)]
    A = [[BtB[i][j] + (lam if i == j else 0.0) for j in range(p)] for i in range(p)]
    b = [Btr[i] + lam * mu[i] for i in range(p)]
    return _solve_small(A, b)


def partial_pooling(units_y, partners, bases, times, order=3, lam=0.1,
                    n_iter=60, tol=1e-10):
    """每株系数 c_i = μ + u_i，向群体均值 μ 收缩。

    lam 越大收缩越强：lam→∞ 退化为全部共享，lam→0 退化为逐株独立。
    """
    systems = _strain_system(units_y, partners, bases, times, order)
    mu = [0.0] * order
    coefs = [list(mu) for _ in systems]
    for _ in range(n_iter):
        coefs = [_fit_one(X, r, mu, lam) for X, r in systems]
        new_mu = [sum(c[m] for c in coefs) / len(coefs) for m in range(order)]
        if max(abs(a - b) for a, b in zip(mu, new_mu)) < tol:
            mu = new_mu
            break
        mu = new_mu
    return mu, coefs


def pooling_r2(units_y, partners, bases, times, coefs, order=3):
    """给定每株系数的拟合优度。"""
    ss_res = ss_tot = 0.0
    for y, p, base, c in zip(units_y, partners, bases, coefs):
        lg = logistic_curve(base[0], base[1], base[2], y[0], times)
        B = additive_basis(times, p, order)
        pred = [lg[i] + sum(c[m] * B[m][i] for m in range(order))
                for i in range(len(y))]
        ss_res += sum((a - b) ** 2 for a, b in zip(y, pred))
        m = sum(y) / len(y)
        ss_tot += sum((a - m) ** 2 for a in y)
    return 1 - ss_res / ss_tot if ss_tot else 0.0


def loo_error(units_y, partners, bases, times, order=3, lam=0.1):
    """留一株交叉验证：用其余株估 μ，预测被留出的那一株。"""
    systems = _strain_system(units_y, partners, bases, times, order)
    n = len(systems)
    total = 0.0
    for k in range(n):
        # 用除 k 外的株估 mu
        mu = [0.0] * order
        for _ in range(25):
            coefs = [_fit_one(systems[i][0], systems[i][1], mu, lam)
                     for i in range(n) if i != k]
            mu = [sum(c[m] for c in coefs) / len(coefs) for m in range(order)]
        c = _fit_one(systems[k][0], systems[k][1], mu, lam)
        pred = [sum(c[m] * row[m] for m in range(order)) for row in systems[k][0]]
        total += sum((a - b) ** 2 for a, b in zip(systems[k][1], pred))
    return total
