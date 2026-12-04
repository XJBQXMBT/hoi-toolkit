# -*- coding: utf-8 -*-
"""从「物种 × 时间」矩阵估计相互作用项，并转成超边。

模型（乘性 miODE 的比增长率形式）：

    dy_j/dt = y_j · [ a_j (1 - (y_j/k_j)^r) + Σ_g c_g · Π_{i∈g} y_i ]

两边除以 y_j：

    d(log y_j)/dt = a_j(1-(y_j/k_j)^r) + Σ_g c_g Π y_i
                    └── 独立增长 ──┘   └── 相互作用 ──┘

四个必须处理的工程问题（每条都有对应的合成数据检验）
----------------------------------------------------
1. **增长率必须用对数比值**：若 y'=y·m，则 log(y_{t+1}/y_t) = ∫m dt，
   所以 Δlog y/Δt 是 m 的区间平均。用前向差分 (y_{t+1}-y_t)/Δt/y_t 在
   步长较大时有系统偏差，实测可让系数偏 −39%。
2. **特征取区间中点**：与上面的区间平均匹配，进一步把误差降到 ~1%。
3. **基线不可逐单元自由拟合**：独立增长与相互作用都是 t 的光滑函数，
   逐单元放开 (a,k,r) 会把相互作用吸收掉（实测系数被压成 0）。
   默认改为**跨单元共享** (a,k,r)，用剖面似然求：给定 (a,k,r)，
   残差对特征做岭回归，最小化该回归的 SSE。
4. **系数必须换回原始单位**：设计列是 (v-m)/s，所以原始系数 = 标准化系数 / s。
   不换算就在报告里写「每标准差多少」，量纲是错的。

稀疏化：用原始单位系数阈值保留强效应，并报告留一交叉验证 R²。
过参数化时帽子矩阵趋近 1，LOO R² 返回 None——这是真实的数据限制，不掩盖。
"""
from __future__ import annotations

import math
from itertools import combinations

from .linalg import ridge, solve
from .optim import nelder_mead, refine


def _standardize(col):
    n = len(col)
    m = sum(col) / n
    s = (sum((x - m) ** 2 for x in col) / n) ** 0.5
    if s < 1e-12:
        return [0.0] * n, 0.0
    return [(x - m) / s for x in col], s


def _log_rate(y0, y1, dt):
    """区间平均比增长率：Δlog y / Δt。"""
    if dt <= 0:
        return 0.0
    v = math.log(max(y1, 1e-12) / max(y0, 1e-12)) / dt
    return max(min(v, 5.0), -5.0)


def _raw_design(ds, j, max_factors, standardize=True):
    """返回 (X, g, names, unit_of, scales, mids)。

    mids[i] 是第 i 行对应的焦点物种区间中点丰度，供基线拟合使用。
    """
    T = len(ds.times)
    others = [k for k in range(len(ds)) if k != j]

    combos = []
    for size in range(1, max_factors + 1):
        combos.extend(combinations(others, size))

    raw = {c: [] for c in combos}          # 每个特征的全局取值（中点）
    for u in ds.units:
        for c in combos:
            for t in range(T - 1):
                v = 1.0
                for k in c:
                    v *= 0.5 * max(u[k][t], 1e-9) + 0.5 * max(u[k][t + 1], 1e-9)
                raw[c].append(v)

    stat = {c: _standardize(raw[c]) for c in combos} if standardize else None
    mean = {c: sum(raw[c]) / len(raw[c]) for c in combos}
    names = [tuple(ds.labels[k] for k in c) for c in combos]
    scales = [(stat[c][1] if standardize and stat[c][1] > 0 else 1.0) for c in combos]

    X, g, unit_of, mids = [], [], [], []
    for ui, u in enumerate(ds.units):
        y = u[j]
        for t in range(T - 1):
            dt = ds.times[t + 1] - ds.times[t]
            if dt <= 0:
                continue
            row = [1.0]
            for c in combos:
                v = 1.0
                for k in c:
                    v *= 0.5 * max(u[k][t], 1e-9) + 0.5 * max(u[k][t + 1], 1e-9)
                row.append((v - mean[c]) / (stat[c][1] or 1.0) if standardize else v)
            X.append(row)
            g.append(_log_rate(y[t], y[t + 1], dt))
            mids.append(0.5 * max(y[t], 1e-9) + 0.5 * max(y[t + 1], 1e-9))
            unit_of.append(ui)
    return X, g, names, unit_of, scales, mids


def _base_values(p, mids):
    a, k, r = p
    out = []
    for m in mids:
        ratio = min(max(m, 1e-9) / max(k, 1e-9), 1e6)
        try:
            out.append(a * (1 - ratio ** r))
        except OverflowError:
            out.append(a * (1 - 1e30))
    return out


def _fit_base_shared(mids, X, g, lam, rounds=400):
    """跨单元共享 (a,k,r) 的剖面似然：给定基线，剩余部分对特征回归。

    返回 (base 列表, beta)。共享是关键——逐单元放开三参数时，
    基线会把相互作用吸收掉（实测系数被压到 0）。
    """
    ymax = max(mids)

    def sse(p):
        a, k, r = p
        if k <= 0 or r <= 0:
            return float("inf")
        base = _base_values(p, mids)
        target = [g[i] - base[i] for i in range(len(g))]
        beta = ridge(X, target, lam)
        s = 0.0
        for i, row in enumerate(X):
            e = target[i] - sum(b * x for b, x in zip(beta, row))
            s += e * e
        return s

    best = None
    for a0 in (-0.2, 0.2, 0.6, 1.0):
        for kf in (0.8, 1.0, 1.5, 3.0):
            for r0 in (0.5, 1.0, 2.0):
                v = sse((a0, kf * ymax, r0))
                if best is None or v < best[0]:
                    best = (v, a0, kf * ymax, r0)
    _, a0, k0, r0 = best
    p, _ = refine(sse, [a0, k0, r0],
                  [max(abs(a0) * 0.3, 0.05), max(k0 * 0.2, 0.05), 0.2],
                  bounds=[(-5.0, 5.0), (1e-3, ymax * 50.0), (0.05, 8.0)],
                  max_iter=rounds)

    base = _base_values(p, mids)
    target = [g[i] - base[i] for i in range(len(g))]
    return base, ridge(X, target, lam), p


def _fit_base_per_unit(y, times, offset):
    """单单元/对照用：逐单元拟合 a(1-(y/k)^r)。

    注意这只能在没有共享信息时使用；若用它估相互作用，基线会与
    相互作用项竞争同一段曲线，系数不可信。
    """
    T = len(times)
    mids = [0.5 * y[t] + 0.5 * y[t + 1] for t in range(T - 1)]
    g = [_log_rate(y[t], y[t + 1], times[t + 1] - times[t]) for t in range(T - 1)]
    target = [g[t] - offset[t] for t in range(len(g))]
    ymax = max(max(y), 1e-6)

    def sse(p):
        a, k, r = p
        if k <= 0 or r <= 0:
            return float("inf")
        s = 0.0
        for t in range(len(target)):
            d = target[t] - _base_values(p, [mids[t]])[0]
            s += d * d
        return s

    best = None
    for a0 in (-0.3, 0.0, 0.3, 0.6, 0.9, 1.2):
        for kf in (0.6, 0.9, 1.0, 1.2, 1.6):
            for r0 in (0.5, 1.0, 1.5, 2.0, 3.0):
                v = sse((a0, kf * ymax, r0))
                if best is None or v < best[0]:
                    best = (v, a0, kf * ymax, r0)
    _, a0, k0, r0 = best
    p, _ = refine(sse, [a0, k0, r0],
                  [max(abs(a0) * 0.3, 0.05), max(k0 * 0.2, 0.05), 0.2],
                  bounds=[(-5.0, 5.0), (1e-3, ymax * 50.0), (0.05, 8.0)])
    return _base_values(p, mids)


def _xtx_inv_diag(X, lam):
    p = len(X[0])
    A = [[sum(r[i] * r[j] for r in X) + (lam if i == j else 0.0) for j in range(p)]
         for i in range(p)]
    return [solve(A, [1.0 if i == k else 0.0 for i in range(p)])[k] for k in range(p)]


def _loo_r2(X, y, lam):
    """留一交叉验证 R²。过参数化时帽子矩阵趋近 1，返回 None。"""
    beta = ridge(X, y, lam)
    diag = _xtx_inv_diag(X, lam)
    resid, loo, hmax = [], [], 0.0
    for i, row in enumerate(X):
        h = sum(row[k] * row[k] * diag[k] for k in range(len(row)))
        hmax = max(hmax, h)
        e = y[i] - sum(b * x for b, x in zip(beta, row))
        resid.append(e)
        loo.append(e / (1 - h) if h < 0.99 else float("nan"))
    ss_tot = sum((a - sum(y) / len(y)) ** 2 for a in y)
    if ss_tot <= 0:
        return 0.0, 0.0
    r2 = 1 - sum(e * e for e in resid) / ss_tot
    if hmax >= 0.99:
        return r2, None
    return r2, 1 - sum(e * e for e in loo) / ss_tot


def fit_species(ds, j, max_factors=3, lam=1.0, min_effect=0.10, selection=None,
                rounds=3, standardize=True, baseline="shared"):
    """对第 j 个物种拟合。

    baseline="shared"：跨单元共享 (a,k,r)，剖面似然（默认，推荐）。
    baseline="free"  ：逐单元放开 (a,k,r)，交替迭代（单单元时只能用它，
                       但要注意不可识别，结果仅作参考）。

    返回的 terms 一律是**原始单位**的系数（已除以标准化尺度）。
    """
    X, g, names, unit_of, scales, mids = _raw_design(ds, j, max_factors,
                                                     standardize)
    p = len(X[0])

    base_params = None
    if baseline == "shared" and len(ds.units) >= 1:
        base, beta, base_params = _fit_base_shared(mids, X, g, lam)
    else:
        inter = [0.0] * len(g)
        beta = [0.0] * p
        base = [0.0] * len(g)
        for _ in range(max(rounds, 1)):
            base = [0.0] * len(g)
            for ui, u in enumerate(ds.units):
                idx = [t for t, q in enumerate(unit_of) if q == ui]
                if not idx:
                    continue
                sub = _fit_base_per_unit(u[j], ds.times, [inter[t] for t in idx])
                for a, t in enumerate(idx):
                    base[t] = sub[a]
            target = [g[t] - base[t] for t in range(len(g))]
            beta = ridge(X, target, lam)
            inter = [sum(b * x for b, x in zip(beta, row)) for row in X]

    target = [g[t] - base[t] for t in range(len(g))]
    r2_full, loo = _loo_r2(X, target, lam)

    def raw(i):
        return beta[i] / (scales[i - 1] or 1.0)

    def std(i):
        return beta[i]

    if selection in ("aic", "bic"):
        n = len(target)
        pen = math.log(n) if selection == "bic" else 2.0
        chosen = [0]

        def crit(res, k):
            return n * math.log(max(res, 1e-12) / n) + pen * k

        def rss_of(cols):
            Xt = [[row[k] for k in cols] for row in X]
            b = ridge(Xt, target, lam)
            return sum((a - sum(bb * xx for bb, xx in zip(b, row))) ** 2
                       for a, row in zip(target, Xt))

        cur = crit(rss_of(chosen), len(chosen))
        rest = [c for c in range(p) if c not in chosen]
        while rest:
            best = None
            for c in rest:
                v = crit(rss_of(chosen + [c]), len(chosen) + 1)
                if best is None or v < best[0]:
                    best = (v, c)
            if best and best[0] < cur - 1e-9:
                cur = best[0]
                chosen.append(best[1])
                rest.remove(best[1])
            else:
                break
        picked = [col for col in chosen if col >= 1]
    else:
        picked = [i for i in range(1, p) if abs(std(i)) >= min_effect]

    terms = {names[i - 1]: raw(i) for i in picked}
    std_terms = {names[i - 1]: std(i) for i in picked}

    return {"intercept": beta[0], "terms": terms, "std_terms": std_terms,
            "base": base, "r2": r2_full, "loo_r2": loo,
            "n_selected": len(terms), "base_params": base_params,
            "identifiable": baseline == "shared" and len(ds.units) > 1}


def screen(ds, max_factors=3, lam=1.0, min_effect=0.10, selection=None,
           standardize=True, baseline="shared"):
    return {ds.labels[j]: fit_species(ds, j, max_factors, lam, min_effect,
                                      selection, standardize=standardize,
                                      baseline=baseline)
            for j in range(len(ds))}


def to_edges(coefs, cut2=0.0, cut3=0.0, cut4=0.0):
    """系数 -> 超边。

    `coef` 是**原始单位**（dy/dt 里这一项每单位乘积贡献多少）；
    `weight` 取**标准化效应** |β|，因为它无量纲、可跨特征比较，
    用原始系数当权重会让尺度大的特征（如 y²）系统性压过尺度小的。

    阈值也按标准化效应判：min_effect 在 fit 阶段已按 |β| 筛过，
    所以这里默认不再二次筛。
    """
    edges = []
    for focal, res in coefs.items():
        std = res.get("std_terms", res["terms"])
        for combo, v in res["terms"].items():
            size = len(combo)
            cut = (cut2, cut3, cut4)[min(size, 3) - 1]
            eff = std.get(combo, 0.0)
            if abs(eff) <= cut or abs(v) < 1e-12:
                continue
            edges.append({
                "tail": [str(x) for x in combo],
                "head": str(focal),
                "order": size + 1,
                "coef": v,
                "coef_std": eff,
                "sign": 1 if v > 0 else -1,
                "weight": abs(eff),
            })
    edges.sort(key=lambda e: -e["weight"])
    return edges


def permutation_null(ds, max_factors=3, lam=1.0, n_perm=20, seed=0,
                     min_effect=0.0, baseline="shared"):
    """置换零分布：逐单元循环平移每条序列，保留自相关、破坏跨物种对应。

    多单元时必须逐单元平移并保留单元结构；早期版本只取第一个单元
    重建数据集，等于把 100 株压成 1 株，零分布严重失真。
    """
    import random

    from .dataset import Dataset

    rnd = random.Random(seed)
    T = len(ds.times)
    vals = []
    for _ in range(n_perm):
        new_units = []
        for u in ds.units:
            shifted = []
            for row in u:
                off = rnd.randrange(T)
                shifted.append([row[(t + off) % T] for t in range(T)])
            new_units.append(shifted)
        perm = Dataset(ds.labels, new_units[0], ds.times, name="perm",
                       units=new_units)
        coefs = screen(perm, max_factors, lam, min_effect=min_effect,
                       baseline=baseline)
        for res in coefs.values():
            # 收集**标准化效应**，与 min_effect 的筛选口径一致。
            # 若收集原始系数，阈值和筛选项不是一个量，会漏放或误杀。
            std = res.get("std_terms", res["terms"])
            vals.extend(abs(v) for v in std.values())
    vals.sort()
    return vals


def quantile(vals, q):
    if not vals:
        return 0.0
    i = min(int(q * (len(vals) - 1)), len(vals) - 1)
    return vals[i]
