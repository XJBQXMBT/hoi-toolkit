# -*- coding: utf-8 -*-
"""四阶被动 HOI（Eq. 3）的估计。

式 (3)：
    Q_{j j1 j2}(z) = Q^D_{j j1 j2}(z) + Σ_{j''} P_{j j1 j2 j''}(y_{j''})

在乘性 miODE 里，焦点物种的比增长率为
    g_j = a(1-(y_j/k)^r) + Σ_k c_k f(y_k) + Σ_{k<l} c_{kl} f(y_k,y_l) + Σ_{k<l<m} c_{klm} f(y_k,y_l,y_m)

三因子项 c_{klm} 就是「(k,l) 这一对作用受到第三个伙伴 m 的调节」，
对应 4 叶树 (m, ((k,l), j))。这是四阶被动 HOI 的最直接可估形式。

本模块只做一件事：把三因子系数估出来，并给出强度与符号。
"""
from __future__ import annotations

from itertools import combinations

from .six import load_six, _solve


def _basis(mat, j, others, order=3):
    """给焦点 j 构造 1/2/3 因子特征。"""
    cols, names = [], []
    for size in (1, 2, 3):
        for combo in combinations(others, size):
            names.append(combo)
            cols.append([1.0] * len(mat[j]))
            for _ in combo:
                pass
    # 逐列重算（上面只是为了占位）
    cols = []
    for size in (1, 2, 3):
        for combo in combinations(others, size):
            col = [1.0] * len(mat[j])
            for k in combo:
                col = [a * b for a, b in zip(col, mat[k])]
            cols.append(col)
    return cols, names


def screen4(labels, mat, lam=1.0):
    """返回每个焦点的三因子系数 {(focal, (a,b,c)): coef}。"""
    n = len(labels)
    out = {}
    for j in range(n):
        others = [k for k in range(n) if k != j]
        cols, names = _basis(mat, j, others)
        # 因变量：比增长率
        g = []
        for t in range(len(mat[j]) - 1):
            g.append(mat[j][t + 1] - mat[j][t])

        # 设计矩阵：截距 + 1/2/3 因子 + 自己的线性项（作独立项代理）
        X = [[1.0, mat[j][t]] + [c[t] for c in cols] for t in range(len(g))]
        # 岭回归
        p = len(X[0])
        XtX = [[sum(X[r][i] * X[r][j2] for r in range(len(X))) + (lam if i == j2 else 0)
                for j2 in range(p)] for i in range(p)]
        Xty = [sum(X[r][i] * g[r] for r in range(len(X))) for i in range(p)]
        beta = _solve(XtX, Xty)

        # 1 + 1(self) 之后的列对应 1/2/3 因子，顺序与 names 一致
        for idx, combo in enumerate(names):
            if len(combo) == 3:
                out[(labels[j], tuple(labels[k] for k in combo))] = beta[2 + idx]
    return out


def top_terms(coefs, k=12):
    rows = [(abs(v), key, v) for key, v in coefs.items()]
    rows.sort(reverse=True)
    return rows[:k]


def main():
    labels, mat = load_six()
    coefs = screen4(labels, mat, lam=1.0)
    print("三因子项（四阶被动 HOI 候选）共 %d 条" % len(coefs))
    print("\n最强的 12 条：")
    print("%-28s %10s" % ("(伙伴,伙伴,伙伴) → 焦点", "系数"))
    for _, (focal, combo), v in top_terms(coefs, 12):
        print("%-28s %+10.4f" % ("+".join(combo) + " → " + focal, v))
    pos = sum(1 for v in coefs.values() if v > 0)
    neg = sum(1 for v in coefs.values() if v < 0)
    print("\n符号：正 %d 条，负 %d 条" % (pos, neg))
    big = [v for v in coefs.values() if abs(v) > 1e-3]
    print("|系数|>1e-3 的：%d 条" % len(big))


if __name__ == "__main__":
    main()
