# -*- coding: utf-8 -*-
"""用三菌子群数据分离主动 HOI 与四阶被动 HOI。

论文的设计：六菌数据里测到的三阶效应，等于
    纯主动 HOI（Q^D） + Σ 第四个物种的调节 P(y_j'')
而三菌子群（123 / 456）里没有第四个物种，所以那里测到的就是干净的 Q^D。

本模块：
1. 在三菌子群与六菌数据上分别估同一个三阶系数；
2. 比较符号与大小；
3. 差值 = 四阶被动的总调节量。

注意：两个数据集各自做 log(v+1) 但不平移，避免常数平移污染乘积项。
"""
from __future__ import annotations

import math
import os
from itertools import combinations

from .six import _solve

# 六菌/三菌子群数据目录。用环境变量 HOI_SIX_DATA_DIR 指定；留空表示不加载示例数据。
BASE = os.environ.get("HOI_SIX_DATA_DIR", "")
FILES = {"123": ("123.csv", ["1", "2", "3"]),
         "456": ("456.csv", ["4", "5", "6"]),
         "hexad": ("123456.csv", ["1", "2", "3", "4", "5", "6"])}


def load(name):
    fn, labels = FILES[name]
    path = os.path.join(BASE, fn)
    if not os.path.exists(path):
        raise FileNotFoundError(
            "找不到 %s。请用环境变量 HOI_SIX_DATA_DIR 指向含该文件的目录，"
            "或改用 hoi_toolkit.Dataset.from_csv_long() 载入你自己的数据。" % path)
    with open(path, encoding="utf-8-sig") as f:
        rows = [r.strip().split(",") for r in f if r.strip()]
    mat = [[math.log10(float(v) + 1.0) for v in r[1:12]] for r in rows[1:]]
    return labels, mat


def fit_terms(labels, mat, lam=1.0):
    """返回每个焦点的 1/2/3 因子系数，键为 (focal, combo)。"""
    out = {}
    n = len(labels)
    for j in range(n):
        others = [k for k in range(n) if k != j]
        feats, names = [], []
        for size in (1, 2, 3):
            for combo in combinations(others, size):
                col = [1.0] * len(mat[j])
                for k in combo:
                    col = [a * b for a, b in zip(col, mat[k])]
                feats.append(col)
                names.append(combo)
        X, Y = [], []
        for t in range(len(mat[j]) - 1):
            g = (mat[j][t + 1] - mat[j][t]) / max(mat[j][t], 1e-3)
            X.append([1.0, mat[j][t]] + [c[t] for c in feats])
            Y.append(max(min(g, 5.0), -5.0))
        p = len(X[0])
        XtX = [[sum(X[r][i] * X[r][k] for r in range(len(X))) + (lam if i == k else 0.0)
                for k in range(p)] for i in range(p)]
        Xty = [sum(X[r][i] * Y[r] for r in range(len(X))) for i in range(p)]
        beta = _solve(XtX, Xty)
        for idx, combo in enumerate(names):
            out[(labels[j], tuple(labels[k] for k in combo))] = beta[2 + idx]
    return out


def main():
    tri = {k: load(k) for k in ("123", "456")}
    hex_labels, hex_mat = load("hexad")

    for key in ("123", "456"):
        labels, mat = tri[key]
        print("=" * 66)
        print("三菌子群 %s：物种 %s" % (key, labels))
        t_coef = fit_terms(labels, mat)
        h_coef = fit_terms(hex_labels, hex_mat)

        print("%-16s %10s %10s %8s" % ("三阶项", "三菌组", "六菌组", "符号"))
        print("-" * 50)
        agree = total = 0
        for (focal, combo), c_t in sorted(t_coef.items()):
            if len(combo) != 2:
                continue
            if focal not in labels or not set(combo) <= set(labels):
                continue
            c_h = h_coef.get((focal, combo))
            if c_h is None:
                continue
            total += 1
            same = (c_t > 0) == (c_h > 0)
            agree += same
            print("%-16s %+10.4f %+10.4f %8s"
                  % ("+".join(combo) + "→" + focal, c_t, c_h, "同" if same else "反"))
        if total:
            print("\n符号一致：%d / %d = %.0f%%" % (agree, total, 100.0 * agree / total))
        print()


if __name__ == "__main__":
    main()
