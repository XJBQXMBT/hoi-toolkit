# -*- coding: utf-8 -*-
"""
六菌数据的线性筛选（不是论文的 miODE，只用于快速建超图）。

思路：
  dy_j/dt ≈ b0 + b_j*y_j + Σ_k b_jk*y_j*y_k + Σ_{k<l} b_jkl*y_j*y_k*y_l
  用岭回归估系数；y_j*y_k 的系数 -> 边 k→j；y_j*y_k*y_l 的系数 -> 超边 {k,l}→j。
"""
import csv, io, math, os
from .network import Edge

PATH = os.environ.get(
    "HOI_SIX_DATA",
    "临时任务专用/hoi_repo/extracted/sci/sci_data/123456.csv")

# 六菌数据的时间轴是 0..10 天，共 11 个点——不是三菌的 0.5-36 小时
SIX_TIMES = list(range(11))

def load_six(path=PATH, prep="paper"):
    """读六菌数据。

    prep="paper" 复刻作者 Data processing.R 的三步：
        自然对数 → 每行减自己的首点 → 整体平移到非负
    prep="log10" 保留旧的 log10（仅用于对照）。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            "找不到六菌示例数据：%s\n可用环境变量 HOI_SIX_DATA 指定路径，"
            "或直接用 hoi_toolkit.Dataset.from_csv() 载入你自己的数据。" % path)
    rows = list(csv.reader(io.StringIO(open(path, encoding="utf-8-sig").read())))
    labels = [r[0] for r in rows[1:]]
    raw = [[float(v) for v in r[1:12]] for r in rows[1:]]
    if prep == "paper":
        logs = [[math.log(v + 1) for v in row] for row in raw]
        base = [[x - row[0] for x in row] for row in logs]
        mn = min(min(r) for r in base)
        return labels, [[x - mn for x in r] for r in base]
    return labels, [[math.log10(v + 1) for v in row] for row in raw]

def _solve(A, b):
    """高斯消元（带部分主元）。"""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            continue
        for r in range(n):
            if r != col and abs(M[r][col]) > 1e-15:
                f = M[r][col] / M[col][col]
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]

def ridge(X, y, lam=1.0):
    n = len(X[0])
    XtX = [[sum(X[r][i] * X[r][j] for r in range(len(X))) + (lam if i == j else 0.0)
            for j in range(n)] for i in range(n)]
    Xty = [sum(X[r][i] * y[r] for r in range(len(X))) for i in range(n)]
    return _solve(XtX, Xty)

def screen(labels, mat, lam=1.0):
    """返回每个焦点物种的系数 dict。"""
    n = len(labels)
    out = {}
    for j in range(n):
        others = [k for k in range(n) if k != j]
        pairs = [(a, b) for i, a in enumerate(others) for b in others[i + 1:]]
        X, y = [], []
        for t in range(10):
            row = [1.0, mat[j][t]]
            row += [mat[j][t] * mat[k][t] for k in others]
            row += [mat[j][t] * mat[a][t] * mat[b][t] for a, b in pairs]
            X.append(row)
            y.append(mat[j][t + 1] - mat[j][t])
        beta = ridge(X, y, lam)
        out[labels[j]] = {
            "self": beta[1],
            "edges": {labels[k]: beta[2 + i] for i, k in enumerate(others)},
            "triples": {tuple(sorted([labels[a], labels[b]])): beta[2 + len(others) + i]
                        for i, (a, b) in enumerate(pairs)},
        }
    return out

def build(coefs, rel_threshold=0.25):
    """把系数转成超边：保留 |coef| >= rel_threshold * max|coef| 的项。"""
    allv = []
    for j, d in coefs.items():
        allv += [abs(v) for v in d["edges"].values()]
        allv += [abs(v) for v in d["triples"].values()]
    cut = rel_threshold * (max(allv) if allv else 1.0)
    edges = []
    for j, d in coefs.items():
        for k, v in d["edges"].items():
            if abs(v) >= cut and abs(v) > 1e-9:
                edges.append(Edge(tail=(k,), head=j, order=2, weight=abs(v),
                                  sign=1 if v > 0 else -1, qmin=v, qmax=v))
        for kl, v in d["triples"].items():
            if abs(v) >= cut and abs(v) > 1e-9:
                edges.append(Edge(tail=kl, head=j, order=3, weight=abs(v),
                                  sign=1 if v > 0 else -1, qmin=v, qmax=v))
    return edges, cut

def summary(coefs, topn=8):
    rows = []
    for j, d in coefs.items():
        for k, v in d["edges"].items():
            rows.append((abs(v), "边 %s→%s" % (k, j), v))
        for kl, v in d["triples"].items():
            rows.append((abs(v), "超边 %s→%s" % ("+".join(kl), j), v))
    rows.sort(reverse=True)
    return rows[:topn]
