# -*- coding: utf-8 -*-
"""最小线性代数：解方程、岭回归、模素数求秩与零空间。

零依赖，只用标准库。矩阵用 list[list[float]] 表示。
"""
from __future__ import annotations

PRIME = 1000000007


def solve(A, b, eps=1e-12):
    """高斯消元解 A x = b（带部分主元）。奇异时该行取 0。"""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < eps:
            continue
        for r in range(n):
            if r != col and abs(M[r][col]) > 1e-15:
                f = M[r][col] / M[col][col]
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > eps else 0.0 for i in range(n)]


def ridge(X, y, lam=1.0):
    """岭回归：解 (XᵀX + λI) c = Xᵀy。"""
    if not X:
        return []
    p = len(X[0])
    XtX = [[sum(X[r][i] * X[r][j] for r in range(len(X))) + (lam if i == j else 0.0)
            for j in range(p)] for i in range(p)]
    Xty = [sum(X[r][i] * y[r] for r in range(len(X))) for i in range(p)]
    return solve(XtX, Xty)


def rank(rows, ncols, prime=PRIME):
    """模素数求秩。rows 为等长整型列表。"""
    rows = [list(r) for r in rows if any(r)]
    if not rows:
        return 0
    r = 0
    for col in range(ncols):
        piv = None
        for i in range(r, len(rows)):
            if rows[i][col] % prime:
                piv = i
                break
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv = pow(rows[r][col], prime - 2, prime)
        rows[r] = [(x * inv) % prime for x in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][col] % prime:
                f = rows[i][col]
                rows[i] = [(a - f * b) % prime for a, b in zip(rows[i], rows[r])]
        r += 1
        if r == len(rows):
            break
    return r


def nullspace(rows, ncols, prime=PRIME):
    """模素数求零空间的一组基。"""
    mat = [list(r) for r in rows]
    pivots, r = [], 0
    for col in range(ncols):
        piv = None
        for i in range(r, len(mat)):
            if mat[i][col] % prime:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = pow(mat[r][col], prime - 2, prime)
        mat[r] = [(x * inv) % prime for x in mat[r]]
        for i in range(len(mat)):
            if i != r and mat[i][col] % prime:
                f = mat[i][col]
                mat[i] = [(a - f * b) % prime for a, b in zip(mat[i], mat[r])]
        pivots.append(col)
        r += 1
        if r == len(mat):
            break

    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for f in free:
        vec = [0] * ncols
        vec[f] = 1
        for i, pc in enumerate(pivots):
            vec[pc] = (-mat[i][f]) % prime
        basis.append(vec)
    return basis
