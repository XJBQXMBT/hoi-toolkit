# -*- coding: utf-8 -*-
"""稀疏有限域线性代数的随机化正确性测试（可直接运行 / pytest 收集）。"""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hoi_toolkit.sparse_field import (
    CoordinateSolver,
    SparseEchelon,
    clean_vector,
    is_prime,
    kernel_of_columns,
    sparse_add_scaled,
    sparse_rank,
    validate_prime,
)


def _dense_rref(rows, ncols, p):
    mat = [[int(x) % p for x in row] + [0] * (ncols - len(row)) for row in rows]
    mat = [r for r in mat if any(r)]
    m = len(mat)
    if not m:
        return []
    r = 0
    for col in range(ncols):
        piv = next((i for i in range(r, m) if mat[i][col] % p), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = pow(mat[r][col], p - 2, p)
        mat[r] = [(x * inv) % p for x in mat[r]]
        for i in range(m):
            if i != r and mat[i][col] % p:
                f = mat[i][col]
                mat[i] = [(a - f * b) % p for a, b in zip(mat[i], mat[r])]
        r += 1
        if r == m:
            break
    return mat[:r]


def test_prime_validation():
    for p in (2, 3, 5, 97, 1000003, 2**31 - 1):
        assert is_prime(p) and validate_prime(p) == p
    for p in (0, 1, 4, 9, 15, 561, 1729, 1000001, 4294967295):
        assert not is_prime(p), p
        try:
            validate_prime(p)
            raise AssertionError("composite %d should fail" % p)
        except ValueError:
            pass
    for bad in (True, 3.0, "5", None):
        try:
            validate_prime(bad)
            raise AssertionError("non-integer prime should fail: %r" % (bad,))
        except ValueError:
            pass


def test_sparse_helpers():
    p = 7
    v = clean_vector({0: 8, 1: 0, 2: -1, 3: 14}, p)
    assert v == {0: 1, 2: 6}
    target = {0: 1, 4: 2}
    sparse_add_scaled(target, {0: 3, 1: 4}, 2, p)
    assert target == {1: 1, 4: 2}


def test_random_rank_kernel_and_solver():
    rng = random.Random(20261222)
    for p in (2, 3, 5, 1000003):
        for _ in range(120):
            rows = rng.randint(1, 6)
            cols = rng.randint(1, 8)
            dense_cols = [
                [rng.randrange(p) if rng.random() < 0.35 else 0 for _ in range(rows)]
                for _ in range(cols)
            ]
            columns = [{i: v for i, v in enumerate(col) if v % p} for col in dense_cols]
            # 稠密转置的秩
            dense_rows = [[dense_cols[j][i] for j in range(cols)] for i in range(rows)]
            expected_rank = len(_dense_rref(dense_rows, cols, p))
            assert sparse_rank(columns, p) == expected_rank
            echelon = SparseEchelon(p)
            for col in columns:
                echelon.add(col)
            assert echelon.rank == expected_rank

            relations = kernel_of_columns(columns, p)
            assert len(relations) == cols - expected_rank
            for rel in relations:
                acc = [0] * rows
                for j, coef in rel.items():
                    for i, val in enumerate(dense_cols[j]):
                        acc[i] = (acc[i] + coef * val) % p
                assert all(x == 0 for x in acc)
                assert rel  # 非零关系

            # 独立子集上构造坐标求解器并验证可逆
            basis = []
            check = SparseEchelon(p)
            for col in columns:
                if check.add(col):
                    basis.append(col)
            solver = CoordinateSolver(basis, p)
            for j, col in enumerate(basis):
                coords = solver.solve(col)
                assert {k: v for k, v in coords.items() if v} == {j: 1}
            # 不在张成空间中的向量应被拒绝
            outside = {rows + 1: 1}
            assert not solver.contains(outside)
            try:
                solver.solve(outside)
                raise AssertionError("out-of-span vector should fail")
            except ValueError:
                pass


def test_coordinate_solver_rejects_dependent_basis():
    p = 5
    try:
        CoordinateSolver([{0: 1, 1: 1}, {0: 2, 1: 2}], p)
        raise AssertionError("dependent basis should fail")
    except ValueError:
        pass
    solver = CoordinateSolver([{0: 1, 2: 1}, {2: 1}], p)
    # b0 - b1 = e0
    coords = solver.solve({0: 1})
    assert coords == {0: 1, 1: p - 1}


def test_solve_known_system():
    p = 7
    basis = [{0: 1, 1: 2}, {1: 1, 2: 3}, {0: 2, 2: 1}]
    solver = CoordinateSolver(basis, p)
    target = {0: 3, 1: 2, 2: 4}
    coords = solver.solve(target)
    acc = [0, 0, 0]
    for j, c in coords.items():
        for k, v in basis[j].items():
            acc[k] = (acc[k] + c * v) % p
    assert acc == [3, 2, 4]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("  PASS ", name)
    print("all sparse_field tests passed")
