"""回归测试：原始路径复形 Π 与标准正则 GLMY 路径复形 Ω 的口径差异及正确性。

背景：hoi_toolkit 0.7.0 默认实现的是原始路径复形 Π（保留返回路径的对角禁止面
(a,a)），而标准 GLMY 正则路径复形 Ω 在商空间中将含相邻重复顶点的面置零。
本测试锁定两种口径的互反边反例，以及 regular=True 模式下 ∂²=0 与组合判据。
"""

from itertools import permutations

from hoi_toolkit import (
    HigherOrderDigraph,
    PrimitivePathComplex,
    regular_homology,
    regular_relative_homology,
    relative_homology,
)


def _graph(vertices, edges):
    return HigherOrderDigraph(
        vertices=list(vertices), interactions=sorted(edges), auto_close=True
    )


def _predict_beta1_rel(edges, candidate, regular):
    """单边插入相对 β₁ 的组合判据（0 = 被某个允许 2-链消去，1 = 保留）。"""
    F = set(edges) | {candidate}
    hit = False
    for a in F and set(v for e in F for v in e):
        for c in set(v for e in F for v in e):
            M = [b for b in set(v for e in F for v in e) if (a, b) in F and (b, c) in F]
            if (a, c) in F or (regular and a == c):
                hit |= any(candidate in [(a, b), (b, c), (a, c)] for b in M)
            elif len(M) > 1:
                hit |= any(candidate in [(a, b), (b, c)] for b in M)
    return int(not hit)


def test_reciprocal_pair_convention_mismatch():
    """G0={b->a}, e=a->b：正则 Ω 给 0，原始 Π 给 1（库输出与两判据一致）。"""
    G0 = _graph(["a", "b"], [("b", "a")])
    G1 = _graph(["a", "b"], [("b", "a"), ("a", "b")])
    for p in (2, 1000003):
        assert relative_homology(G1, G0, max_degree=2, prime=p).betti[1] == 1
        assert regular_relative_homology(G1, G0, max_degree=2, prime=p).betti[1] == 0


def test_regular_boundary_squared_and_criterion():
    """正则模式下 ∂²=0 且全部小规模图的相对 β₁ 与正则组合判据一致。"""
    for p in (2, 1000003):
        for n in (2, 3):
            edges = sorted(set(permutations(range(n), 2)) - {(0, 1)})
            for mask in range(1 << len(edges)):
                E = {x for j, x in enumerate(edges) if mask >> j & 1}
                G0 = _graph(range(n), E)
                G1 = _graph(range(n), E | {(0, 1)})
                cx = PrimitivePathComplex(G1, max_degree=2, prime=p, regular=True)
                assert cx.check_boundary_squared()
                got = regular_relative_homology(G1, G0, max_degree=2, prime=p).betti[1]
                assert got == _predict_beta1_rel(E, (0, 1), regular=True)


def test_primitive_backend_unchanged():
    """默认（原始 Π）口径向后兼容，与原始判据一致。"""
    for n in (2, 3):
        edges = sorted(set(permutations(range(n), 2)) - {(0, 1)})
        for mask in range(1 << len(edges)):
            E = {x for j, x in enumerate(edges) if mask >> j & 1}
            G0 = _graph(range(n), E)
            G1 = _graph(range(n), E | {(0, 1)})
            got = relative_homology(G1, G0, max_degree=2, prime=1000003).betti[1]
            assert got == _predict_beta1_rel(E, (0, 1), regular=False)


def test_regular_homology_convenience():
    """regular_homology 便捷入口与显式 regular=True 一致。"""
    G = _graph(["a", "b"], [("b", "a"), ("a", "b")])
    assert regular_homology(G, max_degree=2, prime=1000003).betti == \
        PrimitivePathComplex(G, max_degree=2, prime=1000003, regular=True).betti()
