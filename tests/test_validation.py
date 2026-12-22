# -*- coding: utf-8 -*-
"""数学正确性验证套件：独立稠密参考、公理/不变量与随机图测试。

可直接运行，也可被 pytest 收集：

    python tests/test_validation.py
"""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dense_reference import dense_complex, dense_relative_betti, dense_skeleton_rank_invariant

from hoi_toolkit import (
    ComputationLimitError,
    FlatDigraph,
    HigherOrderDigraph,
    PrimitivePathComplex,
    barcode_rank_invariant,
    example_3_5,
    example_6_2_pair,
    example_6_9_excision,
    example_7_2,
    format_barcode,
    hyperedges_to_higher_order_digraph,
    induced_chain_map,
    induced_homology_map,
    mayer_vietoris_conditions,
    one_step_homotopy_witness,
    primitive_homology,
    relative_homology,
    skeleton_persistence,
    skeleton_rank_invariant,
)
from hoi_toolkit.higher_order import is_strict_homomorphism, is_subobject, strict_homomorphism_from_vertices
from hoi_toolkit.primitive_glmy import boundary_chain
from hoi_toolkit.sparse_field import SparseEchelon, clean_vector


def _random_flat(rng, n_max=5):
    n = rng.randint(3, n_max)
    p_edge = rng.choice([0.2, 0.3, 0.4, 0.5])
    edges = [(a, b) for a in range(n) for b in range(n) if a != b and rng.random() < p_edge]
    return FlatDigraph(list(range(n)), edges)


def _random_hoi(rng, n_max=4):
    n = rng.randint(3, n_max)
    verts = list(range(n))
    e1 = [(a, b) for a in verts for b in verts if a != b and rng.random() < 0.35]
    if not e1:
        e1 = [(0, 1)]
    inters = list(e1)
    for _ in range(rng.randint(0, 3)):
        edge = rng.choice(e1)
        v = rng.choice(verts)
        cand = (v, edge) if rng.random() < 0.5 else (edge, v)
        if cand[0] != cand[1]:
            inters.append(cand)
    return HigherOrderDigraph(vertices=verts, interactions=inters)


def _verify_generators(cx: PrimitivePathComplex):
    p = cx.prime
    betti = cx.betti()
    for n in range(cx.max_degree + 1):
        gens = cx.generators(n)
        assert len(gens) == betti[n], (n, len(gens), betti)
        echelon = SparseEchelon(p)
        for vec in cx.boundary_image_basis(n):
            echelon.add(vec)
        base_rank = echelon.rank
        idx = cx.path_index[n]
        for chain in gens:
            assert boundary_chain(chain, p) == {}, ("generator not a cycle", n, chain)
            vec = {}
            for path, coef in chain.items():
                j = idx[path]
                nv = (vec.get(j, 0) + int(coef)) % p
                if nv:
                    vec[j] = nv
                else:
                    vec.pop(j, None)
            assert echelon.add(vec), ("generator classes not independent", n)
        assert echelon.rank - base_rank == betti[n]


# ---------------------------------------------------------------- 1. 独立稠密参考


def test_random_sparse_vs_dense_reference():
    rng = random.Random(20261222)
    tested = 0
    for _ in range(70):
        F = _random_flat(rng, n_max=5)
        deg = rng.choice([1, 2, 2, 3])
        p = rng.choice([2, 3, 5, 1000003])
        ref = dense_complex(F, deg, p)
        cx = PrimitivePathComplex(F, max_degree=deg, prime=p, max_paths=50000)
        assert cx.check_boundary_squared()
        assert {n: cx.dim_omega(n) for n in range(deg + 1)} == ref["omega_dims"]
        assert cx.betti() == ref["betti"]
        for n in range(1, deg + 2):
            if n <= deg:
                assert cx.rank_D(n) == ref["ranks"].get(n, 0)
        _verify_generators(cx)
        tested += 1
    assert tested == 70


def test_random_relative_vs_dense_quotient():
    rng = random.Random(7727)
    tested = 0
    for _ in range(30):
        G = _random_hoi(rng, n_max=4)
        sub = [t for t in G.interactions if rng.random() < 0.65]
        G0 = HigherOrderDigraph(vertices=G.vertices, interactions=sub)
        if not is_subobject(G0, G):
            continue
        p = rng.choice([2, 3, 5, 1000003])
        big = dense_complex(G.flatten(), 2, p)
        small = dense_complex(G0.flatten(), 2, p)
        expected = dense_relative_betti(big, small, 2, p)
        got = relative_homology(G, G0, max_degree=2, prime=p).betti
        assert got == expected, (got, expected)
        tested += 1
    assert tested >= 15


def test_known_paper_values():
    G = example_3_5()
    assert primitive_homology(G, max_degree=2).betti == {0: 1, 1: 1, 2: 0}
    G, G0 = example_6_2_pair()
    assert relative_homology(G, G0, max_degree=2).betti == {0: 0, 1: 1, 2: 0}
    _, G1, G2, W = example_6_9_excision()
    assert relative_homology(example_6_9_excision()[0], G2, max_degree=2).betti == {0: 0, 1: 1, 2: 0}
    assert relative_homology(G1, W, max_degree=2).betti == {0: 0, 1: 1, 2: 0}
    H = example_7_2()
    assert _bars_to_dict(skeleton_persistence(H, degree=0)) == {(0, None): 1, (0, 1): 3, (1, 2): 2}
    assert _bars_to_dict(skeleton_persistence(H, degree=1)) == {(1, None): 1, (2, None): 2}
    assert format_barcode(skeleton_persistence(H, degree=1)) == "{ [1,∞], [2,∞]x2 }"


def _bars_to_dict(bars):
    out = {}
    for bar in bars:
        key = (bar["birth"], bar["death"])
        out[key] = out.get(key, 0) + bar["multiplicity"]
    return out


# ---------------------------------------------------------------- 2. 代数不变量


def test_euler_poincare_truncated_identity():
    rng = random.Random(31415)
    for _ in range(25):
        F = _random_flat(rng, n_max=5)
        deg = rng.choice([1, 2, 3])
        p = rng.choice([2, 3, 5])
        cx = PrimitivePathComplex(F, max_degree=deg, prime=p, max_paths=50000)
        betti = cx.betti()
        lhs = sum(((-1) ** n) * betti[n] for n in range(deg + 1))
        rhs = sum(((-1) ** n) * cx.dim_omega(n) for n in range(deg + 1)) - ((-1) ** deg) * cx.rank_D(deg + 1)
        assert lhs == rhs


def test_boundary_map_incidence_and_generator_validity():
    rng = random.Random(2718)
    for _ in range(20):
        G = _random_hoi(rng, n_max=4)
        deg = rng.choice([1, 2, 2])
        p = rng.choice([2, 3, 1000003])
        cx = PrimitivePathComplex(G, max_degree=deg, prime=p, max_paths=50000)
        assert cx.check_boundary_squared()
        _verify_generators(cx)
        # dim Ω_n - rank ∂_n = dim Z_n
        for n in range(deg + 1):
            assert cx.dim_omega(n) - cx.rank_D(n) == len(cx.cycle_basis(n))


def test_h0_equals_weak_components_and_zero_path_boundary():
    rng = random.Random(404)
    for _ in range(20):
        F = _random_flat(rng, n_max=6)
        parent = {v: v for v in F.vertices}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in F.edges:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
        components = len({find(v) for v in F.vertices})
        assert primitive_homology(F, max_degree=0).betti[0] == components
    # 0-路径边界为 0（不是空路径）
    assert boundary_chain({("a",): 1}, 7) == {}


def test_empty_graph_and_edgeless_graph():
    empty = HigherOrderDigraph(vertices=[], interactions=[])
    res = primitive_homology(empty, max_degree=2)
    assert res.betti == {0: 0, 1: 0, 2: 0}
    pts = HigherOrderDigraph(vertices=["a", "b", "c"], interactions=[])
    res2 = primitive_homology(pts, max_degree=2)
    assert res2.betti == {0: 3, 1: 0, 2: 0}
    assert skeleton_persistence(pts, degree=0) == [
        {"degree": 0, "birth": 0, "death": None, "multiplicity": 3}
    ]


def test_validation_robustness():
    F = FlatDigraph([0, 1], [(0, 1), (0, 1)])
    assert len(F.edges) == 1  # 重复边去重
    try:
        FlatDigraph([0, 0], [])
        raise AssertionError("duplicate vertices should fail")
    except ValueError:
        pass
    try:
        PrimitivePathComplex(F, prime=4)
        raise AssertionError("composite prime should fail")
    except ValueError:
        pass
    try:
        PrimitivePathComplex(F, max_degree=-1)
        raise AssertionError("negative max_degree should fail")
    except ValueError:
        pass
    try:
        PrimitivePathComplex(F, max_paths=0)
        raise AssertionError("non-positive max_paths should fail")
    except ValueError:
        pass
    G = example_3_5()
    try:
        PrimitivePathComplex(G, max_degree=2, max_paths=2)
        raise AssertionError("budget should raise")
    except ComputationLimitError:
        pass


# ---------------------------------------------------------------- 3. 诱导映射 / H-同伦


def _dense_mul(A, B, p):
    if not A or not B:
        return []
    # A: r×k, B: k×c
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col)) % p for col in Bt] for row in A]


def test_induced_chain_map_commutes_with_boundary():
    rng = random.Random(555)
    for _ in range(15):
        G = _random_hoi(rng, n_max=4)
        # 在 H 中加入与 G 不相连的额外顶点与新顶点间边，构造严格嵌入
        extra_v = 100 + rng.randint(0, 2)
        interactions = list(G.interactions)
        extra_verts = list(G.vertices)
        if extra_v not in extra_verts:
            extra_verts.append(extra_v)
        # 加入纯新顶点之间的交互（不引入已有顶点到新顶点的路径，避免破坏嵌入）
        if rng.random() < 0.7:
            interactions.append(("extra_a", "extra_b"))
            extra_verts += ["extra_a", "extra_b"]
        H = HigherOrderDigraph(vertices=extra_verts, interactions=interactions)
        f = strict_homomorphism_from_vertices(G, H, {v: v for v in G.vertices})
        assert is_strict_homomorphism(G, H, f)
        p = rng.choice([2, 3, 5, 1000003])
        deg = rng.choice([1, 2])
        M = induced_chain_map(G, H, f, max_degree=deg, prime=p)
        cg = PrimitivePathComplex(G, max_degree=deg, prime=p)
        ch = PrimitivePathComplex(H, max_degree=deg, prime=p)
        assert ch.D is not None and cg.D is not None
        for n in range(1, deg + 1):
            # ∂_n^H ∘ M_n = M_{n-1} ∘ ∂_n^G
            lhs = _dense_mul(ch.D[n], M[n], p)
            rhs = _dense_mul(M[n - 1], cg.D[n], p)
            # 补齐形状（零维空矩阵）
            rows = max(len(lhs), len(rhs))
            cols_l = len(lhs[0]) if lhs else (len(rhs[0]) if rhs else 0)
            lhs = lhs or [[0] * cols_l for _ in range(rows)]
            rhs = rhs or [[0] * cols_l for _ in range(rows)]
            assert lhs == rhs, (n, lhs, rhs)


def test_homotopy_invariance_nontrivial_edgeless():
    G = HigherOrderDigraph(vertices=["x", "y"], interactions=[])
    H = HigherOrderDigraph(vertices=[0, 1, 2], interactions=[(0, 1), (1, 2)])
    f = {"x": 0, "y": 0}
    g = {"x": 1, "y": 1}
    assert one_step_homotopy_witness(G, H, f, g) is not None
    for degree in (0, 1):
        mf = induced_homology_map(G, H, f, degree=degree, prime=1000003)
        mg = induced_homology_map(G, H, g, degree=degree, prime=1000003)
        assert mf.matrix == mg.matrix
    # β0(G)=2, β0(H)=1，映射像秩为 1
    mf0 = induced_homology_map(G, H, f, degree=0)
    assert mf0.domain_betti == 2 and mf0.codomain_betti == 1
    assert mf0.matrix == [[1, 1]]


def test_homotopy_invariance_box_product():
    """ι0, ι1: G → G⊠I1 是单步 H-同伦等价的，诱导同调映射应逐次相等。"""
    from hoi_toolkit import BoxVertex, box_product
    G = example_3_5()
    H = box_product(G, 1, orientation="forward")
    f = strict_homomorphism_from_vertices(G, H, {v: BoxVertex(v, 0) for v in G.vertices})
    g = strict_homomorphism_from_vertices(G, H, {v: BoxVertex(v, 1) for v in G.vertices})
    assert one_step_homotopy_witness(G, H, f, g) is not None
    for degree in (0, 1, 2):
        mf = induced_homology_map(G, H, f, degree=degree)
        mg = induced_homology_map(G, H, g, degree=degree)
        assert mf.matrix == mg.matrix
        assert mf.domain_betti == mg.domain_betti and mf.codomain_betti == mg.codomain_betti


def test_identity_induced_map_is_identity():
    G = example_3_5()
    id_map = {t: t for t in G.terms}
    p = 5
    M = induced_chain_map(G, G, id_map, max_degree=2, prime=p)
    for n in range(3):
        dim = len(M[n])
        assert all(M[n][i][j] == (1 if i == j else 0) for i in range(dim) for j in range(dim))
    hm = induced_homology_map(G, G, id_map, degree=1, prime=p)
    assert hm.matrix == [[1]]


# ---------------------------------------------------------------- 4. Mayer–Vietoris


def test_mayer_vietoris_conditions_and_exactness_dimensions():
    G1 = HigherOrderDigraph(vertices=["a", "b"], interactions=[("a", "b")])
    G2 = HigherOrderDigraph(vertices=["c", "d"], interactions=[("c", "d")])
    mv = mayer_vietoris_conditions(G1, G2, max_degree=2)
    assert mv["holds"] and mv["path_containment"] and mv["surjective"]
    assert not mv["intersection"].terms
    G = mv["union"]
    p = 7
    cg = PrimitivePathComplex(G, max_degree=2, prime=p)
    c1 = PrimitivePathComplex(G1, max_degree=2, prime=p)
    c2 = PrimitivePathComplex(G2, max_degree=2, prime=p)
    c0 = PrimitivePathComplex(mv["intersection"], max_degree=2, prime=p)
    for n in range(3):
        assert cg.dim_omega(n) == c1.dim_omega(n) + c2.dim_omega(n) - c0.dim_omega(n)

    # 论文例 6.9 满足条件
    _, g1, g2, w = example_6_9_excision()
    mv2 = mayer_vietoris_conditions(g1, g2, max_degree=2)
    assert mv2["holds"]
    assert mv2["intersection"].terms == w.terms

    # 反例：路径跨两个子图，路径包含条件失败
    A = HigherOrderDigraph(vertices=[0, 1], interactions=[(0, 1)])
    B = HigherOrderDigraph(vertices=[1, 2], interactions=[(1, 2)])
    bad = mayer_vietoris_conditions(A, B, max_degree=2)
    assert not bad["holds"]
    assert not bad["path_containment"]


# ---------------------------------------------------------------- 5. 持续同调


def test_persistence_rank_vs_dense_reference():
    """独立稠密实现按定义计算骨架过滤秩不变量 R(i,j)，与稀疏实现逐项对照。"""
    rng = random.Random(606)
    tested = 0
    for _ in range(18):
        G = _random_hoi(rng, n_max=3)
        p = rng.choice([2, 3, 5, 1000003])
        for degree in (0, 1):
            expected = dense_skeleton_rank_invariant(G, degree, p)
            got = skeleton_rank_invariant(G, degree=degree, prime=p, max_paths=50000)
            assert got == expected, (degree, p, got, expected)
            tested += 1
    assert tested == 36


def test_induced_map_functoriality_with_extra_components():
    """严格包含 f:G→H 与收缩 g:H→G 满足 (g∘f)_* = Id。"""
    rng = random.Random(707)
    for _ in range(10):
        G = _random_hoi(rng, n_max=3)
        if not G.vertices:
            continue
        extra = ["x", "y"]
        H = HigherOrderDigraph(
            vertices=list(G.vertices) + extra,
            interactions=list(G.interactions) + [("x", "y")],
        )
        f = strict_homomorphism_from_vertices(G, H, {v: v for v in G.vertices})
        # g 在 G 上恒等，把额外点/边压到 G 内（严格同态要求交互像仍是交互）
        g_vertices = {v: v for v in G.vertices}
        g_vertices.update({"x": G.vertices[0], "y": G.vertices[1] if len(G.vertices) > 1 else G.vertices[0]})
        try:
            # 额外边 x→y 的像若退化则 H 不能严格映回 G；此时跳过该随机图
            g = strict_homomorphism_from_vertices(H, G, g_vertices)
        except ValueError:
            continue
        assert is_strict_homomorphism(H, G, g)
        p = rng.choice([2, 3, 5, 1000003])
        for degree in (0, 1):
            fmap = induced_homology_map(G, H, f, degree=degree, prime=p)
            gmap = induced_homology_map(H, G, g, degree=degree, prime=p)
            assert fmap.codomain_betti == gmap.domain_betti
            assert gmap.codomain_betti == fmap.domain_betti
            # 合成 g_* ∘ f_* = I_{H_degree(G)}
            beta_g = fmap.domain_betti
            for i in range(beta_g):
                for j in range(beta_g):
                    s = sum(gmap.matrix[i][k] * fmap.matrix[k][j] for k in range(beta_g)) % p
                    assert s == (1 if i == j else 0), (degree, p, gmap.matrix, fmap.matrix)


def test_persistence_rank_invariant_consistency():
    rng = random.Random(8088)
    for _ in range(25):
        G = _random_hoi(rng, n_max=4)
        p = rng.choice([2, 3, 5, 1000003])
        nlev = G.order + 1
        for degree in (0, 1):
            if degree > G.order + 1:
                continue
            R = skeleton_rank_invariant(G, degree=degree, prime=p, max_paths=50000)
            bars = skeleton_persistence(G, degree=degree, prime=p, max_paths=50000)
            assert barcode_rank_invariant(bars, nlev) == R
            assert R[(nlev - 1, nlev - 1)] == primitive_homology(
                G, max_degree=degree, prime=p, max_paths=50000
            ).betti[degree]
            # 条形码 alive 到最后的乘数 = 最终 Betti
            inf = sum(b["multiplicity"] for b in bars if b["death"] is None)
            assert inf == R[(nlev - 1, nlev - 1)]
            # 区间合法性
            for b in bars:
                assert 0 <= b["birth"] < nlev
                if b["death"] is not None:
                    assert b["birth"] < b["death"] <= nlev


# ---------------------------------------------------------------- 6. 内部一致性


def test_dense_interface_compatibility():
    G = example_3_5()
    cx = PrimitivePathComplex(G, max_degree=2)
    D = cx.D
    for n in (1, 2, 3):
        M = D[n]
        assert len(M) == cx.dim_omega(n - 1)
        if M:
            assert all(len(row) == cx.dim_omega(n) for row in M)
    assert D.get(99, "missing") == "missing"
    assert 1 in D and 99 not in D


def test_hyperedge_encoding_general_and_json_roundtrip():
    edges = [
        {"tail": ["D", "B", "A"], "head": "H", "sign": 1, "weight": 1.0},
        {"tail": ["C"], "head": "A", "sign": -1, "weight": 1.0},
    ]
    G = hyperedges_to_higher_order_digraph(["A", "B", "C", "D", "H"], edges)
    # 3 个伙伴按字符串序 A,B,D 左结合：(((A,B),D),H)，阶 3
    assert ((("A", "B"), "D"), "H") in G.terms
    assert G.order == 3
    # JSON 往返
    import json
    data = json.loads(json.dumps(G.to_dict(), ensure_ascii=False))
    G2 = HigherOrderDigraph.from_dict(data)
    assert G2.terms == G.terms
    assert G2.flatten().edges == G.flatten().edges
    # 不同括号约定确实给出不同的 HOI 图（说明编码敏感性的存在）
    G_right = hyperedges_to_higher_order_digraph(
        ["A", "B", "C", "D", "H"], edges, bracketing="right")
    assert G_right.terms != G.terms


def test_induced_map_nontrivial_rank():
    G = HigherOrderDigraph(vertices=[0, 1, 2], interactions=[(0, 1), (1, 2), (2, 0)])
    H = HigherOrderDigraph(
        vertices=list(range(6)),
        interactions=[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)],
    )
    f = strict_homomorphism_from_vertices(G, H, {0: 0, 1: 1, 2: 2})
    hm = induced_homology_map(G, H, f, degree=1)
    assert hm.domain_betti == 1 and hm.codomain_betti == 2
    # 映射像秩为 1
    assert hm.matrix in ([[1], [0]], [[0], [1]])


def test_rational_coefficient_mode():
    """Q 系数域与素域结果对照，并覆盖相对同调、持续同调、诱导映射与 JSON 序列化。"""
    import json
    G = example_3_5()
    rq = primitive_homology(G, max_degree=2, field="Q", with_generators=True)
    rp = primitive_homology(G, max_degree=2, prime=1000003)
    assert rq.field == "Q" and rq.prime is None
    assert rq.betti == rp.betti == {0: 1, 1: 1, 2: 0}
    assert len(rq.generators[1]) == 1
    encoded = json.loads(json.dumps(rq.to_dict(), ensure_ascii=False))
    assert encoded["field"] == "Q" and encoded["prime"] is None
    # 相对、持续、诱导映射在 Q 上与素域一致
    G0 = example_6_2_pair()[1]
    assert relative_homology(G, G0, max_degree=2, field="Q").betti == {
        0: 0, 1: 1, 2: 0
    }
    H = example_7_2()
    assert _bars_to_dict(skeleton_persistence(H, degree=0, field="Q")) == {
        (0, None): 1, (0, 1): 3, (1, 2): 2
    }
    assert skeleton_rank_invariant(H, degree=1, field="Q") == skeleton_rank_invariant(H, degree=1)
    A = HigherOrderDigraph(vertices=["a", "b"], interactions=[("a", "b")])
    B = HigherOrderDigraph(vertices=["c", "d"], interactions=[("c", "d")])
    assert mayer_vietoris_conditions(A, B, max_degree=2, field="Q")["holds"]
    id_map = {t: t for t in G.terms}
    Mq = induced_chain_map(G, G, id_map, max_degree=2, field="Q")
    for n in range(3):
        dim = len(Mq[n])
        assert all(Mq[n][i][j] == (1 if i == j else 0) for i in range(dim) for j in range(dim))
    hmq = induced_homology_map(G, G, id_map, degree=1, field="Q")
    assert hmq.matrix == [[1]] and hmq.field == "Q"
    # field='Q' 与非默认 prime 同用应被拒绝
    try:
        PrimitivePathComplex(G, prime=5, field="Q")
        raise AssertionError("Q mode with explicit prime should fail")
    except ValueError:
        pass
    # 随机小图：Q 与默认大素数域在无挠元情形应一致
    rng = random.Random(909)
    for _ in range(15):
        F = _random_flat(rng, n_max=4)
        deg = rng.choice([1, 2])
        bq = primitive_homology(F, max_degree=deg, field="Q").betti
        bp = primitive_homology(F, max_degree=deg, prime=1000003).betti
        assert bq == bp


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("  PASS ", fn.__name__)
    print("\nall validation tests passed (%d tests)" % len(fns))
