# -*- coding: utf-8 -*-
"""高阶交互有向图与原始 GLMY 同调测试（可直接运行，也可 pytest 收集）。

    python tests/test_higher_order.py
"""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hoi_toolkit.higher_order import (
    HigherOrderDigraph,
    FlatDigraph,
    interaction_order,
    is_digraph_map,
    is_induced_subobject,
    is_strict_homomorphism,
    is_subobject,
    strict_homomorphism_from_vertices,
    validate_digraph_map,
)
from hoi_toolkit.paper_examples import (
    example_3_5,
    example_6_2_pair,
    example_6_9_excision,
    example_7_2,
)
from hoi_toolkit.primitive_glmy import (
    ComputationLimitError,
    PrimitivePathComplex,
    format_barcode,
    primitive_homology,
    relative_homology,
    skeleton_persistence,
)


def _bars_to_dict(bars):
    out = {}
    for b in bars:
        key = (b["birth"], b["death"])
        out[key] = out.get(key, 0) + b["multiplicity"]
    return out


# ---------------------------------------------------------------- 1. 数据模型

def test_interaction_order_and_subterms():
    assert interaction_order("a") == 0
    assert interaction_order(("a", "b")) == 1
    assert interaction_order(("a", ("b", "c"))) == 2
    assert interaction_order((("a", "b"), ("c", "d"))) == 3
    # 阶 = 箭头个数；括号位置不同是不同对象
    assert ("a", ("b", "c")) != (("a", "b"), "c")


def test_example_3_5_structure():
    G = example_3_5()
    assert G.order == 2
    assert {p: len(v) for p, v in G.levels.items()} == {0: 3, 1: 3, 2: 1}
    assert (0, (1, 2)) in G.levels[2]
    V = G.flat_vertices()
    assert V == (0, 1, 2, (1, 2))
    F = G.flatten()
    assert isinstance(F, FlatDigraph)
    assert set(F.edges) == {(0, 1), (1, 2), (2, 0), (0, (1, 2))}
    assert set(F.out_neighbors(0)) == {1, (1, 2)}
    # 自动补齐向下封闭：只写高层交互也能构造（子交互与基础顶点自动补入）
    G2 = HigherOrderDigraph(interactions=[(0, (1, 2))])
    assert G2.terms == {0, 1, 2, (1, 2), (0, (1, 2))}
    assert G2.terms < G.terms
    # 骨架
    assert G.skeleton(0).order == 0
    assert set(G.skeleton(1).terms) == {0, 1, 2, (0, 1), (1, 2), (2, 0)}
    assert G.skeleton(2) is G


def test_validation_errors():
    # 非退化失败
    for bad in [(0, 0), (0, (1, 1))]:
        try:
            HigherOrderDigraph(interactions=[bad])
            raise AssertionError("应当因非退化条件失败: %r" % (bad,))
        except ValueError:
            pass
    # 向下封闭失败：关了 auto_close，且漏掉子交互 (1,2)
    try:
        HigherOrderDigraph(vertices=[0, 1, 2], interactions=[(0, (1, 2))], auto_close=False)
        raise AssertionError("应当因向下封闭失败")
    except ValueError:
        pass
    # 基础顶点不能是 tuple
    try:
        HigherOrderDigraph(vertices=[("x", 1)])
        raise AssertionError("tuple 不能当基础顶点")
    except ValueError:
        pass
    # 合法严格向下封闭
    G = HigherOrderDigraph(vertices=[0, 1, 2], interactions=[(0, (1, 2))], auto_close=True)
    assert G.validate() is True


def test_subobject_and_induced():
    G = example_3_5()
    G0 = HigherOrderDigraph(vertices=[0, 1, 2], interactions=[(0, 1), (1, 2), (0, (1, 2))])
    assert is_subobject(G0, G)
    # G0 删掉了 2→0，而 0,2 都在 G0 中且 2→0∈G，所以不是诱导子对象
    assert not is_induced_subobject(G0, G)
    # 诱导子对象只删顶点与相连交互：去掉顶点 2（及含 2 的交互）
    G_ind = HigherOrderDigraph(vertices=[0, 1], interactions=[(0, 1)])
    assert is_induced_subobject(G_ind, G)
    # 非子对象
    other = HigherOrderDigraph(vertices=[9], interactions=[])
    assert not is_subobject(other, G)


def test_filtration_flat_levels_example_7_2():
    H = example_7_2()
    d0 = H.filtration_flat(0)
    d1 = H.filtration_flat(1)
    d2 = H.filtration_flat(2)
    assert len(d0.vertices) == 4 and len(d0.edges) == 0
    # 1 层：顶点曾现出交互 (1,2),(2,1) 成为孤立顶点；边为四条 1 阶交互
    assert len(d1.vertices) == 6 and len(d1.edges) == 4
    assert (1, 2) in d1.vertices and (2, 1) in d1.vertices
    assert len(d1.out_neighbors((1, 2))) == 0
    assert len(d2.vertices) == 6 and len(d2.edges) == 8
    # 与 skeleton(p).flatten() 不同：后者在 p=1 看不到孤立交互顶点
    assert len(H.skeleton(1).flatten().vertices) == 4


# ---------------------------------------------------------------- 2. 原始同调

def test_example_3_5_homology_and_generators():
    G = example_3_5()
    cx = PrimitivePathComplex(G, max_degree=3)
    assert cx.check_boundary_squared()
    assert cx.homology().betti == {0: 1, 1: 1, 2: 0, 3: 0}
    # 论文例 4.1：Ω_n = 0 (n >= 2)
    assert cx.dim_omega(2) == 0 and cx.dim_omega(3) == 0
    res = cx.homology(with_generators=True)
    # 1-维生成元就是红三角三边之和（新边 0→(1,2) 不在任何环里）
    z1 = res.generators[1][0]
    assert set(z1) == {(0, 1), (1, 2), (2, 0)}
    assert len({v % cx.prime for v in z1.values()}) == 1
    # 与论文一致：H0 由 0 类生成
    assert res.generators[0] and len(res.generators[0]) == 1


def test_base_one_order_graph_has_no_cycle():
    """只看 1 阶：a→b→c 是一条路，没有环（H1=0）。"""
    base = HigherOrderDigraph(vertices=["a", "b", "c"],
                              interactions=[("a", "b"), ("b", "c")])
    cx = PrimitivePathComplex(base, max_degree=2)
    assert cx.check_boundary_squared()
    assert cx.homology().betti == {0: 1, 1: 0, 2: 0}


def test_toy_two_step_cycle_homology():
    sigma = ("a", "b")
    G = HigherOrderDigraph(
        vertices=["a", "b", "c"],
        interactions=[("a", "b"), ("b", "c"), ("c", sigma), (sigma, "c")],
    )
    cx = PrimitivePathComplex(G, max_degree=2)
    assert cx.check_boundary_squared()
    assert cx.homology().betti == {0: 1, 1: 1, 2: 0}
    gens = cx.homology(with_generators=True).generators[1]
    assert len(gens) == 1
    # 类为 e_{cσ} + e_{σc}（允许整体非零倍数）
    z = gens[0]
    assert set(z) == {("c", sigma), (sigma, "c")}
    assert z[("c", sigma)] % cx.prime == z[(sigma, "c")] % cx.prime


def test_add_return_edge_gives_extra_class():
    """在例 3.5 的 2 阶边上补 (1,2)→0 后，出现独立 2 步环，H1 从 1 变 2。"""
    G = HigherOrderDigraph(
        vertices=[0, 1, 2],
        interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2)), ((1, 2), 0)],
    )
    cx = PrimitivePathComplex(G, max_degree=2)
    assert cx.check_boundary_squared()
    assert cx.homology().betti == {0: 1, 1: 2, 2: 0}


def test_path_complex_budget_limit():
    G = example_3_5()
    try:
        PrimitivePathComplex(G, max_degree=2, max_paths=2)
        raise AssertionError("应当触发路径预算限制")
    except ComputationLimitError:
        pass


def test_boundary_squared_and_betti_on_extra_graphs():
    # 例 6.9 的完整图（带 σ、τ 两个交互顶点）
    G, G1, G2, W = example_6_9_excision()
    cx = PrimitivePathComplex(G, max_degree=2)
    assert cx.check_boundary_squared()
    b = cx.homology().betti
    assert all(v >= 0 for v in b.values())
    # 例 7.2 完整图的 Betti 数应为 1 个分支 + 3 个环
    H = example_7_2()
    cxh = PrimitivePathComplex(H, max_degree=3)
    assert cxh.check_boundary_squared()
    assert cxh.homology().betti[0] == 1
    assert cxh.homology().betti[1] == 3


# ---------------------------------------------------------------- 3. 相对同调

def test_relative_example_6_2():
    G, G0 = example_6_2_pair()
    res = relative_homology(G, G0, max_degree=2)
    assert res.betti == {0: 0, 1: 1, 2: 0}
    # 非子对象应当报错
    other = HigherOrderDigraph(vertices=[9], interactions=[])
    try:
        relative_homology(G, other, max_degree=1)
        raise AssertionError("G0 不是子对象时应报错")
    except ValueError:
        pass


def test_excision_example_6_9():
    G, G1, G2, W = example_6_9_excision()
    assert is_subobject(G1, G)
    assert is_subobject(G2, G)
    # G1 ∩ G2 = W（项集合交）
    inter = HigherOrderDigraph.from_terms(G1.terms & G2.terms, auto_close=False)
    assert inter.terms == W.terms
    rel_big = relative_homology(G, G2, max_degree=2).betti
    rel_small = relative_homology(G1, W, max_degree=2).betti
    assert rel_big == {0: 0, 1: 1, 2: 0}
    assert rel_small == {0: 0, 1: 1, 2: 0}
    assert rel_big == rel_small


# ---------------------------------------------------------------- 4. 骨架持续

def test_persistence_example_7_2_barcodes():
    H = example_7_2()
    bars0 = skeleton_persistence(H, degree=0)
    bars1 = skeleton_persistence(H, degree=1)
    assert _bars_to_dict(bars0) == {(0, None): 1, (0, 1): 3, (1, 2): 2}
    assert _bars_to_dict(bars1) == {(1, None): 1, (2, None): 2}
    assert format_barcode(bars0) == "{ [0,∞], [0,1]x3, [1,2]x2 }"
    assert format_barcode(bars1) == "{ [1,∞], [2,∞]x2 }"


def test_persistence_single_level_graph():
    G = example_3_5()
    bars1 = skeleton_persistence(G, degree=1)
    # 例 3.5 是 2 阶图：1 阶红环在 level 0 不存在，level>=1 存活
    assert _bars_to_dict(bars1) == {(1, None): 1}
    # 0 维：level0 三个孤立顶点；level1 红三角连通但交互顶点 (1,2) 作为孤立点出生；
    # level2 新边 0→(1,2) 把它接入整体
    assert _bars_to_dict(skeleton_persistence(G, degree=0)) == {
        (0, None): 1, (0, 1): 2, (1, 2): 1}
    # 1 维：红三角环在 level1 出现并存活到最后一层
    assert _bars_to_dict(skeleton_persistence(G, degree=1)) == {(1, None): 1}


def test_random_graphs_invariants():
    """固定种子随机 HOI 图（1-2 阶混合）不变量：D^2=0、Betti 非负、条形码存活数=同调维数。"""
    rng = random.Random(20261222)
    tested = 0
    for _ in range(40):
        n = rng.randint(3, 5)
        verts = list(range(n))
        p_edge = rng.choice([0.25, 0.4, 0.55])
        e1 = [(a, b) for a in verts for b in verts
              if a != b and rng.random() < p_edge]
        if not e1:
            continue
        interactions = list(e1)
        for _ in range(rng.randint(0, 3)):
            edge = rng.choice(e1)
            v = rng.choice(verts)
            cand = (v, edge) if rng.random() < 0.5 else (edge, v)
            if cand[0] != cand[1]:
                interactions.append(cand)
        G = HigherOrderDigraph(vertices=verts, interactions=interactions)
        cx = PrimitivePathComplex(G, max_degree=2, max_paths=6000)
        assert cx.check_boundary_squared()
        b = cx.homology().betti
        assert all(v >= 0 for v in b.values())
        for d in (0, 1):
            bars = skeleton_persistence(G, degree=d, max_paths=6000)
            inf = sum(x["multiplicity"] for x in bars if x["death"] is None)
            assert inf == b.get(d, 0), (d, inf, b, format_barcode(bars))
        tested += 1
    assert tested >= 25


# ---------------------------------------------------------------- 5. 态射

def test_strict_homomorphism_validation():
    G = HigherOrderDigraph(vertices=[0, 1, 2], interactions=[(0, 1), (1, 2)])
    H = example_3_5()
    # 把路径 0→1→2 严格嵌入例 3.5 的 0→1→2
    mapping = strict_homomorphism_from_vertices(G, H, {0: 0, 1: 1, 2: 2})
    assert mapping[(0, 1)] == (0, 1) and mapping[(1, 2)] == (1, 2)
    assert is_strict_homomorphism(G, H, mapping)
    # 非严格映射：collapse 到单点图
    Hpt = HigherOrderDigraph(vertices=[0], interactions=[])
    collapse = {0: 0, 1: 0, 2: 0, (0, 1): 0, (1, 2): 0}
    assert is_digraph_map(G, Hpt, collapse)
    assert not is_strict_homomorphism(G, Hpt, collapse)
    # 严格映射不能坍缩
    try:
        validate_digraph_map(G, Hpt, collapse, strict=True)
        raise AssertionError("collapse 不应通过严格同态")
    except ValueError:
        pass
    # 定义 5.3 的反例：f(0)=0,f(1)=1,f(2)=0，0→1→2 映到 0⇄1
    P = HigherOrderDigraph(vertices=[0, 1, 2], interactions=[(0, 1), (1, 2)])
    Q = HigherOrderDigraph(vertices=[0, 1], interactions=[(0, 1), (1, 0)])
    f = {0: 0, 1: 1, 2: 0, (0, 1): (0, 1), (1, 2): (1, 0)}
    assert validate_digraph_map(P, Q, f, strict=True)[(1, 2)] == (1, 0)
    # 漏定义域项必须报错
    try:
        validate_digraph_map(P, Q, {0: 0, 1: 1, 2: 0}, strict=False)
        raise AssertionError("映射必须覆盖全部项")
    except ValueError:
        pass


def test_box_product_and_one_step_homotopy():
    from hoi_toolkit import BoxVertex, box_product, one_step_homotopy_witness
    G = example_3_5()
    box = box_product(G, 1)
    assert len(box.vertices) == len(G.vertices) * 2
    assert box.order == 3  # 1 阶交互顶点的跨层边给出 2r+1=3 阶交互
    assert (BoxVertex(0, 0), BoxVertex(0, 1)) in box.terms
    # 单例图 → 0→1 图：两个顶点像之间的单步 H-同伦存在
    S = HigherOrderDigraph(vertices=["v"], interactions=[])
    H = HigherOrderDigraph(vertices=[0, 1], interactions=[(0, 1)])
    F = one_step_homotopy_witness(S, H, {"v": 0}, {"v": 1})
    assert F is not None
    assert F[BoxVertex("v", 0)] == 0 and F[BoxVertex("v", 1)] == 1
    # 反向映射靠 I_1 的另一种定向也可以
    Frev = one_step_homotopy_witness(S, H, {"v": 1}, {"v": 0})
    assert Frev is not None
    # 目标没有 0→1 边时不存在单步同伦
    H0 = HigherOrderDigraph(vertices=[0, 1], interactions=[])
    assert one_step_homotopy_witness(S, H0, {"v": 0}, {"v": 1}) is None


def test_induced_chain_and_homology_map():
    from hoi_toolkit import induced_chain_map, induced_homology_map
    G = example_3_5()
    idmap = {t: t for t in G.terms}
    cm = induced_chain_map(G, G, idmap, max_degree=2)
    for n in (0, 1):
        assert len(cm[n]) == len(cm[n][0])
        assert all(cm[n][i][j] == (1 if i == j else 0)
                   for i in range(len(cm[n])) for j in range(len(cm[n])))
    hm = induced_homology_map(G, G, idmap, degree=1)
    assert hm.domain_betti == 1 and hm.codomain_betti == 1
    assert hm.matrix == [[1]]
    # 两个 H-同伦的严格同态在同调上诱导相同映射
    from hoi_toolkit import one_step_homotopy_witness
    S = HigherOrderDigraph(vertices=["v"], interactions=[])
    H = HigherOrderDigraph(vertices=[0, 1], interactions=[(0, 1)])
    f, g = {"v": 0}, {"v": 1}
    assert one_step_homotopy_witness(S, H, f, g) is not None
    hf = induced_homology_map(S, H, f, degree=0)
    hg = induced_homology_map(S, H, g, degree=0)
    assert hf.matrix == hg.matrix == [[1]]


def test_mayer_vietoris_conditions():
    from hoi_toolkit import mayer_vietoris_conditions
    # 不交并：条件自动成立
    G1 = HigherOrderDigraph(vertices=["a", "b"], interactions=[("a", "b")])
    G2 = HigherOrderDigraph(vertices=["c", "d"], interactions=[("c", "d")])
    mv = mayer_vietoris_conditions(G1, G2, max_degree=2)
    assert mv["holds"] and mv["path_containment"] and mv["surjective"]
    assert not mv["intersection"].terms
    assert primitive_homology(mv["union"], max_degree=1).betti == {0: 2, 1: 0}
    # 论文例 6.9 的 G1∪G2 也满足 MV 条件
    _, g1, g2, w = example_6_9_excision()
    mv2 = mayer_vietoris_conditions(g1, g2, max_degree=2)
    assert mv2["holds"]
    assert mv2["intersection"].terms == w.terms


def test_hyperedge_conversion():
    from hoi_toolkit import hyperedges_to_higher_order_digraph
    edges = [
        {"tail": ["C"], "head": "A", "sign": 1, "weight": 0.8},
        {"tail": ["B", "A"], "head": "D", "sign": -1, "weight": 0.5},
        {"tail": ["A"], "head": "B", "sign": 0, "weight": 0.1},
    ]
    G = hyperedges_to_higher_order_digraph(["A", "B", "C", "D"], edges)
    # 2 体 → 1 阶；3 体 tail 按字典序规范后 → 2 阶 ((A,B),D)，且自动补 (A,B) 种子边；
    # sign=0 在 mixed 模式下被过滤
    assert ("C", "A") in G.terms
    assert (("A", "B"), "D") in G.terms
    assert ("A", "B") in G.terms          # 自动向下封闭补出的 1 阶种子边
    assert G.order == 2
    assert G.validate()
    # pos / neg 过滤
    Gpos = hyperedges_to_higher_order_digraph(["A", "B", "C", "D"], edges, sign_mode="pos")
    assert ("C", "A") in Gpos.terms and (("A", "B"), "D") not in Gpos.terms


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("  PASS ", fn.__name__)
    print("\n全部通过 (%d 项)" % len(fns))
