# -*- coding: utf-8 -*-
"""
GLMY 路径同调（Grigor'yan–Lin–Yau–Muranov），有向图版本。

定义：
  * 基本 p-路径：v0→v1→...→vp，相邻有边，顶点不重复。
  * 允许路径（allowed）：任意 i<j-1，都必须存在捷径边 vi→vj。
  * Ω_p：由允许 p-路径张成的向量空间。
  * 边界 ∂：删掉一个顶点；删完仍是允许路径的项才保留。
  * H_p = ker ∂_p / im ∂_{p+1}。

这是标准 GLMY 的有向图版本。超图通过 hypergraph_to_digraph 化成有向图，
是一种"1-骨架 + 尾部两两互连"的降维，不是超图 GLMY 的完整实现（文档里会写明）。
"""
import math
import warnings
from itertools import permutations

try:
    from .vendor.pathhomfast import PersistentPathHomology as _PH
    _HAS_PH = True
except Exception:
    _HAS_PH = False

def _edge_set(edges):
    return set(tuple(e) for e in edges)

def is_allowed(path, E):
    p = len(path) - 1
    for i in range(p):
        if (path[i], path[i + 1]) not in E:
            return False
    for i in range(p - 1):
        for j in range(i + 2, p + 1):
            if (path[i], path[j]) not in E:
                return False
    return True

def allowed_paths(nodes, edges, max_dim=3):
    E = _edge_set(edges)
    by_dim = {0: [(v,) for v in nodes]}
    for p in range(1, max_dim + 1):
        cur = []
        for path in by_dim[p - 1]:
            for v in nodes:
                if v in path:
                    continue
                cand = path + (v,)
                if is_allowed(cand, E):
                    cur.append(cand)
        by_dim[p] = cur
    return by_dim

def _deletions(path):
    out = set()
    for i in range(len(path)):
        out.add(path[:i] + path[i + 1:])
    return out

def _gf2_rank(rows, ncols):
    rows = list(rows); rank = 0
    for col in range(ncols):
        pivot = None
        for r in range(rank, len(rows)):
            if (rows[r] >> col) & 1:
                pivot = r; break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for r in range(len(rows)):
            if r != rank and ((rows[r] >> col) & 1):
                rows[r] ^= rows[rank]
        rank += 1
    return rank

def boundary_matrix(by_dim, d):
    """行 = d-1 路径，列 = d 路径；GF(2)。"""
    if d <= 0:
        return [], 0
    rows_idx = by_dim[d - 1]
    cols_idx = by_dim[d]
    pos = {p: i for i, p in enumerate(rows_idx)}
    mat = []
    for r in rows_idx:
        bits = 0
        for j, c in enumerate(cols_idx):
            if r in _deletions(c):
                bits |= (1 << j)
        mat.append(bits)
    return mat, len(cols_idx)

def check_d2(nodes, edges, max_dim=3):
    """验证 ∂²=0（GF(2)）：对每个允许路径，边界的边界必须为空。"""
    by_dim = allowed_paths(nodes, edges, max_dim)
    allowed = {d: set(by_dim[d]) for d in by_dim}
    for d in range(2, max_dim + 1):
        for path in by_dim[d]:
            acc = set()
            for face in _deletions(path):
                if face not in allowed[d - 1]:
                    continue
                for sub in _deletions(face):
                    if sub not in allowed[d - 2]:
                        continue
                    if sub in acc:
                        acc.remove(sub)
                    else:
                        acc.add(sub)
            if acc:
                return False, (d, path, acc)
    return True, None

def _path_betti_simple(nodes, edges, max_dim=3):
    """旧版：Ω_p = 所有允许路径的生成空间。仅作后备，结果可能偏大。"""
    by_dim = allowed_paths(nodes, edges, max_dim)
    counts = {d: len(by_dim[d]) for d in range(max_dim + 1)}
    ranks = {}
    for d in range(1, max_dim + 1):
        mat, ncols = boundary_matrix(by_dim, d)
        ranks[d] = _gf2_rank(mat, ncols)
    ranks[max_dim + 1] = 0
    betti = {}
    for d in range(max_dim + 1):
        nullity = counts[d] - ranks.get(d, 0)
        betti[d] = nullity - ranks.get(d + 1, 0)
    return betti, counts

def path_betti(nodes, edges, max_dim=3):
    """
    优先用内嵌的 PathHomFast（MIT）计算真正的 GLMY 路径同调。
    返回：{维数: Betti 数}, {维数: 允许路径数}
    Betti 数 = 在最终阈值仍然存活的区间数（death = inf）。
    """
    by_dim = allowed_paths(nodes, edges, max_dim)
    counts = {d: len(by_dim[d]) for d in range(max_dim + 1)}
    if not _HAS_PH:
        return _path_betti_simple(nodes, edges, max_dim)
    E = [(u, v, 1.0) for u, v in edges]
    eng = _PH.from_weighted_edges(vertices=tuple(nodes), edges=E)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = eng.compute_reference(max_dimension=max_dim, include_diagonal=True)
    betti = {d: 0 for d in range(max_dim + 1)}
    for iv in res.intervals:
        if math.isinf(iv.death):
            betti[iv.dimension] += 1
    return betti, counts

def hypergraph_to_digraph(hg_edges):
    """超边 -> 有向图：尾节点指向头，尾节点之间双向连通。"""
    E = set()
    for e in hg_edges:
        for t in e.tail:
            E.add((t, e.head))
        for a in e.tail:
            for b in e.tail:
                if a != b:
                    E.add((a, b))
    return E

# ---------------------------------------------------------------- 自测

if __name__ == "__main__":
    print("有向三环 1->2->3->1:")
    b, c = path_betti(["1", "2", "3"], [("1","2"),("2","3"),("3","1")], 3)
    print("  路径数", c, "Betti", b)

    print("三节点完全有向图（相当于填满的三角形）:")
    E = [(a,b) for a in "123" for b in "123" if a != b]
    b, c = path_betti(["1","2","3"], E, 3)
    print("  路径数", c, "Betti", b)

    print("三个三角形围成的环:")
    E = set()
    for tri in [("1","2","3"),("3","4","5"),("5","6","1")]:
        for a in tri:
            for b in tri:
                if a != b:
                    E.add((a,b))
    b, c = path_betti(["1","2","3","4","5","6"], sorted(E), 3)
    print("  路径数", c, "Betti", b)
