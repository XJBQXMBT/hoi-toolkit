# -*- coding: utf-8 -*-
"""超网络 -> 有向图 -> GLMY 路径同调 的编码实验台。

论文用 GLMY（有向图路径同调）分析超网络，但没公开"超边如何变成有向图"。
本模块把四种可能的编码放在一起，用同一批超边算路径同调，看哪一种能
复现论文 Fig.4 的定性特征：

    纯正作用、纯负作用 -> 没有 3 维/4 维特征
    正负混合           -> 出现 2、3、4 维特征

四种编码：
    star       尾节点 -> 头节点（最朴素的超边展开）
    star_bidir 尾节点 <-> 头节点（把超边当成无向关系）
    clique     超边覆盖的节点两两全连（相当于把超边填成单形）
    chain      尾节点排成链再指向头（把超边当成一条有向路径）
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

from .glmy import path_betti as _legacy_path_betti  # noqa: F401  (保留对照)


# ---------------------------------------------------------------- 编码器

def encode(edges, kind="star"):
    """把超边列表编码成有向弧集合。

    edges: [{"tail": [...], "head": str, "weight": float, "sign": int}, ...]
    返回 {(u, v): weight}
    """
    arcs = {}

    def add(u, v, w):
        if u == v:
            return
        if w > arcs.get((u, v), 0.0):
            arcs[(u, v)] = w

    for e in edges:
        tail = list(e["tail"])
        head = e["head"]
        w = float(e.get("weight", 1.0))
        if kind == "star":
            for t in tail:
                add(t, head, w)
        elif kind == "star_bidir":
            for t in tail:
                add(t, head, w)
                add(head, t, w)
        elif kind == "clique":
            verts = tail + [head]
            for a in verts:
                for b in verts:
                    add(a, b, w)
        elif kind == "chain":
            seq = sorted(tail) + [head]
            for a, b in zip(seq, seq[1:]):
                add(a, b, w)
            for t in tail:            # 补上传递弧，让"关系"整体指向头
                add(t, head, w)
        else:
            raise ValueError("unknown encoding: %s" % kind)
    return arcs


def split_by_sign(edges, mode):
    if mode == "pos":
        return [e for e in edges if e.get("sign", 0) > 0]
    if mode == "neg":
        return [e for e in edges if e.get("sign", 0) < 0]
    if mode == "mixed":
        return [e for e in edges if e.get("sign", 0) != 0]
    if mode == "all":
        return list(edges)
    raise ValueError(mode)


# ---------------------------------------------------------------- 同调

def path_homology(nodes, arcs, max_dim=4, verbose=False):
    """调用 PathHomFast 算持久路径同调，返回 {dim: (betti, bars)}。

    完全有向图的路径同调在正维上恒为零（经典结果：完全有向图可缩）。
    对它的高阶计算代价极大（6 节点 4 维就有 720 条路径），所以直接短路。
    """
    n = len(nodes)
    if len(arcs) >= n * (n - 1):
        return {d: (1 if d == 0 else 0, []) for d in range(max_dim + 1)}
    if not arcs:
        return {d: (0, []) for d in range(max_dim + 1)}

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            from .vendor.pathhomfast import PersistentPathHomology
        except Exception:  # pragma: no cover
            from pathhomfast import PersistentPathHomology

        verts = tuple(sorted(nodes, key=lambda x: (len(str(x)), str(x))))
        elist = [(u, v, float(w)) for (u, v), w in sorted(arcs.items())]
        eng = PersistentPathHomology.from_weighted_edges(vertices=verts, edges=elist)
        res = eng.compute_reference(max_dimension=max_dim, include_diagonal=False)

    out = {}
    for d in range(max_dim + 1):
        bars = [i.as_pair() for i in res.intervals if i.dimension == d]
        finite = [b for b in bars if b[1] != float("inf")]
        inf = [b for b in bars if b[1] == float("inf")]
        out[d] = (len(inf), bars)
        if verbose:
            print("    H%d: %d 条无穷条码 / %d 条有限条码" % (d, len(inf), len(finite)))
    return out


def summarize(nodes, edges, max_dim=4):
    """对四种编码 × 四种符号组合做全景扫描。"""
    report = {}
    for enc in ("star", "star_bidir", "clique", "chain"):
        report[enc] = {}
        for mode in ("pos", "neg", "mixed"):
            sub = split_by_sign(edges, mode)
            arcs = encode(sub, enc)
            hom = path_homology(nodes, arcs, max_dim=max_dim)
            report[enc][mode] = {
                "n_edges": len(sub),
                "n_arcs": len(arcs),
                "betti": {d: hom[d][0] for d in hom},
            }
    return report


def load_six_edges(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "results", "six_edges.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["labels"], d["edges"]


def main():
    labels, edges = load_six_edges()
    print("节点:", labels, "| 超边:", len(edges))
    rep = summarize(labels, edges, max_dim=4)
    hdr = "%-11s %-6s %5s %5s   %s" % ("编码", "符号", "超边", "弧", "Betti (H0..H4)")
    print(hdr)
    print("-" * len(hdr))
    for enc, modes in rep.items():
        for mode, info in modes.items():
            b = info["betti"]
            line = "%-11s %-6s %5d %5d   %s" % (
                enc, mode, info["n_edges"], info["n_arcs"],
                " ".join("%d" % b[d] for d in range(5)))
            mark = ""
            if mode == "mixed" and any(b[d] > 0 for d in (3, 4)):
                mark = "  <== 出现 3/4 维"
            print(line + mark)
        print()


if __name__ == "__main__":
    main()
