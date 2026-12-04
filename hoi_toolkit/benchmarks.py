# -*- coding: utf-8 -*-
"""拓扑引擎基准测试。

目的：在动手分析数据之前，先确定每个引擎到底算的是什么。

三个引擎：
    A. 本项目 network.betti        —— 超边当单形、模 2 单纯同调
    B. PHH (LiuXiangMath)          —— 声称"超图同调"
    C. PathHomFast (WeilabMSU)     —— GLMY 有向图路径同调

基准空间都有标准答案：
    实心三角形       b = (1,0,0,0)
    空心三角形       b = (1,1,0,0)
    实心四面体       b = (1,0,0,0)
    四面体边界/2-球  b = (1,0,1,0)
    3-球（4-单形边界）b = (1,0,0,1)
    环面（7 顶点三角剖分）b = (1,2,1,0)
"""

from __future__ import annotations

import os
from itertools import combinations


# ------------------------------------------------------------ 独立实现

def closure(maximal_faces):
    """向下封闭：把极大面展开成所有非空子集。"""
    sims = {}
    for face in maximal_faces:
        f = tuple(sorted(face))
        for k in range(1, len(f) + 1):
            for sub in combinations(f, k):
                sims.setdefault(k - 1, set()).add(sub)
    return {d: sorted(s) for d, s in sorted(sims.items())}


def gf2_rank(rows, ncols):
    """模 2 高斯消元求秩。rows 是整数位掩码列表。"""
    rows = [r for r in rows if r]
    if not rows:
        return 0
    rank = 0
    for col in range(ncols):
        bit = 1 << col
        pivot = None
        for i in range(rank, len(rows)):
            if rows[i] & bit:
                pivot = i
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(len(rows)):
            if i != rank and (rows[i] & bit):
                rows[i] ^= rows[rank]
        rank += 1
        if rank == len(rows):
            break
    return rank


def simplicial_betti(maximal_faces, max_dim=3):
    """模 2 单纯同调 Betti 数。"""
    C = closure(maximal_faces)
    counts = {d: len(C.get(d, [])) for d in range(max_dim + 1)}
    ranks = {}
    for d in range(1, max_dim + 1):
        lower = C.get(d - 1, [])
        idx = {s: i for i, s in enumerate(lower)}
        rows = []
        for s in C.get(d, []):
            mask = 0
            for drop in range(len(s)):
                face = s[:drop] + s[drop + 1:]
                if face in idx:
                    mask |= 1 << idx[face]
            rows.append(mask)
        ranks[d] = gf2_rank(rows, len(lower))
    ranks[max_dim + 1] = 0
    return {d: counts.get(d, 0) - ranks.get(d, 0) - ranks.get(d + 1, 0)
            for d in range(max_dim + 1)}, counts


# ------------------------------------------------------------ 基准空间

def torus9():
    """3×3 网格双周期三角剖分：9 顶点、27 边、18 面，χ=0，每条边恰好 2 个面。"""
    def idx(i, j):
        return (i % 3) * 3 + (j % 3)

    faces = []
    for i in range(3):
        for j in range(3):
            a, b = idx(i, j), idx(i + 1, j)
            c, d = idx(i + 1, j + 1), idx(i, j + 1)
            faces.append((a, b, c))
            faces.append((a, c, d))
    return faces


SPACES = {
    "实心三角形": ([(0, 1, 2)], (1, 0, 0, 0)),
    "空心三角形": ([(0, 1), (1, 2), (0, 2)], (1, 1, 0, 0)),
    "实心四面体": ([(0, 1, 2, 3)], (1, 0, 0, 0)),
    "四面体边界(2-球)": ([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)], (1, 0, 1, 0)),
    "3-球(4-单形边界)": ([c for c in combinations(range(5), 4)], (1, 0, 0, 1)),
    "环面(3x3网格)": (torus9(), (1, 2, 1, 0)),
}


def run_self():
    print("%-20s %-18s %-18s %s" % ("空间", "标准答案", "本实现", "判定"))
    print("-" * 74)
    ok_all = True
    for name, (faces, want) in SPACES.items():
        got, counts = simplicial_betti(faces, max_dim=3)
        got_t = tuple(got[d] for d in range(4))
        ok = got_t == want
        ok_all &= ok
        print("%-20s %-18s %-18s %s" % (name, want, got_t, "OK" if ok else "FAIL"))
    print("\n全部通过" if ok_all else "\n有失败项")
    return ok_all


def run_phh():
    """用 PHH 跑同一批空间，检验它是否等价于单纯同调。"""
    import sys

    phh_dir = os.environ.get("PHH_PATH")   # 第三方对照实现，按需通过环境变量指定
    if phh_dir:
        sys.path.insert(0, phh_dir)
    try:
        from PHH import Hypergraph
    except Exception as e:
        print("PHH 不可用:", e)
        return

    print("\n%-20s %-18s %s" % ("空间", "标准答案", "PHH (H0..H3 条码数)"))
    print("-" * 66)
    for name, (faces, want) in SPACES.items():
        H = [list(f) for f in faces]
        for f in faces:                      # 补全向下封闭（PHH 的硬要求）
            for k in range(1, len(f)):
                for sub in combinations(f, k):
                    if list(sub) not in H:
                        H.append(list(sub))
        try:
            a = Hypergraph([[h, 1.0] for h in H])
            d = a.persistence_from_infimum(4)
            got = tuple(len(d.get(str(i), [])) for i in range(4))
        except Exception as e:
            got = "ERR:%s" % type(e).__name__
        print("%-20s %-18s %s" % (name, want, got))


if __name__ == "__main__":
    run_self()
    run_phh()
