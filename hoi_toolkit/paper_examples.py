# -*- coding: utf-8 -*-
"""论文中的可复现实例（供测试与命令行演示使用）。"""
from __future__ import annotations

from .higher_order import HigherOrderDigraph

__all__ = [
    "example_3_5",
    "example_6_2_pair",
    "example_6_9_excision",
    "example_7_2",
]


def example_3_5() -> HigherOrderDigraph:
    """例 3.5：2 阶交互有向图，顶点 {0,1,2}，G^1={0→1,1→2,2→0}，G^2={0→(1,2)}。"""
    return HigherOrderDigraph(
        vertices=[0, 1, 2],
        interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2))],
    )


def example_6_2_pair():
    """例 6.2：返回 (G, G0)，G 同例 3.5，G0 去掉 2→0 但保留 0→(1,2) 的子对象。"""
    G = example_3_5()
    G0 = HigherOrderDigraph(
        vertices=[0, 1, 2],
        interactions=[(0, 1), (1, 2), (0, (1, 2))],
    )
    return G, G0


def example_6_9_excision():
    """例 6.9 / 命题 6.8：返回 (G, G1, G2, W) 用于切除定理验证。"""
    G = HigherOrderDigraph(
        vertices=list(range(10)),
        interactions=[
            (0, 9), (0, 1), (0, 5), (1, 2), (3, 4), (5, 6), (7, 8),
            (0, (1, 2)), ((1, 2), 3), (4, (1, 2)),
            (0, (5, 6)), ((5, 6), 7), (8, (5, 6)),
        ],
    )
    G1 = HigherOrderDigraph(
        vertices=[0, 9, 1, 2, 3, 4],
        interactions=[(0, 9), (0, 1), (1, 2), (3, 4), (0, (1, 2)), ((1, 2), 3), (4, (1, 2))],
    )
    G2 = HigherOrderDigraph(
        vertices=[0, 9, 5, 6, 7, 8],
        interactions=[(0, 9), (0, 5), (5, 6), (7, 8), (0, (5, 6)), ((5, 6), 7), (8, (5, 6))],
    )
    W = HigherOrderDigraph(vertices=[0, 9], interactions=[(0, 9)])
    return G, G1, G2, W


def example_7_2() -> HigherOrderDigraph:
    """例 7.2：骨架过滤持续同调的两层图。"""
    return HigherOrderDigraph(
        vertices=[1, 2, 3, 4],
        interactions=[
            (1, 2), (2, 1), (4, 1), (3, 2),
            ((1, 2), 3), ((2, 1), 3), ((1, 2), 4), ((2, 1), 4),
        ],
    )
