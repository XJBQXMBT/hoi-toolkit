# -*- coding: utf-8 -*-
"""论文《Primitive GLMY Homology of Higher-Order Interaction Digraphs》数值例演示。

    python examples/primitive_glmy_demo.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hoi_toolkit import (
    example_3_5, example_6_2_pair, example_6_9_excision, example_7_2,
    format_barcode, primitive_homology, relative_homology, skeleton_persistence,
)


def main():
    print("== 例 3.5 / 4.1：2 阶交互有向图 ==")
    G = example_3_5()
    res = primitive_homology(G, max_degree=3, with_generators=True)
    print("  ", G)
    print("  展平图:", G.flatten())
    print("  Betti:", res.betti, "| Ω 维数:", res.omega_dims)
    for n, chains in res.generators.items():
        for ch in chains:
            print("   H%d 代表闭链:" % n, ch)

    print("\n== 例 6.2：相对同调 ==")
    G, G0 = example_6_2_pair()
    rel = relative_homology(G, G0, max_degree=2)
    print("  H_n(G, G0):", rel.betti, "| 商链维数:", rel.omega_dims)

    print("\n== 例 6.9 / 命题 6.8：切除 ==")
    G, G1, G2, W = example_6_9_excision()
    r1 = relative_homology(G, G2, max_degree=2).betti
    r2 = relative_homology(G1, W, max_degree=2).betti
    print("  H_n(G, G2):", r1)
    print("  H_n(G1, W):", r2)
    assert r1 == r2 == {0: 0, 1: 1, 2: 0}

    print("\n== 例 7.2：骨架过滤的交互阶持续同调 ==")
    H = example_7_2()
    for degree in (0, 1):
        bars = skeleton_persistence(H, degree=degree)
        print("  H_%d 条形码:" % degree, format_barcode(bars))


if __name__ == "__main__":
    main()
