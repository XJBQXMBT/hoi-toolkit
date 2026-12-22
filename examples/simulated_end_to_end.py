# -*- coding: utf-8 -*-
"""模拟数据端到端验证：已知高阶交互真值 → 合成时间序列 → 估计 → HOI 有向图 → 原始 GLMY 同调。

    python examples/simulated_end_to_end.py

真值系统（乘性 miODE，4 物种）::

    dA/dt = A [0.6(1-A/20) + 0.012 C + 0.006 D]
    dB/dt = B [0.6(1-B/20) + 0.012 A]
    dC/dt = C [0.6(1-C/20) + 0.012 B - 0.0015 A B]   # A、B 联合作用于 C（负效应）
    dD/dt = D [0.6(1-D/20) - 0.0010 A B]                # A、B 联合作用于 D（负效应）

对应有向超边：C→A, D→A, A→B, B→C, (A,B)→C, (A,B)→D。
转换为 HOI 有向图约定：2 体 tail→head 为 1 阶交互；3 体 (A,B)→h 为 2 阶 ((A,B),h)。
"""
from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hoi_toolkit import (
    Dataset, analyze, format_barcode, hyperedges_to_higher_order_digraph,
    primitive_homology, skeleton_persistence,
)

LABELS = ["A", "B", "C", "D"]
TIMES = list(range(10))


def sim_units(seed=20261222, R=80, spread=1.5, noise=0.01):
    rng = random.Random(seed)

    def rhs(v):
        A, B, C, D = v
        return [
            A * (0.6 * (1 - A / 20.0) + 0.012 * C + 0.006 * D),
            B * (0.6 * (1 - B / 20.0) + 0.012 * A),
            C * (0.6 * (1 - C / 20.0) + 0.012 * B - 0.0015 * A * B),
            D * (0.6 * (1 - D / 20.0) - 0.0010 * A * B),
        ]

    def sim(init):
        y = list(init)
        out = [list(y)]
        for _ in range(len(TIMES) - 1):
            for _ in range(20):
                h = 1.0 / 20.0
                k1 = rhs(y)
                k2 = rhs([y[i] + h / 2 * k1[i] for i in range(4)])
                k3 = rhs([y[i] + h / 2 * k2[i] for i in range(4)])
                k4 = rhs([y[i] + h * k3[i] for i in range(4)])
                y = [max(y[i] + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]),
                         1e-6) for i in range(4)]
            out.append([val * (1.0 + rng.gauss(0.0, noise)) for val in y])
        return [[out[t][j] for t in range(len(TIMES))] for j in range(4)]

    units = [sim([math.exp(rng.uniform(-spread, spread)) + 0.5 for _ in range(4)])
             for _ in range(R)]
    return units


def main():
    truth_edges = [
        {"tail": ["C"], "head": "A", "sign": 1, "weight": 1.0},
        {"tail": ["D"], "head": "A", "sign": 1, "weight": 1.0},
        {"tail": ["A"], "head": "B", "sign": 1, "weight": 1.0},
        {"tail": ["B"], "head": "C", "sign": 1, "weight": 1.0},
        {"tail": ["A", "B"], "head": "C", "sign": -1, "weight": 1.0},
        {"tail": ["A", "B"], "head": "D", "sign": -1, "weight": 1.0},
    ]
    G_true = hyperedges_to_higher_order_digraph(LABELS, truth_edges)
    print("真值 HOI 有向图:", G_true)
    print("  真值边集合:", sorted((tuple(e["tail"]), e["head"]) for e in truth_edges))
    print("  真值展平图:", G_true.flatten())
    bt = primitive_homology(G_true, max_degree=2).betti
    print("  真值原始同调 Betti:", bt)
    print("  真值持续条形码 H0:", format_barcode(skeleton_persistence(G_true, degree=0)))
    print("  真值持续条形码 H1:", format_barcode(skeleton_persistence(G_true, degree=1)))

    units = sim_units()
    ds = Dataset.from_units(units, LABELS, times=TIMES, name="sim_hoi_4sp")
    res = analyze(ds, max_factors=2, lam=1e-6, min_effect=0.01)
    print("\n估计结果: n_edges=%d" % res.n_edges)
    for e in res.edges:
        print("  %-12s order=%d sign=%+d coef=%+.5f" % (
            "+".join(e["tail"]) + "→" + e["head"], e["order"], e["sign"], e["coef"]))

    G_est = hyperedges_to_higher_order_digraph(LABELS, res.edges)
    print("\n估计 HOI 有向图:", G_est)
    print("  估计展平图:", G_est.flatten())
    be = primitive_homology(G_est, max_degree=2).betti
    print("  估计原始同调 Betti:", be)
    print("  估计持续条形码 H0:", format_barcode(skeleton_persistence(G_est, degree=0)))
    print("  估计持续条形码 H1:", format_barcode(skeleton_persistence(G_est, degree=1)))

    # 边集合恢复对照
    truth_set = {(tuple(sorted(e["tail"])), e["head"]) for e in truth_edges}
    est_set = {(tuple(sorted(e["tail"])), e["head"]) for e in res.edges if e["sign"] != 0}
    hit = truth_set & est_set
    print("\n恢复：命中 %d/%d，精确率 %.2f，召回率 %.2f" % (
        len(hit), len(truth_set),
        len(hit) / max(len(est_set), 1), len(hit) / max(len(truth_set), 1)))
    return G_true, truth_set, est_set, bt, be, res


if __name__ == "__main__":
    main()
