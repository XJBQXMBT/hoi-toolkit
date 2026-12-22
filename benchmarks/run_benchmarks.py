# -*- coding: utf-8 -*-
"""可复现的稀疏同调/持续同调基准（固定随机种子）。

用法::

    python benchmarks/run_benchmarks.py --out benchmarks/results.json

输出为机器可读 JSON 与终端 Markdown 表；文档中的性能表由本脚本生成。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hoi_toolkit import (
    FlatDigraph,
    HigherOrderDigraph,
    PrimitivePathComplex,
    skeleton_persistence,
)

CASES = [
    # (n, edge_probability, max_degree)
    (10, 0.50, 2),
    (10, 0.50, 3),
    (20, 0.25, 2),
    (20, 0.25, 3),
    (30, 0.15, 2),
    (30, 0.15, 3),
    (50, 0.08, 2),
    (50, 0.08, 3),
    (100, 0.04, 2),
    (200, 0.02, 2),
]


def _random_flat(n: int, p: float, seed: int) -> FlatDigraph:
    rng = random.Random(seed)
    edges = [(a, b) for a in range(n) for b in range(n) if a != b and rng.random() < p]
    return FlatDigraph(list(range(n)), edges)


def _random_hoi(n: int = 10, seed: int = 20261222) -> HigherOrderDigraph:
    rng = random.Random(seed)
    verts = list(range(n))
    e1 = [(a, b) for a in verts for b in verts if a != b and rng.random() < 0.18]
    interactions: List[Any] = list(e1)
    for _ in range(10):
        edge = rng.choice(e1)
        v = rng.choice(verts)
        cand = (v, edge) if rng.random() < 0.5 else (edge, v)
        if cand[0] != cand[1]:
            interactions.append(cand)
    for _ in range(3):
        edge = rng.choice(e1)
        v, w = rng.choice(verts), rng.choice(verts)
        if v == w:
            continue
        two = (v, edge) if rng.random() < 0.5 else (edge, v)
        z = rng.choice(verts)
        cand = (z, two) if rng.random() < 0.5 else (two, z)
        if cand[0] != cand[1]:
            interactions.append(cand)
    return HigherOrderDigraph(vertices=verts, interactions=interactions)


def run(out_path: Optional[str] = None) -> Dict[str, Any]:
    homology_rows: List[Dict[str, Any]] = []
    for n, pe, deg in CASES:
        F = _random_flat(n, pe, seed=1000 + n)
        times = []
        cx = None
        for _ in range(3):
            t0 = time.perf_counter()
            cx = PrimitivePathComplex(F, max_degree=deg)
            _ = cx.betti()
            times.append(time.perf_counter() - t0)
        assert cx is not None
        row = {
            "n_vertices": n,
            "edge_probability": pe,
            "max_degree": deg,
            "n_edges": len(F.edges),
            "path_counts": {str(k): len(cx.paths[k]) for k in range(deg + 2)},
            "omega_dims": {str(k): cx.dim_omega(k) for k in range(deg + 1)},
            "betti": {str(k): v for k, v in cx.betti().items()},
            "time_median_s": statistics.median(times),
        }
        homology_rows.append(row)
        print("homology n=%-4d deg=%d edges=%-4d time=%.4fs" % (
            n, deg, len(F.edges), row["time_median_s"]))

    G = _random_hoi()
    persistence_rows: List[Dict[str, Any]] = []
    for d in (0, 1):
        times = []
        bars = []
        for _ in range(3):
            t0 = time.perf_counter()
            bars = skeleton_persistence(G, degree=d)
            times.append(time.perf_counter() - t0)
        persistence_rows.append({
            "degree": d,
            "n_levels": G.order + 1,
            "n_bars": sum(b["multiplicity"] for b in bars),
            "time_median_s": statistics.median(times),
        })
        print("persistence degree=%d levels=%d time=%.4fs" % (
            d, G.order + 1, persistence_rows[-1]["time_median_s"]))

    payload = {
        "environment": {"python": sys.version.split()[0], "platform": sys.platform},
        "homology": homology_rows,
        "persistence": {
            "graph": {"order": G.order, "n_base_vertices": len(G.vertices),
                      "n_interactions": len(G.interactions)},
            "rows": persistence_rows,
        },
    }
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print("written:", out_path)

    # 终端 Markdown 表
    print("\n| n | p | degree | edges | allowed paths (0..deg+1) | median time (s) |")
    print("|---:|---:|---:|---:|---|---:|")
    for r in homology_rows:
        pc = ", ".join("%s" % r["path_counts"][str(k)] for k in range(r["max_degree"] + 2))
        print("| %d | %.2f | %d | %d | %s | %.4f |" % (
            r["n_vertices"], r["edge_probability"], r["max_degree"], r["n_edges"], pc,
            r["time_median_s"]))
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="benchmarks/results.json")
    args = parser.parse_args()
    run(args.out)
