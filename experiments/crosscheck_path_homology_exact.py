# -*- coding: utf-8 -*-
"""可选独立交叉校验：与 Path Homology Exact（MIT）比较 H1。

Path Homology Exact 不在运行时依赖里；先克隆它并传入源码路径：

    git clone https://github.com/yuiyuiui/path-homology-exact.git /tmp/path-homology-exact
    python experiments/crosscheck_path_homology_exact.py \
        --path-homology-src /tmp/path-homology-exact/src --trials 60
"""
from __future__ import annotations

import argparse
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from hoi_toolkit import FlatDigraph, primitive_homology


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path-homology-src", required=True,
                    help="path-homology-exact 的 src 目录（含 path_homology/）")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--primes", default="2,3,1000003")
    args = ap.parse_args()
    sys.path.insert(0, os.path.abspath(args.path_homology_src))
    from path_homology import Digraph, betti1  # type: ignore

    rng = random.Random(args.seed)
    primes = [int(x) for x in args.primes.split(",")]
    total = bad = 0
    for _ in range(args.trials):
        n = rng.randint(3, 6)
        p_edge = rng.choice([0.2, 0.35, 0.5])
        edges = [(a, b) for a in range(n) for b in range(n)
                 if a != b and rng.random() < p_edge]
        if not edges:
            continue
        flat = FlatDigraph(list(range(n)), edges)
        for p in primes:
            ours = primitive_homology(flat, max_degree=1, prime=p).betti.get(1, 0)
            theirs = betti1(Digraph(n, edges), characteristic=p)
            total += 1
            if ours != theirs:
                bad += 1
                print("MISMATCH n=%d p=%d ours=%d theirs=%d edges=%r" % (n, p, ours, theirs, edges))
    print("cross-check cases=%d mismatches=%d" % (total, bad))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
