# -*- coding: utf-8 -*-
"""PNAS 2024 三菌数据（100 株 × 12 表）估计缓存脚本。

调用仓库既有的 TriadModel + fit_fast + build_edges（与旧版 `hoi fit` 同源），
把每株估计出的超边缓存为 JSON，供新 HOI digraph 分析脚本复用。

    python experiments/pnas_bacteria/run_estimation.py \
        --data "E:\\Workbuddy的专属工作空间\\三菌数据_中文注释版" \
        --out experiments/pnas_bacteria/estimated_edges.json [--limit 100]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    sys.path.insert(0, repo)

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("HOI_TRIAD_DATA", ""))
    ap.add_argument("--out", default=os.path.join(here, "estimated_edges.json"))
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    if not args.data or not os.path.isdir(args.data):
        raise SystemExit("缺少三菌数据目录：请传 --data 或设置 HOI_TRIAD_DATA")
    os.environ["HOI_TRIAD_DATA"] = args.data

    from hoi_toolkit.core import TIMES, SPECIES, TriadModel, fit_fast, load_matrix, species_ranges, triad_data
    from hoi_toolkit.network import build_edges

    t0 = time.time()
    mats = load_matrix()
    ranges = species_ranges(mats)
    model = TriadModel(ranges)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    results = []
    out_abs = os.path.abspath(args.out)
    if args.start > 0 and os.path.exists(out_abs):
        with open(out_abs, encoding="utf-8") as f:
            prev = json.load(f)
        results = [s for s in prev.get("strains", []) if s["strain"] < args.start]
        print("resume from %d, kept %d cached strains" % (args.start, len(results)), flush=True)
    for i in range(args.start, min(args.limit, len(mats))):
        ts = time.time()
        data = triad_data(mats, i)
        theta, nll = fit_fast(data, model)
        edges = build_edges(theta, model)
        results.append({
            "strain": i,
            "nll": float(nll),
            "theta": [float(x) for x in theta],
            "edges": [
                {"tail": list(e.tail), "head": e.head, "order": int(e.order),
                 "weight": float(e.weight), "sign": int(e.sign),
                 "qmin": float(e.qmin), "qmax": float(e.qmax)}
                for e in edges
            ],
        })
        payload = {
            "data_dir": args.data,
            "model": "hoi_toolkit.core.TriadModel + fit_fast + network.build_edges",
            "times": list(TIMES),
            "species": list(SPECIES),
            "n_strains_done": len(results),
            "elapsed_s": round(time.time() - t0, 1),
            "strains": results,
        }
        tmp = out_abs + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        os.replace(tmp, out_abs)
        print("[%3d] nll=%8.2f  %.1fs  (total %.1fs)" % (i, nll, time.time() - ts, time.time() - t0),
              flush=True)
    print("DONE strains=%d -> %s" % (len(results), out_abs), flush=True)


if __name__ == "__main__":
    main()
