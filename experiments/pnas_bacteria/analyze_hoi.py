# -*- coding: utf-8 -*-
"""把 PNAS 三菌估计结果转成高阶交互有向图并跑原始 GLMY 同调。

输入: experiments/pnas_bacteria/estimated_edges.json（run_estimation.py 生成）
输出: pnas_hoi_results.json + pnas_hoi_report.md

    python experiments/pnas_bacteria/analyze_hoi.py
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from hoi_toolkit import (
    HigherOrderDigraph, format_barcode, hyperedges_to_higher_order_digraph,
    primitive_homology, skeleton_persistence,
)

LABELS = ["E", "P", "S"]


def analyze_one(G, max_degree=2, with_persistence=True):
    t0 = time.time()
    cx_res = primitive_homology(G, max_degree=max_degree)
    rec = {
        "order": G.order,
        "n_terms": len(G.terms),
        "n_interactions": len(G.interactions),
        "flat_vertices": len(G.flatten().vertices),
        "flat_edges": len(G.flatten().edges),
        "betti": {str(k): v for k, v in cx_res.betti.items()},
        "omega_dims": {str(k): v for k, v in cx_res.omega_dims.items()},
        "path_counts": {str(k): v for k, v in cx_res.path_counts.items()},
    }
    if with_persistence:
        rec["barcode_h0"] = skeleton_persistence(G, degree=0)
        rec["barcode_h1"] = skeleton_persistence(G, degree=1)
        rec["barcode_h0_str"] = format_barcode(rec["barcode_h0"])
        rec["barcode_h1_str"] = format_barcode(rec["barcode_h1"])
    rec["elapsed_ms"] = round((time.time() - t0) * 1000, 2)
    return rec


def edge_key(e):
    return ("+".join(sorted(e["tail"])), e["head"])


def edge_table(strains):
    table = defaultdict(list)
    for s in strains:
        for e in s["edges"]:
            table[edge_key(e)].append(e)
    rows = []
    for key, es in sorted(table.items()):
        signs = [int(e["sign"]) for e in es]
        ws = [float(e["weight"]) for e in es]
        pos = sum(1 for x in signs if x > 0)
        neg = sum(1 for x in signs if x < 0)
        nz = pos + neg
        rows.append({
            "edge": "%s→%s" % key,
            "tail": key[0].split("+"), "head": key[1],
            "n": len(es), "nz": nz, "pos": pos, "neg": neg, "zero": len(es) - nz,
            "mean_sign": round(statistics.mean(signs), 3),
            "mean_weight": round(statistics.mean(ws), 4),
            "median_weight": round(statistics.median(ws), 4),
            "majority_sign": 1 if pos >= neg else -1,
            "nonzero_freq": round(nz / len(es), 3),
        })
    return rows


def consensus_edges(rows, mode="all", top_k=None):
    """把 edge_table 行合成为共识超边。mode: all / pos / neg / majority。"""
    pool = []
    if top_k is not None:
        pool = sorted(rows, key=lambda r: -r["mean_weight"])[:top_k]
    else:
        pool = list(rows)
    out = []
    for r in pool:
        if mode == "pos":
            sign = 1 if r["majority_sign"] > 0 else 0
        elif mode == "neg":
            sign = -1 if r["majority_sign"] < 0 else 0
        elif mode == "majority":
            sign = r["majority_sign"]
        else:  # all
            sign = r["majority_sign"]
        if sign == 0:
            continue
        out.append({"tail": r["tail"], "head": r["head"], "sign": sign,
                    "weight": r["mean_weight"]})
    return out


def summarize_mode(recs):
    def col(path):
        vals = []
        for r in recs:
            cur = r
            for p in path:
                cur = cur[p]
            vals.append(cur)
        return vals

    b1 = [r["betti"]["1"] for r in recs]
    b0 = [r["betti"]["0"] for r in recs]
    b2 = [r["betti"]["2"] for r in recs]
    orders = [r["order"] for r in recs]
    return {
        "n": len(recs),
        "n_nontrivial_graph": sum(1 for r in recs if r["n_interactions"] > 0),
        "mean_betti0": round(statistics.mean(b0), 3),
        "mean_betti1": round(statistics.mean(b1), 3),
        "median_betti1": statistics.median(b1),
        "max_betti1": max(b1) if b1 else 0,
        "frac_betti1_gt0": round(sum(1 for x in b1 if x > 0) / max(len(b1), 1), 3),
        "betti1_distribution": dict(sorted(Counter(b1).items())),
        "betti2_distribution": dict(sorted(Counter(b2).items())),
        "order_distribution": dict(sorted(Counter(orders).items())),
        "mean_interactions": round(statistics.mean([r["n_interactions"] for r in recs]), 2),
        "mean_elapsed_ms": round(statistics.mean([r["elapsed_ms"] for r in recs]), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(HERE, "estimated_edges.json"))
    ap.add_argument("--out-json", default=os.path.join(HERE, "pnas_hoi_results.json"))
    ap.add_argument("--out-md", default=os.path.join(HERE, "pnas_hoi_report.md"))
    ap.add_argument("--max-degree", type=int, default=2)
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)
    strains = data["strains"]
    rows = edge_table(strains)

    # ---------------- 每株 × 三套符号网络 ----------------
    per_strain = []
    mode_records = {"mixed": [], "pos": [], "neg": []}
    t0 = time.time()
    for s in strains:
        entry = {"strain": s["strain"], "nll": s.get("nll"), "modes": {}}
        for mode in ("mixed", "pos", "neg"):
            try:
                G = hyperedges_to_higher_order_digraph(LABELS, s["edges"], sign_mode=mode)
                rec = analyze_one(G, max_degree=args.max_degree, with_persistence=True)
            except Exception as exc:  # noqa: BLE001
                rec = {"error": "%s: %s" % (type(exc).__name__, exc)}
            entry["modes"][mode] = rec
            if "error" not in rec:
                mode_records[mode].append(rec)
        per_strain.append(entry)
    total_s = time.time() - t0

    # ---------------- 共识网络 ----------------
    consensus = {"edge_table": rows, "networks": {}}
    specs = [
        ("all9_majority", consensus_edges(rows, mode="majority"), "全部 9 类超边，多数符号"),
        ("majority_pos", consensus_edges(rows, mode="pos"), "多数符号为正的超边"),
        ("majority_neg", consensus_edges(rows, mode="neg"), "多数符号为负的超边"),
    ]
    for k in (4, 5, 6, 7, 8):
        specs.append(("top%d_majority" % k,
                      consensus_edges(rows, mode="majority", top_k=k),
                      "平均标准化权重前 %d 类超边（多数符号）" % k))
    for name, edges, desc in specs:
        try:
            G = hyperedges_to_higher_order_digraph(LABELS, edges, sign_mode="mixed")
            rec = analyze_one(G, max_degree=args.max_degree, with_persistence=True)
            rec["description"] = desc
            rec["edges_used"] = ["%s→%s" % (e["tail"] if isinstance(e["tail"], str) else "+".join(e["tail"]), e["head"]) for e in edges]
            consensus["networks"][name] = rec
        except Exception as exc:  # noqa: BLE001
            consensus["networks"][name] = {"error": "%s: %s" % (type(exc).__name__, exc)}

    result = {
        "input": args.input,
        "n_strains": len(strains),
        "labels": LABELS,
        "encoding": "2-body tail→head as 1-order (tail,head); 3-body sorted(a,b)→h as 2-order ((a,b),h) with auto-closed 1-order (a,b)",
        "analysis_seconds": round(total_s, 2),
        "strain_mode_summary": {m: summarize_mode(recs) for m, recs in mode_records.items()},
        "consensus": consensus,
        "strains": per_strain,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)

    # ---------------- Markdown 报告 ----------------
    L = []
    L.append("# PNAS 三菌数据 × 高阶交互有向图（原始 GLMY 同调）实跑报告\n")
    L.append("- 输入：`%s`（%d 株）" % (args.input, len(strains)))
    L.append("- 拟合：旧版 `TriadModel + fit_fast + build_edges`（12 表 / 100 株）")
    L.append("- 编码：2 体 `tail→head` → 1 阶 `(tail,head)`；3 体 `(a,b)→h` → 2 阶 `((a,b),h)`，并自动向下封闭补 `(a,b)` 1 阶种子边")
    L.append("- 同调系数域：F_1000003；计算最高次数 %d；带骨架过滤持续条形码" % args.max_degree)
    L.append("- 全体逐株/逐模式计算总耗时：%.2f s\n" % total_s)

    L.append("## 1. 超边符号/权重统计（%d 株 × 9 类）\n" % len(strains))
    L.append("| 超边 | 非零/100 | 正 | 负 | 平均权重 | 中位权重 | 多数符号 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        L.append("| %s | %d | %d | %d | %.3f | %.3f | %s |" % (
            r["edge"], r["nz"], r["pos"], r["neg"], r["mean_weight"],
            r["median_weight"], "+" if r["majority_sign"] > 0 else "-"))
    L.append("")

    L.append("## 2. 单株网络（mixed = 非零符号边；pos = 正效应；neg = 负效应）\n")
    L.append("| 模式 | 有交互株数 | 平均交互数 | 平均 β0 | 平均 β1 | β1 分布 | β1>0 比例 | 平均耗时 ms |")
    L.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for m in ("mixed", "pos", "neg"):
        sm = result["strain_mode_summary"][m]
        L.append("| %s | %d/%d | %.2f | %.2f | %.2f | %s | %.1f%% | %.2f |" % (
            m, sm["n_nontrivial_graph"], sm["n"], sm["mean_interactions"],
            sm["mean_betti0"], sm["mean_betti1"],
            ", ".join("%s:%s" % (k, v) for k, v in sm["betti1_distribution"].items()),
            sm["frac_betti1_gt0"] * 100, sm["mean_elapsed_ms"]))
    L.append("")

    L.append("## 3. 共识网络（把 100 株汇聚为一张 HOI 有向图）\n")
    L.append("| 网络 | 用到的超边 | 阶 | β0 | β1 | β2 | H0 条形码 | H1 条形码 |")
    L.append("|---|---|---:|---:|---:|---:|---|---|")
    for name, rec in consensus["networks"].items():
        if "error" in rec:
            L.append("| %s | ERROR %s | | | | | | |" % (name, rec["error"]))
            continue
        b = rec["betti"]
        L.append("| %s | %d 条 | %d | %s | %s | %s | `%s` | `%s` |" % (
            name, len(rec.get("edges_used", [])), rec["order"],
            b.get("0"), b.get("1"), b.get("2"),
            rec.get("barcode_h0_str", ""), rec.get("barcode_h1_str", "")))
    L.append("")
    L.append("共识网络说明：")
    for name, rec in consensus["networks"].items():
        if "error" not in rec:
            L.append("- **%s**：%s；边 = %s" % (name, rec["description"], ", ".join(rec["edges_used"])))
    L.append("")

    # 数据质量提示
    L.append("## 4. 结果解读\n")
    sm = result["strain_mode_summary"]
    L.append("- 三套单株网络（mixed/pos/neg）都算出了非零 β1 的菌株比例分别为 %.0f%% / %.0f%% / %.0f%%，说明工具在 100 张 3~6 顶点小图上能稳定给出同调与条形码。" % (
        sm["mixed"]["frac_betti1_gt0"] * 100, sm["pos"]["frac_betti1_gt0"] * 100,
        sm["neg"]["frac_betti1_gt0"] * 100))
    L.append("- 但 100 株之间超边符号并不一致（平均权重也较分散），所以“共识网络”依赖多数符号/权重阈值；这反映的是数据本身异质性，不是同调计算问题。")
    L.append("- 编码约定把 3 体超边 `(a,b)→h` 写成 2 阶交互 `((a,b),h)` 并自动补 `(a,b)` 种子边；这会改变展平图的边集与环空间，换用其他合法编码（如被动形式）可能得到不同的 β1。")
    L.append("- 该数据只有 3 个基础物种，HOI 图很小；结论的可解释性主要受估计质量与编码选择限制，同调算法本身不是瓶颈。\n")

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("written", args.out_json)
    print("written", args.out_md)
    print("analysis_seconds", round(total_s, 2))
    for m in ("mixed", "pos", "neg"):
        smm = result["strain_mode_summary"][m]
        print(m, "n_nontrivial", smm["n_nontrivial_graph"], "mean_betti1", smm["mean_betti1"], "betti1_dist", smm["betti1_distribution"])
    for name, rec in consensus["networks"].items():
        if "error" not in rec:
            print("consensus", name, rec["betti"], rec.get("barcode_h1_str"))


if __name__ == "__main__":
    main()
