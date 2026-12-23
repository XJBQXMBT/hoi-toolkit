# -*- coding: utf-8 -*-
"""命令行入口：fit / batch / topo。"""
import argparse, csv, json, os, time
from .core import (load_matrix, triad_data, species_ranges, TriadModel,
                   fit_fast, fit_full, focal_nll, TIMES, SPECIES)
from .network import build_edges, betti, persistence_sweep
from .glmy import path_betti, hypergraph_to_digraph, check_d2

def ensure(out):
    os.makedirs(out, exist_ok=True)

def save_edges(path, edges, strain=None):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["strain", "tail", "head", "order", "sign", "weight", "qmin", "qmax"])
        for e in edges:
            w.writerow([strain, "+".join(e.tail), e.head, e.order, e.sign,
                        round(e.weight, 5), round(e.qmin, 5), round(e.qmax, 5)])

def reset(path):
    if os.path.exists(path):
        os.remove(path)

def cmd_fit(args):
    t0 = time.time()
    mats = load_matrix()
    ranges = species_ranges(mats)
    model = TriadModel(ranges)
    data = triad_data(mats, args.strain)

    print("strain %d | times %d | params 36" % (args.strain, len(TIMES)))
    result = {}
    if args.mode in ("fast", "both"):
        theta, nll = fit_fast(data, model)
        result["fast"] = {"theta": theta, "nll": nll}
        cn = model.nll(theta, data)
        print("[fast] focal nll = %.3f | coupled nll = %s" % (nll, "unstable" if cn >= 1e11 else "%.3f" % cn))
    if args.mode in ("full", "both"):
        init = result.get("fast", {}).get("theta")
        theta, nll = fit_full(data, model, theta0=init, rounds=args.rounds,
                              max_iter=args.max_iter)
        result["full"] = {"theta": theta, "nll": nll}
        print("[full] focal nll = %.3f | coupled nll = %s" % (focal_nll(theta, model, data), "unstable" if nll >= 1e11 else "%.3f" % nll))

    key = args.mode if args.mode != "both" else "full"
    theta = result[key]["theta"]
    edges = build_edges(theta, model)
    b, counts = betti(edges, max_dim=3, nodes=["E", "P", "S"])

    ensure(args.out)
    with open(os.path.join(args.out, "fit_%d.json" % args.strain), "w", encoding="utf-8") as f:
        json.dump({"strain": args.strain, "result": result,
                   "betti": b, "simplex_counts": counts}, f, ensure_ascii=False, indent=1)
    edge_path = os.path.join(args.out, "edges.csv")
    reset(edge_path)
    save_edges(edge_path, edges, args.strain)

    print("\n超边（%s 模式）:" % key)
    print("%-10s %-4s %-4s %8s %10s %10s" % ("边", "阶", "符号", "权重", "Qmin", "Qmax"))
    for e in edges:
        print("%-10s %-4d %-4s %8.4f %10.4f %10.4f" %
              (e.label(), e.order, {1: "+", -1: "-", 0: "0"}[e.sign],
               e.weight, e.qmin, e.qmax))
    print("\n拟合优度（焦点物种，对数尺度）:")
    for j, sp in enumerate(SPECIES):
        p = theta[j*12:(j+1)*12]
        pred = model.focal_predict(p, j, data)
        ss_res = sum((data[sp][i] - pred[i]) ** 2 for i in range(14))
        mean = sum(data[sp]) / 14
        ss_tot = sum((data[sp][i] - mean) ** 2 for i in range(14))
        print("  %s: R2 = %.3f" % (sp, 1 - ss_res / ss_tot if ss_tot else 0))

    print("\n单纯复形 Betti 数:", b, "| 单形数:", counts)

    dig = hypergraph_to_digraph(edges)
    bg, cg = path_betti(["E", "P", "S"], sorted(dig), 3)
    print("GLMY 路径复形 Betti:", bg, "| 允许路径数:", cg, "| 后端: PathHomFast (MIT)")
    print("耗时 %.1f 秒" % (time.time() - t0))

def cmd_batch(args):
    t0 = time.time()
    mats = load_matrix()
    ranges = species_ranges(mats)
    model = TriadModel(ranges)
    ensure(args.out)
    batch_path = os.path.join(args.out, "batch_edges.csv")
    reset(batch_path)
    rows = []
    for i in range(args.limit):
        data = triad_data(mats, i)
        theta, nll = fit_fast(data, model)
        edges = build_edges(theta, model)
        b, _ = betti(edges, max_dim=2)
        rows.append((i, nll, b.get(1, 0), sum(1 for e in edges if e.sign != 0)))
        save_edges(batch_path, edges, i)
        print("strain %3d | nll %8.2f | b1 %d | 有效边 %d" %
              (i, nll, b.get(1, 0), rows[-1][3]))
    with open(os.path.join(args.out, "batch_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["strain", "nll", "b1", "n_edges"])
        w.writerows(rows)
    print("\n完成 %d 组，耗时 %.1f 秒" % (len(rows), time.time() - t0))


def cmd_six(args):
    from .six import load_six, screen, build, summary
    labels, mat = load_six()
    coefs = screen(labels, mat, lam=args.lam)
    edges, cut = build(coefs, args.threshold)
    print("六菌数据: %d 物种 × 11 时间点" % len(labels))
    print("物种:", labels)
    print("筛选阈值 |coef| >= %.5f，保留 %d 条边/超边\n" % (cut, len(edges)))
    print("系数最强的 10 项:")
    for _, name, v in summary(coefs, 10):
        print("  %-14s %+.5f" % (name, v))
    b, c = betti(edges, max_dim=3, nodes=labels)
    bg, cg = path_betti(labels, sorted(hypergraph_to_digraph(edges)), 3)
    print("\n单纯复形 Betti:", b, "| 单形数:", c)
    print("GLMY 路径 Betti:", bg, "| 允许路径数:", cg)
    print("注：这是线性筛选建图，不是论文的 miODE 拟合。")


def cmd_sixfit(args):
    print("[提示] sixfit 是早期的 ODE 拟合路径，速度慢且对振荡序列不稳定；"
          "日常请用 `run --data <csv>`。\n")
    from .six import load_six
    from .six_fit import SixFocal
    from .network import Edge
    labels, mat = load_six()
    edges = []
    print("六菌 miODE 拟合（每个物种 48 参数）")
    for lab in labels:
        m = SixFocal(labels, mat, lab)
        theta, nll = m.fit(rounds=args.rounds, max_iter=args.max_iter)
        n = 0
        for name, mean, lo, hi, w in m.q_summary(theta):
            if w < args.threshold:
                continue
            tail = tuple(name.split("+"))
            edges.append(Edge(tail=tail, head=lab, order=len(tail)+1, weight=w,
                              sign=1 if mean > 0.02 else (-1 if mean < -0.02 else 0),
                              qmin=lo, qmax=hi))
            n += 1
        print("  S%s: R2=%+.3f nll=%.2f 超边=%d" % (lab, m.r2(theta), nll, n))
    b, c = betti(edges, max_dim=3, nodes=labels)
    bg, cg = path_betti(labels, sorted(hypergraph_to_digraph(edges)), 3)
    print("\n总超边: %d" % len(edges))
    print("单纯复形 Betti:", b, "| 单形数:", c)
    print("GLMY Betti:", bg, "| 允许路径数:", cg)

def cmd_topolab(args):
    from .topo_lab import load_six_edges, summarize, encode, split_by_sign, path_homology
    from .benchmarks import run_self
    if args.bench:
        run_self()
        print()
    labels, edges = load_six_edges(args.edges)
    print("节点: %s | 超边: %d" % (labels, len(edges)))
    rep = summarize(labels, edges, max_dim=args.max_dim)
    print("%-11s %-6s %5s %5s   %s" % ("编码", "符号", "超边", "弧", "Betti"))
    print("-" * 52)
    for enc, modes in rep.items():
        for mode, info in modes.items():
            b = info["betti"]
            print("%-11s %-6s %5d %5d   %s" % (
                enc, mode, info["n_edges"], info["n_arcs"],
                " ".join("%d" % b[d] for d in range(args.max_dim + 1))))
        print()

def cmd_intc(args):
    import json
    from .intcomplex import IntComplex, weighted_trees
    path = args.edges or os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results", "six_edges.json")
    with open(path, encoding="utf-8") as f:
        E = json.load(f)["edges"]
    modes = [("正作用", lambda s: s > 0), ("负作用", lambda s: s < 0),
             ("混合", lambda s: s != 0)]
    print("%-6s %5s %5s %5s   %s" % ("网络", "2叶", "3叶", "区间", "β (1..3)"))
    print("-" * 44)
    for name, f in modes:
        sub = [x for x in E if f(x["sign"])]
        wt = weighted_trees(sub)
        if not wt:
            continue
        cx = IntComplex(wt)
        bars = cx.barcodes()
        n2 = len([x for x in sub if len(x["tail"]) == 1])
        n3 = len([x for x in sub if len(x["tail"]) == 2])
        tot = {}
        for b in bars:
            tot[b["degree"]] = tot.get(b["degree"], 0) + b["multiplicity"]
        b = cx.betti()
        print("%-6s %5d %5d %5d   %s" % (name, n2, n3, sum(tot.values()),
                                         " ".join("β%d=%d" % (d, b[d]) for d in sorted(b))))
    print("\n注：维度=叶数。β2 数两两环，β3 数三元环；β4 需四元 HOI，当前模型未含。")

def cmd_fourway(args):
    from .six import load_six, screen
    from .fourway import screen4, top_terms
    from .intcomplex import IntComplex, leaves
    labels, mat = load_six()
    c3 = screen4(labels, mat, lam=args.lam)
    c2 = screen(labels, mat, lam=args.lam)
    print("三因子项 %d 条（四阶被动 HOI 候选）" % len(c3))
    print("\n最强 8 条:")
    for _, (focal, combo), v in top_terms(c3, 8):
        print("  %-12s -> %s  %+.4f" % ("+".join(combo), focal, v))

    trees = []
    for focal, d in c2.items():
        for k, v in d["edges"].items():
            if abs(v) > args.cut2:
                trees.append(((k, focal), v))
        for (a, b), v in d["triples"].items():
            if abs(v) > args.cut2:
                trees.append((((a, b), focal), v))
    for (focal, combo), v in c3.items():
        if abs(v) > args.cut4:
            a, b, c = combo
            for m, pair in [(a, (b, c)), (b, (a, c)), (c, (a, b))]:
                trees.append(((m, (pair, focal)), v))

    print("\n%-6s %5s %5s %5s   %s" % ("网络", "2叶", "3叶", "4叶", "β (1..4)"))
    print("-" * 50)
    for mode, name in [("pos", "正作用"), ("neg", "负作用"), ("mixed", "混合")]:
        f = (lambda v: v > 0) if mode == "pos" else ((lambda v: v < 0) if mode == "neg" else (lambda v: v != 0))
        wt = {}
        for t, v in trees:
            if not f(v):
                continue
            w = round(1.0 / max(abs(v), 1e-9), 4)
            if t not in wt or w < wt[t]:
                wt[t] = w
        if not wt:
            continue
        cx = IntComplex(wt)
        b = cx.betti()
        dist = {d: sum(1 for t in wt if leaves(t) == d) for d in (2, 3, 4)}
        print("%-6s %5d %5d %5d   %s" % (name, dist[2], dist[3], dist[4],
                                         " ".join("β%d=%d" % (d, b.get(d, 0)) for d in range(1, 5))))
    print("\n注：β4 需要 4 叶生成元，来自式 (3) 的四阶被动 HOI。")

def cmd_run(args):
    from .pipeline import run_csv
    res = run_csv(args.data, out_dir=args.out, max_factors=args.max_factors,
                  lam=args.lam)
    print("数据集: %s  (%d 物种 × %d 时间点)" % (res.dataset, len(res.labels), len(res.times)))
    print("超边: %d 条" % res.n_edges)
    print("\n%-6s %8s   %s" % ("网络", "生成元", "β"))
    print("-" * 42)
    for mode in ("pos", "neg", "mixed"):
        n = res.networks.get(mode)
        if not n:
            continue
        print("%-6s %8d   %s" % (mode, n.n_trees,
                                 " ".join("β%d=%d" % (d, n.betti[d]) for d in sorted(n.betti))))
    print("\n输出目录: %s" % args.out)

def cmd_topo(args):
    with open(args.edges, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if getattr(args, "strain", None) is not None:
        rows = [r for r in rows if int(r["strain"]) == args.strain]
    from .network import Edge
    edges = [Edge(tail=tuple(r["tail"].split("+")), head=r["head"], order=int(r["order"]),
                  weight=float(r["weight"]), sign=int(r["sign"]),
                  qmin=float(r["qmin"]), qmax=float(r["qmax"])) for r in rows]
    b, counts = betti(edges, max_dim=3)
    print("边数 %d | Betti %s | 单形数 %s" % (len(edges), b, counts))
    print("\n阈值扫描（权重 >= thr 的边）:")
    for thr, b0, b1, b2 in persistence_sweep(edges, steps=8):
        print("  thr=%.4f  b0=%d b1=%d b2=%d" % (thr, b0, b1, b2))

def cmd_primitive(args):
    """高阶交互有向图 + 原始 GLMY 同调（论文 Dong–Zhong–Li）。"""
    from .higher_order import HigherOrderDigraph
    from .paper_examples import example_3_5, example_6_2_pair, example_7_2
    from .primitive_glmy import (
        DEFAULT_PRIME, format_barcode, primitive_homology, relative_homology, skeleton_persistence,
    )

    prime = args.prime if args.prime is not None else DEFAULT_PRIME
    field = args.field
    if field == "Q" and args.prime is not None:
        raise SystemExit("--field Q 与 --prime 不能同时指定")
    if args.graph and args.hyperedges:
        raise SystemExit("--graph 与 --hyperedges 只能二选一")
    demo = None
    pair = None
    if args.hyperedges:
        from .conversion import hyperedges_to_higher_order_digraph
        with open(args.hyperedges, encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict):
            edges = data.get("edges")
            if edges is None:
                raise SystemExit("--hyperedges JSON 需要包含 edges 字段")
            vertices = data.get("vertices", [])
        else:
            edges = data
            vertices = []
        G = hyperedges_to_higher_order_digraph(
            vertices, edges,
            sign_mode=args.sign_mode,
            min_weight=args.min_weight,
            bracketing=args.bracketing,
        )
    elif args.graph:
        with open(args.graph, encoding="utf-8-sig") as f:
            data = json.load(f)
        G = HigherOrderDigraph.from_dict(data)
    else:
        demo = args.demo
        if demo == "3.5":
            G = example_3_5()
        elif demo == "6.2":
            G, G0 = example_6_2_pair()
            pair = (G, G0)
        elif demo == "7.2":
            G = example_7_2()
        else:  # pragma: no cover
            raise SystemExit("未知 demo: %r" % (demo,))

    flat = G.flatten()
    print("高阶交互有向图: 阶=%d | 基础顶点=%d | 交互=%d | 展平顶点=%d | 展平边=%d" % (
        G.order, len(G.vertices), len(G.interactions), len(flat.vertices), len(flat.edges)))
    payload = {"order": G.order, "n_vertices": len(G.vertices),
               "n_interactions": len(G.interactions), "field": field,
               "prime": (None if field == "Q" else prime)}
    if args.hyperedges:
        payload["hyperedges_options"] = {
            "sign_mode": args.sign_mode, "min_weight": args.min_weight,
            "bracketing": args.bracketing,
        }

    def fmt(b):
        return " ".join("β%d=%d" % (k, b[k]) for k in sorted(b))

    if pair is not None:
        res = relative_homology(pair[0], pair[1], max_degree=args.max_degree,
                                prime=prime, max_paths=args.max_paths, field=field)
        print("相对同调 H_n(G, G0):", fmt(res.betti), "| 商链维数:", res.omega_dims)
        payload["relative_betti"] = {str(k): v for k, v in res.betti.items()}
        payload["relative_omega_dims"] = {str(k): v for k, v in res.omega_dims.items()}
    else:
        res = primitive_homology(G, max_degree=args.max_degree, prime=prime,
                                 max_paths=args.max_paths, with_generators=args.generators,
                                 field=field)
        print("原始 GLMY 同调 H_n(G):", fmt(res.betti))
        print("Ω 维数:", res.omega_dims, "| 允许路径数:", res.path_counts)
        payload["betti"] = {str(k): v for k, v in res.betti.items()}
        payload["omega_dims"] = {str(k): v for k, v in res.omega_dims.items()}
        payload["path_counts"] = {str(k): v for k, v in res.path_counts.items()}
        if args.generators and res.generators:
            for n in sorted(res.generators):
                for i, ch in enumerate(res.generators[n]):
                    terms = " + ".join(
                        ("%s·%s" % (c, list(p)) if c != 1 else str(list(p)))
                        for p, c in ch.items())
                    print("  H%d 生成元 %d: %s" % (n, i + 1, terms))
            payload["generators"] = res.to_dict()["generators"]

    if args.barcode_degree is not None:
        bar_degs = [args.barcode_degree]
    elif demo == "7.2":
        bar_degs = [0, 1]
    else:
        bar_degs = []
    if bar_degs:
        payload["barcodes"] = {}
        for d in bar_degs:
            bars = skeleton_persistence(G, degree=d, prime=prime, max_paths=args.max_paths,
                                        field=field)
            print("骨架过滤持续条形码 (k=%d): %s" % (d, format_barcode(bars)))
            payload["barcodes"][str(d)] = bars

    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print("已写出:", args.json_path)


def cmd_mcp(args):
    """启动 MCP server（stdio），供 AI 客户端把同调计算当工具调用。"""
    from .mcp_server import serve_stdio
    serve_stdio()


def main():
    p = argparse.ArgumentParser(prog="hoi_toolkit", description="HOI 超网络工具包")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help="拟合单个 triad")
    f.add_argument("--strain", type=int, default=56)
    f.add_argument("--mode", choices=["fast", "full", "both"], default="fast")
    f.add_argument("--rounds", type=int, default=2)
    f.add_argument("--max-iter", type=int, default=400)
    f.add_argument("--out", default="results")
    f.set_defaults(func=cmd_fit)

    b = sub.add_parser("batch", help="批量拟合")
    b.add_argument("--limit", type=int, default=5)
    b.add_argument("--out", default="results")
    b.set_defaults(func=cmd_batch)

    t = sub.add_parser("topo", help="对已有 edges.csv 做拓扑")
    t.add_argument("--edges", default="results/edges.csv")
    t.add_argument("--strain", type=int, default=None)
    t.set_defaults(func=cmd_topo)

    x = sub.add_parser("six", help="六菌数据线性筛选 + 拓扑")
    x.add_argument("--lam", type=float, default=1.0)
    x.add_argument("--threshold", type=float, default=0.25)
    x.set_defaults(func=cmd_six)

    y = sub.add_parser("sixfit", help="六菌 miODE 拟合 + 拓扑")
    y.add_argument("--threshold", type=float, default=0.05)
    y.add_argument("--rounds", type=int, default=2)
    y.add_argument("--max-iter", type=int, default=60)
    y.set_defaults(func=cmd_sixfit)

    z = sub.add_parser("topolab", help="四种超边->有向图编码的 GLMY 对比")
    z.add_argument("--edges", default=None)
    z.add_argument("--max-dim", type=int, default=3)
    z.add_argument("--bench", action="store_true", help="先跑基准测试")
    z.set_defaults(func=cmd_topolab)

    w = sub.add_parser("intc", help="IntComplex 同调（正/负/混合）")
    w.add_argument("--edges", default=None)
    w.set_defaults(func=cmd_intc)

    v = sub.add_parser("fourway", help="四阶被动 HOI + 四维同调")
    v.add_argument("--lam", type=float, default=1.0)
    v.add_argument("--cut2", type=float, default=0.02)
    v.add_argument("--cut4", type=float, default=0.05)
    v.set_defaults(func=cmd_fourway)

    r = sub.add_parser("run", help="端到端：CSV -> 网络 -> 同调 -> 报告")
    r.add_argument("--data", required=True, help="CSV：第一列物种名，其余为时间点")
    r.add_argument("--out", default="results")
    r.add_argument("--lam", type=float, default=1.0)
    r.add_argument("--max-factors", type=int, default=2, dest="max_factors")
    r.set_defaults(func=cmd_run)

    pr = sub.add_parser("primitive", help="高阶交互有向图 + 原始 GLMY 同调（论文 Dong-Zhong-Li）")
    pr.add_argument("--graph", default=None, help="JSON：{vertices:[...], interactions:[...]} 或交互列表")
    pr.add_argument("--hyperedges", default=None,
                    help="超边 JSON：[{tail,head,sign,weight}] 或 {vertices,edges}；直接编码成 HOI 有向图")
    pr.add_argument("--sign-mode", choices=["mixed", "pos", "neg", "all"], default="mixed",
                    dest="sign_mode", help="--hyperedges 使用的符号筛选")
    pr.add_argument("--min-weight", type=float, default=0.0, dest="min_weight")
    pr.add_argument("--bracketing", choices=["left", "right"], default="left")
    pr.add_argument("--demo", choices=["3.5", "6.2", "7.2"], default="3.5")
    pr.add_argument("--max-degree", type=int, default=3, dest="max_degree")
    pr.add_argument("--prime", type=int, default=None)
    pr.add_argument("--field", choices=["Fp", "Q"], default="Fp",
                    help="系数域：Fp（默认，需素数 --prime）或 Q（有理数，精确特征0）")
    pr.add_argument("--max-paths", type=int, default=200000, dest="max_paths")
    pr.add_argument("--generators", action="store_true")
    pr.add_argument("--barcode-degree", type=int, default=None, dest="barcode_degree")
    pr.add_argument("--json", dest="json_path", default=None)
    pr.set_defaults(func=cmd_primitive)

    mc = sub.add_parser("mcp", help="启动 MCP server（stdio，供 AI 客户端调用；等同 python -m hoi_toolkit.mcp_server）")
    mc.set_defaults(func=cmd_mcp)

    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
