# -*- coding: utf-8 -*-
"""把超边变成相互作用树，再按符号拆成三套网络算 IntComplex 同调。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .intcomplex import IntComplex, leaves


def edge_to_tree(edge, brackets="all"):
    """一条超边 -> 若干棵树。

    2 阶： (k, j)
    3 阶： ((k, l), j)          主动：k、l 的组合作用于 j
           (k, (l, j))          被动：k 调节 l→j（同一个乘积的另一种括号）
    4 阶： (m, ((k, l), j))     四阶被动：m 调节 (k,l)→j

    为什么默认要生成被动括号：四叶树 (m,((k,l),j)) 的边界里含有
    (m,(k,j)) 这类三叶被动树。不生成它们，四阶项的四个面就凑不齐，
    链不"允许"，β₄ 恒为 0——四阶项在拓扑上等于不存在。
    代价是三叶生成元增多，β₃ 会偏高，所以这个选择必须显式记录。
    """
    tail = [str(x) for x in edge["tail"]]
    head = str(edge["head"])
    if len(tail) == 1:
        return [(tail[0], head)]
    if len(tail) == 2:
        a, b = tail
        if brackets == "active":
            return [((a, b), head)]
        return [((a, b), head), (a, (b, head)), (b, (a, head))]
    if len(tail) == 3:
        shapes = []
        for m in tail:
            rest = [x for x in tail if x != m]
            shapes.append((m, ((rest[0], rest[1]), head)))
        return shapes
    raise ValueError("暂不支持 %d 个伙伴" % len(tail))


def edges_to_trees(edges, brackets="all"):
    """返回 [(tree, coef)]，保持系数原值以便按符号拆分。"""
    out = []
    for e in edges:
        for t in edge_to_tree(e, brackets):
            out.append((t, e["coef"]))
    return out


def weighted(trees, mode):
    """按符号筛树，并把强度转成滤流值（越强越早进入）。"""
    if mode == "pos":
        keep = lambda v: v > 0
    elif mode == "neg":
        keep = lambda v: v < 0
    elif mode == "mixed":
        keep = lambda v: v != 0
    else:
        raise ValueError(mode)
    wt = {}
    for t, v in trees:
        if not keep(v):
            continue
        w = round(1.0 / max(abs(v), 1e-9), 4)
        if t not in wt or w < wt[t]:
            wt[t] = w
    return wt


@dataclass
class Network:
    name: str
    n_trees: int
    by_order: dict
    betti: dict
    barcodes: list = field(default_factory=list)

    def as_dict(self):
        return {"name": self.name, "n_trees": self.n_trees,
                "by_order": {str(k): v for k, v in self.by_order.items()},
                "betti": {str(k): v for k, v in self.betti.items()},
                "barcodes": self.barcodes}


@dataclass
class Result:
    dataset: str
    labels: list
    times: list
    n_edges: int
    edges: list
    fit: dict
    networks: dict
    params: dict

    def as_dict(self):
        return {
            "dataset": self.dataset,
            "labels": self.labels,
            "times": self.times,
            "n_edges": self.n_edges,
            "params": self.params,
            "fit": self.fit,
            "edges": self.edges,
            "networks": {k: v.as_dict() for k, v in self.networks.items()},
        }

    def to_json(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.as_dict(), f, ensure_ascii=False, indent=2)
        return path


def feature_count(n_species, max_factors):
    """特征个数：C(N-1,1) + ... + C(N-1,max_factors)。"""
    from math import comb
    return sum(comb(n_species - 1, k) for k in range(1, max_factors + 1))


def analyze(ds, max_factors=2, lam=1.0, min_effect=0.10, cuts=(0.0, 0.0, 0.0),
            brackets="all", standardize=True,
            pair_closure=False, pair_min_effect=0.05, baseline="shared"):
    """端到端：回归 → 超边 → 树 → 三套网络的同调。

    baseline="shared"（默认）跨单元共享独立增长，剖面似然求解；
    baseline="free" 逐单元放开，仅在单单元或做敏感性对照时使用。

    提示：若 feature_count(物种数, max_factors) >= 时间点数-1，
    回归是插值而非估计，loo_r2 会返回 None。这是数据量的问题，不是代码问题。
    另一个硬条件：单元数必须足够、且**初始条件要有跨度**，否则三阶项会与
    主效应共线，产生伪两两作用。见 tests/test_correctness.py 的恢复实验。
    """
    from .model import screen, to_edges

    coefs = screen(ds, max_factors=max_factors, lam=lam,
                   min_effect=min_effect, standardize=standardize,
                   baseline=baseline)
    edges = to_edges(coefs, cut2=cuts[0], cut3=cuts[1], cut4=cuts[2])
    trees = edges_to_trees(edges, brackets=brackets)
    if pair_closure:
        # 补上"一对关系本身"的动力学：z_kl = y_k·y_l，其对数增长率 = g_k + g_l。
        # 这样四叶树的面 (m,(k,l)) 才有系数，四链才可能合法。
        from .pair import pair_trees
        trees += pair_trees(ds, lam=lam, min_effect=pair_min_effect)

    nets = {}
    for mode in ("pos", "neg", "mixed"):
        wt = weighted(trees, mode)
        if not wt:
            nets[mode] = Network(mode, 0, {}, {}, [])
            continue
        cx = IntComplex(wt)
        nets[mode] = Network(
            name=mode,
            n_trees=len(wt),
            by_order={d: sum(1 for t in wt if leaves(t) == d)
                      for d in sorted({leaves(t) for t in wt})},
            betti=cx.betti(),
            barcodes=cx.barcodes(),
        )

    return Result(
        dataset=ds.name,
        labels=ds.labels,
        times=ds.times,
        n_edges=len(edges),
        edges=edges,
        fit={k: {"r2": round(v["r2"], 4),
                 "loo_r2": (round(v["loo_r2"], 4) if v["loo_r2"] is not None else None),
                 "n_selected": v["n_selected"]}
             for k, v in coefs.items()},
        networks=nets,
        params={"max_factors": max_factors, "lam": lam,
                "min_effect": min_effect, "cuts": list(cuts),
                "brackets": brackets, "standardize": standardize,
                "baseline": baseline,
                "pair_closure": pair_closure,
                "pair_min_effect": pair_min_effect,
                "n_features": feature_count(len(ds), max_factors),
                "n_obs": max(len(ds.times) - 1, 1) * ds.n_units,
                "n_units": ds.n_units},
    )


def run_csv(path, out_dir=None, transform=None, **kw):
    """便捷入口：从 CSV 一路跑到报告。

    transform 默认 **False（不取对数）**。原因：
      乘性模型的因变量已经是 dlog(y)/dt，若再把丰度取对数，
      等于对 log 丰度再做一次对数增长率，量纲与模型不符。
      只有在用加性模型（作者 R 代码那种）时才应传 transform=True，
      因为它的状态量就是 log 丰度。
    早期版本无条件 transformed()，导致模型与数据尺度错配。
    """
    from .dataset import Dataset
    from .report import render

    ds = Dataset.from_csv(path)
    if transform:
        ds = ds.transformed()
    res = analyze(ds, **kw)
    out_dir = out_dir or "."
    import os
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    res.to_json(os.path.join(out_dir, base + "_network.json"))
    with open(os.path.join(out_dir, base + "_report.html"), "w", encoding="utf-8") as f:
        f.write(render(res))
    return res
