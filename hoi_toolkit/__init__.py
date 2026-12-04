# -*- coding: utf-8 -*-
"""hoi_toolkit —— 高阶相互作用超网络与路径同调工具包（零第三方依赖）。

最小用法
--------
    from hoi_toolkit import Dataset, analyze

    ds = Dataset.from_csv("your_data.csv").transformed()
    res = analyze(ds)
    res.to_json("network.json")

命令行
------
    python -m hoi_toolkit run --data your_data.csv --out results
    python -m hoi_toolkit intc       # 用内置六菌示例
    python -m hoi_toolkit benchmarks # 拓扑引擎自检
"""
from .dataset import Dataset
from .pipeline import analyze, run_csv, Result, Network
from .model import screen, to_edges, fit_species
from .intcomplex import IntComplex, leaves, boundary, weighted_trees
from .report import render
from .linalg import ridge, solve, rank, nullspace

__version__ = "0.2.0"

__all__ = [
    "Dataset", "analyze", "run_csv", "Result", "Network",
    "screen", "to_edges", "fit_species",
    "IntComplex", "leaves", "boundary", "weighted_trees", "render",
    "ridge", "solve", "rank", "nullspace",
]
