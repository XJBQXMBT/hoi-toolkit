# -*- coding: utf-8 -*-
"""hoi_toolkit —— 高阶相互作用超网络与路径同调工具包（零第三方依赖）。

最小用法
--------
    from hoi_toolkit import Dataset, analyze

    ds = Dataset.from_csv("your_data.csv").transformed()
    res = analyze(ds)
    res.to_json("network.json")

高阶交互有向图 + 原始 GLMY 同调（论文 Dong–Zhong–Li）：

    from hoi_toolkit import HigherOrderDigraph, primitive_homology

    G = HigherOrderDigraph(
        vertices=[0, 1, 2],
        interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2))],
    )
    res = primitive_homology(G, max_degree=2)
    print(res.betti)          # {0: 1, 1: 1, 2: 0}

命令行
------
    python -m hoi_toolkit run --data your_data.csv --out results
    python -m hoi_toolkit intc          # 用内置六菌示例
    python -m hoi_toolkit benchmarks    # 拓扑引擎自检
    python -m hoi_toolkit primitive --demo 7.2 --barcode-degree 1
"""
from .dataset import Dataset
from .pipeline import analyze, run_csv, Result, Network
from .model import screen, to_edges, fit_species
from .intcomplex import IntComplex, leaves, boundary, weighted_trees
from .report import render
from .linalg import ridge, solve, rank, nullspace

# ---- 0.3–0.5：高阶交互有向图 + 原始 GLMY 同调 ----
from .higher_order import (
    HigherOrderDigraph,
    FlatDigraph,
    BoxVertex,
    box_product,
    one_step_homotopy_witness,
    interaction_order,
    subterms,
    is_subobject,
    is_induced_subobject,
    validate_digraph_map,
    is_digraph_map,
    is_strict_homomorphism,
    strict_homomorphism_from_vertices,
)
from .primitive_glmy import (
    ComputationLimitError,
    HomologyResult,
    InducedHomologyMap,
    PrimitivePathComplex,
    primitive_homology,
    regular_homology,
    relative_homology,
    regular_relative_homology,
    skeleton_persistence,
    skeleton_rank_invariant,
    barcode_rank_invariant,
    format_barcode,
    induced_chain_map,
    induced_homology_map,
    mayer_vietoris_conditions,
)
from .paper_examples import (
    example_3_5,
    example_6_2_pair,
    example_6_9_excision,
    example_7_2,
)
from .conversion import hyperedges_to_higher_order_digraph

# ---- 0.8：KG 链接预测的多视角局部路径同调特征族 ----
from .kg_features import (
    extract_multiview_features,
    feature_groups,
    local_subgraph,
    assign_filtration_weights,
    path_laplacian_spectrum,
    intcomplex_view,
    hypergraph_view,
    persistence_vectorization,
    multiresolution_view,
    pph_view,
    subgraph_cache_key,
    select_interactions_v2,
    intcomplex_view_v2,
    hypergraph_view_v2,
)

__version__ = "0.9.0"

__all__ = [
    # 数据/估计/旧拓扑接口
    "Dataset", "analyze", "run_csv", "Result", "Network",
    "screen", "to_edges", "fit_species",
    "IntComplex", "leaves", "boundary", "weighted_trees", "render",
    "ridge", "solve", "rank", "nullspace",
    # 高阶交互有向图
    "HigherOrderDigraph", "FlatDigraph", "BoxVertex", "box_product",
    "one_step_homotopy_witness",
    "interaction_order", "subterms",
    "is_subobject", "is_induced_subobject",
    "validate_digraph_map", "is_digraph_map",
    "is_strict_homomorphism", "strict_homomorphism_from_vertices",
    # 原始 GLMY 同调
    "ComputationLimitError", "HomologyResult", "InducedHomologyMap",
    "PrimitivePathComplex",
    "primitive_homology", "regular_homology",
    "relative_homology", "regular_relative_homology",
    "skeleton_persistence", "skeleton_rank_invariant", "barcode_rank_invariant",
    "format_barcode",
    "induced_chain_map", "induced_homology_map", "mayer_vietoris_conditions",
    # 论文示例
    "example_3_5", "example_6_2_pair", "example_6_9_excision", "example_7_2",
    # 超边 -> HOI 有向图
    "hyperedges_to_higher_order_digraph",
    # KG 多视角局部路径同调特征族
    "extract_multiview_features", "feature_groups", "local_subgraph",
    "assign_filtration_weights", "path_laplacian_spectrum",
    "intcomplex_view", "hypergraph_view", "persistence_vectorization",
    "multiresolution_view", "pph_view", "subgraph_cache_key",
    "select_interactions_v2", "intcomplex_view_v2", "hypergraph_view_v2",
]
