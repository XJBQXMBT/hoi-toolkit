# -*- coding: utf-8 -*-
"""hoi_toolkit 的最小测试集（不依赖 pytest，可直接运行）。

    python tests/test_toolkit.py
"""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hoi_toolkit import Dataset, analyze
from hoi_toolkit.intcomplex import IntComplex, boundary, leaves, drop_leaf
from hoi_toolkit.benchmarks import simplicial_betti, SPACES


def test_tree_ops():
    t = (("a", "b"), "c")
    assert leaves(t) == 3
    assert drop_leaf(t, 2) == ("a", "b")
    assert boundary(t) == {("b", "c"): 1, ("a", "c"): -1, ("a", "b"): 1}
    print("✓ 树的叶数/删叶/边界")


def test_intcomplex_triangle():
    """论文点名的三条边：应给出 β2 = 1。"""
    three = {("S5", "S4"): 0.0, ("S4", "S3"): 0.0, ("S5", "S3"): 0.0}
    b = IntComplex(three).betti()
    assert b[2] == 1, b
    assert b[1] == 1, b

    with_hoi = dict(three)
    with_hoi[(("S5", "S4"), "S3")] = 1.0
    b2 = IntComplex(with_hoi).betti()
    assert b2[2] == 0, b2
    print("✓ IntComplex：三条边 β2=1，加入三元项后归零")


def test_simplicial_benchmarks():
    for name, (faces, want) in SPACES.items():
        got, _ = simplicial_betti(faces, max_dim=3)
        t = tuple(got[d] for d in range(4))
        assert t == want, (name, t, want)
    print("✓ 6 个标准空间的单纯同调")


def test_dataset_roundtrip():
    ds = Dataset.from_matrix([[10, 20, 40], [5, 3, 1]], labels=["A", "B"])
    assert len(ds) == 2 and ds.times == [0, 1, 2]
    t = ds.transformed()
    assert min(min(r) for r in t.matrix) >= -1e-12
    # 减首点 + 整体平移后：每行首元素相同，且全矩阵最小值恰为 0
    assert abs(t.matrix[0][0] - t.matrix[1][0]) < 1e-12
    assert abs(min(min(r) for r in t.matrix)) < 1e-12
    print("✓ Dataset：构造与预处理")


def test_analyze_end_to_end():
    """两物种摆动数据：能跑通并产出结构化结果。"""
    mat = [
        [100, 180, 320, 560, 900, 1200, 1400, 1500, 1480, 1500],
        [100, 70, 45, 30, 22, 18, 16, 15, 15, 16],
    ]
    ds = Dataset.from_matrix(mat, labels=["A", "B"]).transformed()
    res = analyze(ds, max_factors=1, lam=1.0, min_effect=0.05)
    d = res.as_dict()
    assert d["n_edges"] >= 0
    assert set(d["networks"]) == {"pos", "neg", "mixed"}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     encoding="utf-8") as f:
        path = f.name
    try:
        res.to_json(path)
        back = json.load(open(path, encoding="utf-8"))
        assert back["labels"] == ["A", "B"]
    finally:
        os.unlink(path)
    print("✓ analyze：端到端 + JSON 序列化")


def test_feature_count():
    from hoi_toolkit.pipeline import feature_count
    assert feature_count(6, 1) == 5
    assert feature_count(6, 2) == 15
    assert feature_count(6, 3) == 25
    print("✓ 特征预算计数")


if __name__ == "__main__":
    test_tree_ops()
    test_intcomplex_triangle()
    test_simplicial_benchmarks()
    test_dataset_roundtrip()
    test_analyze_end_to_end()
    test_feature_count()
    print("\n全部通过")
