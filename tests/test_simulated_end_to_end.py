# -*- coding: utf-8 -*-
"""模拟数据端到端回归测试（可直接运行 / pytest 收集）。"""
from __future__ import annotations

import importlib.util
import os
import sys


def _load_demo():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo, "examples", "simulated_end_to_end.py")
    spec = importlib.util.spec_from_file_location("simulated_end_to_end", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_simulated_end_to_end_recovery():
    mod = _load_demo()
    out = mod.main()
    assert len(out) == 6
    G_true, truth_set, est_set, bt, be, res = out
    assert truth_set == est_set, (truth_set, est_set)
    assert bt == be == {0: 1, 1: 1, 2: 0}
    assert res.n_edges == 6


if __name__ == "__main__":
    test_simulated_end_to_end_recovery()
    print("PASS test_simulated_end_to_end_recovery")
