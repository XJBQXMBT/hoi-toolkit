# -*- coding: utf-8 -*-
"""命令行端到端测试（可直接运行 / pytest 收集）。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(args):
    return subprocess.run(
        [sys.executable, "-m", "hoi_toolkit"] + args,
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )


def test_primitive_demo_cli_json():
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "out.json")
        p = _run(["primitive", "--demo", "3.5", "--max-degree", "2",
                  "--generators", "--barcode-degree", "1", "--json", out])
        assert p.returncode == 0, p.stderr
        with open(out, encoding="utf-8") as f:
            data = json.load(f)
        assert data["order"] == 2
        assert data["field"] == "Fp" and data["prime"] == 1000003
        assert data["betti"] == {"0": 1, "1": 1, "2": 0}
        assert "1" in data["generators"]
        assert data["barcodes"]["1"][0]["birth"] == 1


def test_primitive_hyperedges_and_rational_cli():
    with tempfile.TemporaryDirectory() as td:
        edges = os.path.join(td, "edges.json")
        out = os.path.join(td, "q.json")
        with open(edges, "w", encoding="utf-8") as f:
            json.dump({
                "vertices": ["A", "B", "C", "D"],
                "edges": [
                    {"tail": ["A", "B"], "head": "C", "sign": 1, "weight": 0.9},
                    {"tail": ["C"], "head": "A", "sign": -1, "weight": 0.8},
                    {"tail": ["A"], "head": "B", "sign": 1, "weight": 0.7},
                ],
            }, f)
        p = _run(["primitive", "--hyperedges", edges, "--sign-mode", "pos",
                  "--max-degree", "2", "--field", "Q", "--json", out])
        assert p.returncode == 0, p.stderr
        with open(out, encoding="utf-8") as f:
            data = json.load(f)
        assert data["field"] == "Q" and data["prime"] is None
        assert data["hyperedges_options"]["sign_mode"] == "pos"
        # 平面图顶点: A,B,C,D,(A,B)；边: A→B 与 (A,B)→C，共 3 个弱连通分量
        assert data["betti"] == {"0": 3, "1": 0, "2": 0}


def test_primitive_cli_rejects_invalid_prime_and_conflict():
    p = _run(["primitive", "--demo", "3.5", "--max-degree", "1", "--prime", "4"])
    assert p.returncode != 0
    p2 = _run(["primitive", "--demo", "3.5", "--field", "Q", "--prime", "5"])
    assert p2.returncode != 0
    assert "--field Q" in (p2.stderr + p2.stdout)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("  PASS ", name)
    print("all CLI tests passed")
