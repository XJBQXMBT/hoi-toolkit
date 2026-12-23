# -*- coding: utf-8 -*-
"""MCP server 端到端测试（可直接运行 / pytest 收集）。

通过子进程启动 ``python -m hoi_toolkit.mcp_server``，向其 stdin 写入逐行
JSON-RPC 消息并解析 stdout 响应，验证协议、工具结果与错误处理。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import hoi_toolkit  # noqa: E402

TOOL_NAMES = [
    "validate_higher_order_digraph",
    "flatten_higher_order_digraph",
    "primitive_homology",
    "relative_homology",
    "skeleton_persistence",
    "hyperedges_homology",
]

DEMO_3_5 = {
    "vertices": [0, 1, 2],
    "interactions": [[0, 1], [1, 2], [2, 0], [0, [1, 2]]],
}
DEMO_3_5_SUB = {
    "vertices": [0, 1, 2],
    "interactions": [[0, 1], [1, 2], [0, [1, 2]]],
}
DEMO_7_2 = {
    "vertices": [1, 2, 3, 4],
    "interactions": [
        [1, 2], [2, 1], [4, 1], [3, 2],
        [[1, 2], 3], [[2, 1], 3], [[1, 2], 4], [[2, 1], 4],
    ],
}


def _session(messages, *, direct_script=False):
    """发送一组消息，返回 (按 id 索引的响应, 原始响应列表, stderr 文本)。"""
    if direct_script:
        cmd = [sys.executable, os.path.join(REPO, "hoi_toolkit", "mcp_server.py")]
    else:
        cmd = [sys.executable, "-m", "hoi_toolkit.mcp_server"]
    payload = "".join(
        json.dumps(m, ensure_ascii=False) + "\n" for m in messages).encode("utf-8")
    p = subprocess.run(cmd, input=payload, cwd=REPO, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=120)
    stderr = p.stderr.decode("utf-8", "replace")
    assert p.returncode == 0, "server exit=%r stderr=%s" % (p.returncode, stderr[:1000])
    lines = [ln for ln in p.stdout.decode("utf-8").splitlines() if ln.strip()]
    responses = [json.loads(ln) for ln in lines]
    by_id = {}
    for r in responses:
        by_id[r.get("id")] = r
    return by_id, responses, stderr


def _raw_session(raw_bytes, *, direct_script=False, timeout=60):
    if direct_script:
        cmd = [sys.executable, os.path.join(REPO, "hoi_toolkit", "mcp_server.py")]
    else:
        cmd = [sys.executable, "-m", "hoi_toolkit.mcp_server"]
    p = subprocess.run(cmd, input=raw_bytes, cwd=REPO, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=timeout)
    lines = [ln for ln in p.stdout.decode("utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines], p.returncode, p.stderr.decode("utf-8", "replace")


def _init(rid=1, version="2025-06-18"):
    return {
        "jsonrpc": "2.0", "id": rid, "method": "initialize",
        "params": {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": {"name": "hoi-test", "version": "0.1"},
        },
    }


def _call(tool, arguments, rid):
    return {
        "jsonrpc": "2.0", "id": rid, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }


def _payload(response):
    """断言工具成功并返回解析后的结果对象（同时核对 structuredContent）。"""
    assert "error" not in response, response
    result = response["result"]
    assert result["isError"] is False, result
    parsed = json.loads(result["content"][0]["text"])
    assert result["structuredContent"] == parsed
    return parsed


def _error_text(response):
    assert "error" not in response, response
    result = response["result"]
    assert result["isError"] is True, result
    return result["content"][0]["text"]


# ---------------------------------------------------------------------------
# 1. 协议握手、能力与工具清单
# ---------------------------------------------------------------------------

def test_handshake_tools_list_and_ping():
    messages = [
        _init(1, "2024-11-05"),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        # 不支持版本应回落到服务端最新支持版本
        _init(4, "1999-01-01"),
    ]
    by_id, responses, stderr = _session(messages)
    assert stderr.strip() == ""
    assert len(responses) == 4  # initialized 通知不产生响应

    init = by_id[1]["result"]
    assert init["protocolVersion"] == "2024-11-05"
    assert init["serverInfo"]["name"] == "hoi-toolkit"
    assert init["serverInfo"]["version"] == hoi_toolkit.__version__
    assert init["capabilities"]["tools"]["listChanged"] is False
    assert "GLMY" in init["instructions"]

    assert by_id[2]["result"] == {}
    tools = by_id[3]["result"]["tools"]
    assert [t["name"] for t in tools] == TOOL_NAMES
    for t in tools:
        assert len(t["description"]) > 30
        assert t["inputSchema"]["type"] == "object"
        assert t["annotations"]["readOnlyHint"] is True
    assert by_id[4]["result"]["protocolVersion"] == "2025-06-18"


# ---------------------------------------------------------------------------
# 2. 论文数值例与参数约束
# ---------------------------------------------------------------------------

def test_primitive_homology_and_relative_and_persistence():
    messages = [
        _init(),
        _call("primitive_homology",
              {"digraph": DEMO_3_5, "max_degree": 2, "with_generators": True}, 10),
        _call("primitive_homology",
              {"digraph": DEMO_3_5, "max_degree": 2, "field": "Q"}, 11),
        _call("primitive_homology",
              {"digraph": DEMO_3_5, "max_degree": 2, "field": "Q", "prime": 5}, 12),
        _call("primitive_homology",
              {"digraph": DEMO_3_5, "max_degree": 2, "prime": 4}, 13),
        _call("primitive_homology",
              {"digraph": DEMO_3_5, "max_degree": 99}, 14),
        _call("skeleton_persistence", {"digraph": DEMO_7_2, "degree": 1}, 20),
        _call("skeleton_persistence", {"digraph": DEMO_7_2, "degree": 0}, 21),
        _call("relative_homology",
              {"digraph": DEMO_3_5, "subgraph": DEMO_3_5_SUB, "max_degree": 2}, 30),
        _call("relative_homology",
              {"digraph": DEMO_3_5_SUB, "subgraph": DEMO_3_5, "max_degree": 2}, 31),
    ]
    by_id, _responses, stderr = _session(messages)
    assert "Traceback" not in stderr

    # 例 3.5：H_0=K, H_1=K，生成元为红三角三边之和
    p = _payload(by_id[10])
    assert p["field"] == "Fp" and p["prime"] == 1000003
    assert p["betti"] == {"0": 1, "1": 1, "2": 0}
    assert p["omega_dims"] == {"0": 4, "1": 4, "2": 0}
    assert p["betti_text"] == "β0=1 β1=1 β2=0"
    assert p["graph"]["order"] == 2
    gen1 = p["generators"]["1"]
    assert len(gen1) == 1 and len(gen1[0]) == 3
    gen_paths = {tuple(item["path"]) for item in gen1[0]}
    assert gen_paths == {(0, 1), (1, 2), (2, 0)}
    assert all(item["coef"] == 1 for item in gen1[0])
    assert "generators_text" in p and len(p["generators_text"]["1"]) == 1

    # Q 域精确计算，无 prime
    q = _payload(by_id[11])
    assert q["field"] == "Q" and q["prime"] is None
    assert q["betti"] == p["betti"]
    # Q 与 prime 冲突 / 合数 prime / 超范围 max_degree 均被拒绝
    assert "prime" in _error_text(by_id[12])
    assert "prime" in _error_text(by_id[13]).lower()
    assert "max_degree" in _error_text(by_id[14])

    # 例 7.2 持续条形码
    bar1 = _payload(by_id[20])
    assert bar1["barcode"] == "{ [1,∞], [2,∞]x2 }"
    assert {(b["birth"], b["death"]): b["multiplicity"] for b in bar1["bars"]} == {
        (1, None): 1, (2, None): 2}
    bar0 = _payload(by_id[21])
    assert bar0["barcode"] == "{ [0,∞], [0,1]x3, [1,2]x2 }"
    assert {(b["birth"], b["death"]): b["multiplicity"] for b in bar0["bars"]} == {
        (0, None): 1, (0, 1): 3, (1, 2): 2}

    # 例 6.2：H_n(G, G0) = {0: 0, 1: 1, 2: 0}
    rel = _payload(by_id[30])
    assert rel["betti"] == {"0": 0, "1": 1, "2": 0}
    assert rel["betti_text"] == "β0=0 β1=1 β2=0"
    assert "generators" not in rel
    assert "subgraph" in rel
    # 反向不构成子对象 → 工具错误
    assert "子高阶交互有向图" in _error_text(by_id[31])


# ---------------------------------------------------------------------------
# 3. 校验 / 展平 / 超边工具与输入错误
# ---------------------------------------------------------------------------

def test_validate_flatten_hyperedges_and_errors():
    hyper_args = {
        "vertices": ["A", "B", "C", "D"],
        "edges": [
            {"tail": ["A", "B"], "head": "C", "sign": 1, "weight": 0.9},
            {"tail": ["C"], "head": "A", "sign": -1, "weight": 0.8},
            {"tail": ["A"], "head": "B", "sign": 1, "weight": 0.7},
        ],
        "sign_mode": "pos",
        "max_degree": 2,
        "persistence_degree": 1,
        "return_graph": True,
    }
    messages = [
        _init(),
        _call("validate_higher_order_digraph", {"digraph": DEMO_3_5}, 40),
        _call("validate_higher_order_digraph",
              {"digraph": {"vertices": [0, 1, 2], "interactions": [[0, [1, 2]]]}}, 41),
        _call("validate_higher_order_digraph",
              {"digraph": {"vertices": [0, 1], "interactions": [[0, 0]]}}, 42),
        _call("flatten_higher_order_digraph", {"digraph": DEMO_3_5}, 50),
        _call("hyperedges_homology", hyper_args, 60),
        _call("hyperedges_homology",
              {"vertices": ["A"], "edges": [{"tail": [], "head": "A"}]}, 61),
        _call("hyperedges_homology",
              {"vertices": ["A", "B"], "edges": [{"tail": ["A"], "head": "B"}],
               "persistence_degree": 9}, 62),
        {"jsonrpc": "2.0", "id": 70, "method": "tools/call",
         "params": {"name": "no_such_tool", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 71, "method": "unknown/method"},
        {"jsonrpc": "2.0", "method": "notifications/cancelled",
         "params": {"requestId": 999}},
    ]
    by_id, _responses, stderr = _session(messages)
    assert "Traceback" not in stderr

    v = _payload(by_id[40])
    assert v["valid"] is True and v["order"] == 2
    assert v["input_downward_closed"] is True
    assert v["auto_closed_added_terms"] == 0
    assert v["levels"] == {"0": 3, "1": 3, "2": 1}
    assert v["flat_n_vertices"] == 4 and v["flat_n_edges"] == 4
    assert v["warnings"] == []

    v2 = _payload(by_id[41])
    assert v2["input_downward_closed"] is False
    assert v2["auto_closed_added_terms"] == 1
    assert v2["levels"] == {"0": 3, "1": 1, "2": 1}
    assert len(v2["warnings"]) == 1

    assert "非退化" in _error_text(by_id[42])

    flat = _payload(by_id[50])
    assert flat["n_vertices"] == 4 and flat["n_edges"] == 4
    # 原 1 阶交互 (1,2) 升格为展平图顶点，编码为嵌套数组
    assert [1, 2] in flat["vertices"]
    assert [[1, 2], 0] in flat["edges"] or [0, [1, 2]] in flat["edges"]

    he = _payload(by_id[60])
    assert he["betti"] == {"0": 3, "1": 0, "2": 0}
    assert he["encoding"]["sign_mode"] == "pos"
    assert he["encoding"]["bracketing"] == "left"
    assert he["persistence"]["degree"] == 1
    assert "barcode" in he["persistence"]
    gd = he["graph_definition"]
    assert gd["order"] == 2
    assert set(gd["vertices"]) == {"A", "B", "C", "D"}

    assert "tail" in _error_text(by_id[61])
    assert "persistence_degree" in _error_text(by_id[62])

    assert by_id[70]["error"]["code"] == -32602
    assert by_id[71]["error"]["code"] == -32601
    assert 999 not in by_id  # 通知无响应


def test_hyperedges_graph_roundtrip():
    """hyperedges_homology 返回的 graph_definition 可直接喂给 primitive_homology。"""
    edges = [
        {"tail": ["A", "B"], "head": "C", "sign": 1, "weight": 0.9},
        {"tail": ["C"], "head": "A", "sign": 1, "weight": 0.8},
        {"tail": ["A"], "head": "B", "sign": 1, "weight": 0.7},
    ]
    by_id, _, _ = _session([
        _init(),
        _call("hyperedges_homology",
              {"vertices": ["A", "B", "C"], "edges": edges, "max_degree": 2,
               "return_graph": True}, 1),
    ])
    gd = _payload(by_id[1])["graph_definition"]
    by_id2, _, _ = _session([
        _init(),
        _call("primitive_homology", {"digraph": gd, "max_degree": 2}, 2),
    ])
    p = _payload(by_id2[2])
    # 展平图：(A,B)→C→A→B 连成一条链，4 个顶点连通，无环
    assert p["betti"] == {"0": 1, "1": 0, "2": 0}
    assert p["betti_text"] == "β0=1 β1=0 β2=0"


# ---------------------------------------------------------------------------
# 4. 直接按脚本路径启动与协议层错误
# ---------------------------------------------------------------------------

def test_direct_script_launch_and_protocol_errors():
    by_id, _, stderr = _session([
        _init(),
        _call("primitive_homology", {"digraph": DEMO_3_5, "max_degree": 2}, 1),
        _call("validate_higher_order_digraph",
              {"digraph": {"vertices": [0, 1, 2], "interactions": [[0, [1, 2]]]}}, 2),
    ], direct_script=True)
    assert "Traceback" not in stderr
    assert _payload(by_id[1])["betti"] == {"0": 1, "1": 1, "2": 0}
    assert _payload(by_id[2])["auto_closed_added_terms"] == 1

    # 直接喂原始字节：坏 JSON 行 → -32700；批量数组 → -32600；随后正常 ping 仍应工作
    raw = (
        b'this is not json\n'
        + json.dumps([{"jsonrpc": "2.0", "id": 1, "method": "ping"}]).encode("utf-8") + b"\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode("utf-8") + b"\n"
    )
    responses, code, stderr = _raw_session(raw)
    assert code == 0, stderr
    assert "Traceback" not in stderr
    assert len(responses) == 3
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["error"]["code"] == -32600
    assert responses[2]["result"] == {}


if __name__ == "__main__":
    _t0 = time.perf_counter()
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("  PASS ", _name)
    print("all MCP tests passed (%.2fs)" % (time.perf_counter() - _t0))
