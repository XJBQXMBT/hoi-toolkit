# -*- coding: utf-8 -*-
"""hoi_toolkit 的 MCP（Model Context Protocol）服务器。

纯标准库实现，通过 stdio 与 AI 客户端通信（JSON-RPC 2.0，一行一条 JSON 消息，
UTF-8 编码）。启动方式：

* ``python -m hoi_toolkit.mcp_server``（安装后也可用 ``hoi-mcp``）
* ``python <repo>/hoi_toolkit/mcp_server.py``（不安装、直接指向脚本路径）

暴露的只读工具
--------------
* ``validate_higher_order_digraph`` 校验 / 描述高阶交互有向图
* ``flatten_higher_order_digraph``  返回关联展平有向图 D(G)
* ``primitive_homology``            原始 GLMY 同调（F_p 或 Q），可选生成元
* ``relative_homology``             相对同调 H_n(G, G0)
* ``skeleton_persistence``          骨架过滤持续条形码（交互阶持续同调）
* ``hyperedges_homology``           有向超边 → HOI 有向图 → 同调 / 持续条形码

注意：``stdout`` 专用于 JSON-RPC 协议，本模块不向 ``stdout`` 打印任何日志。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ""):  # 直接按脚本路径运行
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from hoi_toolkit import __version__
    from hoi_toolkit.conversion import hyperedges_to_higher_order_digraph
    from hoi_toolkit.higher_order import HigherOrderDigraph, interaction_order, _normalize_term
    from hoi_toolkit.primitive_glmy import (
        DEFAULT_MAX_PATHS,
        DEFAULT_PRIME,
        ComputationLimitError,
        primitive_homology,
        relative_homology,
        skeleton_persistence,
        format_barcode,
    )
else:
    from . import __version__
    from .conversion import hyperedges_to_higher_order_digraph
    from .higher_order import HigherOrderDigraph, interaction_order, _normalize_term
    from .primitive_glmy import (
        DEFAULT_MAX_PATHS,
        DEFAULT_PRIME,
        ComputationLimitError,
        primitive_homology,
        relative_homology,
        skeleton_persistence,
        format_barcode,
    )

SERVER_NAME = "hoi-toolkit"
SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
LATEST_PROTOCOL_VERSION = "2025-06-18"
MAX_DEGREE_LIMIT = 6
MAX_PATHS_LIMIT = 2_000_000
DEFAULT_MAX_PATHS_LIMIT = max(DEFAULT_MAX_PATHS, 1)

_READ_ONLY_ANNOTATIONS = {
    "readOnlyHint": True,
    "idempotentHint": True,
    "openWorldHint": False,
}

_SERVER_INSTRUCTIONS = (
    "hoi_toolkit：精确计算高阶交互有向图（higher-order interaction digraph, HOI digraph）"
    "的原始 GLMY 同调、相对同调与骨架过滤持续条形码。图输入格式为 "
    "{\"vertices\": [基础顶点...], \"interactions\": [交互项...]}；交互项是基础顶点或递归二元数组 "
    "[source, target]，例如 [\"A\", [\"B\", \"C\"]] 表示 A→(B→C)，[[\"A\", \"B\"], \"C\"] 表示 (A→B)→C。"
    "缺省子交互会自动补齐（向下封闭）。不熟悉图结构时先调用 validate_higher_order_digraph；"
    "有向超边数据（tail→head）直接用 hyperedges_homology。系数域 field=\"Fp\"（默认快）"
    "或 \"Q\"（精确特征 0，较慢）。路径数随 max_degree 指数增长，用 max_paths 控制预算。"
)


# ---------------------------------------------------------------------------
# 错误类型与参数解析
# ---------------------------------------------------------------------------

class ToolInputError(ValueError):
    """工具参数不合法（作为 isError 工具结果返回给 AI）。"""


def _normalize_key(raw: Any, key: str) -> Any:
    try:
        return _normalize_term(raw)
    except (ValueError, TypeError) as exc:
        raise ToolInputError("交互项不合法: %s" % exc)


def _split_graph_data(raw: Any, key: str = "digraph") -> Tuple[List[Any], List[Any]]:
    if isinstance(raw, Mapping):
        vertices = raw.get("vertices", [])
        interactions = raw.get("interactions", [])
        if not isinstance(vertices, (list, tuple)):
            raise ToolInputError("%s.vertices 必须是数组" % key)
        if not isinstance(interactions, (list, tuple)):
            raise ToolInputError("%s.interactions 必须是数组" % key)
        return list(vertices), list(interactions)
    if isinstance(raw, (list, tuple)):
        return [], list(raw)
    raise ToolInputError(
        "%s 必须是对象 {\"vertices\": [...], \"interactions\": [...]} 或交互项数组，收到 %r"
        % (key, type(raw).__name__))


def _build_graph(raw: Any, key: str = "digraph") -> HigherOrderDigraph:
    vertices, interactions = _split_graph_data(raw, key)
    try:
        return HigherOrderDigraph(
            vertices=vertices, interactions=interactions, auto_close=True, validate=True)
    except (ValueError, TypeError) as exc:
        raise ToolInputError("无效的高阶交互有向图（%s）：%s" % (key, exc))


def _read_digraph_arg(args: Mapping[str, Any], key: str = "digraph") -> HigherOrderDigraph:
    if key not in args:
        raise ToolInputError("缺少必填参数 %s" % key)
    return _build_graph(args.get(key), key)


def _int_arg(args: Mapping[str, Any], key: str, default: int, minimum: int, maximum: int) -> int:
    value = args.get(key, default)
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolInputError("参数 %s 必须是整数，收到 %r" % (key, value))
    if value < minimum or value > maximum:
        raise ToolInputError("参数 %s 必须在 [%d, %d] 内，收到 %d" % (key, minimum, maximum, value))
    return int(value)


def _bool_arg(args: Mapping[str, Any], key: str, default: bool = False) -> bool:
    value = args.get(key, default)
    if value is None:
        value = default
    if not isinstance(value, bool):
        raise ToolInputError("参数 %s 必须是布尔值 true/false，收到 %r" % (key, value))
    return value


def _field_args(args: Mapping[str, Any]) -> Tuple[str, int, Optional[int]]:
    """返回 ``(field, 库调用用 prime, 展示用 prime)``。"""
    field = args.get("field", "Fp")
    if field is None:
        field = "Fp"
    if not isinstance(field, str) or field not in ("Fp", "Q"):
        raise ToolInputError("参数 field 必须是 \"Fp\" 或 \"Q\"，收到 %r" % (field,))
    prime = args.get("prime")
    if field == "Q":
        if prime is not None:
            raise ToolInputError("field=\"Q\" 时不能指定 prime（有理数域没有模数）")
        return "Q", DEFAULT_PRIME, None
    if prime is None:
        prime = DEFAULT_PRIME
    if isinstance(prime, bool) or not isinstance(prime, int):
        raise ToolInputError("参数 prime 必须是整数素数，收到 %r" % (prime,))
    if prime < 2:
        raise ToolInputError("参数 prime 必须是 >= 2 的素数，收到 %d" % prime)
    return "Fp", prime, prime


def _homology_options(args: Mapping[str, Any]) -> Dict[str, Any]:
    max_degree = _int_arg(args, "max_degree", 2, 1, MAX_DEGREE_LIMIT)
    max_paths = _int_arg(args, "max_paths", DEFAULT_MAX_PATHS_LIMIT, 1, MAX_PATHS_LIMIT)
    field, lib_prime, display_prime = _field_args(args)
    return {
        "max_degree": max_degree,
        "max_paths": max_paths,
        "field": field,
        "lib_prime": lib_prime,
        "prime": display_prime,
        "with_generators": _bool_arg(args, "with_generators", False),
    }


# ---------------------------------------------------------------------------
# 结果格式化
# ---------------------------------------------------------------------------

def _encode_term(term: Any) -> Any:
    if isinstance(term, tuple):
        return [_encode_term(term[0]), _encode_term(term[1])]
    if isinstance(term, list):
        return [_encode_term(x) for x in term]
    return term


def _format_term(term: Any) -> str:
    if isinstance(term, tuple):
        return "(" + ", ".join(_format_term(x) for x in term) + ")"
    return str(term)


def _format_path(path: Sequence[Any]) -> str:
    return "(" + ", ".join(_format_term(x) for x in path) + ")"


def _chain_text(chain: Mapping[Tuple[Any, ...], Any]) -> str:
    parts: List[str] = []
    for path, coef in chain.items():
        ps = _format_path(path)
        parts.append(ps if coef == 1 else "%s·%s" % (coef, ps))
    return " + ".join(parts)


def _betti_text(betti: Mapping[int, int]) -> str:
    return " ".join("β%d=%d" % (k, betti[k]) for k in sorted(betti))


def _graph_brief(G: HigherOrderDigraph) -> Dict[str, Any]:
    return {
        "order": G.order,
        "n_base_vertices": len(G.vertices),
        "n_interactions": len(G.interactions),
        "levels": {str(p): len(G.levels[p]) for p in sorted(G.levels)},
    }


def _homology_payload(
    G: HigherOrderDigraph,
    res: Any,
    opts: Mapping[str, Any],
    with_generators: bool,
) -> Dict[str, Any]:
    data = res.to_dict()
    data["field"] = opts["field"]
    data["prime"] = opts["prime"]
    data["betti_text"] = _betti_text(res.betti)
    data["graph"] = _graph_brief(G)
    if with_generators:
        data["generators_text"] = {
            str(n): [_chain_text(ch) for ch in chains]
            for n, chains in sorted(res.generators.items()) if chains
        }
    else:
        data.pop("generators", None)
    data["note"] = (
        "betti 为 H_0..H_max_degree 的 Betti 数；omega_dims 为各维原始链空间 Ω_n 维数；"
        "path_counts 为允许路径数；generators 中路径用递归数组表示（若路径元素是交互顶点则嵌套数组）。"
        "max_degree 为截断次数，超过则未计算。"
    )
    return data


def _persistence_payload(
    G: HigherOrderDigraph, degree: int, opts: Mapping[str, Any]
) -> Dict[str, Any]:
    bars = skeleton_persistence(
        G, degree=degree, prime=opts["lib_prime"],
        max_paths=opts["max_paths"], field=opts["field"])
    return {
        "degree": degree,
        "field": opts["field"],
        "prime": opts["prime"],
        "order": G.order,
        "n_levels": G.order + 1,
        "barcode": format_barcode(bars),
        "bars": bars,
        "note": "birth/death 是骨架层级（交互阶截断层号，0..order）；death=null 表示 +∞（存活到最高层）。",
    }


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------

def _tool_validate(args: Mapping[str, Any]) -> Dict[str, Any]:
    if "digraph" not in args:
        raise ToolInputError("缺少必填参数 digraph")
    vertices, interactions = _split_graph_data(args.get("digraph"), "digraph")

    declared = set()
    try:
        for v in vertices:
            declared.add(_normalize_key(v, "digraph"))
        for t in interactions:
            declared.add(_normalize_key(t, "digraph"))
    except ToolInputError:
        raise
    except (ValueError, TypeError) as exc:
        raise ToolInputError("交互项不合法: %s" % exc)

    try:
        G = HigherOrderDigraph(
            vertices=vertices, interactions=interactions, auto_close=False, validate=True)
        input_closed = True
    except ValueError:
        try:
            G = HigherOrderDigraph(
                vertices=vertices, interactions=interactions, auto_close=True, validate=True)
        except (ValueError, TypeError) as exc:
            raise ToolInputError("无效的高阶交互有向图：%s" % exc)
        input_closed = False

    missing_positive = sorted(
        (t for t in (G.terms - declared) if isinstance(t, tuple)),
        key=lambda t: (interaction_order(t), repr(t)),
    )
    added = len(missing_positive)
    D = G.flatten()
    warnings: List[str] = []
    if not input_closed:
        warnings.append(
            "输入未严格向下封闭；已自动补齐 %d 个正阶子交互（如研究要求显式闭合，请在 interactions 中列出它们）。"
            % added)
    return {
        "valid": True,
        "order": G.order,
        "n_base_vertices": len(G.vertices),
        "base_vertices": [_encode_term(v) for v in G.vertices],
        "n_interactions": len(G.interactions),
        "levels": {str(p): len(G.levels[p]) for p in sorted(G.levels)},
        "input_downward_closed": input_closed,
        "auto_closed_added_terms": added,
        "flat_n_vertices": len(D.vertices),
        "flat_n_edges": len(D.edges),
        "warnings": warnings,
        "note": "levels[\"p\"] 是 p 阶交互数；n_interactions 是所有正阶（>=1）交互数；order 是最高阶。",
    }


def _tool_flatten(args: Mapping[str, Any]) -> Dict[str, Any]:
    G = _read_digraph_arg(args, "digraph")
    D = G.flatten()
    return {
        "order": G.order,
        "n_vertices": len(D.vertices),
        "n_edges": len(D.edges),
        "vertices": [_encode_term(v) for v in D.vertices],
        "edges": [[_encode_term(a), _encode_term(b)] for a, b in D.edges],
        "note": (
            "关联展平有向图 D(G)：每条正阶交互成为一条有向边，凡作为源或靶出现过的交互升格为顶点。"
            "顶点/边端点若为数组，表示一个高阶交互（递归二元组 [source, target]）。"
        ),
    }


def _tool_primitive_homology(args: Mapping[str, Any]) -> Dict[str, Any]:
    G = _read_digraph_arg(args, "digraph")
    opts = _homology_options(args)
    res = primitive_homology(
        G, max_degree=opts["max_degree"], prime=opts["lib_prime"],
        max_paths=opts["max_paths"], with_generators=opts["with_generators"],
        field=opts["field"])
    return _homology_payload(G, res, opts, opts["with_generators"])


def _tool_relative_homology(args: Mapping[str, Any]) -> Dict[str, Any]:
    G = _read_digraph_arg(args, "digraph")
    if "subgraph" not in args:
        raise ToolInputError("缺少必填参数 subgraph")
    G0 = _read_digraph_arg(args, "subgraph")
    opts = _homology_options(args)
    if not G0.is_subobject_of(G):
        raise ToolInputError(
            "subgraph 不是 digraph 的子高阶交互有向图：subgraph 的每个交互都必须在 digraph 中（逐层包含）。")
    res = relative_homology(
        G, G0, max_degree=opts["max_degree"], prime=opts["lib_prime"],
        max_paths=opts["max_paths"], field=opts["field"])
    data = res.to_dict()
    data["field"] = opts["field"]
    data["prime"] = opts["prime"]
    data["betti_text"] = _betti_text(res.betti)
    data["graph"] = _graph_brief(G)
    data["subgraph"] = _graph_brief(G0)
    data.pop("generators", None)
    data["note"] = (
        "相对同调 H_n(G, G0) 来自商链复形 Ω_n(G)/Ω_n(G0)（论文定义 6.1 / 命题 6.3）；"
        "omega_dims 为商链维数 dim Ω_n(G) - dim Ω_n(G0)。当前仅返回 Betti 数，不返回代表闭链。"
    )
    return data


def _tool_skeleton_persistence(args: Mapping[str, Any]) -> Dict[str, Any]:
    G = _read_digraph_arg(args, "digraph")
    opts = _homology_options(args)
    degree = _int_arg(args, "degree", 1, 0, MAX_DEGREE_LIMIT)
    return _persistence_payload(G, degree, opts)


def _tool_hyperedges_homology(args: Mapping[str, Any]) -> Dict[str, Any]:
    vertices = args.get("vertices")
    if not isinstance(vertices, list):
        raise ToolInputError("vertices 必须是数组（基础顶点列表）")
    edges = args.get("edges")
    if not isinstance(edges, list):
        raise ToolInputError("edges 必须是数组（有向超边对象列表）")
    sign_mode = args.get("sign_mode", "mixed") or "mixed"
    bracketing = args.get("bracketing", "left") or "left"
    min_weight = args.get("min_weight", 0.0)
    if min_weight is None:
        min_weight = 0.0
    if isinstance(min_weight, bool) or not isinstance(min_weight, (int, float)):
        raise ToolInputError("参数 min_weight 必须是数字")
    cleaned: List[Dict[str, Any]] = []
    for i, e in enumerate(edges):
        if not isinstance(e, Mapping):
            raise ToolInputError("edges[%d] 必须是对象 {tail, head, sign?, weight?}" % i)
        if "tail" not in e or "head" not in e:
            raise ToolInputError("edges[%d] 缺少 tail 或 head" % i)
        tail = e.get("tail")
        tail_list = list(tail) if isinstance(tail, (list, tuple)) else [tail]
        if not tail_list:
            raise ToolInputError("edges[%d].tail 不能为空列表" % i)
        cleaned.append({
            "tail": tail_list,
            "head": e.get("head"),
            "sign": e.get("sign", 1),
            "weight": e.get("weight", 0.0),
        })
    try:
        G = hyperedges_to_higher_order_digraph(
            vertices, cleaned, sign_mode=sign_mode, min_weight=float(min_weight),
            bracketing=bracketing)
    except (ValueError, TypeError, IndexError) as exc:
        raise ToolInputError("超边编码失败：%s" % exc)

    opts = _homology_options(args)
    res = primitive_homology(
        G, max_degree=opts["max_degree"], prime=opts["lib_prime"],
        max_paths=opts["max_paths"], with_generators=opts["with_generators"],
        field=opts["field"])
    out = _homology_payload(G, res, opts, opts["with_generators"])
    out["encoding"] = {
        "sign_mode": sign_mode,
        "min_weight": float(min_weight),
        "bracketing": bracketing,
        "triple_form": "active",
    }
    out["encoding_note"] = (
        "2 体超边 tail=[a]→head=h 编码为 1 阶交互 (a,h)；3 体 tail=[a,b]→head=h 编码为 "
        "2 阶交互 ((a,b),h)（自动补 (a,b) 种子边）；更多伙伴按字符串序排序后按 bracketing 嵌套。"
        "不同 bracketing 可能给出不同同调结果，跨数据集比较须固定约定。"
    )
    pdeg = args.get("persistence_degree")
    if pdeg is not None:
        if isinstance(pdeg, bool) or not isinstance(pdeg, int) or not (0 <= pdeg <= MAX_DEGREE_LIMIT):
            raise ToolInputError(
                "参数 persistence_degree 必须是 0..%d 的整数，收到 %r" % (MAX_DEGREE_LIMIT, pdeg))
        out["persistence"] = _persistence_payload(G, pdeg, opts)
    if _bool_arg(args, "return_graph", False):
        out["graph_definition"] = G.to_dict()
    return out


_HANDLERS: Dict[str, Callable[[Mapping[str, Any]], Dict[str, Any]]] = {
    "validate_higher_order_digraph": _tool_validate,
    "flatten_higher_order_digraph": _tool_flatten,
    "primitive_homology": _tool_primitive_homology,
    "relative_homology": _tool_relative_homology,
    "skeleton_persistence": _tool_skeleton_persistence,
    "hyperedges_homology": _tool_hyperedges_homology,
}


# ---------------------------------------------------------------------------
# 工具描述（MCP tools/list）
# ---------------------------------------------------------------------------

def _digraph_schema(description: Optional[str] = None) -> Dict[str, Any]:
    return {
        "type": "object",
        "description": description or (
            "高阶交互有向图 G。interactions 的元素是基础顶点或递归二元数组 [source, target]，"
            "表示 source→target；例如 [\"A\", [\"B\", \"C\"]] 表示 A 作用于 (B→C)，"
            "[[\"A\", \"B\"], \"C\"] 表示 (A→B) 作用于 C。缺省子交互会自动补齐（向下封闭）。"
            "也接受直接传入交互项数组。"
        ),
        "properties": {
            "vertices": {
                "type": "array",
                "description": "基础顶点（0 阶交互），字符串或数字；缺省时从交互项叶子自动收集",
            },
            "interactions": {
                "type": "array",
                "description": "交互项列表：0 阶顶点或嵌套二元数组 [source, target]",
            },
        },
    }


def _homology_props() -> Dict[str, Any]:
    return {
        "max_degree": {
            "type": "integer", "minimum": 1, "maximum": MAX_DEGREE_LIMIT, "default": 2,
            "description": "计算 H_0..H_max_degree；路径数随次数指数增长，建议 1–4",
        },
        "field": {
            "type": "string", "enum": ["Fp", "Q"], "default": "Fp",
            "description": "系数域：Fp 素域（默认，快）；Q 精确有理数域（特征 0，较慢，适合小/中规模与核对挠元）",
        },
        "prime": {
            "type": "integer", "minimum": 2,
            "description": "field=Fp 的素数模数，默认 1000003（需为素数且 < 2^64）；field=Q 时不要传",
        },
        "max_paths": {
            "type": "integer", "minimum": 1, "maximum": MAX_PATHS_LIMIT, "default": DEFAULT_MAX_PATHS_LIMIT,
            "description": "任一维允许路径数预算，超过则返回错误（防止组合爆炸卡死）",
        },
    }


def _with_generators_prop() -> Dict[str, Any]:
    return {
        "with_generators": {
            "type": "boolean", "default": False,
            "description": "是否返回各维同调群的生成元（代表闭链，路径为线性组合）",
        },
    }


_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "validate_higher_order_digraph",
        "title": "校验高阶交互有向图",
        "description": (
            "校验并描述高阶交互有向图 G：检查递归项合法性、非退化（源≠靶）、向下封闭"
            "（报告输入是否已严格闭合、自动补齐了多少正阶子交互），返回阶数 order、"
            "各阶交互数量、基础顶点、关联展平图 D(G) 的顶点/边数。只读、确定性。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"digraph": _digraph_schema()},
            "required": ["digraph"],
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "flatten_higher_order_digraph",
        "title": "展平为普通有向图 D(G)",
        "description": (
            "返回关联展平有向图 D(G)（论文定义 3.7）：每条正阶交互变为一条有向边；"
            "凡作为源或靶出现过的正阶交互升格为顶点（以递归数组表示）。用于可视化或检查结构。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"digraph": _digraph_schema()},
            "required": ["digraph"],
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "primitive_homology",
        "title": "原始 GLMY 同调 H_n(G)",
        "description": (
            "计算高阶交互有向图的原始 GLMY 同调 H_n(G) := H_n(D(G))（论文 Dong–Zhong–Li）。"
            "返回各维 Betti 数（betti，键为次数字符串）、Ω_n 维数、允许路径数；"
            "with_generators=true 时可返回各维生成元（代表闭链）及可读文本。"
            "field=\"Fp\" 默认在素域精确计算；\"Q\" 在有理数域精确计算特征 0。零浮点误差。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "digraph": _digraph_schema(),
                **_homology_props(),
                **_with_generators_prop(),
            },
            "required": ["digraph"],
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "relative_homology",
        "title": "相对同调 H_n(G, G0)",
        "description": (
            "计算相对同调 H_n(G, G0)（论文定义 6.1 / 命题 6.3），subgraph 必须是 digraph 的"
            "子高阶交互有向图（逐层包含）。返回相对 Betti 数、商链空间维数、路径数；"
            "可用于切除定理、子结构相对拓扑等验证。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "digraph": _digraph_schema(),
                "subgraph": _digraph_schema(
                    "作为子对象的 G0：每个交互都必须在 digraph 中（HigherOrderDigraph 子对象）"),
                **_homology_props(),
            },
            "required": ["digraph", "subgraph"],
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "skeleton_persistence",
        "title": "骨架过滤持续条形码",
        "description": (
            "计算骨架过滤 D^(0)(G) ⊆ D^(1)(G) ⊆ … ⊆ D^(order)(G) 在给定维数 degree 上的"
            "持续同调条形码（论文第 7 节，交互阶持续同调）：返回 bars（birth、death=null 表示 +∞、"
            "multiplicity）与格式化字符串 barcode。例如论文例 7.2 的 H_1 条形码为 "
            "{[1,∞], [2,∞]x2}。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "digraph": _digraph_schema(),
                "degree": {
                    "type": "integer", "minimum": 0, "maximum": MAX_DEGREE_LIMIT, "default": 1,
                    "description": "同调维数 k（默认 1，即 H_1 的一维闭链）；H_0 用 0",
                },
                **_homology_props(),
            },
            "required": ["digraph"],
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
    {
        "name": "hyperedges_homology",
        "title": "有向超边 → HOI 图 → 同调",
        "description": (
            "一步完成：有向超边列表（每条 {tail:[...], head, sign?, weight?}，tail→head）"
            "→ 按固定约定编码为高阶交互有向图 → 计算原始 GLMY 同调；可选 persistence_degree "
            "同时算骨架持续条形码，return_graph=true 返回规范化图定义（可再喂给其他工具）。"
            "编码约定：2 体→1 阶 (a,h)；3 体 (a,b)→h→2 阶 ((a,b),h)（自动补 (a,b) 种子边）。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "vertices": {
                    "type": "array",
                    "description": "基础顶点列表（物种/对象名）",
                },
                "edges": {
                    "type": "array",
                    "description": "有向超边对象列表：{tail: [来源...], head: 靶, sign: -1/0/1(默认1), weight: 数字(默认0)}",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tail": {"type": "array", "description": "作用来源列表（非空）"},
                            "head": {"description": "被作用的对象"},
                            "sign": {"type": "integer", "description": "符号：1 正 / -1 负 / 0 忽略，默认 1"},
                            "weight": {"type": "number", "description": "权重，默认 0"},
                        },
                        "required": ["tail", "head"],
                    },
                },
                "sign_mode": {
                    "type": "string", "enum": ["mixed", "pos", "neg", "all"], "default": "mixed",
                    "description": "筛选：mixed=sign≠0（默认）；pos=sign>0；neg=sign<0；all=不过滤符号",
                },
                "min_weight": {
                    "type": "number", "default": 0.0,
                    "description": "丢弃 weight < min_weight 的超边",
                },
                "bracketing": {
                    "type": "string", "enum": ["left", "right"], "default": "left",
                    "description": "3 体及以上超边的伙伴嵌套约定（不同约定可能改变同调，需固定比较）",
                },
                **_homology_props(),
                **_with_generators_prop(),
                "persistence_degree": {
                    "type": "integer", "minimum": 0, "maximum": MAX_DEGREE_LIMIT,
                    "description": "可选：同时计算该维数的骨架过滤持续条形码（如 1 表示 H_1）",
                },
                "return_graph": {
                    "type": "boolean", "default": False,
                    "description": "是否在结果中附带编码后的 HOI 图定义 graph_definition",
                },
            },
            "required": ["vertices", "edges"],
        },
        "annotations": dict(_READ_ONLY_ANNOTATIONS),
    },
]


# ---------------------------------------------------------------------------
# JSON-RPC / MCP 处理
# ---------------------------------------------------------------------------

def _result(msg_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _make_tool_response(value: Any, is_error: bool = False) -> Dict[str, Any]:
    if is_error:
        text = str(value)
        return {
            "content": [{"type": "text", "text": text}],
            "isError": True,
        }
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2)
    except (TypeError, ValueError) as exc:  # 理论上不应发生：所有结果都手工转成 JSON 安全类型
        return {
            "content": [{"type": "text", "text": "Internal serialization error: %s" % exc}],
            "isError": True,
        }
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": value,
        "isError": False,
    }


class McpServer:
    """无状态 MCP 服务器（tools 能力）。"""

    def __init__(self) -> None:
        self.tools = _TOOLS
        self.handlers = _HANDLERS

    # ---- 协议方法 ----
    def _initialize(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        requested = params.get("protocolVersion") if isinstance(params, Mapping) else None
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else LATEST_PROTOCOL_VERSION
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {
                "name": SERVER_NAME,
                "title": "hoi_toolkit — 高阶交互有向图的原始 GLMY 同调",
                "version": __version__,
            },
            "instructions": _SERVER_INSTRUCTIONS,
        }

    def _call_tool(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str):
            raise _RpcError(-32602, "Invalid params: tools/call 需要字符串参数 name")
        handler = self.handlers.get(name)
        if handler is None:
            raise _RpcError(-32602, "Unknown tool: %s" % name)
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise _RpcError(-32602, "Invalid params: tools/call 的 arguments 必须是对象")
        try:
            payload = handler(arguments)
        except (ToolInputError, ComputationLimitError, ValueError, TypeError, KeyError) as exc:
            return _make_tool_response("Error: %s" % exc, is_error=True)
        except Exception as exc:  # pragma: no cover - 防护性
            traceback.print_exc(file=sys.stderr)
            return _make_tool_response(
                "Internal error (%s): %s" % (type(exc).__name__, exc), is_error=True)
        return _make_tool_response(payload)

    def handle(self, message: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(message, dict):
            return _error(None, -32600, "Invalid Request: 消息必须是 JSON 对象（不支持批量）")
        has_id = "id" in message
        msg_id = message.get("id")
        method = message.get("method")
        if not isinstance(method, str):
            if not has_id:
                return None
            return _error(msg_id, -32600, "Invalid Request: 缺少字符串 method")
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if not has_id:
                return None
            return _error(msg_id, -32602, "Invalid params: params 必须是对象")

        # 通知（无 id）：不需要响应
        if method == "notifications/initialized":
            return None
        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tools}
            elif method == "tools/call":
                result = self._call_tool(params)
            else:
                if not has_id:
                    return None
                return _error(msg_id, -32601, "Method not found: %s" % method)
        except _RpcError as exc:
            if not has_id:
                return None
            return _error(msg_id, exc.code, exc.message)
        except Exception as exc:  # pragma: no cover - 防护性
            traceback.print_exc(file=sys.stderr)
            if not has_id:
                return None
            return _error(msg_id, -32603, "Internal error: %s" % exc)
        if not has_id:
            return None
        return _result(msg_id, result)


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)


# ---------------------------------------------------------------------------
# stdio 传输循环
# ---------------------------------------------------------------------------

def serve_stdio(stdin: Any = None, stdout: Any = None, server: Optional[McpServer] = None) -> int:
    """在给定流上运行 MCP stdio 循环；返回进程退出码。"""
    server = server or McpServer()
    inp = stdin if stdin is not None else getattr(sys.stdin, "buffer", sys.stdin)
    out = stdout if stdout is not None else getattr(sys.stdout, "buffer", sys.stdout)

    def write(obj: Mapping[str, Any]) -> None:
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            out.write(data.encode("utf-8"))
        except TypeError:
            out.write(data)
        out.flush()

    while True:
        try:
            raw = inp.readline()
        except KeyboardInterrupt:
            break
        if not raw:
            break
        if isinstance(raw, bytes):
            line = raw.decode("utf-8", errors="replace").strip()
        else:
            line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            write(_error(None, -32700, "Parse error"))
            continue
        try:
            response = server.handle(msg)
        except Exception as exc:  # pragma: no cover - 防护性
            traceback.print_exc(file=sys.stderr)
            write(_error(None, -32603, "Internal error: %s" % exc))
            continue
        if response is not None:
            write(response)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hoi-mcp",
        description="hoi_toolkit MCP server（stdio，零第三方依赖；供 Claude Desktop / Cursor / WorkBuddy 等 AI 客户端调用）",
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.parse_args(argv)
    try:
        return serve_stdio()
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
