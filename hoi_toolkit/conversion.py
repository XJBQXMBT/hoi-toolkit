# -*- coding: utf-8 -*-
"""把估计出的有向超边（HOI 超网络）转成论文意义下的高阶交互有向图。

约定（必须在报告里显式说明）
----------------------------
* 2 体超边 ``tail=(a,) -> head=h``：编码为 1 阶交互 ``(a, h)``；
* 3 体超边 ``tail=(a,b) -> head=h``：编码为 2 阶交互 ``((a,b), h)``（主动形式：
  a,b 的组合作用于 h）。论文的严格定义要求 ``(a,b)`` 本身是图中的 1 阶交互，
  所以向下封闭会把 ``(a,b)`` 自动补为一条 1 阶交互（种子边，不对应额外估计）；
  ``a,b`` 按字符串字典序规范化，消除 tail 顺序的任意性；
* 多体（tail>=3）暂不编码，抛 ValueError（当前估计器默认 max_factors<=2）。

这种编码是“高阶超边 → HOI 有向图”的多种合法方案之一；它不改变原超边的有向性
（tail→head），但把无序的伙伴集合规范成一个有序的 1 阶交互对象。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple, Union

from .higher_order import HigherOrderDigraph

__all__ = ["hyperedges_to_higher_order_digraph"]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def hyperedges_to_higher_order_digraph(
    vertices: Sequence[Any],
    edges: Iterable[Any],
    *,
    sign_mode: str = "mixed",
    min_weight: float = 0.0,
    triple_form: str = "active",
) -> HigherOrderDigraph:
    """把有向超边列表转成 ``HigherOrderDigraph``。

    Parameters
    ----------
    vertices: 基础顶点（基础物种/对象）。
    edges: 每条含 ``tail``（序列）、``head``、可选 ``sign`` / ``weight``（dict 或 Edge 对象均可）。
    sign_mode: ``"mixed"``（sign!=0，默认）、``"pos"``（sign>0）、``"neg"``（sign<0）、``"all"``。
    min_weight: 过滤 ``weight < min_weight`` 的边（缺省 weight 视为 0）。
    triple_form: ``"active"``（唯一实现）：3 体超边编码为 ``((a,b), h)``。
    """
    if sign_mode not in ("mixed", "pos", "neg", "all"):
        raise ValueError("sign_mode 必须是 mixed/pos/neg/all")
    if triple_form != "active":
        raise ValueError("当前仅实现 triple_form='active'：((a,b), head)")

    verts = list(vertices)
    interactions: List[Any] = []
    for e in edges:
        tail = _get(e, "tail")
        head = _get(e, "head")
        if tail is None or head is None:
            raise ValueError("超边缺少 tail 或 head: %r" % (e,))
        tail = list(tail) if isinstance(tail, (list, tuple)) else [tail]
        sign = int(_get(e, "sign", 1) or 0)
        weight = float(_get(e, "weight", 0.0) or 0.0)
        if weight < min_weight:
            continue
        if sign_mode == "pos" and sign <= 0:
            continue
        if sign_mode == "neg" and sign >= 0:
            continue
        if sign_mode == "mixed" and sign == 0:
            continue
        if len(tail) == 1:
            interactions.append((tail[0], head))
        elif len(tail) == 2:
            a, b = sorted(tail, key=lambda x: str(x))
            interactions.append(((a, b), head))
        else:
            raise ValueError("暂不支持 %d 个伙伴的高阶超边: %r" % (len(tail), e))

    return HigherOrderDigraph(vertices=verts, interactions=interactions,
                              auto_close=True, validate=True)
