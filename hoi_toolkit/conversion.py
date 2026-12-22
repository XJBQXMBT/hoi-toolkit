# -*- coding: utf-8 -*-
"""把估计出的有向超边（HOI 超网络）转成论文意义下的高阶交互有向图。

约定（必须在报告里显式说明）
----------------------------
* 2 体超边 ``tail=(a,) -> head=h``：编码为 1 阶交互 ``(a, h)``；
* 3 体超边 ``tail=(a,b) -> head=h``：编码为 2 阶交互 ``((a,b), h)``（主动形式：
  a,b 的组合作用于 h）。论文的严格定义要求 ``(a,b)`` 本身是图中的 1 阶交互，
  所以向下封闭会把 ``(a,b)`` 自动补为一条 1 阶交互（种子边，不对应额外估计）；
  ``a,b`` 按字符串字典序规范化，消除 tail 顺序的任意性；
* m 体超边（``len(tail)=m``，m>=2）：按从左到右的规范化嵌套
  ``((((a1,a2),a3),...), am) -> h``，交互阶为 m。不同括号方式给出不同的
  高阶交互有向图、可能得到不同同调，本函数固定采用“左结合、伙伴按字符串序”的约定；
* 也可以直接传入已按自己的括号约定编码好的嵌套交互（``tail`` 长度为 1 且
  元素本身是正阶交互/嵌套结构），本函数不会重复排序。

注意：这种编码是“高阶超边 → HOI 有向图”的多种合法方案之一；它不改变原超边的有向性
（tail→head），但把无序的伙伴集合规范成一个有序的嵌套交互对象。做跨数据集比较时
应固定 ``bracketing`` 约定，并做编码敏感性分析。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple, Union

from .higher_order import HigherOrderDigraph

__all__ = ["hyperedges_to_higher_order_digraph"]


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _nested_left_assoc(partners: Sequence[Any], head: Any) -> Any:
    """把 m 个伙伴按给定顺序左结合嵌套，再作用于 head。

    m=1 -> (a1, head)（1 阶）；m=2 -> ((a1,a2), head)（2 阶）；
    m=3 -> (((a1,a2),a3), head)（3 阶）。
    """
    if len(partners) == 1:
        return (partners[0], head)
    acc: Any = (partners[0], partners[1])
    for x in partners[2:]:
        acc = (acc, x)
    return (acc, head)


def hyperedges_to_higher_order_digraph(
    vertices: Sequence[Any],
    edges: Iterable[Any],
    *,
    sign_mode: str = "mixed",
    min_weight: float = 0.0,
    triple_form: str = "active",
    bracketing: str = "left",
) -> HigherOrderDigraph:
    """把有向超边列表转成 ``HigherOrderDigraph``。

    Parameters
    ----------
    vertices: 基础顶点（基础物种/对象）。
    edges: 每条含 ``tail``（序列）、``head``、可选 ``sign`` / ``weight``（dict 或 Edge 对象均可）。
    sign_mode: ``"mixed"``（sign!=0，默认）、``"pos"``（sign>0）、``"neg"``（sign<0）、``"all"``。
    min_weight: 过滤 ``weight < min_weight`` 的边（缺省 weight 视为 0）。
    triple_form: ``"active"``（当前唯一实现）：伙伴集合先组合，再作用于 head。
    bracketing: ``"left"``（默认）：m>=3 时按左结合嵌套；``"right"``：右结合嵌套。
    """
    if sign_mode not in ("mixed", "pos", "neg", "all"):
        raise ValueError("sign_mode 必须是 mixed/pos/neg/all")
    if triple_form != "active":
        raise ValueError("当前仅实现 triple_form='active'")
    if bracketing not in ("left", "right"):
        raise ValueError("bracketing 必须是 'left' 或 'right'")

    verts = list(vertices)
    interactions: List[Any] = []
    for e in edges:
        tail = _get(e, "tail")
        head = _get(e, "head")
        if tail is None or head is None:
            raise ValueError("超边缺少 tail 或 head: %r" % (e,))
        tail_list = list(tail) if isinstance(tail, (list, tuple)) else [tail]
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
        if len(tail_list) == 1 and isinstance(tail_list[0], (tuple, list)):
            # 已经是嵌套交互对象：原样作为“伙伴交互”作用于 head
            interactions.append((tail_list[0], head))
            continue
        partners = sorted(tail_list, key=lambda x: str(x))
        if bracketing == "right" and len(partners) >= 2:
            acc: Any = (partners[-2], partners[-1])
            for x in reversed(partners[:-2]):
                acc = (x, acc)
            interactions.append((acc, head))
        else:
            interactions.append(_nested_left_assoc(partners, head))

    return HigherOrderDigraph(vertices=verts, interactions=interactions,
                              auto_close=True, validate=True)
