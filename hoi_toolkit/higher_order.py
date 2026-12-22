# -*- coding: utf-8 -*-
"""高阶交互有向图（higher-order interaction digraph, HOI digraph）。

对应论文 *Primitive GLMY Homology of Higher-Order Interaction Digraphs*
（Dong–Zhong–Li）第 3 节：

* 0 阶交互 = 基础顶点；
* n 阶交互 = 有序对 ``(sigma_t, sigma_s)``，t + s = n - 1，非退化（源 != 靶）；
* 高阶交互有向图 G 带严格向下封闭条件：每个交互的源、靶也必须在 G 中；
* 关联展平有向图 D(G)：把“作为源或靶出现过的正阶交互”提升为顶点，
  每条正阶交互变成一条从源指向靶的有向边。

记号约定
--------
交互项用 Python 原生结构表示：

* 基础顶点：任意**非 tuple** 的可哈希对象（int / str / ...）；
* 正阶交互：二元组 ``(source, target)``，可递归嵌套，例如 ``(0, (1, 2))``。

这样与仓库已有 ``intcomplex`` 的树记号兼容（根节点即有序对）。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "HigherOrderDigraph",
    "FlatDigraph",
    "BoxVertex",
    "box_product",
    "one_step_homotopy_witness",
    "interaction_order",
    "subterms",
    "is_subobject",
    "is_induced_subobject",
    "validate_digraph_map",
    "is_digraph_map",
    "is_strict_homomorphism",
    "strict_homomorphism_from_vertices",
]


# ---------------------------------------------------------------------------
# 交互项基础工具
# ---------------------------------------------------------------------------

def _normalize_term(term: Any) -> Any:
    """把 list/tuple 形式的交互递归规范成 tuple；基础顶点保持原样。"""
    if isinstance(term, list):
        if len(term) != 2:
            raise ValueError("正阶交互必须是二元组 (source, target)，收到 %r" % (term,))
        return (_normalize_term(term[0]), _normalize_term(term[1]))
    if isinstance(term, tuple):
        if len(term) != 2:
            raise ValueError("正阶交互必须是二元组 (source, target)，收到长度 %d 的 tuple" % len(term))
        return (_normalize_term(term[0]), _normalize_term(term[1]))
    return term


def _check_atom(atom: Any) -> None:
    if isinstance(atom, (tuple, list)):
        raise ValueError("基础顶点不能是 tuple/list（避免与交互项歧义）: %r" % (atom,))
    try:
        hash(atom)
    except TypeError as exc:
        raise ValueError("顶点必须可哈希: %r" % (atom,)) from exc


def interaction_order(term: Any) -> int:
    """交互阶：基础顶点为 0；``(a, b)`` 的阶为 order(a) + order(b) + 1。"""
    t = _normalize_term(term)
    if not isinstance(t, tuple):
        return 0
    return interaction_order(t[0]) + interaction_order(t[1]) + 1


def subterms(term: Any) -> FrozenSet[Any]:
    """返回一个交互项的全部子交互（含自身）。"""
    out = set()
    stack = [_normalize_term(term)]
    while stack:
        t = stack.pop()
        if t in out:
            continue
        out.add(t)
        if isinstance(t, tuple):
            stack.append(t[0])
            stack.append(t[1])
    return frozenset(out)


def _check_nondegenerate(term: Any) -> None:
    """每个正阶子交互必须源 != 靶。"""
    stack = [_normalize_term(term)]
    while stack:
        t = stack.pop()
        if isinstance(t, tuple):
            if t[0] == t[1]:
                raise ValueError("高阶交互要求非退化：源与靶相同 (%r)" % (t,))
            stack.append(t[0])
            stack.append(t[1])


# ---------------------------------------------------------------------------
# 高阶交互有向图
# ---------------------------------------------------------------------------

class HigherOrderDigraph:
    """有限高阶交互有向图 G。

    Parameters
    ----------
    vertices:
        基础顶点（0 阶交互）集合。可省略，交互项中出现的基础顶点会自动补入 G^0。
    interactions:
        交互项（可含顶点或嵌套二元组）。默认会自动补齐所有子交互（向下封闭）。
    auto_close:
        True（默认）时自动把所有子交互加入 G；False 时只收给定项，并校验向下封闭。
    validate:
        构造后是否立即校验。

    Examples
    --------
    论文例 3.5::

        >>> G = HigherOrderDigraph(vertices=[0, 1, 2],
        ...                        interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2))])
        >>> G.order
        2
        >>> G.levels[2] == frozenset({(0, (1, 2))})
        True
    """

    def __init__(
        self,
        vertices: Iterable[Any] = (),
        interactions: Iterable[Any] = (),
        *,
        auto_close: bool = True,
        validate: bool = True,
    ) -> None:
        vertex_order: List[Any] = []

        def add_atom(v: Any) -> None:
            _check_atom(v)
            if v not in seen_atoms:
                seen_atoms.add(v)
                vertex_order.append(v)

        seen_atoms = set()
        for v in vertices:
            add_atom(v)

        terms = set(seen_atoms)
        stack: List[Any] = []
        for raw in interactions:
            t = _normalize_term(raw)
            if not isinstance(t, tuple):
                add_atom(t)
                terms.add(t)
                continue
            _check_nondegenerate(t)
            if t not in terms:
                terms.add(t)
                if auto_close:
                    stack.append(t)
            # 递归收集基础顶点，保证顺序稳定
            local = [t]
            while local:
                x = local.pop()
                if isinstance(x, tuple):
                    local.append(x[1])
                    local.append(x[0])
                else:
                    add_atom(x)

        if auto_close:
            while stack:
                t = stack.pop()
                if isinstance(t, tuple):
                    for child in (t[0], t[1]):
                        if child not in terms:
                            terms.add(child)
                            if isinstance(child, tuple):
                                stack.append(child)

        self._terms: FrozenSet[Any] = frozenset(terms)
        self._base_vertices: Tuple[Any, ...] = tuple(vertex_order)
        self._levels: Dict[int, FrozenSet[Any]] = self._compute_levels(self._terms)
        if validate:
            self.validate()

    # ----------------------------------------------------------- 构造/校验
    @staticmethod
    def _compute_levels(terms: FrozenSet[Any]) -> Dict[int, FrozenSet[Any]]:
        buckets: Dict[int, set] = defaultdict(set)
        for t in terms:
            buckets[interaction_order(t)].add(t)
        if not buckets:
            return {0: frozenset()}
        top = max(buckets)
        return {p: frozenset(buckets.get(p, ())) for p in range(top + 1)}

    @classmethod
    def from_terms(cls, terms: Iterable[Any], *, auto_close: bool = True, validate: bool = True) -> "HigherOrderDigraph":
        """从任意混合的项集合构造（基础顶点与交互项混在一起即可）。

        排序使用 ``(interaction_order, repr)``，保证同一个项集合在不同进程/哈希种子下
        得到相同的顶点顺序与展平图顺序（可复现性）。
        """
        ordered = sorted({_normalize_term(t) for t in terms},
                         key=lambda t: (interaction_order(t), repr(t)))
        verts: List[Any] = []
        inters: List[Any] = []
        for nt in ordered:
            if isinstance(nt, tuple):
                inters.append(nt)
            else:
                verts.append(nt)
        return cls(vertices=verts, interactions=inters, auto_close=auto_close, validate=validate)

    def validate(self) -> bool:
        """校验语法、非退化与严格向下封闭；失败抛 ValueError。"""
        terms = self._terms
        for t in terms:
            if isinstance(t, tuple):
                if len(t) != 2:
                    raise ValueError("非法交互项: %r" % (t,))
                if t[0] == t[1]:
                    raise ValueError("非退化条件失败: %r" % (t,))
                if t[0] not in terms or t[1] not in terms:
                    raise ValueError("向下封闭条件失败: %r 的源或靶不在 G 中" % (t,))
            else:
                _check_atom(t)
        if set(self._levels.get(0, frozenset())) != set(self._base_vertices):
            raise ValueError("0 阶交互集合与基础顶点集不一致")
        return True

    # ----------------------------------------------------------- 基本属性
    @property
    def terms(self) -> FrozenSet[Any]:
        """G 中全部交互项（含 0 阶顶点）。"""
        return self._terms

    @property
    def vertices(self) -> Tuple[Any, ...]:
        """基础顶点 G^0（保持给定/首次出现顺序）。"""
        return self._base_vertices

    @property
    def base_vertices(self) -> Tuple[Any, ...]:
        return self._base_vertices

    @property
    def levels(self) -> Dict[int, FrozenSet[Any]]:
        """``{p: G^p}``，p 从 0 到阶数。"""
        return self._levels

    @property
    def interactions(self) -> FrozenSet[Any]:
        """全部正阶交互（阶 >= 1）。"""
        return frozenset(t for t in self._terms if isinstance(t, tuple))

    @property
    def order(self) -> int:
        """图的阶（最高非空层级）；没有交互时为 0。"""
        return max(self._levels) if self._levels else 0

    def degree_terms(self, p: int) -> FrozenSet[Any]:
        return self._levels.get(p, frozenset())

    def is_positive_order(self, p: int) -> bool:
        return bool(self._levels.get(p))

    def _sorted_interactions(self) -> List[Tuple[Any, Any]]:
        return sorted(self.interactions, key=lambda t: (interaction_order(t), repr(t)))

    def skeleton(self, p: int) -> "HigherOrderDigraph":
        """p-骨架 G^(p) = 所有阶 <= p 的交互。"""
        if p >= self.order:
            return self
        selected = [t for t in self.interactions if interaction_order(t) <= p]
        return HigherOrderDigraph(
            vertices=self._base_vertices,
            interactions=selected,
            auto_close=False,
            validate=True,
        )

    def skeletons(self) -> List["HigherOrderDigraph"]:
        return [self.skeleton(p) for p in range(self.order + 1)]

    # ----------------------------------------------------------- 展平
    def flat_vertices(self) -> Tuple[Any, ...]:
        """关联展平有向图的顶点集 V_G。

        V_G = G^0 ∪ {正阶交互 σ : σ 是 G 中某个交互的源或靶}。
        """
        used = set()
        for a, b in self._sorted_interactions():
            if isinstance(a, tuple):
                used.add(a)
            if isinstance(b, tuple):
                used.add(b)
        ordered_used = sorted(used, key=lambda t: (interaction_order(t), repr(t)))
        return tuple(self._base_vertices) + tuple(ordered_used)

    def flat_edges(self) -> Tuple[Tuple[Any, Any], ...]:
        """关联展平有向图的边集 E_G = 全部正阶交互，按（阶, 表示）排序。"""
        return tuple(self._sorted_interactions())

    def flatten(self) -> "FlatDigraph":
        """返回关联展平有向图 D(G)（定义 3.7）。"""
        return FlatDigraph(self.flat_vertices(), self.flat_edges())

    def filtration_flat(self, p: int) -> "FlatDigraph":
        """骨架过滤在固定展平图内的第 p 层 D^(p)(G)（第 7 节）。

        注意与 ``self.skeleton(p).flatten()`` 的区别：这里顶点集为
        ``{v in V_G : ord(v) <= p}``（V_G 为完整 G 的展平顶点集），
        所以 1 阶交互即使作为 2 阶边的端点，也会在 p=1 层先以孤立顶点出现。
        """
        full = self.flatten()
        v_keep = []
        base_set = set(self._base_vertices)
        for v in full.vertices:
            if v in base_set or interaction_order(v) <= p:
                v_keep.append(v)
        vset = set(v_keep)
        e_keep = tuple((a, b) for (a, b) in full.edges if interaction_order((a, b)) <= p)
        return FlatDigraph(v_keep, e_keep)

    # ----------------------------------------------------------- 子对象
    def is_subobject_of(self, ambient: "HigherOrderDigraph") -> bool:
        """G ⊆ ambient（逐层包含）。"""
        return self._terms.issubset(ambient._terms)

    def is_induced_subobject_of(self, ambient: "HigherOrderDigraph") -> bool:
        """G ⊑ ambient：子对象且对 ambient 中的交互满足诱导封闭。"""
        if not self.is_subobject_of(ambient):
            return False
        for t in ambient.interactions:
            a, b = t
            if a in self._terms and b in self._terms and t not in self._terms:
                return False
        return True

    # ----------------------------------------------------------- 序列化
    def to_dict(self) -> Dict[str, Any]:
        def enc(t: Any) -> Any:
            return [enc(t[0]), enc(t[1])] if isinstance(t, tuple) else t

        return {
            "vertices": list(self._base_vertices),
            "interactions": [enc(t) for t in self._sorted_interactions()],
            "order": self.order,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "HigherOrderDigraph":
        """从 ``to_dict()`` 的结果（或交互列表）构造。

        接受 ``{"vertices": [...], "interactions": [...]}``，也接受直接给出的交互项列表
        （基础顶点自动从叶子收集）。
        """
        if isinstance(data, Mapping):
            return cls(vertices=data.get("vertices", ()), interactions=data.get("interactions", ()))
        if isinstance(data, (list, tuple)):
            return cls(interactions=data)
        raise TypeError("from_dict 需要 dict 或交互列表，收到 %r" % (type(data).__name__,))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HigherOrderDigraph):
            return NotImplemented
        return self._terms == other._terms

    def __hash__(self) -> int:
        return hash(self._terms)

    def __repr__(self) -> str:
        return "HigherOrderDigraph(order=%d, vertices=%r, #interactions=%d)" % (
            self.order, list(self._base_vertices), len(self.interactions))


# ---------------------------------------------------------------------------
# 展平有向图 D(G)
# ---------------------------------------------------------------------------

class FlatDigraph:
    """普通有向图（D(G) 的落点），边由顶点对给出。

    注意：在 D(G) 中顶点可以是交互项（嵌套 tuple），因此边的端点允许是 tuple。
    """

    def __init__(self, vertices: Iterable[Any], edges: Iterable[Tuple[Any, Any]]) -> None:
        verts = tuple(vertices)
        if len(set(verts)) != len(verts):
            raise ValueError("FlatDigraph 顶点列表中不得有重复项")
        dedup: List[Tuple[Any, Any]] = []
        seen_edges = set()
        for edge in edges:
            try:
                a, b = edge
            except (TypeError, ValueError) as exc:
                raise ValueError("边必须是二元组 (a, b)，收到 %r" % (edge,)) from exc
            key = (a, b)
            if key not in seen_edges:
                seen_edges.add(key)
                dedup.append(key)
        self.vertices: Tuple[Any, ...] = verts
        self.edges: Tuple[Tuple[Any, Any], ...] = tuple(dedup)
        vset = set(self.vertices)
        for a, b in self.edges:
            if a not in vset or b not in vset:
                raise ValueError("边 (%r, %r) 的端点不在顶点集中" % (a, b))
        self._vset = frozenset(self.vertices)
        self._eset = frozenset(self.edges)
        out: Dict[Any, List[Any]] = {v: [] for v in self.vertices}
        inc: Dict[Any, List[Any]] = {v: [] for v in self.vertices}
        for a, b in self.edges:
            out[a].append(b)
            inc[b].append(a)
        self._out = {k: tuple(v) for k, v in out.items()}
        self._in = {k: tuple(v) for k, v in inc.items()}

    def has_edge(self, u: Any, v: Any) -> bool:
        return (u, v) in self._eset

    def out_neighbors(self, u: Any) -> Tuple[Any, ...]:
        return self._out.get(u, ())

    def in_neighbors(self, v: Any) -> Tuple[Any, ...]:
        return self._in.get(v, ())

    def to_dot(self, name: str = "D") -> str:
        def lab(x: Any) -> str:
            return repr(x).replace('"', '\\"')

        lines = ["digraph %s {" % name]
        for v in self.vertices:
            lines.append('  "%s";' % lab(v))
        for a, b in self.edges:
            lines.append('  "%s" -> "%s";' % (lab(a), lab(b)))
        lines.append("}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return "FlatDigraph(#vertices=%d, #edges=%d)" % (len(self.vertices), len(self.edges))


# ---------------------------------------------------------------------------
# 态射与同态（定义 3.9 / 3.10）
# ---------------------------------------------------------------------------

def _normalize_mapping(mapping: Mapping[Any, Any]) -> Dict[Any, Any]:
    out: Dict[Any, Any] = {}
    for k, v in mapping.items():
        nk = _normalize_term(k)
        nv = _normalize_term(v)
        out[nk] = nv
    return out


def validate_digraph_map(
    G: HigherOrderDigraph,
    H: HigherOrderDigraph,
    mapping: Mapping[Any, Any],
    *,
    strict: bool = False,
) -> Dict[Any, Any]:
    """校验映射 f: V_G -> V_H 是否为交互有向图映射（strict=False）或同态（strict=True）。

    * 一般映射（定义 3.9）：每条交互 σ=(σ_t, σ_s) 满足
        - f(σ_t) != f(σ_s) => (f(σ_t), f(σ_s)) ∈ E_H 且 f(σ) = (f(σ_t), f(σ_s));
        - f(σ_t) == f(σ_s) => f(σ) = f(σ_t).
    * 严格同态（定义 3.10）：每条交互 σ 都保持为交互 f(σ)=(f(σ_t),f(σ_s)) ∈ E_H，
      从而自动保持交互阶 f(G^p) ⊆ H^p。

    为使检查可执行，mapping 需覆盖 G 的全部项（顶点与正阶交互）。基础顶点必须映到 H 的基础顶点。
    返回规范化后的映射；失败抛 ValueError。
    """
    f = _normalize_mapping(mapping)
    missing = [t for t in G.terms if t not in f]
    if missing:
        raise ValueError("映射未定义在以下项上: %r" % (missing[:5],))
    extra = [t for t in f if t not in G.terms]
    if extra:
        raise ValueError("映射包含不在定义域中的项: %r" % (extra[:5],))

    h_vertices = set(H.vertices)
    h_terms = H.terms
    for t, img in f.items():
        if img not in h_terms:
            raise ValueError("f(%r)=%r 不在目标图的交互项中" % (t, img))
        if not isinstance(t, tuple) and img not in h_vertices:
            raise ValueError("基础顶点 %r 必须映到基础顶点，得到 %r" % (t, img))

    for t in G.interactions:
        a, b = t
        fa, fb = f[a], f[b]
        if strict:
            if fa == fb:
                raise ValueError("严格同态不能把交互坍缩: %r 的源靶都映到 %r" % (t, fa))
            if (fa, fb) not in h_terms:
                raise ValueError("f(%r→%r)=(%r,%r) 不是目标图中的交互" % (a, b, fa, fb))
            if f[t] != (fa, fb):
                raise ValueError("严格同态要求 f((%r,%r))=(f(%r),f(%r))，但实际为 %r" % (a, b, a, b, f[t]))
            if interaction_order(f[t]) != interaction_order(t):
                raise ValueError("严格同态必须保持交互阶: %r -> %r" % (t, f[t]))
        else:
            if fa != fb:
                if (fa, fb) not in h_terms:
                    raise ValueError("一般映射要求 (f(σ_t),f(σ_s))=(%r,%r) 是目标图交互" % (fa, fb))
                if f[t] != (fa, fb):
                    raise ValueError("一般映射要求 f(σ)=(f(σ_t),f(σ_s))，但 %r -> %r" % (t, f[t]))
            else:
                if f[t] != fa:
                    raise ValueError("当 f(σ_t)=f(σ_s)=%r 时要求 f(σ)=%r，但得到 %r" % (fa, fa, f[t]))
    return f


def is_digraph_map(G: HigherOrderDigraph, H: HigherOrderDigraph, mapping: Mapping[Any, Any]) -> bool:
    try:
        validate_digraph_map(G, H, mapping, strict=False)
        return True
    except ValueError:
        return False


def is_strict_homomorphism(G: HigherOrderDigraph, H: HigherOrderDigraph, mapping: Mapping[Any, Any]) -> bool:
    try:
        validate_digraph_map(G, H, mapping, strict=True)
        return True
    except ValueError:
        return False


def strict_homomorphism_from_vertices(
    G: HigherOrderDigraph,
    H: HigherOrderDigraph,
    vertex_mapping: Mapping[Any, Any],
) -> Dict[Any, Any]:
    """由基础顶点映射递归延拓出严格同态 f(σ_t,σ_s)=(fσ_t,fσ_s)，并校验。

    若某个交互的像不在 H 中会抛 ValueError。
    """
    vm = _normalize_mapping(vertex_mapping)

    def extend(t: Any) -> Any:
        if not isinstance(t, tuple):
            if t not in vm:
                raise ValueError("映射未定义在顶点 %r 上" % (t,))
            return vm[t]
        return (extend(t[0]), extend(t[1]))

    full = {t: extend(t) for t in G.terms}
    return validate_digraph_map(G, H, full, strict=True)


# ---------------------------------------------------------------------------
# 盒积 G ⊠ I_n 与单步 H-同伦（定义 3.13–3.18）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BoxVertex:
    """盒积中的基础顶点 (v, i)。用独立类避免与交互二元组 (source, target) 混淆。"""

    term: Any
    pos: int

    def __repr__(self) -> str:
        return "(%r,%d)" % (self.term, self.pos)


def box_product(G: HigherOrderDigraph, n: int, *, orientation: str = "forward") -> HigherOrderDigraph:
    """高阶交互有向图与线有向图 I_n 的盒积 G ⊠ I_n（定义 3.13）。

    线有向图 I_n 顶点 {0,...,n}，每个 i 取 i→i+1（forward）或 i+1→i（backward）之一；
    论文允许每个 i 独立选择方向，本实现通过 orientation 统一选择（单步同伦时两者都试）。
    """
    if n < 0:
        raise ValueError("n 必须 >= 0")
    if orientation not in ("forward", "backward"):
        raise ValueError("orientation 只能是 forward / backward")

    def embed(term: Any, i: int) -> Any:
        if isinstance(term, tuple):
            return (embed(term[0], i), embed(term[1], i))
        return BoxVertex(term, i)

    vertices = [BoxVertex(v, i) for v in G.vertices for i in range(n + 1)]
    interactions: List[Any] = []

    # 类型一：每个交互顶点 α ∈ V_G 与 I_n 的每条边 i→i'： (α,i) → (α,i')
    for alpha in G.flat_vertices():
        for i in range(n):
            a = embed(alpha, i)
            b = embed(alpha, i + 1)
            interactions.append((a, b) if orientation == "forward" else (b, a))

    # 类型二：每条交互 σ=(σ_t,σ_s) ∈ E_G 与每个 i： (σ_t,i) → (σ_s,i)
    for sigma in G.interactions:
        st, ss = sigma
        for i in range(n + 1):
            interactions.append((embed(st, i), embed(ss, i)))

    return HigherOrderDigraph(vertices=vertices, interactions=interactions,
                              auto_close=True, validate=True)


def one_step_homotopy_witness(
    G: HigherOrderDigraph,
    H: HigherOrderDigraph,
    f_mapping: Mapping[Any, Any],
    g_mapping: Mapping[Any, Any],
) -> Optional[Dict[Any, Any]]:
    """寻找从严格同态 f 到 g 的单步 H-同伦 F : G ⊠ I_1 → H（定义 3.16/3.18）。

    严格同态 F 由基础顶点映射唯一决定：F(v,0)=f(v)，F(v,1)=g(v)。
    本函数分别尝试 I_1 的 forward/backward 两种定向，返回满足条件的完整映射；
    若不存在单步 H-同伦返回 None（不排除多步 H-同伦）。
    """
    f = validate_digraph_map(G, H, f_mapping, strict=True)
    g = validate_digraph_map(G, H, g_mapping, strict=True)
    for orientation in ("forward", "backward"):
        box = box_product(G, 1, orientation=orientation)
        vmap = {}
        for v in G.vertices:
            vmap[BoxVertex(v, 0)] = f[v]
            vmap[BoxVertex(v, 1)] = g[v]
        try:
            F = strict_homomorphism_from_vertices(box, H, vmap)
            return F
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# 模块级便捷包装
# ---------------------------------------------------------------------------

def is_subobject(sub: HigherOrderDigraph, ambient: HigherOrderDigraph) -> bool:
    return sub.is_subobject_of(ambient)


def is_induced_subobject(sub: HigherOrderDigraph, ambient: HigherOrderDigraph) -> bool:
    return sub.is_induced_subobject_of(ambient)


if __name__ == "__main__":  # pragma: no cover
    G = HigherOrderDigraph(vertices=[0, 1, 2],
                           interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2))])
    print(G)
    print("levels:", {p: sorted(v, key=repr) for p, v in G.levels.items()})
    print(G.flatten())
