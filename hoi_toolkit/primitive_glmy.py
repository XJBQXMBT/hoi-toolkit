# -*- coding: utf-8 -*-
"""高阶交互有向图的原始 GLMY 同调计算（稀疏精确实现，支持 F_p 与 Q）。

实现论文 *Primitive GLMY Homology of Higher-Order Interaction Digraphs*
（Jinke Dong, Linan Zhong, Jingyan Li）：

* 原始（非正则）路径链复形：保留全部允许路径；``Ω_n = {u ∈ A_n | ∂u ∈ A_{n-1}}``；
* ``H_n = ker ∂_n / im ∂_{n+1}``，系数可取素域 ``F_p``（默认，快）或有理数域 ``Q``
  （精确特征 0，用于核对挠元影响；小/中等规模适用）；
* 由高阶交互有向图 ``G`` 出发：``H_n(G) := H_n(D(G))``，其中 ``D(G)`` 为关联展平有向图；
* 相对同调 ``H_n(G, G0)``（``G0`` 为子高阶交互有向图）；
* 骨架过滤的交互阶持续同调条形码与秩不变量（定义 7.1、例 7.2）。

算法说明
--------
1. **``Ω_n`` 是线性核，不是逐条路径筛选**：``Ω_n = {u ∈ A_n | ∂u ∈ A_{n-1}}``。
   将每个允许 n-路径的非法面（不属于 ``A_{n-1}`` 的 (n-1)-面）写成稀疏列向量
   ``F_n``，则 ``Ω_n = ker F_n``。若干路径的非法面可以相互抵消，必须按线性代数求核。
2. **稀疏精确线性代数**：所有秩、核、坐标求解均在域上以稀疏字典完成，
   避免稠密 RREF 在中等规模图上 O(n^3) 的爆炸。
3. **同调与生成元**：设 ``∂_n: Ω_n → A_{n-1}`` 的稀疏边界列为 ``A_n``，则
   ``dim Ω_n - rank A_n - rank A_{n+1}`` 即 Betti 数；核 ``ker A_n`` 给出闭链空间，
   再模去 ``im A_{n+1}`` 选出独立同调类代表。
4. **相对同调**：使用对的长正合列
   ``β_n(G,G0) = β_n(G) + β_{n-1}(G0) - r_n - r_{n-1}``，
   其中 ``r_n = rank(H_n(G0) → H_n(G))`` 通过环境路径空间中的秩计算
   （与论文定义 6.1 的商链复形结果一致，测试中与直接商复形对照验证）。
5. **骨架持续同调**：每一层取固定展平图内的 ``D^(p)(G)``，通过
   ``R(i,j) = rank(H_k(D^i) → H_k(D^j))`` 秩不变量分解出区间条形码。
   必须用 :meth:`HigherOrderDigraph.filtration_flat`，不能用 ``skeleton(p).flatten()``。
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .higher_order import FlatDigraph, HigherOrderDigraph, validate_digraph_map
from .sparse_field import (
    RATIONAL,
    CoordinateSolver,
    Field,
    SparseEchelon,
    SparseVector,
    as_field,
    clean_vector,
    kernel_of_columns,
    sparse_rank,
)

__all__ = [
    "ComputationLimitError",
    "HomologyResult",
    "InducedHomologyMap",
    "PrimitivePathComplex",
    "primitive_homology",
    "relative_homology",
    "skeleton_persistence",
    "skeleton_rank_invariant",
    "barcode_rank_invariant",
    "format_barcode",
    "induced_chain_map",
    "induced_homology_map",
    "mayer_vietoris_conditions",
    "induced_homology_rank",
    "boundary_chain",
    "chain_to_vector",
    "vector_to_chain",
    "DEFAULT_PRIME",
    "DEFAULT_MAX_PATHS",
]

DEFAULT_PRIME = 1_000_003  # 素域 F_p
DEFAULT_MAX_PATHS = 200_000


class ComputationLimitError(RuntimeError):
    """路径枚举超过预算时抛出（显式限额，避免静默截断或算错）。"""


# ===========================================================================
# 域选择与 JSON 辅助
# ===========================================================================

def _resolve_field(prime: Any, field: Any = "Fp") -> Field:
    """把 ``(prime, field)`` 规范成 :class:`Field`。

    ``field="Fp"``（默认）使用素数 ``prime``；``field="Q"`` 使用有理数域，
    此时不得同时给出非默认的 ``prime``（也不能传具体域对象以外的其它域）。
    """
    if isinstance(field, Field):
        return field
    key = str(field).strip().lower()
    if key in ("q", "qq", "rational", "char0", "特征0"):
        if prime not in (DEFAULT_PRIME, None):
            raise ValueError("field='Q' 时不要同时指定 prime=%r" % (prime,))
        return RATIONAL
    if key in ("fp", "f_p", "finite", "prime", "mod"):
        if isinstance(prime, str) and prime.strip().upper() in ("Q", "QQ"):
            return RATIONAL
        if prime is None:
            raise ValueError("field='Fp' 时需要素数 prime")
        return as_field(prime)
    raise ValueError("未知 field=%r；支持 'Fp' 与 'Q'" % (field,))


def _field_label(F: Field) -> str:
    return "Q" if F.characteristic == 0 else "Fp"


def _norm_scalar(x: Any) -> Any:
    """把 JSON 编码后的标量恢复成 Python int / Fraction（用于 Q 的 I/O）。"""
    if isinstance(x, int):
        return x
    if isinstance(x, str):
        return Fraction(x)
    return x


def _json_scalar(x: Any) -> Any:
    """把域元素转成 JSON 可序列化标量；F_p 保持 int，Q 输出精确字符串/整数。"""
    if isinstance(x, Fraction):
        return int(x.numerator) if x.denominator == 1 else str(x)
    if isinstance(x, int):
        return x
    return str(x)


# ===========================================================================
# 链与边界（路径元组 <-> 稀疏向量）
# ===========================================================================

def _has_consecutive_repeat(face: Tuple[Any, ...]) -> bool:
    """判断路径面是否含相邻重复顶点（正则 GLMY 商空间中此类面为 0）。"""
    return any(face[i] == face[i + 1] for i in range(len(face) - 1))


def boundary_chain(
    chain: Mapping[Tuple[Any, ...], Any],
    p: Any,
    *,
    regular: bool = False,
) -> Dict[Tuple[Any, ...], Any]:
    """对链（basis 路径 -> 系数）施加全路径模上的边界算子 ∂。

    0-路径（单顶点）的边界定义为 0；正阶路径按交替符号删去每个顶点：
    ``∂ E_{A0...An} = Σ_{q=0}^n (-1)^q E_{A0...Âq...An}``。
    默认（``regular=False``，原始路径复形 Π）不丢弃任何面（非法面也会保留，
    交由 ``Ω_n`` 的核条件判定）。``regular=True`` 时进入标准正则 GLMY 商空间，
    含相邻重复顶点的面（如返回路径删中点得到的 ``(a,a)``）在商中为 0，故跳过。
    ``p`` 可以是素数 int 或域对象/``"Q"``。
    """
    F = as_field(p)
    acc: Dict[Tuple[Any, ...], Any] = {}
    for path, coef in chain.items():
        c = F.norm(coef)
        if not c or len(path) <= 1:
            continue
        for q in range(len(path)):
            face = path[:q] + path[q + 1:]
            if regular and _has_consecutive_repeat(face):
                continue
            term = c if q % 2 == 0 else F.neg(c)
            val = F.add(acc.get(face, 0), term)
            if val:
                acc[face] = val
            else:
                acc.pop(face, None)
    return acc


def chain_to_vector(chain: Mapping[Tuple[Any, ...], Any], index: Mapping[Tuple[Any, ...], int], p: Any) -> List[Any]:
    """把路径链转成稠密坐标向量（按 index 的路径顺序）。主要供兼容用途。"""
    F = as_field(p)
    vec: List[Any] = [0] * len(index)
    for path, coef in chain.items():
        if path not in index:
            raise KeyError("路径 %r 不在目标路径基中" % (path,))
        j = index[path]
        vec[j] = F.add(vec[j], F.norm(coef))
    return vec


def vector_to_chain(vec: Sequence[Any], paths: Sequence[Tuple[Any, ...]]) -> Dict[Tuple[Any, ...], Any]:
    """把稠密/稀疏坐标向量转成路径链。"""
    out: Dict[Tuple[Any, ...], Any] = {}
    for j, c in enumerate(vec):
        if c:
            out[paths[j]] = c
    return out


def _index_vector_to_chain(vec: Mapping[int, Any], paths: Sequence[Tuple[Any, ...]]) -> Dict[Tuple[Any, ...], Any]:
    return {paths[j]: c for j, c in vec.items() if c}


def _chain_to_index_vector(chain: Mapping[Tuple[Any, ...], Any], index: Mapping[Tuple[Any, ...], int], p: Any) -> SparseVector:
    F = as_field(p)
    out: SparseVector = {}
    for path, coef in chain.items():
        j = index.get(path)
        if j is None:
            raise KeyError("路径 %r 不在目标路径基中" % (path,))
        c = F.norm(coef)
        if not c:
            continue
        nv = F.add(out.get(j, 0), c)
        if nv:
            out[j] = nv
        else:
            out.pop(j, None)
    return out


def _pad_dense_coords(coords: Mapping[int, Any], size: int) -> List[Any]:
    vec: List[Any] = [0] * size
    for i, c in coords.items():
        vec[i] = c
    return vec


# ===========================================================================
# 原始 GLMY 链复形
# ===========================================================================

class _DenseBoundaryView:
    """兼容旧接口 ``cx.D[n]`` 的惰性稠密边界矩阵视图。

    矩阵形状为 ``dim Ω_{n-1} × dim Ω_n``，行/列对应 Ω_{n-1}、Ω_n 的选定基。
    仅当外部代码访问 ``cx.D[n]`` 时才构造，避免内部计算被迫稠密化。
    """

    def __init__(self, complex: "PrimitivePathComplex") -> None:
        self._cx = complex

    def __getitem__(self, n: int) -> List[List[Any]]:
        if n < 1 or n > self._cx.chain_top:
            raise KeyError(n)
        return self._cx.dense_boundary_matrix(n)

    def __contains__(self, n: object) -> bool:
        return isinstance(n, int) and 1 <= n <= self._cx.chain_top

    def __iter__(self):
        return iter(range(1, self._cx.chain_top + 1))

    def __len__(self) -> int:
        return self._cx.chain_top

    def keys(self):
        return list(range(1, self._cx.chain_top + 1))

    def get(self, n: int, default: Any = None) -> Any:
        if isinstance(n, int) and 1 <= n <= self._cx.chain_top:
            return self.dense_boundary_matrix(n)
        return default


class PrimitivePathComplex:
    """原始 GLMY 链复形 ``Ω_*(D)``，``D`` 为普通有向图（由 ``FlatDigraph`` 给出）。

    参数
    ----
    digraph : FlatDigraph | HigherOrderDigraph
        若传 ``HigherOrderDigraph``，内部自动展平为 ``D(G)``。
    max_degree : int
        同调最高次数；构造到 ``chain_top = max_degree + 1`` 以计算 ``im ∂_{max_degree+1}``。
    prime : int
        素域特征（``field="Fp"`` 时必须为 [2, 2^64) 内的素数）。
    max_paths : int
        任一维允许路径数量上限；超出抛 :class:`ComputationLimitError`。
    field : "Fp" | "Q"
        系数域。默认 ``"Fp"``；``"Q"`` 为有理数域精确计算（此时 ``prime`` 必须留默认）。
    regular : bool
        默认 ``False``（原始路径复形 Π，保留返回路径的对角禁止面 ``(a,a)``，
        向后兼容）。``True`` 时采用标准正则 GLMY 路径复形 Ω，将含相邻重复顶点
        的商空间零面对应项从边界与核条件中剔除。无互反边有向图上两者一致。
    """

    def __init__(
        self,
        digraph: Union[FlatDigraph, HigherOrderDigraph],
        max_degree: int = 2,
        *,
        prime: int = DEFAULT_PRIME,
        max_paths: int = DEFAULT_MAX_PATHS,
        field: str = "Fp",
        regular: bool = False,
    ) -> None:
        if isinstance(max_degree, bool) or not isinstance(max_degree, int) or max_degree < 0:
            raise ValueError("max_degree 必须是非负整数")
        if isinstance(max_paths, bool) or not isinstance(max_paths, int) or max_paths < 1:
            raise ValueError("max_paths 必须是正整数")
        if isinstance(digraph, HigherOrderDigraph):
            self.flat = digraph.flatten()
        elif isinstance(digraph, FlatDigraph):
            self.flat = digraph
        else:
            raise TypeError("需要 FlatDigraph 或 HigherOrderDigraph")
        self.F = _resolve_field(prime, field)
        self.field_name = _field_label(self.F)
        self.prime = None if self.F.characteristic == 0 else self.F.characteristic
        self.max_degree = int(max_degree)
        self.chain_top = self.max_degree + 1
        self.max_paths = int(max_paths)
        self.regular = bool(regular)
        if self.regular and any(a == b for a, b in self.flat.edges):
            raise ValueError(
                "regular=True (standard regular GLMY Omega) requires a loopless digraph; "
                "remove self-loops first or use regular=False"
            )

        self.paths: Dict[int, List[Tuple[Any, ...]]] = {}
        self.path_index: Dict[int, Dict[Tuple[Any, ...], int]] = {}
        self.omega: Dict[int, List[Dict[Tuple[Any, ...], Any]]] = {}
        self._boundary_cols: Dict[int, List[SparseVector]] = {}
        self._boundary_rank: Dict[int, int] = {0: 0}
        self._solver_cache: Dict[int, CoordinateSolver] = {}
        self._cycles_coord_cache: Dict[int, List[SparseVector]] = {}
        self._cycles_ambient_cache: Dict[int, List[SparseVector]] = {}
        self._cycles_paths_cache: Dict[int, List[Dict[Tuple[Any, ...], Any]]] = {}
        self._boundary_basis_cache: Dict[int, List[SparseVector]] = {}
        self._generators_cache: Dict[int, List[Dict[Tuple[Any, ...], Any]]] = {}
        self._betti_cache: Optional[Dict[int, int]] = None

        self._build_allowed_paths()
        self._build_omega()
        self._build_boundaries()
        self.D = _DenseBoundaryView(self)

    # ------------------------------------------------------------------ 路径
    def _build_allowed_paths(self) -> None:
        verts = list(self.flat.vertices)
        if len(verts) > self.max_paths:
            raise ComputationLimitError(
                "0-路径数 %d 超过预算 max_paths=%d" % (len(verts), self.max_paths))
        paths0 = [(v,) for v in verts]
        self.paths[0] = paths0
        for n in range(1, self.chain_top + 1):
            prev = self.paths[n - 1]
            if not prev:
                self.paths[n] = []
                continue
            out = self.flat.out_neighbors
            nxt: List[Tuple[Any, ...]] = []
            limit = self.max_paths
            for path in prev:
                last = path[-1]
                for w in out(last):
                    nxt.append(path + (w,))
                    if len(nxt) > limit:
                        raise ComputationLimitError(
                            "允许 %d-路径数超过预算 max_paths=%d；请降低 max_degree 或增大 max_paths"
                            % (n, limit))
            self.paths[n] = nxt
        for n in range(self.chain_top + 1):
            self.path_index[n] = {path: i for i, path in enumerate(self.paths[n])}

    # ------------------------------------------------------------------ Ω_n
    def _build_omega(self) -> None:
        """Ω_n = ker F_n，F_n 把每个允许 n-路径映到其非法 (n-1)-面。"""
        F = self.F
        self.omega[0] = [{(v,): 1} for v in self.flat.vertices]
        for n in range(1, self.chain_top + 1):
            cols = self.paths[n]
            if not cols:
                self.omega[n] = []
                continue
            allowed_prev = set(self.paths[n - 1])
            forbidden: Dict[Tuple[Any, ...], int] = {}
            columns: List[SparseVector] = []
            for path in cols:
                vec: SparseVector = {}
                for q in range(n + 1):
                    face = path[:q] + path[q + 1:]
                    if self.regular and _has_consecutive_repeat(face):
                        continue
                    if face not in allowed_prev:
                        rid = forbidden.get(face)
                        if rid is None:
                            rid = len(forbidden)
                            forbidden[face] = rid
                        coef = 1 if q % 2 == 0 else -1
                        term = F.norm(coef)
                        nv = F.add(vec.get(rid, 0), term)
                        if nv:
                            vec[rid] = nv
                        else:
                            vec.pop(rid, None)
                columns.append(vec)
            if not forbidden:
                self.omega[n] = [{path: 1} for path in cols]
                continue
            relations = kernel_of_columns(columns, F)
            basis: List[Dict[Tuple[Any, ...], Any]] = []
            for rel in relations:
                chain = {cols[j]: c for j, c in rel.items() if c}
                if chain:
                    basis.append(chain)
            self.omega[n] = basis

    # ------------------------------------------------------------------ 边界
    def _build_boundaries(self) -> None:
        F = self.F
        for n in range(1, self.chain_top + 1):
            idx = self.path_index[n - 1]
            cols: List[SparseVector] = []
            for chain in self.omega[n]:
                w = boundary_chain(chain, F, regular=self.regular)
                vec: SparseVector = {}
                for path, coef in w.items():
                    j = idx.get(path)
                    if j is None:
                        raise RuntimeError("内部错误：Ω_%d 基元素的边界出现不允许路径 %r" % (n, path))
                    nv = F.add(vec.get(j, 0), coef)
                    if nv:
                        vec[j] = nv
                    else:
                        vec.pop(j, None)
                cols.append(vec)
            self._boundary_cols[n] = cols
            echelon = SparseEchelon(F)
            for col in cols:
                echelon.add(col)
            self._boundary_rank[n] = echelon.rank

    # ------------------------------------------------------------------ 查询
    def dim_omega(self, n: int) -> int:
        return len(self.omega.get(n, ()))

    def rank_D(self, n: int) -> int:
        """``∂_n: Ω_n → Ω_{n-1}`` 的秩（n<=0 时为 0）。"""
        return int(self._boundary_rank.get(n, 0)) if n >= 1 else 0

    def boundary_columns(self, n: int) -> List[SparseVector]:
        """返回 ∂_n: Ω_n → Ω_{n-1} 的稀疏列（坐标在 ``paths[n-1]`` 下标中）。"""
        if n < 1 or n > self.chain_top:
            return []
        return [dict(col) for col in self._boundary_cols.get(n, ())]

    def coordinate_solver(self, n: int) -> CoordinateSolver:
        if n not in self._solver_cache:
            idx = self.path_index[n]
            basis_vecs = [_chain_to_index_vector(ch, idx, self.F) for ch in self.omega[n]]
            self._solver_cache[n] = CoordinateSolver(basis_vecs, self.F)
        return self._solver_cache[n]

    def solve_in_omega(self, n: int, ambient_vector: Mapping[int, Any]) -> SparseVector:
        return self.coordinate_solver(n).solve(ambient_vector)

    def dense_boundary_matrix(self, n: int) -> List[List[Any]]:
        """返回旧接口意义的稠密坐标边界矩阵（dim Ω_{n-1} × dim Ω_n）。"""
        if n < 1 or n > self.chain_top:
            return []
        cols = self.dim_omega(n)
        prev_dim = self.dim_omega(n - 1)
        rows = [[0] * cols for _ in range(prev_dim)]
        if cols == 0 or prev_dim == 0:
            return rows
        solver = self.coordinate_solver(n - 1)
        for j, col_vec in enumerate(self._boundary_cols[n]):
            if not col_vec:
                continue
            coords = solver.solve(col_vec)
            for i, val in coords.items():
                rows[i][j] = val
        return rows

    # ------------------------------------------------------------------ 闭链 / 边界像
    def _cycles_coords(self, n: int) -> List[List[Any]]:
        d = self.dim_omega(n)
        return [_pad_dense_coords(c, d) for c in self.cycle_coordinates(n)]

    def cycle_coordinates(self, n: int) -> List[SparseVector]:
        if n in self._cycles_coord_cache:
            return self._cycles_coord_cache[n]
        dim = self.dim_omega(n)
        if dim == 0:
            result: List[SparseVector] = []
        elif n == 0:
            result = [{j: 1} for j in range(dim)]
        else:
            result = kernel_of_columns(self._boundary_cols.get(n, []), self.F)
        self._cycles_coord_cache[n] = result
        return result

    def cycle_basis(self, n: int) -> List[SparseVector]:
        if n in self._cycles_ambient_cache:
            return self._cycles_ambient_cache[n]
        F = self.F
        idx_map = self.path_index.get(n, {})
        out: List[SparseVector] = []
        for coords in self.cycle_coordinates(n):
            vec: SparseVector = {}
            for j, c in coords.items():
                for path, bc in self.omega[n][j].items():
                    k = idx_map[path]
                    term = F.mul(c, bc)
                    nv = F.add(vec.get(k, 0), term)
                    if nv:
                        vec[k] = nv
                    else:
                        vec.pop(k, None)
            if vec:
                out.append(vec)
        self._cycles_ambient_cache[n] = out
        return out

    def cycle_basis_paths(self, n: int) -> List[Dict[Tuple[Any, ...], Any]]:
        if n in self._cycles_paths_cache:
            return self._cycles_paths_cache[n]
        paths = self.paths[n]
        out = [_index_vector_to_chain(vec, paths) for vec in self.cycle_basis(n)]
        self._cycles_paths_cache[n] = out
        return out

    def boundary_image_basis(self, n: int) -> List[SparseVector]:
        if n in self._boundary_basis_cache:
            return self._boundary_basis_cache[n]
        echelon = SparseEchelon(self.F)
        kept: List[SparseVector] = []
        for col in self._boundary_cols.get(n + 1, ()):
            if col and echelon.add(col):
                kept.append(dict(col))
        self._boundary_basis_cache[n] = kept
        return kept

    def homology_generators_chains(self, n: int) -> List[Dict[Tuple[Any, ...], Any]]:
        if n in self._generators_cache:
            return self._generators_cache[n]
        echelon = SparseEchelon(self.F)
        for col in self.boundary_image_basis(n):
            echelon.add(col)
        chosen: List[SparseVector] = []
        for cyc in self.cycle_basis(n):
            if echelon.add(cyc):
                chosen.append(cyc)
        expected = self.dim_omega(n) - self.rank_D(n) - self.rank_D(n + 1)
        if len(chosen) != expected:
            raise RuntimeError(
                "内部一致性错误：H_%d 代表闭链数 %d != β_%d=%d"
                % (n, len(chosen), n, expected)
            )
        paths = self.paths[n]
        chains = [_index_vector_to_chain(vec, paths) for vec in chosen]
        self._generators_cache[n] = chains
        return chains

    def generators(self, n: int) -> List[Dict[Tuple[Any, ...], Any]]:
        if n < 0 or n > self.max_degree:
            raise ValueError("n 超出计算次数范围 0..%d" % self.max_degree)
        return [dict(ch) for ch in self.homology_generators_chains(n)]

    def betti(self) -> Dict[int, int]:
        if self._betti_cache is not None:
            return dict(self._betti_cache)
        out: Dict[int, int] = {}
        for n in range(self.max_degree + 1):
            dim = self.dim_omega(n)
            r_n = self.rank_D(n)
            r_next = self.rank_D(n + 1)
            b = dim - r_n - r_next
            if b < 0:
                raise RuntimeError("内部一致性错误：β_%d = %d < 0" % (n, b))
            out[n] = int(b)
        self._betti_cache = out
        return dict(out)

    def homology(self, with_generators: bool = False) -> "HomologyResult":
        betti = self.betti()
        gens: Dict[int, List[Dict[Tuple[Any, ...], Any]]] = {}
        if with_generators:
            for n in range(self.max_degree + 1):
                gens[n] = self.generators(n)
        return HomologyResult(
            betti=betti,
            generators=gens,
            prime=self.prime,
            max_degree=self.max_degree,
            omega_dims={n: self.dim_omega(n) for n in range(self.max_degree + 1)},
            path_counts={n: len(self.paths[n]) for n in range(self.max_degree + 1)},
            field=self.field_name,
        )

    def check_boundary_squared(self) -> bool:
        """验证 ∂ 把 Ω_n 映入 Ω_{n-1} 且 ∂_{n-1} ∂_n = 0；失败抛 AssertionError。"""
        F = self.F
        for n in range(1, self.chain_top + 1):
            solver = self.coordinate_solver(n - 1)
            idx = self.path_index[n - 1]
            for chain in self.omega[n]:
                w = boundary_chain(chain, F, regular=self.regular)
                vec: SparseVector = {}
                for path, coef in w.items():
                    j = idx.get(path)
                    if j is None:
                        raise AssertionError("∂(Ω_%d) 出现不允许路径 %r" % (n, path))
                    nv = F.add(vec.get(j, 0), coef)
                    if nv:
                        vec[j] = nv
                    else:
                        vec.pop(j, None)
                try:
                    solver.solve(vec)
                except ValueError as exc:
                    raise AssertionError("∂(Ω_%d) 不落在 Ω_%d 中" % (n, n - 1)) from exc
                if boundary_chain(w, F, regular=self.regular):
                    raise AssertionError("∂² != 0 at degree %d" % n)
        return True


# ===========================================================================
# 结果容器与便捷函数
# ===========================================================================

@dataclass
class HomologyResult:
    """原始 GLMY 同调结果。

    betti : {次数: Betti 数}
    generators : {次数: [闭链, ...]}，每条闭链为 {路径元组: 系数}（仅 with_generators=True 填充）
    """

    betti: Dict[int, int] = dc_field(default_factory=dict)
    generators: Dict[int, List[Dict[Tuple[Any, ...], Any]]] = dc_field(default_factory=dict)
    prime: Optional[int] = DEFAULT_PRIME
    max_degree: int = 0
    omega_dims: Dict[int, int] = dc_field(default_factory=dict)
    path_counts: Dict[int, int] = dc_field(default_factory=dict)
    field: str = "Fp"

    def to_dict(self) -> Dict[str, Any]:
        def enc_chain(chain: Mapping[Tuple[Any, ...], Any]):
            return [{"path": list(path), "coef": _json_scalar(coef)} for path, coef in chain.items()]

        return {
            "field": self.field,
            "prime": self.prime,
            "max_degree": self.max_degree,
            "betti": {str(k): int(v) for k, v in self.betti.items()},
            "omega_dims": {str(k): int(v) for k, v in self.omega_dims.items()},
            "path_counts": {str(k): int(v) for k, v in self.path_counts.items()},
            "generators": {
                str(k): [enc_chain(ch) for ch in chains]
                for k, chains in self.generators.items()
            },
        }


def primitive_homology(
    digraph: Union[FlatDigraph, HigherOrderDigraph],
    max_degree: int = 2,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
    with_generators: bool = False,
    field: str = "Fp",
    regular: bool = False,
) -> HomologyResult:
    """计算高阶交互有向图（或展平有向图）的原始 GLMY 同调。

    ``field="Fp"``（默认）在素域计算；``field="Q"`` 在有理数域做精确特征 0 计算
    （较慢，建议用于小/中等规模及核对小素数的挠元差异）。
    ``regular=True`` 切换为标准正则 GLMY 路径复形 Ω（详见 ``PrimitivePathComplex``）。
    """
    cx = PrimitivePathComplex(
        digraph, max_degree=max_degree, prime=prime, max_paths=max_paths,
        field=field, regular=regular)
    return cx.homology(with_generators=with_generators)


def regular_homology(
    digraph: Union[FlatDigraph, HigherOrderDigraph],
    max_degree: int = 2,
    **kwargs: Any,
) -> HomologyResult:
    """标准正则 GLMY 路径同调（``regular=True`` 的便捷入口）。"""
    return primitive_homology(digraph, max_degree=max_degree, regular=True, **kwargs)


# ===========================================================================
# 相对同调（对的长正合列，与定义 6.1 的商复形一致）
# ===========================================================================

def _embed_path_chain(
    chain: Mapping[Tuple[Any, ...], Any],
    dst_index: Mapping[Tuple[Any, ...], int],
    p: Any,
) -> SparseVector:
    F = as_field(p)
    out: SparseVector = {}
    for path, coef in chain.items():
        k = dst_index.get(path)
        if k is None:
            raise ValueError("路径 %r 不在目标图允许路径中" % (path,))
        nv = F.add(out.get(k, 0), F.norm(coef))
        if nv:
            out[k] = nv
        else:
            out.pop(k, None)
    return out


def induced_homology_rank(small: PrimitivePathComplex, big: PrimitivePathComplex, degree: int) -> int:
    """计算包含映射诱导的 ``rank(H_degree(small) → H_degree(big))``。"""
    F = big.F
    echelon = SparseEchelon(F)
    for vec in big.boundary_image_basis(degree):
        echelon.add(vec)
    rank_b = echelon.rank
    dst_index = big.path_index[degree]
    for chain in small.cycle_basis_paths(degree):
        vec = _embed_path_chain(chain, dst_index, F)
        echelon.add(vec)
    return echelon.rank - rank_b


def relative_homology(
    G: HigherOrderDigraph,
    G0: HigherOrderDigraph,
    max_degree: int = 2,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
    field: str = "Fp",
    regular: bool = False,
) -> HomologyResult:
    """计算相对同调 ``H_n(G, G0)``（定义 6.1），``G0`` 必须为 ``G`` 的子高阶交互有向图。

    ``regular=True`` 使用标准正则 GLMY 路径复形 Ω；默认 ``False`` 保持历史
    ``hoi-toolkit`` 原始路径复形 Π 口径（向后兼容）。
    """
    if not isinstance(G, HigherOrderDigraph) or not isinstance(G0, HigherOrderDigraph):
        raise TypeError("G 与 G0 必须是 HigherOrderDigraph")
    if not G0.is_subobject_of(G):
        raise ValueError("G0 必须是 G 的子高阶交互有向图")
    big = PrimitivePathComplex(
        G, max_degree=max_degree, prime=prime, max_paths=max_paths,
        field=field, regular=regular)
    small = PrimitivePathComplex(
        G0, max_degree=max_degree, prime=prime, max_paths=max_paths,
        field=field, regular=regular)
    b_big = big.betti()
    b_small = small.betti()
    r: Dict[int, int] = {}
    for n in range(max_degree + 1):
        r[n] = induced_homology_rank(small, big, n) if n <= small.max_degree else 0
    betti: Dict[int, int] = {}
    for n in range(max_degree + 1):
        if n == 0:
            beta = b_big[0] - r[0]
        else:
            beta = b_big[n] + b_small[n - 1] - r[n] - r[n - 1]
        if beta < 0:
            raise RuntimeError("内部一致性错误：相对 β_%d = %d < 0" % (n, beta))
        betti[n] = int(beta)
    qdims = {n: big.dim_omega(n) - small.dim_omega(n) for n in range(max_degree + 1)}
    return HomologyResult(
        betti=betti,
        generators={},
        prime=big.prime,
        max_degree=max_degree,
        omega_dims=qdims,
        path_counts={n: len(big.paths[n]) for n in range(max_degree + 1)},
        field=big.field_name,
    )


def regular_relative_homology(G: HigherOrderDigraph, G0: HigherOrderDigraph, **kwargs: Any) -> HomologyResult:
    """标准正则 GLMY 口径的相对同调（``regular=True`` 的便捷入口）。"""
    return relative_homology(G, G0, regular=True, **kwargs)


# ===========================================================================
# 严格同态诱导的链映射 / 同调映射（第 5.1 节）
# ===========================================================================

@dataclass
class InducedHomologyMap:
    """严格同态 f 在 degree 维原始 GLMY 同调上诱导的线性映射。

    ``matrix`` 形状为 ``β_degree(H) × β_degree(G)``（行 = 目标同调基，列 = 定义域同调基）。
    """

    degree: int
    matrix: List[List[Any]]
    domain_betti: int
    codomain_betti: int
    prime: Optional[int] = DEFAULT_PRIME
    field: str = "Fp"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "degree": self.degree,
            "field": self.field,
            "prime": self.prime,
            "matrix": [[_json_scalar(x) for x in row] for row in self.matrix],
            "domain_betti": self.domain_betti,
            "codomain_betti": self.codomain_betti,
        }


def _map_chain_under_strict_map(
    chain: Mapping[Tuple[Any, ...], Any],
    f: Mapping[Any, Any],
    dst_index: Mapping[Tuple[Any, ...], int],
    p: Any,
) -> SparseVector:
    F = as_field(p)
    out: SparseVector = {}
    for path, coef in chain.items():
        mapped = []
        for v in path:
            if v not in f:
                raise ValueError("映射未定义在路径顶点 %r 上" % (v,))
            mapped.append(f[v])
        mpath = tuple(mapped)
        k = dst_index.get(mpath)
        if k is None:
            raise ValueError("严格同态的像路径 %r 不是目标图的允许路径" % (mpath,))
        nv = F.add(out.get(k, 0), F.norm(coef))
        if nv:
            out[k] = nv
        else:
            out.pop(k, None)
    return out


def _induced_chain_from_complexes(
    cg: PrimitivePathComplex,
    ch: PrimitivePathComplex,
    f: Mapping[Any, Any],
    max_degree: int,
    p: Any,
) -> Dict[int, List[List[Any]]]:
    F = as_field(p)
    maps: Dict[int, List[List[Any]]] = {}
    for n in range(max_degree + 1):
        dH = ch.dim_omega(n)
        dG = cg.dim_omega(n)
        mat: List[List[Any]] = [[0] * dG for _ in range(dH)]
        if dH and dG:
            solver = ch.coordinate_solver(n)
            dst_index = ch.path_index[n]
            for j, chain in enumerate(cg.omega[n]):
                vec = _map_chain_under_strict_map(chain, f, dst_index, F)
                if not vec:
                    continue
                coords = solver.solve(vec)
                for i, val in coords.items():
                    mat[i][j] = val
        maps[n] = mat
    return maps


def induced_chain_map(
    G: HigherOrderDigraph,
    H: HigherOrderDigraph,
    mapping: Mapping[Any, Any],
    max_degree: int = 2,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
    field: str = "Fp",
) -> Dict[int, List[List[Any]]]:
    """严格同态 f: G→H 诱导的链映射 ``f_#: Ω_n(G)→Ω_n(H)``（命题 5.2）。"""
    f = validate_digraph_map(G, H, mapping, strict=True)
    cg = PrimitivePathComplex(
        G, max_degree=max_degree, prime=prime, max_paths=max_paths, field=field)
    ch = PrimitivePathComplex(
        H, max_degree=max_degree, prime=prime, max_paths=max_paths, field=field)
    return _induced_chain_from_complexes(cg, ch, f, max_degree, ch.F)


def induced_homology_map(
    G: HigherOrderDigraph,
    H: HigherOrderDigraph,
    mapping: Mapping[Any, Any],
    degree: int = 1,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
    field: str = "Fp",
) -> InducedHomologyMap:
    """严格同态 f 在原始 GLMY 同调群上诱导的映射 ``f_*: H_degree(G)→H_degree(H)``（命题 5.4）。"""
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise ValueError("degree 必须是非负整数")
    f = validate_digraph_map(G, H, mapping, strict=True)
    cg = PrimitivePathComplex(
        G, max_degree=degree, prime=prime, max_paths=max_paths, field=field)
    ch = PrimitivePathComplex(
        H, max_degree=degree, prime=prime, max_paths=max_paths, field=field)
    F = ch.F
    domain_gens = cg.homology_generators_chains(degree)
    boundary_vecs = [dict(v) for v in ch.boundary_image_basis(degree)]
    codomain_gens_chains = ch.homology_generators_chains(degree)
    codomain_vecs = [
        _chain_to_index_vector(chain, ch.path_index[degree], F) for chain in codomain_gens_chains
    ]
    beta_G = len(domain_gens)
    beta_H = len(codomain_vecs)
    matrix: List[List[Any]] = [[0] * beta_G for _ in range(beta_H)]
    if beta_G:
        solver = CoordinateSolver(boundary_vecs + codomain_vecs, F)
        offset = len(boundary_vecs)
        dst_index = ch.path_index[degree]
        for j, chain in enumerate(domain_gens):
            w = _map_chain_under_strict_map(chain, f, dst_index, F)
            coords = solver.solve(w)
            for i in range(beta_H):
                matrix[i][j] = coords.get(offset + i, 0)
    return InducedHomologyMap(
        degree=degree,
        matrix=matrix,
        domain_betti=beta_G,
        codomain_betti=beta_H,
        prime=ch.prime,
        field=ch.field_name,
    )


# ===========================================================================
# Mayer–Vietoris 条件自动核对（命题 6.4 / 引理 6.6）
# ===========================================================================

def mayer_vietoris_conditions(
    G1: HigherOrderDigraph,
    G2: HigherOrderDigraph,
    max_degree: int = 2,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
    field: str = "Fp",
) -> Dict[str, Any]:
    """核对 Mayer–Vietoris 引理 6.6 的两个条件（限次数 ``max_degree``）。"""
    G = HigherOrderDigraph.from_terms(G1.terms | G2.terms, auto_close=False, validate=True)
    G0 = HigherOrderDigraph.from_terms(G1.terms & G2.terms, auto_close=False, validate=True)
    cx = PrimitivePathComplex(
        G, max_degree=max_degree, prime=prime, max_paths=max_paths, field=field)
    F = cx.F
    c1 = PrimitivePathComplex(
        G1, max_degree=max_degree, prime=prime, max_paths=max_paths, field=field)
    c2 = PrimitivePathComplex(
        G2, max_degree=max_degree, prime=prime, max_paths=max_paths, field=field)
    through = cx.chain_top

    flat1, flat2 = G1.flatten(), G2.flatten()
    v1, e1 = set(flat1.vertices), set(flat1.edges)
    v2, e2 = set(flat2.vertices), set(flat2.edges)

    path_ok = True
    path_details: Dict[int, int] = {}
    for n in range(through + 1):
        bad = 0
        for path in cx.paths[n]:
            in1 = all(v in v1 for v in path) and all(
                (path[i], path[i + 1]) in e1 for i in range(len(path) - 1))
            in2 = all(v in v2 for v in path) and all(
                (path[i], path[i + 1]) in e2 for i in range(len(path) - 1))
            if not (in1 or in2):
                bad += 1
                break
        path_details[n] = bad
        if bad:
            path_ok = False

    surj_ok = True
    surj_details: Dict[int, Dict[str, Any]] = {}
    for n in range(through + 1):
        dim_g = cx.dim_omega(n)
        if dim_g == 0:
            surj_details[n] = {"dim_target": 0, "rank": 0, "ok": True}
            continue
        echelon = SparseEchelon(F)
        idx_g = cx.path_index[n]
        for small in (c1, c2):
            for chain in small.omega[n]:
                vec = _embed_path_chain(chain, idx_g, F)
                if vec:
                    echelon.add(vec)
        rank = echelon.rank
        ok = rank == dim_g
        surj_details[n] = {"dim_target": dim_g, "rank": rank, "ok": ok}
        if not ok:
            surj_ok = False

    return {
        "holds": bool(path_ok and surj_ok),
        "path_containment": bool(path_ok),
        "surjective": bool(surj_ok),
        "checked_through_degree": through,
        "path_details": path_details,
        "surj_details": surj_details,
        "union": G,
        "intersection": G0,
    }


# ===========================================================================
# 骨架过滤的交互阶持续同调（第 7 节）
# ===========================================================================

def _skeleton_rank_data(
    G: HigherOrderDigraph,
    degree: int,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
    field: str = "Fp",
) -> Tuple[List[PrimitivePathComplex], Dict[Tuple[int, int], int]]:
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise ValueError("degree 必须是非负整数")
    flats = [G.filtration_flat(level) for level in range(G.order + 1)]
    complexes = [
        PrimitivePathComplex(
            fl, max_degree=degree, prime=prime, max_paths=max_paths, field=field)
        for fl in flats
    ]
    F = complexes[0].F
    nlev = len(complexes)
    cycle_chains = [cx.cycle_basis_paths(degree) for cx in complexes]
    boundary_vecs = [cx.boundary_image_basis(degree) for cx in complexes]
    R: Dict[Tuple[int, int], int] = {}
    for i in range(nlev):
        for j in range(i, nlev):
            idx_j = complexes[j].path_index[degree]
            echelon = SparseEchelon(F)
            for vec in boundary_vecs[j]:
                echelon.add(vec)
            rank_b = echelon.rank
            for chain in cycle_chains[i]:
                vec = _embed_path_chain(chain, idx_j, F)
                if vec:
                    echelon.add(vec)
            R[(i, j)] = int(echelon.rank - rank_b)
    return complexes, R


def skeleton_rank_invariant(
    G: HigherOrderDigraph,
    degree: int = 1,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
    field: str = "Fp",
) -> Dict[Tuple[int, int], int]:
    """返回骨架过滤持续模的秩不变量 ``{(i,j): rank(H_degree(D^i)→H_degree(D^j))}``（i<=j）。"""
    _, R = _skeleton_rank_data(
        G, degree, prime=prime, max_paths=max_paths, field=field)
    return R


def skeleton_persistence(
    G: HigherOrderDigraph,
    degree: int = 1,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
    field: str = "Fp",
) -> List[Dict[str, Any]]:
    """计算 ``G`` 的骨架过滤在给定维数 ``degree`` 上的持续条形码。"""
    complexes, R = _skeleton_rank_data(
        G, degree, prime=prime, max_paths=max_paths, field=field)
    nlev = len(complexes)

    def get(i: int, j: int) -> int:
        if i < 0 or j < 0 or i > j:
            return 0
        return int(R.get((i, j), 0))

    bars: List[Dict[str, Any]] = []
    for b in range(nlev):
        for d in range(b + 1, nlev):
            mult = get(b, d - 1) - get(b - 1, d - 1) - get(b, d) + get(b - 1, d)
            if mult > 0:
                bars.append({"degree": degree, "birth": b, "death": d, "multiplicity": int(mult)})
        mult_inf = get(b, nlev - 1) - get(b - 1, nlev - 1)
        if mult_inf > 0:
            bars.append({"degree": degree, "birth": b, "death": None, "multiplicity": int(mult_inf)})
    bars.sort(key=lambda x: (x["birth"], -1 if x["death"] is None else x["death"]))
    return bars


def barcode_rank_invariant(
    bars: Sequence[Mapping[str, Any]],
    n_levels: int,
) -> Dict[Tuple[int, int], int]:
    """由条形码重建秩不变量 ``R(i,j)``（用于独立一致性验证）。"""
    if isinstance(n_levels, bool) or not isinstance(n_levels, int) or n_levels < 1:
        raise ValueError("n_levels 必须是正整数")
    R: Dict[Tuple[int, int], int] = {
        (i, j): 0 for i in range(n_levels) for j in range(i, n_levels)
    }
    for bar in bars:
        b = int(bar["birth"])
        death = bar["death"]
        d = n_levels if death is None else int(death)
        m = int(bar.get("multiplicity", 1))
        if not (0 <= b < n_levels) or d <= b:
            raise ValueError("非法条形码区间: %r" % (bar,))
        for i in range(b, n_levels):
            for j in range(i, min(n_levels - 1, d - 1) + 1):
                R[(i, j)] += m
    return R


def format_barcode(bars: Sequence[Mapping[str, Any]]) -> str:
    """把条形码格式化为论文风格，如 ``{ [0,∞], [0,1]x3, [1,2]x2 }``。"""
    parts = []
    for bar in bars:
        d = "∞" if bar["death"] is None else str(bar["death"])
        s = "[%s,%s]" % (bar["birth"], d)
        if bar.get("multiplicity", 1) > 1:
            s += "x%d" % bar["multiplicity"]
        parts.append(s)
    return "{ " + ", ".join(parts) + " }"


if __name__ == "__main__":  # pragma: no cover
    G = HigherOrderDigraph(vertices=[0, 1, 2],
                           interactions=[(0, 1), (1, 2), (2, 0), (0, (1, 2))])
    print("例 3.5 原始 GLMY 同调:", primitive_homology(G, max_degree=2).betti)
