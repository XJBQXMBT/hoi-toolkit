# -*- coding: utf-8 -*-
"""高阶交互有向图的原始 GLMY 同调计算（稀疏精确实现）。

实现论文 *Primitive GLMY Homology of Higher-Order Interaction Digraphs*
（Jinke Dong, Linan Zhong, Jingyan Li）：

* 原始（非正则）路径链复形：保留全部允许路径；``Ω_n = {u ∈ A_n | ∂u ∈ A_{n-1}}``；
* ``H_n = ker ∂_n / im ∂_{n+1}``，系数取素域 ``F_p``；
* 由高阶交互有向图 ``G`` 出发：``H_n(G) := H_n(D(G))``，其中 ``D(G)`` 为关联展平有向图；
* 相对同调 ``H_n(G, G0)``（``G0`` 为子高阶交互有向图）；
* 骨架过滤的交互阶持续同调条形码与秩不变量（定义 7.1、例 7.2）。

算法说明
--------
1. **``Ω_n`` 是线性核，不是逐条路径筛选**：``Ω_n = {u ∈ A_n | ∂u ∈ A_{n-1}}``。
   将每个允许 n-路径的非法面（不属于 ``A_{n-1}`` 的 (n-1)-面）写成稀疏列向量
   ``F_n``，则 ``Ω_n = ker F_n``。若干路径的非法面可以相互抵消，必须按线性代数求核；
   本实现用 :func:`sparse_field.kernel_of_columns` 直接在稀疏列上求核。
2. **稀疏精确线性代数**：路径边界矩阵通常非常稀疏（每个 n-路径只有 ≤ n+1 个面，
   其中绝大多数面是允许的）。所有秩、核、坐标求解均在 ``F_p`` 上以稀疏字典完成，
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
   注意必须用 :meth:`HigherOrderDigraph.filtration_flat`，不能在子骨架里重新展平，
   否则低阶层会出现“本应作为孤立交互顶点出生”的缺失（例 7.2 的 ``[1,2]×2``）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .higher_order import FlatDigraph, HigherOrderDigraph, interaction_order, validate_digraph_map
from .sparse_field import (
    CoordinateSolver,
    SparseEchelon,
    SparseVector,
    clean_vector,
    kernel_of_columns,
    sparse_rank,
    validate_prime,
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
# 链与边界（路径元组 <-> 稀疏向量）
# ===========================================================================

def boundary_chain(chain: Mapping[Tuple[Any, ...], int], p: int) -> Dict[Tuple[Any, ...], int]:
    """对链（basis 路径 -> 系数）施加全路径模上的边界算子 ∂。

    0-路径（单顶点）的边界定义为 0；正阶路径按交替符号删去每个顶点：
    ``∂ E_{A0...An} = Σ_{q=0}^n (-1)^q E_{A0...Âq...An}``。
    本函数不丢弃任何面（非法面也会保留，交由 ``Ω_n`` 的核条件判定）。
    """
    acc: Dict[Tuple[Any, ...], int] = {}
    for path, coef in chain.items():
        coef = int(coef) % p
        if not coef or len(path) <= 1:
            continue
        for q in range(len(path)):
            face = path[:q] + path[q + 1:]
            val = (acc.get(face, 0) + (coef if q % 2 == 0 else -coef)) % p
            if val:
                acc[face] = val
            else:
                acc.pop(face, None)
    return acc


def chain_to_vector(chain: Mapping[Tuple[Any, ...], int], index: Mapping[Tuple[Any, ...], int], p: int) -> List[int]:
    """把路径链转成稠密坐标向量（按 index 的路径顺序）。主要供兼容用途。"""
    vec = [0] * len(index)
    for path, coef in chain.items():
        if path not in index:
            raise KeyError("路径 %r 不在目标路径基中" % (path,))
        vec[index[path]] = (vec[index[path]] + int(coef)) % p
    return vec


def vector_to_chain(vec: Sequence[int], paths: Sequence[Tuple[Any, ...]]) -> Dict[Tuple[Any, ...], int]:
    """把稠密/稀疏坐标向量转成路径链。"""
    out: Dict[Tuple[Any, ...], int] = {}
    for j, c in enumerate(vec):
        if c:
            out[paths[j]] = int(c)
    return out


def _index_vector_to_chain(vec: Mapping[int, int], paths: Sequence[Tuple[Any, ...]]) -> Dict[Tuple[Any, ...], int]:
    return {paths[j]: int(c) for j, c in vec.items() if c}


def _chain_to_index_vector(chain: Mapping[Tuple[Any, ...], int], index: Mapping[Tuple[Any, ...], int], p: int) -> SparseVector:
    out: SparseVector = {}
    for path, coef in chain.items():
        j = index.get(path)
        if j is None:
            raise KeyError("路径 %r 不在目标路径基中" % (path,))
        nv = (out.get(j, 0) + int(coef)) % p
        if nv:
            out[j] = nv
        else:
            out.pop(j, None)
    return out


def _pad_dense_coords(coords: Mapping[int, int], size: int) -> List[int]:
    vec = [0] * size
    for i, c in coords.items():
        vec[i] = int(c)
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

    def __getitem__(self, n: int) -> List[List[int]]:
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
        素域特征（必须是素数；构造时校验）。
    max_paths : int
        任一维允许路径数量上限；超出抛 :class:`ComputationLimitError`。
    """

    def __init__(
        self,
        digraph: Union[FlatDigraph, HigherOrderDigraph],
        max_degree: int = 2,
        *,
        prime: int = DEFAULT_PRIME,
        max_paths: int = DEFAULT_MAX_PATHS,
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
        self.prime = validate_prime(prime)
        self.max_degree = int(max_degree)
        self.chain_top = self.max_degree + 1
        self.max_paths = int(max_paths)

        self.paths: Dict[int, List[Tuple[Any, ...]]] = {}
        self.path_index: Dict[int, Dict[Tuple[Any, ...], int]] = {}
        self.omega: Dict[int, List[Dict[Tuple[Any, ...], int]]] = {}
        # θ_n 的稀疏列，列 j = ∂(Ω_n 的第 j 个基链)，向量坐标在 paths[n-1] 下标中
        self._boundary_cols: Dict[int, List[SparseVector]] = {}
        # ∂_n 的秩（n>=1）；∂_0 = 0
        self._boundary_rank: Dict[int, int] = {0: 0}
        self._solver_cache: Dict[int, CoordinateSolver] = {}
        self._cycles_coord_cache: Dict[int, List[SparseVector]] = {}
        self._cycles_ambient_cache: Dict[int, List[SparseVector]] = {}
        self._cycles_paths_cache: Dict[int, List[Dict[Tuple[Any, ...], int]]] = {}
        self._boundary_basis_cache: Dict[int, List[SparseVector]] = {}
        self._generators_cache: Dict[int, List[Dict[Tuple[Any, ...], int]]] = {}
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
        p = self.prime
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
                    if face not in allowed_prev:
                        rid = forbidden.get(face)
                        if rid is None:
                            rid = len(forbidden)
                            forbidden[face] = rid
                        coef = 1 if q % 2 == 0 else -1
                        nv = (vec.get(rid, 0) + coef) % p
                        if nv:
                            vec[rid] = nv
                        else:
                            vec.pop(rid, None)
                columns.append(vec)
            if not forbidden:
                # 所有面都允许：Ω_n = A_n，基就是单条路径
                self.omega[n] = [{path: 1} for path in cols]
                continue
            relations = kernel_of_columns(columns, p)
            basis: List[Dict[Tuple[Any, ...], int]] = []
            for rel in relations:
                chain = {cols[j]: int(c) for j, c in rel.items() if c}
                if chain:
                    basis.append(chain)
            self.omega[n] = basis

    # ------------------------------------------------------------------ 边界
    def _build_boundaries(self) -> None:
        p = self.prime
        for n in range(1, self.chain_top + 1):
            idx = self.path_index[n - 1]
            cols: List[SparseVector] = []
            for chain in self.omega[n]:
                w = boundary_chain(chain, p)
                vec: SparseVector = {}
                for path, coef in w.items():
                    j = idx.get(path)
                    if j is None:
                        raise RuntimeError("内部错误：Ω_%d 基元素的边界出现不允许路径 %r" % (n, path))
                    nv = (vec.get(j, 0) + coef) % p
                    if nv:
                        vec[j] = nv
                    else:
                        vec.pop(j, None)
                cols.append(vec)
            self._boundary_cols[n] = cols
            echelon = SparseEchelon(p)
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
        """把 Ω_n 的基链转成 ``paths[n]`` 坐标后构造的坐标求解器。"""
        if n not in self._solver_cache:
            idx = self.path_index[n]
            basis_vecs = [_chain_to_index_vector(ch, idx, self.prime) for ch in self.omega[n]]
            self._solver_cache[n] = CoordinateSolver(basis_vecs, self.prime)
        return self._solver_cache[n]

    def solve_in_omega(self, n: int, ambient_vector: Mapping[int, int]) -> SparseVector:
        """把环境路径空间（``paths[n]`` 下标坐标）中的向量解成 Ω_n 基坐标。"""
        return self.coordinate_solver(n).solve(ambient_vector)

    def dense_boundary_matrix(self, n: int) -> List[List[int]]:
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
                rows[i][j] = val % self.prime
        return rows

    # ------------------------------------------------------------------ 闭链 / 边界像
    def _cycles_coords(self, n: int) -> List[List[int]]:
        """兼容旧内部接口：返回闭链空间的坐标向量（稠密列表）。"""
        d = self.dim_omega(n)
        return [_pad_dense_coords(c, d) for c in self.cycle_coordinates(n)]

    def cycle_coordinates(self, n: int) -> List[SparseVector]:
        """``ker ∂_n`` 在 Ω_n 基坐标下的一组基（稀疏）。"""
        if n in self._cycles_coord_cache:
            return self._cycles_coord_cache[n]
        dim = self.dim_omega(n)
        if dim == 0:
            result: List[SparseVector] = []
        elif n == 0:
            result = [{j: 1} for j in range(dim)]
        else:
            result = kernel_of_columns(self._boundary_cols.get(n, []), self.prime)
        self._cycles_coord_cache[n] = result
        return result

    def cycle_basis(self, n: int) -> List[SparseVector]:
        """闭链空间 ``Z_n`` 的一组基，表示为 ``paths[n]`` 下标坐标的稀疏向量。"""
        if n in self._cycles_ambient_cache:
            return self._cycles_ambient_cache[n]
        p = self.prime
        idx_map = self.path_index.get(n, {})
        out: List[SparseVector] = []
        for coords in self.cycle_coordinates(n):
            vec: SparseVector = {}
            for j, c in coords.items():
                for path, bc in self.omega[n][j].items():
                    k = idx_map[path]
                    nv = (vec.get(k, 0) + int(c) * int(bc)) % p
                    if nv:
                        vec[k] = nv
                    else:
                        vec.pop(k, None)
            if vec:
                out.append(vec)
        self._cycles_ambient_cache[n] = out
        return out

    def cycle_basis_paths(self, n: int) -> List[Dict[Tuple[Any, ...], int]]:
        """闭链空间 ``Z_n`` 的基，表示为路径元组链（用于跨层/跨图嵌入）。"""
        if n in self._cycles_paths_cache:
            return self._cycles_paths_cache[n]
        paths = self.paths[n]
        out = [_index_vector_to_chain(vec, paths) for vec in self.cycle_basis(n)]
        self._cycles_paths_cache[n] = out
        return out

    def boundary_image_basis(self, n: int) -> List[SparseVector]:
        """``im ∂_{n+1} ⊂ A_n`` 的一组线性无关生成元（``paths[n]`` 下标坐标）。"""
        if n in self._boundary_basis_cache:
            return self._boundary_basis_cache[n]
        echelon = SparseEchelon(self.prime)
        kept: List[SparseVector] = []
        for col in self._boundary_cols.get(n + 1, ()):
            if col and echelon.add(col):
                kept.append(dict(col))
        self._boundary_basis_cache[n] = kept
        return kept

    def homology_generators_chains(self, n: int) -> List[Dict[Tuple[Any, ...], int]]:
        """``H_n`` 的一组代表闭链（路径元组 -> 系数）；按确定顺序选择。"""
        if n in self._generators_cache:
            return self._generators_cache[n]
        echelon = SparseEchelon(self.prime)
        for col in self.boundary_image_basis(n):
            echelon.add(col)
        base_rank = echelon.rank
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

    def generators(self, n: int) -> List[Dict[Tuple[Any, ...], int]]:
        """返回 ``H_n`` 的一组代表闭链；次数越界抛 ``ValueError``。"""
        if n < 0 or n > self.max_degree:
            raise ValueError("n 超出计算次数范围 0..%d" % self.max_degree)
        return [dict(ch) for ch in self.homology_generators_chains(n)]

    def betti(self) -> Dict[int, int]:
        if self._betti_cache is not None:
            return dict(self._betti_cache)
        out: Dict[int, int] = {}
        p = self.prime
        for n in range(self.max_degree + 1):
            dim = self.dim_omega(n)
            r_n = self.rank_D(n)
            r_next = self.rank_D(n + 1)
            b = dim - r_n - r_next
            if b < 0:  # 理论上不可能；若出现说明内核不一致
                raise RuntimeError("内部一致性错误：β_%d = %d < 0" % (n, b))
            out[n] = int(b)
        self._betti_cache = out
        return dict(out)

    def homology(self, with_generators: bool = False) -> "HomologyResult":
        betti = self.betti()
        gens: Dict[int, List[Dict[Tuple[Any, ...], int]]] = {}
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
        )

    def check_boundary_squared(self) -> bool:
        """验证 ∂ 把 Ω_n 映入 Ω_{n-1} 且 ∂_{n-1} ∂_n = 0；失败抛 AssertionError。"""
        p = self.prime
        for n in range(1, self.chain_top + 1):
            solver = self.coordinate_solver(n - 1)
            idx = self.path_index[n - 1]
            for chain in self.omega[n]:
                w = boundary_chain(chain, p)
                vec: SparseVector = {}
                for path, coef in w.items():
                    j = idx.get(path)
                    if j is None:
                        raise AssertionError("∂(Ω_%d) 出现不允许路径 %r" % (n, path))
                    nv = (vec.get(j, 0) + coef) % p
                    if nv:
                        vec[j] = nv
                    else:
                        vec.pop(j, None)
                try:
                    solver.solve(vec)
                except ValueError as exc:
                    raise AssertionError("∂(Ω_%d) 不落在 Ω_%d 中" % (n, n - 1)) from exc
                if boundary_chain(w, p):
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

    betti: Dict[int, int] = field(default_factory=dict)
    generators: Dict[int, List[Dict[Tuple[Any, ...], int]]] = field(default_factory=dict)
    prime: int = DEFAULT_PRIME
    max_degree: int = 0
    omega_dims: Dict[int, int] = field(default_factory=dict)
    path_counts: Dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        def enc_chain(chain: Mapping[Tuple[Any, ...], int]):
            return [{"path": list(path), "coef": int(coef)} for path, coef in chain.items()]

        return {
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
) -> HomologyResult:
    """计算高阶交互有向图（或展平有向图）的原始 GLMY 同调。"""
    cx = PrimitivePathComplex(digraph, max_degree=max_degree, prime=prime, max_paths=max_paths)
    return cx.homology(with_generators=with_generators)


# ===========================================================================
# 相对同调（利用对的长正合列计算，与定义 6.1 的商复形一致）
# ===========================================================================

def _embed_index_vector(
    vec: Mapping[int, int],
    src_paths: Sequence[Tuple[Any, ...]],
    dst_index: Mapping[Tuple[Any, ...], int],
    p: int,
) -> SparseVector:
    out: SparseVector = {}
    for j, c in vec.items():
        path = src_paths[j]
        k = dst_index.get(path)
        if k is None:
            raise ValueError("子对象路径 %r 不在环境图的允许路径中" % (path,))
        nv = (out.get(k, 0) + int(c)) % p
        if nv:
            out[k] = nv
        else:
            out.pop(k, None)
    return out


def _embed_path_chain(
    chain: Mapping[Tuple[Any, ...], int],
    dst_index: Mapping[Tuple[Any, ...], int],
    p: int,
) -> SparseVector:
    out: SparseVector = {}
    for path, coef in chain.items():
        k = dst_index.get(path)
        if k is None:
            raise ValueError("路径 %r 不在目标图允许路径中" % (path,))
        nv = (out.get(k, 0) + int(coef)) % p
        if nv:
            out[k] = nv
        else:
            out.pop(k, None)
    return out


def induced_homology_rank(small: PrimitivePathComplex, big: PrimitivePathComplex, degree: int) -> int:
    """计算包含映射诱导的 ``rank(H_degree(small) → H_degree(big))``。"""
    p = big.prime
    echelon = SparseEchelon(p)
    for vec in big.boundary_image_basis(degree):
        echelon.add(vec)
    rank_b = echelon.rank
    dst_index = big.path_index[degree]
    for chain in small.cycle_basis_paths(degree):
        vec = _embed_path_chain(chain, dst_index, p)
        echelon.add(vec)
    return echelon.rank - rank_b


def relative_homology(
    G: HigherOrderDigraph,
    G0: HigherOrderDigraph,
    max_degree: int = 2,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> HomologyResult:
    """计算相对同调 ``H_n(G, G0)``（定义 6.1），``G0`` 必须为 ``G`` 的子高阶交互有向图。

    实现说明：使用对的长正合列（命题 6.3）计算 Betti 数：
    ``β_n(G,G0) = β_n(G) + β_{n-1}(G0) - r_n - r_{n-1}``，
    其中 ``r_n = rank(H_n(G0) → H_n(G))``。与直接构造商复形 ``Ω_n(G)/Ω_n(G0)``
    的结果一致（见测试中的独立对照）。
    """
    if not isinstance(G, HigherOrderDigraph) or not isinstance(G0, HigherOrderDigraph):
        raise TypeError("G 与 G0 必须是 HigherOrderDigraph")
    if not G0.is_subobject_of(G):
        raise ValueError("G0 必须是 G 的子高阶交互有向图")
    big = PrimitivePathComplex(G, max_degree=max_degree, prime=prime, max_paths=max_paths)
    small = PrimitivePathComplex(G0, max_degree=max_degree, prime=prime, max_paths=max_paths)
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
    )


# ===========================================================================
# 严格同态诱导的链映射 / 同调映射（第 5.1 节）
# ===========================================================================

@dataclass
class InducedHomologyMap:
    """严格同态 f 在 degree 维原始 GLMY 同调上诱导的线性映射。

    ``matrix`` 形状为 ``β_degree(H) × β_degree(G)``（行 = 目标同调基，列 = 定义域同调基）。
    """

    degree: int
    matrix: List[List[int]]
    domain_betti: int
    codomain_betti: int
    prime: int = DEFAULT_PRIME

    def to_dict(self) -> Dict[str, Any]:
        return {
            "degree": self.degree,
            "matrix": [[int(x) for x in row] for row in self.matrix],
            "domain_betti": self.domain_betti,
            "codomain_betti": self.codomain_betti,
            "prime": self.prime,
        }


def _map_chain_under_strict_map(
    chain: Mapping[Tuple[Any, ...], int],
    f: Mapping[Any, Any],
    dst_index: Mapping[Tuple[Any, ...], int],
    p: int,
) -> SparseVector:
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
        nv = (out.get(k, 0) + int(coef)) % p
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
    p: int,
) -> Dict[int, List[List[int]]]:
    maps: Dict[int, List[List[int]]] = {}
    for n in range(max_degree + 1):
        dH = ch.dim_omega(n)
        dG = cg.dim_omega(n)
        mat = [[0] * dG for _ in range(dH)]
        if dH and dG:
            solver = ch.coordinate_solver(n)
            dst_index = ch.path_index[n]
            for j, chain in enumerate(cg.omega[n]):
                vec = _map_chain_under_strict_map(chain, f, dst_index, p)
                if not vec:
                    continue
                coords = solver.solve(vec)
                for i, val in coords.items():
                    mat[i][j] = val % p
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
) -> Dict[int, List[List[int]]]:
    """严格同态 f: G→H 诱导的链映射 ``f_#: Ω_n(G)→Ω_n(H)``（命题 5.2）。

    返回 ``{n: 矩阵}``，矩阵形状为 ``dim Ω_n(H) × dim Ω_n(G)``，行/列分别为 Ω_n(H)/Ω_n(G) 的基坐标。
    """
    f = validate_digraph_map(G, H, mapping, strict=True)
    cg = PrimitivePathComplex(G, max_degree=max_degree, prime=prime, max_paths=max_paths)
    ch = PrimitivePathComplex(H, max_degree=max_degree, prime=prime, max_paths=max_paths)
    return _induced_chain_from_complexes(cg, ch, f, max_degree, ch.prime)


def induced_homology_map(
    G: HigherOrderDigraph,
    H: HigherOrderDigraph,
    mapping: Mapping[Any, Any],
    degree: int = 1,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> InducedHomologyMap:
    """严格同态 f 在原始 GLMY 同调群上诱导的映射 ``f_*: H_degree(G)→H_degree(H)``（命题 5.4）。"""
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise ValueError("degree 必须是非负整数")
    f = validate_digraph_map(G, H, mapping, strict=True)
    cg = PrimitivePathComplex(G, max_degree=degree, prime=prime, max_paths=max_paths)
    ch = PrimitivePathComplex(H, max_degree=degree, prime=prime, max_paths=max_paths)
    p = ch.prime
    domain_gens = cg.homology_generators_chains(degree)
    boundary_vecs = [dict(v) for v in ch.boundary_image_basis(degree)]
    codomain_gens_chains = ch.homology_generators_chains(degree)
    codomain_vecs = [
        _chain_to_index_vector(chain, ch.path_index[degree], p) for chain in codomain_gens_chains
    ]
    beta_G = len(domain_gens)
    beta_H = len(codomain_vecs)
    matrix = [[0] * beta_G for _ in range(beta_H)]
    if beta_G:
        solver = CoordinateSolver(boundary_vecs + codomain_vecs, p)
        offset = len(boundary_vecs)
        dst_index = ch.path_index[degree]
        for j, chain in enumerate(domain_gens):
            w = _map_chain_under_strict_map(chain, f, dst_index, p)
            coords = solver.solve(w)
            for i in range(beta_H):
                matrix[i][j] = int(coords.get(offset + i, 0)) % p
    return InducedHomologyMap(
        degree=degree,
        matrix=matrix,
        domain_betti=beta_G,
        codomain_betti=beta_H,
        prime=p,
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
) -> Dict[str, Any]:
    """核对 Mayer–Vietoris 引理 6.6 的两个条件（限次数 ``max_degree``）。

    * 并/交：``G = G1 ∪ G2``，``G0 = G1 ∩ G2``（按项集合）；
    * 条件 A：``G`` 中每条允许路径都完全落在 ``G1`` 或 ``G2`` 中；
    * 条件 B：``d_p: Ω_p(G1) ⊕ Ω_p(G2) → Ω_p(G), (a,b) ↦ j1#(a) − j2#(b)`` 满射。

    返回 ``{"holds", "path_containment", "surjective", "checked_through_degree", "path_details", "surj_details", "union", "intersection"}``。
    满足条件时，定理 6.7 的 Mayer–Vietoris 长正合列成立。
    """
    G = HigherOrderDigraph.from_terms(G1.terms | G2.terms, auto_close=False, validate=True)
    G0 = HigherOrderDigraph.from_terms(G1.terms & G2.terms, auto_close=False, validate=True)
    p = validate_prime(prime)
    cx = PrimitivePathComplex(G, max_degree=max_degree, prime=p, max_paths=max_paths)
    c1 = PrimitivePathComplex(G1, max_degree=max_degree, prime=p, max_paths=max_paths)
    c2 = PrimitivePathComplex(G2, max_degree=max_degree, prime=p, max_paths=max_paths)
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
        echelon = SparseEchelon(p)
        idx_g = cx.path_index[n]
        for small in (c1, c2):
            for chain in small.omega[n]:
                vec = _embed_path_chain(chain, idx_g, p)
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
) -> Tuple[List[PrimitivePathComplex], Dict[Tuple[int, int], int]]:
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise ValueError("degree 必须是非负整数")
    p = validate_prime(prime)
    flats = [G.filtration_flat(level) for level in range(G.order + 1)]
    complexes = [
        PrimitivePathComplex(fl, max_degree=degree, prime=p, max_paths=max_paths)
        for fl in flats
    ]
    nlev = len(complexes)
    cycle_chains = [cx.cycle_basis_paths(degree) for cx in complexes]
    boundary_vecs = [cx.boundary_image_basis(degree) for cx in complexes]
    R: Dict[Tuple[int, int], int] = {}
    for i in range(nlev):
        for j in range(i, nlev):
            idx_j = complexes[j].path_index[degree]
            echelon = SparseEchelon(p)
            for vec in boundary_vecs[j]:
                echelon.add(vec)
            rank_b = echelon.rank
            for chain in cycle_chains[i]:
                vec = _embed_path_chain(chain, idx_j, p)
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
) -> Dict[Tuple[int, int], int]:
    """返回骨架过滤持续模的秩不变量 ``{(i,j): rank(H_degree(D^i)→H_degree(D^j))}``（i<=j）。"""
    _, R = _skeleton_rank_data(G, degree, prime=prime, max_paths=max_paths)
    return R


def skeleton_persistence(
    G: HigherOrderDigraph,
    degree: int = 1,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> List[Dict[str, Any]]:
    """计算 ``G`` 的骨架过滤在给定维数 ``degree`` 上的持续条形码。

    返回列表：``[{"degree", "birth", "death" (int 或 None=∞), "multiplicity"}, ...]``。
    ``death`` 是“进入该骨架层级时消失”的层级编号，沿用论文例 7.2 的区间记号。
    """
    complexes, R = _skeleton_rank_data(G, degree, prime=prime, max_paths=max_paths)
    nlev = len(complexes)

    def get(i: int, j: int) -> int:
        if i < 0 or j < 0 or i > j:
            return 0
        return int(R.get((i, j), 0))

    bars: List[Dict[str, Any]] = []
    for b in range(nlev):
        # 有限死亡：在层级 d 进入时消失（d > b）
        for d in range(b + 1, nlev):
            mult = get(b, d - 1) - get(b - 1, d - 1) - get(b, d) + get(b - 1, d)
            if mult > 0:
                bars.append({"degree": degree, "birth": b, "death": d, "multiplicity": int(mult)})
        # 存活到最后一层：death = None（∞）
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
