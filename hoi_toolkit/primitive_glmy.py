# -*- coding: utf-8 -*-
"""高阶交互有向图的原始 GLMY 同调计算。

实现论文 *Primitive GLMY Homology of Higher-Order Interaction Digraphs*
（Dong–Zhong–Li）：

* 原始（非正则）路径链复形：保留全部允许路径；``Ω_n = {u ∈ A_n | ∂u ∈ A_{n-1}}``；
* ``H_n = ker ∂_n / im ∂_{n+1}``，系数取素域 ``F_p``（零依赖实现）；
* 由高阶交互有向图 ``G`` 出发：``H_n(G) := H_n(D(G))``，其中 D(G) 为关联展平有向图；
* 相对同调 ``H_n(G, G0)``（G0 为子高阶交互有向图）；
* 骨架过滤的交互阶持续同调条形码（定义 7.1、例 7.2）。

重要算法说明
------------
``Ω_n`` 不是“逐条筛选边界仍允许的 n-路径”，而是线性条件
``∂u ∈ A_{n-1}`` 的解空间：先枚举允许 n-路径，再把边界投影到非法
(n-1)-路径坐标上求核。这样即使用若干允许路径的非法面相互抵消也能正确进入 Ω_n。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .higher_order import FlatDigraph, HigherOrderDigraph, interaction_order, validate_digraph_map

__all__ = [
    "ComputationLimitError",
    "HomologyResult",
    "InducedHomologyMap",
    "PrimitivePathComplex",
    "primitive_homology",
    "relative_homology",
    "skeleton_persistence",
    "induced_chain_map",
    "induced_homology_map",
    "mayer_vietoris_conditions",
    "DEFAULT_PRIME",
]

DEFAULT_PRIME = 1_000_003  # 素域 F_p
DEFAULT_MAX_PATHS = 200_000


class ComputationLimitError(RuntimeError):
    """路径枚举超过预算时抛出（显式截断/限额，避免静默算错）。"""


# ===========================================================================
# 有限域线性代数（稠密，行主序；零第三方依赖）
# ===========================================================================

def _rref(rows: Sequence[Sequence[int]], ncols: int, p: int):
    """模素数 RREF。返回 (非零行列表, 主元列列表)。"""
    mat: List[List[int]] = []
    for row in rows:
        if len(row) != ncols:
            # 允许 [] 作为 0 行
            r = list(row) + [0] * (ncols - len(row))
        else:
            r = list(row)
        r = [int(x) % p for x in r]
        if any(r):
            mat.append(r)
    if not mat:
        return [], []
    m = len(mat)
    pivots: List[int] = []
    r = 0
    for col in range(ncols):
        piv = None
        for i in range(r, m):
            if mat[i][col]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            mat[r], mat[piv] = mat[piv], mat[r]
        inv = pow(mat[r][col], p - 2, p)
        row_r = mat[r]
        if inv != 1:
            row_r = [(x * inv) % p for x in row_r]
            mat[r] = row_r
        for i in range(m):
            if i != r and mat[i][col]:
                f = mat[i][col]
                row_i = mat[i]
                mat[i] = [(a - f * b) % p for a, b in zip(row_i, row_r)]
        pivots.append(col)
        r += 1
        if r == m:
            break
    return mat[:r], pivots


def _rank(rows: Sequence[Sequence[int]], ncols: int, p: int) -> int:
    if ncols <= 0:
        return 0
    _, pivots = _rref(rows, ncols, p)
    return len(pivots)


def _nullspace(rows: Sequence[Sequence[int]], ncols: int, p: int) -> List[List[int]]:
    """返回矩阵（rows × ncols）零空间的一组基，每个向量长度 ncols。"""
    if ncols == 0:
        return []
    mat, pivots = _rref(rows, ncols, p)
    pivots_set = set(pivots)
    free = [c for c in range(ncols) if c not in pivots_set]
    basis: List[List[int]] = []
    for f in free:
        vec = [0] * ncols
        vec[f] = 1
        for ri, pc in enumerate(pivots):
            vec[pc] = (-mat[ri][f]) % p
        basis.append(vec)
    return basis


def _solve_coords(basis_vecs: Sequence[Sequence[int]], target: Sequence[int], dim: int, p: int) -> List[int]:
    """求系数 x 使 sum_j x_j * basis_vecs[j] == target（均在 F_p^dim 中）。

    basis_vecs 可以线性相关；无解时抛 ValueError。
    """
    k = len(basis_vecs)
    # 增广矩阵：各行对应坐标 i，列为 k 个基向量系数 + 右端 target
    rows = []
    for i in range(dim):
        row = [basis_vecs[j][i] if i < len(basis_vecs[j]) else 0 for j in range(k)]
        row.append(target[i] if i < len(target) else 0)
        rows.append(row)
    mat, pivots = _rref(rows, k + 1, p)
    if any(pc == k for pc in pivots):
        raise ValueError("目标向量不在给定基张成的子空间内")
    x = [0] * k
    for ri, pc in enumerate(pivots):
        if pc < k:
            x[pc] = mat[ri][k] % p
    return x


# ===========================================================================
# 路径链与边界
# ===========================================================================

def boundary_chain(chain: Dict[Tuple[Any, ...], int], p: int) -> Dict[Tuple[Any, ...], int]:
    """对链（basis 路径 -> 系数）施加原始边界算子 ∂（不丢弃任何面）。"""
    acc: Dict[Tuple[Any, ...], int] = {}
    for path, coef in chain.items():
        coef %= p
        if not coef:
            continue
        for q in range(len(path)):
            face = path[:q] + path[q + 1:]
            val = acc.get(face, 0) + (coef if q % 2 == 0 else -coef)
            acc[face] = val % p
    return {k: v for k, v in acc.items() if v % p}


def chain_to_vector(chain: Dict[Tuple[Any, ...], int], index: Dict[Tuple[Any, ...], int], p: int) -> List[int]:
    vec = [0] * len(index)
    for path, coef in chain.items():
        if path not in index:
            raise KeyError("路径 %r 不在目标路径基中" % (path,))
        vec[index[path]] = (vec[index[path]] + coef) % p
    return vec


def vector_to_chain(vec: Sequence[int], paths: Sequence[Tuple[Any, ...]]) -> Dict[Tuple[Any, ...], int]:
    return {paths[j]: c for j, c in enumerate(vec) if c}


# ===========================================================================
# 原始 GLMY 链复形
# ===========================================================================

class PrimitivePathComplex:
    """原始 GLMY 链复形 Ω_*(D)，D 为普通有向图（由 FlatDigraph 给出）。

    参数
    ----
    digraph : FlatDigraph | HigherOrderDigraph
        若传 HigherOrderDigraph，内部自动展平为 D(G)。
    max_degree : int
        同调最高次数（计算 H_0..H_max_degree，需建 Ω 到 max_degree+1）。
    prime : int
        素域特征。
    max_paths : int
        任一维允许路径数量上限；超出抛 ComputationLimitError。
    """

    def __init__(
        self,
        digraph: Union[FlatDigraph, HigherOrderDigraph],
        max_degree: int = 2,
        *,
        prime: int = DEFAULT_PRIME,
        max_paths: int = DEFAULT_MAX_PATHS,
    ) -> None:
        if max_degree < 0:
            raise ValueError("max_degree 必须 >= 0")
        if isinstance(digraph, HigherOrderDigraph):
            self.flat = digraph.flatten()
        elif isinstance(digraph, FlatDigraph):
            self.flat = digraph
        else:
            raise TypeError("需要 FlatDigraph 或 HigherOrderDigraph")
        self.prime = int(prime)
        if self.prime < 2:
            raise ValueError("prime 必须 >= 2")
        self.max_degree = int(max_degree)
        self.chain_top = self.max_degree + 1
        self.max_paths = int(max_paths)
        self.paths: Dict[int, List[Tuple[Any, ...]]] = {}
        self.path_index: Dict[int, Dict[Tuple[Any, ...], int]] = {}
        self.omega: Dict[int, List[Dict[Tuple[Any, ...], int]]] = {}
        self.D: Dict[int, List[List[int]]] = {}
        self._d_rank: Dict[int, int] = {}
        self._build_allowed_paths()
        self._build_omega()
        self._build_boundary_matrices()

    # ------------------------------------------------------------------ 路径
    def _build_allowed_paths(self) -> None:
        verts = list(self.flat.vertices)
        paths0 = [(v,) for v in verts]
        self.paths[0] = paths0
        for n in range(1, self.chain_top + 1):
            prev = self.paths[n - 1]
            if not prev:
                self.paths[n] = []
                continue
            nxt: List[Tuple[Any, ...]] = []
            out = self.flat.out_neighbors
            limit = self.max_paths
            for path in prev:
                last = path[-1]
                for w in out(last):
                    nxt.append(path + (w,))
                    if len(nxt) > limit:
                        raise ComputationLimitError(
                            "允许 %d-路径数超过预算 max_paths=%d；请降低 max_degree 或增大 max_paths" % (n, limit))
            self.paths[n] = nxt
        for n in range(self.chain_top + 1):
            self.path_index[n] = {path: i for i, path in enumerate(self.paths[n])}

    # ------------------------------------------------------------------ Ω_n
    def _build_omega(self) -> None:
        p = self.prime
        # Ω_0 = A_0
        self.omega[0] = [{(v,): 1} for v in self.flat.vertices]
        for n in range(1, self.chain_top + 1):
            cols = self.paths[n]
            if not cols:
                self.omega[n] = []
                continue
            allowed_prev = set(self.paths[n - 1])
            forbidden: Dict[Tuple[Any, ...], int] = {}
            faces_per_path: List[List[Tuple[int, int]]] = []
            for path in cols:
                faces_here: List[Tuple[int, int]] = []
                for q in range(n + 1):
                    face = path[:q] + path[q + 1:]
                    if face not in allowed_prev:
                        rid = forbidden.get(face)
                        if rid is None:
                            rid = len(forbidden)
                            forbidden[face] = rid
                        coef = 1 if q % 2 == 0 else -1
                        faces_here.append((rid, coef))
                faces_per_path.append(faces_here)
            if not forbidden:
                # 所有面都允许：Ω_n = A_n
                self.omega[n] = [{path: 1} for path in cols]
                continue
            # 行 = 非法 (n-1)-路径，列 = 允许 n-路径；核 = Ω_n
            mat = [[0] * len(cols) for _ in range(len(forbidden))]
            for j, faces_here in enumerate(faces_per_path):
                for rid, coef in faces_here:
                    mat[rid][j] = (mat[rid][j] + coef) % p
            kern = _nullspace(mat, len(cols), p)
            basis = []
            for vec in kern:
                chain = {cols[j]: c for j, c in enumerate(vec) if c}
                if chain:
                    basis.append(chain)
            self.omega[n] = basis

    # ------------------------------------------------------------------ 边界
    def _build_boundary_matrices(self) -> None:
        p = self.prime
        for n in range(1, self.chain_top + 1):
            omega_n = self.omega[n]
            omega_prev = self.omega[n - 1]
            rows = [[0] * len(omega_n) for _ in range(len(omega_prev))]
            if not omega_n or not omega_prev:
                self.D[n] = rows
                continue
            ambient_dim = len(self.paths[n - 1])
            basis_prev_vecs = [chain_to_vector(ch, self.path_index[n - 1], p) for ch in omega_prev]
            for j, chain in enumerate(omega_n):
                w = boundary_chain(chain, p)
                vec = [0] * ambient_dim
                idx = self.path_index[n - 1]
                for path, coef in w.items():
                    if path not in idx:
                        raise RuntimeError("内部错误：Ω_n 元素的边界出现不允许路径 %r" % (path,))
                    vec[idx[path]] = (vec[idx[path]] + coef) % p
                coords = _solve_coords(basis_prev_vecs, vec, ambient_dim, p)
                for i, val in enumerate(coords):
                    if val:
                        rows[i][j] = val % p
            self.D[n] = rows

    # ------------------------------------------------------------------ 查询
    def dim_omega(self, n: int) -> int:
        return len(self.omega.get(n, ()))

    def rank_D(self, n: int) -> int:
        """∂_n: Ω_n -> Ω_{n-1} 的秩（n=0 时为 0）。"""
        if n <= 0:
            return 0
        if n not in self._d_rank:
            self._d_rank[n] = _rank(self.D[n], self.dim_omega(n), self.prime)
        return self._d_rank[n]

    def check_boundary_squared(self) -> bool:
        """验证 ∂_{n} ∂_{n+1} = 0（对已构造的所有 n）；失败抛 AssertionError。"""
        p = self.prime
        for n in range(1, self.chain_top):
            A = self.D[n + 1]  # rows dim Ω_n × cols dim Ω_{n+1}
            B = self.D[n]      # rows dim Ω_{n-1} × cols dim Ω_n
            if not A or not A[0] or not B:
                continue
            colsA = len(A[0])
            rowsB = len(B)
            colsB = len(B[0]) if B else 0
            # (B*A)[r][c] = sum_k B[r][k] A[k][c]
            for r in range(rowsB):
                Brow = B[r]
                for c in range(colsA):
                    s = 0
                    for k in range(colsB):
                        if Brow[k] and A[k][c]:
                            s += Brow[k] * A[k][c]
                    if s % p:
                        raise AssertionError("∂^2 != 0 at degree %d (r=%d,c=%d)" % (n, r, c))
        return True

    # ------------------------------------------------------------------ 同调
    def _cycles_coords(self, n: int) -> List[List[int]]:
        d = self.dim_omega(n)
        if d == 0:
            return []
        if n == 0:
            return [[1 if i == j else 0 for i in range(d)] for j in range(d)]
        return _nullspace(self.D[n], d, self.prime)

    def _chain_from_coords(self, n: int, coords: Sequence[int]) -> Dict[Tuple[Any, ...], int]:
        out: Dict[Tuple[Any, ...], int] = {}
        for c, basis_chain in zip(coords, self.omega[n]):
            if not c:
                continue
            for path, val in basis_chain.items():
                out[path] = (out.get(path, 0) + c * val) % self.prime
        return {k: v for k, v in out.items() if v}

    def generators(self, n: int) -> List[Dict[Tuple[Any, ...], int]]:
        """H_n 的一组代表闭链（按 Ω_n 基坐标选独立于边界像的闭链）。"""
        if n < 0 or n > self.max_degree:
            raise ValueError("n 超出计算次数范围 0..%d" % self.max_degree)
        d = self.dim_omega(n)
        if d == 0:
            return []
        cycles = self._cycles_coords(n)
        if not cycles:
            return []
        p = self.prime
        # 边界像列（在 Ω_n 坐标中）：D[n+1] 的列
        Dn1 = self.D.get(n + 1, [])
        if Dn1 and Dn1[0]:
            border = [[Dn1[r][c] for r in range(d)] for c in range(len(Dn1[0]))]
            border = [v for v in border if any(v)]
        else:
            border = []
        cur_rank = _rank(border, d, p) if border else 0
        selected_rows: List[List[int]] = list(border)
        chosen: List[List[int]] = []
        for cyc in cycles:
            cand = selected_rows + [cyc]
            nr = _rank(cand, d, p)
            if nr > cur_rank:
                cur_rank = nr
                selected_rows.append(cyc)
                chosen.append(cyc)
                if len(chosen) >= d:
                    break
        return [self._chain_from_coords(n, vec) for vec in chosen]

    def betti(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for n in range(self.max_degree + 1):
            d = self.dim_omega(n)
            b = d - self.rank_D(n) - self.rank_D(n + 1)
            out[n] = int(b)
        return out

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


# ===========================================================================
# 结果容器与便捷函数
# ===========================================================================

@dataclass
class HomologyResult:
    """原始 GLMY 同调结果。

    betti : {次数: Betti 数}
    generators : {次数: [闭链, ...]}，每条闭链为 {路径: 系数}（仅 with_generators=True 时填充）
    """

    betti: Dict[int, int] = field(default_factory=dict)
    generators: Dict[int, List[Dict[Tuple[Any, ...], int]]] = field(default_factory=dict)
    prime: int = DEFAULT_PRIME
    max_degree: int = 0
    omega_dims: Dict[int, int] = field(default_factory=dict)
    path_counts: Dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        def enc_chain(chain):
            return [{"path": list(path), "coef": int(coef)} for path, coef in chain.items()]

        return {
            "prime": self.prime,
            "max_degree": self.max_degree,
            "betti": {str(k): v for k, v in self.betti.items()},
            "omega_dims": {str(k): v for k, v in self.omega_dims.items()},
            "path_counts": {str(k): v for k, v in self.path_counts.items()},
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
# 相对同调
# ===========================================================================

def _independent_rows(rows: Sequence[Sequence[int]], ncols: int, p: int) -> List[List[int]]:
    if not rows or ncols <= 0:
        return []
    mat, _ = _rref(rows, ncols, p)
    return mat


def _complement_basis(span_rows: Sequence[Sequence[int]], dim: int, p: int):
    """给定 F_p^dim 的子空间基（行向量，可相关），返回 (基, 补空间标准基)。"""
    base = _independent_rows(span_rows, dim, p)
    cur = [list(r) for r in base]
    comp: List[List[int]] = []
    for i in range(dim):
        e = [0] * dim
        e[i] = 1
        nr = _rank(cur + [e], dim, p)
        if nr > len(cur):
            cur.append(e)
            comp.append(e)
            if len(cur) == dim:
                break
    return base, comp


def relative_homology(
    G: HigherOrderDigraph,
    G0: HigherOrderDigraph,
    max_degree: int = 2,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> HomologyResult:
    """计算相对同调 H_n(G, G0)（定义 6.1），G0 必须为 G 的子高阶交互有向图。"""
    if not G0.is_subobject_of(G):
        raise ValueError("G0 必须是 G 的子高阶交互有向图")
    big = PrimitivePathComplex(G, max_degree=max_degree, prime=prime, max_paths=max_paths)
    small = PrimitivePathComplex(G0, max_degree=max_degree, prime=prime, max_paths=max_paths)
    p = prime
    top = big.chain_top

    # 每个 n：把 Ω_n(G0) 嵌入 Ω_n(G) 坐标，取补空间得商链群坐标
    S: Dict[int, List[List[int]]] = {}       # 独立子空间基（Ω_n(G) 坐标）
    comp: Dict[int, List[List[int]]] = {}    # 补空间基（Ω_n(G) 坐标，标准基向量）
    full: Dict[int, List[List[int]]] = {}    # S + comp，构成 Ω_n(G) 的一组基
    for n in range(top + 1):
        dim_big = big.dim_omega(n)
        dim_small = small.dim_omega(n)
        emb: List[List[int]] = []
        if dim_big and dim_small:
            basis_big_vecs = [chain_to_vector(ch, big.path_index[n], p) for ch in big.omega[n]]
            ambient = len(big.paths[n])
            for ch0 in small.omega[n]:
                v = chain_to_vector(ch0, big.path_index[n], p)
                coords = _solve_coords(basis_big_vecs, v, ambient, p)
                if any(coords):
                    emb.append(coords)
        base, comp_n = _complement_basis(emb, dim_big, p)
        S[n] = base
        comp[n] = comp_n
        full[n] = [list(r) for r in base] + [list(r) for r in comp_n]

    # 相对边界 Drel[n]: Q_n -> Q_{n-1}
    Drel: Dict[int, List[List[int]]] = {}
    for n in range(1, top + 1):
        qprev = len(comp[n - 1])
        qn = len(comp[n])
        rows = [[0] * qn for _ in range(qprev)]
        if qn and qprev:
            Dbig = big.D[n]  # rows dimΩ_{n-1}(G) × cols dimΩ_n(G)
            dim_prev = big.dim_omega(n - 1)
            for j, cvec in enumerate(comp[n]):
                # v = Dbig * cvec
                v = [0] * dim_prev
                for r in range(dim_prev):
                    row = Dbig[r]
                    s = 0
                    for k, ck in enumerate(cvec):
                        if ck and row[k]:
                            s += row[k] * ck
                    v[r] = s % p
                coords = _solve_coords(full[n - 1], v, dim_prev, p)
                start = len(S[n - 1])
                for i in range(qprev):
                    rows[i][j] = coords[start + i] % p
        Drel[n] = rows

    betti: Dict[int, int] = {}
    qdims: Dict[int, int] = {}
    for n in range(max_degree + 1):
        qn = len(comp[n])
        qdims[n] = qn
        rk_n = _rank(Drel[n], qn, p) if n >= 1 else 0
        q1 = len(comp[n + 1])
        rk_next = _rank(Drel[n + 1], q1, p) if n + 1 in Drel else 0
        betti[n] = int(qn - rk_n - rk_next)
    return HomologyResult(
        betti=betti, generators={}, prime=prime, max_degree=max_degree,
        omega_dims=qdims, path_counts={n: len(big.paths[n]) for n in range(max_degree + 1)},
    )


# ===========================================================================
# 严格同态诱导的链映射 / 同调映射（第 5.1 节）
# ===========================================================================

@dataclass
class InducedHomologyMap:
    """严格同态 f 在 degree 维原始 GLMY 同调上诱导的线性映射。"""

    degree: int
    matrix: List[List[int]]          # rows = β_degree(H), cols = β_degree(G)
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


def _induced_chain_from_complexes(cg: PrimitivePathComplex, ch: PrimitivePathComplex,
                                  f: Dict[Any, Any], max_degree: int, p: int):
    maps: Dict[int, List[List[int]]] = {}
    for n in range(max_degree + 1):
        dH = ch.dim_omega(n)
        dG = cg.dim_omega(n)
        mat = [[0] * dG for _ in range(dH)]
        if dH and dG:
            ambient = len(ch.paths[n])
            idx_h = ch.path_index[n]
            basis_h = [chain_to_vector(chn, idx_h, p) for chn in ch.omega[n]]
            for j, chain in enumerate(cg.omega[n]):
                vec = [0] * ambient
                for path, coef in chain.items():
                    try:
                        mp = tuple(f[v] for v in path)
                    except KeyError as exc:
                        raise ValueError("映射未定义在路径顶点 %r 上" % (exc.args[0],)) from exc
                    if mp not in idx_h:
                        raise ValueError("严格同态的像路径 %r 不是目标图的允许路径" % (mp,))
                    vec[idx_h[mp]] = (vec[idx_h[mp]] + coef) % p
                coords = _solve_coords(basis_h, vec, ambient, p)
                for i, val in enumerate(coords):
                    if val:
                        mat[i][j] = val % p
        maps[n] = mat
    return maps


def induced_chain_map(
    G: HigherOrderDigraph,
    H: HigherOrderDigraph,
    mapping: Dict[Any, Any],
    max_degree: int = 2,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> Dict[int, List[List[int]]]:
    """严格同态 f: G→H 诱导的链映射 f_#: Ω_n(G)→Ω_n(H)（命题 5.2）。

    返回 ``{n: 矩阵}``，矩阵形状为 ``dim Ω_n(H) × dim Ω_n(G)``，行/列分别为 Ω_n(H)/Ω_n(G) 的基坐标。
    """
    f = validate_digraph_map(G, H, mapping, strict=True)
    cg = PrimitivePathComplex(G, max_degree=max_degree, prime=prime, max_paths=max_paths)
    ch = PrimitivePathComplex(H, max_degree=max_degree, prime=prime, max_paths=max_paths)
    return _induced_chain_from_complexes(cg, ch, f, max_degree, prime)


def _homology_quotient_data(cx: PrimitivePathComplex, n: int, p: int) -> Dict[str, Any]:
    d = cx.dim_omega(n)
    cycles = cx._cycles_coords(n) if d else []
    Dn1 = cx.D.get(n + 1, [])
    bcols: List[List[int]] = []
    if Dn1 and Dn1[0]:
        for c in range(len(Dn1[0])):
            v = [Dn1[r][c] for r in range(d)]
            if any(v):
                bcols.append(v)
    B = _independent_rows(bcols, d, p) if bcols else []
    cur = [list(r) for r in B]
    Q: List[List[int]] = []
    for cyc in cycles:
        if _rank(cur + [cyc], d, p) > len(cur):
            cur.append(cyc)
            Q.append(cyc)
    return {"dim": d, "cycles": cycles, "boundary": B, "quotient": Q}


def induced_homology_map(
    G: HigherOrderDigraph,
    H: HigherOrderDigraph,
    mapping: Dict[Any, Any],
    degree: int = 1,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> InducedHomologyMap:
    """严格同态 f 在原始 GLMY 同调群上诱导的映射 f_*: H_degree(G)→H_degree(H)（命题 5.4）。"""
    f = validate_digraph_map(G, H, mapping, strict=True)
    cg = PrimitivePathComplex(G, max_degree=degree, prime=prime, max_paths=max_paths)
    ch = PrimitivePathComplex(H, max_degree=degree, prime=prime, max_paths=max_paths)
    chain = _induced_chain_from_complexes(cg, ch, f, degree, prime)
    dg = _homology_quotient_data(cg, degree, prime)
    dh = _homology_quotient_data(ch, degree, prime)
    QG, QH = dg["quotient"], dh["quotient"]
    BH, dH = dh["boundary"], dh["dim"]
    beta_G, beta_H = len(QG), len(QH)
    matrix = [[0] * beta_G for _ in range(beta_H)]
    if beta_G and beta_H:
        full_h = [list(r) for r in BH] + [list(r) for r in QH]
        M = chain[degree]
        for j, q in enumerate(QG):
            w = [0] * dH
            for i in range(dH):
                s = 0
                row = M[i]
                for k, ck in enumerate(q):
                    if ck and row[k]:
                        s += row[k] * ck
                w[i] = s % prime
            coords = _solve_coords(full_h, w, dH, prime)
            for i in range(beta_H):
                matrix[i][j] = coords[len(BH) + i] % prime
    return InducedHomologyMap(degree=degree, matrix=matrix,
                              domain_betti=beta_G, codomain_betti=beta_H, prime=prime)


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
    """核对 Mayer–Vietoris 引理 6.6 的两个条件（限次数 max_degree+1）。

    * 并/交：G = G1∪G2，G0 = G1∩G2（按项集合）；
    * 条件 A：G 中每条允许基本路径都完全落在 G1 或 G2 中；
    * 条件 B：d_p: Ω_p(G1) ⊕ Ω_p(G2) → Ω_p(G), (a,b) ↦ j1#(a) − j2#(b) 满射。

    返回 {"holds", "path_containment", "surjective", "checked_through_degree", "details"}。
    满足条件时，定理 6.7 的 Mayer–Vietoris 长正合列成立。
    """
    G = HigherOrderDigraph.from_terms(G1.terms | G2.terms, auto_close=False, validate=True)
    G0 = HigherOrderDigraph.from_terms(G1.terms & G2.terms, auto_close=False, validate=True)
    p = prime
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
            in1 = all(v in v1 for v in path) and all((path[i], path[i + 1]) in e1
                                                      for i in range(len(path) - 1))
            in2 = all(v in v2 for v in path) and all((path[i], path[i + 1]) in e2
                                                      for i in range(len(path) - 1))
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
        if cx.dim_omega(n) and len(cx.omega[n]) == 0:
            rank = 0
        else:
            basis_g = [chain_to_vector(chn, cx.path_index[n], p) for chn in cx.omega[n]]
            ambient = len(cx.paths[n])
            imgs: List[List[int]] = []
            for small in (c1, c2):
                idx_g = cx.path_index[n]
                for chn in small.omega[n]:
                    vec = [0] * ambient
                    for path, coef in chn.items():
                        if path not in idx_g:
                            raise ValueError("子图路径 %r 不在并图允许路径中" % (path,))
                        vec[idx_g[path]] = (vec[idx_g[path]] + coef) % p
                    coords = _solve_coords(basis_g, vec, ambient, p)
                    if any(coords):
                        imgs.append(coords)
            rank = _rank(imgs, dim_g, p) if imgs else 0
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

def skeleton_persistence(
    G: HigherOrderDigraph,
    degree: int = 1,
    *,
    prime: int = DEFAULT_PRIME,
    max_paths: int = DEFAULT_MAX_PATHS,
) -> List[Dict[str, Any]]:
    """计算 G 的骨架过滤在给定维数 degree 上的持续条形码。

    返回列表：[{"degree", "birth", "death" (int 或 None=∞), "multiplicity"}, ...]
    其中 ``death`` 是“进入该骨架层级时消失”的层级编号，沿用论文例 7.2 的区间记号。
    """
    if degree < 0:
        raise ValueError("degree 必须 >= 0")
    p = prime
    flats = [G.filtration_flat(level) for level in range(G.order + 1)]
    complexes = [
        PrimitivePathComplex(fl, max_degree=degree, prime=p, max_paths=max_paths)
        for fl in flats
    ]
    nlev = len(complexes)
    dims: List[int] = []
    cycles: List[List[Dict[Tuple[Any, ...], int]]] = []
    bcols: List[List[List[int]]] = []
    rankB: List[int] = []
    basis_vecs: List[List[List[int]]] = []

    for cx in complexes:
        dk = cx.dim_omega(degree)
        dims.append(dk)
        if dk == 0:
            basis_vecs.append([])
            cycles.append([])
            bcols.append([])
            rankB.append(0)
            continue
        # Ω_degree 基在允许 degree-路径坐标下的向量
        bv = [chain_to_vector(ch, cx.path_index[degree], p) for ch in cx.omega[degree]]
        basis_vecs.append(bv)
        cyc_coords = cx._cycles_coords(degree)
        cycles.append([cx._chain_from_coords(degree, vec) for vec in cyc_coords])
        # 边界像基（Ω_degree 坐标）：D_{degree+1} 的列
        mat = cx.D[degree + 1]
        cols: List[List[int]] = []
        for c in range(cx.dim_omega(degree + 1)):
            col = [mat[r][c] for r in range(dk)]
            if any(col):
                cols.append(col)
        bcols.append(cols)
        rankB.append(_rank(cols, dk, p) if cols else 0)

    # 秩不变量 R[p][q] = rank(H_degree(D^p) -> H_degree(D^q))
    R: Dict[Tuple[int, int], int] = {}
    for i in range(nlev):
        R[(i, i)] = dims[i] - (rankB[i] if dims[i] else 0) - (
            _rank(complexes[i].D[degree], dims[i], p) if degree >= 1 and dims[i] else 0)
        # 上面直接用 Betti 公式更直观：dim Ω_k - rank D_k - rank D_{k+1}
    for i in range(nlev):
        for j in range(i, nlev):
            if i == j:
                continue
            dimq = dims[j]
            if dimq == 0:
                R[(i, j)] = 0
                continue
            images: List[List[int]] = []
            idx_q = complexes[j].path_index[degree]
            ambient_q = len(complexes[j].paths[degree])
            for chain in cycles[i]:
                # 同一条链在 level j 的路径坐标（路径不变，只是允许集扩大）
                vec = [0] * ambient_q
                for path, coef in chain.items():
                    vec[idx_q[path]] = (vec[idx_q[path]] + coef) % p
                coords = _solve_coords(basis_vecs[j], vec, ambient_q, p)
                if any(coords):
                    images.append(coords)
            rows = bcols[j] + images
            total = _rank(rows, dimq, p) if rows else 0
            R[(i, j)] = total - rankB[j]

    def get(i: int, j: int) -> int:
        if i < 0 or i > j:
            return 0
        return R.get((i, j), 0)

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


def format_barcode(bars: Sequence[Dict[str, Any]]) -> str:
    """把条形码格式化为论文风格，如 ``[0,∞), [0,1]x3, [1,2]x2``。"""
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
