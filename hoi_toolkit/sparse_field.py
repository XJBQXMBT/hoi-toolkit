# -*- coding: utf-8 -*-
"""稀疏有限域线性代数（``F_p`` 上精确、零第三方依赖）。

本模块只做计算内核，供 :mod:`hoi_toolkit.primitive_glmy` 使用。所有向量均以
``dict[int, int]`` 表示：键为坐标（列）下标，值为 ``1..p-1`` 的非零系数；零向量
写作空字典。这样在路径同调这类「每列只有少数非零元」的矩阵上可以避开稠密
高斯消元的 O(n^3) 退化，同时保持完全精确。

约定
----
* 主元总是取当前向量的**最大**非零坐标（``max(vec)``）。这样消元过程中
  新主元严格下降，算法的终止性与坐标求解的正确性容易验证；
* 所有运算均在素域 ``F_p`` 上完成，边界输入由 :func:`validate_prime` 检查；
* 增量基（:class:`SparseEchelon`）用于快速求秩；带组合系数的
  :func:`kernel_of_columns` 用于求线性映射的核；:class:`CoordinateSolver`
  用于把向量表示为给定基底的坐标（诱导链映射、同调映射与相对同调需要）。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SparseVector = Dict[int, int]

__all__ = [
    "SparseVector",
    "is_prime",
    "validate_prime",
    "clean_vector",
    "sparse_add_scaled",
    "sparse_rank",
    "SparseEchelon",
    "kernel_of_columns",
    "CoordinateSolver",
]


# ---------------------------------------------------------------------------
# 素域检查
# ---------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    """确定性 Miller–Rabin 素性检验（对 64 位整数使用已知基底集）。"""
    if isinstance(n, bool) or not isinstance(n, int):
        return False
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for q in small_primes:
        if n % q == 0:
            return n == q
    d = n - 1
    s = 0
    while d % 2 == 0:
        s += 1
        d //= 2
    # 对于 n < 2^64 这组基底是确定性的（Jim Sinclair 等的结果）
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def validate_prime(p: int) -> int:
    """检查 ``p`` 是 >= 2 的素数；否则抛 ``ValueError``。"""
    if isinstance(p, bool) or not isinstance(p, int):
        raise ValueError("素数域特征 prime 必须是整数，收到 %r" % (p,))
    if p < 2 or not is_prime(p):
        raise ValueError("素数域特征 prime 必须是素数（且 >= 2），收到 %r" % (p,))
    return p


# ---------------------------------------------------------------------------
# 稀疏向量工具
# ---------------------------------------------------------------------------

def clean_vector(vector: Mapping[int, int], p: int) -> SparseVector:
    """规范化稀疏向量：系数模 p、去零。"""
    out: SparseVector = {}
    for k, v in vector.items():
        nv = int(v) % p
        if nv:
            out[int(k)] = nv
    return out


def sparse_add_scaled(target: SparseVector, source: Mapping[int, int], scale: int, p: int) -> None:
    """就地执行 ``target += scale * source``（模 p）。"""
    factor = int(scale) % p
    if not factor:
        return
    for k, v in source.items():
        nv = (target.get(k, 0) + factor * v) % p
        if nv:
            target[k] = nv
        else:
            target.pop(k, None)


def _scale_inplace(vec: SparseVector, scale: int, p: int) -> None:
    factor = int(scale) % p
    if factor == 1:
        return
    if factor == 0:
        vec.clear()
        return
    for k in list(vec.keys()):
        nv = (vec[k] * factor) % p
        if nv:
            vec[k] = nv
        else:
            del vec[k]


def _subtract_multiple(target: SparseVector, source: Mapping[int, int], factor: int, p: int) -> None:
    """就地执行 ``target -= factor * source``（模 p），并清理零元。"""
    f = int(factor) % p
    if not f:
        return
    for k, v in source.items():
        nv = (target.get(k, 0) - f * v) % p
        if nv:
            target[k] = nv
        else:
            target.pop(k, None)


def _normalize_pivot(vec: SparseVector, p: int) -> None:
    """把向量首项（最大坐标）的系数缩放为 1。"""
    if not vec:
        return
    col = max(vec)
    inv = pow(vec[col], p - 2, p)
    if inv != 1:
        _scale_inplace(vec, inv, p)


# ---------------------------------------------------------------------------
# 增量基（求秩）
# ---------------------------------------------------------------------------

class SparseEchelon:
    """``F_p^m`` 的增量行阶梯基，用于快速判断线性相关性 / 求秩。

    维护 ``pivot -> normalized row``，其中 row 的最大非零坐标为 pivot 且值为 1。
    每次 :meth:`add` 把一个向量对现有基做消元；若余项非零则加入并返回 True，
    否则返回 False。时间复杂度约为 O(nnz * 基的稀疏度)，远比稠密 RREF 省时。
    """

    __slots__ = ("p", "_pivots")

    def __init__(self, p: int) -> None:
        self.p = validate_prime(p)
        self._pivots: Dict[int, SparseVector] = {}

    def __len__(self) -> int:
        return len(self._pivots)

    @property
    def rank(self) -> int:
        return len(self._pivots)

    def copy(self) -> "SparseEchelon":
        other = SparseEchelon.__new__(SparseEchelon)
        other.p = self.p
        other._pivots = {k: dict(v) for k, v in self._pivots.items()}
        return other

    def add(self, vector: Mapping[int, int]) -> bool:
        p = self.p
        v = clean_vector(vector, p)
        while v:
            col = max(v)
            row = self._pivots.get(col)
            if row is None:
                _normalize_pivot(v, p)
                self._pivots[col] = v
                return True
            factor = v[col]
            _subtract_multiple(v, row, factor, p)
        return False

    def reduce(self, vector: Mapping[int, int]) -> SparseVector:
        """返回向量模当前基的余项（不修改基）。"""
        p = self.p
        v = clean_vector(vector, p)
        while v:
            col = max(v)
            row = self._pivots.get(col)
            if row is None:
                break
            _subtract_multiple(v, row, v[col], p)
        return v

    def contains(self, vector: Mapping[int, int]) -> bool:
        return not self.reduce(vector)


def sparse_rank(vectors: Iterable[Mapping[int, int]], p: int) -> int:
    """一组稀疏向量的秩。"""
    echelon = SparseEchelon(p)
    for vec in vectors:
        echelon.add(vec)
    return len(echelon)


# ---------------------------------------------------------------------------
# 核：列向量之间的线性关系
# ---------------------------------------------------------------------------

def kernel_of_columns(columns: Sequence[Mapping[int, int]], p: int) -> List[SparseVector]:
    """求以 ``columns`` 为列的矩阵的核（右零空间）的一组基。

    返回列表，每个元素是 ``dict[列下标, 系数]``，表示
    ``sum_j x_j * columns[j] == 0``。每个相关列产生一个独立关系（该列下标处
    系数为 1），因此返回的关系构成核的一组基，维数为 ``列数 - 秩``。

    这是路径复形 ``Ω_n`` 构造的核心：把每个允许 n-路径的非法面投影写成
    一根稀疏列，核中的向量正是所有满足 ``∂u ∈ A_{n-1}`` 的链。
    """
    p = validate_prime(p)
    pivots: Dict[int, Tuple[SparseVector, SparseVector]] = {}
    relations: List[SparseVector] = []
    for j, raw in enumerate(columns):
        v = clean_vector(raw, p)
        combo: SparseVector = {j: 1}
        inserted = False
        while v:
            col = max(v)
            entry = pivots.get(col)
            if entry is None:
                inv = pow(v[col], p - 2, p)
                if inv != 1:
                    _scale_inplace(v, inv, p)
                    _scale_inplace(combo, inv, p)
                pivots[col] = (v, combo)
                inserted = True
                break
            row_vec, row_combo = entry
            factor = v[col]
            _subtract_multiple(v, row_vec, factor, p)
            _subtract_multiple(combo, row_combo, factor, p)
        if not inserted:
            # v == 0：得到关系 combo
            if combo:
                relations.append(combo)
    return relations


# ---------------------------------------------------------------------------
# 坐标求解
# ---------------------------------------------------------------------------

class CoordinateSolver:
    """把向量表示为给定（线性无关）基底的线性组合。

    构造时对基底做增量消元，同时记录每个阶梯行对应原基底的坐标变换。
    调用 :meth:`solve` 求 ``target = Σ x_j basis_j`` 的系数 ``x``（稀疏返回）。

    复杂度约为 O(求解向量非零元数 × 平均消元步数)，并且一次构造可重复求解；
    避免旧实现对每个右端项重复做稠密 RREF 的开销。
    """

    __slots__ = ("p", "_pivots")

    def __init__(self, basis_vectors: Sequence[Mapping[int, int]], p: int) -> None:
        self.p = validate_prime(p)
        self._pivots: Dict[int, Tuple[SparseVector, SparseVector]] = {}
        for j, raw in enumerate(basis_vectors):
            v = clean_vector(raw, self.p)
            trans: SparseVector = {j: 1}
            inserted = False
            while v:
                col = max(v)
                entry = self._pivots.get(col)
                if entry is None:
                    inv = pow(v[col], self.p - 2, self.p)
                    if inv != 1:
                        _scale_inplace(v, inv, self.p)
                        _scale_inplace(trans, inv, self.p)
                    self._pivots[col] = (v, trans)
                    inserted = True
                    break
                row_vec, row_trans = entry
                factor = v[col]
                _subtract_multiple(v, row_vec, factor, self.p)
                _subtract_multiple(trans, row_trans, factor, self.p)
            if not inserted:
                raise ValueError("CoordinateSolver: 第 %d 个基向量与前面的基向量线性相关" % j)

    @property
    def rank(self) -> int:
        return len(self._pivots)

    @property
    def ambient_dim(self) -> int:
        """基底向量所在空间的坐标幅度（主元最大值）。"""
        return max(self._pivots) if self._pivots else 0

    def solve(self, target: Mapping[int, int]) -> SparseVector:
        """返回坐标 ``x``；若 target 不在基张成的子空间内抛 ``ValueError``。"""
        p = self.p
        v = clean_vector(target, p)
        coords: SparseVector = {}
        while v:
            col = max(v)
            entry = self._pivots.get(col)
            if entry is None:
                raise ValueError("目标向量不在给定基张成的子空间内（剩余主元列 %d）" % col)
            row_vec, row_trans = entry
            factor = v[col]
            _subtract_multiple(v, row_vec, factor, p)
            for k, c in row_trans.items():
                nv = (coords.get(k, 0) + factor * c) % p
                if nv:
                    coords[k] = nv
                else:
                    coords.pop(k, None)
        return coords

    def contains(self, target: Mapping[int, int]) -> bool:
        try:
            self.solve(target)
            return True
        except ValueError:
            return False
