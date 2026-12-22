# -*- coding: utf-8 -*-
"""稀疏精确线性代数：素域 ``F_p`` 与有理数域 ``Q``（零第三方依赖）。

所有向量均以 ``dict[int, 标量]`` 表示：键为坐标（列）下标，值为非零系数；零向量
写作空字典。这样在路径同调这类「每列只有少数非零元」的矩阵上可以避开稠密
高斯消元的 O(n^3) 退化，同时保持完全精确。

域参数 ``p`` 可以是：
* 素数 ``int``：素域 ``F_p``（默认推荐，快）；
* ``None``、``"Q"``、``"QQ"`` 或 :data:`RATIONAL`：有理数域 ``Q``（精确特征 0，
  适合小/中等规模与核对挠元影响；运算用 ``fractions.Fraction``，较大图较慢）；
* 已有的域对象（:class:`PrimeField` / :class:`RationalField`）。

约定
----
* 主元总是取当前向量的**最大**非零坐标（``max(vec)``）。消元过程中主元严格下降，
  算法的终止性与坐标求解的正确性容易验证；
* 素域运算在模 ``p`` 下进行；有理数域运算为分数精确运算。
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

SparseVector = Dict[int, object]
FieldLike = Union[int, str, None, "Field"]

__all__ = [
    "SparseVector",
    "Field",
    "PrimeField",
    "RationalField",
    "RATIONAL",
    "as_field",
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
# 素性检查与域对象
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
    """检查 ``p`` 是 >= 2 且 < 2^64 的素数；否则抛 ``ValueError``。"""
    if isinstance(p, bool) or not isinstance(p, int):
        raise ValueError("素数域特征 prime 必须是整数，收到 %r" % (p,))
    if p < 2 or p >= (1 << 64) or not is_prime(p):
        raise ValueError("素数域特征 prime 必须是 [2, 2^64) 内的素数，收到 %r" % (p,))
    return p


class Field:
    """有限域/有理数域的抽象接口。"""

    name: str = "field"
    characteristic: Optional[int] = None

    def norm(self, x):
        raise NotImplementedError

    def add(self, a, b):
        raise NotImplementedError

    def sub(self, a, b):
        raise NotImplementedError

    def neg(self, a):
        raise NotImplementedError

    def mul(self, a, b):
        raise NotImplementedError

    def inv(self, a):
        raise NotImplementedError


class PrimeField(Field):
    """素域 ``F_p``，元素用 ``int``（0..p-1）表示。"""

    __slots__ = ("p",)
    name = "F_p"

    def __init__(self, p: int) -> None:
        self.p = validate_prime(p)
        self.characteristic = self.p

    def norm(self, x):
        return int(x) % self.p

    def add(self, a, b):
        return (a + b) % self.p

    def sub(self, a, b):
        return (a - b) % self.p

    def neg(self, a):
        return (-a) % self.p

    def mul(self, a, b):
        return (a * b) % self.p

    def inv(self, a):
        av = int(a) % self.p
        if not av:
            raise ZeroDivisionError("F_%d 中 0 没有逆元" % self.p)
        return pow(av, self.p - 2, self.p)


class RationalField(Field):
    """有理数域 ``Q``，元素用 :class:`fractions.Fraction` 表示。"""

    __slots__ = ()
    name = "Q"
    characteristic = 0

    def norm(self, x):
        return x if isinstance(x, Fraction) else Fraction(x)

    def add(self, a, b):
        return a + b

    def sub(self, a, b):
        return a - b

    def neg(self, a):
        return -a

    def mul(self, a, b):
        return a * b

    def inv(self, a):
        if not a:
            raise ZeroDivisionError("Q 中 0 没有逆元")
        return 1 / a


RATIONAL = RationalField()
_PRIME_FIELDS: Dict[int, PrimeField] = {}


def as_field(spec: FieldLike) -> Field:
    """把域参数规范成 :class:`Field` 对象。

    ``spec`` 为素数 ``int`` 时返回缓存/新建的 :class:`PrimeField`；
    为 ``None`` / ``"Q"`` / ``"QQ"`` / ``RATIONAL`` 时返回 :data:`RATIONAL`；
    已经是 :class:`Field` 的子类实例时直接返回。
    """
    if isinstance(spec, Field):
        return spec
    if isinstance(spec, str):
        key = spec.strip().upper()
        if key in ("Q", "QQ", "RATIONAL"):
            return RATIONAL
        raise ValueError("不支持的域 %r；请传素数 int 或 'Q'" % (spec,))
    if spec is None:
        return RATIONAL
    if isinstance(spec, bool) or not isinstance(spec, int):
        raise TypeError("域参数必须是素数 int、'Q' 或 Field 对象，收到 %r" % (spec,))
    field = _PRIME_FIELDS.get(spec)
    if field is None:
        field = PrimeField(spec)
        if len(_PRIME_FIELDS) < 128:
            _PRIME_FIELDS[spec] = field
    return field


# ---------------------------------------------------------------------------
# 稀疏向量工具
# ---------------------------------------------------------------------------

def clean_vector(vector: Mapping[int, object], field: FieldLike) -> SparseVector:
    """规范化稀疏向量：系数转到域中、去零。"""
    F = as_field(field)
    out: SparseVector = {}
    for k, v in vector.items():
        nv = F.norm(v)
        if nv:
            out[int(k)] = nv
    return out


def sparse_add_scaled(target: SparseVector, source: Mapping[int, object], scale, field: FieldLike) -> None:
    """就地执行 ``target += scale * source``。"""
    F = as_field(field)
    factor = F.norm(scale)
    if factor == 0:
        return
    for k, v in source.items():
        nv = F.add(target.get(k, 0), F.mul(factor, F.norm(v)))
        if nv:
            target[k] = nv
        else:
            target.pop(k, None)


def _scale_inplace(vec: SparseVector, scale, F: Field) -> None:
    factor = F.norm(scale)
    if factor == 1:
        return
    if factor == 0:
        vec.clear()
        return
    for k in list(vec.keys()):
        nv = F.mul(vec[k], factor)
        if nv:
            vec[k] = nv
        else:
            del vec[k]


def _subtract_multiple(target: SparseVector, source: Mapping[int, object], factor, F: Field) -> None:
    """就地执行 ``target -= factor * source``。"""
    f = F.norm(factor)
    if f == 0:
        return
    for k, v in source.items():
        nv = F.sub(target.get(k, 0), F.mul(f, v))
        if nv:
            target[k] = nv
        else:
            target.pop(k, None)


def _normalize_pivot(vec: SparseVector, F: Field) -> None:
    """把向量首项（最大坐标）的系数缩放为 1。"""
    if not vec:
        return
    col = max(vec)
    inv = F.inv(vec[col])
    if inv != 1:
        _scale_inplace(vec, inv, F)


# ---------------------------------------------------------------------------
# 增量基（求秩）
# ---------------------------------------------------------------------------

class SparseEchelon:
    """``F^m`` 的增量行阶梯基，用于快速判断线性相关性 / 求秩。

    维护 ``pivot -> normalized row``，其中 row 的最大非零坐标为 pivot 且值为 1。
    每次 :meth:`add` 把一个向量对现有基做消元；若余项非零则加入并返回 True，
    否则返回 False。
    """

    __slots__ = ("field", "p", "_pivots")

    def __init__(self, field: FieldLike) -> None:
        self.field = as_field(field)
        self.p = self.field.characteristic
        self._pivots: Dict[int, SparseVector] = {}

    def __len__(self) -> int:
        return len(self._pivots)

    @property
    def rank(self) -> int:
        return len(self._pivots)

    def copy(self) -> "SparseEchelon":
        other = SparseEchelon.__new__(SparseEchelon)
        other.field = self.field
        other.p = self.p
        other._pivots = {k: dict(v) for k, v in self._pivots.items()}
        return other

    def add(self, vector: Mapping[int, object]) -> bool:
        F = self.field
        v = clean_vector(vector, F)
        while v:
            col = max(v)
            row = self._pivots.get(col)
            if row is None:
                _normalize_pivot(v, F)
                self._pivots[col] = v
                return True
            factor = v[col]
            _subtract_multiple(v, row, factor, F)
        return False

    def reduce(self, vector: Mapping[int, object]) -> SparseVector:
        """返回向量模当前基的余项（不修改基）。"""
        F = self.field
        v = clean_vector(vector, F)
        while v:
            col = max(v)
            row = self._pivots.get(col)
            if row is None:
                break
            _subtract_multiple(v, row, v[col], F)
        return v

    def contains(self, vector: Mapping[int, object]) -> bool:
        return not self.reduce(vector)


def sparse_rank(vectors: Iterable[Mapping[int, object]], field: FieldLike) -> int:
    """一组稀疏向量的秩。"""
    echelon = SparseEchelon(field)
    for vec in vectors:
        echelon.add(vec)
    return len(echelon)


# ---------------------------------------------------------------------------
# 核：列向量之间的线性关系
# ---------------------------------------------------------------------------

def kernel_of_columns(columns: Sequence[Mapping[int, object]], field: FieldLike) -> List[SparseVector]:
    """求以 ``columns`` 为列的矩阵的核（右零空间）的一组基。

    返回列表，每个元素是 ``dict[列下标, 系数]``，表示
    ``sum_j x_j * columns[j] == 0``。每个相关列产生一个独立关系（该列下标处
    系数为 1），因此返回的关系构成核的一组基，维数为 ``列数 - 秩``。
    """
    F = as_field(field)
    pivots: Dict[int, Tuple[SparseVector, SparseVector]] = {}
    relations: List[SparseVector] = []
    for j, raw in enumerate(columns):
        v = clean_vector(raw, F)
        combo: SparseVector = {j: 1}
        inserted = False
        while v:
            col = max(v)
            entry = pivots.get(col)
            if entry is None:
                inv = F.inv(v[col])
                if inv != 1:
                    _scale_inplace(v, inv, F)
                    _scale_inplace(combo, inv, F)
                pivots[col] = (v, combo)
                inserted = True
                break
            row_vec, row_combo = entry
            factor = v[col]
            _subtract_multiple(v, row_vec, factor, F)
            _subtract_multiple(combo, row_combo, factor, F)
        if not inserted:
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
    """

    __slots__ = ("field", "p", "_pivots")

    def __init__(self, basis_vectors: Sequence[Mapping[int, object]], field: FieldLike) -> None:
        self.field = as_field(field)
        self.p = self.field.characteristic
        self._pivots: Dict[int, Tuple[SparseVector, SparseVector]] = {}
        F = self.field
        for j, raw in enumerate(basis_vectors):
            v = clean_vector(raw, F)
            trans: SparseVector = {j: 1}
            inserted = False
            while v:
                col = max(v)
                entry = self._pivots.get(col)
                if entry is None:
                    inv = F.inv(v[col])
                    if inv != 1:
                        _scale_inplace(v, inv, F)
                        _scale_inplace(trans, inv, F)
                    self._pivots[col] = (v, trans)
                    inserted = True
                    break
                row_vec, row_trans = entry
                factor = v[col]
                _subtract_multiple(v, row_vec, factor, F)
                _subtract_multiple(trans, row_trans, factor, F)
            if not inserted:
                raise ValueError("CoordinateSolver: 第 %d 个基向量与前面的基向量线性相关" % j)

    @property
    def rank(self) -> int:
        return len(self._pivots)

    def solve(self, target: Mapping[int, object]) -> SparseVector:
        """返回坐标 ``x``；若 target 不在基张成的子空间内抛 ``ValueError``。"""
        F = self.field
        v = clean_vector(target, F)
        coords: SparseVector = {}
        while v:
            col = max(v)
            entry = self._pivots.get(col)
            if entry is None:
                raise ValueError("目标向量不在给定基张成的子空间内（剩余主元列 %d）" % col)
            row_vec, row_trans = entry
            factor = v[col]
            _subtract_multiple(v, row_vec, factor, F)
            for k, c in row_trans.items():
                nv = F.add(coords.get(k, 0), F.mul(factor, c))
                if nv:
                    coords[k] = nv
                else:
                    coords.pop(k, None)
        return coords

    def contains(self, target: Mapping[int, object]) -> bool:
        try:
            self.solve(target)
            return True
        except ValueError:
            return False
