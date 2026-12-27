# -*- coding: utf-8 -*-
"""IntComplex：相互作用树复形（arXiv:2412.02806, Def. 5）。

为什么需要它
------------
论文正文说用 "GLMY 同调"，但 GLMY 是**有向图路径同调**。用它算论文举的例子
{S5→S4, S4→S3, S5→S3} 这个传递三角形，H1 = H2 = 0——论文所说的"2 维特征"
不可能是 GLMY 同调类。

作者后续理论（Liu et al., arXiv:2412.02806）把对象换成**带括号的相互作用树**：

    (a, b)          2 叶：a 与 b 的二元作用
    ((a, b), c)     3 叶：a、b 的组合作用于 c（主动 HOI）
    (c, (a, b))     3 叶：c 调节 (a,b) 这个组合（另一种括号，作用对象不同）

维度 = 叶数。边界算子 = 从左到右逐个删叶、符号交替，删掉后父节点由兄弟节点顶替。

于是 {S5→S4, S4→S3, S5→S3} 三条 2 叶生成元满足

    c = e54 + e43 - e53,   ∂c = (S4-S5) + (S3-S4) - (S3-S5) = 0

这是一个真正的 2 维闭链，β2 = 1 —— 与论文 "2-dimensional feature" 对上了。

链复形的"允许"条件
------------------
不是所有链都算数：一条 p 叶链的边界必须落在已进入滤流的 (p-1) 叶生成元里，
否则这条链不合法。这对应 GLMY 里 Ω_p 的相容条件，也是论文所谓的
"阈值如何改变可用关系"。
"""

from __future__ import annotations

from collections import Counter

try:  # optional numpy acceleration; falls back to pure Python
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

# ---------------------------------------------------------------- 树与边界

Tree = object  # int（叶）或 (Tree, Tree)


def leaves(tree):
    """叶数 = 维度。"""
    if not isinstance(tree, tuple):
        return 1
    return leaves(tree[0]) + leaves(tree[1])


def drop_leaf(tree, index):
    """删掉第 index 个叶；父节点由存活的兄弟顶替。删光则返回 None。"""
    if not isinstance(tree, tuple):
        if index != 0:
            raise IndexError(index)
        return None
    left, right = tree
    n_left = leaves(left)
    if index < n_left:
        pruned = drop_leaf(left, index)
        return right if pruned is None else (pruned, right)
    pruned = drop_leaf(right, index - n_left)
    return left if pruned is None else (left, pruned)


def boundary(tree):
    """∂：删一个叶，符号 (-1)^index，合并同类项。"""
    if not isinstance(tree, tuple):
        return {}
    acc = Counter()
    for i in range(leaves(tree)):
        acc[drop_leaf(tree, i)] += (-1) ** i
    return {k: v for k, v in acc.items() if v}


def tree_leaves(tree):
    """收集一棵树的全部叶（物种）。"""
    if not isinstance(tree, tuple):
        return {tree}
    return tree_leaves(tree[0]) | tree_leaves(tree[1])


def closure(generators):
    """对边界封闭：把所有形式面都收进来（它们可能不在滤流里，只是占行）。"""
    universe = set(generators)
    pending = list(universe)
    while pending:
        for face in boundary(pending.pop()):
            if face not in universe:
                universe.add(face)
                pending.append(face)
    return universe


# ---------------------------------------------------------------- 线性代数

PRIME = 1000000007


def _rank(rows, ncols, prime=PRIME):
    """模素数高斯消元求秩。rows 为 list[list[int]]（已按列对齐）。"""
    rows = [r for r in rows if any(r)]
    if not rows:
        return 0
    if _np is not None and ncols > 0 and (prime - 1)**2 <= (1 << 63) - 1:
        mat = _np.asarray([[int(x) % prime for x in row] for row in rows], dtype=_np.int64) % prime
        nrows = mat.shape[0]
        rank = 0
        for col in range(ncols):
            if rank >= nrows:
                break
            nz = _np.nonzero(mat[rank:, col])[0]
            if nz.size == 0:
                continue
            pivot = rank + int(nz[0])
            if pivot != rank:
                tmp = mat[rank].copy()
                mat[rank] = mat[pivot]
                mat[pivot] = tmp
            inv = pow(int(mat[rank, col]), prime - 2, prime)
            mat[rank] = (mat[rank] * inv) % prime
            if rank + 1 < nrows:
                below = mat[rank + 1:, col]
                idx = _np.nonzero(below)[0] + (rank + 1)
                if idx.size:
                    fac = mat[idx, col].copy()
                    mat[idx] = (mat[idx] - fac[:, None] * mat[rank][None, :]) % prime
            rank += 1
        return rank
    rows = [list(r) for r in rows]
    rank = 0
    for col in range(ncols):
        pivot = None
        for i in range(rank, len(rows)):
            if rows[i][col] % prime:
                pivot = i
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inv = pow(rows[rank][col], prime - 2, prime)
        rows[rank] = [(x * inv) % prime for x in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col] % prime:
                f = rows[i][col]
                rows[i] = [(a - f * b) % prime for a, b in zip(rows[i], rows[rank])]
        rank += 1
        if rank == len(rows):
            break
    return rank


def _nullspace(rows, ncols, prime=PRIME):
    """返回零空间的一组基，每个基向量长度 ncols。"""
    if _np is not None and ncols > 0 and (prime - 1)**2 <= (1 << 63) - 1:
        if rows:
            mat = _np.asarray([[int(x) % prime for x in row] for row in rows], dtype=_np.int64) % prime
        else:
            mat = _np.zeros((0, ncols), dtype=_np.int64)
        nrows = mat.shape[0]
        pivots = []
        r = 0
        for col in range(ncols):
            if r >= nrows:
                break
            nz = _np.nonzero(mat[r:, col])[0]
            if nz.size == 0:
                continue
            pivot = r + int(nz[0])
            if pivot != r:
                tmp = mat[r].copy()
                mat[r] = mat[pivot]
                mat[pivot] = tmp
            inv = pow(int(mat[r, col]), prime - 2, prime)
            mat[r] = (mat[r] * inv) % prime
            idx = _np.nonzero(mat[:, col])[0]
            idx = idx[idx != r]
            if idx.size:
                fac = mat[idx, col].copy()
                mat[idx] = (mat[idx] - fac[:, None] * mat[r][None, :]) % prime
            pivots.append(col)
            r += 1
        pivset = set(pivots)
        free = [c for c in range(ncols) if c not in pivset]
        basis = []
        for f in free:
            vec = [0] * ncols
            vec[f] = 1
            for i, pc in enumerate(pivots):
                vec[pc] = (-int(mat[i, f])) % prime
            basis.append(vec)
        return basis
    mat = [list(r) for r in rows]
    pivots = []
    r = 0
    for col in range(ncols):
        pivot = None
        for i in range(r, len(mat)):
            if mat[i][col] % prime:
                pivot = i
                break
        if pivot is None:
            continue
        mat[r], mat[pivot] = mat[pivot], mat[r]
        inv = pow(mat[r][col], prime - 2, prime)
        mat[r] = [(x * inv) % prime for x in mat[r]]
        for i in range(len(mat)):
            if i != r and mat[i][col] % prime:
                f = mat[i][col]
                mat[i] = [(a - f * b) % prime for a, b in zip(mat[i], mat[r])]
        pivots.append(col)
        r += 1
        if r == len(mat):
            break

    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for f in free:
        vec = [0] * ncols
        vec[f] = 1
        for i, pc in enumerate(pivots):
            vec[pc] = (-mat[i][f]) % prime
        basis.append(vec)
    return basis


def _transpose_rank(vecs, ncols, prime=PRIME):
    """把一组向量当行，求秩。"""
    return _rank([list(v) for v in vecs], ncols, prime)


# ---------------------------------------------------------------- 复形

class IntComplex:
    """相互作用树复形 + 权重滤流。

    输入 weighted = {tree: weight}，weight 越小越早进入。
    """

    def __init__(self, weighted, prime=PRIME):
        self.prime = prime
        self.weighted = dict(weighted)
        self.universe = closure(self.weighted)
        self.max_deg = max((leaves(t) for t in self.universe), default=1)
        # 每一维的生成元列表（固定顺序，供矩阵索引用）
        self.basis = {d: sorted((t for t in self.universe if leaves(t) == d), key=repr)
                      for d in range(1, self.max_deg + 1)}
        # 全边界矩阵：d_full[d] 把 d 叶生成元映到 (d-1) 叶生成元
        self.d_full = {}
        for d in range(2, self.max_deg + 1):
            rows = {t: i for i, t in enumerate(self.basis[d - 1])}
            mat = [[0] * len(self.basis[d]) for _ in range(len(rows))]
            for j, t in enumerate(self.basis[d]):
                for face, coef in boundary(t).items():
                    if face in rows:
                        mat[rows[face]][j] = coef % prime
            self.d_full[d] = mat

    # -------------------------------------------------- 可行链与 Betti

    def _columns(self, d, active):
        idx = [i for i, t in enumerate(self.basis[d]) if t in active]
        return idx

    def _forbidden_rows(self, d, active):
        """d 维生成元里，尚未进入滤流的那些——作为 (d-1) 链的禁用行。"""
        return [i for i, t in enumerate(self.basis[d - 1]) if t not in active]

    def _submatrix(self, mat, rows, cols):
        return [[mat[r][c] for c in cols] for r in rows]

    def spaces(self, threshold):
        """返回每个维度 d 的 (Betti 数, 闭链空间维数, 边界像维数)。"""
        active = {t for t, w in self.weighted.items() if w <= threshold}
        for t in list(active):
            active |= tree_leaves(t)          # 顶点作为 0 维胞腔自动进入
        out = {}

        # 各维闭链：ker(d_d) 限制在活跃生成元上
        cyc = {}
        for d in range(2, self.max_deg + 1):
            cols = self._columns(d, active)
            mat = self._submatrix(self.d_full[d], range(len(self.basis[d - 1])), cols)
            ncols = len(cols)
            cyc[d] = ncols - _rank(mat, ncols, self.prime)

        # 各维边界像：im(d_{d+1}) 限制在"允许的 (d+1) 叶链"上
        bnd = {}
        for d in range(1, self.max_deg):
            cols = self._columns(d + 1, active)
            if not cols:
                bnd[d] = 0
                continue
            forb = self._forbidden_rows(d + 1, active)
            ncols = len(cols)
            full = self._submatrix(self.d_full[d + 1], range(len(self.basis[d])), cols)
            rank_full = _rank(full, ncols, self.prime)
            if forb:
                restricted = self._submatrix(self.d_full[d + 1], forb, cols)
                rank_res = _rank(restricted, ncols, self.prime)
            else:
                rank_res = 0
            bnd[d] = rank_full - rank_res
        bnd[self.max_deg] = 0

        # 第 1 层是顶点：闭链 = 顶点数本身，边界像 = rank(d_2)
        cyc[1] = len([t for t in self.basis[1] if t in active])
        for d in range(1, self.max_deg + 1):
            z = cyc.get(d, 0)
            b = bnd.get(d, 0)
            out[d] = (z - b, z, b)
        return out

    def betti(self, threshold=None):
        if threshold is None:
            threshold = max(self.weighted.values()) if self.weighted else 0
        sp = self.spaces(threshold)
        return {d: sp[d][0] for d in sp}

    # -------------------------------------------------- 持久条码

    def barcodes(self):
        """在权重滤流上算出生—消失区间（与参考实现同法）。"""
        grid = sorted(set(self.weighted.values()))
        if not grid:
            return []
        # 每个阈值下的闭链基与边界基（以环境坐标表示）
        zs, bs = {}, {}
        for t in grid:
            for d in range(1, self.max_deg + 1):
                zs[t, d] = self._cycle_vectors(d, t)
                bs[t, d] = self._boundary_vectors(d, t)

        def rank_of(vecs, n):
            return _transpose_rank(vecs, n, self.prime) if vecs else 0

        def rank_join(a, b, n):
            return _transpose_rank(a + b, n, self.prime)

        intervals = []
        for d in range(1, self.max_deg + 1):
            n = len(self.basis[d])
            brank = {j: rank_of(bs[grid[j], d], n) for j in range(len(grid))}
            ranks = {}
            for i, ti in enumerate(grid):
                for j in range(i, len(grid)):
                    tj = grid[j]
                    ranks[i, j] = rank_join(zs[ti, d], bs[tj, d], n) - brank[j]
            for i, birth in enumerate(grid):
                for j in range(i + 1, len(grid) + 1):
                    mult = (ranks.get((i, j - 1), 0) - ranks.get((i - 1, j - 1), 0)
                            - ranks.get((i, j), 0) + ranks.get((i - 1, j), 0))
                    if mult:
                        intervals.append({
                            "degree": d,
                            "birth": birth,
                            "death": grid[j] if j < len(grid) else None,
                            "multiplicity": mult,
                        })
        return intervals

    def _cycle_vectors(self, d, threshold):
        active = {t for t, w in self.weighted.items() if w <= threshold}
        for t in list(active):
            active |= tree_leaves(t)
        cols = self._columns(d, active)
        if d == 1:                      # 顶点没有边界，闭链就是自身
            return [[1 if i == c else 0 for i in range(len(self.basis[1]))] for c in cols]
        if not cols:
            return []
        mat = self._submatrix(self.d_full[d], range(len(self.basis[d - 1])), cols)
        basis = _nullspace(mat, len(cols), self.prime)
        # 从"活跃列坐标"抬回"该维生成元坐标"
        out = []
        for vec in basis:
            full = [0] * len(self.basis[d])
            for k, c in enumerate(cols):
                full[c] = vec[k]
            out.append(full)
        return out

    def _boundary_vectors(self, d, threshold):
        """im(d_{d+1}) 的一组基，落在 d 维生成元坐标里。"""
        if d >= self.max_deg:
            return []
        active = {t for t, w in self.weighted.items() if w <= threshold}
        for t in list(active):
            active |= tree_leaves(t)
        cols = self._columns(d + 1, active)
        if not cols:
            return []
        nrows = len(self.basis[d])
        forb = self._forbidden_rows(d + 1, active)
        if forb:
            restricted = self._submatrix(self.d_full[d + 1], forb, cols)
            allowed = _nullspace(restricted, len(cols), self.prime)
        else:
            allowed = [[1 if i == j else 0 for i in range(len(cols))]
                       for j in range(len(cols))]
        out = []
        for vec in allowed:
            img = [0] * nrows
            for k, c in enumerate(cols):
                if not vec[k]:
                    continue
                for r in range(nrows):
                    img[r] = (img[r] + self.d_full[d + 1][r][c] * vec[k]) % self.prime
            if any(img):
                out.append(img)
        return out


# ---------------------------------------------------------------- 从超边建树

def hyperedge_to_tree(edge):
    """把拟合出的超边变成相互作用树。

    pairwise (tail=[a], head=h)      -> (a, h)
    triple   (tail=[a,b], head=h)    -> ((a, b), h)      （a,b 的组合作用于 h）
    """
    tail = [str(x) for x in edge["tail"]]
    head = str(edge["head"])
    if len(tail) == 1:
        return (tail[0], head)
    if len(tail) == 2:
        return ((tail[0], tail[1]), head)
    raise ValueError("暂不支持 %d 个尾节点" % len(tail))


def weighted_trees(edges, weight_key="weight", invert=True):
    """把超边列表变成 {tree: 滤流值}。

    invert=True 时用 1/strength 作滤流值：作用越强越早进入。
    """
    out = {}
    for e in edges:
        t = hyperedge_to_tree(e)
        w = float(e.get(weight_key, 1.0))
        val = (1.0 / w) if invert and w > 0 else w
        # 同一棵树出现多次时保留更早进入的那个
        if t not in out or val < out[t]:
            out[t] = round(val, 6)
    return out


if __name__ == "__main__":
    # 论文正文点名的三条正作用
    demo = {("S5", "S4"): 0.0, ("S4", "S3"): 0.0, ("S5", "S3"): 0.0}
    cx = IntComplex(demo)
    print("三条边:", cx.betti())
    print("加入 ((S5,S4),S3) 后:", IntComplex({**demo, (("S5", "S4"), "S3"): 1.0}).betti())
