# -*- coding: utf-8 -*-
"""测试用稠密参考实现（独立于生产代码的稀疏引擎）。

这个文件只用于**交叉验证**：用最直接的稠密 RREF 把定义逐条写成矩阵运算，
故意不使用 :mod:`hoi_toolkit.sparse_field` 或 :mod:`hoi_toolkit.primitive_glmy`
的任何内部函数，以便在随机小图上独立复核稀疏实现。

数学定义：
* 允许 n-路径 = 连续边都存在的顶点序列；
* Ω_n = {u ∈ A_n | ∂u ∈ A_{n-1}} = ker F_n，F_n 把路径映到非法 (n-1)-面；
* H_n = ker ∂_n / im ∂_{n+1}。
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple


def _rref(rows: Sequence[Sequence[int]], ncols: int, p: int):
    mat: List[List[int]] = []
    for row in rows:
        r = [int(x) % p for x in row]
        if len(r) < ncols:
            r += [0] * (ncols - len(r))
        if any(r):
            mat.append(r)
    if not mat:
        return [], []
    m = len(mat)
    r = 0
    pivots: List[int] = []
    for col in range(ncols):
        piv = None
        for i in range(r, m):
            if mat[i][col] % p:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        inv = pow(mat[r][col], p - 2, p)
        mat[r] = [(x * inv) % p for x in mat[r]]
        for i in range(m):
            if i != r and mat[i][col] % p:
                f = mat[i][col]
                row_r = mat[r]
                mat[i] = [(a - f * b) % p for a, b in zip(mat[i], row_r)]
        pivots.append(col)
        r += 1
        if r == m:
            break
    return mat[:r], pivots


def _rank(rows: Sequence[Sequence[int]], ncols: int, p: int) -> int:
    if ncols <= 0:
        return 0
    return len(_rref(rows, ncols, p)[1])


def _nullspace(rows: Sequence[Sequence[int]], ncols: int, p: int) -> List[List[int]]:
    if ncols == 0:
        return []
    mat, pivots = _rref(rows, ncols, p)
    pset = set(pivots)
    free = [c for c in range(ncols) if c not in pset]
    basis: List[List[int]] = []
    for f in free:
        vec = [0] * ncols
        vec[f] = 1
        for ri, pc in enumerate(pivots):
            vec[pc] = (-mat[ri][f]) % p
        basis.append(vec)
    return basis


def _solve_coords(basis_vecs: Sequence[Sequence[int]], target: Sequence[int], dim: int, p: int) -> List[int]:
    k = len(basis_vecs)
    rows = []
    for i in range(dim):
        row = [basis_vecs[j][i] for j in range(k)] + [target[i] % p]
        rows.append(row)
    mat, pivots = _rref(rows, k + 1, p)
    if any(pc == k for pc in pivots):
        raise ValueError("target not in span")
    x = [0] * k
    for ri, pc in enumerate(pivots):
        if pc < k:
            x[pc] = mat[ri][k] % p
    return x


def _enumerate_paths(flat, top: int) -> Dict[int, List[Tuple[Any, ...]]]:
    paths: Dict[int, List[Tuple[Any, ...]]] = {0: [(v,) for v in flat.vertices]}
    for n in range(1, top + 1):
        out: List[Tuple[Any, ...]] = []
        for path in paths[n - 1]:
            for w in flat.out_neighbors(path[-1]):
                out.append(path + (w,))
        paths[n] = out
    return paths


def _boundary_chain(chain: Dict[Tuple[Any, ...], int], p: int) -> Dict[Tuple[Any, ...], int]:
    acc: Dict[Tuple[Any, ...], int] = {}
    for path, coef in chain.items():
        for face, val in _boundary(path, p).items():
            acc[face] = (acc.get(face, 0) + coef * val) % p
    return {k: v for k, v in acc.items() if v}


def _boundary(path: Tuple[Any, ...], p: int) -> Dict[Tuple[Any, ...], int]:
    if len(path) <= 1:
        return {}
    acc: Dict[Tuple[Any, ...], int] = {}
    for q in range(len(path)):
        face = path[:q] + path[q + 1:]
        acc[face] = (acc.get(face, 0) + (1 if q % 2 == 0 else -1)) % p
    return {k: v for k, v in acc.items() if v}


def dense_complex(flat, max_degree: int, p: int) -> Dict[str, Any]:
    """返回稠密参考实现的 Ω 维数、∂ 秩、Betti 数与基链。"""
    top = max_degree + 1
    paths = _enumerate_paths(flat, top)
    index = {n: {path: i for i, path in enumerate(paths[n])} for n in range(top + 1)}

    # Ω_n 基链：链表示 {path: coef}
    omega: Dict[int, List[Dict[Tuple[Any, ...], int]]] = {0: [{(v,): 1} for v in flat.vertices]}
    for n in range(1, top + 1):
        cols = paths[n]
        if not cols:
            omega[n] = []
            continue
        allowed_prev = set(paths[n - 1])
        forbidden: Dict[Tuple[Any, ...], int] = {}
        rows: List[List[int]] = []
        # 先确定非法面集合
        for path in cols:
            for q in range(n + 1):
                face = path[:q] + path[q + 1:]
                if face not in allowed_prev and face not in forbidden:
                    forbidden[face] = len(forbidden)
        mat = [[0] * len(cols) for _ in range(len(forbidden))]
        for j, path in enumerate(cols):
            for q in range(n + 1):
                face = path[:q] + path[q + 1:]
                rid = forbidden.get(face)
                if rid is not None:
                    mat[rid][j] = (mat[rid][j] + (1 if q % 2 == 0 else -1)) % p
        if not forbidden:
            omega[n] = [{path: 1} for path in cols]
        else:
            kernel = _nullspace(mat, len(cols), p)
            omega[n] = [
                {cols[j]: c for j, c in enumerate(vec) if c}
                for vec in kernel
            ]
    # 坐标边界矩阵 D[n]: dim Ω_{n-1} × dim Ω_n
    D: Dict[int, List[List[int]]] = {}
    ranks: Dict[int, int] = {0: 0}
    for n in range(1, top + 1):
        cols = len(omega[n])
        rows = len(omega[n - 1])
        mat = [[0] * cols for _ in range(rows)]
        if cols and rows:
            idx_prev = index[n - 1]
            basis_prev_vecs: List[List[int]] = []
            for chain in omega[n - 1]:
                vec = [0] * len(paths[n - 1])
                for path, c in chain.items():
                    vec[idx_prev[path]] = (vec[idx_prev[path]] + c) % p
                basis_prev_vecs.append(vec)
            for j, chain in enumerate(omega[n]):
                w = _boundary_chain(chain, p)
                vec = [0] * len(paths[n - 1])
                for path, c in w.items():
                    vec[idx_prev[path]] = c % p
                coords = _solve_coords(basis_prev_vecs, vec, len(paths[n - 1]), p)
                for i, val in enumerate(coords):
                    mat[i][j] = val % p
        D[n] = mat
        ranks[n] = _rank(mat, cols, p) if cols else 0
    betti = {n: len(omega[n]) - ranks.get(n, 0) - ranks.get(n + 1, 0)
             for n in range(max_degree + 1)}
    return {
        "paths": paths, "index": index, "omega": omega, "D": D,
        "ranks": ranks, "betti": betti,
        "omega_dims": {n: len(omega[n]) for n in range(max_degree + 1)},
    }


def dense_skeleton_rank_invariant(G, degree: int, p: int) -> Dict[Tuple[int, int], int]:
    """稠密参考实现：直接按定义计算骨架过滤的秩不变量 R(i,j)。"""
    nlev = G.order + 1
    refs = []
    cycle_chains = []
    boundary_vecs = []
    for level in range(nlev):
        flat = G.filtration_flat(level)
        ref = dense_complex(flat, degree, p)
        refs.append(ref)
        dim = ref["omega_dims"][degree]
        # 闭链空间在 paths[degree] 环境坐标中的基
        if dim == 0:
            cyc_vecs: List[List[int]] = []
        else:
            if degree == 0:
                coords_basis = [[1 if i == j else 0 for i in range(dim)] for j in range(dim)]
            else:
                coords_basis = _nullspace(ref["D"][degree], dim, p)
            omega_vecs = []
            idx_d = ref["index"][degree]
            for chain in ref["omega"][degree]:
                vec = [0] * len(ref["paths"][degree])
                for path, c in chain.items():
                    vec[idx_d[path]] = (vec[idx_d[path]] + c) % p
                omega_vecs.append(vec)
            cyc_vecs = []
            for coefs in coords_basis:
                acc = [0] * len(ref["paths"][degree])
                for j, c in enumerate(coefs):
                    if c:
                        row = omega_vecs[j]
                        acc = [(a + c * b) % p for a, b in zip(acc, row)]
                cyc_vecs.append(acc)
        # 边界像 im ∂_{degree+1} 在 paths[degree] 坐标中的生成元
        bvecs = []
        idx_d = ref["index"][degree]
        for chain in ref["omega"].get(degree + 1, []):
            w = _boundary_chain(chain, p)
            vec = [0] * len(ref["paths"][degree])
            for path, c in w.items():
                vec[idx_d[path]] = (vec[idx_d[path]] + c) % p
            if any(vec):
                bvecs.append(vec)
        cycle_chains.append(
            [{ref["paths"][degree][k]: c for k, c in enumerate(vec) if c} for vec in cyc_vecs]
        )
        boundary_vecs.append(bvecs)

    R: Dict[Tuple[int, int], int] = {}
    for i in range(nlev):
        for j in range(i, nlev):
            ncols = len(refs[j]["paths"][degree]) if refs[j]["paths"][degree] else 0
            if ncols == 0:
                R[(i, j)] = 0
                continue
            rows = [list(v) for v in boundary_vecs[j]]
            rank_b = _rank(rows, ncols, p) if rows else 0
            idx_j = refs[j]["index"][degree]
            for chain in cycle_chains[i]:
                vec = [0] * ncols
                for path, c in chain.items():
                    k = idx_j[path]
                    vec[k] = (vec[k] + c) % p
                rows.append(vec)
            R[(i, j)] = _rank(rows, ncols, p) - rank_b
    return R


def dense_relative_betti(big: Dict[str, Any], small: Dict[str, Any], max_degree: int, p: int) -> Dict[int, int]:
    """直接按定义 6.1 构造商复形 Ω_n(G)/Ω_n(G0) 计算相对 Betti（稠密）。"""
    top = max_degree + 1
    # 把 small Ω_n 嵌入 big Ω_n 坐标
    S: Dict[int, List[List[int]]] = {}
    comp: Dict[int, List[List[int]]] = {}
    full: Dict[int, List[List[int]]] = {}
    for n in range(top + 1):
        paths_big = big["paths"][n]
        idx_big = big["index"][n]
        dim_big = len(big["omega"][n])
        emb: List[List[int]] = []
        basis_big_vecs: List[List[int]] = []
        for chain in big["omega"][n]:
            vec = [0] * len(paths_big)
            for path, c in chain.items():
                vec[idx_big[path]] = (vec[idx_big[path]] + c) % p
            basis_big_vecs.append(vec)
        for ch0 in small["omega"].get(n, []):
            vec0 = [0] * len(paths_big)
            for path, c in ch0.items():
                vec0[idx_big[path]] = (vec0[idx_big[path]] + c) % p
            coords = _solve_coords(basis_big_vecs, vec0, len(paths_big), p)
            if any(coords):
                emb.append(coords)
        base = _rref(emb, dim_big, p)[0] if emb else []
        comp_n: List[List[int]] = []
        cur = [list(r) for r in base]
        for i in range(dim_big):
            e = [0] * dim_big
            e[i] = 1
            if _rank(cur + [e], dim_big, p) > len(cur):
                cur.append(e)
                comp_n.append(e)
                if len(cur) == dim_big:
                    break
        S[n] = base
        comp[n] = comp_n
        full[n] = [list(r) for r in base] + [list(r) for r in comp_n]
    Drel: Dict[int, List[List[int]]] = {}
    for n in range(1, top + 1):
        qn = len(comp[n])
        qprev = len(comp[n - 1])
        rows = [[0] * qn for _ in range(qprev)]
        if qn and qprev:
            Dbig = big["D"][n]
            dim_prev = len(big["omega"][n - 1])
            for j, cvec in enumerate(comp[n]):
                v = [0] * dim_prev
                for r in range(dim_prev):
                    s = 0
                    row = Dbig[r]
                    for k, ck in enumerate(cvec):
                        if ck and row[k]:
                            s += row[k] * ck
                    v[r] = s % p
                coords = _solve_coords(full[n - 1], v, dim_prev, p)
                start = len(S[n - 1])
                for i in range(qprev):
                    rows[i][j] = coords[start + i] % p
        Drel[n] = rows
    out: Dict[int, int] = {}
    for n in range(max_degree + 1):
        qn = len(comp[n])
        rk = _rank(Drel[n], qn, p) if n >= 1 and qn else 0
        q1 = len(comp[n + 1])
        rk_next = _rank(Drel[n + 1], q1, p) if q1 else 0
        out[n] = qn - rk - rk_next
    return out
