# -*- coding: utf-8 -*-
"""Multi-view local path-homological feature family for knowledge graph link prediction.

This module extends ``hoi_toolkit`` with task-oriented feature extractors on a
local directed subgraph around a candidate edge ``(u, v, r)``. It follows the
zero-third-party-dependency design of the package: ``networkx`` / ``numpy`` are
NOT required (``numpy`` is used only if available for Laplacian spectra).

Six complementary views on the same local digraph:
  * ``pph``      : persistent path homology (via core GLMY / optional PathHomFast)
  * ``multires`` : localized homology at alternative BFS radii
  * ``laplacian``: non-harmonic spectrum of the persistent path Laplacian L_1
  * ``intcomplex``: IntComplex higher-order interaction path homology
  * ``hypergraph``: embedded hypergraph homology + hypergraph Laplacian spectrum
  * ``vectorize``: persistence landscape / persistence image

Reference: Su, Liu, Bou Hamdan, Maroulas, Wu, Carlsson, Wei,
"Topological data analysis and topological deep learning beyond persistent
homology: a review", Artificial Intelligence Review (2026), arXiv:2507.19504.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque

from .intcomplex import IntComplex
from .higher_order import HigherOrderDigraph
from .conversion import hyperedges_to_higher_order_digraph
from .primitive_glmy import (
    ComputationLimitError,
    primitive_homology,
    regular_homology,
    skeleton_persistence,
)

try:
    import numpy as _np
except ImportError:  # pragma: no cover - numpy is optional
    _np = None

DEFAULT_THRESHOLDS = tuple(round(0.25 * i, 2) for i in range(1, 17))
HO_THRESHOLDS = (1.5, 2.5, 3.5, 4.0)
HO_MAX_TREES = 150
MAX_PATHS = 60000


def bfs_out(adj, u, depth):
    dist = {u: 0}
    q = deque([u])
    while q:
        x = q.popleft()
        if dist[x] >= depth:
            continue
        for y in adj.get(x, ()):
            if y not in dist:
                dist[y] = dist[x] + 1
                q.append(y)
    return dist


def bfs_in(radj, v, depth):
    dist = {v: 0}
    q = deque([v])
    while q:
        x = q.popleft()
        if dist[x] >= depth:
            continue
        for y in radj.get(x, ()):
            if y not in dist:
                dist[y] = dist[x] + 1
                q.append(y)
    return dist


def local_subgraph(edges, u, v, k1=2, k2=2, max_nodes=200, max_edges=1000):
    """Extract the local induced directed subgraph around candidate (u, v).

    ``edges`` is an iterable of ``(h, t)`` or ``(h, r, t)`` triples from the
    training graph only. Returns ``(node_set, edge_list, layer, truncated)``.
    """
    adj, radj = {}, {}
    for e in edges:
        if len(e) == 3:
            h, _, t = e
        else:
            h, t = e
        if h == t:
            continue
        adj.setdefault(h, set()).add(t)
        radj.setdefault(t, set()).add(h)
    d_out = bfs_out(adj, u, k1)
    d_in = bfs_in(radj, v, k2)
    layer = {}
    for x in set(d_out) | set(d_in) | {u, v}:
        vals = [z for z in (d_out.get(x), d_in.get(x)) if z is not None]
        layer[x] = min(vals) if vals else k1 + k2 + 1
    nodes = (set(layer) & (set(adj) | set(radj))) | {u, v}
    truncated = False
    if len(nodes) > max_nodes:
        truncated = True
        keep = {u, v}
        rest = sorted((x for x in nodes if x not in keep),
                      key=lambda x: (layer[x], str(x)))
        keep.update(rest[: max(0, max_nodes - len(keep))])
        nodes = keep
    all_edges = [(a, b) for a in nodes for b in adj.get(a, ()) if b in nodes]
    if len(all_edges) > max_edges:
        truncated = True
        all_edges.sort(key=lambda e: (min(layer.get(e[0], 99), layer.get(e[1], 99)),
                                      str(e[0]), str(e[1])))
        all_edges = all_edges[:max_edges]
    return nodes, all_edges, layer, truncated


def assign_filtration_weights(edges, layer):
    """w(a,b) = 1 + min(layer[a], layer[b]) for multi-scale filtration."""
    out = []
    for a, b in edges:
        va, vb = layer.get(a), layer.get(b)
        w = 1.0 + min(va, vb) if va is not None and vb is not None else 1.0
        out.append((a, b, w))
    return out


def betti_curve(bars, thresholds=DEFAULT_THRESHOLDS):
    """Number of bars [birth, death) alive at each threshold."""
    return [sum(1 for b, d in bars if b <= t and (d is None or d > t))
            for t in thresholds]


def bar_summary(bars):
    finite = [(b, d) for b, d in bars if d is not None]
    lens = [d - b for b, d in finite]
    return {
        "count": len(bars), "n_finite": len(finite),
        "n_essential": len(bars) - len(finite),
        "max_persistence": max(lens, default=0.0),
        "sum_persistence": sum(lens),
        "mean_persistence": sum(lens) / len(lens) if lens else 0.0,
        "min_birth": min((b for b, _ in bars), default=0.0),
        "max_birth": max((b for b, _ in bars), default=0.0),
    }


def _directed_triangles(edges):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
    return [(a, b, c) for a, out_a in adj.items() for b in out_a
            for c in adj.get(b, ()) if c != a and c in out_a]


def path_laplacian_spectrum(weighted_edges, thresholds=HO_THRESHOLDS,
                            k_nonzero=6, max_nodes=120):
    """Spectrum of the edge--transitive-triangle incidence Laplacian L_1^triangle.

    D_1 is the vertex--edge incidence matrix; D_2^triangle enumerates only
    transitive-triangle boundaries e_bc - e_ac + e_ab, NOT the full regular GLMY
    Omega_2 basis (which also includes return paths and differences of two-step
    paths with missing shortcuts).  Consequently the nullity
    dim ker L_1^triangle = dim ker D_1 - rank D_2^triangle can exceed the regular
    beta_1 (e.g. 1 vs 0 on a single reciprocal pair), and this spectrum is not
    claimed to equal that of the full GLMY Hodge Laplacian.  The legacy output
    field ``*_harmonic`` is kept for cache compatibility and denotes this
    nullity, not beta_1.  Without numpy, returns nullity and trace only.
    """
    nodes = sorted({x for a, b, _ in weighted_edges for x in (a, b)}, key=str)
    n_idx = {x: i for i, x in enumerate(nodes)}
    n = len(nodes)
    out = {}
    for t in thresholds:
        pt = "lap_t%02d" % int(round(t * 10))
        E = [(n_idx[a], n_idx[b]) for a, b, w in weighted_edges if w <= t + 1e-9]
        m = len(E)
        if n > max_nodes:
            for j in range(k_nonzero):
                out["%s_nz%d" % (pt, j)] = -1.0
            for name in ("harmonic", "trace", "gap", "n_tri"):
                out["%s_%s" % (pt, name)] = -1.0
            continue
        tri = _directed_triangles(E) if m else []
        out["%s_n_tri" % pt] = float(len(tri))
        if _np is not None:
            e_idx = {e: j for j, e in enumerate(E)}
            D1 = _np.zeros((n, m), dtype=float)
            for j, (a, b) in enumerate(E):
                D1[a, j] = -1.0
                D1[b, j] = 1.0
            D2 = _np.zeros((m, len(tri)), dtype=float)
            for q, (a, b, c) in enumerate(tri):
                D2[e_idx[(b, c)], q] += 1.0
                D2[e_idx[(a, c)], q] -= 1.0
                D2[e_idx[(a, b)], q] += 1.0
            L1 = D1.T @ D1 + D2 @ D2.T
            ev = _np.linalg.eigvalsh(L1)
            nz = ev[ev > 1e-8]
            for j in range(k_nonzero):
                out["%s_nz%d" % (pt, j)] = float(nz[j]) if j < len(nz) else 0.0
            out["%s_harmonic" % pt] = float(m - len(nz))
            out["%s_trace" % pt] = float(_np.trace(L1))
            out["%s_gap" % pt] = float(nz[0]) if len(nz) else 0.0
        else:
            out["%s_harmonic" % pt] = float(primitive_homology(
                HigherOrderDigraph(vertices=nodes, interactions=E),
                max_degree=1, field="Fp", max_paths=MAX_PATHS).betti.get(1, 0))
            out["%s_trace" % pt] = float(2 * m + 3 * len(tri))
            for j in range(k_nonzero):
                out["%s_nz%d" % (pt, j)] = 0.0
            out["%s_gap" % pt] = 0.0
    return out


def ho_interaction_trees(weighted_edges, max_trees=HO_MAX_TREES):
    """2-body higher-order interaction trees from co-in / co-out neighborhoods."""
    adj, radj = {}, {}
    for a, b, w in weighted_edges:
        adj.setdefault(a, []).append((b, w))
        radj.setdefault(b, []).append((a, w))
    trees = []
    for h, ins in radj.items():
        ins = sorted(ins, key=lambda x: str(x[0]))
        for i in range(len(ins)):
            for j in range(i + 1, len(ins)):
                a, wa = ins[i]
                b, wb = ins[j]
                trees.append(((str(a), str(b)), str(h), round(max(wa, wb), 4)))
    for a, outs in adj.items():
        outs = sorted(outs, key=lambda x: str(x[0]))
        for i in range(len(outs)):
            for j in range(i + 1, len(outs)):
                b, wb = outs[i]
                c, wc = outs[j]
                trees.append((str(a), (str(b), str(c)), round(max(wb, wc), 4)))
    trees.sort(key=lambda x: (x[2], repr(x[0]), repr(x[1])))
    return trees[:max_trees]


def intcomplex_view(weighted_edges, thresholds=HO_THRESHOLDS, max_trees=HO_MAX_TREES):
    """IntComplex multi-layer path homology on 2-body interaction trees."""
    trees = ho_interaction_trees(weighted_edges, max_trees)
    weighted = {t: w for t, _, w in trees}
    out = {"ic_n_trees": float(len(weighted)), "ic_max_deg": 1.0}
    if not weighted:
        for t in thresholds:
            for d in (1, 2, 3):
                out["ic_t%02d_b%d" % (int(round(t * 10)), d)] = 0.0
        for k in ("count", "n_essential", "max_persistence", "sum_persistence",
                  "max_birth", "b2_count", "b3_count"):
            out["ic_bars_" + k] = 0.0
        return out
    ic = IntComplex(weighted)
    out["ic_max_deg"] = float(ic.max_deg)
    for t in thresholds:
        betti = ic.betti(t)
        for d in (1, 2, 3):
            out["ic_t%02d_b%d" % (int(round(t * 10)), d)] = float(betti.get(d, 0))
    bars = ic.barcodes()
    finite = [(b["birth"], b["death"]) for b in bars if b.get("death") is not None]
    lens = [d - b for b, d in finite]
    out.update({
        "ic_bars_count": float(len(bars)),
        "ic_bars_n_essential": float(sum(1 for b in bars if b.get("death") is None)),
        "ic_bars_max_persistence": float(max(lens, default=0.0)),
        "ic_bars_sum_persistence": float(sum(lens)),
        "ic_bars_max_birth": float(max((b["birth"] for b in bars), default=0.0)),
        "ic_bars_b2_count": float(sum(1 for b in bars if b.get("degree") == 2)),
        "ic_bars_b3_count": float(sum(1 for b in bars if b.get("degree") == 3)),
    })
    return out


def hypergraph_view(weighted_edges, thresholds=HO_THRESHOLDS, max_trees=HO_MAX_TREES):
    """Embedded hypergraph homology + hypergraph Laplacian spectrum."""
    trees = ho_interaction_trees(weighted_edges, max_trees)
    out = {"hg_n_hyperedges": float(len(trees))}
    nodes = sorted({x for a, b, _ in weighted_edges for x in (a, b)}, key=str)
    if not trees:
        for t in thresholds:
            pt = "hg_t%02d" % int(round(t * 10))
            for d in (1, 2, 3):
                out["%s_b%d" % (pt, d)] = 0.0
            for j in range(4):
                out["%s_lap_nz%d" % (pt, j)] = 0.0
            out["%s_lap_trace" % pt] = 0.0
            out["%s_n_active" % pt] = 0.0
        return out
    for t in thresholds:
        pt = "hg_t%02d" % int(round(t * 10))
        sel = [x for x in trees if x[2] <= t + 1e-9]
        out["%s_n_active" % pt] = float(len(sel))
        if _np is not None:
            v_idx = {x: i for i, x in enumerate(nodes)}
            B = _np.zeros((len(nodes), len(sel)), dtype=float)
            for j, (tail, head, _) in enumerate(sel):
                for x in (tail if isinstance(tail, tuple) else (tail,)):
                    B[v_idx[x], j] = 1.0
                for x in (head if isinstance(head, tuple) else (head,)):
                    B[v_idx[x], j] = -0.5 if isinstance(head, tuple) else -1.0
            L = B @ B.T
            ev = _np.linalg.eigvalsh(L)
            nz = ev[ev > 1e-8]
            for j in range(4):
                out["%s_lap_nz%d" % (pt, j)] = float(nz[j]) if j < len(nz) else 0.0
            out["%s_lap_trace" % pt] = float(_np.trace(L))
        else:
            for j in range(4):
                out["%s_lap_nz%d" % (pt, j)] = 0.0
            out["%s_lap_trace" % pt] = float(2 * len(sel))
        if abs(t - thresholds[-1]) < 1e-9 and sel:
            he_list = [{"tail": list(tail) if isinstance(tail, tuple) else [tail],
                        "head": list(head) if isinstance(head, tuple) else head,
                        "sign": 1, "weight": 1.0} for tail, head, _ in sel]
            try:
                hd = hyperedges_to_higher_order_digraph(nodes, he_list, sign_mode="all")
                res = primitive_homology(hd, max_degree=2, field="Fp", max_paths=MAX_PATHS)
                for d in (1, 2, 3):
                    out["%s_b%d" % (pt, d)] = float(res.betti.get(d, 0))
            except Exception:
                for d in (1, 2, 3):
                    out["%s_b%d" % (pt, d)] = -1.0
        else:
            for d in (1, 2, 3):
                out["%s_b%d" % (pt, d)] = 0.0
    return out


# ---------------------------------------------------------------------------
# v2 views (0.9.0): leaf-graded interaction complex (V4) and balanced directed
# hyperedge incidence spectrum + regular GLMY path homology (V5).
# v2-364 = V1 165 + V2 68 + V3 40 + V4 21 + V5 27 + V6 43.
# ---------------------------------------------------------------------------
V2_VERSION = "mv2.0-regular-364"  # research schema identifier, retained for compatibility
TOOLKIT_V2_SCHEMA = "hoi-toolkit-v2-259"


def _grid(ts):
    import math
    ts = tuple(map(float, ts))
    if (not ts or not all(map(math.isfinite, ts))
            or any(b - a <= 1e-9 for a, b in zip(ts, ts[1:]))
            or len({round(t * 10) for t in ts}) != len(ts)):
        raise ValueError("use increasing finite thresholds with distinct tenth-unit keys")
    return ts


def _check_v2(edges, vertices=()):
    import math
    seen, names = set(), {}
    def atom(x):
        if isinstance(x, (tuple, list)) or names.setdefault(str(x), x) != x:
            raise ValueError("v2 needs distinct string representations of atomic nodes")
    for x in vertices:
        atom(x)
    for a, b, w in edges:
        atom(a)
        atom(b)
        if a == b or (a, b) in seen or not math.isfinite(float(w)) or float(w) < 0:
            raise ValueError("v2 needs a simple loopless graph and finite nonnegative weights")
        seen.add((a, b))


def select_interactions_v2(weighted_edges, max_trees=HO_MAX_TREES):
    """Deterministically select <= ``max_trees`` three-leaf interactions (V4/V5 shared).

    Each record is ``{"kind", "tree", "tail", "head", "weight"}``; ordering key is
    ``(weight, kind, repr(tree))``. Leaves are string identifiers.
    """
    weighted_edges = list(weighted_edges)
    _check_v2(weighted_edges)
    if not isinstance(max_trees, int) or max_trees < 0:
        raise ValueError("max_trees must be a nonnegative integer")
    adj, radj = {}, {}
    for a, b, w in weighted_edges:
        adj.setdefault(a, []).append((b, float(w)))
        radj.setdefault(b, []).append((a, float(w)))
    recs = []
    for h, ins in radj.items():
        ins = sorted(ins, key=lambda x: str(x[0]))
        for i in range(len(ins)):
            for j in range(i + 1, len(ins)):
                a, wa = ins[i]
                b, wb = ins[j]
                recs.append({"kind": "co-in", "tree": ((str(a), str(b)), str(h)),
                             "tail": [a, b], "head": h,
                             "weight": round(max(wa, wb), 4)})
    for a, outs in adj.items():
        outs = sorted(outs, key=lambda x: str(x[0]))
        for i in range(len(outs)):
            for j in range(i + 1, len(outs)):
                b, wb = outs[i]
                c, wc = outs[j]
                recs.append({"kind": "co-out", "tree": (str(a), (str(b), str(c))),
                             "tail": [a], "head": (b, c),
                             "weight": round(max(wb, wc), 4)})
    recs.sort(key=lambda z: (z["weight"], z["kind"], repr(z["tree"])))
    return recs[:max_trees]


def _intcomplex_weighted_v2(weighted_edges, selected, vertices=()):
    """Generators for the leaf-graded interaction complex: vertices (deg 1, w 0),
    observed directed edges (deg 2, edge weight), selected three-leaf trees (deg 3)."""
    weighted = {str(x): 0.0 for x in vertices}
    for a, b, w in weighted_edges:
        sa, sb = str(a), str(b)
        weighted.setdefault(sa, 0.0)
        weighted.setdefault(sb, 0.0)
        if sa == sb:
            continue
        key = (sa, sb)
        ww = round(float(w), 4)
        if key not in weighted or ww < weighted[key]:
            weighted[key] = ww
    for rec in selected:
        key = rec["tree"]
        if key not in weighted or rec["weight"] < weighted[key]:
            weighted[key] = rec["weight"]
    return weighted


def intcomplex_view_v2(weighted_edges, thresholds=HO_THRESHOLDS, max_trees=HO_MAX_TREES,
                       selected=None, *, vertices=()):
    """Leaf-graded interaction-tree complex (v2 V4, 21 features, multiplicity-aware).

    Allowed chains C_p(t) = A_p(t) cap partial^{-1}(A_{p-1}(t)) are equivalent to the
    kernel/boundary construction of :class:`IntComplex`; barcode summaries count the
    interval multiplicities.
    """
    thresholds = _grid(thresholds)
    weighted_edges = list(weighted_edges)
    vertices = tuple(vertices)
    _check_v2(weighted_edges, vertices)
    if selected is None:
        selected = select_interactions_v2(weighted_edges, max_trees)
    weighted = _intcomplex_weighted_v2(weighted_edges, selected, vertices)
    out = {"ic_n_trees": float(len(selected)), "ic_max_deg": 1.0}
    ic = IntComplex(weighted)
    out["ic_max_deg"] = float(ic.max_deg)
    for t in thresholds:
        pt = "ic_t%02d" % int(round(t * 10))
        betti = ic.betti(t)
        for d in (1, 2, 3):
            out["%s_b%d" % (pt, d)] = float(betti.get(d, 0))
    bars = ic.barcodes()

    def _mult(b):
        return int(b.get("multiplicity", 1))

    finite = [(float(b["birth"]), float(b["death"]), _mult(b))
              for b in bars if b.get("death") is not None]
    lens = [d - b for b, d, _ in finite]
    out["ic_bars_count"] = float(sum(_mult(b) for b in bars))
    out["ic_bars_n_essential"] = float(sum(_mult(b) for b in bars
                                            if b.get("death") is None))
    out["ic_bars_max_persistence"] = float(max(lens, default=0.0))
    out["ic_bars_sum_persistence"] = float(sum(m * (d - b) for b, d, m in finite))
    out["ic_bars_max_birth"] = float(max((float(b["birth"]) for b in bars), default=0.0))
    out["ic_bars_b2_count"] = float(sum(_mult(b) for b in bars if b.get("degree") == 2))
    out["ic_bars_b3_count"] = float(sum(_mult(b) for b in bars if b.get("degree") == 3))
    return out


def hypergraph_view_v2(weighted_edges, thresholds=HO_THRESHOLDS, max_trees=HO_MAX_TREES,
                       selected=None):
    """Balanced directed-hyperedge incidence spectrum + regular GLMY path homology.

    v2 V5 (27 features): for each threshold t the balanced incidence
    ``B_ve(t) = 1{v in T_e}/|T_e| - 1{v in H_e}/|H_e|`` gives the four smallest
    positive eigenvalues of ``B B^T`` (zero padded), its trace and the number of
    active hyperedges; at the terminal threshold the interactions are flattened to a
    digraph and ``beta_1, beta_2`` are computed with the regular GLMY complex Omega.
    """
    thresholds = _grid(thresholds)
    weighted_edges = list(weighted_edges)
    _check_v2(weighted_edges)
    if selected is None:
        selected = select_interactions_v2(weighted_edges, max_trees)
    nodes = sorted({x for a, b, _ in weighted_edges for x in (a, b)}, key=str)
    v_idx = {x: i for i, x in enumerate(nodes)}
    if _np is None and selected:
        import warnings
        warnings.warn("V5 eigenvalues unavailable without NumPy; -1 marks missing values",
                      RuntimeWarning, stacklevel=2)
    out = {"hg_n_hyperedges": float(len(selected))}
    for t in thresholds:
        pt = "hg_t%02d" % int(round(t * 10))
        sel = [rec for rec in selected if rec["weight"] <= t + 1e-9]
        out["%s_n_active" % pt] = float(len(sel))
        if _np is not None:
            B = _np.zeros((len(nodes), len(sel)), dtype=float)
            for j, rec in enumerate(sel):
                tail, head = rec["tail"], rec["head"]
                for x in tail:
                    B[v_idx[x], j] += 1.0 / len(tail)
                if isinstance(head, tuple):
                    for x in head:
                        B[v_idx[x], j] -= 1.0 / len(head)
                else:
                    B[v_idx[head], j] -= 1.0
            L = B @ B.T
            ev = _np.linalg.eigvalsh(L)
            nz = ev[ev > 1e-8]
            for j in range(4):
                out["%s_lap_nz%d" % (pt, j)] = float(nz[j]) if j < len(nz) else 0.0
            out["%s_lap_trace" % pt] = float(_np.trace(L))
        else:
            for j in range(4):
                out["%s_lap_nz%d" % (pt, j)] = -1.0 if sel else 0.0
            out["%s_lap_trace" % pt] = 1.5 * len(sel)
        if t == thresholds[-1]:
            if sel:
                he_list = [{"tail": list(rec["tail"]),
                            "head": (list(rec["head"]) if isinstance(rec["head"], tuple)
                                     else rec["head"]),
                            "sign": 1, "weight": 1.0} for rec in sel]
                hd = hyperedges_to_higher_order_digraph(nodes, he_list, sign_mode="all")
                res = regular_homology(hd, max_degree=2, field="Fp", max_paths=MAX_PATHS)
                out["%s_b1" % pt] = float(res.betti.get(1, 0))
                out["%s_b2" % pt] = float(res.betti.get(2, 0))
            else:
                out["%s_b1" % pt] = 0.0
                out["%s_b2" % pt] = 0.0
    return out


def persistence_vectorization(bars_h1, grid=None, n_layers=2, img_size=4):
    """Persistence landscape + persistence image of H1 bars (pure Python)."""
    if grid is None:
        grid = tuple(1.0 + 0.25 * i for i in range(13))
    finite = [(float(b), float(d)) for b, d in bars_h1 if d is not None]
    out = {}
    for k in range(1, n_layers + 1):
        for gi, t in enumerate(grid):
            vals = sorted((max(0.0, min(t - b, d - t)) for b, d in finite), reverse=True)
            out["pl_l%d_g%02d" % (k, gi)] = vals[k - 1] if len(vals) >= k else 0.0
    acc = [[0.0] * img_size for _ in range(img_size)]
    sigma = 0.6
    for b, d in finite:
        p = max(0.0, d - b)
        for bi in range(img_size):
            bc = 1.0 + 3.0 * (bi + 0.5) / img_size
            for pi in range(img_size):
                pc = 3.0 * (pi + 0.5) / img_size
                acc[bi][pi] += p * math.exp(-((b - bc) ** 2 + (p - pc) ** 2) / (2 * sigma ** 2))
    for bi in range(img_size):
        for pi in range(img_size):
            out["pi_%d%d" % (bi, pi)] = acc[bi][pi]
    out["vec_n_bars_h1"] = float(len(bars_h1))
    return out


def multiresolution_view(edges, u, v, ks=(1, 3), thresholds=DEFAULT_THRESHOLDS,
                         max_nodes=120, max_edges=600):
    """Localized homology Betti curves at alternative BFS radii (core GLMY)."""
    out = {}
    for k in ks:
        nodes, sub_edges, layer, _ = local_subgraph(
            edges, u, v, k1=k, k2=k, max_nodes=max_nodes, max_edges=max_edges)
        w = assign_filtration_weights(sub_edges, layer)
        prefix = "mr_k%d" % k
        try:
            hd = HigherOrderDigraph(vertices=nodes, interactions=[(a, b) for a, b, _ in w])
            for dim in (0, 1):
                sk = skeleton_persistence(hd, degree=dim, field="Fp", max_paths=MAX_PATHS)
                bars = [(b["birth"], b.get("death")) for b in sk]
                for i, val in enumerate(betti_curve(bars, thresholds)):
                    out["%s_b%d_c%02d" % (prefix, dim, i)] = float(val)
            out["%s_n_nodes" % prefix] = float(len(nodes))
            out["%s_n_edges" % prefix] = float(len(sub_edges))
        except Exception:
            for dim in (0, 1):
                for i in range(len(thresholds)):
                    out["%s_b%d_c%02d" % (prefix, dim, i)] = -1.0
            out["%s_n_nodes" % prefix] = -1.0
            out["%s_n_edges" % prefix] = -1.0
    return out


def pph_view(weighted_edges, nodes, thresholds=DEFAULT_THRESHOLDS):
    """Core GLMY PPH Betti curves + skeleton persistence summary (zero deps)."""
    out = {}
    try:
        hd = HigherOrderDigraph(vertices=nodes,
                                interactions=[(a, b) for a, b, _ in weighted_edges])
        for dim in (0, 1):
            sk = skeleton_persistence(hd, degree=dim, field="Fp", max_paths=MAX_PATHS)
            bars = [(b["birth"], b.get("death")) for b in sk]
            for i, val in enumerate(betti_curve(bars, thresholds)):
                out["pph_b%d_curve_%02d" % (dim, i)] = float(val)
            for k, v in bar_summary(bars).items():
                out["pph_b%d_%s" % (dim, k)] = float(v)
        sk = skeleton_persistence(hd, degree=1, field="Fp", max_paths=MAX_PATHS)
        out["skel_b1_count"] = float(sum(int(b.get("multiplicity", 1)) for b in sk))
        out["skel_b1_essential"] = float(sum(int(b.get("multiplicity", 1))
                                             for b in sk if b.get("death") is None))
    except Exception:
        for dim in (0, 1):
            for i in range(len(thresholds)):
                out["pph_b%d_curve_%02d" % (dim, i)] = -1.0
    return out


def local_stats(nodes, edges, layer, u, v, truncated):
    n, m = len(nodes), len(edges)
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
    radj = {}
    for a, b in edges:
        radj.setdefault(b, set()).add(a)
    n_2paths = sum(len(adj.get(y, ())) for x in adj for y in adj[x])
    n_tri = sum(1 for a in adj for b in adj[a] for c in adj.get(b, ())
                if c != a and c in adj[a]) // 3
    recip = sum(1 for a, b in edges if a in adj.get(b, ())) / m if m else 0.0
    return {
        "stat_n_nodes": float(n), "stat_n_edges": float(m),
        "stat_density": m / (n * (n - 1)) if n > 1 else 0.0,
        "stat_mean_outdeg": m / n if n else 0.0,
        "stat_reciprocal_ratio": recip,
        "stat_n_2paths": float(n_2paths),
        "stat_directed_3cycles": float(n_tri),
        "stat_truncated": float(truncated),
        "stat_common_out_neighbors": float(len(adj.get(u, set()) & adj.get(v, set()))),
        "stat_common_in_neighbors": float(len(radj.get(u, set()) & radj.get(v, set()))),
    }


def extract_multiview_features(edges, u, v, r=None, k1=2, k2=2,
                               max_nodes=200, max_edges=1000,
                               include_intcomplex=True, include_laplacian=True,
                               include_hypergraph=True, include_vectorize=True,
                               include_multires=True, max_trees=HO_MAX_TREES,
                               feature_version="v2"):
    """Compute the full multi-view path-homological feature family for (u, v, r).

    ``edges``: iterable of training triples ``(h, r, t)`` or ``(h, t)``.
    Default v2 changes the schema to 259 keys. Use feature_version="v1"
    for 269 legacy keys. Refit models and invalidate caches on migration.
    Without NumPy, active V5 eigenvalues use -1 (missing).
    """
    if feature_version not in ("v1", "v2"):
        raise ValueError("feature_version must be v1 or v2")
    if iter(edges) is edges:
        edges = list(edges)
    nodes, sub_edges, layer, truncated = local_subgraph(
        edges, u, v, k1=k1, k2=k2, max_nodes=max_nodes, max_edges=max_edges)
    w = assign_filtration_weights(sub_edges, layer)
    feats = {}
    feats.update(pph_view(w, nodes))
    feats.update(local_stats(nodes, sub_edges, layer, u, v, truncated))
    if include_multires:
        feats.update(multiresolution_view(edges, u, v))
    if include_laplacian:
        feats.update(path_laplacian_spectrum(w))
    selected = None
    if feature_version == "v2" and (include_intcomplex or include_hypergraph):
        selected = select_interactions_v2(w, max_trees)
    if include_intcomplex:
        if feature_version == "v2":
            feats.update(intcomplex_view_v2(w, max_trees=max_trees, selected=selected, vertices=nodes))
        else:
            feats.update(intcomplex_view(w, max_trees=max_trees))
    if include_hypergraph:
        if feature_version == "v2":
            feats.update(hypergraph_view_v2(w, max_trees=max_trees, selected=selected))
        else:
            feats.update(hypergraph_view(w, max_trees=max_trees))
    if include_vectorize:
        try:
            hd = HigherOrderDigraph(vertices=nodes,
                                    interactions=[(a, b) for a, b, _ in w])
            sk = skeleton_persistence(hd, degree=1, field="Fp", max_paths=MAX_PATHS)
            feats.update(persistence_vectorization([(b["birth"], b.get("death")) for b in sk]))
        except Exception:
            feats.update(persistence_vectorization([]))
    return feats


def feature_groups(features):
    """Split a flat feature dict into the six named views."""
    cols = list(features.keys())
    return {
        "pph_stats": [c for c in cols if c.startswith(("pph_", "stat_", "skel_"))],
        "multires": [c for c in cols if c.startswith("mr_")],
        "laplacian": [c for c in cols if c.startswith("lap_")],
        "intcomplex": [c for c in cols if c.startswith("ic_")],
        "hypergraph": [c for c in cols if c.startswith("hg_")],
        "vectorize": [c for c in cols if c.startswith(("pl_", "pi_", "vec_"))],
    }


def subgraph_cache_key(edges, u, v, r=None):
    """Content hash of the local subgraph for cross-split feature caching."""
    payload = json.dumps({
        "u": str(u), "v": str(v), "r": str(r),
        "edges": sorted("%s->%s" % (e[-2], e[-1]) for e in edges),
    }, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()
