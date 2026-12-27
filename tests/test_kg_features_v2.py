# -*- coding: utf-8 -*-
"""Unit tests for the v2 KG feature views (0.9.0): V4 leaf-graded interaction
complex and V5 balanced incidence + regular GLMY path homology."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hoi_toolkit import (
    IntComplex,
    PrimitivePathComplex,
    FlatDigraph,
    extract_multiview_features,
    feature_groups,
    hyperedges_to_higher_order_digraph,
    intcomplex_view_v2,
    hypergraph_view_v2,
    local_subgraph,
    assign_filtration_weights,
    primitive_homology,
    regular_homology,
)
from hoi_toolkit.kg_features import (
    HO_THRESHOLDS,
    _intcomplex_weighted_v2,
    select_interactions_v2,
)

TRIANGLE = [("a", "r", "b"), ("b", "r", "c"), ("c", "r", "a")]
CHORD = TRIANGLE + [("a", "r", "d"), ("d", "r", "c")]
RECIPROCAL = [("a", "b", 1.0), ("b", "a", 1.0), ("a", "c", 1.0), ("c", "a", 1.0)]


class TestKGFeaturesV2(unittest.TestCase):
    def test_v2_dimensions(self):
        feats = extract_multiview_features(CHORD, "a", "c", "r")
        groups = feature_groups(feats)
        self.assertEqual(len(feats), 259)
        self.assertEqual({k: len(v) for k, v in groups.items()}, {
            "pph_stats": 60, "multires": 68, "laplacian": 40,
            "intcomplex": 21, "hypergraph": 27, "vectorize": 43})
        self.assertNotIn("hg_t40_b3", feats)
        v1 = extract_multiview_features(CHORD, "a", "c", "r", feature_version="v1")
        self.assertEqual(len(v1), 269)
        self.assertIn("hg_t40_b3", v1)

    def test_v4_max_deg3_and_shared_interactions(self):
        nodes, sub_edges, layer, _ = local_subgraph(CHORD, "a", "c")
        w = assign_filtration_weights(sub_edges, layer)
        selected = select_interactions_v2(w)
        self.assertGreater(len(selected), 0)
        iv = intcomplex_view_v2(w, selected=selected)
        hv = hypergraph_view_v2(w, selected=selected)
        self.assertEqual(iv["ic_max_deg"], 3.0)
        self.assertEqual(iv["ic_n_trees"], float(len(selected)))
        self.assertEqual(hv["hg_n_hyperedges"], iv["ic_n_trees"])
        self.assertGreater(iv["ic_t40_b2"], 0.0)

    def test_v4_barcode_multiplicity_matches_betti(self):
        nodes, sub_edges, layer, _ = local_subgraph(CHORD, "a", "c")
        w = assign_filtration_weights(sub_edges, layer)
        selected = select_interactions_v2(w)
        weighted = _intcomplex_weighted_v2(w, selected)
        ic = IntComplex(weighted)
        bars = ic.barcodes()
        for t in HO_THRESHOLDS:
            betti = ic.betti(t)
            for d in (1, 2, 3):
                alive = sum(int(b.get("multiplicity", 1)) for b in bars
                            if b.get("degree") == d and b["birth"] <= t + 1e-12
                            and (b.get("death") is None or b["death"] > t + 1e-12))
                self.assertEqual(int(betti.get(d, 0)), alive,
                                 msg="t=%s d=%s" % (t, d))

    def test_v5_regular_omega_counterexample(self):
        selected = select_interactions_v2(RECIPROCAL)
        hv = hypergraph_view_v2(RECIPROCAL, selected=selected)
        self.assertEqual(hv["hg_t40_b1"], 0.0)
        self.assertEqual(hv["hg_t40_b2"], 0.0)
        nodes = sorted({x for a, b, _ in RECIPROCAL for x in (a, b)}, key=str)
        he_list = [{"tail": list(r["tail"]),
                    "head": (list(r["head"]) if isinstance(r["head"], tuple) else r["head"]),
                    "sign": 1, "weight": 1.0} for r in selected]
        hd = hyperedges_to_higher_order_digraph(nodes, he_list, sign_mode="all")
        b_omega = regular_homology(hd, max_degree=2, field="Fp", max_paths=60000).betti
        b_pi = primitive_homology(hd, max_degree=2, field="Fp", max_paths=60000).betti
        self.assertEqual(b_omega.get(1), 0)
        self.assertEqual(b_pi.get(1), 1)

    def test_regular_rejects_self_loop(self):
        with self.assertRaises(ValueError):
            PrimitivePathComplex(FlatDigraph(["a"], [("a", "a")]), regular=True)
        # primitive convention still accepts the graph
        PrimitivePathComplex(FlatDigraph(["a"], [("a", "a")]), regular=False)


if __name__ == "__main__":
    unittest.main()
