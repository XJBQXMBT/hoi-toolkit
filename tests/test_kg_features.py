# -*- coding: utf-8 -*-
"""Unit tests for the KG multi-view path-homological feature family."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hoi_toolkit import (
    assign_filtration_weights,
    extract_multiview_features,
    feature_groups,
    local_subgraph,
    path_laplacian_spectrum,
    subgraph_cache_key,
)

TRIANGLE = [("a", "r", "b"), ("b", "r", "c"), ("c", "r", "a")]
CHORD = TRIANGLE + [("a", "r", "d"), ("d", "r", "c")]


class TestKGFeatures(unittest.TestCase):
    def test_local_subgraph(self):
        nodes, edges, layer, truncated = local_subgraph(CHORD, "a", "c", k1=2, k2=2)
        self.assertIn("a", nodes)
        self.assertIn("c", nodes)
        self.assertFalse(truncated)
        self.assertEqual(layer["a"], 0)
        self.assertEqual(layer["c"], 0)

    def test_betti_and_laplacian_harmonic(self):
        feats = extract_multiview_features(TRIANGLE, "a", "b", "r")
        self.assertEqual(feats["pph_b1_curve_15"], 1.0)  # t=4.0, H1 alive
        self.assertEqual(feats["lap_t40_harmonic"], 1.0)  # singular cycle
        self.assertEqual(feats["lap_t40_n_tri"], 0.0)  # C3 has no Omega_2 (transitive triangle)
        chord = extract_multiview_features(TRIANGLE + [("a", "r", "c")], "a", "b", "r")
        self.assertEqual(chord["lap_t40_n_tri"], 1.0)
        self.assertEqual(chord["lap_t40_harmonic"], 1.0)  # 4 edges - rank d1(2) - rank d2(1)

    def test_feature_groups_complete(self):
        feats = extract_multiview_features(CHORD, "a", "c", "r")
        groups = feature_groups(feats)
        self.assertEqual(set(groups), {
            "pph_stats", "multires", "laplacian", "intcomplex", "hypergraph", "vectorize"})
        self.assertEqual(sum(len(v) for v in groups.values()), len(feats))
        self.assertTrue(all(isinstance(v, (int, float)) for v in feats.values()))

    def test_direction_sensitivity_of_relative_homology(self):
        # Undirected-identical graphs: a->b->c + c->a (closing cycle) vs a->c (shortcut)
        from hoi_toolkit import HigherOrderDigraph, relative_homology
        base = HigherOrderDigraph(vertices=["a", "b", "c"],
                                  interactions=[("a", "b"), ("b", "c")])
        cyc = HigherOrderDigraph(vertices=["a", "b", "c"],
                                 interactions=[("a", "b"), ("b", "c"), ("c", "a")])
        acy = HigherOrderDigraph(vertices=["a", "b", "c"],
                                 interactions=[("a", "b"), ("b", "c"), ("a", "c")])
        self.assertEqual(relative_homology(cyc, base, max_degree=2).betti.get(1), 1)
        self.assertEqual(relative_homology(acy, base, max_degree=2).betti.get(1), 0)

    def test_cache_key_deterministic(self):
        self.assertEqual(subgraph_cache_key(TRIANGLE, "a", "b", "r"),
                         subgraph_cache_key(TRIANGLE, "a", "b", "r"))
        self.assertNotEqual(subgraph_cache_key(TRIANGLE, "a", "b", "r"),
                            subgraph_cache_key(CHORD, "a", "b", "r"))


if __name__ == "__main__":
    unittest.main()
