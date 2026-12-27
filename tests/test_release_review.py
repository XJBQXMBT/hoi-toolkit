import unittest, random
from unittest.mock import patch
import hoi_toolkit.intcomplex as ic
import hoi_toolkit.kg_features as k
from hoi_toolkit import HigherOrderDigraph, regular_relative_homology, regular_homology

class Review(unittest.TestCase):
    def test_fields(self):
        rng=random.Random(42)
        for p in (2,1000003,1000000007,4294967291):
            for j in range(51):
                a=[[rng.randrange(-p,p) for _ in range(5)] for _ in range(j%7)]
                if not j:
                    a=[[p-1,p-2],[1,2]]
                n=5 if j else 2
                def run():
                    return ic._rank(a,n,p),ic._nullspace(a,n,p)
                got=run()
                with patch.object(ic,'_np',None):
                    self.assertEqual(got,run())

    def test_faces(self):
        u=(('a','b'),'h')
        self.assertEqual(ic.boundary(u),{('a','h'):-1,('b','h'):1,('a','b'):1})
        a=[('a','h',1),('b','h',1)]
        z=k._intcomplex_weighted_v2(a,k.select_interactions_v2(a))
        c=ic.IntComplex(z)
        self.assertIn(('a','b'),c.basis[2])
        self.assertNotIn(('a','b'),z)
        self.assertEqual(c.spaces(1)[2][2],0)
        z.update({'g':0,('a','g'):1,('b','g'):1,(('a','b'),'g'):1})
        self.assertEqual(ic.IntComplex(z).spaces(1)[2][2],1)

    def test_isolates(self):
        self.assertEqual(k.extract_multiview_features([], 'a','b')['ic_t40_b1'],2)
        self.assertEqual(k.intcomplex_view_v2([],vertices=['a','b','c'])['ic_bars_count'],3)

    def test_grid(self):
        for ts in ([],[4,2],[1,1],[1,1.01],[float('nan')]):
            with self.assertRaises(ValueError):
                k.hypergraph_view_v2([],ts)
        with self.assertRaises(ValueError):
            k.extract_multiview_features([],1,2,feature_version='V2')

    def test_schema(self):
        a=[('a','b',1),('a','c',1)]
        keys={'hg_t'+t+'_'+x for t in ('15','25','35','40') for x in ('lap_nz0','lap_nz1','lap_nz2','lap_nz3','n_active','lap_trace')}
        keys.update(['hg_t40_b1','hg_t40_b2','hg_n_hyperedges'])
        with patch.object(k,'_np',None),self.assertWarns(RuntimeWarning):
            y=k.hypergraph_view_v2(iter(a))
        self.assertEqual(set(y),keys)
        self.assertEqual(y['hg_t40_lap_trace'],1.5)
        self.assertEqual(y['hg_t40_lap_nz0'],-1)

    def test_loops(self):
        from hoi_toolkit import FlatDigraph
        with self.assertRaises(ValueError):
            HigherOrderDigraph(vertices=['a'],interactions=[('a','a')],validate=False)
        a=HigherOrderDigraph(vertices=['a'],interactions=[])
        m=patch.object(HigherOrderDigraph,'flatten',return_value=FlatDigraph(['a'],[('a','a')]))
        m.start()
        self.addCleanup(m.stop)
        b=HigherOrderDigraph(vertices=['a'],interactions=[])
        with self.assertRaisesRegex(ValueError,'loopless'):
            regular_homology(a)
        with self.assertRaisesRegex(ValueError,'loopless'):
            regular_relative_homology(a,b)

    def test_order(self):
        a=[('b','a',1.50004),('c','a',1),('c','b',1)]
        self.assertEqual(k.select_interactions_v2(a),k.select_interactions_v2(reversed(a)))
        self.assertEqual(k.hypergraph_view_v2(a)['hg_t15_n_active'],2)
        for x in [[('a','b',1)]*2,[(1,'1',1)],[('a','a',1)]]:
            with self.assertRaises(ValueError):
                k.select_interactions_v2(x)
