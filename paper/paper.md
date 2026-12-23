---
title: "hoi_toolkit: exact primitive GLMY homology and interaction-order persistence for higher-order interaction digraphs"
tags:
  - Python
  - topological data analysis
  - path homology
  - higher-order interactions
  - directed graphs
  - persistent homology
date: 22 December 2026
bibliography: paper.bib
---

# Summary

Many complex systems contain interactions that act on other interactions, not only on
individual components: a regulatory factor can modulate a regulatory edge, and the
effect of a partner can itself depend on the presence of another partner. Ordinary
directed graphs represent only pairwise relations, and the recent theory of
**higher-order interaction digraphs** gives these nested relations a recursive,
fully directed construction [@dong2026primitive]. Associated with every such digraph
`G` is an ordinary **flat digraph** `D(G)` whose vertices include interactions that
occur as sources or targets; primitive GLMY path homology is then defined on `D(G)`
via the chain complex `Ω_*` of allowed directed paths, without quotienting out
irregular paths [@grigoryan2012homologies; @li2025primitive].

`hoi_toolkit` is a zero-dependency, pure-Python implementation of this theory. It
integrates data structures for higher-order interaction digraphs, exact sparse
homology over finite prime fields or exactly over the rational field `Q`, relative
homology, homomorphisms and one-step H-homotopy witnesses, Mayer–Vietoris condition
checks, canonical skeleton-filtration persistence, and a bridge from directed
hyperedges estimated from time-series data.
The package is designed both as a reproducible reference implementation of the
mathematical results and as a practical engine for analysing moderate-size networks.

# Statement of need

The primitive GLMY theory for higher-order interaction digraphs supplies several
results that have no direct implementation elsewhere: H-homotopy invariance for
strict homomorphisms, the long exact sequence of a pair, a Mayer–Vietoris sequence
with explicitly checkable conditions, and an interaction-order persistence invariant
whose filtration comes from the order grading itself rather than an external weight
function. Existing software covers pieces of the picture—PathHomFast [@weilabmsupathhomfast],
Path Homology Exact [@yuiyuiuipathhomologyexact], regular path-homology packages, and
higher-order network libraries such as XGI and HyperNetX—but none combines the
recursive interaction-digraph data model with primitive path homology, the algebraic
constructions above, and a data path from estimated hyperedges to persistence
barcodes.

The need is concrete. In hypernetwork analysis of microbial time series [@feng2024hypernetwork], effects such as a two-species combination influencing a third species, or one species
changing the influence of another on a third, are routinely reported as directed
hyperedges. Translating these objects into a homology theory requires decisions
about nesting, downward closure, and the coefficient field, which are easy to get
subtly wrong. `hoi_toolkit` makes those choices explicit and testable.

# Software design

The core package has no third-party dependencies. Its main components are:

1. **Interaction digraph layer** (`higher_order.py`). `HigherOrderDigraph` stores a
   finite downward-closed family of terms; a positive-order interaction is a pair
   `(source, target)` with `source != target`, and order satisfies
   `ord(a,b) = ord(a) + ord(b) + 1`. The class computes skeletons `G^(p)`, the
   flat digraph `D(G)`, the fixed-vertex filtration `D^(p)(G)` used in persistence,
   subobject and induced-subobject checks, and validates graph maps and strict
   homomorphisms. `box_product` builds `G ⊠ I_n` and `one_step_homotopy_witness`
   attempts to construct a strict homomorphism on the box.

2. **Exact sparse homology layer** (`sparse_field.py`, `primitive_glmy.py`). For a
   degree `n`, `Ω_n` is the kernel of the sparse "forbidden face" matrix. Kernels,
   ranks, and coordinates are computed over a field—`F_p` by default or exactly
   over `Q` with `field="Q"`—by an incremental sparse echelon algorithm with
   explicit combination tracking; no floating-point arithmetic is used. Betti
   numbers are obtained as
   `dim Ω_n − rank ∂_n − rank ∂_{n+1}`, representatives are selected modulo boundary
   images, and relative Betti numbers are computed from the long exact sequence of
   a pair. Persistence is computed from the rank invariant
   `R(i,j) = rank(H_k(D^i) → H_k(D^j))` and interval extraction. Path enumeration is
   protected by a configurable budget that raises `ComputationLimitError` rather
   than truncating silently.

3. **Persistence and verification utilities.** `skeleton_persistence` returns
   interval bars, `skeleton_rank_invariant` exposes the rank invariant, and
   `barcode_rank_invariant` reconstructs one from the other so that consistency can
   be checked independently. A deterministic Miller–Rabin test rejects composite
   coefficient moduli.

4. **Data bridge, CLI and MCP server.** `hyperedges_to_higher_order_digraph` maps
   directed hyperedges to nested interactions with an explicit, documented
   bracketing convention. The command `python -m hoi_toolkit primitive` accepts JSON
   graphs or hyperedge JSON files (`--hyperedges`), selects `F_p` or `Q`, prints
   Betti numbers, optional generators and barcodes, and writes JSON. For agent
   interoperability, a zero-dependency Model Context Protocol (MCP) server over
   stdio exposes six read-only tools (`validate_higher_order_digraph`,
   `flatten_higher_order_digraph`, `primitive_homology`, `relative_homology`,
   `skeleton_persistence`, `hyperedges_homology`) so LLM-based assistants can
   invoke the computations directly without writing Python.

The package preserves compatibility with the earlier version's estimator and
tree-complex interfaces. The new modules are exported from the top level, and
`D[n]` remains available as a lazily dense compatibility view.

# Validation

Correctness was assessed against independent references and mathematical invariants,
not only example outputs:

- **Independent dense reference.** A separate dense-RREF implementation in
  `tests/dense_reference.py` recomputes `Ω_n`, boundary ranks and Betti numbers from
  the definitions without using the sparse engine. On 70 random directed graphs
  across degrees 1–3 and prime fields `F_2, F_3, F_5, F_1000003`, dimensions, ranks
  and Betti numbers agreed with no differences. Relative Betti numbers agreed on 30
  random subobject pairs with the same dense implementation of the quotient complex
  `Ω_*(G)/Ω_*(G0)`.
- **External implementation.** For first homology of ordinary digraphs, 228 random
  cases across three prime fields were compared with Path Homology Exact, an
  independent MIT-licensed non-regular path homology implementation; all agreed.
- **Paper examples.** The implementation reproduces the values in Examples 3.5,
  4.1, 6.2, 6.9 and 7.2, including the barcodes
  `D0 = {[0,∞), [0,1]×3, [1,2]×2}` and `D1 = {[1,∞), [2,∞)×2}`.
- **Algebraic invariants.** Tests verify `∂(Ω_n) ⊆ Ω_{n-1}` and `∂² = 0`; the
  truncated Euler–Poincaré identity; independence of homology representatives;
  the chain-map identity `∂_H M_n = M_{n-1} ∂_G` for strict homomorphisms over 15
  random embeddings; H-homotopy invariance in non-trivial examples; functoriality
  `g_* f_* = Id` on graphs with extra components; the Mayer–Vietoris condition
  checker on successful and failing pairs; skeleton rank invariants against an
  independent dense reference (36 cases); and consistency between barcodes, rank
  invariants and final Betti numbers on 25 random higher-order graphs.
- **Rational coefficients.** The `Q` arithmetic is checked against dense
  Fraction-valued RREF on 60 random matrices, and the full Q-mode pipeline
  (homology, relative homology, persistence, induced maps and JSON output) is
  compared with the large-prime computation on random graphs.
- **MCP tool layer.** End-to-end tests spawn the server over stdio and verify the
  handshake, protocol-version fallback, all six tools (including the paper's
  Examples 3.5, 6.2 and 7.2), a hyperedge-to-graph round trip, argument bounds,
  and JSON-RPC error codes for unknown tools, unknown methods and malformed JSON.
- **End-to-end checks.** A simulated four-species ODE system containing two
  second-order interactions was sampled as 80 noisy trajectories, passed through
  the estimator and the hyperedge bridge, and analysed homologically; all six true
  hyperedges were recovered and the true and estimated digraphs gave identical
  Betti numbers and persistence. On the PNAS three-species data, 300 higher-order
  interaction digraphs (100 strains × three sign modes) were analysed in about 0.2 s.

Performance is documented by a seeded benchmark script. On CPython 3.13, random
sparse digraphs with 100 vertices and 378 edges finish degree-2 homology in about
0.014 s, and 200 vertices with 806 edges in about 0.038 s; a 20-vertex graph with
14,990 allowed paths up to degree 4 finishes degree-3 homology in about 0.09 s.
The practical bottleneck is path enumeration, which grows with the number of
allowed walks; the default budget is 200,000 paths per degree.

# Limitations

The default computations are over finite prime fields; exact rational
coefficients are also available through `field="Q"` using `fractions.Fraction`.
Over tiny characteristics, torsion in path homology can produce Betti numbers
different from characteristic zero; users should state the field, choose a large
prime for fast screening, and use `Q` for small or moderate cases whenever exact
characteristic-zero values matter. The `Q` mode is slower because denominators can
grow. Persistence currently handles the canonical skeleton filtration only. The H-homotopy API finds one-step
witnesses and verifies induced maps; it does not search for arbitrary multi-step
homotopies or compute homotopy classes. Relative homology returns Betti numbers and
relative chain dimensions but not representative relative cycles. Künneth formulas
and a stability theory for the interaction-order invariant are open in the
mathematical literature and are not implemented. Finally, encoding a multi-body
hyperedge as a nested interaction requires a bracketing convention; different
conventions can yield different digraphs and should be explored in applications.

# Availability

The source code is available at <https://github.com/XJBQXMBT/hoi-toolkit> under the
MIT licence. Documentation includes a full validation report, API reference,
reproducible benchmarks, examples and a change log. The repository includes tests
that run without external data, and a GitHub Actions workflow covering Python 3.8–3.13 that passes on all six
matrix jobs. PathHomFast is vendored under its MIT licence; no third-party datasets
are redistributed.

# Acknowledgements

We thank the authors of the primitive GLMY theory and the developers of PathHomFast
and Path Homology Exact for making their software available.

# References
