# Changelog

All notable changes to `hoi-toolkit` are documented here. This project uses semantic
versioning for its public API (`0.x` minor releases may still refine new modules).

## Unreleased

### Added
- PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`): on GitHub
  Release or manual dispatch it builds the sdist and wheel, runs `twine check`, and
  publishes to PyPI via OIDC without any long-lived API token. Step-by-step setup is
  documented in `docs/publishing.md`.

## 0.8.0 — 2026-12-26

### Added
- **Standard regular GLMY path complex Ω** (`hoi_toolkit/primitive_glmy.py`): new
  `regular` flag on `PrimitivePathComplex`, `primitive_homology`, and
  `relative_homology` (default `False`, preserving the original primitive path
  complex Π behavior for backward compatibility). When `regular=True`, faces with
  consecutive repeated vertices vanish in the quotient, matching the standard
  regular GLMY convention on digraphs with reciprocal edges. Convenience entries:
  `regular_homology` and `regular_relative_homology`.
- **Multi-view local path-homology feature family for KG link prediction**
  (`hoi_toolkit/kg_features.py`, zero third-party dependencies): `local_subgraph`,
  `assign_filtration_weights`, `pph_view`, `intcomplex_view`, `hypergraph_view`,
  `multiresolution_view`, `path_laplacian_spectrum`, `persistence_vectorization`,
  `feature_groups`, `extract_multiview_features`, `subgraph_cache_key`.

### Tests
- `tests/test_regular_glmy.py`: regression on the Π vs Ω reciprocal-edge counterexample,
  ∂²=0 and the combinatorial criterion under `regular=True`.
- `tests/test_kg_features.py`: unit tests for graph filters, feature views and cache keys.

### Compatibility
- Fully backward compatible with 0.7.0: all 48 public exports are additive, and the
  original primitive GLMY pipeline is unchanged with `regular=False` (default).

## 0.7.0 — 2026-12-23

### Added
- **Zero-dependency MCP server** (`hoi_toolkit/mcp_server.py`, stdio, JSON-RPC 2.0)
  exposing six read-only tools to AI clients: `validate_higher_order_digraph`,
  `flatten_higher_order_digraph`, `primitive_homology`, `relative_homology`,
  `skeleton_persistence`, `hyperedges_homology` (all over `F_p` or exact `Q`).
- Entry points: `python -m hoi_toolkit.mcp_server`, the `hoi-mcp` console script,
  `python -m hoi_toolkit mcp`, or running `hoi_toolkit/mcp_server.py` directly.
- Docs: `docs/mcp_server.md` (client configuration for Claude Desktop / Cursor /
  WorkBuddy, tool reference, graph and hyperedge input formats, limits, error codes).
- Tests: `tests/test_mcp_server.py` (5 end-to-end tests: protocol handshake and
  version fallback, all six tools incl. paper Examples 3.5/6.2/7.2, hyperedge graph
  round-trip, invalid parameters, unknown tool/method, malformed JSON, batch
  rejection, direct-script launch).

### Changed
- Version 0.7.0; README documents MCP setup and installs by the `v0.7.0` tag.

## 0.6.0 — 2026-12-22

### Added
- **Exact rational coefficient field `Q`** in addition to `F_p`: all homology APIs
  (`PrimitivePathComplex`, `primitive_homology`, `relative_homology`,
  `induced_chain_map`, `induced_homology_map`, `mayer_vietoris_conditions`,
  `skeleton_rank_invariant`, `skeleton_persistence`) accept `field="Q"`, using
  `fractions.Fraction` arithmetic in the same sparse engine. `HomologyResult` and
  `InducedHomologyMap` record `field` (and `prime=None` for `Q`); JSON conversion
  preserves exact rational coefficients. `F_p` remains the default fast path.
- Generic field abstraction in `sparse_field.py` (`Field`, `PrimeField`,
  `RationalField`, `RATIONAL`, `as_field`); `validate_prime` now restricts to
  `[2, 2^64)` so Miller–Rabin determinism is guaranteed.
- CLI: `primitive --field Q`; `primitive --hyperedges FILE` with `--sign-mode`,
  `--min-weight`, `--bracketing` to go directly from hyperedge JSON to homology.
- Validation additions: rational field algebra vs Fraction dense RREF; Q-mode
  homology/relative/persistence/induced-map tests; dense persistence rank-invariant
  reference (36 cases); functoriality check `g_* f_* = Id` on graphs with extra
  components; CLI end-to-end tests (`tests/test_cli.py`).

### Fixed
- `boundary_chain` and all chain vector helpers now work over either coefficient
  domain without assuming integer residues.

## 0.5.0 — 2026-12-22

### Changed
- Replaced the dense-RREF homology engine with an exact sparse `F_p` linear algebra
  core (`hoi_toolkit/sparse_field.py`): incremental echelon bases, sparse kernel of
  column matrices, coordinate solvers. Dense 10-node graphs no longer stall; 200-node
  sparse graphs complete degree-2 homology in ~0.05 s.
- Reworked `PrimitivePathComplex` around sparse boundary columns; `D[n]` remains
  available as a lazily materialized dense compatibility view.
- Reworked relative homology via the long exact sequence of a pair, persistence via
  rank invariants, Mayer–Vietoris surjectivity checks, and induced chain/homology
  maps to use the sparse kernel. All results match the previous implementation on
  randomized cross-checks.
- `FlatDigraph` now rejects duplicate vertices and deduplicates repeated edges.
- `HigherOrderDigraph.from_terms` sorts deterministically; added `from_dict`.
- `hyperedges_to_higher_order_digraph` now supports arbitrary tail length with an
  explicit `bracketing` convention ("left" default, "right" optional), in addition
  to the original 2/3-body encodings and JSON-style nested input.

### Added
- `skeleton_rank_invariant` and `barcode_rank_invariant`.
- Deterministic Miller–Rabin validation of the coefficient prime.
- Correct 0-path boundary convention (∂ of a vertex is 0).
- Validation and benchmark suites:
  - `tests/dense_reference.py` (independent dense reference implementation),
  - `tests/test_sparse_field.py` (5 tests),
  - `tests/test_validation.py` (15 tests: reference comparisons, Euler–Poincaré,
    chain maps, H-homotopy invariance, Mayer–Vietoris, persistence consistency,
    input robustness, hyperedge/JSON round-trip),
  - `benchmarks/run_benchmarks.py` with `benchmarks/results.json`.
- Publication materials: `docs/validation_report.md`, `docs/api_reference.md`,
  `paper/paper.md`, `paper/paper.bib`, `CITATION.cff`, CI workflow.

### Fixed
- Composite `prime` values were not rejected; now `ValueError`.
- `boundary_chain` returned a spurious 0-face for 0-paths; now zero.
- Repeated edges could duplicate allowed paths; now deduplicated.
- PNAS report regenerated with the sparse engine; results unchanged, runtime 0.25 s.

## 0.4.0 — 2026-12-22

### Added
- Box product `box_product`, one-step H-homotopy witness, induced chain maps and
  homology maps, Mayer–Vietoris condition checks, simulated-data end-to-end example.
- PNAS three-species experiment (100 strains × 3 modes) and ecosystem survey.
- `tests/test_higher_order.py` random-invariant checks.

## 0.3.0 — 2026-12-22

### Added
- `HigherOrderDigraph`, `FlatDigraph`, primitive path complex `Ω_*`, primitive
  homology, relative homology, skeleton persistence, paper examples and CLI
  `primitive` subcommand.

## 0.2.0 — 2026-12-22

### Added
- Baseline hypernetwork estimation, tree-complex homology (`IntComplex`), bundled
  PathHomFast vendor code and correctness tests.
