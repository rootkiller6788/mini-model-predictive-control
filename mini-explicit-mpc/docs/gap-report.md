# Gap Report — Explicit Model Predictive Control

## Current Coverage

L1-L7 are Complete. L8 is Partial. L9 is Partial with documented frontiers.

## Identified Gaps

### L8: Advanced Topics

| Priority | Missing Item | Rationale |
|----------|-------------|-----------|
| Medium | Tube-based explicit MPC | Robust explicit MPC with pre-computed tubes: requires disturbance model integration |
| Medium | Stochastic explicit MPC | Chance-constrained explicit laws: requires probability distribution handling |
| Low | Explicit MPC for hybrid (MLD) systems | Mixed-integer parametric programming: NP-hard in general, research-level |

### L9: Research Frontiers

| Priority | Item | Status |
|----------|------|--------|
| Low | Approximate explicit MPC | Documented. Methods: neural network approximation, orthogonal search trees |
| Low | FPGA hardware acceleration | BST/K-D tree structures ready for hardware synthesis (region_search.h) |
| Low | Multi-parametric Nonlinear Programming (mp-NLP) | Documented. Requires nonlinear sensitivity analysis |
| Low | Explicit MPC for large-scale systems | "Curse of dimensionality": regions grow exponentially with horizon/state dim |
| Low | Data-driven explicit MPC | Use Willems' lemma to build explicit laws from data |

## No Blocking Gaps

All mandatory L1-L6 layers are Complete:
- L1: 13 core data types defined across 5 headers
- L2: 10 core concepts implemented (offline computation, PWA evaluation, mp-QP pipeline)
- L3: 10 mathematical structures (H/V polyhedra, KKT algebra, facet enumeration)
- L4: 8 fundamental theorems verified (KKT, convexity, continuity, Lyapunov, invariant set)
- L5: 14 algorithms (geometric mp-QP, 6 point-location methods, LP/QP solvers)
- L6: 6 canonical problems
- L7: 3 real-world applications

## Known Limitations

1. **Region count explosion**: For horizon N > 5 with state dim > 3, the number of critical regions grows combinatorially. Solution: approximate explicit MPC or move horizon boundaries.
2. **Degeneracy sensitivity**: Primal/dual degeneracy can cause duplicate regions or missing facets. Detection implemented but resolution is conservative.
3. **Numerical precision**: mp-QP uses LU factorization which may lose precision for ill-conditioned Hessians. Future: QR-stabilized KKT solves.
