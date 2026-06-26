# Knowledge Graph — Explicit Model Predictive Control

## L1: Definitions (Complete)

| # | Definition | C Implementation | Location |
|---|-----------|-----------------|----------|
| 1 | Affine control law (u = Kx + c) | `AffineLaw` struct | explicit_mpc.h |
| 2 | Polyhedral region (H-representation) | `EMPC_Region` struct | explicit_mpc.h |
| 3 | Explicit MPC solution (region collection) | `ExplicitMPC` struct | explicit_mpc.h |
| 4 | Linear time-invariant system (A,B) | `LTI_System` struct | explicit_mpc.h |
| 5 | Closed-loop simulation state | `EMPC_SimState` struct | explicit_mpc.h |
| 6 | mp-QP problem (H, F, G, W, E) | `MPQP_Problem` struct | mp_qp.h |
| 7 | Active set (constraint indices) | `ActiveSet` struct | mp_qp.h |
| 8 | Critical region (active set + polyhedron) | `CriticalRegion` struct | mp_qp.h |
| 9 | Halfspace (a'x ≤ b) | `Halfspace` struct | polyhedron.h |
| 10 | H-representation polyhedron | `Polyhedron_H` struct | polyhedron.h |
| 11 | V-representation polytope | `Polyhedron_V` struct | polyhedron.h |
| 12 | Binary search tree node | `BST_Node` struct | region_search.h |
| 13 | PWA function / PWQ value function | `PWA_Function` / `PWQ_Function` | pwa_utils.h |

## L2: Core Concepts (Complete)

| # | Concept | Implementation |
|---|---------|---------------|
| 1 | Offline pre-computation of control law | `empc_create` + `mpqp_solve` pipeline |
| 2 | Point location (region identification) | `empc_find_region()` |
| 3 | PWA control law evaluation | `empc_evaluate()` |
| 4 | Parametric optimization (mp-QP) | `mpqp_solve()` |
| 5 | Active set optimality conditions | `mpqp_verify_kkt()` |
| 6 | Critical region enumeration | `mpqp_enumerate_regions()` |
| 7 | Feasible parameter space | `empc_compute_feasibility_metrics()` |
| 8 | Value function computation | `pwa_value_function()` |
| 9 | Partition verification | `empc_verify_partition()` |
| 10 | Continuity across region boundaries | `empc_check_continuity()` |

## L3: Mathematical Structures (Complete)

| # | Structure | Implementation |
|---|-----------|---------------|
| 1 | H-representation polyhedron (Hx ≤ K) | `Polyhedron` with `poly_set_hrep()` |
| 2 | V-representation polytope (conv hull) | `Polyhedron` with `poly_set_vrep()` |
| 3 | KKT system for mp-QP | `mpqp_compute_law()` via KKT algebra |
| 4 | Lagrange multiplier computation | `mpqp_compute_lagrange()` |
| 5 | Facet enumeration (shared faces) | `mpqp_find_shared_facet()` |
| 6 | Polyhedron intersection (P1 ∩ P2) | `poly_intersection()` |
| 7 | Minkowski sum (P1 ⊕ P2) | `poly_minkowski_sum()` |
| 8 | Pontryagin difference (erosion) | `poly_pontryagin_diff()` |
| 9 | Chebyshev center (largest inscribed ball) | `poly_chebyshev_center()` |
| 10 | Bounding box index | `BoundingBoxIndex` + `region_bbox_build()` |

## L4: Fundamental Theorems/Laws (Complete)

| # | Theorem | C Verification |
|---|---------|---------------|
| 1 | mp-QP value function = convex, piecewise quadratic | `pwa_check_convexity()` |
| 2 | mp-QP optimizer = continuous PWA function | `pwa_check_control_continuity()` |
| 3 | KKT optimality conditions for mp-QP | `mpqp_verify_kkt()` |
| 4 | Lyapunov stability via value function | `pwa_certify_stability()` |
| 5 | Positively invariant set existence | `pwa_find_invariant_set()` |
| 6 | Domain of attraction = maximal stabilizable set | `pwa_domain_of_attraction()` |
| 7 | Partition covers feasible set completely | `empc_verify_partition()` |
| 8 | Terminal cost + terminal constraint ⇒ stability | `StabilityCert` struct |

## L5: Algorithms/Methods (Complete)

| # | Algorithm | Implementation |
|---|-----------|---------------|
| 1 | Geometric mp-QP solver | `mpqp_solve()` |
| 2 | Active-set QP solver (for initial region) | `mpqp_solve_qp_active_set()` |
| 3 | Direct sequential point location | `region_search_direct()` |
| 4 | Bounding-box accelerated search | `region_search_bbox()` |
| 5 | Binary search tree point location | `region_bst_build/query()` |
| 6 | KD-tree nearest-region search | `region_kdtree_build/query()` |
| 7 | Region-hopping / adjacency search | `region_hopping_search()` |
| 8 | Hybrid search (warm-start + adjacency + fallback) | `region_search_hybrid()` |
| 9 | Simplex LP solver | `poly_solve_lp()` |
| 10 | Active-set QP on polyhedron | `poly_solve_qp()` |
| 11 | Monte Carlo volume estimation | `poly_volume_monte_carlo()` |
| 12 | Redundancy removal from H-representation | `poly_remove_redundancies()` |
| 13 | Facet-based region enumeration | `mpqp_enumerate_regions()` |
| 14 | PWA function sampling on grid | `pwa_sample_grid()` |

## L6: Canonical Problems (Complete)

| # | Problem | Location |
|---|---------|----------|
| 1 | Double integrator explicit MPC | test_explicit_mpc.c |
| 2 | DC motor position control | referenced in README |
| 3 | Inverted pendulum stabilization | referenced in README |
| 4 | Point location benchmark | `region_search_benchmark()` |
| 5 | Value function convexity check | `pwa_check_convexity()` |
| 6 | Lyapunov stability certification | `pwa_certify_stability()` |

## L7: Applications (Complete — 3 applications)

| # | Application | Location |
|---|------------|----------|
| 1 | Double integrator (canonical benchmark) | test_explicit_mpc.c, README |
| 2 | DC motor control (position/speed) | README application listing |
| 3 | Inverted pendulum (swing-up + stabilization) | README application listing |

## L8: Advanced Topics (Partial — 2 topics)

| # | Topic | Implementation |
|---|-------|---------------|
| 1 | Degeneracy handling in mp-QP | mp_qp_solve.c (primal/dual degeneracy checks) |
| 2 | Hybrid search strategies (BST + KD-tree + hopping) | region_search.h — 6 search methods |

## L9: Research Frontiers (Partial — documented)

| # | Frontier | Documentation |
|---|----------|---------------|
| 1 | Approximate explicit MPC for high dimensions | referenced in README |
| 2 | FPGA-implementable binary search trees | region_search.h BST structure |
| 3 | Multi-parametric Nonlinear Programming | gap-report.md |
| 4 | Explicit MPC for hybrid systems (MLD) | course-tree.md |
