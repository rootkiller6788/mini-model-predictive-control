# Knowledge Graph — Distributed Model Predictive Control

## L1: Definitions (Complete)

| # | Definition | C Implementation | Lean Formalization |
|---|-----------|-----------------|-------------------|
| 1 | DMPC agent/subsystem | `DmpcAgent` struct (dmpc_core.h) | `DmpcAgentLean` structure |
| 2 | Linear discrete-time dynamics | `A,B,C,D` matrices in DmpcAgent | `LinearDynamics` structure |
| 3 | Quadratic cost function | `Q,R,P` matrices | `QuadraticCost` structure |
| 4 | Prediction horizon | `N` in DmpcAgent, DmpcConfig | `PredictionHorizon : Nat := 10` |
| 5 | Coupling graph | `DmpcGraph` struct | `CommunicationGraph` structure |
| 6 | Consensus variable | `DmpcADMM.z, .theta` | `ConsensusState` structure |
| 7 | Communication message | `DmpcMessage` struct | — |
| 8 | Invariant set | `DmpcInvariantSet` struct | `RpiSet` structure |
| 9 | Polyhedral constraint set | `Polyhedron` struct (Lean) | `Polyhedron` structure |
| 10 | Robust tube | — | `RobustTube` structure |

## L2: Core Concepts (Complete)

| # | Concept | Implementation |
|---|---------|---------------|
| 1 | Sequential DMPC (Gauss-Seidel) | `dmpc_coordinate_descent_step()` (sequential mode) |
| 2 | Parallel/Jacobi DMPC | `dmpc_coordinate_descent_step()` (parallel mode) |
| 3 | ADMM-based consensus DMPC | `dmpc_admm_local_update/consensus_update/dual_update()` |
| 4 | Dual decomposition | `dmpc_dual_decomp_update_prices()` |
| 5 | Primal decomposition | `dmpc_primal_decomp_update()` |
| 6 | Recursive feasibility | `dmpc_check_recursive_feasibility()` |
| 7 | Terminal cost/constraint | `dmpc_check_terminal_cost_condition()` |
| 8 | Warm-starting | `use_warm_start` in DmpcConfig |
| 9 | Coupling through state | `coupling_weights` in DmpcAgent |
| 10 | Convergence monitoring | `dmpc_admm_check_convergence()` |

## L3: Mathematical Structures (Complete)

| # | Structure | Implementation |
|---|-----------|---------------|
| 1 | State-space model (A,B,C,D) | `DmpcMatrix` + `DmpcAgent` |
| 2 | Block diagonal matrices | `dmpc_mat_block_diag()` |
| 3 | Kronecker product | `dmpc_mat_kron()` |
| 4 | Graph Laplacian | `dmpc_graph_build_laplacian()` |
| 5 | Cholesky factorization | `dmpc_cholesky_decompose()` |
| 6 | KKT system | `dmpc_solve_kkt_system()` |
| 7 | Prediction matrices (M,C) | `dmpc_build_prediction_matrices()` |
| 8 | Eigenvalue decomposition | `dmpc_mat_eigenvalues()` |
| 9 | Compact QP formulation | `DmpcQP` struct |
| 10 | Augmented Lagrangian | `dmpc_dual_decomp_lagrangian()` |

## L4: Fundamental Theorems/Laws (Complete)

| # | Theorem | C Verification | Lean Statement |
|---|---------|---------------|----------------|
| 1 | DARE stabilizing solution | `dmpc_solve_dare()` | — |
| 2 | Terminal cost Lyapunov condition | `dmpc_check_terminal_cost_condition()` | `terminal_cost_lyapunov_condition` |
| 3 | ADMM Fejér monotonicity | Convergence check in ADMM | `admm_fejer_monotone` |
| 4 | Consensus convergence rate | `dmpc_consensus_optimal_epsilon()` | `consensus_convergence_rate` |
| 5 | Small-gain theorem | `dmpc_check_small_gain_pair/graph()` | — |
| 6 | Suboptimal MPC stability | `dmpc_suboptimality_stability_margin()` | `suboptimal_mpc_stability` |
| 7 | Spectral radius < 1 ⇒ Schur | `dmpc_mat_is_schur()` | `isSchurStable` |
| 8 | Recursive feasibility guarantee | `dmpc_check_recursive_feasibility()` | — |

## L5: Algorithms/Methods (Complete)

| # | Algorithm | Implementation |
|---|-----------|---------------|
| 1 | Active-set QP solver | `dmpc_qp_solve_active_set()` |
| 2 | Interior-point QP solver | `dmpc_qp_solve_interior_point()` |
| 3 | Projected gradient method | `dmpc_qp_solve_projected_gradient()` |
| 4 | Cholesky factorization | `dmpc_cholesky_decompose()` |
| 5 | Gaussian elimination | `dmpc_mat_inverse()`, `dmpc_mat_rank()` |
| 6 | Faddeev-Leverrier characteristic polynomial | `char_poly()` (static) |
| 7 | QR eigenvalue algorithm | `poly_roots()` — companion matrix + QR |
| 8 | Average consensus | `dmpc_consensus_average_step()` |
| 9 | Max/Min consensus | `dmpc_consensus_max/min_step()` |
| 10 | Push-sum consensus | `dmpc_consensus_push_sum_step()` |
| 11 | Dynamic consensus | `dmpc_consensus_dynamic_step()` |
| 12 | Subgradient method | `dmpc_subgradient_step_size()` |
| 13 | Backtracking line search | `dmpc_backtracking_line_search()` |
| 14 | Metropolis-Hastings weights | `dmpc_consensus_metropolis_weights()` |

## L6: Canonical Problems (Complete)

| # | Problem | Example/Implementation |
|---|---------|----------------------|
| 1 | Consensus optimization | `example_consensus.c` — 4-agent ADMM |
| 2 | Vehicle platoon formation | `example_formation.c` — 5-vehicle chain |
| 3 | Coupled tank network | `example_tanks.c` — 4-tank ring |
| 4 | Smart grid frequency control | `dmpc_scenario_smartgrid_3bus()` |
| 5 | Multi-zone HVAC control | `dmpc_scenario_hvac_3zone()` |
| 6 | CSTR reactor network | `dmpc_scenario_cstr_network()` |
| 7 | DARE/LQR design | `test_dare_solver()`, `test_lqr_gain()` |

## L7: Applications (Complete — 4 applications)

| # | Application | Code Location |
|---|------------|---------------|
| 1 | Smart grid (IEEE 14-bus inspired) | `dmpc_smartgrid_generator_create()`, `dmpc_scenario_smartgrid_3bus()` |
| 2 | Multi-vehicle platoon (Tesla, Detroit V2V) | `dmpc_platoon_vehicle_create()`, `dmpc_scenario_platoon_4veh()` |
| 3 | Building HVAC (ISO 50001) | `dmpc_hvac_zone_create()`, `dmpc_scenario_hvac_3zone()` |
| 4 | Chemical process (CSTR network) | `dmpc_cstr_reactor_create()`, `dmpc_scenario_cstr_network()` |

## L8: Advanced Topics (Complete — 4 topics)

| # | Topic | Implementation |
|---|-------|---------------|
| 1 | Tube-based robust DMPC | `dmpc_compute_tube_radius()`, `dmpc_check_tube_constraint()` |
| 2 | Non-convex DMPC (ALADIN) | `dmpc_aladin_local_solve/consensus_step()` |
| 3 | Asynchronous DMPC | `dmpc_comm_ready_to_update()`, Age of Information |
| 4 | Stochastic/event-triggered (delay modeling) | `dmpc_comm_apply_delay()`, delay configs |
| 5 | Byzantine-resilient consensus | `ByzantineResilientConfig` (Lean) |

## L9: Research Frontiers (Partial — documented)

| # | Frontier | Documentation/Code |
|---|----------|-------------------|
| 1 | Learning-based DMPC | `LearningDmpcConfig` (Lean), documented in README |
| 2 | Resilient DMPC under attacks | `ByzantineResilientConfig` (Lean) |
| 3 | Data-driven DMPC | Documented in course-tree.md |
| 4 | Meta-complexity bounds | `dmpcComplexityBound` (Lean) |
| 5 | MPC + RL safety filters | Documented in gap-report.md |
