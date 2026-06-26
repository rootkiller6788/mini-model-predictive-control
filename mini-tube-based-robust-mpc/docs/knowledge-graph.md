# Knowledge Graph — Tube-Based Robust MPC

## L1: Definitions (Complete)

| ID | Concept | C Type | Lean Def | Status |
|----|---------|--------|----------|--------|
| L1.1 | Polytope (H-rep) | `PolytopeH` | - | Complete |
| L1.2 | Polytope (V-rep) | `PolytopeV` | - | Complete |
| L1.3 | Robust Positively Invariant Set | `RPISet` | `RPISet` | Complete |
| L1.4 | Minimal RPI Set | `MinimalRPI` | theorem | Complete |
| L1.5 | Disturbance Model | `DisturbanceModel` | - | Complete |
| L1.6 | Nominal System | `NominalSystem` | `NominalSystem` | Complete |
| L1.7 | Tube MPC Problem | `TubeMPCProblem` | - | Complete |
| L1.8 | Tube MPC Solution | `TubeMPCSolution` | - | Complete |
| L1.9 | Simulation Result | `TubeMPCSimulation` | - | Complete |
| L1.10 | QP Problem | `QPProblem` | - | Complete |

## L2: Core Concepts (Complete)

| ID | Concept | Implementation | Status |
|----|---------|---------------|--------|
| L2.1 | Tube-based control separation | `tube_control_law` | Complete |
| L2.2 | Constraint tightening principle | `tube_mpc_tighten_constraints` | Complete |
| L2.3 | Ancillary feedback | `tube_mpc_design_ancillary` | Complete |
| L2.4 | Nominal vs actual system | `tube_mpc_solve` | Complete |
| L2.5 | Recursive feasibility | `tube_mpc_verify_recursive_feasibility` | Complete |
| L2.6 | Schur stability | `matrix_is_schur` | Complete |
| L2.7 | Tube cross-section | `RPISet.S` | Complete |
| L2.8 | Spectral radius | `matrix_spectral_radius` | Complete |

## L3: Mathematical Structures (Complete)

| ID | Structure | Implementation | Status |
|----|-----------|---------------|--------|
| L3.1 | H-polytope algebra | `PolytopeH` + ops | Complete |
| L3.2 | V-polytope algebra | `PolytopeV` + ops | Complete |
| L3.3 | Support function | `support_function` | Complete |
| L3.4 | Minkowski sum (H) | `minkowski_sum_h` | Complete |
| L3.5 | Minkowski sum (V) | `minkowski_sum_v` | Complete |
| L3.6 | Pontryagin difference | `pontryagin_difference` | Complete |
| L3.7 | Polytope H↔V conversion | `polytope_h_to_v` | Complete |
| L3.8 | Chebyshev center | `polytope_chebyshev_center` | Complete |
| L3.9 | Fourier-Motzkin projection | `polytope_project` | Complete |
| L3.10 | QP KKT system | `qp_solve_equality` | Complete |

## L4: Fundamental Laws (Complete)

| ID | Theorem | C Verification | Lean | Status |
|----|---------|---------------|------|--------|
| L4.1 | Tube Invariance Theorem | `verify_rpi` | `tube_invariance` | Complete |
| L4.2 | Recursive Feasibility | `tube_mpc_verify_recursive_feasibility` | `recursive_feasibility` | Complete |
| L4.3 | Robust Asymptotic Stability | `tube_mpc_verify_robust_stability` | `robust_asymptotic_stability` | Complete |
| L4.4 | ISS of Tube MPC | `tube_mpc_verify_iss` | `iss_of_tube_mpc` | Complete |
| L4.5 | mRPI Approximation (Rakovic 2005) | `compute_minimal_rpi` | `minimal_rpi_approximation` | Complete |
| L4.6 | Constraint Tightening Correctness | test assertion | `constraint_tightening_correctness` | Complete |
| L4.7 | Terminal Cost Condition | `tube_mpc_verify_terminal_cost` | - | Complete |
| L4.8 | Separation Principle | `tube_control_law` | `separation_principle_tube_mpc` | Complete |

## L5: Algorithms/Methods (Complete)

| ID | Algorithm | File | Complexity | Status |
|----|-----------|------|------------|--------|
| L5.1 | Active-set QP | `qp_active_set_solve` | O(n³·2^m) worst | Complete |
| L5.2 | Interior-point QP | `qp_interior_point_solve` | O(√m log(1/ε)·n³) | Complete |
| L5.3 | Gradient projection QP | `qp_gradient_projection` | O(n²/iter) | Complete |
| L5.4 | MPC condensation | `mpc_condense` | O(N²·n³) | Complete |
| L5.5 | Constraint condensation | `mpc_condense_constraints` | O(N²·n²·m) | Complete |
| L5.6 | Tube MPC solver | `tube_mpc_solve` | O(N³·n³·m) | Complete |
| L5.7 | Ancillary LQR design | `tube_mpc_design_ancillary` | O(n³) | Complete |
| L5.8 | RPI iterative computation | `compute_rpi_iterative` | O(iter·n²·m) | Complete |
| L5.9 | mRPI computation | `compute_minimal_rpi` | O(s·n²·m) | Complete |
| L5.10 | Constraint tightening | `tube_mpc_tighten_constraints` | O(n·m·n_sup) | Complete |
| L5.11 | Tube MPC simulation | `tube_mpc_simulate` | O(N_sim·N³·n³) | Complete |
| L5.12 | QR eigenvalue algorithm | `qr_eigenvalues` | O(n³) | Complete |
| L5.13 | Cholesky factorization | `cholesky_factor` | O(n³/3) | Complete |
| L5.14 | DARE solver | `solve_dare_iterative` | O(n³·iter) | Complete |
| L5.15 | CARE solver (Newton) | `solve_care_schur` | O(n³·iter) | Complete |

## L6: Canonical Problems (Complete)

| ID | Problem | Example File | Status |
|----|---------|-------------|--------|
| L6.1 | Double Integrator | `example_double_integrator.c` | Complete |
| L6.2 | DC Motor (uncertainty) | `example_dc_motor_robust.c` | Complete |
| L6.3 | Quadrotor Attitude (wind) | `example_quadrotor_wind.c` | Complete |

## L7: Applications (Complete)

| ID | Application | Coverage | Status |
|----|------------|----------|--------|
| L7.1 | Aerospace/UAV control | example_quadrotor_wind.c | Complete |
| L7.2 | Motor drive control | example_dc_motor_robust.c | Complete |
| L7.3 | Motion control | example_double_integrator.c | Complete |

## L8: Advanced Topics (Complete)

| ID | Topic | Implementation | Status |
|----|-------|---------------|--------|
| L8.1 | Homothetic Tube MPC | `tube_mpc_homothetic_solve` | Complete |
| L8.2 | Adaptive Tube MPC | `tube_mpc_adaptive_update` | Complete |
| L8.3 | Interior-point QP | `qp_interior_point_solve` | Complete |
| L8.4 | Explicit MPC (mp-QP) | `tube_mpc_explicit_solution` | Complete |
| L8.5 | Region of Attraction | `tube_mpc_region_of_attraction` | Complete |
| L8.6 | Lyapunov-based RPI | `compute_rpi_lyapunov` | Complete |

## L9: Research Frontiers (Partial)

| ID | Topic | Status |
|----|-------|--------|
| L9.1 | Stochastic tube MPC | Documented |
| L9.2 | Learning-based tube construction | Documented |
| L9.3 | Distributed tube MPC | Documented |
| L9.4 | Output-feedback tube MPC | Documented |

