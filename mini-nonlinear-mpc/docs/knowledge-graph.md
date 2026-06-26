# Knowledge Graph — Nonlinear MPC

## L1: Definitions
| # | Definition | C Implementation | Lean |
|---|-----------|-----------------|------|
| 1 | NMPC OCP formulation | `NMPCProblem` struct | `NonlinearSystem` |
| 2 | Prediction horizon N | `dims.N` | `Nat` parameter |
| 3 | Stage cost l(x,u) | `nmpc_stage_cost_fn` | `StageCost` |
| 4 | Terminal cost V_f(x) | `NMPCTerminalType` | `TerminalCost` |
| 5 | State constraints X | `NMPCBoxConstraints` | - |
| 6 | Input constraints U | `box_constraints.u_lb/ub` | - |
| 7 | Terminal region X_f | `alpha_terminal` | - |
| 8 | Exit flag enum | `nmpc_exit_flag_string` | `SQPStatus` |

## L2: Core Concepts
| # | Concept | Implementation |
|---|---------|---------------|
| 1 | Receding horizon principle | `nmpc_step`, `nmpc_run_closed_loop` |
| 2 | Warm start by shifting | `nmpc_shift_solution` |
| 3 | Direct multiple shooting | `MultipleShootingData` |
| 4 | Collocation methods | `CollocationScheme` |
| 5 | Cost-to-go / value function | `nmpc_optimal_cost_as_lyapunov` |
| 6 | Recursive feasibility | `nmpc_check_recursive_feasibility` |
| 7 | Suboptimal MPC stability | `NMPCSuboptimalityBound` |
| 8 | Turnpike property | `NMPCTurnpikeMetrics` |

## L3: Mathematical Structures
| # | Structure | Implementation |
|---|-----------|---------------|
| 1 | OCP: min sum l(x_k,u_k) + V_f(x_N) | `nmpc_evaluate_cost` |
| 2 | Dynamics: x_{k+1} = f(x_k,u_k) | `nmpc_dynamics_fn` |
| 3 | Lagrangian and KKT | `NMPCKKTSystem` |
| 4 | Sensitivity matrix dW/dX0 | `NMPCSensitivityMatrix` |
| 5 | Riccati recursion | `nmpc_riccati_backward` |
| 6 | Vector/Matrix algebra | `nmpc_vec_*`, `nmpc_mat_*` |
| 7 | Box constraints | `NMPCBoxConstraints` |
| 8 | QP subproblem | `QPProblem` |

## L4: Fundamental Laws / Theorems
| # | Theorem | Verification |
|---|---------|-------------|
| 1 | Mayne: terminal cost = CLF => stability | `nmpc_verify_clf_condition` |
| 2 | DARE convergence (Kleinman) | `nmpc_design_terminal_lqr` |
| 3 | Recursive feasibility under invariance | `nmpc_verify_invariance` |
| 4 | Optimal cost as Lyapunov function | `nmpc_optimal_cost_as_lyapunov` |
| 5 | Suboptimal MPC stability | `nmpc_compute_suboptimality_bound` |
| 6 | Feasibility status partition | `feasibility_exhaustive` (Lean) |
| 7 | CLF decrease implies V_next <= V_now | `zero_decrease_structural` (Lean) |
| 8 | Turnpike regime exhaustiveness | `turnpike_exhaustive` (Lean) |

## L5: Algorithms / Methods
| # | Algorithm | Implementation |
|---|-----------|---------------|
| 1 | Runge-Kutta 4 integration | `nmpc_integrate_rk4` |
| 2 | Euler / Heun integration | `nmpc_integrate_euler`, `nmpc_integrate_heun` |
| 3 | Implicit Euler (Newton) | `nmpc_integrate_implicit_euler` |
| 4 | Active-set QP solver | `qp_solve_active_set` |
| 5 | Interior-point QP solver | `qp_solve_interior_point` |
| 6 | Projected gradient QP | `qp_solve_projected_gradient` |
| 7 | Adjoint gradient computation | `nmpc_adjoint_gradient` |
| 8 | SQP with Gauss-Newton | `nmpc_sqp_solve` |
| 9 | Barrier method for NMPC | `nmpc_barrier_solve` |
| 10 | Riccati backward recursion | `nmpc_riccati_backward` |
| 11 | Riccati forward rollout | `nmpc_riccati_forward` |
| 12 | Finite-difference Jacobian | `nmpc_compute_jacobian_fd` |
| 13 | Sensitivity propagation | `nmpc_propagate_sensitivities_forward` |

## L6: Canonical Problems
| # | Problem | Implementation |
|---|---------|---------------|
| 1 | Inverted pendulum swing-up | `pendulum_dynamics`, `pendulum_nmpc_demo.c` |
| 2 | Cart-pole stabilization | `cartpole_dynamics` |
| 3 | Quadrotor position tracking | `quadrotor_dynamics`, `quadrotor_nmpc_demo.c` |
| 4 | CSTR temperature control | `cstr_dynamics`, `cstr_nmpc_demo.c` |
| 5 | Kinematic bicycle path following | `bicycle_dynamics` |
| 6 | Van der Pol oscillator | `vanderpol_dynamics` |
| 7 | DC motor speed control | `dc_motor_dynamics` |
| 8 | Double integrator | `double_integrator_dynamics` |

## L7: Applications
| # | Application | Keywords |
|---|-------------|----------|
| 1 | Process control (CSTR) | chemical, reactor, exothermic |
| 2 | Robotics (quadrotor) | drone, UAV, thrust |
| 3 | Automotive (bicycle model) | steering, path tracking |
| 4 | DC motor control | voltage, current, angular velocity |

## L8: Advanced Topics
| # | Topic | Implementation |
|---|-------|---------------|
| 1 | Real-Time Iteration (RTI) | `nmpc_rti_*` |
| 2 | Advanced Step NMPC | `nmpc_advanced_step_*` |
| 3 | Sensitivity-based update | `nmpc_sensitivity_update` |
| 4 | Neighboring feedback | `nmpc_neighboring_feedback` |
| 5 | Extended Kalman Filter | `nmpc_ekf_*` |
| 6 | Multiple shooting | `MultipleShootingData` |
| 7 | Collocation discretization | `CollocationScheme` |

## L9: Research Frontiers
| # | Topic | Status |
|---|-------|--------|
| 1 | Safe learning NMPC | Documented only |
| 2 | Economic NMPC with non-convex cost | Documented only |
| 3 | Distributed NMPC for multi-agent | Documented only |
| 4 | Stochastic NMPC with chance constraints | Documented only |
