# Coverage Report — Nonlinear MPC

## L1: Definitions — COMPLETE
All 8 core definitions have C struct/typedef implementations in `nmpc_core.h`
and Lean 4 definitions in `nmpc_theory.lean`.

## L2: Core Concepts — COMPLETE
All 8 core concepts implemented: receding horizon, warm start, direct multiple
shooting, collocation, cost-to-go, recursive feasibility, suboptimal MPC,
turnpike property.

## L3: Mathematical Structures — COMPLETE
All 8 mathematical structures implemented: OCP formulation, dynamics, Lagrangian,
KKT system, sensitivity matrices, Riccati recursion, linear algebra, box
constraints, QP subproblem.

## L4: Fundamental Laws — COMPLETE
8 theorems verified:
- Mayne terminal CLF stability theorem (C: `nmpc_verify_clf_condition`)
- DARE convergence (C: `nmpc_design_terminal_lqr`)
- Recursive feasibility (C: `nmpc_check_recursive_feasibility`)
- Optimal cost as Lyapunov (C: `nmpc_optimal_cost_as_lyapunov`)
- Suboptimal MPC stability (C: `nmpc_compute_suboptimality_bound`)
- Feasibility partition (Lean: `feasibility_exhaustive`)
- CLF decrease (Lean: `zero_decrease_structural`)
- Turnpike regimes (Lean: `turnpike_exhaustive`)

Test assertions: 20+ mathematical assertions in `tests/test_nmpc.c`
Lean theorems: 7 theorems in `src/nmpc_theory.lean`

## L5: Algorithms — COMPLETE
13 algorithms implemented: RK4, Euler, Heun, implicit Euler, active-set QP,
interior-point QP, projected gradient QP, adjoint gradient, SQP, barrier method,
Riccati backward, Riccati forward, finite-difference Jacobian.

## L6: Canonical Problems — COMPLETE
8 models implemented, 3 end-to-end examples >30 lines with main+printf:
- `pendulum_nmpc_demo.c` (57 lines)
- `cstr_nmpc_demo.c` (70 lines)
- `quadrotor_nmpc_demo.c` (71 lines)

## L7: Applications — COMPLETE (4)
- Process control: CSTR with exothermic reaction control
- Robotics: Quadrotor (drone/UAV) position tracking
- Automotive: Bicycle model path following
- Motor control: DC motor speed regulation

## L8: Advanced Topics — COMPLETE (7)
- Real-Time Iteration (Diehl et al., 2002)
- Advanced Step NMPC (Zavala & Biegler, 2009)
- Sensitivity-based solution update
- Neighboring feedback control
- Extended Kalman Filter for state estimation
- Multiple shooting discretization
- Collocation methods

## L9: Research Frontiers — PARTIAL
4 topics documented in knowledge-graph.md (documentation only):
- Safe learning NMPC
- Economic NMPC
- Distributed NMPC
- Stochastic NMPC

## Summary
| Level | Status | Score |
|-------|--------|-------|
| L1 | Complete | 2 |
| L2 | Complete | 2 |
| L3 | Complete | 2 |
| L4 | Complete | 2 |
| L5 | Complete | 2 |
| L6 | Complete | 2 |
| L7 | Complete | 2 |
| L8 | Complete | 2 |
| L9 | Partial | 1 |
| **Total** | | **17/18** |

Rating: **COMPLETE** (>= 16/18, L1 != Missing, L4 != Missing, 8 layers Complete)
