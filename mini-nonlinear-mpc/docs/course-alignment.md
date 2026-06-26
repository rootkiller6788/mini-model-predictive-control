# Course Alignment — Nonlinear MPC

| School | Course | Topic | Implementation |
|--------|--------|-------|---------------|
| MIT | 6.832 Underactuated Robotics | Trajectory optimization, pendulum | `pendulum_dynamics`, pendulum demo |
| MIT | 16.323 Optimal Control | NMPC, SQP | `nmpc_sqp_solve` |
| Stanford | AA203 Optimal Control | Nonlinear programming for control | `qp_solve_*`, `SQPSolver` |
| Stanford | AA274 Multi-agent | Distributed MPC (L9) | Documented |
| Berkeley | EE222 Nonlinear Systems | Bifurcation, Lyapunov stability | `nmpc_verify_clf_condition` |
| CMU | 24-677 Nonlinear Control | NMPC theory, stability | `nmpc_design_terminal_lqr` |
| Princeton | MAE 546 Optimal Ctrl | Numerical optimal control | `nmpc_integrate_rk4`, collocation |
| Caltech | CDS110 Intro Ctrl | State-space, linearization | `nmpc_model_linearize` |
| Cambridge | 4F3 Nonlinear Ctrl | Lyapunov-based MPC | `nmpc_optimal_cost_as_lyapunov` |
| Oxford | B4 Predictive Ctrl | MPC algorithms, RTI | `nmpc_rti_*`, sensitivity |
| ETH | 227-0216 Sys Identification | State estimation, EKF | `nmpc_ekf_*` |
| ETH | 227-0220 Model Reduction | Multiple shooting | `MultipleShootingData` |

## Textbook Alignment
| Textbook | Topic | Implementation |
|----------|-------|---------------|
| Rawlings, Mayne, Diehl (2017) | Core NMPC theory | `nmpc_core.c`, `nmpc_stability.c` |
| Gruene & Pannek (2017) | Stability, suboptimality | `nmpc_stability.c` |
| Nocedal & Wright (2006) | SQP, interior-point | `nmpc_optimizer.c` |
| Diehl et al. (2002, 2005) | Real-Time Iteration | `nmpc_sensitivity.c` |
| Hairer, Noersett, Wanner (1993) | ODE integration | `nmpc_dynamics.c` |
