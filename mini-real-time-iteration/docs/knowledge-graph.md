# Knowledge Graph ！ mini-real-time-iteration

## L1: Definitions (Complete)

| # | Item | C Implementation | Lean Definition |
|---|------|-----------------|-----------------|
| 1 | RTI Configuration |  ！ N, nx, nu, Ts, Q/R/P diag | ,  |
| 2 | Multiple Shooting Node |  ！ x, u, f, lam, g, mu | ！ |
| 3 | Trajectory |  ！ N+1 nodes | ！ |
| 4 | QP Subproblem |  ！ H, g, A, b, C, d_lb, d_ub |  |
| 5 | Condensed QP |  ！ Hc, gc, Cc, S, e |  |
| 6 | RTI Phase |  ！ IDLE, PREP, FEED, DONE |  (inductive) |
| 7 | KKT System |  ！ KKT matrix, RHS, sol | ！ |
| 8 | Sensitivity |  ！ M, rhs_g, rhs_b, factorized | ！ |

## L2: Core Concepts (Complete)

| # | Concept | Implementation |
|---|---------|---------------|
| 1 | Preparation Phase |  ！ linearize + condense + factorize |
| 2 | Feedback Phase |  ！ update RHS, solve QP, apply step |
| 3 | Warm-start |  copies previous trajectory |
| 4 | Shift Strategy |  ！ receding horizon shift |
| 5 | Shooting Gap |  ！ warm-start quality |
| 6 | Contraction Rate |  ！ stability indicator |
| 7 | Suboptimality |  ！ KKT residual norm |
| 8 | Arrival Cost |  ！ MHE+NMPC coupling |
| 9 | Hot-start QP |  ！ reuse active set |

## L3: Mathematical Structures (Complete)

| # | Structure | Implementation |
|---|-----------|---------------|
| 1 | ODE System |  ！ dx/dt = f(t,x,u) |
| 2 | Dynamics Jacobian |  ！ A=df/dx, B=df/du |
| 3 | Path Constraints |  ！ g(t,x,u) >= 0 |
| 4 | Continuity Residual |  ！ gap at each node |
| 5 | Sensitivity Matrix S |  ！ dx = S*du + e |
| 6 | Condensed Hessian |  ！ Hc = S'QS + R |
| 7 | KKT Matrix Structure |  ！ [H A'; A 0] |
| 8 | Forward/Backward Sweeps |  |

## L4: Fundamental Laws (Complete)

| # | Theorem/Law | C Implementation | Lean Statement |
|---|------------|-----------------|----------------|
| 1 | KKT Optimality |  ！ stationarity, feasibility, complementarity |  |
| 2 | Cholesky Factorization |  ！ L*L' = H for SPD H |  |
| 3 | Robinson Implicit Function Thm |  ！ dz/dp = -M^{-1} * dF/dp |  |
| 4 | Condensing Equivalence |  preserves optimality |  |
| 5 | RTI Nominal Stability |  for stability |  |
| 6 | Warm-start Monotonicity | Active set reuse preserves convergence |  |
| 7 | Shooting Gap Contraction | SQP superlinear convergence |  |
| 8 | Real-Time Feasibility | RTF = t_compute / T_s < 1 |  |

## L5: Algorithms/Methods (Complete)

| # | Algorithm | Implementation |
|---|-----------|---------------|
| 1 | RK4 Integration |  ！ classical 4th-order Runge-Kutta |
| 2 | RK4 Multi-step |  ！ M equal sub-steps |
| 3 | RK45 Adaptive |  ！ Fehlberg 4(5) with error control |
| 4 | Finite-Diff Sensitivity |  ！ central differences |
| 5 | Analytic Sensitivity |  ！ variational equation |
| 6 | Condensing (Dense) |  ！ forward recursion |
| 7 | Condensing (Structured) |  ！ sparsity exploit |
| 8 | Active-Set QP |  ！ Goldfarb-Idnani method |
| 9 | Interior-Point QP |  ！ Mehrotra predictor-corrector |
| 10 | Condensed QP Solve |  ！ Cholesky-based active set |
| 11 | KKT Assembly |  ！ LU factorization |
| 12 | Cholesky Solve |  ！ forward/back substitution |
| 13 | Path Constraint Eval |  |
| 14 | Preparation Step |  ！ full QP build + condense |

## L6: Canonical Problems (Complete)

| # | Problem | Example File |
|---|---------|-------------|
| 1 | Pendulum Swing-up |  ！ N=20 RTI-MPC |
| 2 | CSTR Temperature Control |  ！ exothermic reactor |
| 3 | Quadrotor Trajectory Tracking |  ！ 6-DOF planar |

## L7: Applications (Complete ！ 3 applications)

| # | Application | File/Feature |
|---|------------|-------------|
| 1 | Chemical Process Control |  ！ CSTR, exothermic reaction, BASF/Dow keywords |
| 2 | Aerial Robotics / UAV |  ！ quadrotor, drone, Tesla/SpaceX keywords |
| 3 | Robotics (Underactuated) |  ！ pendulum swing-up, MIT 6.832 |

## L8: Advanced Topics (Partial ！ 3/5)

| # | Topic | Status |
|---|-------|--------|
| 1 | Structured Condensing | **Complete** ！  |
| 2 | Adaptive Step-Size Integration | **Complete** ！  Fehlberg 4(5) |
| 3 | Analytic Sensitivity (Variational Eq) | **Complete** ！  |
| 4 | Non-condensed (Sparse) RTI | **Partial** ！ KKT structures defined, not fully optimized |
| 5 | Globalization (Line Search) | **Partial** ！ alpha parameter in config, no filter/merit function |

## L9: Research Frontiers (Partial ！ documented)

| # | Topic | Status |
|---|-------|--------|
| 1 | Learning-based RTI (RL + MPC) | Documented |
| 2 | Stochastic RTI (chance constraints) | Documented |
| 3 | Quantum MPC | Documented |
