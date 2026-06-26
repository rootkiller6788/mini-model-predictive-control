# Course Tree -- Linear MPC

## Prerequisites
```
mini-linear-system-theory/
  |- mini-state-space-representation/
  |- mini-controllability-observability/     (rank tests, stabilizability)
  |- mini-stability-theory/                   (Lyapunov, Schur stability)

mini-optimal-control/
  |- mini-lqr/                                (DARE, LQR gain, Riccati)
  |- mini-qp-solvers/                         (active-set, interior-point)

mini-convex-optimization/
  |- mini-qp-formulation/                     (KKT, duality)
```

## Dependencies (this module uses)
1. **State-space models** (LTI systems: A, B, C, D matrices)
2. **Controllability/Observability** (stabilizability, detectability checks)
3. **Stability theory** (Lyapunov functions, Schur stability)
4. **Optimal control** (LQR, DARE, cost functions)
5. **Convex optimization** (QP formulation, KKT conditions)
6. **Numerical linear algebra** (Cholesky, LU, QR, eigenvalues)

## Dependents (modules that use this)
- mini-nonlinear-mpc/ (extends to nonlinear systems)
- mini-distributed-mpc/ (multi-agent MPC)
- mini-economic-mpc/ (general cost functions)
- mini-stochastic-mpc/ (chance constraints)
- mini-tube-based-robust-mpc/ (uncertainty handling)
- mini-real-time-iteration/ (fast MPC algorithms)

## Knowledge Level: L1-L9

See knowledge-graph.md for full L1-L9 mapping.
