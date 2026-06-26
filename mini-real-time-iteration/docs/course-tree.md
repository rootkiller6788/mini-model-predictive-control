# Course Tree -- mini-real-time-iteration

## Prerequisites (What This Module Depends On)

```
mini-nonlinear-mpc (NMPC formulation, SQP basics)
  +-- mini-linear-mpc (LMPC, QP formulation)
       +-- mini-optimal-control (LQR, Riccati)
            +-- mini-linear-system-theory (state-space, stability)

mini-realization-minimality (system representations)
  +-- mini-system-identification (model from data)

mini-stability-theory (Lyapunov, contraction)
  +-- mini-nonlinear-dynamics-chaos (ODE theory)
```

## Dependents (What Depends On This Module)

```
mini-real-time-iteration (THIS MODULE)
  +-- mini-distributed-mpc (multi-agent RTI)
  +-- mini-stochastic-mpc (chance-constrained RTI)
  +-- mini-economic-mpc (economic RTI)
  +-- mini-tube-based-robust-mpc (robust RTI)
  +-- mini-explicit-mpc (offline RTI with explicit solutions)

mini-learning-based-control (RL + MPC hybrid)
  +-- mini-real-time-iteration (RTI as base MPC solver)
```

## Internal Dependency Graph

```
L1: rti_types.h (no dependencies)
  +-- L2: rti_scheme.h (depends on L1, L3, L4, L5)
  +-- L3: rti_multiple_shooting.h (depends on L1)
  |     +-- rti_condensing.h (depends on L3)
  +-- L4: rti_sensitivity.h (depends on L1, L5)
  +-- L5: rti_qp_solver.h (depends on L1)

L5 condensing depends on L3 (ODE integration) for S, e computation.
L4 sensitivity depends on L5 (KKT factorization) for M^{-1} reuse.
L2 RTI scheme integrates L3+L4+L5 into full control loop.
L6 examples depend on L2 RTI scheme for closed-loop simulation.
```
