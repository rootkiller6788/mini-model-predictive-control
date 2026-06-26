# Course Tree — Nonlinear MPC

## Prerequisites
```
Linear System Theory
    |
Nonlinear Dynamics & Chaos
    |
Stability Theory (Lyapunov)
    |
Optimal Control (LQR, LQG)
    |
    +---> Nonlinear MPC <---+
    |                       |
Numerical Optimization      System Identification
(SQP, interior-point)       (EKF, observers)
```

## Dependency Map
| Prerequisite Module | Required Concepts |
|--------------------|--------------------|
| mini-linear-system-theory | State-space, A,B,C,D matrices, eigenvalues |
| mini-nonlinear-dynamics-chaos | Vector fields, limit cycles, bifurcations |
| mini-stability-theory | Lyapunov functions, CLF, invariance |
| mini-optimal-control | LQR, DARE, Riccati equation, Pontryagin |

## This Module Provides
| Concept | Consumed By |
|---------|-------------|
| NMPC stability theory | mini-tube-based-robust-mpc |
| SQP/RTI solver | mini-real-time-iteration |
| Nonlinear models | mini-economic-mpc |
| Sensitivity computation | mini-stochastic-mpc |

## L9 Research Frontiers
| Topic | Description |
|-------|-------------|
| Safe learning NMPC | Combine Gaussian Process models with MPC safety filters |
| Economic NMPC | Non-convex stage costs, turnpike + dissipativity theory |
| Distributed NMPC | Multi-agent coordination with coupled constraints |
| Stochastic NMPC | Chance constraints, scenario-based approaches |
