# Course Tree — Tube-Based Robust MPC

## Prerequisites

```
Linear Algebra ──→ Linear Systems Theory ──→ Optimal Control (LQR)
                                                      │
Convex Optimization ──→ Quadratic Programming          │
                                                      │
Set Theory ──→ Polytope Operations                    │
                                                      ↓
                                            Model Predictive Control
                                                      │
                                            Robust Control Theory
                                                      │
                                            Set-Theoretic Methods
                                                      │
                                                      ↓
                                            TUBE-BASED ROBUST MPC ◀── This module
```

## Downstream Modules

```
Tube-Based Robust MPC ──→ Stochastic MPC
                      ├──→ Economic MPC  
                      ├──→ Distributed MPC
                      ├──→ Nonlinear MPC
                      ├──→ Adaptive MPC
                      └──→ Learning-Based MPC
```

## Knowledge Flow

1. **L1 Definitions**: Polytope types, RPI sets, disturbance models → foundation for all
2. **L2 Core Concepts**: Tube separation, constraint tightening → conceptual understanding
3. **L3 Math Structures**: Support functions, Minkowski/Pontryagin operations → computational tools
4. **L4 Fundamental Laws**: Tube invariance, recursive feasibility, ISS → theoretical guarantees
5. **L5 Algorithms**: QP solvers, MPC condensation, RPI computation → implementation
6. **L6 Canonical Problems**: Double integrator, DC motor, quadrotor → validation
7. **L7 Applications**: Aerospace, motor drives, motion control → real-world relevance
8. **L8 Advanced Topics**: Homothetic/adaptive tubes, interior-point QP → extensions
9. **L9 Research Frontiers**: Stochastic, learning-based, distributed → future directions

## Dependency Graph (Internal)

```
tube_mpc_defs.h ──→ tube_mpc_sets.h ──→ tube_mpc_controller.h
                  │                      │
                  └──→ tube_mpc_optimization.h
                         │
                         └──→ tube_mpc_controller.c
                                 │
                                 └──→ tests + examples
```

