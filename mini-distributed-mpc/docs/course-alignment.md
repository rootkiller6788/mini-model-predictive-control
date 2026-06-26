# Course Alignment — Distributed Model Predictive Control

## Nine-School Curriculum Mapping

| School | Course | DMPC Module Coverage |
|--------|--------|---------------------|
| **MIT** | 6.832 Underactuated Robotics · 16.323 Optimal Ctrl | Multi-agent MPC, trajectory optimization via ADMM |
| **Stanford** | AA274 Multi-agent · EE363 Convex Opt | ADMM, dual decomposition, consensus optimization |
| **Berkeley** | EE221A Linear Systems · EE222 Nonlinear | State-space models, Lyapunov stability for DMPC |
| **CMU** | 24-677 Nonlinear Ctrl · 24-654 Sys Thinking | Distributed optimization, coordinated control |
| **Princeton** | MAE 546 Optimal Ctrl | DARE, LQR, terminal cost design |
| **Caltech** | CDS110 Intro Ctrl · CMS/CS 139 | Graph theory, Laplacian, consensus protocols |
| **Cambridge** | 4F3 Nonlinear Ctrl · 4F2 Robust Ctrl | Tube-based DMPC, invariant sets |
| **Oxford** | B4 Predictive Ctrl · C20 Adaptive Ctrl | MPC theory, prediction matrices, feasibility |
| **ETH** | 227-0216 Sys Identification · 227-0220 Model Reduction | System matrices, parametric models |

## Key Textbook Mapping

| Textbook | Coverage in Module |
|----------|-------------------|
| Rawlings, Mayne, Diehl (2017): MPC Theory | Core MPC: prediction, DARE, terminal cost, feasibility |
| Boyd et al. (2011): Distributed Opt via ADMM | ADMM consensus, convergence, residuals |
| Maestre, Negenborn (2014): DMPC Made Easy | Primal/dual decomposition, coordination |
| Scattolini (2009): DMPC architectures review | Sequential, iterative, cooperative DMPC |
| Houska, Frasch, Diehl (2016): ALADIN | Non-convex distributed optimization |
| Olfati-Saber et al. (2007): Consensus | Average, max/min, dynamic consensus |
| Bertsekas (1999): Nonlinear Programming | Dual decomposition, subgradient methods |
| Nocedal & Wright (2006): Numerical Optimization | Active-set QP, interior-point, KKT systems |
| Mayne et al. (2000): Constrained MPC stability | Terminal cost condition, recursive feasibility |

## Prerequisites

This module assumes knowledge of:
1. Linear algebra (matrix operations, eigenvalues)
2. Linear systems theory (state-space, stability)
3. Convex optimization (QP, KKT, duality)
4. Basic MPC concepts (prediction horizon, receding horizon)
5. Graph theory (Laplacian, connectivity, diameter)
