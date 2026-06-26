# Course Alignment — Explicit Model Predictive Control

## Nine-School Curriculum Mapping

| School | Course | Explicit MPC Coverage |
|--------|--------|---------------------|
| **MIT** | 6.241J Dynamic Systems · 16.323 Optimal Ctrl | mp-QP theory, parametric programming, PWA control laws |
| **Stanford** | EE363 Convex Opt · AA203 Optimal Ctrl | KKT conditions, polyhedral geometry, duality |
| **Berkeley** | EE221A Linear Systems | State-space models, constrained control, invariant sets |
| **CMU** | 18-771 Linear Sys | Polyhedral operations, Minkowski sum, Pontryagin difference |
| **Princeton** | MAE 546 Optimal Ctrl | Riccati equation, terminal cost design for explicit MPC |
| **Caltech** | CDS110 Intro Ctrl · CDS140 Nonlinear | Piecewise affine systems, hybrid dynamics |
| **Cambridge** | 4F3 Nonlinear Ctrl · 4F2 Robust Ctrl | Region partitioning, Lyapunov stability certification |
| **Oxford** | B4 Predictive Ctrl | Explicit MPC foundations (Bemporad et al. 2002) |
| **ETH** | 227-0216 Sys Identification · 227-0220 Model Reduction | Polyhedral computation, redundancy removal |

## Key Textbook Mapping

| Textbook | Coverage in Module |
|----------|-------------------|
| Borrelli, Bemporad, Morari (2017): Predictive Control for Linear and Hybrid Systems | Full mp-QP pipeline, critical region enumeration, PWA evaluation |
| Bemporad, Morari, Dua, Pistikopoulos (2002): The explicit LQR | Core explicit MPC algorithm |
| Tøndel, Johansen, Bemporad (2003): mp-QP algorithm | Geometric active-set enumeration, facet-based exploration |
| Ziegler (1995): Lectures on Polytopes | Polyhedron H/V representation, facet theory |
| Fukuda (2016): Polyhedral Computation | Redundancy removal, convex hull algorithms |
| Chazelle (1993): Cutting hyperplanes | BST-based point location lower bounds |
| Mayne et al. (2000): Constrained MPC stability | Lyapunov certification via value function |

## Prerequisites

This module assumes knowledge of:
1. Linear algebra (matrix operations, null spaces, matrix inversion)
2. Convex optimization (KKT conditions, duality, quadratic programming)
3. Polyhedral geometry (halfspace/vertex representations, convexity)
4. Linear systems theory (state-space models, controllability)
5. Basic MPC (prediction horizon, receding horizon, terminal cost/set)
6. Data structures (binary search trees, kd-trees, adjacency graphs)
