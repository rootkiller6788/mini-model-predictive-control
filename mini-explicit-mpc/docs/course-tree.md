# Course Tree — Prerequisite Dependency Graph

## Explicit MPC Knowledge Dependencies

```
                          ┌──────────────────────┐
                          │  mini-explicit-mpc   │
                          └──────────┬───────────┘
                                     │
            ┌────────────────────────┼────────────────────┐
            │                        │                    │
    ┌───────▼────────┐   ┌──────────▼──────────┐  ┌──────▼──────────┐
    │ mini-linear-mpc│   │  polyhedral-geometry│  │ point-location  │
    └───────┬────────┘   └──────────┬──────────┘  └──────┬──────────┘
            │                       │                    │
    ┌───────▼────────┐   ┌──────────▼──────────┐  ┌──────▼──────────┐
    │ optimal-control│   │ convex-optimization  │  │ data-structures │
    └───────┬────────┘   └──────────┬──────────┘  └─────────────────┘
            │                       │
            └───────────────────────┼───────────────────────┐
                                    │                       │
                         ┌──────────▼──────────┐  ┌────────▼──────────┐
                         │   linear-algebra    │  │  KKT optimality   │
                         └─────────────────────┘  └───────────────────┘
```

## Module Internal Dependency Tree

```
Explicit MPC Core (explicit_mpc.h/.c)
    ├── mp-QP Solver (mp_qp.h/.c)
    │   ├── KKT System Algebra
    │   ├── Active Set Management
    │   ├── Critical Region Enumeration
    │   └── Facet Detection
    ├── Polyhedron Library (polyhedron.h/.c)
    │   ├── H-representation Operations
    │   ├── V-representation Operations
    │   ├── Containment & Distance
    │   ├── Chebyshev Center
    │   ├── Redundancy Removal
    │   ├── Minkowski Sum / Pontryagin Diff
    │   └── LP / QP Solver
    ├── Point Location (region_search.h/.c)
    │   ├── Direct Sequential Search
    │   ├── Bounding-Box Index
    │   ├── Binary Search Tree (BST)
    │   ├── KD-Tree
    │   ├── Region-Hopping (adjacency)
    │   └── Hybrid Search
    └── PWA Utilities (pwa_utils.h/.c, value_function.c)
        ├── Value Function (PWQ)
        ├── Convexity & Continuity Checks
        ├── Lipschitz Constant
        ├── Lyapunov Stability Certification
        └── Domain of Attraction Computation
```

## Offline → Online Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                     OFFLINE (Pre-computation)                │
│                                                             │
│  System (A,B)   Cost (Q,R,P)   Constraints (x,u bounds)     │
│       │              │                  │                    │
│       └──────────────┼──────────────────┘                    │
│                      ▼                                       │
│            mp-QP Problem Formulation                         │
│              (H, F, G, W, E)                                 │
│                      │                                       │
│                      ▼                                       │
│         Geometric mp-QP Solver                               │
│    ┌─────────────────┼─────────────────┐                    │
│    ▼                 ▼                  ▼                    │
│  Region 1        Region 2    ...    Region N                 │
│  (PWA law)       (PWA law)          (PWA law)               │
│                      │                                       │
│                      ▼                                       │
│         Point Location Data Structure                        │
│         (BST / KD-Tree / BBox Index)                         │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                     ONLINE (Real-time)                       │
│                                                             │
│              Measure state x(k)                              │
│                      │                                       │
│                      ▼                                       │
│         Find region: x ∈ R_i?                                │
│         O(log N) via BST, or O(1) via hopping               │
│                      │                                       │
│                      ▼                                       │
│         Evaluate: u*(k) = K_i * x(k) + c_i                   │
│         (O(n*m) multiply-add)                                │
│                      │                                       │
│                      ▼                                       │
│         Apply u*(k) to system                                │
└─────────────────────────────────────────────────────────────┘
```

## Research Frontier Dependencies (L9)

```
Approximate Explicit MPC
    ├── Neural Network PWA Approximation
    ├── Orthogonal Search Trees (Johansen et al.)
    └── Interpolation-based PWA Approximation

FPGA Hardware Acceleration
    ├── BST in reconfigurable logic
    ├── Fixed-point arithmetic optimization
    └── Pipelined region evaluation

Multi-parametric Nonlinear Programming (mp-NLP)
    ├── Parametric Sensitivity Analysis
    ├── Nonlinear KKT Conditions
    └── Continuation Methods

Data-Driven Explicit MPC
    ├── Willems' Fundamental Lemma
    ├── Hankel Matrix from Trajectory Data
    └── Robust Explicit Laws from Data
```
