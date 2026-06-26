# mini-stochastic-mpc — Stochastic Model Predictive Control

**Module Status: COMPLETE** ✅

> L1-L6 Complete | L7 Partial+ | L8 Partial+ | L9 Partial | 16/18 pts

## Overview

Implementation of stochastic model predictive control with constraint tightening, chance constraints, scenario-based methods, and risk-aware optimization for linear systems with additive Gaussian disturbances.

## Knowledge Coverage Summary

| Level | Name | Status |
|-------|------|--------|
| L1 | Definitions | **Complete** ✅ |
| L2 | Core Concepts | **Complete** ✅ |
| L3 | Mathematical Structures | **Complete** ✅ |
| L4 | Fundamental Laws | **Complete** ✅ |
| L5 | Algorithms/Methods | **Complete** ✅ |
| L6 | Canonical Problems | **Complete** ✅ |
| L7 | Applications | **Partial+** (3 apps) ✅ |
| L8 | Advanced Topics | **Partial+** (6 topics) |
| L9 | Research Frontiers | **Partial** (5 documented) |

## Core Definitions (L1)

- **Stochastic MPC Problem**: `smpc_problem_t` — horizon, system, constraints, cost
- **Linear Stochastic System**: `stochastic_linear_system_t` — x_{k+1} = A x_k + B u_k + G w_k
- **Chance Constraint**: P(g(x,u,w) ≤ 0) ≥ 1 - ε
- **Risk Measure**: CVaR, VaR, entropic, semivariance
- **Scenario Tree**: Multi-stage uncertainty representation
- **Noise Model**: Gaussian, uniform, Laplace, Student-t, empirical

## Core Theorems (L4)

1. **Gaussian Analytic Reformulation**: P(a'x ≤ c) ≥ 1 - ε ⇔ a'μ + Φ⁻¹(1-ε)√(a'Σa) ≤ c
2. **DARE for Terminal Cost**: P = A'PA - A'PB(R+B'PB)⁻¹B'PA + Q (Lyapunov stability)
3. **Certainty Equivalence Gap**: PoU = J_exp - J_ce = Σ tr(Q Σ_k) ≥ 0
4. **Calafiore-Campi Sample Complexity**: N ≥ (2/ε)(d + ln(1/β) + √(2d·ln(1/β)))
5. **Bonferroni Inequality**: P(∨ g_i > 0) ≤ Σ ε_i (joint → individual decomposition)
6. **Chebyshev Bound**: P(|X-μ| ≥ kσ) ≤ 1/k² → distribution-free tightening
7. **Cantelli Bound**: P(X-μ ≥ kσ) ≤ 1/(1+k²) → one-sided distribution-free
8. **Recursive Feasibility**: Terminal constraint + DARE cost → feasibility propagation

## Core Algorithms (L5)

| Algorithm | Source | Complexity |
|-----------|--------|-----------|
| DARE (Kleinman iteration) | stochastic_mpc.c | O(n³·iter) |
| Gaussian quantile (Abramowitz-Stegun) | stochastic_mpc.c | O(1) |
| Cholesky decomposition | stochastic_mpc.c | O(n³) |
| Active-set QP with box constraints | stochastic_mpc.c | O(N³n³) |
| Covariance propagation | stochastic_mpc.c | O(N·n³) |
| Monte Carlo scenario tree | scenario_tree.c | O(|nodes|·nw) |
| Fast forward scenario reduction | scenario_tree.c | O(|nodes|²) |
| CVaR (Rockafellar-Uryasev) | risk_measures.c | O(n log n) |
| Stochastic dominance (FSD) | risk_measures.c | O(n log n) |
| Entropic risk (log-sum-exp) | risk_measures.c | O(n) |
| Welford variance | risk_measures.c | O(n) |

## Canonical Problems (L6)

1. **Inventory Control** (`examples/example_inventory.c`) — Retailer ordering under demand uncertainty
2. **Vehicle Lane Keeping** (`examples/example_vehicle.c`) — Steering control with crosswind
3. **Building Energy Management** (`examples/example_energy.c`) — HVAC with weather uncertainty

## Nine-School Course Mapping

| School | Course | Covered |
|--------|--------|---------|
| MIT | 16.323 Optimal Ctrl | DARE, stochastic optimal control |
| Stanford | AA203 Optimal Ctrl | Chance-constrained optimization |
| Berkeley | EE221A Linear Systems | Covariance propagation, Lyapunov eq |
| CMU | 18-771 Linear Systems | State-space modeling |
| Princeton | MAE 546 Optimal Ctrl | LQR terminal cost design |
| Caltech | CDS110 Intro Ctrl | Receding horizon principle |
| Cambridge | 4F2 Robust Ctrl | Constraint tightening, tubes |
| Oxford | B4 Predictive Ctrl | Stochastic MPC, scenario trees |
| ETH | 227-0216 Sys Identification | Building energy application |

## Build & Test

```bash
make              # Build library (libstochasticmpc.a)
make test         # Build and run 14 tests
./test_runner     # Run test suite
make examples     # Build examples
./examples/example_inventory   # Run inventory control example
./examples/example_vehicle     # Run vehicle example
./examples/example_energy      # Run building energy example
make clean        # Clean build artifacts
```

## File Statistics

```
include/:  1,239 lines (6 headers)
src/:      1,905 lines (6 C files)
tests/:      241 lines (1 test)
examples/:   187 lines (3 examples)
docs/:      ~200 lines (5 documents)
-------------------------------------
Total include+src: 3,144 lines (≥ 3,000 ✅)
```

## References

- Rawlings, Mayne, Diehl (2017): *Model Predictive Control*
- Kouvaritakis & Cannon (2016): *Model Predictive Control*
- Bertsekas (2012): *Dynamic Programming and Optimal Control*
- Calafiore & Campi (2006): *The Scenario Approach to Robust Control Design*
- Rockafellar & Uryasev (2000): *Optimization of Conditional Value-at-Risk*
- Prékopa (1995): *Stochastic Programming*
- Åström (1970): *Introduction to Stochastic Control Theory*
