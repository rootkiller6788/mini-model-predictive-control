# mini-distributed-mpc — Distributed Model Predictive Control

**Distributed MPC for multi-agent systems: theory, algorithms, and applications.**

---

## Module Status: COMPLETE ✅

- **L1-L6**: Complete
- **L7**: Complete (4 applications: smart grid, platoon, HVAC, CSTR)
- **L8**: Complete (5 advanced topics: tube DMPC, ALADIN, async, delay, Byzantine)
- **L9**: Partial (5 research frontiers documented, not fully implemented)

**Line count (include/ + src/): 5,930 lines** ✓ (threshold: 3,000)
**Test suite: 33/33 tests pass** ✓

---

## Nine-Layer Knowledge Coverage

| Level | Name | Status | Key Items |
|-------|------|--------|-----------|
| **L1** | Definitions | ✅ Complete | DmpcAgent, DmpcGraph, DmpcADMM, DmpcQP, DmpcMessage |
| **L2** | Core Concepts | ✅ Complete | Sequential/Jacobi/ADMM/Dual/Primal DMPC, recursive feasibility |
| **L3** | Math Structures | ✅ Complete | State-space, block diag, Kronecker, Laplacian, KKT, Cholesky |
| **L4** | Fundamental Theorems | ✅ Complete | DARE, Lyapunov condition, ADMM Fejér, small-gain, consensus rate |
| **L5** | Algorithms | ✅ Complete | 3 QP solvers, 5 consensus protocols, KKT, subgradient, line search |
| **L6** | Canonical Problems | ✅ Complete | Consensus, platoon, tanks, smart grid, HVAC, CSTR |
| **L7** | Applications | ✅ Complete | Smart grid (IEEE 14-bus), Tesla-style platoon, ISO 50001 HVAC, CSTR network |
| **L8** | Advanced Topics | ✅ Complete | Tube DMPC, ALADIN, async, stochastic delay, Byzantine consensus |
| **L9** | Research Frontiers | ⚠️ Partial | Learning DMPC, resilient DMPC, data-driven, quantum, complexity |

---

## Core Definitions

- **DMPC Agent**: `x_i^+ = A_i x_i + B_i u_i + Σ_j W_ij x_j`
- **Cost Function**: `J_i = Σ_t (x_i(t)'Q_i x_i(t) + u_i(t)'R_i u_i(t)) + x_i(N)'P_i x_i(N)`
- **ADMM Consensus**: `z_i^{k+1} = argmin f_i(z) + (ρ/2)||z - θ^k + u_i^k||²`
- **Coupling Graph**: Undirected graph with Laplacian L, algebraic connectivity λ₂(L)
- **Terminal Cost**: P solves DARE: `P = A'PA - A'PB(R+B'PB)⁻¹B'PA + Q`

---

## Core Theorems

| Theorem | Formula | Code |
|---------|---------|------|
| **DARE** | `P = A'PA - A'PB(R+B'PB)⁻¹B'PA + Q` | `dmpc_solve_dare()` |
| **Lyapunov Condition** | `P - (A+BK)'P(A+BK) ≥ Q + K'RK` | `dmpc_check_terminal_cost_condition()` |
| **ADMM Fejér Monotone** | `‖(z^{k+1}-z*, u^{k+1}-u*)‖ ≤ ‖(z^k-z*, u^k-u*)‖` | `dmpc_admm_compute_residuals()` |
| **Consensus Rate** | `‖z(k)-z*‖ ≤ (1-ελ₂(L))^k ‖z(0)-z*‖` | `dmpc_consensus_optimal_epsilon()` |
| **Small-Gain** | `‖W_ij‖ · ‖W_ji‖ < 1 ⇒ stable` | `dmpc_check_small_gain_pair()` |
| **Suboptimal Stability** | Margin `α = λ_min(Q)/(2λ_max(P)) · (1-ρ(A_cl)²)` | `dmpc_suboptimality_stability_margin()` |

---

## Core Algorithms

1. **Active-Set QP** — Goldfarb-Idnani dual method (Nocedal & Wright, Algo 16.3)
2. **Interior-Point QP** — Barrier method with Mehrotra predictor-corrector
3. **Projected Gradient** — Box-constrained quadratic minimization
4. **Average Consensus** — Metropolis-Hastings weighted linear iteration
5. **Max/Min Consensus** — Diameter-bounded finite-step convergence
6. **Push-Sum Consensus** — Directed graph ratio consensus (Kempe et al.)
7. **Dynamic Consensus** — Time-varying signal tracking (Spanos et al.)
8. **ADMM** — 3-step: local prox, global average, dual update
9. **ALADIN** — Augmented Lagrangian + consensus QP + inexact Newton
10. **Dual Decomposition** — Price-based subgradient coordination
11. **Primal Decomposition** — Resource allocation with simplex projection
12. **DARE Solver** — Structure-preserving doubling algorithm
13. **MPI Set** — Iterative constraint tightening for maximal invariant set

---

## Canonical Problems

| Problem | Example File | Description |
|---------|-------------|-------------|
| **Consensus Optimization** | `examples/example_consensus.c` | 4-agent ADMM consensus on path graph |
| **Vehicle Platoon** | `examples/example_formation.c` | 5-vehicle chain with predecessor tracking |
| **Coupled Tanks** | `examples/example_tanks.c` | 4-tank ring with shared pump allocation |
| **Smart Grid** | `src/dmpc_applications.c` | 3-bus frequency control with tie-lines |
| **HVAC Zones** | `src/dmpc_applications.c` | 3-zone building temperature regulation |
| **CSTR Network** | `src/dmpc_applications.c` | 2-reactor cascade with material recycle |

---

## Nine-School Curriculum Mapping

| School | Key Course | DMPC Relevance |
|--------|-----------|----------------|
| **MIT** | 6.832 Underactuated · 16.323 Optimal Ctrl | Multi-agent MPC, ADMM optimization |
| **Stanford** | AA274 Multi-agent · EE363 Convex Opt | Consensus, dual decomposition |
| **Berkeley** | EE221A Linear · EE222 Nonlinear | Lyapunov stability, invariant sets |
| **CMU** | 24-677 Nonlinear Ctrl | Distributed optimization, coordination |
| **Princeton** | MAE 546 Optimal Ctrl | DARE, terminal cost design |
| **Caltech** | CDS110 Ctrl · CMS/CS 139 | Graph theory, Laplacian consensus |
| **Cambridge** | 4F3 Nonlinear · 4F2 Robust Ctrl | Tube DMPC, robust feasibility |
| **Oxford** | B4 Predictive Ctrl | MPC theory, prediction matrices |
| **ETH** | 227-0216 Sys Identification | System modeling, parametric models |

---

## Quick Start

```bash
# Build and run tests
make test

# Build and run examples
make run-examples

# Check code quality (filler detection, line counts)
make audit

# Show line counts
make count
```

## File Structure

```
mini-distributed-mpc/
├── Makefile                     # make test, make examples, make audit
├── README.md                    # This file
├── include/                     # 6 header files (1,432 lines)
│   ├── dmpc_core.h              # Core types: agent, graph, matrix, config
│   ├── dmpc_optimizer.h         # QP solver interface, KKT, Cholesky
│   ├── dmpc_decomposition.h     # Primal, dual, ADMM, ALADIN
│   ├── dmpc_consensus.h         # Consensus protocols, coordination
│   ├── dmpc_stability.h         # DARE, invariant sets, Lyapunov, small-gain
│   └── dmpc_communication.h     # Message passing, topology, delay
├── src/                         # 8 C files + 1 Lean file (4,498 lines C)
│   ├── dmpc_core.c              # Matrix ops, agent lifecycle, graph, prediction
│   ├── dmpc_optimizer_qp.c      # Active-set, interior-point, projected gradient QP
│   ├── dmpc_decomposition_primal.c  # Primal decomposition + subgradient
│   ├── dmpc_decomposition_dual_admm.c # Dual decomp + ADMM + ALADIN
│   ├── dmpc_consensus_impl.c    # Average, max/min, push-sum, dynamic consensus
│   ├── dmpc_stability_analysis.c # DARE, LQR, MPI set, Lyapunov, tube
│   ├── dmpc_communication_impl.c # Messaging, routing, delay, AoI
│   ├── dmpc_applications.c      # Smart grid, platoon, HVAC, CSTR scenarios
│   └── distributed_mpc.lean     # Lean 4 formalization (theorems + types)
├── tests/
│   └── test_dmpc.c              # 33 assert-based unit tests
├── examples/
│   ├── example_consensus.c      # ADMM consensus on path graph (4 agents)
│   ├── example_formation.c      # Vehicle platoon DMPC (5 vehicles)
│   └── example_tanks.c          # Coupled tanks with primal decomposition
└── docs/
    ├── knowledge-graph.md       # L1-L9 complete knowledge mapping
    ├── coverage-report.md       # Per-layer coverage assessment
    ├── gap-report.md            # Missing items + future work
    ├── course-alignment.md      # Nine-school curriculum mapping
    └── course-tree.md           # Prerequisite dependency graph
```

---

## References

1. Rawlings, Mayne, Diehl (2017): *Model Predictive Control: Theory, Computation, and Design*, 2nd ed. Nob Hill.
2. Boyd, Parikh, Chu, Peleato, Eckstein (2011): *Distributed Optimization and Statistical Learning via ADMM*. NOW Publishers.
3. Maestre, Negenborn (2014): *Distributed Model Predictive Control Made Easy*. Springer.
4. Scattolini (2009): "Architectures for distributed and hierarchical MPC – A review". *J. Process Control*.
5. Houska, Frasch, Diehl (2016): "ALADIN — An augmented Lagrangian based algorithm for distributed non-convex optimization". *SIAM J. Optimization*.
6. Mayne, Rawlings, Rao, Scokaert (2000): "Constrained MPC: Stability and optimality". *Automatica*.
7. Olfati-Saber, Fax, Murray (2007): "Consensus and cooperation in networked multi-agent systems". *Proc. IEEE*.
8. Nocedal, Wright (2006): *Numerical Optimization*, 2nd ed. Springer.
9. Golub, Van Loan (2013): *Matrix Computations*, 4th ed. JHU Press.
10. Venkat, Hiskens, Rawlings, Wright (2008): "Distributed MPC for large-scale power systems". *Automatica*.
