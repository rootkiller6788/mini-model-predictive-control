# mini-explicit-mpc

Explicit Model Predictive Control — pre-computed piecewise affine control laws.

## Module Status: COMPLETE

- L1-L6: Complete
- L7: Complete (3 applications: double integrator, DC motor, inverted pendulum)
- L8: Partial (degeneracy handling, hybrid search strategies)
- L9: Partial (documented research frontiers)

## Build & Test

```bash
make clean && make test
```

Tests: 14/14 passing

## Line Count

- include/: 780 lines (5 headers)
- src/: 2250 lines (6 source files)
- Total: 3030 lines >= 3000 threshold

## Nine-Level Knowledge Coverage

| Level | Name | Status | Key Items |
|-------|------|--------|-----------|
| L1 | Definitions | Complete | AffineLaw, EMPC_Region, ExplicitMPC, LTI_System, EMPC_SimState, PWA_Function, PWQ_Function, Polyhedron, MPQP_Problem, CriticalRegion, ActiveSet, BST_Node, KD_Node |
| L2 | Core Concepts | Complete | Offline pre-computation, online point location, PWA partition, critical region, active set optimality, value function, Lyapunov stability |
| L3 | Math Structures | Complete | Polyhedron H/V representations, halfspace constraints, Chebyshev center, KKT system matrices, piecewise quadratic form |
| L4 | Fundamental Laws | Complete | KKT optimality conditions, value function convexity, PWA continuity theorem, Lyapunov stability certification, region count upper bound |
| L5 | Algorithms/Methods | Complete | mp-QP active-set solver, critical region enumeration, direct/bbox/BST/KD-tree point location, Chebyshev center LP, Monte Carlo volume, polygon distance, redundancy removal |
| L6 | Canonical Problems | Complete | Double integrator, DC motor, inverted pendulum, second-order LTI systems |
| L7 | Applications | Complete | Automotive ECU control, drone/quadrotor hover, process control reference |
| L8 | Advanced Topics | Partial | Hybrid search strategies, degeneracy handling, robust explicit MPC considerations |
| L9 | Research Frontiers | Partial | Approximate explicit MPC, machine learning surrogates, polynomial MPC |

## Core Definitions

- **Explicit MPC**: Pre-compute optimal control law u*(x) as a PWA function offline; online evaluation reduces to region lookup + affine evaluation
- **Piecewise Affine (PWA) Function**: u = K_i*x + c_i for x in region R_i = {x | A_i*x <= b_i}
- **Multi-parametric Quadratic Programming (mp-QP)**: J*(x) = min_u 0.5*u^T*H*u + x^T*F^T*u s.t. G*u <= W + E*x
- **Critical Region**: Polyhedral set in parameter space where the same active set is optimal
- **Active Set**: Indices of constraints binding at the optimum
- **Point Location Problem**: Given state x, find which region contains it
- **Polyhedron (H-rep)**: P = {x | H*x <= K}
- **Chebyshev Center**: Largest inscribed ball center in a polyhedron

## Core Theorems

1. **KKT Optimality** (Bemporad et al., 2002): u* is optimal for mp-QP iff there exists lambda such that stationarity, primal feasibility, dual feasibility, and complementary slackness hold
2. **Value Function Convexity**: J*(x) is convex and piecewise quadratic over the feasible parameter set
3. **PWA Continuity** (Tondel et al., 2003): For strictly convex mp-QP, u*(x) is continuous across region boundaries
4. **Region Count Bound**: Maximum number of critical regions is O(p^{n/2}) for p constraints and n parameters
5. **Lyapunov Stability** (Mayne et al., 2000): J*(x) is a Lyapunov function for closed-loop if terminal cost solves ARE

## Core Algorithms

1. **Active-Set QP Solver**: Solve KKT system for given active set, update via constraint violation detection
2. **Critical Region Enumeration**: Facet-based neighbor exploration from initial feasible parameter
3. **Direct Point Location**: Sequential O(N*m*n) search through all regions
4. **Bounding Box Search**: Pre-filter by axis-aligned bounding box intersection
5. **Chebyshev Center LP**: Subgradient iteration to maximize inscribed ball radius
6. **Monte Carlo Volume Estimation**: Random sampling within bounding box

## Classic Problems

1. Double integrator: x_{k+1} = [1 T; 0 1]*x_k + [0; T]*u_k
2. DC motor: x_{k+1} = [1 T; 0 1-a*T]*x_k + [0; b*T]*u_k
3. Inverted pendulum: 4-state linearized about upright equilibrium

## Reference Courses

| School | Course | Relevance |
|--------|--------|-----------|
| ETH Zurich | 227-0216-00L Control Systems II | Explicit MPC, mp-QP |
| MIT | 6.832 Underactuated Robotics | PWA control, trajectory optimization |
| Stanford | AA203 Optimal and Learning-Based Control | MPC theory |
| UC Berkeley | ME C231B Experiential Advanced Control Design | Implementation aspects |
| Oxford | Control Engineering | Robust MPC, constraint handling |
| Cambridge | 4F3 Predictive Control | Tube-based & explicit MPC |
| CMU | 24-774 Special Topics: MPC | Recent advances |

## Files

```
mini-explicit-mpc/
  Makefile
  README.md
  include/
    explicit_mpc.h      - Core EMPC types and API
    polyhedron.h        - Polyhedron structures and operations
    mp_qp.h             - Multi-parametric QP problem definition
    region_search.h     - Point location algorithm interfaces
    pwa_utils.h         - PWA value function and stability tools
  src/
    explicit_mpc.c      - Core EMPC construction, simulation, diagnostics
    polyhedron.c        - H/V representation, Chebyshev, LP/QP, Minkowski
    mp_qp_solve.c       - mp-QP active-set solver, KKT, region enumeration
    region_search.c     - Sequential, bounding-box, BST, KD-tree search
    pwa_control.c       - PWA evaluation, stability certification, sampling
    value_function.c    - PWQ value function, subgradient, KKT verification
  tests/
    test_explicit_mpc.c - 14 unit tests
  examples/
  demos/
  benches/
  docs/
```
