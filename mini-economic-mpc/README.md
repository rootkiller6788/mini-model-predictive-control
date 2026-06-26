# mini-economic-mpc

Economic Model Predictive Control — submodule of mini-model-predictive-control.

## Module Status: COMPLETE

- **include/ + src/ lines:** 3042 (>= 3000)
- **L1-L6:** Complete
- **L7:** Complete (3+ applications: CSTR, building HVAC, production planning)
- **L8:** Partial (incremental dissipativity, ISS, robustness, Pareto)
- **L9:** Partial (documented in knowledge-graph.md)
- **make test:** 14/14 PASSED

## Core Definitions (L1)

| Concept | C Type | Header |
|---------|--------|--------|
| Economic MPC Problem | `EMPCProblem` | empc_core.h |
| State Vector | `EMPCState` | empc_core.h |
| Input Vector | `EMPCInput` | empc_core.h |
| Steady-State | `EMPCSteadyState` | empc_core.h |
| Stage Cost (economic) | `EMPCStageCostFunc` | empc_core.h |
| Terminal Cost | `EMPCTerminalCostFunc` | empc_core.h |
| Storage Function | `EMPCStorageFunction` | empc_dissipativity.h |
| Turnpike Result | `EMPCTurnpikeResult` | empc_dissipativity.h |
| Lyapunov Function | `EMPCLyapunovFunction` | empc_stability.h |
| Terminal Design | `EMPCTerminalDesign` | empc_terminal.h |
| LTI System | `EMPCLTISystem` | empc_dynamics.h |
| CSTR Model | `EMPCCSTRParams` | empc_dynamics.h |
| Building Model | `EMPCBuildingParams` | empc_dynamics.h |

## Core Theorems (L4)

1. **Dissipativity => Stability** (Angeli et al. 2012): Strict dissipativity with supply rate s(x,u)=l(x,u)-l(xs,us) implies asymptotic stability of economic MPC closed-loop.

2. **Rotated Cost Equivalence** (Diehl et al. 2011): L(x,u) = l(x,u) + lambda(x) - lambda(f(x,u)) transforms economic MPC into equivalent tracking MPC with positive definite cost.

3. **Turnpike Theorem** (Grune 2013): For sufficiently long horizon, optimal EMPC trajectory spends most time in neighborhood of optimal steady-state.

4. **Asymptotic Average >= Steady-State** (Angeli et al. 2012): lim_{T->inf} (1/T) sum l(x_k, u_k) >= l(x_s, u_s). Economic MPC cannot beat steady-state on average.

5. **Transient Optimality**: During transients, economic MPC can OUTPERFORM steady-state operation (transient economic benefit).

6. **Lyapunov Stability for Rotated System**: V(x) = J_N*(x) - N*l(xs,us) + lambda(x) is a Lyapunov function for the closed-loop.

## Core Algorithms (L5)

1. Direct search EMPC solver (grid sampling of input space)
2. Projected gradient descent for box-constrained EMPC
3. SQP (Sequential Quadratic Programming) configuration
4. Riccati backward recursion for unconstrained LTI
5. Riccati forward simulation with affine terms
6. Finite-difference gradient computation
7. Hessian-vector product via finite differences
8. Warm-start: shift/steady/extrapolate
9. Optimal steady-state search via gradient descent
10. LQR terminal cost design (Jacobian linearization)

## Canonical Problems (L6)

1. **CSTR economic optimization** — Yield vs energy trade-off in chemical reactor
2. **Building HVAC** — Energy cost vs thermal comfort
3. **Production/inventory planning** — Profit maximization with demand satisfaction
4. Batch crystallization
5. Wind farm power optimization

## Applications (L7)

1. **Smart grid demand response** — Time-varying electricity pricing
2. **Chemical process optimization** — CSTR/Toyota production
3. **Energy-efficient buildings** — NASA/Boeing facility HVAC
4. **Supply chain management** — ISO 9000 production planning

## Nine-School Course Mapping

| School | Course | Topics |
|--------|--------|--------|
| MIT | 6.241J/16.323 | L1-L5 optimal control, Riccati |
| Stanford | AA203 | L5 SQP, gradient methods |
| Berkeley | EE C220 | L3 models, L5 optimization |
| CMU | 24-677 | L6 CSTR, L4 Lyapunov |
| Princeton | MAE 546 | L3 dynamics, L5 Riccati |
| Caltech | CDS 110 | L1-L3 fundamentals |
| Cambridge | 4F3 | L1-L4 MPC theory |
| Oxford | B4 | L6 building, L7 applications |
| ETH | 227-0220 | L4 turnpike, L5 shooting |

## Building and Testing

```
make        # Build static library
make test   # Build and run tests
make clean  # Clean build artifacts
```

## File Structure

```
mini-economic-mpc/
  Makefile
  README.md
  include/ (8 headers)
    empc_core.h, empc_dynamics.h, empc_stage_cost.h,
    empc_dissipativity.h, empc_solver.h, empc_stability.h,
    empc_performance.h, empc_terminal.h
  src/ (8 C files + 1 Lean)
    empc_core.c, empc_dynamics.c, empc_stage_cost.c,
    empc_dissipativity.c, empc_solver.c, empc_stability.c,
    empc_performance.c, empc_terminal.c, economic_mpc.lean
  tests/ (1 test file)
    test_empc.c
  examples/ (3 examples)
    ex_economic_batch_reactor.c
    ex_energy_efficient_building.c
    ex_production_planning.c
  docs/ (5 docs)
    knowledge-graph.md, coverage-report.md, gap-report.md,
    course-alignment.md, course-tree.md
```

## References

- Rawlings, Mayne, Diehl (2017). Model Predictive Control: Theory, Computation, and Design. Nob Hill.
- Angeli, Amrit, Rawlings (2012). "On Average Performance and Stability of Economic MPC." IEEE TAC 57(7):1615-1626.
- Diehl, Amrit, Rawlings (2011). "A Lyapunov Function for Economic Optimizing MPC." IEEE TAC 56(3):703-707.
- Grune, Stieler (2014). "Asymptotic Stability and Transient Optimality of Economic MPC." Automatica 50(8):2067-2075.
- Ellis, Durand, Christofides (2014). "A Tutorial Review of Economic MPC Methods." J. Process Control 24(8):1156-1178.
- Faulwasser, Grune, Muller (2018). "Economic Nonlinear MPC." Foundations and Trends in Systems and Control.
- Chen, Allgower (1998). "A Quasi-Infinite Horizon Nonlinear MPC Scheme." Automatica 34(10):1205-1217.
