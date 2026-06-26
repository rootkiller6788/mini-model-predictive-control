# Course Dependency Tree — mini-stochastic-mpc

## Prerequisites (dependencies on other modules)

```
mini-stochastic-mpc
├── mini-linear-system-theory (L3: state-space models)
├── mini-stability-theory (L4: Lyapunov functions)
├── mini-optimal-control (L4-L5: LQR, DARE)
├── mini-stochastic-filtering (L3: covariance propagation)
├── mini-linear-mpc (L5: receding horizon, QP solver)
└── mini-robust-control (L8: constraint tightening concept)
```

## Internal Dependency Graph

```
L1: Definitions
├── stochastic_model.h (system models)
├── chance_constraints.h (probabilistic constraints)
├── cost_function.h (objective definitions)
├── risk_measures.h (risk quantification)
├── scenario_tree.h (uncertainty representation)
└── stochastic_mpc.h (SMPC problem/solution)

L2: Core Concepts (builds on L1)
├── Constraint tightening → chance_constraints.h
├── Certainty equivalence → cost_function.h
├── Recursive feasibility → stochastic_mpc.c
└── Tube MPC → stochastic_mpc.c

L3: Math Structures (builds on L1+L2)
├── State-space: stochastic_model.h
├── Covariance propagation: stochastic_mpc.c
├── Chance constraint reformulation: chance_constraints.c
└── Scenario tree DP: scenario_tree.c

L4: Fundamental Theorems (builds on L3)
├── DARE → stochastic_mpc.c
├── Gaussian reformulation → chance_constraints.c
├── Bonferroni bound → chance_constraints.c
├── Calafiore-Campi bound → chance_constraints.c
└── Price of uncertainty → cost_function.c

L5: Algorithms (builds on L4)
├── QP active-set solver → stochastic_mpc.c
├── Cholesky decomposition → stochastic_mpc.c
├── Monte Carlo tree generation → scenario_tree.c
├── Fast forward reduction → scenario_tree.c
├── CVaR optimization → risk_measures.c
└── Stochastic dominance → risk_measures.c

L6: Canonical Problems (builds on L5)
├── Inventory control → example_inventory.c
├── Vehicle lane keeping → example_vehicle.c
└── Building energy → example_energy.c

L7: Applications (builds on L6)
├── Smart grid → example_energy.c (Tesla Solar)
└── Autonomous driving → example_vehicle.c

L8: Advanced Topics (builds on L5)
├── Multiple tightening strategies → stochastic_mpc.c
├── Tube-based MPC → stochastic_mpc.c
├── Risk-averse cost (CVaR) → risk_measures.c + stochastic_mpc.c
├── Scenario reduction → scenario_tree.c
├── Multiplicative noise → stochastic_model.h
└── Jump Markov systems → stochastic_model.h

L9: Research Frontiers (documented)
├── Distributionally robust MPC (moment ambiguity)
├── Learning-based SMPC (adaptive noise models)
├── Info-theoretic control (entropic risk)
├── Multiplicative noise for CPS
└── Jump Markov for FTC
