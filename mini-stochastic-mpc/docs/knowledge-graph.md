# Knowledge Graph — mini-stochastic-mpc

## L1: Definitions (Complete)
- `smpc_problem_t` — Stochastic MPC problem definition
- `smpc_solution_t` — SMPC solution structure
- `stochastic_linear_system_t` — Linear system with additive noise
- `noise_model_t` — Noise distribution model (Gaussian, uniform, Laplace, Student-t, empirical)
- `chance_constraint_set_t` — Set of chance constraints
- `risk_measure_config_t` — Risk measure configuration (expectation, VaR, CVaR, entropic)
- `scenario_tree_t` — Multi-stage scenario tree representation
- `scenario_node_t` — Single node in the scenario tree

## L2: Core Concepts (Complete)
- Constraint tightening — Transforming probabilistic to deterministic constraints
- Certainty equivalence — Ignoring uncertainty in cost/constraint evaluation
- Recursive feasibility — Terminal constraint ensures feasibility propagation
- Risk aversion — Weighting expected cost against risk measures
- Joint vs. individual chance constraints — Bonferroni decomposition
- Scenario-based approximation — Finite-sample approximation of uncertainty
- Tube-based MPC — Error propagation tubes for robust constraint satisfaction

## L3: Mathematical Structures (Complete)
- State-space: x_{k+1} = A x_k + B u_k + G w_k (LTI with additive noise)
- Covariance propagation: Σ_{k+1} = A Σ_k A' + G Σ_w G'
- Block covariance for joint constraints: Σ_{i,j} = cov(x_i, x_j)
- Quadratic cost: E[Σ x_k'Qx_k + u_k'Ru_k + x_N'Px_N]
- Chance constraint Gaussian reformulation: a'μ + Φ⁻¹(1-ε)√(a'Σa) ≤ c
- Multiplicative noise system: x_{k+1} = (A + Σ w^j A_j)x_k + ...
- Jump Markov Linear System: mode-dependent dynamics

## L4: Fundamental Theorems (Complete)
- Separation principle under Gaussian noise (Åström 1970)
- DARE: P = A'PA - A'PB(R+B'PB)⁻¹B'PA + Q → LQR terminal cost
- Certainty equivalence gap: J_exp - J_ce = Σ tr(Q Σ_k)
- Gaussian analytic reformulation theorem (Prékopa 1995, Thm 5.1)
- Calafiore-Campi scenario approach (2006): N ≥ (2/ε)(d + ln(1/β) + ...)
- Bonferroni inequality for joint constraints
- Chebyshev/Cantelli bounds for distribution-free tightening
- Recursive feasibility theorem for tube SMPC (Mayne et al. 2000)

## L5: Algorithms/Methods (Complete)
- Kleinman iterative DARE solver
- Covariance propagation (Lyapunov recursion)
- Gaussian quantile via Abramowitz-Stegun approximation
- Cholesky decomposition
- Active-set QP solver (simplified, Cholesky + box projection)
- Gradient projection with box constraints
- Scenario tree Monte Carlo generation
- Latin Hypercube Sampling (LHS) tree
- Fast forward scenario reduction
- Stochastic dynamic programming on scenario tree
- CVaR via Rockafellar-Uryasev formulation
- Kalman-like state covariance propagation
- Empirical risk measure computation (sorted-samples method)
- Entropic risk via log-sum-exp trick
- Hash-based path extraction from scenario tree

## L6: Canonical Problems (Complete)
- Inventory control under demand uncertainty (example_inventory.c)
- Vehicle lane keeping with crosswind gusts (example_vehicle.c)
- Building energy management with weather uncertainty (example_energy.c)

## L7: Applications (Partial+: 2+)
- Smart grid / building energy management (example_energy.c — Tesla Solar reference)
- Autonomous vehicle lateral control (example_vehicle.c)
- Supply chain / inventory control (example_inventory.c — Boeing/industrial context)

## L8: Advanced Topics (Partial+: 1+)
- Constraint tightening with multiple strategies (Gaussian, Chebyshev, Cantelli, Scenario)
- Tube-based stochastic MPC propagation (enable_tube flag)
- Risk-averse cost via CVaR integration
- Distribution-free (Chebyshev/Cantelli) bounds
- Multi-stage stochastic programming via scenario trees
- Scenario reduction (Kantorovich distance)

## L9: Research Frontiers (Partial — documented)
- Distributionally robust MPC (moment ambiguity sets in noise model)
- Learning-based stochastic MPC (noise_model_quantile for adaptive distributions)
- Information-theoretic control (entropic risk measure)
- Multiplicative noise systems (for networked/cyber-physical systems)
- Jump Markov systems for fault-tolerant control
