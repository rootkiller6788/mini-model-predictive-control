# Knowledge Graph -- Linear MPC

## L1: Definitions
- **Model Predictive Control (MPC)**: Receding horizon optimal control using a system model to predict future behavior and optimize control inputs subject to constraints.
- **Receding Horizon**: At each step, solve finite-horizon OCP; apply first input; shift horizon.
- **Linear Time-Invariant (LTI) System**: x(k+1) = A x(k) + B u(k), y(k) = C x(k) + D u(k).
- **Prediction Horizon (N)**: Number of future steps over which to predict and optimize.
- **Control Horizon (M)**: Number of free control moves (M <= N).
- **Quadratic Cost Function**: J = sum_{i=0}^{N-1} [x'(i)Q x(i) + u'(i)R u(i)] + x'(N) P x(N).
- **Quadratic Programming (QP)**: min 1/2 z' H z + f' z s.t. G z <= w.
- **Terminal Cost (P)**: DARE solution providing infinite-horizon LQR cost-to-go.
- **Terminal Constraint (X_f)**: Positively invariant set under local LQR controller.
- **Recursive Feasibility**: Property that feasibility at step 0 implies feasibility for all future steps.

## L2: Core Concepts
- Open-loop vs closed-loop MPC
- Recursive feasibility via invariant terminal set
- Stability of MPC (Mayne et al., 2000)
- Terminal cost and terminal constraint as stability ingredients
- Constraint satisfaction and handling
- Offset-free MPC (integrator augmentation)
- Move blocking (M < N)
- Warm-start strategies (shift previous solution)
- Constraint softening (slack variables)

## L3: Mathematical Structures
- State-space matrices: A (nx*nx), B (nx*nu), C (ny*nx), D (ny*nu)
- Prediction matrices: Phi = [A; A^2; ...; A^N], Gamma = block-Toeplitz(A^i B)
- Condensed QP formulation: H = 2(Gamma' Q_bar Gamma + R_bar), f = 2 Gamma' Q_bar (Phi x0)
- Constraint matrices: G (ncon * nvar), w (ncon), E (ncon * nx)
- Cholesky decomposition (L L^T for SPD matrices)
- LU decomposition with partial pivoting
- QR decomposition via Householder reflections
- Discrete Algebraic Riccati Equation (DARE)
- Discrete Lyapunov Equation
- Matrix exponential via Pade approximation with scaling & squaring

## L4: Fundamental Laws / Theorems
- **Lyapunov Stability via Terminal Cost**: V(x) = x'Px is Lyapunov function for closed-loop MPC (Mayne et al., Theorem 1)
- **Recursive Feasibility Theorem**: Terminal invariant set ensures feasibility propagation
- **DARE Solution = LQR Cost-to-Go**: P from DARE gives optimal infinite-horizon cost
- **Separation Principle**: State estimation + MPC can be designed independently (certainty equivalence)
- **Pontryagin's Maximum Principle**: Necessary conditions for optimality (continuous-time MPC)
- **Kalman Duality**: Observability of (A,C) <=> controllability of (A',C')
- **Gilbert-Tan Algorithm**: Computation of maximal output admissible set

## L5: Algorithms / Methods
- Active-set QP solver (primal, finite termination)
- Interior-point QP solver (Mehrotra predictor-corrector)
- Hildreth's QP algorithm (dual, for embedded MPC)
- Gradient projection for box-constrained QP
- Kleinman iteration for DARE (quadratic convergence)
- QR algorithm with Wilkinson shift for eigenvalues
- Householder QR decomposition
- Pade approximation for matrix exponential (Higham, 2005)
- ZOH discretization via augmented matrix exponential (Van Loan, 1978)
- Cholesky decomposition (in-place)

## L6: Canonical Problems
- Double integrator (Maciejowski benchmark)
- DC motor speed control
- Quadrotor attitude control
- Smart grid frequency regulation
- Adaptive cruise control (Toyota/ISO 15622)
- Inverted pendulum stabilization

## L7: Applications
- **Industrial process control**: DC motor (implemented)
- **Aerospace**: Quadrotor attitude control (implemented, Tesla/SpaceX relevance)
- **Automotive**: Adaptive cruise control (implemented, ISO 15622)
- **Energy systems**: Smart grid frequency regulation (implemented)
- Robotics trajectory tracking
- Chemical process control (MPC birthplace: refinery applications)

## L8: Advanced Topics
- **Tube-based robust MPC**: For bounded disturbances w in W (documented in Lean)
- **Offset-free MPC**: Integrator augmentation for steady-state tracking
- **Warm-start strategies**: Shift + LQR tail
- Soft constraints via slack variables
- Explicit MPC (multi-parametric QP)
- Stochastic MPC (chance constraints)

## L9: Research Frontiers
- Learning-based MPC (Gaussian process models, neural network models)
- Data-driven MPC (DeePC, Willems' fundamental lemma)
- Event-triggered MPC (communication reduction)
- Safe RL + MPC integration
- Distributed MPC for large-scale systems
