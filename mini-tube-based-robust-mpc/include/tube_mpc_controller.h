/**
 * @file tube_mpc_controller.h
 * @brief Tube-Based MPC Controller — L5 Core Algorithm
 *
 * Knowledge coverage:
 *   L5: Complete tube-based MPC algorithm, ancillary controller design,
 *       nominal MPC via QP, closed-loop simulation, warm-starting
 *   L4: Recursive feasibility theorem, robust asymptotic stability
 *   L2: Separation principle (nominal + ancillary), tube parameterization
 *
 * References:
 *   Mayne, D. Q., Seron, M. M., & Raković, S. V. (2005).
 *   "Robust model predictive control of constrained linear systems
 *   with bounded disturbances." Automatica, 41(2):219-224.
 *
 *   Mayne, D. Q. (2014). "Model predictive control: Recent developments
 *   and future promise." Automatica, 50(12):2967-2986.
 *
 *   Rawlings, J. B., Mayne, D. Q., & Diehl, M. (2017).
 *   "Model Predictive Control: Theory, Computation, and Design."
 *   Nob Hill. Chapter 3.
 *
 * Nine-school course alignment:
 *   MIT 6.832 Underactuated Robotics — Robust MPC implementation
 *   Stanford AA203 Optimal Control — Tube MPC algorithm
 *   Berkeley EE222 Nonlinear Systems — Robust receding horizon
 *   CMU 18-879 Model Predictive Control — Tube construction
 *   Princeton MAE 566 Robust Control — Tube-based implementation
 *   Caltech CDS212 Robust Control — MPC with bounded disturbances
 *   Cambridge 4F3 Predictive Control — Constrained robust MPC
 *   Oxford B4 Predictive Control — Robust regulation via tubes
 *   ETH 227-0216 Model Predictive Control — Robust MPC synthesis
 */

#ifndef TUBE_MPC_CONTROLLER_H
#define TUBE_MPC_CONTROLLER_H

#include "tube_mpc_defs.h"
#include "tube_mpc_sets.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * L2+L5: Tube-Based MPC Algorithm
 * ========================================================================= */

/**
 * @brief Initialize a tube-based MPC problem.
 *
 * Steps:
 *   1. Verify system controllability and stabilizability
 *   2. Design ancillary controller K_anc (LQR for nominal system)
 *   3. Compute RPI set for A_K = A - B K_anc
 *   4. Compute minimal RPI approximation
 *   5. Tighten state and input constraints
 *   6. Compute terminal cost P and terminal constraint Z_f
 *
 * @param prob  Problem structure (filled by caller with system data)
 * @param opts  Solver options
 * @return 0 on success, -1 on failure
 */
int tube_mpc_initialize(TubeMPCProblem *prob, const TubeMPCOptions *opts);

/**
 * @brief Design an ancillary feedback gain K_anc.
 *
 * The ancillary controller u = v + K_anc (x - z) keeps the
 * actual trajectory within the tube around the nominal trajectory.
 *
 * K_anc is designed via discrete-time LQR:
 *   minimize Σ [e_k^T Q_anc e_k + d_k^T R_anc d_k]
 *   subject to e_{k+1} = A e_k + B d_k
 *
 * where e = x - z is the tracking error and d = u - v.
 *
 * @param sys      Nominal system
 * @param Q_anc    Error state cost (nx x nx), default = I
 * @param R_anc    Error control cost (nu x nu), default = I
 * @param K_anc    Output gain matrix (nu x nx), pre-allocated
 * @return 0 on success, -1 on failure
 */
int tube_mpc_design_ancillary(const NominalSystem *sys,
                               const double *Q_anc,
                               const double *R_anc,
                               double *K_anc);

/**
 * @brief Solve one step of the tube-based MPC problem.
 *
 * Given current actual state x and nominal state z_prev:
 *   1. Form QP for nominal MPC with tightened constraints
 *   2. Solve QP to obtain optimal nominal trajectory (z_0,...,z_N, v_0,...,v_{N-1})
 *   3. Compute actual control: u = v_0 + K_anc * (x - z_0)
 *   4. Return solution structure
 *
 * This is the core function called at each control sampling instant.
 *
 * @param prob      Initialized tube MPC problem
 * @param x_current Current actual state (nx)
 * @param z_prev    Previous nominal state (nx, for warm-start)
 * @param opts      Solver options
 * @param sol       Output solution (pre-allocated)
 * @return 0 on success, -1 if QP infeasible
 */
int tube_mpc_solve(const TubeMPCProblem *prob,
                    const double *x_current,
                    const double *z_prev,
                    const TubeMPCOptions *opts,
                    TubeMPCSolution *sol);

/**
 * @brief Simulate the closed-loop tube MPC system.
 *
 * For N_sim steps:
 *   1. Apply disturbance w_k (from W or user-provided sequence)
 *   2. Propagate actual system: x_{k+1} = A x_k + B u_k + w_k
 *   3. Call tube_mpc_solve() to compute u_k and z_k
 *   4. Record trajectories and metrics
 *
 * @param prob      Initialized tube MPC problem
 * @param x0        Initial actual state (nx)
 * @param w_seq     Disturbance sequence (N_sim x nw), or NULL for random
 * @param N_sim     Number of simulation steps
 * @param opts      Solver options
 * @param sim       Output simulation results (pre-allocated)
 * @return 0 on success, -1 on solver failure
 */
int tube_mpc_simulate(const TubeMPCProblem *prob,
                       const double *x0,
                       const double *w_seq,
                       int N_sim,
                       const TubeMPCOptions *opts,
                       TubeMPCSimulation *sim);

/* =========================================================================
 * L4: Theoretical Verification Functions
 * ========================================================================= */

/**
 * @brief Verify recursive feasibility of the tube MPC scheme.
 *
 * The tube MPC scheme is recursively feasible if:
 *   1. Z_tight is non-empty (tightened constraints feasible)
 *   2. Z_f ⊆ Z_tight (terminal constraint feasible)
 *   3. A_K is Schur-stable (tube bounded)
 *   4. F is RPI (tube invariance holds)
 *
 * @param prob  Initialized tube MPC problem
 * @return 1 if recursively feasible, 0 otherwise
 */
int tube_mpc_verify_recursive_feasibility(const TubeMPCProblem *prob);

/**
 * @brief Verify robust asymptotic stability of origin.
 *
 * Conditions (Mayne et al., 2005, Theorem 1):
 *   - Nominal system is asymptotically stable with terminal conditions
 *   - K_anc makes A_K Schur-stable
 *   - F is RPI set
 *   - Terminal cost P satisfies Lyapunov decrease condition
 *
 * @param prob  Initialized tube MPC problem
 * @param tol   Verification tolerance
 * @return 1 if robustly asymptotically stable, 0 otherwise
 */
int tube_mpc_verify_robust_stability(const TubeMPCProblem *prob, double tol);

/**
 * @brief Verify that terminal cost P satisfies the LQR terminal condition.
 *
 * Terminal condition for nominal MPC:
 *   (A + B K_N)^T P (A + B K_N) - P ≤ -(Q + K_N^T R K_N)
 *
 * where K_N is the terminal controller gain.
 *
 * This ensures the cost-to-go is a Lyapunov function.
 *
 * @param sys  Nominal system with terminal cost
 * @param tol  Verification tolerance
 * @return 1 if terminal condition satisfied, 0 otherwise
 */
int tube_mpc_verify_terminal_cost(const NominalSystem *sys, double tol);

/**
 * @brief Check input-to-state stability (ISS) of the tube MPC.
 *
 * ISS property: There exist β ∈ KL, γ ∈ K_inf such that:
 *   ||x_k|| ≤ β(||x_0||, k) + γ(max_j ||w_j||)
 *
 * This holds for tube-based MPC when:
 *   1. A_K is Schur-stable (guaranteed by K_anc LQR design)
 *   2. The nominal cost is a Lyapunov function
 *   3. The tube F is RPI
 *
 * @param prob  Initialized tube MPC problem
 * @param sim   Simulation result
 * @param tol   Tolerance
 * @return 1 if ISS verified, 0 otherwise
 */
int tube_mpc_verify_iss(const TubeMPCProblem *prob,
                         const TubeMPCSimulation *sim, double tol);

/* =========================================================================
 * L5: Advanced Variants
 * ========================================================================= */

/**
 * @brief Homothetic tube MPC: parameterize tube size online.
 *
 * Instead of fixed F, use F(γ_k) = γ_k · F_0 with γ_k optimized.
 * This reduces conservatism by allowing the tube to shrink as
 * the state approaches the origin.
 *
 * Optimization: min J + Σ μ γ_k  subject to tightened constraints
 * where γ_k ≥ 0 scales the tube at each prediction step.
 *
 * @param prob      Initialized problem (fixed tube)
 * @param mu        Cost weight on tube size
 * @param x_current Current state
 * @param opts      Solver options
 * @param sol       Output (gamma stored in tube_error field per step)
 * @return 0 on success
 */
int tube_mpc_homothetic_solve(const TubeMPCProblem *prob,
                               double mu,
                               const double *x_current,
                               const TubeMPCOptions *opts,
                               TubeMPCSolution *sol);

/**
 * @brief Adaptive tube MPC: update tube based on disturbance estimate.
 *
 * Estimates the actual disturbance bound ‖w‖_max online, adaptively
 * adjusts the tube size. Less conservative than fixed tube when
 * actual disturbances are smaller than worst-case bound.
 *
 * @param prob        Problem structure (tube will be updated)
 * @param w_measured  Measured/estimated disturbance at current step
 * @param opts        Options
 * @return 0 on success
 */
int tube_mpc_adaptive_update(TubeMPCProblem *prob,
                              const double *w_measured,
                              const TubeMPCOptions *opts);

/**
 * @brief Compute the region of attraction for tube MPC.
 *
 * The set of initial states x0 for which the tube MPC problem
 * is feasible and the closed-loop system converges to the tube.
 *
 * @param prob   Initialized problem
 * @param N_grid Number of grid points per dimension
 * @param RoA    Output polytope (H-rep, allocated by caller)
 * @return 0 on success
 */
int tube_mpc_region_of_attraction(const TubeMPCProblem *prob,
                                   int N_grid, PolytopeH *RoA);

#ifdef __cplusplus
}
#endif

#endif /* TUBE_MPC_CONTROLLER_H */
