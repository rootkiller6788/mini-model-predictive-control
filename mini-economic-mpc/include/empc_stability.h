/**
 * @file    empc_stability.h
 * @brief   Stability analysis for Economic MPC
 *
 * Standard MPC stability theory (Mayne et al. 2000) relies on
 * the cost being positive definite w.r.t. the target. Economic MPC
 * does NOT satisfy this (cost can be negative for profit).
 *
 * Two main approaches for EMPC stability:
 * 1. Dissipativity-based: Use rotated cost (Angeli et al. 2012)
 * 2. Terminal cost/constraint design: Construct V_f s.t. V_f(x) + l(x,u)
 *    satisfies the standard Lyapunov decrease condition
 *
 * This module implements stability verification for both approaches.
 *
 * References:
 *   - Mayne, Rawlings, Rao, Scokaert (2000). "Constrained MPC:
 *     Stability and optimality." Automatica 36(6):789-814.
 *   - Diehl, Amrit, Rawlings (2011). "A Lyapunov function for
 *     economic optimizing MPC." IEEE TAC 56(3):703-707.
 *   - Grune, Pannek (2017). Nonlinear MPC: Theory and Algorithms.
 *     Springer.
 */

#ifndef EMPC_STABILITY_H
#define EMPC_STABILITY_H

#include "empc_core.h"
#include "empc_dissipativity.h"

/* ================================================================
 * L2: Stability concepts for EMPC
 * ================================================================ */

/**
 * @brief EMPC closed-loop stability status
 */
typedef enum {
    EMPC_STABLE_ASYMPTOTIC   = 0,   /* Asymptotically stable */
    EMPC_STABLE_EXPONENTIAL  = 1,   /* Exponentially stable */
    EMPC_STABLE_PRACTICAL    = 2,   /* Practically stable (bounded region) */
    EMPC_STABLE_INPUT_OUTPUT = 3,   /* Input-output stable */
    EMPC_UNSTABLE            = 4,   /* Unstable / diverging */
    EMPC_STABILITY_UNKNOWN   = 5    /* Insufficient data to determine */
} EMPCStabilityStatus;

/**
 * @brief Lyapunov function for EMPC closed-loop
 *
 * V(x) = V_N^*(x) (the optimal value function)
 * The standard MPC Lyapunov argument:
 *   V(x_{k+1}) - V(x_k) <= -l(x_k, u_k^*) + l(x_s, u_s)
 * For EMPC, this requires l to be positive definite w.r.t. (x_s, u_s),
 * which is NOT guaranteed for economic objectives.
 *
 * The dissipativity-based Lyapunov function uses rotated cost:
 *   V_rot(x) = V_N^*(x) - N * l(x_s, u_s) + lambda(x)
 */
typedef struct {
    int              nx;
    double           S[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
    double           x_s[EMPC_MAX_STATE_DIM];
    int              is_rotated;     /* 1 = rotated Lyapunov function */
    EMPCStorageFunction storage;     /* Storage function for rotation */
    double           decrease_rate;  /* Estimated Lyapunov decrease */
    int              verified;       /* 1 = verified as Lyapunov */
} EMPCLyapunovFunction;

/**
 * @brief Initialize Lyapunov function from optimal value function estimate
 */
int empc_lyapunov_init(EMPCLyapunovFunction *lyap, int nx,
                        const double *x_s, int is_rotated);

/**
 * @brief Evaluate Lyapunov function at state x
 */
double empc_lyapunov_eval(const EMPCLyapunovFunction *lyap, const double *x);

/**
 * @brief Compute Lyapunov decrease: V(f(x,u)) - V(x) + l(x,u) - l(x_s,u_s)
 *
 * If this is <= -alpha * |x - x_s|^2 for alpha > 0, then the closed-loop
 * is asymptotically stable at x_s (via the standard MPC Lyapunov argument).
 */
double empc_lyapunov_decrease(const EMPCLyapunovFunction *lyap,
                               const EMPCProblem *prob,
                               const double *x, const double *u,
                               const EMPCSteadyState *ss);

/* ================================================================
 * L4: EMPC Stability Theorem (Diehl et al. 2011)
 *
 * THEOREM: If the system is strictly dissipative with storage lambda,
 * and V_f is a Lyapunov function for the rotated system, then the
 * closed-loop EMPC is asymptotically stable at (x_s, u_s).
 *
 * This is verified empirically by empc_stability_analysis().
 * ================================================================ */

/**
 * @brief Comprehensive EMPC closed-loop stability analysis
 *
 * Tests:
 * 1. Feasibility: is the OCP feasible at each step?
 * 2. Cost decrease: does the optimal cost decrease monotonically?
 * 3. State convergence: does x_k -> x_s?
 * 4. Lyapunov condition: V(x_{k+1}) - V(x_k) <= -alpha * |x_k - x_s|^2?
 *
 * @param prob       EMPC problem
 * @param x0         Initial state
 * @param ss         Target steady-state
 * @param n_steps    Number of closed-loop steps to simulate
 * @param result_out Detailed stability report
 * @return EMPCStabilityStatus
 */
EMPCStabilityStatus empc_stability_analysis(const EMPCProblem *prob,
                                              const EMPCState *x0,
                                              const EMPCSteadyState *ss,
                                              int n_steps,
                                              void *result_out);

/**
 * @brief Estimate region of attraction via sampling
 *
 * Randomly samples initial states around x_s and checks
 * whether the closed-loop converges to x_s.
 *
 * @param prob        EMPC problem
 * @param ss          Steady-state
 * @param radius_max  Maximum perturbation radius
 * @param n_samples   Number of random samples
 * @return Fraction of samples that converge (0.0 to 1.0)
 */
double empc_region_of_attraction_estimate(const EMPCProblem *prob,
                                           const EMPCSteadyState *ss,
                                           double radius_max,
                                           int n_samples);

/**
 * @brief Compute the stability margin (max perturbation that still converges)
 */
double empc_stability_margin(const EMPCProblem *prob,
                              const EMPCSteadyState *ss,
                              int n_directions, double max_radius);

/* ================================================================
 * L4/L8: Incremental stability and contraction analysis
 *
 * For EMPC, incremental stability ensures that trajectories
 * from different initial conditions converge to each other.
 * This is stronger than Lyapunov stability and useful for
 * robust EMPC design.
 * ================================================================ */

/**
 * @brief Check incremental stability of EMPC closed-loop
 *
 * Simulates two trajectories from nearby initial conditions
 * and checks if ||x_k^1 - x_k^2|| -> 0 monotonically.
 *
 * Returns the contraction rate (largest eigenvalue of the
 * closed-loop Jacobian).
 */
double empc_incremental_contraction_rate(const EMPCProblem *prob,
                                          const EMPCSteadyState *ss,
                                          double perturbation);

/**
 * @brief Compute the maximum Lyapunov exponent for EMPC closed-loop
 *
 * lambda_max = lim_{k->inf} (1/k) * log(||delta x_k|| / ||delta x_0||)
 * lambda_max < 0 => exponential stability of the closed-loop.
 */
double empc_max_lyapunov_exponent(const EMPCProblem *prob,
                                   const EMPCSteadyState *ss,
                                   int n_steps, double perturbation);

#endif /* EMPC_STABILITY_H */
