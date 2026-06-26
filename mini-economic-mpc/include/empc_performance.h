/**
 * @file    empc_performance.h
 * @brief   Performance analysis for Economic MPC
 *
 * Economic MPC performance is measured differently from tracking MPC:
 * - Asymptotic average performance: (1/T) sum_{k=0}^{T-1} l(x_k, u_k)
 * - Transient performance: cumulative economic cost over finite horizon
 * - Performance vs. steady-state: comparison to optimal steady-state
 * - Suboptimality bounds: how far from optimal open-loop
 *
 * Key result (Angeli et al. 2012):
 *   lim_{T->inf} (1/T) sum_{k=0}^{T-1} l(x_k, u_k) >= l(x_s, u_s)
 *   i.e., EMPC asymptotic average is at least as good as steady-state.
 *
 * References:
 *   - Grune, Stieler (2014). Automatica 50(8):2067-2075.
 *   - Angeli, Amrit, Rawlings (2012). IEEE TAC 57(7):1615-1626.
 *   - Allan, Rawlings, Tejeda (2019). "Performance bound for
 *     economic MPC." IEEE TAC 64(9):3698-3705.
 */

#ifndef EMPC_PERFORMANCE_H
#define EMPC_PERFORMANCE_H

#include "empc_core.h"
#include "empc_dynamics.h"
#include "empc_dissipativity.h"
#include "empc_stage_cost.h"

/* ================================================================
 * L2: Performance metrics
 * ================================================================ */

/**
 * @brief EMPC performance report
 */
typedef struct {
    double   asymptotic_average;    /* limsup avg cost */
    double   steady_state_cost;     /* l(x_s, u_s) */
    double   transient_cost;        /* Total cost over first T steps */
    double   transient_cost_ss;     /* T * l(x_s, u_s) */
    double   performance_ratio;     /* transient_cost / transient_cost_ss */
    double   suboptimality_bound;   /* Upper bound on ||x_k - x_s|| */
    double   convergence_time_99;   /* Time to reach 1% of steady-state */
    double   cumulative_regret;     /* sum l(x_k,u_k) - l(x_s,u_s) */
    int      num_steps_analyzed;
} EMPCPerformanceReport;

/**
 * @brief Compute comprehensive performance report
 *
 * Simulates EMPC closed-loop and computes all performance metrics.
 * The key theoretical guarantee:
 *   asymptotic_average >= steady_state_cost  (can't beat steady-state)
 *   transient_cost can be LOWER than T * l(x_s,u_s) for economic MPC!
 *
 * This is the "transient optimality" property of EMPC:
 * economic MPC can outperform steady-state operation during transients.
 */
EMPCPerformanceReport empc_performance_analyze(const EMPCProblem *prob,
                                                const EMPCState *x0,
                                                const EMPCSteadyState *ss,
                                                int n_sim_steps);

/**
 * @brief Print performance report (human-readable summary)
 */
void empc_performance_report_print(const EMPCPerformanceReport *report);

/* ================================================================
 * L4: Performance guarantees
 * ================================================================ */

/**
 * @brief Compute suboptimality bound for EMPC
 *
 * Theorem (Allan et al. 2019):
 *   Under strict dissipativity with margin rho:
 *   ||x_k - x_s|| <= C * exp(-rho * k / 2) * ||x_0 - x_s||
 *
 * Returns the constant C based on the system and cost matrices.
 */
double empc_suboptimality_bound(const EMPCProblem *prob,
                                 const EMPCSteadyState *ss,
                                 const EMPCStorageFunction *lambda,
                                 double rho, double x0_dist);

/**
 * @brief Compute the theoretical convergence rate
 *
 * For LTI systems with quadratic cost, the closed-loop convergence
 * rate is determined by the largest eigenvalue of (A + B K_cl).
 *
 * Returns the spectral radius of the closed-loop matrix.
 */
double empc_convergence_rate_lti(const EMPCLTISystem *sys,
                                  const EMPCQuadraticCost *cost,
                                  const EMPCSteadyState *ss, int N);

/* ================================================================
 * L4: Comparison to tracking MPC
 * ================================================================ */

/**
 * @brief Compare economic MPC to tracking MPC performance
 *
 * Computes the "value of economics" ? how much better EMPC
 * performs compared to standard tracking MPC for the same system.
 *
 * Returns the relative improvement:
 *   (J_tracking - J_economic) / |J_tracking|
 */
double empc_compare_to_tracking(const EMPCProblem *prob_economic,
                                 const EMPCProblem *prob_tracking,
                                 const EMPCState *x0, int n_sim_steps);

/**
 * @brief Compute the economic MPC advantage
 *
 * EMPC advantage = total economic benefit - tracking MPC benefit
 * Positive value means EMPC outperforms tracking MPC.
 */
double empc_economic_advantage(const EMPCTrajectory *econ_traj,
                                const EMPCTrajectory *track_traj,
                                int n_steps);

/* ================================================================
 * L5: Performance-driven horizon selection
 *
 * Selecting the prediction horizon N involves a trade-off:
 * - Longer N -> better performance (closer to infinite horizon)
 * - Longer N -> higher computational cost
 *
 * This module provides tools for this trade-off analysis.
 * ================================================================ */

/**
 * @brief Find minimum horizon for performance within epsilon of infinite
 *
 * Binary search: decreases N until performance degrades by more than epsilon.
 */
int empc_minimum_effective_horizon(const EMPCProblem *prob,
                                    const EMPCState *x0,
                                    const EMPCSteadyState *ss,
                                    int N_max, double epsilon);

/**
 * @brief Performance degradation vs. horizon sweep
 *
 * Computes closed-loop performance for N = N_min, N_min+1, ..., N_max
 * and stores the performance curve.
 */
int empc_horizon_performance_sweep(const EMPCProblem *base_prob,
                                    const EMPCState *x0,
                                    const EMPCSteadyState *ss,
                                    int N_min, int N_max,
                                    double *performance_curve);

/* ================================================================
 * L7/L8: Constraint satisfaction analysis
 * ================================================================ */

/**
 * @brief Check constraint satisfaction along closed-loop trajectory
 *
 * Returns number of constraint violations and maximum violation.
 */
int empc_constraint_violation_check(const EMPCProblem *prob,
                                     const EMPCTrajectory *traj,
                                     int *num_violations,
                                     double *max_violation);

/**
 * @brief Recursive feasibility analysis
 *
 * Recursive feasibility is the property that if the OCP is feasible
 * at step k, it remains feasible at step k+1. This is crucial for
 * EMPC to not "die" during operation.
 *
 * Returns 1 if recursively feasible for all steps, 0 otherwise.
 */
int empc_recursive_feasibility_check(const EMPCProblem *prob,
                                      const EMPCState *x0,
                                      int n_steps);

#endif /* EMPC_PERFORMANCE_H */
