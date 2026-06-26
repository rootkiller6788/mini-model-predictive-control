/**
 * @file rti_scheme.h
 * @brief Real-Time Iteration (RTI) main algorithm.
 *
 * L2 Core Concepts: Two-phase decomposition, warm-start, shift strategy.
 * L4 Fundamental Laws: Nominal stability of RTI scheme, contraction.
 * L5 Algorithms: Full RTI loop, feedback step, trajectory shift.
 *
 * Reference: Diehl et al. (2002, 2005); Gros et al. (2020).
 *
 * The RTI scheme performs one SQP iteration per sampling instant:
 *
 *   Preparation phase (between samples):
 *     1. Linearize NLP around current trajectory guess
 *     2. Form QP subproblem
 *     3. Condense (state elimination)
 *     4. Factorize condensed Hessian / KKT matrix
 *
 *   Feedback phase (as soon as x0 measurement arrives):
 *     1. Update QP RHS with measured x0
 *     2. Solve condensed QP (one active-set solve, or factor solve)
 *     3. Recover full step: dx = S*du + e
 *     4. Apply step: traj += alpha * [dx; du]
 *     5. Send first control u0 to plant
 *     6. Shift trajectory for next preparation
 *
 * Nominal Stability (Diehl et al., 2005):
 *   If the NLP has sufficient regularity (LICQ, SOSC, quadratic
 *   convergence) and the sampling time is short enough (contraction
 *   of the dynamics between samples is bounded), then the RTI scheme
 *   is locally asymptotically stable.
 */
#ifndef RTI_SCHEME_H
#define RTI_SCHEME_H
#include "rti_types.h"
#include "rti_multiple_shooting.h"

/* ---- RTI main loop (L5) ---- */

/**
 * @brief Initialize RTI solver with initial trajectory guess.
 *
 * Sets up the solver state, allocates QP structures, and copies
 * the initial trajectory as warm-start.
 *
 * @param solver     allocated solver
 * @param x_init     initial state trajectory ((N+1)*nx)
 * @param u_init     initial control trajectory (N*nu)
 * @return 0 on success
 */
int rti_init(rti_solver_t *solver, const double *x_init, const double *u_init);

/**
 * @brief Full preparation phase (L5: done between samples).
 *
 * Linearizes around current trajectory, forms QP, condenses, factorizes.
 * The solver->phase transitions from IDLE to PREPARATION to DONE.
 *
 * @param solver  RTI solver
 * @param f       ODE RHS callback
 * @param jac     analytic Jacobian callback (NULL for finite differences)
 * @param p       model parameters
 * @param M       integration sub-steps per interval
 * @return 0 on success
 */
int rti_preparation(rti_solver_t *solver, rti_ode_fun_t f,
                     rti_jac_fun_t jac, const double *p, int M);

/**
 * @brief Feedback phase (L5: done after measurement arrives).
 *
 * Takes the measured x0, updates QP RHS, solves condensed QP,
 * recovers full step, updates trajectory, and returns u0.
 *
 * @param solver   RTI solver
 * @param x0_meas  measured current state (nx)
 * @param u0_out   output: control to apply (nu)
 * @return 0 on success, -1 on QP failure
 */
int rti_feedback(rti_solver_t *solver, const double *x0_meas,
                  double *u0_out);

/**
 * @brief Shift trajectory for receding horizon (L2: shift strategy).
 *
 * After applying u0, shift the trajectory by one step:
 *   x_k := x_{k+1}  for k=0..N-1
 *   u_k := u_{k+1}  for k=0..N-2
 *   x_N := x_N  (keep terminal state)
 *   u_{N-1} := u_{N-2}  (simple extension)
 *
 * This provides a warm-start for the next preparation phase.
 *
 * @param solver  RTI solver
 */
void rti_shift_trajectory(rti_solver_t *solver);

/* ---- RTI convergence and monitoring (L2+L4) ---- */

/**
 * @brief Check RTI contraction condition.
 *
 * For RTI stability, we need:
 *   ||dz_{k+1}|| <= kappa * ||dz_k|| + gamma * ||w_k||
 * where dz is the SQP step, w is the measurement noise, and
 * kappa < 1 is the contraction rate.
 *
 * This function estimates kappa from two consecutive steps.
 *
 * @param dz_prev  previous SQP step norm
 * @param dz_curr  current SQP step norm
 * @return estimated contraction rate (should be < 1 for stability)
 */
double rti_contraction_rate(double dz_prev, double dz_curr);

/**
 * @brief Compute the RTI suboptimality measure.
 *
 * At each sampling instant, RTI performs only one SQP iteration,
 * so the solution is not fully converged. The suboptimality is
 * measured as the KKT residual norm of the NLP.
 *
 * @param solver  RTI solver
 * @return max KKT residual
 */
double rti_suboptimality(const rti_solver_t *solver);

/* ---- RTI with varying parameters (L5) ---- */

/**
 * @brief Update reference trajectory for changing setpoint.
 *
 * In many applications, the reference changes online.
 * This updates x_ref, u_ref, triggering a new linearization.
 *
 * @param solver  RTI solver
 * @param x_ref   new state reference ((N+1)*nx)
 * @param u_ref   new control reference (N*nu)
 * @return 0 on success
 */
int rti_update_reference(rti_solver_t *solver, const double *x_ref,
                          const double *u_ref);

/**
 * @brief RTI with arrival cost update for state estimation.
 *
 * In output-feedback RTI (moving horizon estimation + NMPC),
 * the initial state cost (arrival cost) is updated from the estimator.
 *
 * @param solver   RTI solver
 * @param P0       arrival cost matrix (nx x nx, positive definite)
 * @param x0_est   estimated initial state (nx)
 * @return 0 on success
 */
int rti_set_arrival_cost(rti_solver_t *solver, const double *P0,
                          const double *x0_est);

#endif
