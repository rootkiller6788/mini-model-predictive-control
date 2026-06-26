/**
 * @file rti_sensitivity.h
 * @brief Sensitivity computation for QP update in RTI feedback phase.
 *
 * L4 Fundamental Laws: Robinson Implicit Function Theorem, KKT sensitivity.
 * L5 Algorithms: Factorization reuse, RHS update, QP warm-start.
 *
 * The key insight of RTI: the KKT matrix M at the linearization point
 * is factorized once during preparation. In the feedback phase, only
 * the RHS changes (due to new x0 measurement), so we solve
 *   M * dz_new = rhs_new
 * using the existing factorization ¡ª a cheap forward/back substitution.
 */
#ifndef RTI_SENSITIVITY_H
#define RTI_SENSITIVITY_H
#include "rti_types.h"

/* ---- QP sensitivity to initial state (L4) ---- */

/**
 * @brief Compute KKT matrix factorization for the current QP.
 *
 * Assembles the equality-constrained QP KKT:
 *   M = [ H  A' ]
 *       [ A   0  ]
 * Performs LU factorization in-place.
 *
 * @param sens  sensitivity struct to fill
 * @param H     Hessian (nz x nz)
 * @param A     equality Jacobian (neq x nz)
 * @param nz    primal dimension
 * @param neq   equality constraint count
 * @return 0 on success, -1 on singular matrix
 */
int rti_sensitivity_factorize(rti_sensitivity_t *sens, const double *H,
                               const double *A, int nz, int neq);

/**
 * @brief Update gradient contribution to QP solution.
 *
 * Computes rhs_g = -M^{-1} * g using the factorized M.
 * This is the contribution of the gradient term.
 *
 * @param sens  sensitivity struct with factorized M
 * @param g     gradient vector (nz)
 * @return 0 on success
 */
int rti_sensitivity_update_gradient(rti_sensitivity_t *sens, const double *g);

/**
 * @brief Update constraint contribution to QP solution.
 *
 * Computes rhs_b = -M^{-1} * b_rhs using the factorized M,
 * where b_rhs = [b; 0] (b is the equality residual, padded with zeros).
 *
 * @param sens  sensitivity struct with factorized M
 * @param b     equality constraint residual (neq)
 * @return 0 on success
 */
int rti_sensitivity_update_constraint(rti_sensitivity_t *sens, const double *b);

/**
 * @brief Compute QP solution from sensitivity components.
 *
 * dz = rhs_g + rhs_b  (linear superposition for equality-constrained QP)
 *
 * For the full inequality-constrained QP, the active set may change
 * with the new x0. RTI handles this by either:
 *   (a) fixing the active set from preparation (fast, may be suboptimal)
 *   (b) re-solving the condensed QP with inequality (robust, slightly slower)
 *
 * @param sens    sensitivity struct
 * @param dz_out  output: solution step (nz)
 */
void rti_sensitivity_compute_dz(const rti_sensitivity_t *sens, double *dz_out);

/* ---- Sensitivity to parameter p (L4: Robinson's theorem) ---- */

/**
 * @brief Compute solution sensitivity d(dz)/dp for a parameter p.
 *
 * Robinson's Implicit Function Theorem (1980):
 * If the KKT conditions F(z, p) = 0 hold at (z*, p0) with
 * dF/dz nonsingular (LICQ + SOSC), then near p0 there exists
 * a unique C^1 function z(p) with F(z(p), p) = 0 and:
 *   dz/dp = -(dF/dz)^{-1} * (dF/dp)
 *
 * This routine computes dz/dp for p = x0 (initial state).
 *
 * @param sens      factorized KKT matrix M = dF/dz
 * @param dFdp      derivative of KKT residual w.r.t. p  (nz+neq x np)
 * @param np        number of parameters (= nx for x0)
 * @param nz, neq   dimensions
 * @param dz_dp_out output: dz/dp matrix (nz x np, row-major)
 * @return 0 on success
 */
int rti_sensitivity_dzdp(const rti_sensitivity_t *sens, const double *dFdp,
                          int np, int nz, int neq, double *dz_dp_out);

/**
 * @brief Solve linear system with factorized M: M * x = b.
 * Direct forward/back substitution using LU factors.
 * @param sens  with factorized M
 * @param b     RHS, overwritten by solution
 * @return 0 on success
 */
int rti_sensitivity_solve(rti_sensitivity_t *sens, double *b);

/* ---- Preparation-phase API (L2) ---- */

/**
 * @brief Full preparation step: form QP, condense, factorize.
 *
 * Given the current trajectory guess and model data, this:
 * 1. Linearizes dynamics and constraints around trajectory
 * 2. Forms the full-space QP subproblem
 * 3. Condenses (eliminates dx) if config.condense == 1
 * 4. Factorizes the condensed Hessian or KKT matrix
 *
 * This is the expensive part, done between sampling instants.
 *
 * @param solver  RTI solver state
 * @param Q_diag  state cost diagonal (nx)
 * @param R_diag  control cost diagonal (nu)
 * @param P_diag  terminal cost diagonal (nx)
 * @param x_ref   state reference trajectory ((N+1)*nx)
 * @param u_ref   control reference trajectory (N*nu)
 * @param A       dynamics Jacobians (N * nx * nx)
 * @param B       dynamics Jacobians (N * nx * nu)
 * @param r       continuity residuals (N * nx)
 * @param user    user data for callbacks
 * @return 0 on success
 */
int rti_preparation_step(rti_solver_t *solver,
                          const double *Q_diag, const double *R_diag,
                          const double *P_diag, const double *x_ref,
                          const double *u_ref, const double *A,
                          const double *B, const double *r,
                          void *user);

#endif
