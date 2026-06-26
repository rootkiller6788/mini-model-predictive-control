/**
 * @file rti_qp_solver.h
 * @brief Quadratic Programming solver for RTI scheme.
 *
 * L5 Algorithms: Active-set QP, null-space method, range-space method,
 *     projected gradient, hot-starting, KKT factorization.
 * L4 Theorems: KKT optimality conditions, convex QP guarantees.
 *
 * Two main approaches:
 *   - Range-space: form dense Hessian (good for condensed QP, nv small)
 *   - Null-space:  work in reduced space (good for many constraints)
 */
#ifndef RTI_QP_SOLVER_H
#define RTI_QP_SOLVER_H
#include "rti_types.h"

/* ---- QP solution status ---- */
typedef enum {
    RTI_QP_OPTIMAL = 0,
    RTI_QP_MAX_ITER = 1,
    RTI_QP_INFEASIBLE = 2,
    RTI_QP_UNBOUNDED = 3,
    RTI_QP_NUMERICAL_ERROR = 4
} rti_qp_status_t;

/* ---- Active-set QP solver (L5) ---- */
/**
 * Solve QP: min 0.5 x'Hx + g'x s.t. lb <= Cx <= ub, A_eq x = b_eq.
 * Uses primal active-set method with null-space steps.
 * KKT conditions checked at convergence.
 * Complexity: O(n^3) worst-case, typically O(n_active * n^2).
 * @return status code
 */
rti_qp_status_t rti_qp_active_set(rti_qp_t *qp);

/* ---- Interior-point QP solver (L5) ---- */
/**
 * Solve QP via Mehrotra predictor-corrector interior-point method.
 * Complexity: O(n^3) per iteration, typically ~10-30 iterations.
 * Better for large problems where active-set combinatorics explode.
 * @return status code
 */
rti_qp_status_t rti_qp_interior_point(rti_qp_t *qp);

/* ---- Condensed QP solver (L5) ---- */
/**
 * Solve condensed QP: min 0.5 du'Hc du + gc'du s.t. dc_lb <= Cc*du <= dc_ub.
 * Uses range-space active-set: eliminate equalities directly, handle bounds.
 * @param cqp  condensed QP problem; solution overwrites cqp->gc (the step du)
 * @return status code
 */
rti_qp_status_t rti_qp_condensed_solve(rti_condensed_qp_t *cqp);

/* ---- KKT system assembly and factorization (L3+L4) ---- */
/**
 * Assemble the KKT matrix for a QP:
 *   [ H   C_act' ]
 *   [ C_act   0   ]
 * where C_act are the active constraint rows.
 * Performs LU factorization with partial pivoting.
 * @param kkt  KKT system struct
 * @param H    Hessian (n x n, row-major)
 * @param C    constraint Jacobian (m x n, row-major)
 * @param active  boolean array: active[i]=1 if constraint i active
 * @param n    number of primal variables
 * @param m    number of inequality constraints
 * @param neq  number of equality constraints (always active)
 * @return 0 on success, -1 on singular KKT
 */
int rti_assemble_factorize_kkt(rti_kkt_system_t *kkt, const double *H,
                                const double *C, const int *active,
                                int n, int m, int neq);

/**
 * Solve KKT system after factorization: forward/back substitution.
 * @param kkt  factorized KKT system (output overwrites kkt->sol)
 * @return 0 on success
 */
int rti_kkt_solve(rti_kkt_system_t *kkt);

/* ---- KKT optimality check (L4) ---- */
/**
 * Check KKT conditions for QP.
 * Returns max(L_inf(stat), L_inf(feas_eq), L_inf(feas_in), comp).
 * @param qp  QP with solution in dz, lam_eq, lam_in
 * @return max violation (should be < tol at optimum)
 */
double rti_check_kkt(const rti_qp_t *qp);

/* ---- Cholesky factorization for positive-definite H (L5) ---- */
/**
 * Cholesky factorization H = L*L' (in-place, lower triangular stored).
 * H must be symmetric positive definite.
 * @param H  n x n matrix (row-major), overwritten by Cholesky factor L
 * @param n  dimension
 * @return 0 on success, -1 if H not positive definite
 */
int rti_cholesky(double *H, int n);

/**
 * Solve L*L'*x = b after Cholesky factorization.
 * @param L  Cholesky factor (lower triangular, row-major)
 * @param b  right-hand side, overwritten by solution
 * @param n  dimension
 */
void rti_cholesky_solve(const double *L, double *b, int n);

/* ---- Hot-start helpers (L2: warm-start reuse) ---- */
/**
 * Compute initial active set guess from previous solution.
 * If lam_in[i] > tol, constraint i was active -> start with it active.
 */
void rti_active_set_guess(const double *lam_in, int nin, double tol, int *active);

#endif
