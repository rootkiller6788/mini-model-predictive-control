/**
 * @file mpc_qp.h
 * @brief Quadratic Programming Solvers for MPC
 *
 * Implements QP solvers for the MPC optimization problem:
 *   min_z  1/2 z' H z + f' z
 *   s.t.   A_ineq z <= b_ineq
 *
 * Reference: Nocedal & Wright -- "Numerical Optimization" (2006)
 *            Chapters 12-16: QP and constrained optimization
 *            Boyd & Vandenberghe -- "Convex Optimization" (2004)
 */

#ifndef MPC_QP_H
#define MPC_QP_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double *H;
    double *f;
    double *C;
    double *d;
    double *A_eq;
    double *b_eq;
    double *x_lb;
    double *x_ub;
    int     n;
    int     m;
    int     p;
} mpc_qp_problem_t;

typedef struct {
    double *x;
    double *lambda;
    double  obj;
    int     iterations;
    int     feasible;
    int     status;
} mpc_qp_result_t;

typedef struct {
    int     max_iter;
    double  tol;
    int     verbose;
    int     warm_start;
    double *x_init;
} mpc_qp_config_t;

/* Problem management */
mpc_qp_problem_t* mpc_qp_create(int n, int m, int p);
void mpc_qp_free(mpc_qp_problem_t *qp);
mpc_qp_result_t* mpc_qp_result_create(int n, int m);
void mpc_qp_result_free(mpc_qp_result_t *result);
mpc_qp_config_t* mpc_qp_config_create(void);
void mpc_qp_config_free(mpc_qp_config_t *config);

/* Active-set QP solver for strictly convex QP (H >> 0).
 * Finite termination guaranteed. Implements primal active-set method.
 * Complexity: O((n+m)^3) worst-case per iteration.
 * Reference: Nocedal & Wright section 16.5
 * Course: Stanford EE363, CMU 24-654, Princeton MAE 546 */
int mpc_qp_active_set(const mpc_qp_problem_t *qp,
                       const mpc_qp_config_t *config,
                       mpc_qp_result_t *result);

/* Interior-point QP solver (Mehrotra predictor-corrector).
 * Primal-dual method with logarithmic barrier.
 * Complexity: O((n+m)^3) per iteration, O(log(1/eps)) iterations.
 * Reference: Nocedal & Wright section 16.7, Mehrotra (1992)
 * Course: Stanford EE364, Cambridge 4F3, Oxford B4 */
int mpc_qp_interior_point(const mpc_qp_problem_t *qp,
                           const mpc_qp_config_t *config,
                           mpc_qp_result_t *result);

/* Hildreth's QP algorithm -- iterative dual method.
 * Simple, robust, for embedded MPC. Guaranteed convergence for SPD H.
 * Reference: Hildreth (1957), Luenberger (1973)
 * Course: CMU 24-677, ETH 227-0216 */
int mpc_qp_hildreth(const mpc_qp_problem_t *qp,
                     const mpc_qp_config_t *config,
                     mpc_qp_result_t *result);

/* Gradient projection for box-constrained QP.
 * Reference: Bertsekas (1999) "Nonlinear Programming"
 * Course: MIT 6.832, Caltech CDS110 */
int mpc_qp_gradient_projection(const mpc_qp_problem_t *qp,
                                const mpc_qp_config_t *config,
                                mpc_qp_result_t *result);

/* Utility: check if matrix is symmetric positive definite */
int mpc_qp_is_spd(const double *H, int n);

/* Utility: solve Ax=b via Cholesky for SPD A */
int mpc_qp_cholesky_solve(double *A, double *b, int n);

/* Utility: unconstrained QP solution x* = -H^{-1} g */
int mpc_qp_unconstrained_solve(const double *H, const double *g,
                                double *x_out, int n);

/* Utility: compute dual QP objective */
double mpc_qp_dual_objective(const mpc_qp_problem_t *qp,
                              const mpc_qp_result_t *result);

/* Verify KKT optimality conditions */
int mpc_qp_check_kkt(const mpc_qp_problem_t *qp,
                      const mpc_qp_result_t *result, double tol);

#ifdef __cplusplus
}
#endif

#endif /* MPC_QP_H */
