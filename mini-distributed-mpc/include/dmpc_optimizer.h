#ifndef DMPC_OPTIMIZER_H
#define DMPC_OPTIMIZER_H
#include "dmpc_core.h"

/* ==============================================================
 * DMPC Optimizer — Quadratic Programming Solver
 *
 * Each local MPC subproblem reduces to a Quadratic Program (QP):
 *
 *   min  0.5 * z' * H * z + g' * z
 *   s.t. A_ineq * z <= b_ineq
 *        A_eq * z == b_eq
 *        lb <= z <= ub
 *
 * where z = [U_i; epsilon] (decision variables + slack).
 *
 * Methods implemented:
 *   1. Active-Set Method (Goldfarb-Idnani dual)
 *      Reference: Goldfarb & Idnani (1983), "A numerically stable dual
 *      method for solving strictly convex quadratic programs", Math Prog.
 *   2. Projected Gradient Descent (basic fallback)
 *      Reference: Bertsekas (1999), "Nonlinear Programming", 2nd ed.
 *   3. Interior-Point (Mehrotra predictor-corrector)
 *      Reference: Mehrotra (1992), "On the implementation of a primal-dual
 *      interior point method", SIAM J. Optimization.
 *
 * Warm-start: active set from previous timestep reused.
 *
 * Companion source: dmpc_optimizer_qp.c
 * ============================================================== */

#define DMPC_QP_MAX_ITER      2000
#define DMPC_QP_TOL           1e-8
#define DMPC_QP_MAX_VARS      2048
#define DMPC_QP_MAX_CONSTRAINTS 4096

/* ── QP Problem Definition ─────────────────────────────── */

typedef enum {
    DMPC_QP_ACTIVE_SET,
    DMPC_QP_PROJECTED_GRADIENT,
    DMPC_QP_INTERIOR_POINT
} DmpcQPSolverType;

/** QP: min 0.5*z'*H*z + g'*z  s.t. A*z <= b, Aeq*z = beq, lb <= z <= ub */
typedef struct {
    /* Problem data */
    DmpcMatrix* H;       /* n x n  Hessian (symmetric positive definite) */
    DmpcMatrix* g;       /* n x 1  linear gradient term */
    DmpcMatrix* A;       /* m x n  inequality constraint matrix */
    DmpcMatrix* b;       /* m x 1  inequality upper bounds */
    DmpcMatrix* Aeq;     /* p x n  equality constraint matrix */
    DmpcMatrix* beq;     /* p x 1  equality constraint values */
    DmpcMatrix* lb;      /* n x 1  variable lower bounds */
    DmpcMatrix* ub;      /* n x 1  variable upper bounds */

    int n_vars;          /* number of decision variables */
    int n_ineq;          /* number of inequality constraints */
    int n_eq;            /* number of equality constraints */

    /* Cholesky factor of H for fast solves: H = L * L' */
    DmpcMatrix* L;       /* lower triangular Cholesky factor */

    DmpcQPSolverType solver_type;
} DmpcQP;

/** Result of QP solve */
typedef struct {
    DmpcMatrix* z_opt;   /* n_vars x 1  optimal solution */
    DmpcMatrix* lambda;  /* n_ineq x 1  inequality multipliers */
    DmpcMatrix* nu;      /* n_eq x 1    equality multipliers */
    double      f_opt;   /* optimal objective value */
    int         iterations;
    bool        converged;
    double      kkt_error; /* KKT residual norm */
} DmpcQPResult;

/* ── QP Construction from DMPC ─────────────────────────── */

/**
 * Build the condensed QP for a single agent.
 *
 * The MPC problem over horizon N:
 *   X = M*x0 + C*U   (state prediction, M = observability-like matrix)
 *   J = U'*H*U + (x0'*G1 + X_ref'*G2)*U + constant
 *
 * where U = [u(0); u(1); ...; u(N-1)]  ∈ R^{m*N}.
 *
 * Inputs:
 *   agent          — agent with dynamics, cost, constraints
 *   neighbor_states — predicted state trajectories of neighbors
 *                      (NULL if no coupling or using previous iteration)
 * Outputs:
 *   qp             — constructed QP (caller allocates via dmpc_qp_alloc)
 *   prediction_matrices — M, C matrices for later use
 */
typedef struct {
    DmpcMatrix* M;     /* n*(N+1) x n  maps x0 → X */
    DmpcMatrix* C;     /* n*(N+1) x m*N  maps U → X contribution */
    DmpcMatrix* H_condensed;  /* m*N x m*N  Hessian for U */
    DmpcMatrix* g_condensed;  /* m*N x 1      gradient for U */
} DmpcCondensedQP;

/* ── QP Solver API ─────────────────────────────────────── */

DmpcQP*       dmpc_qp_alloc(int n_vars, int n_ineq, int n_eq);
void          dmpc_qp_free(DmpcQP* qp);
DmpcQPResult* dmpc_qp_result_alloc(int n_vars, int n_ineq, int n_eq);
void          dmpc_qp_result_free(DmpcQPResult* res);
void          dmpc_qp_set_active_set_solver(DmpcQP* qp);
void          dmpc_qp_set_interior_point_solver(DmpcQP* qp);
void          dmpc_qp_set_projected_gradient_solver(DmpcQP* qp);

/* Main solve function — dispatches to chosen solver */
DmpcQPResult* dmpc_qp_solve(DmpcQP* qp);

/* Individual solver implementations */
DmpcQPResult* dmpc_qp_solve_active_set(const DmpcQP* qp);
DmpcQPResult* dmpc_qp_solve_interior_point(const DmpcQP* qp);
DmpcQPResult* dmpc_qp_solve_projected_gradient(const DmpcQP* qp);

/* ── Cholesky Factorization ────────────────────────────── */

/**
 * Compute lower-triangular Cholesky factor L such that H = L * L'.
 * H must be symmetric positive definite.
 * Returns 0 on success, -1 if H is not SPD.
 * Reference: Golub & Van Loan (2013), "Matrix Computations", 4th ed., §4.2
 */
int dmpc_cholesky_decompose(const DmpcMatrix* H, DmpcMatrix* L);

/** Solve L*y = b (forward substitution), L lower triangular */
void dmpc_cholesky_forward_solve(const DmpcMatrix* L, const DmpcMatrix* b, DmpcMatrix* y);

/** Solve L'*x = y (backward substitution), L' upper triangular */
void dmpc_cholesky_backward_solve(const DmpcMatrix* L, const DmpcMatrix* y, DmpcMatrix* x);

/* ── Prediction Matrices Construction ──────────────────── */

/**
 * Build M and C for a single agent's prediction.
 *
 * M: maps initial state x0 to predicted state sequence X
 *    M = [I; A; A^2; ...; A^N]   (n*(N+1) x n)
 *
 * C: maps input sequence U to predicted state sequence contribution
 *    C[i,j] = A^{i-j-1}*B for i > j, else 0   (n*(N+1) x m*N)
 */
void dmpc_build_prediction_matrices(const DmpcAgent* agent,
                                     DmpcMatrix* M, DmpcMatrix* C);

/**
 * Build QP Hessian and gradient from prediction matrices and cost weights.
 * For tracking MPC:
 *   H = C' * Q_bar * C + R_bar        (m*N x m*N)
 *   g = C' * Q_bar * M * x0 - C' * Q_bar * X_ref  (m*N x 1)
 *
 * where Q_bar = blkdiag(Q, Q, ..., Q, P) and R_bar = blkdiag(R, ..., R).
 */
void dmpc_build_qp_hessian(const DmpcMatrix* C, const DmpcMatrix* Q_bar,
                            const DmpcMatrix* R_bar, DmpcMatrix* H);
void dmpc_build_qp_gradient(const DmpcMatrix* C, const DmpcMatrix* Q_bar,
                             const DmpcMatrix* M, const DmpcMatrix* x0,
                             const DmpcMatrix* X_ref, DmpcMatrix* g);

/**
 * Build constraint matrices for box constraints on horizon:
 *   x_min <= x(t) <= x_max,  u_min <= u(t) <= u_max
 * Expressed as A*z <= b where z = [u(0);...;u(N-1)].
 */
void dmpc_build_state_constraints(const DmpcMatrix* M, const DmpcMatrix* C,
                                   const DmpcMatrix* x0,
                                   const DmpcMatrix* x_min, const DmpcMatrix* x_max,
                                   DmpcMatrix* A_state, DmpcMatrix* b_state);

void dmpc_build_input_constraints(const DmpcAgent* agent,
                                   DmpcMatrix* A_input, DmpcMatrix* b_input);

/* ── KKT System Solver ─────────────────────────────────── */

/** Solve KKT system for equality-constrained QP using null-space method.
 *  Reference: Nocedal & Wright (2006), "Numerical Optimization", Ch. 16 */
bool dmpc_solve_kkt_system(const DmpcMatrix* H, const DmpcMatrix* g,
                            const DmpcMatrix* Aeq, const DmpcMatrix* beq,
                            DmpcMatrix* z, DmpcMatrix* nu);

/* ── Line Search ───────────────────────────────────────── */

/** Backtracking line search for projected gradient method.
 *  Ensures sufficient decrease (Armijo condition).
 *  Returns step size alpha in (0, 1]. */
double dmpc_backtracking_line_search(const DmpcMatrix* H, const DmpcMatrix* g,
                                      const DmpcMatrix* z, const DmpcMatrix* dz,
                                      const DmpcMatrix* lb, const DmpcMatrix* ub,
                                      double alpha_max, double beta, double sigma);

/* ── Optimality Verification ───────────────────────────── */

/** Compute KKT residual norm for solution verification */
double dmpc_qp_kkt_residual(const DmpcQP* qp, const DmpcQPResult* res);

/** Check if a point satisfies all constraints within tolerance */
bool dmpc_qp_check_feasibility(const DmpcQP* qp, const DmpcMatrix* z);

/** Compute the duality gap */
double dmpc_qp_duality_gap(const DmpcQP* qp, const DmpcQPResult* res);

#endif /* DMPC_OPTIMIZER_H */
