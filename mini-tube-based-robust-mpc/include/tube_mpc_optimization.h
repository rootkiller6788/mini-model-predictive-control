/**
 * @file tube_mpc_optimization.h
 * @brief QP Solver and MPC Optimization — L5 Algorithms/Methods
 *
 * Knowledge coverage:
 *   L5: Active-set QP solver, condensed MPC formulation, sparse MPC,
 *       warm-start strategies, interior-point QP, gradient projection
 *   L3: Quadratic programming structure, KKT conditions, null-space method
 *   L4: Optimality conditions, primal-dual feasibility
 *
 * References:
 *   Nocedal, J. & Wright, S. J. (2006). "Numerical Optimization," 2nd ed.
 *   Springer. Chapters 16-17 (Quadratic Programming).
 *
 *   Boyd, S. & Vandenberghe, L. (2004). "Convex Optimization."
 *   Cambridge University Press. Chapters 4-5.
 *
 *   Ferreau, H. J. et al. (2014). "qpOASES: A parametric active-set
 *   algorithm for quadratic programming." MPC, 6(4):327-363.
 *
 * Nine-school course alignment:
 *   MIT 6.255 Optimization Methods — QP algorithms
 *   Stanford AA222 Engineering Optimization — Constrained QP
 *   Berkeley EE227A Convex Optimization — QP and MPC
 *   CMU 18-779 Optimization — Active-set methods
 *   Princeton MAE 509 Optimization — Quadratic programming
 *   Caltech CDS201 Optimization — Constrained optimization
 *   Cambridge 4F3 Predictive Control — MPC as QP
 *   Oxford B4 Predictive Control — Numerical MPC
 *   ETH 227-0216 Model Predictive Control — QP solving
 */

#ifndef TUBE_MPC_OPTIMIZATION_H
#define TUBE_MPC_OPTIMIZATION_H

#include "tube_mpc_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * L3+L5: Quadratic Programming Structures and Solver
 * ========================================================================= */

/**
 * @brief Quadratic Program specification.
 *
 * Standard form:
 *   minimize    (1/2) z^T H z + g^T z
 *   subject to  A_ineq z ≤ b_ineq
 *               A_eq z = b_eq
 */
typedef struct {
    int      n;           /**< Number of decision variables */
    int      m_ineq;      /**< Number of inequality constraints */
    int      m_eq;        /**< Number of equality constraints */
    double  *H;           /**< Hessian matrix (n x n), symmetric SPD */
    double  *g;           /**< Gradient vector (n) */
    double  *A_ineq;      /**< Inequality constraint matrix (m_ineq x n) */
    double  *b_ineq;      /**< Inequality constraint bounds (m_ineq) */
    double  *A_eq;        /**< Equality constraint matrix (m_eq x n) */
    double  *b_eq;        /**< Equality constraint bounds (m_eq) */
} QPProblem;

/**
 * @brief QP solution.
 */
typedef struct {
    int      n;            /**< Decision variable dimension */
    double  *z;            /**< Primal solution (n) */
    double  *lambda_ineq;  /**< Dual variables for inequalities (m_ineq) */
    double  *lambda_eq;    /**< Dual variables for equalities (m_eq) */
    double   obj_val;      /**< Optimal objective value */
    int      iterations;   /**< Number of iterations taken */
    int      status;       /**< 0=optimal, 1=max_iter, -1=infeasible, -2=unbounded */
} QPSolution;

/**
 * @brief Active-set QP solver options.
 */
typedef struct {
    int      max_iter;         /**< Maximum iterations */
    double   tol;              /**< Optimality tolerance (KKT residual) */
    double   feas_tol;         /**< Feasibility tolerance */
    int      use_warm_start;   /**< 1 to warm-start active set */
    int      verbose;          /**< Verbosity level */
} QPOptions;

/* =========================================================================
 * L5: Core QP Solver
 * ========================================================================= */

/**
 * @brief Active-set method for convex quadratic programming.
 *
 * Algorithm (Goldfarb-Idnani variant):
 *   1. Start with initial feasible point (Phase I if needed)
 *   2. At each iteration, solve equality-constrained QP on active set
 *   3. If solution violates inactive constraint, add to active set
 *   4. If Lagrange multiplier negative, remove corresponding constraint
 *   5. Repeat until KKT conditions satisfied
 *
 * Complexity: O(n^3) per active-set change × O(2^{m_ineq}) worst-case
 *              O(n^2 m_ineq) typical for MPC problems
 *
 * KKT conditions for optimality:
 *   H z* + g + A_ineq^T λ_ineq* + A_eq^T λ_eq* = 0
 *   A_eq z* = b_eq
 *   A_ineq z* ≤ b_ineq, λ_ineq* ≥ 0
 *   λ_ineq_i * (A_ineq_i z* - b_ineq_i) = 0  (complementarity)
 *
 * @param prob  QP problem specification
 * @param opts  Solver options
 * @param sol   Solution output (pre-allocated)
 * @return 0 on success (optimal), -1 infeasible, -2 unbounded, -3 max iter
 */
int qp_active_set_solve(const QPProblem *prob, const QPOptions *opts,
                         QPSolution *sol);

/**
 * @brief Solve equality-constrained QP via KKT system.
 *
 * minimize (1/2) z^T H z + g^T z  subject to A z = b
 *
 * KKT system:
 *   [ H   A^T ] [ z  ] = [ -g ]
 *   [ A    0  ] [ λ ]   [  b ]
 *
 * Solved via null-space method or direct KKT factorization.
 *
 * @param H       Hessian (n x n), SPD
 * @param g       Gradient (n)
 * @param A       Equality constraints (m x n), full rank
 * @param b       Equality RHS (m)
 * @param n       Number of variables
 * @param m       Number of constraints (m ≤ n)
 * @param z_out   Solution (n), pre-allocated
 * @param lam_out Lagrange multipliers (m), pre-allocated
 * @return 0 on success, -1 if KKT singular
 */
int qp_solve_equality(const double *H, const double *g,
                       const double *A, const double *b,
                       int n, int m, double *z_out, double *lam_out);

/**
 * @brief Compute initial feasible point for inequality QP (Phase I).
 *
 * Solve: minimize s subject to A_ineq z - s ≤ b_ineq, s ≥ 0
 *
 * @param prob    QP problem
 * @param z_init  Output feasible point (n)
 * @return 0 if feasible point found, -1 if infeasible
 */
int qp_phase_one(const QPProblem *prob, double *z_init);

/* =========================================================================
 * L5: MPC Condensed Formulation
 * ========================================================================= */

/**
 * @brief Condense the MPC problem into a single QP.
 *
 * Standard MPC formulation over horizon N:
 *   minimize Σ_{k=0}^{N-1} [z_k^T Q z_k + v_k^T R v_k] + z_N^T P z_N
 *   subject to z_{k+1} = A z_k + B v_k
 *              H_x z_k ≤ h_x
 *              H_u v_k ≤ h_u
 *              H_f z_N ≤ h_f
 *
 * Condensed form eliminates state variables:
 *   Z = S_z z_0 + S_u V
 *
 * where Z = [z_0; z_1; ...; z_N] stacked, V = [v_0; ...; v_{N-1}].
 *
 * Then: J = (1/2) V^T H_cond V + V^T G_cond z_0 + const(z_0)
 *
 * @param A       System matrix (nx x nx)
 * @param B       Input matrix (nx x nu)
 * @param Q       State cost (nx x nx)
 * @param R       Control cost (nu x nu)
 * @param P       Terminal cost (nx x nx)
 * @param nx      State dimension
 * @param nu      Control dimension
 * @param N       Horizon length
 * @param H_cond  Output condensed Hessian (N*nu x N*nu), pre-allocated
 * @param G_cond  Output condensed gradient factor (N*nu x nx), pre-allocated
 * @param S_z     Output state prediction matrix (N*nx x nx), pre-allocated (or NULL)
 * @param S_u     Output control-to-state matrix (N*nx x N*nu), pre-allocated (or NULL)
 * @return 0 on success
 */
int mpc_condense(const double *A, const double *B,
                  const double *Q, const double *R, const double *P,
                  int nx, int nu, int N,
                  double *H_cond, double *G_cond,
                  double *S_z, double *S_u);

/**
 * @brief Condense the constraint matrices for MPC.
 *
 * For tightened constraints H_z z_k ≤ h_z, H_u v_k ≤ h_u, H_f z_N ≤ h_f:
 *   A_cond V ≤ b_cond + F_cond z_0
 *
 * @param H_z      State constraint matrix (ncx x nx)
 * @param h_z      State constraint bounds (ncx)
 * @param H_u      Input constraint matrix (ncu x nu)
 * @param h_u      Input constraint bounds (ncu)
 * @param H_f      Terminal constraint matrix (ncf x nx)
 * @param h_f      Terminal constraint bounds (ncf)
 * @param S_z      State prediction matrix (N*nx x nx)
 * @param S_u      Control-to-state matrix (N*nx x N*nu)
 * @param nx       State dimension
 * @param nu       Control dimension
 * @param ncx      State constraint count
 * @param ncu      Input constraint count
 * @param ncf      Terminal constraint count
 * @param N        Horizon length
 * @param A_cond   Output condensed inequality matrix
 * @param b_cond   Output condensed inequality RHS
 * @param F_cond   Output initial state factor for constraints
 * @return 0 on success
 */
int mpc_condense_constraints(const double *H_z, const double *h_z,
                              const double *H_u, const double *h_u,
                              const double *H_f, const double *h_f,
                              const double *S_z, const double *S_u,
                              int nx, int nu,
                              int ncx, int ncu, int ncf, int N,
                              double *A_cond, double *b_cond,
                              double *F_cond);

/* =========================================================================
 * L5: Explicit MPC (Multi-Parametric QP)
 * ========================================================================= */

/**
 * @brief Critical region for explicit MPC.
 *
 * A polyhedral region in state space where a single active set
 * is optimal, giving an affine control law: u = K_r x + k_r.
 */
typedef struct {
    int      n;            /**< State dimension */
    int      m;            /**< Control dimension (output) */
    int      ncr;          /**< Number of halfspaces defining region */
    double  *H_cr;         /**< Region defining matrix (ncr x n) */
    double  *h_cr;         /**< Region bounds (ncr) */
    double  *K_r;          /**< Affine gain (m x n) */
    double  *k_r;          /**< Affine offset (m) */
    int      active_set;   /**< Active constraint set index */
} CriticalRegion;

/**
 * @brief Explicit tube MPC solution (multi-parametric).
 *
 * Pre-computed piecewise affine control law:
 *   u(x) = K_i x + k_i  for x in region R_i
 *
 * @param prob           Tube MPC problem
 * @param n_regions      Output number of critical regions
 * @param regions        Output array of critical regions
 * @return 0 on success
 */
int tube_mpc_explicit_solution(const TubeMPCProblem *prob,
                                int *n_regions,
                                CriticalRegion **regions);

/* =========================================================================
 * L8: Interior-Point QP (Advanced)
 * ========================================================================= */

/**
 * @brief Primal-dual interior-point method for QP.
 *
 * Solves KKT conditions via Newton's method with barrier:
 *   minimize (1/2) z^T H z + g^T z - μ Σ log(b_i - a_i^T z)
 *
 * Complexity: O(n^3) per iteration, O(√m log(1/ε)) iterations.
 *
 * More robust than active-set for large problems.
 *
 * @param prob  QP problem
 * @param opts  Options (uses tol, max_iter)
 * @param sol   Solution output
 * @return 0 on success
 */
int qp_interior_point_solve(const QPProblem *prob,
                             const QPOptions *opts, QPSolution *sol);

/**
 * @brief Gradient projection method for bound-constrained QP.
 *
 * Special case: minimize (1/2) z^T H z + g^T z  subject to lb ≤ z ≤ ub
 *
 * Iteration: z_{k+1} = P_{[lb,ub]}(z_k - α (H z_k + g))
 *
 * @param H       Hessian (n x n), SPD
 * @param g       Gradient (n)
 * @param lb      Lower bounds (n)
 * @param ub      Upper bounds (n)
 * @param n       Dimension
 * @param max_iter Maximum iterations
 * @param tol     Tolerance
 * @param z_out   Solution output (n)
 * @return Number of iterations
 */
int qp_gradient_projection(const double *H, const double *g,
                            const double *lb, const double *ub,
                            int n, int max_iter, double tol,
                            double *z_out);

/* =========================================================================
 * Memory Management
 * ========================================================================= */

QPProblem    *qp_problem_alloc(int n, int m_ineq, int m_eq);
void          qp_problem_free(QPProblem *prob);
QPSolution   *qp_solution_alloc(int n, int m_ineq, int m_eq);
void          qp_solution_free(QPSolution *sol);
CriticalRegion *critical_region_alloc(int n, int m, int ncr);
void            critical_region_free(CriticalRegion *cr);

#ifdef __cplusplus
}
#endif

#endif /* TUBE_MPC_OPTIMIZATION_H */
