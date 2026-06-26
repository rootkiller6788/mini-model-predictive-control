/**
 * @file    empc_solver.h
 * @brief   NLP solver for Economic MPC optimization
 *
 * Economic MPC requires solving a nonlinear program (NLP) at each time step.
 * This module implements standard approaches:
 * - Sequential Quadratic Programming (SQP) with BFGS updates
 * - Projected gradient descent for box-constrained problems
 * - Direct single shooting for unconstrained problems
 * - Multiple shooting for improved numerical conditioning
 *
 * The core MPC optimization at time k:
 *   min_U  sum_{i=0}^{N-1} l(x_i, u_i) + V_f(x_N)
 *   s.t.   x_{i+1} = f(x_i, u_i),  x_0 = x(k)
 *          u_min <= u_i <= u_max,  g(x_i, u_i) <= 0
 *
 * where U = [u_0; u_1; ...; u_{N-1}] is the decision variable.
 *
 * References:
 *   - Nocedal, Wright (2006). Numerical Optimization. Springer.
 *   - Diehl et al. (2009). "Efficient numerical methods for nonlinear
 *     MPC." In Nonlinear Model Predictive Control. Springer.
 *   - Bock, Plitt (1984). "A multiple shooting algorithm for direct
 *     solution of optimal control problems." IFAC Proceedings.
 */

#ifndef EMPC_SOLVER_H
#define EMPC_SOLVER_H

#include "empc_core.h"

/* ================================================================
 * L5: Sequential Quadratic Programming (SQP)
 *
 * Solves the NLP by iteratively solving QP subproblems:
 *   min_d  0.5 d' B_k d + grad J' d
 *   s.t.   grad g' d + g <= 0,  u_min <= u + d <= u_max
 *
 * B_k is a BFGS approximation to the Hessian of the Lagrangian.
 * ================================================================ */

/**
 * @brief SQP solver configuration
 */
typedef struct {
    int      max_qp_iter;       /* Max iterations for inner QP solver */
    int      max_sqp_iter;      /* Max outer SQP iterations */
    double   tol_opt;           /* Optimality tolerance */
    double   tol_feas;          /* Feasibility tolerance */
    double   merit_rho;         /* Penalty parameter for merit function */
    int      hessian_reset;     /* Reset Hessian after this many iterations */
    int      line_search_max;   /* Max line search iterations */
    double   armijo_c;          /* Armijo condition constant */
    double   wolfe_rho;         /* Wolfe condition rho */
} EMPCSQPConfig;

/**
 * @brief Initialize SQP configuration with defaults
 */
void empc_sqp_config_init(EMPCSQPConfig *cfg);

/**
 * @brief Solve EMPC problem using SQP
 *
 * Implements the full SQP algorithm:
 * 1. Compute objective gradient via finite differences
 * 2. Form QP subproblem
 * 3. Solve QP (active-set method for box constraints)
 * 4. Line search with l1 merit function
 * 5. BFGS update for Hessian approximation
 * 6. Check convergence (KKT conditions)
 *
 * @param prob    EMPC problem definition
 * @param cfg     SQP configuration
 * @param x0      Initial state
 * @param u_init  Initial guess for control sequence (length N*nu)
 * @param u_opt   Output: optimal control sequence
 * @param obj_out Output: optimal objective value
 * @param info    Output: solver statistics (iterations, residuals)
 * @return 0 on success, 1 if infeasible, 2 if max iterations
 */
int empc_sqp_solve(const EMPCProblem *prob, const EMPCSQPConfig *cfg,
                    const EMPCState *x0, const double *u_init,
                    double *u_opt, double *obj_out,
                    EMPCSolverState *info);

/**
 * @brief Compute KKT residual for convergence check
 *
 * KKT conditions for the NLP:
 *   grad_x L = 0,  g <= 0,  mu >= 0,  mu * g = 0
 */
double empc_sqp_kkt_residual(const EMPCProblem *prob,
                              const double *u_seq, const EMPCState *x0);

/* ================================================================
 * L5: Projected Gradient Descent
 *
 * For problems with only box constraints, simpler than SQP.
 *   u^{k+1} = P_{[u_min,u_max]}(u^k - alpha * grad J(u^k))
 * ================================================================ */

typedef struct {
    int      max_iter;
    double   tol_grad;          /* Gradient norm tolerance */
    double   step_init;         /* Initial step size */
    double   step_decay;        /* Step size decay factor */
    double   momentum;          /* Momentum coefficient (0 = no momentum) */
    int      use_barzilai;      /* Use Barzilai-Borwein step size */
} EMPCGradientConfig;

void empc_gradient_config_init(EMPCGradientConfig *cfg);

/**
 * @brief Solve EMPC using projected gradient descent
 *
 * Computes gradient via finite differences (single shooting).
 * Projects onto box constraints at each iteration.
 * Optional: Nesterov momentum, Barzilai-Borwein step size.
 */
int empc_gradient_solve(const EMPCProblem *prob, const EMPCGradientConfig *cfg,
                         const EMPCState *x0, const double *u_init,
                         double *u_opt, double *obj_out,
                         EMPCSolverState *info);

/* ================================================================
 * L5: Direct Single Shooting
 *
 * For unconstrained problems with linear dynamics and quadratic cost,
 * the problem reduces to an unconstrained QP solved analytically.
 * ================================================================ */

/**
 * @brief Solve unconstrained EMPC via direct single shooting
 *
 * For LTI: x_{k+1} = A x_k + B u_k with quadratic cost,
 * the optimal control sequence satisfies a Riccati difference equation.
 *
 * Complexity: O(N * (nx^3 + nu^3))
 */
int empc_direct_shooting_solve(const EMPCProblem *prob,
                                const EMPCState *x0,
                                double *u_opt, double *obj_out);

/**
 * @brief Compute Riccati solution for unconstrained LTI economic MPC
 *
 * For economic cost l(x,u) = (x-xs)'Q(x-xs) + (u-us)'R(u-us) + q'x + r'u,
 * the Riccati backward recursion is:
 *   P_N = Q_f
 *   K_k = (R + B' P_{k+1} B)^{-1} B' P_{k+1} A
 *   p_k = ... (affine term from economic offset)
 *   P_k = Q + A' P_{k+1} A - A' P_{k+1} B K_k
 */
int empc_riccati_backward(const double *A, const double *B,
                           const double *Q, const double *R,
                           const double *Qf, int nx, int nu, int N,
                           double *P_seq, double *K_seq, double *p_seq);

/**
 * @brief Forward simulation with Riccati gains
 * u_k = us - K_k (x_k - xs) + u_ff_k
 */
int empc_riccati_forward(const double *A, const double *B,
                          const double *K_seq, const double *p_seq,
                          int nx, int nu, int N,
                          const double *x0, double *x_traj, double *u_traj);

/* ================================================================
 * L5: Multiple Shooting
 *
 * Treats both states and controls as decision variables.
 * Better numerical conditioning for unstable systems.
 * ================================================================ */

typedef struct {
    int      max_iter;
    double   tol_opt;
    double   tol_feas;
    double   regularization;
    int      use_condensing;    /* Condense state variables out */
} EMPCMultipleShootingConfig;

void empc_ms_config_init(EMPCMultipleShootingConfig *cfg);

/**
 * @brief Solve EMPC via multiple shooting
 *
 * Decision variables: z = [x_0, u_0, x_1, u_1, ..., x_{N-1}, u_{N-1}, x_N]
 * Equality constraints: x_{i+1} - f(x_i, u_i) = 0  (continuity)
 * Initial state: x_0 = x(k)  (fixed)
 */
int empc_multiple_shooting_solve(const EMPCProblem *prob,
                                  const EMPCMultipleShootingConfig *cfg,
                                  const EMPCState *x0,
                                  double *z_opt, double *obj_out);

/* ================================================================
 * L5: Warm-starting strategies
 *
 * Reuse previous solution to accelerate convergence:
 * - Shift: u_warm[i] = u_prev[i+1], u_warm[N-1] = u_prev[N-1] or 0
 * - Extrapolation: u_warm = 2*u_prev_shifted - u_prev2_shifted
 * ================================================================ */

/**
 * @brief Warm-start by shifting previous solution
 */
int empc_warm_start_shift(const double *u_prev, int N, int nu,
                           double *u_warm);

/**
 * @brief Warm-start by linear extrapolation
 */
int empc_warm_start_extrapolate(const double *u_prev, const double *u_prev2,
                                 int N, int nu, double *u_warm);

/**
 * @brief Warm-start from steady-state control
 */
int empc_warm_start_steady(const EMPCSteadyState *ss, int N, int nu,
                            double *u_warm);

/* ================================================================
 * L5: Line search and step computation
 * ================================================================ */

/**
 * @brief Armijo line search for sufficient decrease
 *
 * merit(x + alpha*d) <= merit(x) + c * alpha * grad_merit' * d
 */
double empc_armijo_line_search(const EMPCProblem *prob, const EMPCState *x0,
                                const double *u, const double *dir,
                                int N, int nu, double c, double alpha_max,
                                int max_iter);

/**
 * @brief Compute central finite difference gradient of objective
 *
 * dJ/du_i = (J(u + h*e_i) - J(u - h*e_i)) / (2*h)
 * Complexity: O(N * nu * N * (nx+nu)) for single shooting
 */
int empc_finite_diff_gradient(const EMPCProblem *prob, const EMPCState *x0,
                               const double *u, int N, int nu,
                               double *grad, double h);

/**
 * @brief Compute Hessian-vector product via finite differences
 * H*v ~ (grad(u + eps*v) - grad(u)) / eps
 */
int empc_hessian_vector_product(const EMPCProblem *prob, const EMPCState *x0,
                                 const double *u, const double *v,
                                 int N, int nu, double *Hv, double eps);

#endif /* EMPC_SOLVER_H */
