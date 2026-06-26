#ifndef NMPC_CORE_H
#define NMPC_CORE_H

#include <stdbool.h>
#include <stddef.h>

/*
 * Nonlinear Model Predictive Control -- Core Types and API
 * Ref: Rawlings, Mayne, Diehl (2017); Gruene & Pannek (2017)
 *
 * OCP formulation at each sampling instant:
 *   min  J = sum_{k=0}^{N-1} l(x_k, u_k) + V_f(x_N)
 *   s.t. x_{k+1} = f(x_k, u_k), x_0 = x(t)
 *        x_k in X, u_k in U, x_N in X_f
 */

typedef struct { double* data; int n; } NMPCVector;
typedef struct { double* data; int rows; int cols; } NMPCMatrix;

typedef struct { int nx, nu, N; int nc, nc_terminal; } NMPCDims;

typedef enum {
    NMPC_QUADRATIC = 0, NMPC_LEAST_SQUARES = 1,
    NMPC_ECONOMIC = 2, NMPC_ABSOLUTE = 3
} NMPCCostType;

typedef double (*nmpc_stage_cost_fn)(const double* x, const double* u,
    const double* xref, const double* uref, const NMPCDims* dims);

typedef void (*nmpc_stage_grad_fn)(const double* x, const double* u,
    const double* xref, const double* uref, double* grad_x, double* grad_u,
    const NMPCDims* dims);

typedef void (*nmpc_dynamics_fn)(const double* x, const double* u,
    double* xdot, const NMPCDims* dims);

typedef void (*nmpc_discrete_dyn_fn)(const double* x, const double* u,
    double* xnext, const NMPCDims* dims);

typedef enum {
    NMPC_CONSTR_NONE=0, NMPC_CONSTR_BOX=1, NMPC_CONSTR_LINEAR=2,
    NMPC_CONSTR_NONLINEAR=3, NMPC_CONSTR_BOTH_BOX_NL=4
} NMPCConstraintType;

typedef void (*nmpc_constraint_fn)(const double* x, const double* u,
    double* g, const NMPCDims* dims);

typedef void (*nmpc_constraint_jac_fn)(const double* x, const double* u,
    double* J, int ldJ, const NMPCDims* dims);

typedef struct { double* x_lb; double* x_ub; double* u_lb; double* u_ub; } NMPCBoxConstraints;

typedef enum {
    NMPC_TERMINAL_NONE=0, NMPC_TERMINAL_QUADRATIC=1,
    NMPC_TERMINAL_ZERO=2, NMPC_TERMINAL_REGION=3
} NMPCTerminalType;

typedef struct {
    NMPCDims dims;
    nmpc_dynamics_fn dyn_continuous; nmpc_discrete_dyn_fn dyn_discrete;
    double dt;
    NMPCCostType cost_type;
    nmpc_stage_cost_fn stage_cost; nmpc_stage_grad_fn stage_cost_gradient;
    double* Q; double* R; double* Qf; double* xref; double* uref;
    NMPCConstraintType constraint_type;
    NMPCBoxConstraints box_constraints;
    nmpc_constraint_fn path_constraints; nmpc_constraint_jac_fn path_constraint_jac;
    NMPCTerminalType terminal_type;
    double* P_terminal; double alpha_terminal;
    nmpc_constraint_fn terminal_constraint;
    int max_sqp_iterations, max_qp_iterations;
    double tol_optimality, tol_feasibility, tol_complementarity;
    double barrier_parameter, barrier_decay;
    bool use_gauss_newton, warm_start;
} NMPCProblem;

typedef struct {
    double* X; double* U; double* lambda; double* mu; int n_ineq;
    double* sens_X; double* sens_U;
    double cost, cost_gradient_norm, constraint_violation;
    int sqp_iterations, qp_iterations_total, n_function_evaluations;
    bool converged, feasible; int exit_flag;
} NMPCSolution;

typedef struct {
    double Ts; int simulation_steps;
    bool shift_initialization, use_real_time_iteration;
    double max_cpu_time_per_step; int verbosity;
} NMPCConfig;

typedef struct {
    NMPCProblem* problem; NMPCSolution* solution; NMPCConfig config;
    double* x_current; double* u_applied;
    double* x_history; double* u_history;
    double* cost_history; double* solve_time_history;
    int step_count; double cpu_time, cumulative_solve_time;
    bool initialized; int status;
} NMPCLoop;

/* Core API */
NMPCProblem* nmpc_problem_create(int nx, int nu, int N, double dt);
void nmpc_problem_free(NMPCProblem* prob);
NMPCSolution* nmpc_solution_create(const NMPCDims* dims);
void nmpc_solution_free(NMPCSolution* sol);
NMPCLoop* nmpc_loop_create(NMPCProblem* prob, const NMPCConfig* config, const double* x0);
void nmpc_loop_free(NMPCLoop* loop);
void nmpc_set_dynamics_continuous(NMPCProblem* prob, nmpc_dynamics_fn dyn);
void nmpc_set_dynamics_discrete(NMPCProblem* prob, nmpc_discrete_dyn_fn dyn);
void nmpc_set_stage_cost_quadratic(NMPCProblem* prob, const double* Q, const double* R);
void nmpc_set_terminal_cost_lqr(NMPCProblem* prob, const double* P);
void nmpc_set_reference(NMPCProblem* prob, const double* xref, const double* uref);
void nmpc_set_box_constraints(NMPCProblem* prob, const double* x_lb, const double* x_ub,
    const double* u_lb, const double* u_ub);
void nmpc_set_nonlinear_constraints(NMPCProblem* prob, nmpc_constraint_fn g,
    nmpc_constraint_jac_fn Jg, int nc);
double nmpc_evaluate_cost(const NMPCProblem* prob, const double* X, const double* U);
double nmpc_evaluate_constraint_violation(const NMPCProblem* prob,
    const double* X, const double* U);
void nmpc_compute_stage_gradient(const NMPCProblem* prob, const double* x,
    const double* u, double* grad);
void nmpc_compute_open_loop_prediction(const NMPCProblem* prob, const double* x0,
    const double* U, double* X);
int nmpc_solve(NMPCLoop* loop);
int nmpc_step(NMPCLoop* loop);
void nmpc_run_closed_loop(NMPCLoop* loop);
int nmpc_apply_control(NMPCLoop* loop, const double* u);
void nmpc_get_first_control(const NMPCSolution* sol, double* u0);
void nmpc_shift_solution(const NMPCProblem* prob, NMPCSolution* sol);
bool nmpc_is_optimal(const NMPCSolution* sol);
bool nmpc_is_feasible(const NMPCSolution* sol);
const char* nmpc_exit_flag_string(int flag);
double nmpc_vec_norm(const double* v, int n);
double nmpc_vec_norm_inf(const double* v, int n);
double nmpc_vec_dot(const double* a, const double* b, int n);
void nmpc_vec_copy(const double* src, double* dst, int n);
void nmpc_vec_scale(double* v, double alpha, int n);
void nmpc_vec_axpy(double* y, double a, const double* x, int n);
void nmpc_vec_sub(const double* a, const double* b, double* c, int n);
void nmpc_vec_add(const double* a, const double* b, double* c, int n);
void nmpc_mat_vec_mul(const double* A, int rows, int cols, const double* x, double* y);
void nmpc_mat_trans_vec_mul(const double* A, int rows, int cols,
    const double* x, double* y);
double nmpc_bilinear_form(const double* x, const double* H, int n);

#endif /* NMPC_CORE_H */
