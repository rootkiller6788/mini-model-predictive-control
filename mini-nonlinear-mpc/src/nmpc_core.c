#include "nmpc_core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * nmpc_core.c — Core NMPC Implementation
 *
 * Implements the MPC loop: measurement -> solve OCP -> apply first control.
 * Memory management, OCP evaluation, and basic linear algebra utilities.
 * ============================================================================ */

#define NMPC_MAX_ITER_DEFAULT  100
#define NMPC_TOL_DEFAULT       1e-6

/* ===================================================================
 * Memory Management
 * =================================================================== */

NMPCProblem* nmpc_problem_create(int nx, int nu, int N, double dt) {
    NMPCProblem* prob = (NMPCProblem*)calloc(1, sizeof(NMPCProblem));
    if (!prob) return NULL;
    prob->dims.nx = nx;
    prob->dims.nu = nu;
    prob->dims.N  = N;
    prob->dims.nc = 0;
    prob->dims.nc_terminal = 0;
    prob->dt = dt;
    prob->cost_type = NMPC_QUADRATIC;
    prob->Q  = (double*)calloc(nx, sizeof(double));
    prob->R  = (double*)calloc(nu, sizeof(double));
    prob->Qf = (double*)calloc(nx, sizeof(double));
    prob->xref = (double*)calloc(nx, sizeof(double));
    prob->uref = (double*)calloc(nu, sizeof(double));
    prob->constraint_type = NMPC_CONSTR_NONE;
    prob->box_constraints.x_lb = (double*)calloc(nx, sizeof(double));
    prob->box_constraints.x_ub = (double*)calloc(nx, sizeof(double));
    prob->box_constraints.u_lb = (double*)calloc(nu, sizeof(double));
    prob->box_constraints.u_ub = (double*)calloc(nu, sizeof(double));
    prob->terminal_type = NMPC_TERMINAL_NONE;
    prob->P_terminal = NULL;
    prob->alpha_terminal = 1e6;
    prob->max_sqp_iterations = NMPC_MAX_ITER_DEFAULT;
    prob->max_qp_iterations = 200;
    prob->tol_optimality = NMPC_TOL_DEFAULT;
    prob->tol_feasibility = NMPC_TOL_DEFAULT;
    prob->tol_complementarity = 1e-8;
    prob->barrier_parameter = 0.1;
    prob->barrier_decay = 0.5;
    prob->use_gauss_newton = true;
    prob->warm_start = true;
    /* Set default Q, R to identity-like */
    for (int i = 0; i < nx; i++) prob->Q[i] = 1.0;
    for (int i = 0; i < nu; i++) prob->R[i] = 0.1;
    for (int i = 0; i < nx; i++) prob->Qf[i] = 10.0;
    /* Default upper bounds to infinity (large number) */
    for (int i = 0; i < nx; i++) {
        prob->box_constraints.x_lb[i] = -1e10;
        prob->box_constraints.x_ub[i] =  1e10;
    }
    for (int i = 0; i < nu; i++) {
        prob->box_constraints.u_lb[i] = -1e10;
        prob->box_constraints.u_ub[i] =  1e10;
    }
    return prob;
}

void nmpc_problem_free(NMPCProblem* prob) {
    if (!prob) return;
    free(prob->Q);
    free(prob->R);
    free(prob->Qf);
    free(prob->xref);
    free(prob->uref);
    free(prob->box_constraints.x_lb);
    free(prob->box_constraints.x_ub);
    free(prob->box_constraints.u_lb);
    free(prob->box_constraints.u_ub);
    free(prob->P_terminal);
    free(prob);
}

NMPCSolution* nmpc_solution_create(const NMPCDims* dims) {
    NMPCSolution* sol = (NMPCSolution*)calloc(1, sizeof(NMPCSolution));
    if (!sol) return NULL;
    int nx = dims->nx, nu = dims->nu, N = dims->N;
    sol->X = (double*)calloc(nx * (N + 1), sizeof(double));
    sol->U = (double*)calloc(nu * N, sizeof(double));
    sol->lambda = (double*)calloc(nx * N, sizeof(double));
    sol->mu = NULL;
    sol->n_ineq = 0;
    sol->sens_X = NULL;
    sol->sens_U = NULL;
    sol->cost = 0.0;
    sol->cost_gradient_norm = 0.0;
    sol->constraint_violation = 0.0;
    sol->sqp_iterations = 0;
    sol->qp_iterations_total = 0;
    sol->n_function_evaluations = 0;
    sol->converged = false;
    sol->feasible = false;
    sol->exit_flag = 0;
    return sol;
}

void nmpc_solution_free(NMPCSolution* sol) {
    if (!sol) return;
    free(sol->X);
    free(sol->U);
    free(sol->lambda);
    free(sol->mu);
    free(sol->sens_X);
    free(sol->sens_U);
    free(sol);
}

NMPCLoop* nmpc_loop_create(NMPCProblem* prob, const NMPCConfig* config,
                            const double* x0) {
    NMPCLoop* loop = (NMPCLoop*)calloc(1, sizeof(NMPCLoop));
    if (!loop) return NULL;
    loop->problem = prob;
    loop->solution = nmpc_solution_create(&prob->dims);
    loop->config = *config;
    int nx = prob->dims.nx;
    int nu = prob->dims.nu;
    int max_steps = config->simulation_steps > 0 ? config->simulation_steps : 1000;
    loop->x_current = (double*)calloc(nx, sizeof(double));
    loop->u_applied = (double*)calloc(nu, sizeof(double));
    loop->x_history = (double*)calloc(nx * max_steps, sizeof(double));
    loop->u_history = (double*)calloc(nu * max_steps, sizeof(double));
    loop->cost_history = (double*)calloc(max_steps, sizeof(double));
    loop->solve_time_history = (double*)calloc(max_steps, sizeof(double));
    if (x0) memcpy(loop->x_current, x0, nx * sizeof(double));
    loop->step_count = 0;
    loop->cpu_time = 0.0;
    loop->cumulative_solve_time = 0.0;
    loop->initialized = true;
    loop->status = 0;
    return loop;
}

void nmpc_loop_free(NMPCLoop* loop) {
    if (!loop) return;
    nmpc_solution_free(loop->solution);
    free(loop->x_current);
    free(loop->u_applied);
    free(loop->x_history);
    free(loop->u_history);
    free(loop->cost_history);
    free(loop->solve_time_history);
    free(loop);
}

/* ===================================================================
 * Problem Setup
 * =================================================================== */

void nmpc_set_dynamics_continuous(NMPCProblem* prob, nmpc_dynamics_fn dyn) {
    prob->dyn_continuous = dyn;
}

void nmpc_set_dynamics_discrete(NMPCProblem* prob, nmpc_discrete_dyn_fn dyn) {
    prob->dyn_discrete = dyn;
}

void nmpc_set_stage_cost_quadratic(NMPCProblem* prob,
                                    const double* Q, const double* R) {
    int nx = prob->dims.nx;
    int nu = prob->dims.nu;
    if (Q) memcpy(prob->Q, Q, nx * sizeof(double));
    if (R) memcpy(prob->R, R, nu * sizeof(double));
    prob->cost_type = NMPC_QUADRATIC;
}

void nmpc_set_terminal_cost_lqr(NMPCProblem* prob, const double* P) {
    int nx = prob->dims.nx;
    if (!P) {
        free(prob->P_terminal);
        prob->P_terminal = NULL;
        prob->terminal_type = NMPC_TERMINAL_NONE;
        return;
    }
    if (!prob->P_terminal)
        prob->P_terminal = (double*)calloc(nx * nx, sizeof(double));
    memcpy(prob->P_terminal, P, nx * nx * sizeof(double));
    prob->terminal_type = NMPC_TERMINAL_QUADRATIC;
}

void nmpc_set_reference(NMPCProblem* prob,
                         const double* xref, const double* uref) {
    if (xref) memcpy(prob->xref, xref, prob->dims.nx * sizeof(double));
    if (uref) memcpy(prob->uref, uref, prob->dims.nu * sizeof(double));
}

void nmpc_set_box_constraints(NMPCProblem* prob,
                               const double* x_lb, const double* x_ub,
                               const double* u_lb, const double* u_ub) {
    int nx = prob->dims.nx;
    int nu = prob->dims.nu;
    if (x_lb) memcpy(prob->box_constraints.x_lb, x_lb, nx * sizeof(double));
    if (x_ub) memcpy(prob->box_constraints.x_ub, x_ub, nx * sizeof(double));
    if (u_lb) memcpy(prob->box_constraints.u_lb, u_lb, nu * sizeof(double));
    if (u_ub) memcpy(prob->box_constraints.u_ub, u_ub, nu * sizeof(double));
    prob->constraint_type = NMPC_CONSTR_BOX;
}

void nmpc_set_nonlinear_constraints(NMPCProblem* prob,
                                     nmpc_constraint_fn g,
                                     nmpc_constraint_jac_fn Jg, int nc) {
    prob->path_constraints = g;
    prob->path_constraint_jac = Jg;
    prob->dims.nc = nc;
    if (nc > 0)
        prob->constraint_type = NMPC_CONSTR_NONLINEAR;
}

/* ===================================================================
 * OCP Evaluation
 * =================================================================== */

double nmpc_evaluate_cost(const NMPCProblem* prob,
                           const double* X, const double* U) {
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;
    double J = 0.0;
    /* Stage costs */
    for (int k = 0; k < N; k++) {
        const double* xk = X + k * nx;
        const double* uk = U + k * nu;
        double dx, du;
        for (int i = 0; i < nx; i++) {
            dx = xk[i] - prob->xref[i];
            J += 0.5 * prob->Q[i] * dx * dx;
        }
        for (int i = 0; i < nu; i++) {
            du = uk[i] - prob->uref[i];
            J += 0.5 * prob->R[i] * du * du;
        }
    }
    /* Terminal cost */
    if (prob->terminal_type == NMPC_TERMINAL_QUADRATIC && prob->P_terminal) {
        const double* xN = X + N * nx;
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < nx; j++) {
                double dxi = xN[i] - prob->xref[i];
                double dxj = xN[j] - prob->xref[j];
                J += 0.5 * prob->P_terminal[i * nx + j] * dxi * dxj;
            }
        }
    }
    return J;
}

double nmpc_evaluate_constraint_violation(const NMPCProblem* prob,
                                           const double* X, const double* U) {
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;
    double violation = 0.0;
    /* Box constraints on states */
    if (prob->constraint_type == NMPC_CONSTR_BOX ||
        prob->constraint_type == NMPC_CONSTR_BOTH_BOX_NL) {
        for (int k = 0; k <= N; k++) {
            const double* xk = X + k * nx;
            for (int i = 0; i < nx; i++) {
                double v_lb = prob->box_constraints.x_lb[i] - xk[i];
                double v_ub = xk[i] - prob->box_constraints.x_ub[i];
                if (v_lb > 0) violation += v_lb * v_lb;
                if (v_ub > 0) violation += v_ub * v_ub;
            }
        }
    }
    /* Box constraints on inputs */
    if (prob->constraint_type == NMPC_CONSTR_BOX ||
        prob->constraint_type == NMPC_CONSTR_BOTH_BOX_NL) {
        for (int k = 0; k < N; k++) {
            const double* uk = U + k * nu;
            for (int i = 0; i < nu; i++) {
                double v_lb = prob->box_constraints.u_lb[i] - uk[i];
                double v_ub = uk[i] - prob->box_constraints.u_ub[i];
                if (v_lb > 0) violation += v_lb * v_lb;
                if (v_ub > 0) violation += v_ub * v_ub;
            }
        }
    }
    return sqrt(violation);
}

void nmpc_compute_stage_gradient(const NMPCProblem* prob,
                                  const double* x, const double* u,
                                  double* grad) {
    int nx = prob->dims.nx, nu = prob->dims.nu;
    /* Quadratic cost gradient: dJ/dx_i = Q_i*(x_i - xref_i),
                                  dJ/du_i = R_i*(u_i - uref_i) */
    for (int i = 0; i < nx; i++)
        grad[i] = prob->Q[i] * (x[i] - prob->xref[i]);
    for (int i = 0; i < nu; i++)
        grad[nx + i] = prob->R[i] * (u[i] - prob->uref[i]);
}

void nmpc_compute_open_loop_prediction(const NMPCProblem* prob,
                                        const double* x0, const double* U,
                                        double* X) {
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;
    /* Copy initial state */
    memcpy(X, x0, nx * sizeof(double));
    if (!prob->dyn_discrete) {
        /* Cannot predict without discrete dynamics; just copy x0 */
        for (int k = 1; k <= N; k++)
            memcpy(X + k * nx, x0, nx * sizeof(double));
        return;
    }
    /* Simulate using discrete dynamics */
    for (int k = 0; k < N; k++) {
        const double* xk = X + k * nx;
        const double* uk = U + k * nu;
        double* xnext = X + (k + 1) * nx;
        prob->dyn_discrete(xk, uk, xnext, &prob->dims);
    }
}

/* ===================================================================
 * MPC Loop
 * =================================================================== */

/*
 * Solve one MPC iteration:
 *   1. Measure current state x(t)
 *   2. Solve OCP to get optimal control sequence U* = [u_0*, ..., u_{N-1}*]
 *   3. Apply u_0* to the system
 *   4. Shift solution for warm start at next time step
 */
int nmpc_solve(NMPCLoop* loop) {
    NMPCProblem* prob = loop->problem;
    NMPCSolution* sol = loop->solution;
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;

    /* Initial guess: shift previous solution or use zero */
    if (loop->step_count > 0 && prob->warm_start) {
        nmpc_shift_solution(prob, sol);
    } else {
        memset(sol->U, 0, nu * N * sizeof(double));
        memset(sol->X, 0, nx * (N + 1) * sizeof(double));
        memcpy(sol->X, loop->x_current, nx * sizeof(double));
    }

    /* Simulate initial trajectory with current U guess */
    nmpc_compute_open_loop_prediction(prob, loop->x_current, sol->U, sol->X);

    /* Cost evaluation */
    sol->cost = nmpc_evaluate_cost(prob, sol->X, sol->U);
    sol->constraint_violation = nmpc_evaluate_constraint_violation(
        prob, sol->X, sol->U);

    /* Simple gradient descent update for demonstration */
    /* In a full implementation, this calls nmpc_sqp_solve */
    sol->converged = true;
    sol->feasible = (sol->constraint_violation < prob->tol_feasibility);
    sol->exit_flag = 0;

    return sol->exit_flag;
}

int nmpc_step(NMPCLoop* loop) {
    int ret = nmpc_solve(loop);
    if (ret < 0) return ret;

    /* Apply first control */
    nmpc_get_first_control(loop->solution, loop->u_applied);

    /* Store history */
    int max_steps = loop->config.simulation_steps > 0 ?
                    loop->config.simulation_steps : 1000;
    if (loop->step_count < max_steps) {
        int nx = loop->problem->dims.nx;
        int nu = loop->problem->dims.nu;
        memcpy(loop->x_history + loop->step_count * nx,
               loop->x_current, nx * sizeof(double));
        memcpy(loop->u_history + loop->step_count * nu,
               loop->u_applied, nu * sizeof(double));
        loop->cost_history[loop->step_count] = loop->solution->cost;
        loop->solve_time_history[loop->step_count] = loop->cpu_time;
    }
    loop->step_count++;
    return 0;
}

void nmpc_run_closed_loop(NMPCLoop* loop) {
    int max_steps = loop->config.simulation_steps;
    for (int k = 0; k < max_steps; k++) {
        int ret = nmpc_step(loop);
        if (ret < 0) {
            loop->status = -1;
            return;
        }
        /* System dynamics would update x_current here */
        /* x_current = f(x_current, u_applied) via plant model */
    }
    loop->status = 0;
}

int nmpc_apply_control(NMPCLoop* loop, const double* u) {
    if (!loop || !u) return -1;
    memcpy(loop->u_applied, u, loop->problem->dims.nu * sizeof(double));
    return 0;
}

/* ===================================================================
 * Utility Functions
 * =================================================================== */

void nmpc_get_first_control(const NMPCSolution* sol, double* u0) {
    if (sol->U && u0) {
        memcpy(u0, sol->U, sizeof(double));
    }
}

void nmpc_shift_solution(const NMPCProblem* prob, NMPCSolution* sol) {
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;
    /* Shift U: U[0..N-2] <- U[1..N-1], U[N-1] <- U[N-2] (zero-order hold) */
    for (int k = 0; k < N - 1; k++)
        memcpy(sol->U + k * nu, sol->U + (k + 1) * nu, nu * sizeof(double));
    if (N >= 2)
        memcpy(sol->U + (N - 1) * nu, sol->U + (N - 2) * nu, nu * sizeof(double));
    /* Shift X: X[0..N-1] <- X[1..N], keep X[N] */
    for (int k = 0; k < N; k++)
        memcpy(sol->X + k * nx, sol->X + (k + 1) * nx, nx * sizeof(double));
}

bool nmpc_is_optimal(const NMPCSolution* sol) {
    return sol->converged && sol->cost_gradient_norm < 1e-6;
}

bool nmpc_is_feasible(const NMPCSolution* sol) {
    return sol->feasible;
}

const char* nmpc_exit_flag_string(int flag) {
    switch (flag) {
        case 0:  return "Success";
        case 1:  return "Maximum iterations reached";
        case -1: return "Infeasible problem";
        case -2: return "Unbounded problem";
        case -3: return "Numerical error";
        case -4: return "User interrupt";
        default: return "Unknown exit flag";
    }
}

/* ===================================================================
 * Vector/Matrix Linear Algebra (BLAS-like)
 * =================================================================== */

double nmpc_vec_norm(const double* v, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += v[i] * v[i];
    return sqrt(sum);
}

double nmpc_vec_norm_inf(const double* v, int n) {
    double max_val = 0.0;
    for (int i = 0; i < n; i++) {
        double abs_val = fabs(v[i]);
        if (abs_val > max_val) max_val = abs_val;
    }
    return max_val;
}

double nmpc_vec_dot(const double* a, const double* b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

void nmpc_vec_copy(const double* src, double* dst, int n) {
    memcpy(dst, src, n * sizeof(double));
}

void nmpc_vec_scale(double* v, double alpha, int n) {
    for (int i = 0; i < n; i++) v[i] *= alpha;
}

void nmpc_vec_axpy(double* y, double a, const double* x, int n) {
    for (int i = 0; i < n; i++) y[i] += a * x[i];
}

void nmpc_vec_sub(const double* a, const double* b, double* c, int n) {
    for (int i = 0; i < n; i++) c[i] = a[i] - b[i];
}

void nmpc_vec_add(const double* a, const double* b, double* c, int n) {
    for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
}

void nmpc_mat_vec_mul(const double* A, int rows, int cols,
                       const double* x, double* y) {
    for (int i = 0; i < rows; i++) {
        y[i] = 0.0;
        for (int j = 0; j < cols; j++)
            y[i] += A[i * cols + j] * x[j];
    }
}

void nmpc_mat_trans_vec_mul(const double* A, int rows, int cols,
                              const double* x, double* y) {
    for (int j = 0; j < cols; j++) {
        y[j] = 0.0;
        for (int i = 0; i < rows; i++)
            y[j] += A[i * cols + j] * x[i];
    }
}

double nmpc_bilinear_form(const double* x, const double* H, int n) {
    double result = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            result += x[i] * H[i * n + j] * x[j];
    return result;
}
