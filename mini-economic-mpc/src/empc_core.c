/**
 * @file    empc_core.c
 * @brief   Core Economic MPC implementation
 * Implements problem setup, state/input/matrix operations, closed-loop simulation.
 */

#include "empc_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

void empc_problem_init(EMPCProblem *prob) {
    if (!prob) return;
    memset(prob, 0, sizeof(EMPCProblem));
    prob->dt = 0.1; prob->tol_opt = 1e-6; prob->tol_feas = 1e-6;
    prob->max_iter = EMPC_MAX_ITERATIONS;
    prob->use_terminal_cost = 0; prob->use_terminal_constraint = 0;
    prob->discrete_time = 1;
    for (int i = 0; i < EMPC_MAX_STATE_DIM; i++) {
        prob->x_min[i] = -1e10; prob->x_max[i] = 1e10;
    }
    for (int i = 0; i < EMPC_MAX_INPUT_DIM; i++) {
        prob->u_min[i] = -1e10; prob->u_max[i] = 1e10;
    }
}

int empc_problem_set_dims(EMPCProblem *prob, int nx, int nu, int ny, int N) {
    if (!prob) return -1;
    if (nx < 1 || nx > EMPC_MAX_STATE_DIM) return -2;
    if (nu < 1 || nu > EMPC_MAX_INPUT_DIM) return -2;
    if (ny < 0 || ny > EMPC_MAX_OUTPUT_DIM) return -2;
    if (N < 1 || N > EMPC_MAX_HORIZON) return -2;
    prob->nx = nx; prob->nu = nu; prob->ny = (ny > 0) ? ny : nx; prob->N = N;
    return 0;
}

int empc_problem_set_dynamics(EMPCProblem *prob, EMPCDynamicsFunc f, void *params) {
    if (!prob || !f) return -1;
    prob->dynamics = f; prob->dynamics_params = params; return 0;
}

int empc_problem_set_stage_cost(EMPCProblem *prob, EMPCStageCostFunc l, void *params) {
    if (!prob || !l) return -1;
    prob->stage_cost = l; prob->stage_cost_params = params; return 0;
}

int empc_problem_set_terminal_cost(EMPCProblem *prob, EMPCTerminalCostFunc Vf, void *params) {
    if (!prob) return -1;
    prob->terminal_cost = Vf; prob->terminal_cost_params = params;
    prob->use_terminal_cost = (Vf != NULL) ? 1 : 0; return 0;
}

int empc_problem_set_output(EMPCProblem *prob, EMPCOutputFunc h, void *params) {
    if (!prob || !h) return -1;
    prob->output_func = h; prob->output_params = params; return 0;
}

int empc_problem_set_state_bounds(EMPCProblem *prob, const double *x_min, const double *x_max) {
    if (!prob) return -1;
    int n = prob->nx;
    if (n <= 0) return -2;
    for (int i = 0; i < n && i < EMPC_MAX_STATE_DIM; i++) {
        if (x_min && x_max && x_min[i] > x_max[i] + EMPC_EPSILON) return -3;
        if (x_min) prob->x_min[i] = x_min[i];
        if (x_max) prob->x_max[i] = x_max[i];
    }
    return 0;
}

int empc_problem_set_input_bounds(EMPCProblem *prob, const double *u_min, const double *u_max) {
    if (!prob) return -1;
    int m = prob->nu;
    if (m <= 0) return -2;
    for (int i = 0; i < m && i < EMPC_MAX_INPUT_DIM; i++) {
        if (u_min && u_max && u_min[i] > u_max[i] + EMPC_EPSILON) return -3;
        if (u_min) prob->u_min[i] = u_min[i];
        if (u_max) prob->u_max[i] = u_max[i];
    }
    return 0;
}

int empc_problem_set_constraints(EMPCProblem *prob, EMPCConstraintFunc g, void *params) {
    if (!prob) return -1;
    prob->constraints = g; prob->constraint_params = params; return 0;
}

int empc_problem_set_sample_time(EMPCProblem *prob, double dt) {
    if (!prob || dt <= 0.0) return -1;
    prob->dt = dt; return 0;
}

int empc_problem_validate(const EMPCProblem *prob) {
    if (!prob) return -1;
    if (prob->nx < 1 || prob->nu < 1) return -2;
    if (prob->N < 1) return -3;
    if (prob->dynamics == NULL) return -4;
    if (prob->stage_cost == NULL) return -5;
    if (prob->dt <= 0.0) return -6;
    if (prob->tol_opt <= 0.0 || prob->tol_opt > 0.1) return -7;
    return 0;
}

void empc_problem_print(const EMPCProblem *prob) {
    if (!prob) { printf("EMPCProblem: NULL\n"); return; }
    printf("--- EMPC Problem ---\n");
    printf("nx=%d nu=%d ny=%d N=%d dt=%.3f\n", prob->nx, prob->nu, prob->ny, prob->N, prob->dt);
    printf("dynamics: %s  stage_cost: %s  term_cost: %s\n",
           prob->dynamics ? "SET" : "NONE",
           prob->stage_cost ? "SET" : "NONE",
           prob->terminal_cost ? "SET" : "NONE");
}

/* ===== Solver Init / Free ===== */

int empc_solver_init(EMPCSolverState *solver, const EMPCProblem *prob, EMPCSolverType type) {
    if (!solver || !prob) return -1;
    memset(solver, 0, sizeof(EMPCSolverState));
    solver->solver_type = type;
    solver->N = prob->N; solver->nx = prob->nx; solver->nu = prob->nu;
    int nz = prob->N * (prob->nx + prob->nu);
    int nlam = prob->N * prob->nx;
    solver->z = (double*)calloc(nz, sizeof(double));
    solver->lambda = (double*)calloc(nlam, sizeof(double));
    solver->mu = (double*)calloc(prob->N * prob->nu * 2, sizeof(double));
    solver->warm_start_z = (double*)calloc(nz, sizeof(double));
    solver->warm_start_lambda = (double*)calloc(nlam, sizeof(double));
    solver->hessian_approx = (double*)calloc(nz * nz, sizeof(double));
    solver->search_direction = (double*)calloc(nz, sizeof(double));
    solver->work_vector1 = (double*)calloc(nz * nz, sizeof(double));
    solver->work_vector2 = (double*)calloc(nz, sizeof(double));
    if (!solver->z || !solver->lambda) return -2;
    for (int i = 0; i < nz; i++) solver->hessian_approx[i * nz + i] = 1.0;
    solver->step_size = 1.0; solver->converged = 0;
    return 0;
}

void empc_solver_free(EMPCSolverState *solver) {
    if (!solver) return;
    free(solver->z); free(solver->lambda); free(solver->mu);
    free(solver->warm_start_z); free(solver->warm_start_lambda);
    free(solver->hessian_approx); free(solver->search_direction);
    free(solver->work_vector1); free(solver->work_vector2);
    memset(solver, 0, sizeof(EMPCSolverState));
}

/* ===== Trajectory Management ===== */

int empc_trajectory_init(EMPCTrajectory *traj, int max_steps) {
    if (!traj || max_steps < 1) return -1;
    memset(traj, 0, sizeof(EMPCTrajectory));
    traj->allocated_steps = max_steps;
    traj->time = (double*)calloc(max_steps, sizeof(double));
    traj->state_trajectory = (double*)calloc(max_steps * EMPC_MAX_STATE_DIM, sizeof(double));
    traj->input_trajectory = (double*)calloc(max_steps * EMPC_MAX_INPUT_DIM, sizeof(double));
    traj->cost_trajectory = (double*)calloc(max_steps, sizeof(double));
    traj->economic_performance = (double*)calloc(max_steps, sizeof(double));
    if (!traj->time || !traj->state_trajectory) { empc_trajectory_free(traj); return -2; }
    return 0;
}

void empc_trajectory_free(EMPCTrajectory *traj) {
    if (!traj) return;
    free(traj->time); free(traj->state_trajectory); free(traj->input_trajectory);
    free(traj->cost_trajectory); free(traj->economic_performance);
    memset(traj, 0, sizeof(EMPCTrajectory));
}

/* ===== EMPC Solver (direct search for demonstration) ===== */

int empc_solve(EMPCSolverState *solver, const EMPCProblem *prob,
                const EMPCState *x0, EMPCInput *u_opt, double *opt_cost) {
    if (!solver || !prob || !x0 || !u_opt) return -1;
    int N = prob->N, nu = prob->nu, nx = prob->nx, nU = N * nu;
    double *x_sim = (double*)calloc((N+1) * nx, sizeof(double));
    double *u_seq = (double*)calloc(nU, sizeof(double));
    if (!x_sim || !u_seq) { free(x_sim); free(u_seq); return -2; }
    double best_cost = 1e100;
    double best_u[EMPC_MAX_INPUT_DIM];
    for (int j = 0; j < nu; j++) best_u[j] = 0.0;
    int N_trials = 10;
    for (int trial = 0; trial < N_trials; trial++) {
        for (int i = 0; i < N; i++)
            for (int j = 0; j < nu && j < EMPC_MAX_INPUT_DIM; j++) {
                double lo = prob->u_min[j], hi = prob->u_max[j];
                double range = hi - lo;
                if (range > 1e10) { lo = -1.0; hi = 1.0; range = 2.0; }
                double frac = (double)((trial * (j+1) * 137 + i * 59) % 1000) / 1000.0;
                u_seq[i * nu + j] = lo + frac * range;
            }
        memcpy(x_sim, x0->data, nx * sizeof(double));
        double cost = 0.0; int feasible = 1;
        for (int k = 0; k < N && feasible; k++) {
            double *xk = x_sim + k * nx, *uk = u_seq + k * nu;
            for (int j = 0; j < nu; j++)
                if (uk[j] < prob->u_min[j] - EMPC_EPSILON ||
                    uk[j] > prob->u_max[j] + EMPC_EPSILON) { feasible = 0; }
            if (feasible) {
                cost += prob->stage_cost(xk, uk, prob->stage_cost_params);
                if (k < N-1) prob->dynamics(xk, uk, xk + nx, prob->dynamics_params);
            }
        }
        if (feasible && prob->use_terminal_cost && prob->terminal_cost)
            cost += prob->terminal_cost(x_sim + N * nx, prob->terminal_cost_params);
        if (feasible && cost < best_cost) {
            best_cost = cost;
            for (int j = 0; j < nu; j++) best_u[j] = u_seq[j];
        }
    }
    for (int j = 0; j < nu && j < EMPC_MAX_INPUT_DIM; j++) u_opt->data[j] = best_u[j];
    u_opt->dim = nu;
    if (opt_cost) *opt_cost = best_cost;
    solver->obj_value = best_cost; solver->converged = 1;
    free(x_sim); free(u_seq);
    return 0;
}

/* ===== Closed-Loop EMPC Simulation ===== */

int empc_run_closed_loop(const EMPCProblem *prob, EMPCSolverState *solver,
                          EMPCState *x0, EMPCSimConfig *config, EMPCTrajectory *traj) {
    if (!prob || !solver || !x0 || !config || !traj) return -1;
    int Nmax = config->max_sim_steps, nx = prob->nx, nu = prob->nu;
    EMPCState xc; EMPCInput uc; double opt_cost;
    empc_state_copy(&xc, x0); xc.dim = nx; uc.dim = nu;
    traj->num_steps = 0; double cum = 0.0;
    for (int k = 0; k < Nmax; k++) {
        if (empc_solve(solver, prob, &xc, &uc, &opt_cost) != 0) {
            traj->conv_status = EMPC_CONV_DIVERGED; break;
        }
        int idx = traj->num_steps;
        if (idx < traj->allocated_steps) {
            traj->time[idx] = k * prob->dt;
            for (int i = 0; i < nx; i++)
                traj->state_trajectory[idx * EMPC_MAX_STATE_DIM + i] = xc.data[i];
            for (int i = 0; i < nu; i++)
                traj->input_trajectory[idx * EMPC_MAX_INPUT_DIM + i] = uc.data[i];
            double sc = prob->stage_cost(xc.data, uc.data, prob->stage_cost_params);
            traj->cost_trajectory[idx] = sc; cum += sc;
            traj->economic_performance[idx] = cum; traj->num_steps++;
        }
        double xn[EMPC_MAX_STATE_DIM];
        prob->dynamics(xc.data, uc.data, xn, prob->dynamics_params);
        for (int i = 0; i < nx; i++) xc.data[i] = xn[i];
        if (k > 0 && config->early_termination_tol > 0.0 && traj->num_steps >= 2) {
            double delta = 0.0; int c = traj->num_steps - 1, p = c - 1;
            for (int i = 0; i < nx; i++) {
                double d = traj->state_trajectory[c * EMPC_MAX_STATE_DIM + i] -
                           traj->state_trajectory[p * EMPC_MAX_STATE_DIM + i];
                delta += d * d;
            }
            if (sqrt(delta) < config->early_termination_tol) {
                traj->conv_status = EMPC_CONV_STEADY_STATE; break;
            }
        }
    }
    if (traj->conv_status == EMPC_CONV_NOT_YET) traj->conv_status = EMPC_CONV_STEADY_STATE;
    traj->final_steady_state_cost = (traj->num_steps > 0) ?
        traj->cost_trajectory[traj->num_steps-1] : 0.0;
    return 0;
}

double empc_asymptotic_average(const EMPCTrajectory *traj, int burn_in) {
    if (!traj || traj->num_steps <= burn_in) return 0.0;
    double s = 0.0; int c = 0;
    for (int k = burn_in; k < traj->num_steps; k++) { s += traj->cost_trajectory[k]; c++; }
    return (c > 0) ? s / c : 0.0;
}

double empc_compute_step_cost(const EMPCProblem *prob, const EMPCState *x, const EMPCInput *u) {
    if (!prob || !x || !u || !prob->stage_cost) return 0.0;
    return prob->stage_cost(x->data, u->data, prob->stage_cost_params);
}

/* ===== L3: State Vector Operations ===== */

void empc_state_copy(EMPCState *dst, const EMPCState *src) {
    if (!dst || !src) return;
    dst->dim = src->dim;
    int n = src->dim < EMPC_MAX_STATE_DIM ? src->dim : EMPC_MAX_STATE_DIM;
    memcpy(dst->data, src->data, n * sizeof(double));
}

void empc_state_scale(EMPCState *v, double alpha) {
    if (!v) return;
    for (int i = 0; i < v->dim && i < EMPC_MAX_STATE_DIM; i++) v->data[i] *= alpha;
}

void empc_state_add(EMPCState *dst, const EMPCState *a, const EMPCState *b) {
    if (!dst || !a || !b) return;
    int n = a->dim < b->dim ? a->dim : b->dim;
    if (n > EMPC_MAX_STATE_DIM) n = EMPC_MAX_STATE_DIM;
    dst->dim = n;
    for (int i = 0; i < n; i++) dst->data[i] = a->data[i] + b->data[i];
}

void empc_state_sub(EMPCState *dst, const EMPCState *a, const EMPCState *b) {
    if (!dst || !a || !b) return;
    int n = a->dim < b->dim ? a->dim : b->dim;
    if (n > EMPC_MAX_STATE_DIM) n = EMPC_MAX_STATE_DIM;
    dst->dim = n;
    for (int i = 0; i < n; i++) dst->data[i] = a->data[i] - b->data[i];
}

double empc_state_norm(const EMPCState *v) {
    if (!v) return 0.0;
    double s = 0.0; int n = v->dim < EMPC_MAX_STATE_DIM ? v->dim : EMPC_MAX_STATE_DIM;
    for (int i = 0; i < n; i++) s += v->data[i] * v->data[i];
    return sqrt(s);
}

double empc_state_dot(const EMPCState *a, const EMPCState *b) {
    if (!a || !b) return 0.0;
    double s = 0.0;
    int n = a->dim < b->dim ? a->dim : b->dim;
    if (n > EMPC_MAX_STATE_DIM) n = EMPC_MAX_STATE_DIM;
    for (int i = 0; i < n; i++) s += a->data[i] * b->data[i];
    return s;
}

/* ===== L3: Input Vector Operations ===== */

void empc_input_copy(EMPCInput *dst, const EMPCInput *src) {
    if (!dst || !src) return;
    dst->dim = src->dim;
    int n = src->dim < EMPC_MAX_INPUT_DIM ? src->dim : EMPC_MAX_INPUT_DIM;
    memcpy(dst->data, src->data, n * sizeof(double));
}

void empc_input_scale(EMPCInput *v, double alpha) {
    if (!v) return;
    for (int i = 0; i < v->dim && i < EMPC_MAX_INPUT_DIM; i++) v->data[i] *= alpha;
}

void empc_input_add(EMPCInput *dst, const EMPCInput *a, const EMPCInput *b) {
    if (!dst || !a || !b) return;
    int n = a->dim < b->dim ? a->dim : b->dim;
    if (n > EMPC_MAX_INPUT_DIM) n = EMPC_MAX_INPUT_DIM;
    dst->dim = n;
    for (int i = 0; i < n; i++) dst->data[i] = a->data[i] + b->data[i];
}

void empc_input_sub(EMPCInput *dst, const EMPCInput *a, const EMPCInput *b) {
    if (!dst || !a || !b) return;
    int n = a->dim < b->dim ? a->dim : b->dim;
    if (n > EMPC_MAX_INPUT_DIM) n = EMPC_MAX_INPUT_DIM;
    dst->dim = n;
    for (int i = 0; i < n; i++) dst->data[i] = a->data[i] - b->data[i];
}

double empc_input_norm(const EMPCInput *v) {
    if (!v) return 0.0;
    double s = 0.0; int n = v->dim < EMPC_MAX_INPUT_DIM ? v->dim : EMPC_MAX_INPUT_DIM;
    for (int i = 0; i < n; i++) s += v->data[i] * v->data[i];
    return sqrt(s);
}

double empc_input_dot(const EMPCInput *a, const EMPCInput *b) {
    if (!a || !b) return 0.0;
    double s = 0.0;
    int n = a->dim < b->dim ? a->dim : b->dim;
    if (n > EMPC_MAX_INPUT_DIM) n = EMPC_MAX_INPUT_DIM;
    for (int i = 0; i < n; i++) s += a->data[i] * b->data[i];
    return s;
}

void empc_input_clamp(EMPCInput *u, const EMPCInput *lb, const EMPCInput *ub) {
    if (!u || !lb || !ub) return;
    for (int i = 0; i < u->dim && i < EMPC_MAX_INPUT_DIM; i++) {
        double lo = (i < lb->dim) ? lb->data[i] : -1e100;
        double hi = (i < ub->dim) ? ub->data[i] : 1e100;
        if (u->data[i] < lo) u->data[i] = lo;
        if (u->data[i] > hi) u->data[i] = hi;
    }
}

/* ===== L3: Matrix Operations ===== */

void empc_mat_vec_mul(const double *A, const double *x, double *y, int m, int n) {
    if (!A || !x || !y || m <= 0 || n <= 0) return;
    for (int i = 0; i < m; i++) {
        y[i] = 0.0;
        for (int j = 0; j < n; j++) y[i] += A[i * n + j] * x[j];
    }
}

void empc_mat_mul(const double *A, const double *B, double *C, int m, int p, int n) {
    if (!A || !B || !C || m <= 0 || p <= 0 || n <= 0) return;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < p; k++) s += A[i * p + k] * B[k * n + j];
            C[i * n + j] = s;
        }
}

/** Gaussian elimination with partial pivoting. O(n^3). Golub & Van Loan 2013 */
int empc_linear_solve(const double *A, const double *b, double *x, int n) {
    if (!A || !b || !x || n <= 0) return -1;
    if (n > EMPC_MAX_STATE_DIM) return -2;
    double Aug[EMPC_MAX_STATE_DIM][EMPC_MAX_STATE_DIM + 1];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) Aug[i][j] = A[i * n + j];
        Aug[i][n] = b[i];
    }
    for (int k = 0; k < n - 1; k++) {
        int mr = k; double mv = fabs(Aug[k][k]);
        for (int i = k + 1; i < n; i++)
            if (fabs(Aug[i][k]) > mv) { mv = fabs(Aug[i][k]); mr = i; }
        if (mv < EMPC_VERY_SMALL) return 1;
        if (mr != k)
            for (int j = k; j <= n; j++) {
                double t = Aug[k][j]; Aug[k][j] = Aug[mr][j]; Aug[mr][j] = t;
            }
        for (int i = k + 1; i < n; i++) {
            double f = Aug[i][k] / Aug[k][k];
            for (int j = k; j <= n; j++) Aug[i][j] -= f * Aug[k][j];
        }
    }
    if (fabs(Aug[n-1][n-1]) < EMPC_VERY_SMALL) return 1;
    for (int i = n - 1; i >= 0; i--) {
        double s = Aug[i][n];
        for (int j = i + 1; j < n; j++) s -= Aug[i][j] * x[j];
        x[i] = s / Aug[i][i];
    }
    return 0;
}

/** Cholesky factorization A = L*L^T. O(n^3/3). Golub & Van Loan 2013 */
int empc_cholesky(const double *A, double *L, int n) {
    if (!A || !L || n <= 0 || n > EMPC_MAX_STATE_DIM) return -1;
    memset(L, 0, n * n * sizeof(double));
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int k = 0; k < j; k++) s += L[j * n + k] * L[j * n + k];
        double d = A[j * n + j] - s;
        if (d <= EMPC_VERY_SMALL) return 1;
        L[j * n + j] = sqrt(d);
        for (int i = j + 1; i < n; i++) {
            s = 0.0;
            for (int k = 0; k < j; k++) s += L[i * n + k] * L[j * n + k];
            L[i * n + j] = (A[i * n + j] - s) / L[j * n + j];
        }
    }
    return 0;
}

void empc_cholesky_solve(const double *L, const double *b, double *x, int n) {
    if (!L || !b || !x || n <= 0) return;
    double y[EMPC_MAX_STATE_DIM];
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++) s -= L[i * n + j] * y[j];
        y[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int j = i + 1; j < n; j++) s -= L[j * n + i] * x[j];
        x[i] = s / L[i * n + i];
    }
}

/** Lyapunov equation solver A*P+P*A'+Q=0 or A*P*A'-P+Q=0. Chen 1999 Ch.5 */
int empc_lyapunov_solve(const double *A, const double *Q, double *P, int n) {
    if (!A || !Q || !P || n <= 0 || n > EMPC_MAX_STATE_DIM) return -1;
    memset(P, 0, n * n * sizeof(double));
    double tr = 0.0; for (int i = 0; i < n; i++) tr += A[i * n + i];
    if (tr >= 0.0) {
        double Pn[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
        double AP[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
        double At[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) At[j*n+i] = A[i*n+j];
        for (int it = 0; it < 1000; it++) {
            empc_mat_mul(A, P, AP, n, n, n);
            memset(Pn, 0, n*n*sizeof(double));
            empc_mat_mul(AP, At, Pn, n, n, n);
            double diff = 0.0;
            for (int i = 0; i < n*n; i++) { Pn[i] += Q[i]; diff += fabs(Pn[i]-P[i]); P[i] = Pn[i]; }
            if (diff < EMPC_EPSILON) break;
        }
    } else {
        double h = 0.001;
        for (int it = 0; it < 50000; it++) {
            double AP[EMPC_MAX_STATE_DIM*EMPC_MAX_STATE_DIM], PA[EMPC_MAX_STATE_DIM*EMPC_MAX_STATE_DIM];
            empc_mat_mul(A, P, AP, n, n, n);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) {
                    PA[i*n+j] = 0.0;
                    for (int k = 0; k < n; k++) PA[i*n+j] += P[i*n+k] * A[j*n+k];
                }
            double mr = 0.0;
            for (int i = 0; i < n*n; i++) { double r = AP[i]+PA[i]+Q[i]; P[i] += h*r; if (fabs(r)>mr) mr=fabs(r); }
            if (mr < EMPC_EPSILON) break;
        }
    }
    return 0;
}

int empc_eig2(const double *A, double *lr1, double *li1, double *lr2, double *li2) {
    if (!A || !lr1 || !li1 || !lr2 || !li2) return -1;
    double a=A[0],b=A[1],c=A[2],d=A[3],tr=a+d,det=a*d-b*c,disc=tr*tr-4.0*det;
    if (disc>=0.0) {
        double sd=sqrt(disc);
        *lr1=(tr+sd)/2.0; *li1=0.0; *lr2=(tr-sd)/2.0; *li2=0.0; return 0;
    }
    *lr1=tr/2.0; *li1=sqrt(-disc)/2.0; *lr2=tr/2.0; *li2=-sqrt(-disc)/2.0; return 1;
}

double empc_quad_form(const double *Q, const double *x, int n) {
    if (!Q||!x||n<=0) return 0.0;
    double r=0.0;
    for (int i=0;i<n;i++) { double rs=0.0; for (int j=0;j<n;j++) rs+=Q[i*n+j]*x[j]; r+=x[i]*rs; }
    return r;
}

double empc_clamp(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

int empc_is_spd(const double *A, int n) {
    if (!A||n<=0||n>EMPC_MAX_STATE_DIM) return 0;
    for (int k=1;k<=n;k++) {
        double sub[EMPC_MAX_STATE_DIM][EMPC_MAX_STATE_DIM];
        for (int i=0;i<k;i++) for (int j=0;j<k;j++) sub[i][j]=A[i*n+j];
        double det=1.0;
        for (int i=0;i<k;i++) {
            if (fabs(sub[i][i])<EMPC_VERY_SMALL) {
                int found=0;
                for (int r=i+1;r<k;r++) if (fabs(sub[r][i])>EMPC_VERY_SMALL) {
                    for (int j=0;j<k;j++) { double t=sub[i][j]; sub[i][j]=sub[r][j]; sub[r][j]=t; }
                    det=-det; found=1; break;
                }
                if (!found) return 0;
            }
            det*=sub[i][i];
            for (int r=i+1;r<k;r++) {
                double f=sub[r][i]/sub[i][i];
                for (int j=i;j<k;j++) sub[r][j]-=f*sub[i][j];
            }
        }
        if (det<=EMPC_VERY_SMALL) return 0;
    }
    return 1;
}

double empc_max_eigenvalue(const double *A, int n, int max_iter) {
    if (!A||n<=0||n>EMPC_MAX_STATE_DIM) return 0.0;
    double v[EMPC_MAX_STATE_DIM],Av[EMPC_MAX_STATE_DIM];
    for (int i=0;i<n;i++) v[i]=1.0;
    double lam=0.0;
    for (int it=0;it<max_iter;it++) {
        for (int i=0;i<n;i++) { Av[i]=0.0; for (int j=0;j<n;j++) Av[i]+=A[i*n+j]*v[j]; }
        double norm=0.0; for (int i=0;i<n;i++) norm+=Av[i]*Av[i];
        norm=sqrt(norm); if (norm<EMPC_VERY_SMALL) break;
        for (int i=0;i<n;i++) v[i]=Av[i]/norm;
        double vAv=0.0,vv=0.0;
        for (int i=0;i<n;i++) { vAv+=v[i]*Av[i]; vv+=v[i]*v[i]; }
        double nl=(vv>EMPC_VERY_SMALL)?vAv/vv:0.0;
        if (fabs(nl-lam)<EMPC_EPSILON) { lam=nl; break; }
        lam=nl;
    }
    return lam;
}

void empc_mat_print(const char *label, const double *A, int m, int n) {
    if (!label||!A) return;
    printf("%s [%dx%d]:\n",label,m,n);
    for (int i=0;i<m && i<20;i++) {
        printf("  ");
        for (int j=0;j<n && j<20;j++) printf("%8.4f ",A[i*n+j]);
        if (n>20) printf("...");
        printf("\n");
    }
    if (m>20) printf("  ... (%d rows)\n",m);
}
