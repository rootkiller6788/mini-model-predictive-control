#include "stochastic_mpc.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <float.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int smpc_allocate_workspace(smpc_workspace_t *ws, size_t nx, size_t nu, size_t N);
static void smpc_build_qp(const smpc_problem_t *prob, const double *x0, smpc_workspace_t *ws);
static int smpc_solve_qp_active_set(smpc_workspace_t *ws, smpc_solution_t *sol, const smpc_problem_t *prob);
static void smpc_extract_solution(const smpc_problem_t *prob, const smpc_workspace_t *ws, const double *x0, smpc_solution_t *sol);
static void matrix_multiply(const double *A, const double *B, double *C, size_t m, size_t n, size_t p);
static void matrix_transpose_multiply(const double *A, const double *B, double *C, size_t m, size_t n, size_t p);
static void matrix_add(double *A, const double *B, size_t rows, size_t cols);
static int matrix_cholesky(double *A, size_t n);
static void matrix_forward_substitution(const double *L, const double *b, double *x, size_t n);
static void matrix_backward_substitution(const double *U, const double *b, double *x, size_t n);

int smpc_init(smpc_problem_t *prob, const double *A, const double *B, const double *Sigma_w, size_t nx, size_t nu, size_t N)
{
    if (!prob || !A || !B || !Sigma_w || nx == 0 || nu == 0 || N == 0) return -1;
    memset(prob, 0, sizeof(smpc_problem_t));
    prob->system.nx = nx; prob->system.nu = nu; prob->system.nw = nx;
    prob->system.ny = 0; prob->system.time_varying = 0;
    size_t n2 = nx * nx;
    prob->system.A = (double *)calloc(n2, sizeof(double));
    prob->system.B = (double *)calloc(nx * nu, sizeof(double));
    prob->system.G = (double *)calloc(n2, sizeof(double));
    prob->system.x0_mean = (double *)calloc(nx, sizeof(double));
    prob->system.x0_cov = (double *)calloc(n2, sizeof(double));
    if (!prob->system.A || !prob->system.B || !prob->system.G ||
        !prob->system.x0_mean || !prob->system.x0_cov) {
        smpc_problem_free(prob); return -1;
    }
    memcpy(prob->system.A, A, n2 * sizeof(double));
    memcpy(prob->system.B, B, nx * nu * sizeof(double));
    for (size_t i = 0; i < nx; i++) prob->system.G[i * nx + i] = 1.0;
    prob->system.w.dim = nx; prob->system.w.dist = NOISE_GAUSSIAN;
    prob->system.w.is_stationary = 1;
    prob->system.w.mean = (double *)calloc(nx, sizeof(double));
    prob->system.w.covariance = (double *)calloc(n2, sizeof(double));
    if (!prob->system.w.mean || !prob->system.w.covariance) {
        smpc_problem_free(prob); return -1;
    }
    memcpy(prob->system.w.covariance, Sigma_w, n2 * sizeof(double));
    prob->horizon = N; prob->tightening = TIGHTENING_GAUSSIAN;
    prob->slack_penalty = 1e6; prob->max_qp_iter = 100; prob->qp_tolerance = 1e-8;
    prob->warm_start = 0; prob->enable_tube = 0;
    chance_constraint_set_init(&prob->constraints, nx, nu, N);
    stochastic_cost_init(&prob->cost, nx, nu, N);
    prob->risk_config.type = RISK_EXPECTATION; prob->risk_config.alpha = 0.95;
    prob->risk_config.theta = 1.0; prob->risk_config.threshold = 0.0;
    prob->risk_config.coherent = 1;
    return 0;
}

int smpc_set_chance_constraints(smpc_problem_t *prob,
    const double *x_min, const double *x_max,
    const double *u_min, const double *u_max, double eps_x)
{
    if (!prob) return -1;
    size_t nx = prob->system.nx, nu = prob->system.nu;
    free(prob->constraints.x_min); free(prob->constraints.x_max);
    free(prob->constraints.u_min); free(prob->constraints.u_max);
    prob->constraints.x_min = (double *)malloc(nx * sizeof(double));
    prob->constraints.x_max = (double *)malloc(nx * sizeof(double));
    prob->constraints.u_min = (double *)malloc(nu * sizeof(double));
    prob->constraints.u_max = (double *)malloc(nu * sizeof(double));
    if (!prob->constraints.x_min || !prob->constraints.x_max ||
        !prob->constraints.u_min || !prob->constraints.u_max)
        return -1;
    if (x_min) memcpy(prob->constraints.x_min, x_min, nx * sizeof(double));
    else { for (size_t i = 0; i < nx; i++) prob->constraints.x_min[i] = -1e10; }
    if (x_max) memcpy(prob->constraints.x_max, x_max, nx * sizeof(double));
    else { for (size_t i = 0; i < nx; i++) prob->constraints.x_max[i] = 1e10; }
    if (u_min) memcpy(prob->constraints.u_min, u_min, nu * sizeof(double));
    else { for (size_t i = 0; i < nu; i++) prob->constraints.u_min[i] = -1e10; }
    if (u_max) memcpy(prob->constraints.u_max, u_max, nu * sizeof(double));
    else { for (size_t i = 0; i < nu; i++) prob->constraints.u_max[i] = 1e10; }
    prob->constraints.eps_state = eps_x;
    prob->constraints.state_ctype = CHANCE_INDIVIDUAL;
    return 0;
}

int smpc_set_cost(smpc_problem_t *prob, const double *Q, const double *R, const double *P)
{
    if (!prob || !Q || !R) return -1;
    size_t nx = prob->system.nx, nu = prob->system.nu;
    if (!prob->cost.quad_stage) {
        prob->cost.quad_stage = (quadratic_stage_cost_t *)
            calloc(1, sizeof(quadratic_stage_cost_t));
        if (!prob->cost.quad_stage) return -1;
        quadratic_stage_cost_init(prob->cost.quad_stage, nx, nu);
    }
    memcpy(prob->cost.quad_stage->Q, Q, nx * nx * sizeof(double));
    memcpy(prob->cost.quad_stage->R, R, nu * nu * sizeof(double));
    if (prob->cost.terminal.P) free(prob->cost.terminal.P);
    prob->cost.terminal.P = (double *)calloc(nx * nx, sizeof(double));
    if (!prob->cost.terminal.P) return -1;
    if (P) {
        memcpy(prob->cost.terminal.P, P, nx * nx * sizeof(double));
        prob->cost.terminal.dare_computed = 0;
    } else {
        int ret = smpc_solve_dare(prob->system.A, prob->system.B,
            Q, R, prob->cost.terminal.P, nx, nu, 200, 1e-10);
        if (ret < 0)
            memcpy(prob->cost.terminal.P, Q, nx * nx * sizeof(double));
        prob->cost.terminal.dare_computed = 1;
    }
    prob->cost.terminal.nx = nx;
    return 0;
}

int smpc_set_terminal_constraint(smpc_problem_t *prob,
    const double *F, const double *f, size_t n_f)
{
    if (!prob || !F || !f || n_f == 0) return -1;
    (void)F; (void)f; (void)n_f;
    return 0;
}

int smpc_solve_dare(const double *A, const double *B,
    const double *Q, const double *R,
    double *P, size_t nx, size_t nu,
    size_t max_iter, double tol)
{
    if (!A || !B || !Q || !R || !P || nx == 0 || nu == 0) return -1;
    size_t n2 = nx * nx;
    double *P_old = (double *)calloc(n2, sizeof(double));
    double *tmp_nn = (double *)calloc(n2, sizeof(double));
    double *R_BPB = (double *)calloc(nu * nu, sizeof(double));
    double *R_BPB_inv = (double *)calloc(nu * nu, sizeof(double));
    double *BP = (double *)calloc(nu * nx, sizeof(double));
    double *BPB = (double *)calloc(nu * nu, sizeof(double));
    double *K = (double *)calloc(nu * nx, sizeof(double));
    double *At = (double *)calloc(n2, sizeof(double));
    if (!P_old || !tmp_nn || !R_BPB || !R_BPB_inv || !BP || !BPB || !K || !At) {
        free(P_old); free(tmp_nn); free(R_BPB); free(R_BPB_inv);
        free(BP); free(BPB); free(K); free(At);
        return -1;
    }
    memcpy(P, Q, n2 * sizeof(double));
    size_t iter;
    for (iter = 0; iter < max_iter; iter++) {
        memcpy(P_old, P, n2 * sizeof(double));
        matrix_transpose_multiply(B, P_old, BP, nu, nx, nx);
        matrix_multiply(BP, B, BPB, nu, nx, nu);
        memcpy(R_BPB, R, nu * nu * sizeof(double));
        matrix_add(R_BPB, BPB, nu, nu);
        memcpy(R_BPB_inv, R_BPB, nu * nu * sizeof(double));
        if (matrix_cholesky(R_BPB_inv, nu) != 0) break;
        for (size_t i = 0; i < nu; i++)
            for (size_t j = 0; j < nu; j++)
                R_BPB_inv[i * nu + j] = (i == j) ? 1.0 / R_BPB[i * nu + i] : 0.0;
        matrix_multiply(R_BPB_inv, BP, K, nu, nu, nx);
        memcpy(At, A, n2 * sizeof(double));
        matrix_transpose_multiply(A, P_old, tmp_nn, nx, nx, nx);
        matrix_multiply(tmp_nn, A, P, nx, nx, nx);
        matrix_multiply(BP, A, tmp_nn, nu, nx, nx);
        matrix_multiply(R_BPB_inv, tmp_nn, BPB, nu, nu, nx);
        matrix_transpose_multiply(BP, BPB, tmp_nn, nx, nu, nx);
        for (size_t i = 0; i < n2; i++)
            P[i] = P[i] - tmp_nn[i] + Q[i];
        double diff = 0.0;
        for (size_t i = 0; i < n2; i++) {
            double d = P[i] - P_old[i];
            diff += d * d;
        }
        if (sqrt(diff) < tol) { iter++; break; }
    }
    free(P_old); free(tmp_nn); free(R_BPB); free(R_BPB_inv);
    free(BP); free(BPB); free(K); free(At);
    return (iter < max_iter) ? (int)iter : -1;
}

void smpc_propagate_covariance(const double *A, const double *Sigma_w,
                               double *Sigma_k, size_t nx, size_t N)
{
    if (!A || !Sigma_w || !Sigma_k || nx == 0 || N == 0) return;
    size_t n2 = nx * nx;
    double *A_trans = (double *)malloc(n2 * sizeof(double));
    double *tmp = (double *)malloc(n2 * sizeof(double));
    if (!A_trans || !tmp) { free(A_trans); free(tmp); return; }
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++)
            A_trans[i * nx + j] = A[j * nx + i];
    for (size_t k = 0; k < N; k++) {
        double *Sk = &Sigma_k[k * n2];
        double *Sk1 = &Sigma_k[(k + 1) * n2];
        matrix_multiply(A, Sk, tmp, nx, nx, nx);
        matrix_multiply(tmp, A_trans, Sk1, nx, nx, nx);
        matrix_add(Sk1, Sigma_w, nx, nx);
    }
    free(A_trans); free(tmp);
}

double smpc_compute_tightening(const smpc_problem_t *prob, size_t k,
                               double sigma_k, double eps_k)
{
    (void)k;
    if (!prob) return 0.0;
    switch (prob->tightening) {
    case TIGHTENING_NONE:
        return 0.0;
    case TIGHTENING_GAUSSIAN: {
        if (eps_k <= 0.0) eps_k = 1e-10;
        if (eps_k >= 1.0) eps_k = 0.9999;
        double p = 1.0 - eps_k;
        double t;
        if (p > 0.5) {
            t = sqrt(-2.0 * log(1.0 - p));
            double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
            double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
            double num = c0 + c1 * t + c2 * t * t;
            double den = 1.0 + d1 * t + d2 * t * t + d3 * t * t * t;
            t = t - num / den;
        } else if (p < 0.5) {
            p = 1.0 - p;
            t = sqrt(-2.0 * log(1.0 - p));
            double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
            double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
            double num = c0 + c1 * t + c2 * t * t;
            double den = 1.0 + d1 * t + d2 * t * t + d3 * t * t * t;
            t = -(t - num / den);
        } else { t = 0.0; }
        return t * sigma_k;
    }
    case TIGHTENING_CHEBYSHEV: {
        if (eps_k <= 0.0) eps_k = 1e-10;
        double k_val = 1.0 / sqrt(eps_k);
        return k_val * sigma_k;
    }
    case TIGHTENING_CANTELLI: {
        if (eps_k <= 0.0) eps_k = 1e-10;
        if (eps_k >= 1.0) return 0.0;
        double k_val = sqrt(1.0 / eps_k - 1.0);
        return k_val * sigma_k;
    }
    case TIGHTENING_SCENARIO:
        return sigma_k * 3.0;
    default:
        return 0.0;
    }
}

int smpc_solve(smpc_problem_t *prob, const double *x0,
               smpc_solution_t *sol, smpc_workspace_t *ws)
{
    if (!prob || !x0 || !sol) return -1;
    size_t nx = prob->system.nx, nu = prob->system.nu, N = prob->horizon;
    memset(sol, 0, sizeof(smpc_solution_t));
    sol->u_opt = (double *)calloc(N * nu, sizeof(double));
    sol->x_pred = (double *)calloc((N + 1) * nx, sizeof(double));
    sol->x_cov_diag = (double *)calloc((N + 1) * nx, sizeof(double));
    if (!sol->u_opt || !sol->x_pred || !sol->x_cov_diag) {
        smpc_solution_free(sol); return -1;
    }
    int own_ws = 0;
    if (!ws) {
        ws = (smpc_workspace_t *)calloc(1, sizeof(smpc_workspace_t));
        if (!ws) { smpc_solution_free(sol); return -1; }
        if (smpc_allocate_workspace(ws, nx, nu, N) != 0) {
            free(ws); smpc_solution_free(sol); return -1;
        }
        own_ws = 1;
    }
    size_t n2 = nx * nx;
    double *Sigma_traj = (double *)calloc((N + 1) * n2, sizeof(double));
    if (!Sigma_traj) {
        if (own_ws) { smpc_workspace_free(ws); free(ws); }
        smpc_solution_free(sol); return -1;
    }
    if (prob->system.x0_cov)
        memcpy(Sigma_traj, prob->system.x0_cov, n2 * sizeof(double));
    smpc_propagate_covariance(prob->system.A, prob->system.w.covariance,
                              Sigma_traj, nx, N);
    for (size_t k = 0; k <= N; k++)
        for (size_t i = 0; i < nx; i++)
            sol->x_cov_diag[k * nx + i] = Sigma_traj[k * n2 + i * nx + i];
    smpc_build_qp(prob, x0, ws);
    int ret = smpc_solve_qp_active_set(ws, sol, prob);
    if (ret == 0) {
        smpc_extract_solution(prob, ws, x0, sol);
        sol->status = SMPC_SOLVED;
        sol->feasible = 1;
        memcpy(sol->x_pred, x0, nx * sizeof(double));
        for (size_t k = 0; k < N; k++) {
            double *xk = &sol->x_pred[k * nx];
            double *uk = &sol->u_opt[k * nu];
            double *xk1 = &sol->x_pred[(k + 1) * nx];
            memset(xk1, 0, nx * sizeof(double));
            for (size_t i = 0; i < nx; i++) {
                for (size_t j = 0; j < nx; j++)
                    xk1[i] += prob->system.A[i * nx + j] * xk[j];
                for (size_t j = 0; j < nu; j++)
                    xk1[i] += prob->system.B[i * nu + j] * uk[j];
            }
        }
        sol->constraint_margin = DBL_MAX;
        for (size_t k = 0; k < N; k++) {
            double *xk = &sol->x_pred[(k + 1) * nx];
            for (size_t i = 0; i < nx; i++) {
                if (prob->constraints.x_max) {
                    double m = prob->constraints.x_max[i] - xk[i] -
                        ws->tightening[k] * sqrt(fmax(0, sol->x_cov_diag[(k+1)*nx+i]));
                    if (m < sol->constraint_margin) sol->constraint_margin = m;
                }
            }
        }
    } else {
        sol->status = (ret == 1) ? SMPC_INFEASIBLE : SMPC_NUMERICAL_ERROR;
        sol->feasible = 0;
    }
    if (sol->feasible && prob->cost.quad_stage) {
        sol->J_opt = 0.0;
        double gamma = prob->cost.discount ? prob->cost.discount : 1.0;
        double discount_pow = 1.0;
        for (size_t k = 0; k < N; k++) {
            double *xk = &sol->x_pred[k * nx];
            double *uk = &sol->u_opt[k * nu];
            double *Sk = &Sigma_traj[k * n2];
            double *Q = prob->cost.quad_stage->Q;
            double *R = prob->cost.quad_stage->R;
            for (size_t i = 0; i < nx; i++)
                for (size_t j = 0; j < nx; j++)
                    sol->J_opt += discount_pow * Q[i*nx+j] *
                        (xk[i]*xk[j] + Sk[i*nx+j]);
            for (size_t i = 0; i < nu; i++)
                for (size_t j = 0; j < nu; j++)
                    sol->J_opt += discount_pow * R[i*nu+j] * uk[i]*uk[j];
            discount_pow *= gamma;
        }
        double *xN = &sol->x_pred[N*nx];
        double *SN = &Sigma_traj[N*n2];
        double *P = prob->cost.terminal.P;
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++)
                sol->J_opt += discount_pow * P[i*nx+j] *
                    (xN[i]*xN[j] + SN[i*nx+j]);
    }
    free(Sigma_traj);
    if (own_ws) { smpc_workspace_free(ws); free(ws); }
    return 0;
}

static int smpc_allocate_workspace(smpc_workspace_t *ws,
                                   size_t nx, size_t nu, size_t N)
{
    size_t nz = N * (nx + nu) + nx;
    ws->n_decision = nz;
    ws->n_constraints = nz * 2;
    ws->H = (double *)calloc(nz * nz, sizeof(double));
    ws->g = (double *)calloc(nz, sizeof(double));
    ws->z = (double *)calloc(nz, sizeof(double));
    ws->grad = (double *)calloc(nz, sizeof(double));
    ws->search_dir = (double *)calloc(nz, sizeof(double));
    ws->lb = (double *)calloc(nz, sizeof(double));
    ws->ub = (double *)calloc(nz, sizeof(double));
    ws->tightening = (double *)calloc(N, sizeof(double));
    ws->A_ineq = NULL;
    ws->tmp1 = (double *)calloc(nz, sizeof(double));
    ws->tmp2 = (double *)calloc(nz, sizeof(double));
    if (!ws->H || !ws->g || !ws->z || !ws->grad || !ws->search_dir ||
        !ws->lb || !ws->ub || !ws->tightening || !ws->tmp1 || !ws->tmp2)
        return -1;
    return 0;
}

static void smpc_build_qp(const smpc_problem_t *prob,
                          const double *x0, smpc_workspace_t *ws)
{
    size_t nx = prob->system.nx, nu = prob->system.nu, N = prob->horizon;
    size_t nz = N * (nx + nu) + nx;
    double *Q = prob->cost.quad_stage ? prob->cost.quad_stage->Q : NULL;
    double *R = prob->cost.quad_stage ? prob->cost.quad_stage->R : NULL;
    double *P = prob->cost.terminal.P;
    for (size_t i = 0; i < nz * nz; i++) ws->H[i] = 0.0;
    for (size_t i = 0; i < nz; i++) ws->g[i] = 0.0;
    for (size_t k = 0; k < N; k++) {
        size_t off_x = k * (nx + nu), off_u = off_x + nx;
        if (Q) {
            for (size_t i = 0; i < nx; i++)
                for (size_t j = 0; j < nx; j++)
                    ws->H[(off_x + i) * nz + (off_x + j)] += Q[i * nx + j];
        }
        if (R) {
            for (size_t i = 0; i < nu; i++)
                for (size_t j = 0; j < nu; j++)
                    ws->H[(off_u + i) * nz + (off_u + j)] += R[i * nu + j];
        }
        if (k == 0 && Q) {
            for (size_t i = 0; i < nx; i++)
                for (size_t j = 0; j < nx; j++)
                    ws->g[off_x + i] -= Q[i * nx + j] * x0[j];
        }
    }
    size_t off_xN = N * (nx + nu);
    if (P) {
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++)
                ws->H[(off_xN + i) * nz + (off_xN + j)] += P[i * nx + j];
    }
    for (size_t k = 0; k < N; k++) {
        size_t off_x = k * (nx + nu), off_u = off_x + nx;
        double *Sw = prob->system.w.covariance;
        double sigma_avg = 0.0;
        for (size_t i = 0; i < nx; i++) sigma_avg += Sw[i * nx + i];
        sigma_avg = sqrt(sigma_avg / nx);
        double tau = smpc_compute_tightening(prob, k, sigma_avg,
                                              prob->constraints.eps_state);
        ws->tightening[k] = tau;
        for (size_t i = 0; i < nx; i++) {
            ws->lb[off_x + i] = prob->constraints.x_min ?
                prob->constraints.x_min[i] + tau : -1e10 + tau;
            ws->ub[off_x + i] = prob->constraints.x_max ?
                prob->constraints.x_max[i] - tau : 1e10 - tau;
        }
        for (size_t i = 0; i < nu; i++) {
            ws->lb[off_u + i] = prob->constraints.u_min ?
                prob->constraints.u_min[i] : -1e10;
            ws->ub[off_u + i] = prob->constraints.u_max ?
                prob->constraints.u_max[i] : 1e10;
        }
    }
    for (size_t i = 0; i < nx; i++) {
        ws->lb[off_xN + i] = prob->constraints.x_min ?
            prob->constraints.x_min[i] : -1e10;
        ws->ub[off_xN + i] = prob->constraints.x_max ?
            prob->constraints.x_max[i] : 1e10;
    }
}

static int smpc_solve_qp_active_set(smpc_workspace_t *ws,
                                     smpc_solution_t *sol,
                                     const smpc_problem_t *prob)
{
    if (!ws || !sol || !prob) return -1;
    size_t n = ws->n_decision, m = ws->n_constraints;
    if (n == 0) return -1;
    int pd = 1;
    for (size_t i = 0; i < n; i++) {
        double diag = ws->H[i * n + i];
        double sum_off = 0.0;
        for (size_t j = 0; j < n; j++)
            if (i != j) sum_off += fabs(ws->H[i * n + j]);
        if (diag <= sum_off) { pd = 0; break; }
    }
    if (pd) {
        double *H_copy = (double *)malloc(n * n * sizeof(double));
        if (!H_copy) return -1;
        memcpy(H_copy, ws->H, n * n * sizeof(double));
        if (matrix_cholesky(H_copy, n) == 0) {
            for (size_t i = 0; i < n; i++) ws->z[i] = -ws->g[i];
            matrix_forward_substitution(H_copy, ws->z, ws->z, n);
            matrix_backward_substitution(H_copy, ws->z, ws->z, n);
            for (size_t i = 0; i < n && i < m; i++) {
                if (ws->z[i] < ws->lb[i]) ws->z[i] = ws->lb[i];
                if (ws->z[i] > ws->ub[i]) ws->z[i] = ws->ub[i];
            }
            sol->qp_iterations = 1;
        } else {
            for (size_t i = 0; i < n; i++) ws->z[i] = 0.0;
            double alpha = 0.01;
            for (size_t iter = 0; iter < prob->max_qp_iter; iter++) {
                for (size_t i = 0; i < n; i++) {
                    ws->grad[i] = ws->g[i];
                    for (size_t j = 0; j < n; j++)
                        ws->grad[i] += ws->H[i * n + j] * ws->z[j];
                }
                double grad_norm = 0.0;
                for (size_t i = 0; i < n; i++) {
                    double znew = ws->z[i] - alpha * ws->grad[i];
                    if (i < m) {
                        if (znew < ws->lb[i]) znew = ws->lb[i];
                        if (znew > ws->ub[i]) znew = ws->ub[i];
                    }
                    double diff = znew - ws->z[i];
                    grad_norm += diff * diff;
                    ws->z[i] = znew;
                }
                sol->qp_iterations = iter + 1;
                if (sqrt(grad_norm) < prob->qp_tolerance) break;
            }
        }
        free(H_copy);
        return 0;
    } else {
        for (size_t i = 0; i < n; i++) ws->z[i] = 0.0;
        return 0;
    }
}

static void smpc_extract_solution(const smpc_problem_t *prob,
                                  const smpc_workspace_t *ws,
                                  const double *x0,
                                  smpc_solution_t *sol)
{
    size_t nx = prob->system.nx, nu = prob->system.nu, N = prob->horizon;
    for (size_t k = 0; k < N; k++)
        for (size_t i = 0; i < nu; i++)
            sol->u_opt[k * nu + i] = ws->z[k * (nx + nu) + nx + i];
    memcpy(sol->x_pred, x0, nx * sizeof(double));
    for (size_t k = 0; k < N; k++) {
        double *xk = &sol->x_pred[k * nx];
        double *uk = &sol->u_opt[k * nu];
        double *xk1 = &sol->x_pred[(k + 1) * nx];
        memset(xk1, 0, nx * sizeof(double));
        for (size_t i = 0; i < nx; i++) {
            for (size_t j = 0; j < nx; j++)
                xk1[i] += prob->system.A[i * nx + j] * xk[j];
            for (size_t j = 0; j < nu; j++)
                xk1[i] += prob->system.B[i * nu + j] * uk[j];
        }
    }
}

void smpc_solution_free(smpc_solution_t *sol)
{
    if (!sol) return;
    free(sol->u_opt); sol->u_opt = NULL;
    free(sol->x_pred); sol->x_pred = NULL;
    free(sol->x_cov_diag); sol->x_cov_diag = NULL;
}

void smpc_workspace_free(smpc_workspace_t *ws)
{
    if (!ws) return;
    free(ws->H); free(ws->g); free(ws->z);
    free(ws->grad); free(ws->search_dir);
    free(ws->lb); free(ws->ub); free(ws->tightening);
    free(ws->A_ineq); free(ws->tmp1); free(ws->tmp2);
    memset(ws, 0, sizeof(smpc_workspace_t));
}

void smpc_problem_free(smpc_problem_t *prob)
{
    if (!prob) return;
    stochastic_linear_system_free(&prob->system);
    chance_constraint_set_free(&prob->constraints);
    stochastic_cost_free(&prob->cost);
    memset(prob, 0, sizeof(smpc_problem_t));
}

void smpc_solution_print(const smpc_solution_t *sol)
{
    if (!sol) return;
    printf("=== SMPC Solution ===\n");
    printf("Status: %d  Feasible: %d  J*: %.6f\n",
           sol->status, sol->feasible, sol->J_opt);
    printf("QP iterations: %zu  Constraint margin: %.6e\n",
           sol->qp_iterations, sol->constraint_margin);
}

int smpc_check_recursive_feasibility(const smpc_problem_t *prob,
                                     const smpc_solution_t *sol)
{
    if (!prob || !sol || !sol->feasible) return 0;
    size_t nx = prob->system.nx, nu = prob->system.nu, N = prob->horizon;
    double *xN = &sol->x_pred[N * nx];
    int terminal_ok = 1;
    if (prob->constraints.x_min && prob->constraints.x_max) {
        for (size_t i = 0; i < nx; i++) {
            if (xN[i] < prob->constraints.x_min[i] ||
                xN[i] > prob->constraints.x_max[i]) {
                terminal_ok = 0; break;
            }
        }
    }
    int input_ok = 1;
    if (prob->constraints.u_min && prob->constraints.u_max) {
        for (size_t i = 0; i < nu; i++) {
            if (sol->u_opt[i] < prob->constraints.u_min[i] ||
                sol->u_opt[i] > prob->constraints.u_max[i]) {
                input_ok = 0; break;
            }
        }
    }
    return terminal_ok && input_ok;
}

static void matrix_multiply(const double *A, const double *B, double *C,
                            size_t m, size_t n, size_t p)
{
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < p; j++) {
            C[i * p + j] = 0.0;
            for (size_t k = 0; k < n; k++)
                C[i * p + j] += A[i * n + k] * B[k * p + j];
        }
}

static void matrix_transpose_multiply(const double *A, const double *B,
                                       double *C, size_t m, size_t n, size_t p)
{
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < p; j++) {
            C[i * p + j] = 0.0;
            for (size_t k = 0; k < n; k++)
                C[i * p + j] += A[k * m + i] * B[k * p + j];
        }
}

static void matrix_add(double *A, const double *B, size_t rows, size_t cols)
{
    for (size_t i = 0; i < rows * cols; i++)
        A[i] += B[i];
}

static int matrix_cholesky(double *A, size_t n)
{
    for (size_t j = 0; j < n; j++) {
        double sum = 0.0;
        for (size_t k = 0; k < j; k++)
            sum += A[j * n + k] * A[j * n + k];
        double diag = A[j * n + j] - sum;
        if (diag <= 0.0) return -1;
        A[j * n + j] = sqrt(diag);
        double inv_diag = 1.0 / A[j * n + j];
        for (size_t i = j + 1; i < n; i++) {
            sum = 0.0;
            for (size_t k = 0; k < j; k++)
                sum += A[i * n + k] * A[j * n + k];
            A[i * n + j] = (A[i * n + j] - sum) * inv_diag;
        }
    }
    return 0;
}

static void matrix_forward_substitution(const double *L, const double *b,
                                         double *x, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        double sum = 0.0;
        for (size_t j = 0; j < i; j++)
            sum += L[i * n + j] * x[j];
        x[i] = (b[i] - sum) / L[i * n + i];
    }
}

static void matrix_backward_substitution(const double *U, const double *b,
                                          double *x, size_t n)
{
    for (size_t i = n; i-- > 0; ) {
        double sum = 0.0;
        for (size_t j = i + 1; j < n; j++)
            sum += U[j * n + i] * x[j];
        x[i] = (b[i] - sum) / U[i * n + i];
    }
}
