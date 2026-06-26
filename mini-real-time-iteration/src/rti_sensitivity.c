/**
 * @file rti_sensitivity.c
 * @brief Sensitivity computation for QP update in RTI feedback phase.
 * L4: Robinson Implicit Function Theorem, KKT factorization reuse.
 * L5: LU factorization, forward/back substitution, QP sensitivity.
 */
#include "rti_sensitivity.h"
#include "rti_qp_solver.h"
#include "rti_condensing.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

static int lu_factorize(double *A, int n, int *ipiv) {
    for (int col = 0; col < n; col++) {
        ipiv[col] = col;
        double max_val = fabs(A[col*n + col]);
        int max_row = col;
        for (int r = col + 1; r < n; r++) {
            double v = fabs(A[r*n + col]);
            if (v > max_val) { max_val = v; max_row = r; }
        }
        if (max_val < 1e-14) return -1;
        if (max_row != col) {
            for (int c = 0; c < n; c++) {
                double tmp = A[col*n + c];
                A[col*n + c] = A[max_row*n + c];
                A[max_row*n + c] = tmp;
            }
            ipiv[col] = max_row;
        }
        double pivot = A[col*n + col];
        for (int r = col + 1; r < n; r++) {
            double factor = A[r*n + col] / pivot;
            A[r*n + col] = factor;
            for (int c = col + 1; c < n; c++)
                A[r*n + c] -= factor * A[col*n + c];
        }
    }
    return 0;
}

static void lu_solve(const double *LU, const int *ipiv, const double *b,
                      double *x, int n) {
    for (int i = 0; i < n; i++) x[i] = b[i];
    for (int i = 0; i < n; i++) {
        int pi = ipiv[i];
        if (pi != i) { double tmp = x[i]; x[i] = x[pi]; x[pi] = tmp; }
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++)
            x[i] -= LU[i*n + j] * x[j];
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++)
            x[i] -= LU[i*n + j] * x[j];
        x[i] /= LU[i*n + i];
    }
}

int rti_sensitivity_factorize(rti_sensitivity_t *sens, const double *H,
                               const double *A, int nz, int neq) {
    if (!sens || !H || !A || nz <= 0 || neq < 0) return -1;
    int n = nz + neq;
    sens->n = n;
    sens->factorized = 0;
    free(sens->M); free(sens->ipiv);
    sens->M    = (double*)calloc((size_t)n * n, sizeof(double));
    sens->ipiv = (int*)calloc(n, sizeof(int));
    if (!sens->M || !sens->ipiv) return -1;
    for (int i = 0; i < nz; i++)
        for (int j = 0; j < nz; j++)
            sens->M[i*n + j] = H[i*nz + j];
    for (int i = 0; i < neq; i++)
        for (int j = 0; j < nz; j++) {
            sens->M[j*n + (nz + i)] = A[i*nz + j];
            sens->M[(nz + i)*n + j] = A[i*nz + j];
        }
    int ret = lu_factorize(sens->M, n, sens->ipiv);
    if (ret == 0) sens->factorized = 1;
    return ret;
}

int rti_sensitivity_update_gradient(rti_sensitivity_t *sens, const double *g) {
    if (!sens || !sens->M || !sens->ipiv || !sens->factorized || !g) return -1;
    int n = sens->n;
    free(sens->rhs_g);
    sens->rhs_g = (double*)calloc(n, sizeof(double));
    if (!sens->rhs_g) return -1;
    double *rhs = (double*)calloc(n, sizeof(double));
    if (!rhs) { free(sens->rhs_g); sens->rhs_g = NULL; return -1; }
    for (int i = 0; i < n; i++)
        rhs[i] = (i < n/2) ? -g[i] : 0.0;
    lu_solve(sens->M, sens->ipiv, rhs, sens->rhs_g, n);
    free(rhs);
    return 0;
}

int rti_sensitivity_update_constraint(rti_sensitivity_t *sens, const double *b) {
    if (!sens || !sens->M || !sens->ipiv || !sens->factorized || !b) return -1;
    int n = sens->n;
    free(sens->rhs_b);
    sens->rhs_b = (double*)calloc(n, sizeof(double));
    if (!sens->rhs_b) return -1;
    double *rhs = (double*)calloc(n, sizeof(double));
    if (!rhs) { free(sens->rhs_b); sens->rhs_b = NULL; return -1; }
    for (int i = 0; i < n; i++)
        rhs[i] = (i < n/2) ? -b[i] : 0.0;
    lu_solve(sens->M, sens->ipiv, rhs, sens->rhs_b, n);
    free(rhs);
    return 0;
}

void rti_sensitivity_compute_dz(const rti_sensitivity_t *sens, double *dz_out) {
    if (!sens || !dz_out) return;
    int n = sens->n;
    for (int i = 0; i < n; i++) {
        dz_out[i] = 0.0;
        if (sens->rhs_g) dz_out[i] += sens->rhs_g[i];
        if (sens->rhs_b) dz_out[i] += sens->rhs_b[i];
    }
}

int rti_sensitivity_dzdp(const rti_sensitivity_t *sens, const double *dFdp,
                          int np, int nz, int neq, double *dz_dp_out) {
    if (!sens || !sens->M || !sens->ipiv || !sens->factorized || !dFdp || !dz_dp_out)
        return -1;
    int N = sens->n;
    (void)nz; (void)neq;
    double *rhs = (double*)calloc(N, sizeof(double));
    double *sol = (double*)calloc(N, sizeof(double));
    if (!rhs || !sol) { free(rhs); free(sol); return -1; }
    for (int p = 0; p < np; p++) {
        for (int i = 0; i < N; i++)
            rhs[i] = -dFdp[p*N + i];
        lu_solve(sens->M, sens->ipiv, rhs, sol, N);
        for (int i = 0; i < nz; i++)
            dz_dp_out[p*nz + i] = sol[i];
    }
    free(rhs); free(sol);
    return 0;
}

int rti_sensitivity_solve(rti_sensitivity_t *sens, double *b) {
    if (!sens || !sens->M || !sens->ipiv || !sens->factorized || !b) return -1;
    int n = sens->n;
    double *x = (double*)calloc(n, sizeof(double));
    if (!x) return -1;
    lu_solve(sens->M, sens->ipiv, b, x, n);
    for (int i = 0; i < n; i++) b[i] = x[i];
    free(x);
    return 0;
}

/* ================================================================
 * L2+L5: Full preparation step for RTI.
 * Build full-space QP, condense to control-space, factorize.
 * This is the main computation during the preparation phase.
 * ================================================================ */
int rti_preparation_step(rti_solver_t *solver,
                          const double *Q_diag, const double *R_diag,
                          const double *P_diag, const double *x_ref,
                          const double *u_ref, const double *A,
                          const double *B, const double *r,
                          void *user) {
    if (!solver) return -1;
    (void)user;
    rti_config_t *cfg = &solver->config;
    int N = cfg->N, nx = cfg->nx, nu = cfg->nu;
    int nz = (N+1)*nx + N*nu;
    int nv = N*nu;

    memset(solver->qp.H, 0, (size_t)nz * nz * sizeof(double));
    memset(solver->qp.g, 0, nz * sizeof(double));

    /* Build block-diagonal Hessian */
    for (int k = 0; k < N; k++) {
        for (int i = 0; i < nx; i++)
            solver->qp.H[(k*(nx+nu)+i)*nz + (k*(nx+nu)+i)] = Q_diag[i];
        for (int i = 0; i < nu; i++)
            solver->qp.H[(k*(nx+nu)+nx+i)*nz + (k*(nx+nu)+nx+i)] = R_diag[i];
    }
    for (int i = 0; i < nx; i++)
        solver->qp.H[(N*(nx+nu)+i)*nz + (N*(nx+nu)+i)] = P_diag[i];

    /* Build gradient */
    double *g_x = (double*)calloc((N+1)*nx, sizeof(double));
    double *g_u = (double*)calloc(N*nu, sizeof(double));
    if (!g_x || !g_u) { free(g_x); free(g_u); return -1; }

    for (int k = 0; k < N; k++) {
        for (int i = 0; i < nx; i++)
            g_x[k*nx + i] = Q_diag[i] * (solver->traj.node[k].x[i] - x_ref[k*nx + i]);
        for (int i = 0; i < nu; i++)
            g_u[k*nu + i] = R_diag[i] * (solver->traj.node[k].u[i] - u_ref[k*nu + i]);
    }
    for (int i = 0; i < nx; i++)
        g_x[N*nx + i] = P_diag[i] * (solver->traj.node[N].x[i] - x_ref[N*nx + i]);

    for (int k = 0; k < N; k++) {
        for (int i = 0; i < nx; i++)
            solver->qp.g[k*(nx+nu) + i] = g_x[k*nx + i];
        for (int i = 0; i < nu; i++)
            solver->qp.g[k*(nx+nu) + nx + i] = g_u[k*nu + i];
    }
    for (int i = 0; i < nx; i++)
        solver->qp.g[N*(nx+nu) + i] = g_x[N*nx + i];

    /* Condense and factorize */
    if (cfg->condense) {
        rti_condensing_compute_Se(A, B, r, N, nx, nu, solver->cqp.S, solver->cqp.e);
        rti_condense_hessian(solver->cqp.S, Q_diag, R_diag, P_diag, N, nx, nu, solver->cqp.Hc);
        rti_condense_gradient(solver->cqp.S, g_x, g_u, N, nx, nu, solver->cqp.gc);
        rti_cholesky(solver->cqp.Hc, nv);
    }

    free(g_x); free(g_u);
    solver->phase = RTI_PHASE_PREPARATION;
    return 0;
}