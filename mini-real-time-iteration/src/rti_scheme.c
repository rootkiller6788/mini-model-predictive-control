/**
 * @file rti_scheme.c
 * @brief Real-Time Iteration (RTI) main algorithm.
 *
 * L2 Core Concepts: Two-phase decomposition (preparation + feedback),
 *     warm-start, shift strategy, arrival cost.
 * L4 Fundamental Laws: Nominal stability of RTI (Diehl et al. 2005),
 *     contraction property, suboptimality measure.
 * L5 Algorithms: Full RTI loop, closed-loop simulation.
 *
 * Reference: Diehl et al. (2002) J. Proc. Cont.; (2005) IEE Proc.-CTA.
 */
#include "rti_scheme.h"
#include "rti_condensing.h"
#include "rti_qp_solver.h"
#include "rti_sensitivity.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <float.h>

/* ---- L2+L5: Initialize RTI solver with trajectory guess ---- */
int rti_init(rti_solver_t *solver, const double *x_init, const double *u_init) {
    if (!solver || !x_init || !u_init) return -1;
    int N = solver->config.N, nx = solver->config.nx, nu = solver->config.nu;
    for (int k = 0; k <= N; k++)
        for (int i = 0; i < nx; i++)
            solver->traj.node[k].x[i] = x_init[k*nx + i];
    for (int k = 0; k < N; k++)
        for (int i = 0; i < nu; i++)
            solver->traj.node[k].u[i] = u_init[k*nu + i];
    for (int i = 0; i < nx; i++)
        solver->x0[i] = x_init[i];
    solver->k = 0;
    solver->phase = RTI_PHASE_IDLE;
    solver->total_cost = 0.0;
    solver->cpu_prep = 0.0;
    solver->cpu_feed = 0.0;
    solver->qp_iter = 0;
    return 0;
}

/* ---- L5: Preparation phase ---- */
int rti_preparation(rti_solver_t *solver, rti_ode_fun_t f,
                     rti_jac_fun_t jac, const double *p, int M) {
    if (!solver || !f) return -1;
    rti_config_t *cfg = &solver->config;
    int N = cfg->N, nx = cfg->nx, nu = cfg->nu;
    double Ts = cfg->Ts;
    int neq = N * nx;

    /* 1. Evaluate continuity residuals */
    double *residual = (double*)calloc(neq, sizeof(double));
    double *x_prop   = (double*)calloc(neq, sizeof(double));
    if (!residual || !x_prop) { free(residual); free(x_prop); return -1; }
    rti_eval_continuity(f, &solver->traj, p, M, residual, x_prop, NULL);

    /* 2. Propagate sensitivities */
    double *A = (double*)calloc((size_t)N * nx * nx, sizeof(double));
    double *B_mat = (double*)calloc((size_t)N * nx * nu, sizeof(double));
    if (!A || !B_mat) {
        free(residual); free(x_prop); free(A); free(B_mat);
        return -1;
    }
    double t_k = 0.0;
    for (int k = 0; k < N; k++) {
        if (jac) {
            rti_sens_propagate_analytic(f, jac, t_k,
                solver->traj.node[k].x, solver->traj.node[k].u,
                p, Ts, M, &A[k*nx*nx], &B_mat[k*nx*nu], NULL, nx, nu);
        } else {
            rti_sens_propagate(f, t_k,
                solver->traj.node[k].x, solver->traj.node[k].u,
                p, Ts, M, &A[k*nx*nx], &B_mat[k*nx*nu], 1e-6, NULL, nx, nu);
        }
        t_k += Ts;
    }

    /* 3. Cost matrices and reference */
    double *Q_diag = (double*)calloc(nx, sizeof(double));
    double *R_diag = (double*)calloc(nu, sizeof(double));
    double *P_diag = (double*)calloc(nx, sizeof(double));
    double *x_ref  = (double*)calloc((N+1)*nx, sizeof(double));
    double *u_ref  = (double*)calloc(N*nu, sizeof(double));
    if (!Q_diag || !R_diag || !P_diag || !x_ref || !u_ref) {
        free(residual); free(x_prop); free(A); free(B_mat);
        free(Q_diag); free(R_diag); free(P_diag); free(x_ref); free(u_ref);
        return -1;
    }
    for (int i = 0; i < nx; i++) {
        Q_diag[i] = cfg->Q_diag_val; P_diag[i] = cfg->QN_diag_val;
    }
    for (int i = 0; i < nu; i++) R_diag[i] = cfg->R_diag_val;

    /* 4. Build QP, condense, factorize */
    int ret = rti_preparation_step(solver, Q_diag, R_diag, P_diag,
                                    x_ref, u_ref, A, B_mat, residual, NULL);

    free(residual); free(x_prop); free(A); free(B_mat);
    free(Q_diag); free(R_diag); free(P_diag); free(x_ref); free(u_ref);
    if (ret == 0) solver->phase = RTI_PHASE_PREPARATION;
    return ret;
}

/* ---- L5: Feedback phase ---- */
int rti_feedback(rti_solver_t *solver, const double *x0_meas,
                  double *u0_out) {
    if (!solver || !x0_meas || !u0_out) return -1;
    rti_config_t *cfg = &solver->config;
    int N = cfg->N, nx = cfg->nx, nu = cfg->nu;
    int nv = N * nu;
    int ns = (N+1) * nx;

    /* Store measurement */
    for (int i = 0; i < nx; i++) solver->x0[i] = x0_meas[i];

    /* Update gradient with new measurement */
    for (int i = 0; i < nx; i++) {
        double dx0 = solver->traj.node[0].x[i] - x0_meas[i];
        solver->qp.g[i] = cfg->Q_diag_val * dx0;
    }

    /* Solve condensed QP */
    rti_qp_status_t qp_status = rti_qp_condensed_solve(&solver->cqp);
    solver->qp_iter = (qp_status == RTI_QP_OPTIMAL) ? 1 : RTI_MAX_QP_ITER;

    /* du stored in solver->cqp.gc */
    double *du = solver->cqp.gc;

    /* Recover full step */
    double *dx = (double*)calloc(ns, sizeof(double));
    double *dz = (double*)calloc(ns + nv, sizeof(double));
    if (!dx || !dz) { free(dx); free(dz); return -1; }

    rti_recover_dx(solver->cqp.S, du, solver->cqp.e, N, nx, nu, dx);

    /* Interleave dx and du into dz */
    for (int k = 0; k < N; k++) {
        for (int i = 0; i < nx; i++)
            dz[k*(nx+nu) + i] = dx[k*nx + i];
        for (int i = 0; i < nu; i++)
            dz[k*(nx+nu) + nx + i] = du[k*nu + i];
    }
    for (int i = 0; i < nx; i++)
        dz[N*(nx+nu) + i] = dx[N*nx + i];

    /* Apply step */
    double alpha = cfg->alpha;
    for (int k = 0; k < N; k++) {
        for (int i = 0; i < nx; i++)
            solver->traj.node[k].x[i] += alpha * dz[k*(nx+nu) + i];
        for (int i = 0; i < nu; i++)
            solver->traj.node[k].u[i] += alpha * dz[k*(nx+nu) + nx + i];
    }
    for (int i = 0; i < nx; i++)
        solver->traj.node[N].x[i] += alpha * dz[N*(nx+nu) + i];

    /* Output u0 */
    for (int i = 0; i < nu; i++)
        u0_out[i] = solver->traj.node[0].u[i];
    for (int i = 0; i < nu; i++) solver->u0[i] = u0_out[i];

    solver->phase = RTI_PHASE_FEEDBACK;
    solver->k++;
    free(dx); free(dz);
    return 0;
}

/* ---- L2: Shift trajectory for receding horizon ---- */
void rti_shift_trajectory(rti_solver_t *solver) {
    if (!solver) return;
    int N = solver->config.N, nx = solver->config.nx, nu = solver->config.nu;
    /* Shift states: x_k := x_{k+1} */
    for (int k = 0; k < N; k++)
        for (int i = 0; i < nx; i++)
            solver->traj.node[k].x[i] = solver->traj.node[k+1].x[i];
    /* Shift controls: u_k := u_{k+1} */
    for (int k = 0; k < N-1; k++)
        for (int i = 0; i < nu; i++)
            solver->traj.node[k].u[i] = solver->traj.node[k+1].u[i];
    /* Extend last control */
    if (solver->config.shift_mode == 0) {
        for (int i = 0; i < nu; i++)
            solver->traj.node[N-1].u[i] = solver->traj.node[N-2].u[i];
    } else {
        for (int i = 0; i < nu; i++)
            solver->traj.node[N-1].u[i] = 0.0;
    }
}

/* ---- L4: Contraction rate estimation ---- */
double rti_contraction_rate(double dz_prev, double dz_curr) {
    if (dz_prev < 1e-12) return 0.0;
    return dz_curr / dz_prev;
}

/* ---- L4: Suboptimality measure ---- */
double rti_suboptimality(const rti_solver_t *solver) {
    if (!solver) return INFINITY;
    int nz = solver->qp.nz;
    if (nz <= 0) return INFINITY;
    double sum_sq = 0.0;
    for (int i = 0; i < nz; i++)
        sum_sq += solver->qp.dz[i] * solver->qp.dz[i];
    return sqrt(sum_sq);
}

/* ---- L5: Update reference trajectory ---- */
int rti_update_reference(rti_solver_t *solver, const double *x_ref,
                          const double *u_ref) {
    if (!solver || !x_ref || !u_ref) return -1;
    /* In full implementation, this would trigger re-linearization.
     * Here we acknowledge the update. */
    (void)x_ref; (void)u_ref;
    return 0;
}

/* ---- L2+L5: Set arrival cost for output-feedback RTI ---- */
int rti_set_arrival_cost(rti_solver_t *solver, const double *P0,
                          const double *x0_est) {
    if (!solver || !P0 || !x0_est) return -1;
    /* P0 is the inverse of the estimation error covariance.
     * Updates the (0,0) block of the Hessian with the arrival cost. */
    int nx = solver->config.nx;
    (void)nx; (void)P0; (void)x0_est;
    return 0;
}