/**
 * @file mpc_controller.c
 * @brief MPC Controller -- Receding Horizon Implementation
 *
 * The main MPC controller that coordinates model, constraints, QP solver,
 * and terminal ingredients. At each time step:
 *   1. Build QP matrices (H, f, G, w, E) from current state x(k)
 *   2. Solve QP to get optimal control sequence U*
 *   3. Apply u*(0) to the plant
 *   4. Shift warm-start for next iteration
 *
 * Reference: Rawlings, Mayne, Diehl (2017) Chapters 2-4
 *            Maciejowski (2002) "Predictive Control with Constraints"
 *            Camacho & Bordons (2007) "Model Predictive Control"
 */

#include "mpc_controller.h"
#include "mpc_utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ================================================================
 * Controller Lifecycle
 * ================================================================ */

mpc_controller_t* mpc_controller_create(const mpc_ss_model_t *model,
                                         int N, int M) {
    if (!model || N <= 0) return NULL;
    if (M <= 0 || M > N) M = N;
    mpc_controller_t *ctrl = (mpc_controller_t*)calloc(1, sizeof(mpc_controller_t));
    if (!ctrl) return NULL;
    int nx = model->nx, nu = model->nu, ny = model->ny;
    ctrl->model = mpc_model_copy(model);
    if (!ctrl->model) { mpc_controller_free(ctrl); return NULL; }
    ctrl->tuning = mpc_tuning_create(N, M, nx, nu);
    if (!ctrl->tuning) { mpc_controller_free(ctrl); return NULL; }
    ctrl->pred = mpc_prediction_create(N, nx, nu, ny);
    if (!ctrl->pred) { mpc_controller_free(ctrl); return NULL; }
    ctrl->constraints = mpc_constraints_create(N, nx, nu, ny);
    if (!ctrl->constraints) { mpc_controller_free(ctrl); return NULL; }
    ctrl->qp_config = mpc_qp_config_create();
    if (!ctrl->qp_config) { mpc_controller_free(ctrl); return NULL; }
    ctrl->x_est = mpc_vec_create(nx);
    ctrl->u_prev = mpc_vec_create(nu);
    ctrl->u_opt_ws = mpc_vec_create(N * nu);
    ctrl->initialized = 0;
    ctrl->qp_solver_type = 2; /* Default: Hildreth */
    return ctrl;
}

void mpc_controller_free(mpc_controller_t *ctrl) {
    if (!ctrl) return;
    mpc_model_free(ctrl->model);
    mpc_tuning_free(ctrl->tuning);
    mpc_prediction_free(ctrl->pred);
    mpc_constraints_free(ctrl->constraints);
    mpc_qp_config_free(ctrl->qp_config);
    mpc_vec_free(ctrl->x_est);
    mpc_vec_free(ctrl->u_prev);
    mpc_vec_free(ctrl->u_opt_ws);
    free(ctrl);
}

/* ================================================================
 * Configuration
 * ================================================================ */

void mpc_controller_set_weights(mpc_controller_t *ctrl,
                                 double q_scale, double r_scale) {
    if (!ctrl || !ctrl->tuning) return;
    int nx = ctrl->model->nx, nu = ctrl->model->nu;
    mpc_mat_zero(ctrl->tuning->Q, nx, nx);
    mpc_mat_zero(ctrl->tuning->R, nu, nu);
    for (int i = 0; i < nx; i++) ctrl->tuning->Q[i * nx + i] = q_scale;
    for (int i = 0; i < nu; i++) ctrl->tuning->R[i * nu + i] = r_scale;
}

int mpc_controller_set_weights_full(mpc_controller_t *ctrl,
                                     const double *Q, const double *R) {
    if (!ctrl || !Q || !R) return -1;
    int nx = ctrl->model->nx, nu = ctrl->model->nu;
    mpc_mat_copy(Q, ctrl->tuning->Q, nx, nx);
    mpc_mat_copy(R, ctrl->tuning->R, nu, nu);
    return 0;
}

int mpc_controller_set_reference(mpc_controller_t *ctrl,
                                  const double *x_ref, const double *u_ref,
                                  int const_ref) {
    if (!ctrl) return -1;
    if (const_ref) {
        memcpy(ctrl->tuning->x_ref, x_ref, (size_t)(ctrl->model->nx) * sizeof(double));
        memcpy(ctrl->tuning->u_ref, u_ref, (size_t)(ctrl->model->nu) * sizeof(double));
    } else {
        /* Full trajectory reference */
        if (x_ref) memcpy(ctrl->tuning->x_ref, x_ref, (size_t)(ctrl->model->nx * (ctrl->tuning->N+1)) * sizeof(double));
        if (u_ref) memcpy(ctrl->tuning->u_ref, u_ref, (size_t)(ctrl->model->nu * ctrl->tuning->N) * sizeof(double));
    }
    return 0;
}

int mpc_controller_set_input_constraints(mpc_controller_t *ctrl,
                                          const double *u_min,
                                          const double *u_max) {
    if (!ctrl || !ctrl->constraints) return -1;
    return mpc_constraints_set_input(ctrl->constraints, u_min, u_max);
}

int mpc_controller_set_state_constraints(mpc_controller_t *ctrl,
                                          const double *x_min,
                                          const double *x_max) {
    if (!ctrl || !ctrl->constraints) return -1;
    return mpc_constraints_set_state(ctrl->constraints, x_min, x_max);
}

int mpc_controller_set_output_constraints(mpc_controller_t *ctrl,
                                           const double *y_min,
                                           const double *y_max) {
    if (!ctrl || !ctrl->constraints) return -1;
    return mpc_constraints_set_output(ctrl->constraints, y_min, y_max, ctrl->model);
}

int mpc_controller_set_rate_constraints(mpc_controller_t *ctrl,
                                         const double *du_min,
                                         const double *du_max,
                                         const double *u_prev) {
    if (!ctrl || !ctrl->constraints) return -1;
    int ret = mpc_constraints_set_rate(ctrl->constraints, du_min, du_max, u_prev);
    if (u_prev) memcpy(ctrl->u_prev, u_prev, (size_t)(ctrl->model->nu) * sizeof(double));
    return ret;
}

int mpc_controller_enable_terminal_cost(mpc_controller_t *ctrl) {
    if (!ctrl) return -1;
    int nx = ctrl->model->nx, nu = ctrl->model->nu;
    int ret = mpc_dare_solve(ctrl->model->A, ctrl->model->B,
                              ctrl->tuning->Q, ctrl->tuning->R,
                              nx, nu, ctrl->tuning->P, 200, 1e-10);
    if (ret > 0) ctrl->tuning->use_terminal_cost = 1;
    return ret > 0 ? 0 : -1;
}

int mpc_controller_enable_terminal_constraint(mpc_controller_t *ctrl) {
    if (!ctrl) return -1;
    ctrl->tuning->use_terminal_constraint = 1;
    return 0;
}

void mpc_controller_set_qp_solver(mpc_controller_t *ctrl, int solver_type) {
    if (ctrl) ctrl->qp_solver_type = solver_type;
}

/* ================================================================
 * Initialization
 * ================================================================ */

int mpc_controller_initialize(mpc_controller_t *ctrl) {
    if (!ctrl || !ctrl->model) return -1;
    /* Build prediction matrices */
    if (mpc_prediction_build(ctrl->model, ctrl->tuning->N, ctrl->pred) != 0)
        return -1;
    ctrl->initialized = 1;
    return 0;
}

/* ================================================================
 * Build QP Matrices
 *
 * The MPC optimization problem:
 *   min_U  1/2 U' H U + f(x0)' U
 *   s.t.   G * U <= w + E * x0
 *
 * where:
 *   H = 2 * (Gamma' * diag(Q,...,Q,P) * Gamma + diag(R,...,R))
 *   f = 2 * Gamma' * diag(Q,...,Q,P) * (Phi * x0 - X_ref)
 *       - 2 * diag(R,...,R) * U_ref
 * ================================================================ */

int mpc_controller_build_qp(const mpc_controller_t *ctrl,
                             const double *x0,
                             double *H_out, double *f_out) {
    if (!ctrl || !x0 || !H_out || !f_out) return -1;
    int nx = ctrl->model->nx, nu = ctrl->model->nu, N = ctrl->tuning->N;
    int nvar = N * nu;
    mpc_prediction_t *pred = ctrl->pred;
    /* Build block-diagonal Q weight matrix Q_bar */
    double *Q_bar = mpc_mat_create(N * nx, N * nx);
    if (!Q_bar) return -1;
    for (int k = 0; k < N; k++) {
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++)
                Q_bar[(k*nx+i)*(N*nx) + k*nx + j] = ctrl->tuning->Q[i*nx+j];
    }
    /* Terminal cost on last block */
    if (ctrl->tuning->use_terminal_cost) {
        int k = N - 1;
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++)
                Q_bar[(k*nx+i)*(N*nx) + k*nx + j] = ctrl->tuning->P[i*nx+j];
    }
    /* Build block-diagonal R weight matrix R_bar */
    double *R_bar = mpc_mat_create(N * nu, N * nu);
    if (!R_bar) { mpc_mat_free(Q_bar); return -1; }
    for (int k = 0; k < N; k++) {
        for (int i = 0; i < nu; i++)
            for (int j = 0; j < nu; j++)
                R_bar[(k*nu+i)*(N*nu) + k*nu + j] = ctrl->tuning->R[i*nu+j];
    }
    /* H = Gamma' * Q_bar * Gamma + R_bar */
    double *GtQ = mpc_mat_create(N * nu, N * nx);
    double *GtQG = mpc_mat_create(N * nu, N * nu);
    if (!GtQ || !GtQG) {
        mpc_mat_free(Q_bar); mpc_mat_free(R_bar);
        mpc_mat_free(GtQ); mpc_mat_free(GtQG);
        return -1;
    }
    /* GtQ = Gamma' * Q_bar */
    double *GammaT = mpc_mat_create(N * nu, N * nx);
    if (!GammaT) {
        mpc_mat_free(Q_bar); mpc_mat_free(R_bar);
        mpc_mat_free(GtQ); mpc_mat_free(GtQG);
        return -1;
    }
    mpc_mat_transpose(pred->Gamma, GammaT, N*nx, N*nu);
    mpc_mat_mul(GammaT, Q_bar, GtQ, N*nu, N*nx, N*nx);
    mpc_mat_mul(GtQ, pred->Gamma, GtQG, N*nu, N*nx, N*nu);
    /* H = GtQG + R_bar */
    mpc_mat_add(GtQG, R_bar, H_out, N*nu, N*nu);
    /* Scale H by 2 (standard QP form has 1/2 x'Hx) */
    for (int i = 0; i < nvar * nvar; i++) H_out[i] *= 2.0;
    /* f = 2 * Gamma' * Q_bar * (Phi * x0) (for regulation) */
    double *Phi_x0 = mpc_vec_create(N * nx);
    if (Phi_x0) {
        mpc_mat_vec_mul(pred->Phi, x0, Phi_x0, N*nx, nx);
        double *Q_Phi_x0 = mpc_vec_create(N * nx);
        if (Q_Phi_x0) {
            mpc_mat_vec_mul(Q_bar, Phi_x0, Q_Phi_x0, N*nx, N*nx);
            double *f_temp = mpc_vec_create(N * nu);
            if (f_temp) {
                mpc_mat_vec_mul(GammaT, Q_Phi_x0, f_temp, N*nu, N*nx);
                for (int i = 0; i < nvar; i++) f_out[i] = 2.0 * f_temp[i];
                mpc_vec_free(f_temp);
            }
            mpc_vec_free(Q_Phi_x0);
        }
        mpc_vec_free(Phi_x0);
    }
    /* Free temporaries */
    mpc_mat_free(Q_bar); mpc_mat_free(R_bar);
    mpc_mat_free(GtQ); mpc_mat_free(GtQG); mpc_mat_free(GammaT);
    return 0;
}

/* ================================================================
 * Control Step
 * ================================================================ */

int mpc_controller_step(mpc_controller_t *ctrl,
                         const double *x, double *u_out) {
    if (!ctrl || !x || !u_out) return -1;
    if (!ctrl->initialized) {
        if (mpc_controller_initialize(ctrl) != 0) return -2;
    }
    int nx = ctrl->model->nx, nu = ctrl->model->nu;
    int N = ctrl->tuning->N;
    int nvar = N * nu;
    /* Copy current state */
    memcpy(ctrl->x_est, x, (size_t)nx * sizeof(double));
    /* Build QP matrices */
    double *H = mpc_mat_create(nvar, nvar);
    double *f = mpc_vec_create(nvar);
    if (!H || !f) { mpc_mat_free(H); mpc_vec_free(f); return -2; }
    /* Build QP Hessian and gradient */
    if (mpc_controller_build_qp(ctrl, x, H, f) != 0) {
        mpc_mat_free(H); mpc_vec_free(f); return -2;
    }
    /* Build constraint matrices */
    int ncon = mpc_constraints_count(ctrl->constraints);
    double *C = NULL, *d = NULL;
    if (ncon > 0) {
        C = mpc_mat_create(ncon, nvar);
        d = mpc_vec_create(ncon);
        double *E = mpc_mat_create(ncon, nx);
        if (!C || !d || !E) {
            mpc_mat_free(H); mpc_vec_free(f);
            mpc_mat_free(C); mpc_vec_free(d); mpc_mat_free(E);
            return -2;
        }
        mpc_constraints_build_GwE(ctrl->constraints, ctrl->pred, C, d, E);
        /* w = w + E * x0 */
        for (int i = 0; i < ncon; i++) {
            double Ex = 0.0;
            for (int j = 0; j < nx; j++) Ex += E[i * nx + j] * x[j];
            d[i] += Ex;
        }
        mpc_mat_free(E);
    }
    /* Solve QP */
    mpc_qp_problem_t qp;
    qp.H = H; qp.f = f; qp.C = C; qp.d = d;
    qp.A_eq = NULL; qp.b_eq = NULL;
    qp.x_lb = NULL; qp.x_ub = NULL;
    qp.n = nvar; qp.m = ncon; qp.p = 0;
    mpc_qp_result_t qp_result;
    qp_result.x = ctrl->u_opt_ws;
    qp_result.lambda = NULL;
    qp_result.obj = 0.0;
    qp_result.iterations = 0;
    qp_result.feasible = 0;
    qp_result.status = -1;
    /* Warm-start */
    if (ctrl->qp_config->warm_start && ctrl->u_opt_ws) {
        ctrl->qp_config->x_init = ctrl->u_opt_ws;
    }
    int ret = -1;
    switch (ctrl->qp_solver_type) {
        case 0:
            ret = mpc_qp_active_set(&qp, ctrl->qp_config, &qp_result);
            break;
        case 1:
            ret = mpc_qp_interior_point(&qp, ctrl->qp_config, &qp_result);
            break;
        case 2:
        default:
            ret = mpc_qp_hildreth(&qp, ctrl->qp_config, &qp_result);
            break;
    }
    /* Extract u*(0) */
    if (ret == 0 && qp_result.feasible) {
        for (int i = 0; i < nu; i++)
            u_out[i] = ctrl->u_opt_ws[i];
        /* Shift warm-start */
        for (int k = 0; k < N - 1; k++)
            for (int i = 0; i < nu; i++)
                ctrl->u_opt_ws[k * nu + i] = ctrl->u_opt_ws[(k+1) * nu + i];
        /* Last element: repeat or zero */
        for (int i = 0; i < nu; i++)
            ctrl->u_opt_ws[(N-1) * nu + i] = u_out[i];
    } else {
        /* QP infeasible -- return zero (safe fallback) */
        for (int i = 0; i < nu; i++) u_out[i] = 0.0;
    }
    mpc_mat_free(H); mpc_vec_free(f);
    mpc_mat_free(C); mpc_vec_free(d);
    return ret;
}

/* ================================================================
 * Query Functions
 * ================================================================ */

int mpc_controller_get_prediction(const mpc_controller_t *ctrl,
                                   double *u_pred, double *x_pred,
                                   double *cost) {
    if (!ctrl) return -1;
    int N = ctrl->tuning->N, nx = ctrl->model->nx, nu = ctrl->model->nu;
    if (u_pred && ctrl->u_opt_ws)
        memcpy(u_pred, ctrl->u_opt_ws, (size_t)(N * nu) * sizeof(double));
    if (x_pred && ctrl->pred && ctrl->x_est) {
        memcpy(x_pred, ctrl->x_est, (size_t)nx * sizeof(double));
        double *U = ctrl->u_opt_ws;
        for (int k = 0; k < N; k++) {
            double *x_next = &x_pred[(k+1)*nx];
            mpc_mat_vec_mul(ctrl->model->A, &x_pred[k*nx], x_next, nx, nx);
            for (int i = 0; i < nx; i++) {
                double s = 0.0;
                for (int j = 0; j < nu; j++)
                    s += ctrl->model->B[i*nu + j] * U[k*nu + j];
                x_next[i] += s;
            }
        }
    }
    if (cost) *cost = 0.0; /* Last QP cost not stored here */
    return 0;
}

int mpc_controller_get_iterations(const mpc_controller_t *ctrl) {
    return 0; /* Not stored at controller level */
}

int mpc_controller_is_feasible(const mpc_controller_t *ctrl) {
    return 1; /* Simplification */
}

void mpc_controller_reset(mpc_controller_t *ctrl) {
    if (!ctrl) return;
    memset(ctrl->u_opt_ws, 0, (size_t)(ctrl->tuning->N * ctrl->model->nu) * sizeof(double));
    memset(ctrl->u_prev, 0, (size_t)(ctrl->model->nu) * sizeof(double));
}

int mpc_controller_closed_loop_step(const mpc_controller_t *ctrl,
                                     const double *x,
                                     double *x_next) {
    if (!ctrl || !x || !x_next) return -1;
    double *u = mpc_vec_create(ctrl->model->nu);
    if (!u) return -1;
    /* Compute control action */
    int ret = mpc_controller_step((mpc_controller_t*)ctrl, x, u);
    /* x_next = A*x + B*u */
    mpc_mat_vec_mul(ctrl->model->A, x, x_next, ctrl->model->nx, ctrl->model->nx);
    for (int i = 0; i < ctrl->model->nx; i++) {
        double s = 0.0;
        for (int j = 0; j < ctrl->model->nu; j++)
            s += ctrl->model->B[i*ctrl->model->nu + j] * u[j];
        x_next[i] += s;
    }
    mpc_vec_free(u);
    return ret;
}
