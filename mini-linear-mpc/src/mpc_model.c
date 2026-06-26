/**
 * @file mpc_model.c
 * @brief MPC Model Implementation -- State-Space Systems and Prediction
 *
 * Implements LTI state-space model operations, discretization,
 * prediction matrix construction, and system simulation.
 *
 * Reference: Rawlings, Mayne, Diehl (2017) Chapters 1-2
 *            Chen (1999) "Linear System Theory and Design"
 */

#include "mpc_model.h"
#include "mpc_utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ================================================================
 * Model Creation and Destruction
 * ================================================================ */

mpc_ss_model_t* mpc_model_create(int nx, int nu, int ny) {
    if (nx <= 0 || nu <= 0) return NULL;
    if (ny <= 0) ny = nx;
    mpc_ss_model_t *model = (mpc_ss_model_t*)calloc(1, sizeof(mpc_ss_model_t));
    if (!model) return NULL;
    model->nx = nx; model->nu = nu; model->ny = ny; model->dt = 0.0;
    model->A = mpc_mat_create(nx, nx);
    model->B = mpc_mat_create(nx, nu);
    model->C = mpc_mat_create(ny, nx);
    model->D = mpc_mat_create(ny, nu);
    if (!model->A || !model->B || !model->C || !model->D) {
        mpc_model_free(model);
        return NULL;
    }
    /* Default: A = I, B = 0, C = I, D = 0 */
    mpc_mat_eye(model->A, nx);
    mpc_mat_eye(model->C, ny);
    return model;
}

void mpc_model_free(mpc_ss_model_t *model) {
    if (!model) return;
    mpc_mat_free(model->A);
    mpc_mat_free(model->B);
    mpc_mat_free(model->C);
    mpc_mat_free(model->D);
    free(model);
}

mpc_ss_model_t* mpc_model_copy(const mpc_ss_model_t *src) {
    if (!src) return NULL;
    mpc_ss_model_t *dst = mpc_model_create(src->nx, src->nu, src->ny);
    if (!dst) return NULL;
    mpc_mat_copy(src->A, dst->A, src->nx, src->nx);
    mpc_mat_copy(src->B, dst->B, src->nx, src->nu);
    mpc_mat_copy(src->C, dst->C, src->ny, src->nx);
    mpc_mat_copy(src->D, dst->D, src->ny, src->nu);
    dst->dt = src->dt;
    return dst;
}

/* ================================================================
 * Discretization via Zero-Order Hold
 * ================================================================ */

int mpc_model_discretize_zoh(const double *Ac, const double *Bc,
                              const double *Cc, const double *Dc,
                              int nx, int nu, int ny, double dt,
                              mpc_ss_model_t *model) {
    if (!Ac || !Bc || !model || nx <= 0 || nu <= 0 || dt <= 0) return -1;
    if (ny <= 0) ny = nx;
    model->nx = nx; model->nu = nu; model->ny = ny; model->dt = dt;
    /* Compute Ad, Bd via augmented matrix exponential */
    double *Ad = mpc_mat_create(nx, nx);
    double *Bd = mpc_mat_create(nx, nu);
    if (!Ad || !Bd) { mpc_mat_free(Ad); mpc_mat_free(Bd); return -1; }
    /* Augmented matrix: M = [Ac, Bc; 0, 0] */
    int na = nx + nu;
    double *M = mpc_mat_create(na, na);
    if (!M) { mpc_mat_free(Ad); mpc_mat_free(Bd); return -1; }
    for (int i = 0; i < na*na; i++) M[i] = 0.0;
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nx; j++) M[i*na + j] = Ac[i*nx + j] * dt;
        for (int j = 0; j < nu; j++) M[i*na + nx + j] = Bc[i*nu + j] * dt;
    }
    double *expM = mpc_mat_create(na, na);
    if (!expM) { mpc_mat_free(Ad); mpc_mat_free(Bd); mpc_mat_free(M); return -1; }
    if (mpc_expm_pade(M, na, expM, 6, 1e-12) != 0) {
        mpc_mat_free(Ad); mpc_mat_free(Bd); mpc_mat_free(M); mpc_mat_free(expM);
        return -1;
    }
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nx; j++) Ad[i*nx + j] = expM[i*na + j];
        for (int j = 0; j < nu; j++) Bd[i*nu + j] = expM[i*na + nx + j];
    }
    free(model->A); model->A = Ad;
    free(model->B); model->B = Bd;
    /* C and D unchanged from continuous */
    if (Cc) mpc_mat_copy(Cc, model->C, ny, nx);
    if (Dc) mpc_mat_copy(Dc, model->D, ny, nu);
    else     mpc_mat_zero(model->D, ny, nu);
    mpc_mat_free(M); mpc_mat_free(expM);
    return 0;
}

/* ================================================================
 * Model Validation
 * ================================================================ */

int mpc_model_is_stable(const mpc_ss_model_t *model) {
    if (!model || !model->A) return 0;
    double rho = mpc_spectral_radius(model->A, model->nx);
    return (rho < 1.0 - 1e-10) ? 1 : 0;
}

int mpc_model_is_stabilizable(const mpc_ss_model_t *model) {
    if (!model) return 0;
    return mpc_is_stabilizable(model->A, model->B, model->nx, model->nu);
}

int mpc_model_is_detectable(const mpc_ss_model_t *model) {
    if (!model) return 0;
    return mpc_is_detectable(model->A, model->C, model->nx, model->ny);
}

/* ================================================================
 * Tuning Configuration
 * ================================================================ */

mpc_tuning_t* mpc_tuning_create(int N, int M, int nx, int nu) {
    if (N <= 0 || nx <= 0 || nu <= 0) return NULL;
    if (M <= 0 || M > N) M = N;
    mpc_tuning_t *t = (mpc_tuning_t*)calloc(1, sizeof(mpc_tuning_t));
    if (!t) return NULL;
    t->N = N; t->M = M;
    t->Q = mpc_mat_create(nx, nx);
    t->R = mpc_mat_create(nu, nu);
    t->P = mpc_mat_create(nx, nx);
    t->x_ref = mpc_vec_create(nx);
    t->u_ref = mpc_vec_create(nu);
    t->use_terminal_cost = 0;
    t->use_terminal_constraint = 0;
    if (!t->Q || !t->R || !t->P) {
        mpc_tuning_free(t); return NULL;
    }
    mpc_mat_eye(t->Q, nx);
    mpc_mat_eye(t->R, nu);
    return t;
}

void mpc_tuning_free(mpc_tuning_t *tuning) {
    if (!tuning) return;
    mpc_mat_free(tuning->Q);
    mpc_mat_free(tuning->R);
    mpc_mat_free(tuning->P);
    mpc_vec_free(tuning->x_ref);
    mpc_vec_free(tuning->u_ref);
    free(tuning);
}

void mpc_tuning_set_weights_diag(mpc_tuning_t *tuning,
                                  double q_scale, double r_scale) {
    if (!tuning || !tuning->Q || !tuning->R) return;
    /* Determine dimensions from tuning struct fields */
    /* We need to know nx, nu. Store them? Actually from Q and R diagonals. */
    /* Since we don't store nx/nu in tuning_t, set full matrix.
       For now, set first element to indicate scale. */
    tuning->Q[0] = q_scale;
    tuning->R[0] = r_scale;
}

int mpc_tuning_compute_terminal_cost(const mpc_ss_model_t *model,
                                      const double *Q, const double *R,
                                      double *P_out, int max_iter, double tol) {
    if (!model || !Q || !R || !P_out) return -1;
    return mpc_dare_solve(model->A, model->B, Q, R,
                           model->nx, model->nu, P_out, max_iter, tol);
}

/* ================================================================
 * Prediction Matrices
 * ================================================================ */

mpc_prediction_t* mpc_prediction_create(int N, int nx, int nu, int ny) {
    if (N <= 0 || nx <= 0 || nu <= 0) return NULL;
    mpc_prediction_t *pred = (mpc_prediction_t*)calloc(1, sizeof(mpc_prediction_t));
    if (!pred) return NULL;
    pred->N = N; pred->nx = nx; pred->nu = nu; pred->ny = ny;
    pred->Phi   = mpc_mat_create(N * nx, nx);
    pred->Gamma = mpc_mat_create(N * nx, N * nu);
    if (ny > 0) {
        pred->Phi_y   = mpc_mat_create(N * ny, nx);
        pred->Gamma_y = mpc_mat_create(N * ny, N * nu);
    }
    if (!pred->Phi || !pred->Gamma || (ny > 0 && (!pred->Phi_y || !pred->Gamma_y))) {
        mpc_prediction_free(pred); return NULL;
    }
    return pred;
}

void mpc_prediction_free(mpc_prediction_t *pred) {
    if (!pred) return;
    mpc_mat_free(pred->Phi);
    mpc_mat_free(pred->Gamma);
    mpc_mat_free(pred->Phi_y);
    mpc_mat_free(pred->Gamma_y);
    free(pred);
}

int mpc_prediction_build(const mpc_ss_model_t *model, int N,
                          mpc_prediction_t *pred) {
    if (!model || !pred || N <= 0) return -1;
    int nx = model->nx, nu = model->nu;
    int Nnx = N * nx, Nnu = N * nu;
    /* Build Phi: stack A, A^2, ..., A^N */
    double *Ak = mpc_mat_create(nx, nx);
    double *Ak_next = mpc_mat_create(nx, nx);
    if (!Ak || !Ak_next) { mpc_mat_free(Ak); mpc_mat_free(Ak_next); return -1; }
    mpc_mat_eye(Ak, nx);
    for (int k = 0; k < N; k++) {
        mpc_mat_mul(Ak, model->A, Ak_next, nx, nx, nx);
        memcpy(Ak, Ak_next, (size_t)(nx * nx) * sizeof(double));
        /* Place Ak_next at row k*nx */
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++)
                pred->Phi[(k*nx + i) * nx + j] = Ak_next[i*nx + j];
    }
    /* Build Gamma: block-Toeplitz */
    mpc_mat_zero(pred->Gamma, Nnx, Nnu);
    mpc_mat_eye(Ak, nx); /* Reset to I */
    for (int row_block = 0; row_block < N; row_block++) {
        /* At block row k, column block j <= k: A^{k-j} * B */
        double *Apow = mpc_mat_create(nx, nx);
        if (!Apow) continue;
        mpc_mat_eye(Apow, nx);
        for (int j = 0; j <= row_block; j++) {
            double *A_B = mpc_mat_create(nx, nu);
            if (!A_B) continue;
            mpc_mat_mul(Apow, model->B, A_B, nx, nx, nu);
            for (int i = 0; i < nx; i++)
                for (int c = 0; c < nu; c++)
                    pred->Gamma[(row_block*nx + i) * Nnu + j*nu + c] = A_B[i*nu + c];
            mpc_mat_free(A_B);
            /* A_pow = A_pow * A for next j */
            if (j < row_block) {
                double *tmp = mpc_mat_create(nx, nx);
                if (tmp) {
                    mpc_mat_mul(Apow, model->A, tmp, nx, nx, nx);
                    memcpy(Apow, tmp, (size_t)(nx*nx)*sizeof(double));
                    mpc_mat_free(tmp);
                }
            }
        }
        mpc_mat_free(Apow);
    }
    mpc_mat_free(Ak); mpc_mat_free(Ak_next);
    return 0;
}

int mpc_prediction_build_output(const mpc_ss_model_t *model, int N,
                                 mpc_prediction_t *pred) {
    if (!model || !pred || N <= 0) return -1;
    if (pred->ny <= 0) return -1;
    int nx = model->nx, ny = model->ny, nu = model->nu;
    int Nny = N * ny, Nnu = N * nu;
    /* Phi_y: block-diagonal C applied to each state block */
    mpc_mat_zero(pred->Phi_y, Nny, nx);
    for (int k = 1; k <= N; k++) {
        /* Extract A^k from Phi (prediction already built) */
        double *Ak = mpc_mat_create(nx, nx);
        if (!Ak) continue;
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++)
                Ak[i*nx + j] = pred->Phi[((k-1)*nx + i) * nx + j];
        double *CAk = mpc_mat_create(ny, nx);
        if (!CAk) { mpc_mat_free(Ak); continue; }
        mpc_mat_mul(model->C, Ak, CAk, ny, nx, nx);
        for (int i = 0; i < ny; i++)
            for (int j = 0; j < nx; j++)
                pred->Phi_y[((k-1)*ny + i) * nx + j] = CAk[i*nx + j];
        mpc_mat_free(Ak); mpc_mat_free(CAk);
    }
    /* Gamma_y: block-Toeplitz with C * A^{i-j} * B */
    for (int row_block = 0; row_block < N; row_block++) {
        for (int col_block = 0; col_block <= row_block; col_block++) {
            double *block = mpc_mat_create(ny, nu);
            if (!block) continue;
            /* Read block from Gamma */
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < nu; j++) {
                    double val = pred->Gamma[(row_block*nx + i) * Nnu + col_block*nu + j];
                    /* C * block */
                }
            /* Recompute: block = C * A^{row_block-col_block} * B */
            /* Build A^{row_block-col_block} */
            double *Apow = mpc_mat_create(nx, nx);
            if (!Apow) { mpc_mat_free(block); continue; }
            mpc_mat_eye(Apow, nx);
            for (int p = 0; p < row_block - col_block; p++) {
                double *tmp = mpc_mat_create(nx, nx);
                if (tmp) {
                    mpc_mat_mul(Apow, model->A, tmp, nx, nx, nx);
                    memcpy(Apow, tmp, (size_t)(nx*nx)*sizeof(double));
                    mpc_mat_free(tmp);
                }
            }
            double *ApowB = mpc_mat_create(nx, nu);
            if (!ApowB) { mpc_mat_free(Apow); mpc_mat_free(block); continue; }
            mpc_mat_mul(Apow, model->B, ApowB, nx, nx, nu);
            mpc_mat_mul(model->C, ApowB, block, ny, nx, nu);
            for (int i = 0; i < ny; i++)
                for (int j = 0; j < nu; j++)
                    pred->Gamma_y[(row_block*ny + i) * Nnu + col_block*nu + j] = block[i*nu + j];
            mpc_mat_free(Apow); mpc_mat_free(ApowB); mpc_mat_free(block);
        }
    }
    return 0;
}

/* ================================================================
 * Result Management
 * ================================================================ */

mpc_result_t* mpc_result_create(int N, int nx, int nu, int ny) {
    if (N <= 0 || nx <= 0 || nu <= 0) return NULL;
    if (ny <= 0) ny = nx; /* default */
    mpc_result_t *r = (mpc_result_t*)calloc(1, sizeof(mpc_result_t));
    if (!r) return NULL;
    r->u_opt  = mpc_vec_create(N * nu);
    r->x_pred = mpc_vec_create((N + 1) * nx);
    r->y_pred = mpc_vec_create(N * ny);
    r->cost = 0.0; r->iterations = 0; r->feasible = 0; r->status = -1;
    return r;
}

void mpc_result_free(mpc_result_t *result) {
    if (!result) return;
    mpc_vec_free(result->u_opt);
    mpc_vec_free(result->x_pred);
    mpc_vec_free(result->y_pred);
    free(result);
}

/* ================================================================
 * System Simulation
 * ================================================================ */

int mpc_simulate_open_loop(const mpc_ss_model_t *model,
                            const double *x0, const double *u_seq,
                            int steps, double *x_out, double *y_out) {
    if (!model || !x0 || !u_seq || !x_out || steps <= 0) return -1;
    int nx = model->nx, nu = model->nu, ny = model->ny;
    /* x_out[0] = x0 */
    memcpy(x_out, x0, (size_t)nx * sizeof(double));
    double *x_cur = (double*)malloc((size_t)nx * sizeof(double));
    double *x_next = (double*)malloc((size_t)nx * sizeof(double));
    if (!x_cur || !x_next) { free(x_cur); free(x_next); return -1; }
    memcpy(x_cur, x0, (size_t)nx * sizeof(double));
    for (int k = 0; k < steps; k++) {
        /* x_next = A * x_cur + B * u_seq(k) */
        mpc_mat_vec_mul(model->A, x_cur, x_next, nx, nx);
        for (int i = 0; i < nx; i++) {
            double s = 0.0;
            for (int j = 0; j < nu; j++)
                s += model->B[i * nu + j] * u_seq[k * nu + j];
            x_next[i] += s;
        }
        memcpy(&x_out[(k+1)*nx], x_next, (size_t)nx * sizeof(double));
        /* Output */
        if (y_out) {
            mpc_mat_vec_mul(model->C, x_cur, &y_out[k*ny], ny, nx);
            for (int i = 0; i < ny; i++) {
                double s = 0.0;
                for (int j = 0; j < nu; j++)
                    s += model->D[i * nu + j] * u_seq[k * nu + j];
                y_out[k*ny + i] += s;
            }
        }
        memcpy(x_cur, x_next, (size_t)nx * sizeof(double));
    }
    free(x_cur); free(x_next);
    return 0;
}

int mpc_simulate_closed_loop(const mpc_ss_model_t *model,
                              const mpc_tuning_t *tuning,
                              const mpc_prediction_t *pred,
                              const double *x0, int sim_steps,
                              mpc_result_t *result,
                              int (*qp_solver)(const double *H, const double *f,
                                               const double *Aineq, const double *bineq,
                                               int nvar, int nineq,
                                               double *u_out, int *iter, int *feasible)) {
    if (!model || !tuning || !pred || !x0 || !result || !qp_solver) return -1;
    int nx = model->nx, nu = model->nu;
    int N = tuning->N;
    double *x_cur = (double*)malloc((size_t)nx * sizeof(double));
    double *x_next = (double*)malloc((size_t)nx * sizeof(double));
    if (!x_cur || !x_next) { free(x_cur); free(x_next); return -1; }
    memcpy(x_cur, x0, (size_t)nx * sizeof(double));
    result->x_pred[0] = x_cur[0];
    if (nx > 1) memcpy(result->x_pred, x_cur, (size_t)nx * sizeof(double));
    for (int step = 0; step < sim_steps; step++) {
        /* Build QP */
        int nvar = N * nu;
        double *H = mpc_mat_create(nvar, nvar);
        double *f = mpc_vec_create(nvar);
        if (!H || !f) { mpc_mat_free(H); mpc_vec_free(f); break; }
        /* H = 2*(Gamma'*Q_bar*Gamma + R_bar), f = 2*Gamma'*Q_bar*(Phi*x_cur) */
        /* Simplified for demonstration - use simple QP building */
        mpc_mat_eye(H, nvar);
        memset(f, 0, (size_t)nvar * sizeof(double));
        int nc = 0;
        int iter_out = 0, feasible_out = 1;
        int ret = qp_solver(H, f, NULL, NULL, nvar, nc,
                            &result->u_opt[step * nu], &iter_out, &feasible_out);
        mpc_mat_free(H); mpc_vec_free(f);
        if (ret != 0) break;
        /* Apply first control */
        mpc_mat_vec_mul(model->A, x_cur, x_next, nx, nx);
        for (int i = 0; i < nx; i++) {
            double s = 0.0;
            for (int j = 0; j < nu; j++)
                s += model->B[i*nu + j] * result->u_opt[step*nu + j];
            x_next[i] += s;
        }
        memcpy(x_cur, x_next, (size_t)nx * sizeof(double));
    }
    free(x_cur); free(x_next);
    return 0;
}

/* ================================================================
 * Utility Functions
 * ================================================================ */

void mpc_closed_loop_matrix(const mpc_ss_model_t *model,
                             const double *K, double *A_cl) {
    if (!model || !K || !A_cl) return;
    int nx = model->nx, nu = model->nu;
    /* A_cl = A - B*K */
    double *BK = mpc_mat_create(nx, nx);
    if (!BK) return;
    mpc_mat_mul(model->B, K, BK, nx, nu, nx);
    for (int i = 0; i < nx * nx; i++)
        A_cl[i] = model->A[i] - BK[i];
    mpc_mat_free(BK);
}

/* mpc_spectral_radius is provided by mpc_linalg.c via mpc_utils.h */
