/**
 * @file mpc_terminal.c
 * @brief Terminal Cost and Terminal Constraint for MPC Stability
 *
 * Implements terminal ingredients that ensure closed-loop stability
 * of linear MPC (Mayne et al., 2000, Automatica).
 *
 * Terminal cost P: solution to DARE provides the infinite-horizon
 * LQR cost-to-go. The local LQR controller u = -Kx is used to
 * compute the maximal positively invariant set.
 *
 * Lyapunov decrease: V(f(x,u)) - V(x) <= -l(x,u) ensures that
 * the MPC value function is a Lyapunov function for the closed loop.
 *
 * Reference: Mayne, Rawlings, Rao, Scokaert (2000)
 *            "Constrained model predictive control: Stability and optimality"
 *            Automatica, 36(6), 789-814.
 *
 *            Gilbert & Tan (1991)
 *            "Linear systems with state and control constraints:
 *             the theory and application of maximal output admissible sets"
 *            IEEE Trans. AC, 36(9), 1008-1020.
 */

#include "mpc_terminal.h"
#include "mpc_utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ================================================================
 * Memory Management
 * ================================================================ */

mpc_terminal_t* mpc_terminal_create(int nx, int nu) {
    if (nx <= 0 || nu <= 0) return NULL;
    mpc_terminal_t *term = (mpc_terminal_t*)calloc(1, sizeof(mpc_terminal_t));
    if (!term) return NULL;
    term->nx = nx; term->nu = nu;
    term->P = mpc_mat_create(nx, nx);
    term->K = mpc_mat_create(nu, nx);
    term->A_cl = mpc_mat_create(nx, nx);
    term->X_f_A = NULL;
    term->X_f_b = NULL;
    term->X_f_rows = 0;
    term->enabled = 0;
    if (!term->P || !term->K || !term->A_cl) {
        mpc_terminal_free(term); return NULL;
    }
    return term;
}

void mpc_terminal_free(mpc_terminal_t *term) {
    if (!term) return;
    mpc_mat_free(term->P);
    mpc_mat_free(term->K);
    mpc_mat_free(term->A_cl);
    mpc_mat_free(term->X_f_A);
    mpc_mat_free(term->X_f_b);
    free(term);
}

/* ================================================================
 * Compute Terminal Cost P and Local Controller K from DARE
 * ================================================================ */

int mpc_terminal_compute_cost(mpc_terminal_t *term,
                               const double *A, const double *B,
                               const double *Q, const double *R,
                               int nx, int nu, int max_iter, double tol) {
    if (!term || !A || !B || !Q || !R) return -1;
    /* Solve DARE for P */
    int ret = mpc_dare_solve(A, B, Q, R, nx, nu, term->P, max_iter, tol);
    if (ret <= 0) return -1;
    /* Compute K = (R + B'PB)^{-1} B' P A */
    double *Bt = mpc_mat_create(nu, nx);
    double *BP = mpc_mat_create(nu, nx);
    double *BPB_R = mpc_mat_create(nu, nu);
    double *PA = mpc_mat_create(nx, nx);
    double *BPA = mpc_mat_create(nu, nx);
    if (!Bt || !BP || !BPB_R || !PA || !BPA) {
        mpc_mat_free(Bt); mpc_mat_free(BP); mpc_mat_free(BPB_R);
        mpc_mat_free(PA); mpc_mat_free(BPA); return -1;
    }
    mpc_mat_transpose(B, Bt, nx, nu);
    /* BP = B' * P */
    mpc_mat_mul(Bt, term->P, BP, nu, nx, nx);
    /* BPB_R = R + B' P B */
    mpc_mat_mul(BP, B, BPB_R, nu, nx, nu);
    for (int i = 0; i < nu * nu; i++) BPB_R[i] += R[i];
    /* PA = P * A */
    mpc_mat_mul(term->P, A, PA, nx, nx, nx);
    /* BPA = B' * P * A */
    mpc_mat_mul(Bt, PA, BPA, nu, nx, nx);
    /* Solve (R + B'PB) * K = B'PA for each column of K */
    if (mpc_cholesky_decomp(BPB_R, nu) != 0) {
        mpc_mat_free(Bt); mpc_mat_free(BP); mpc_mat_free(BPB_R);
        mpc_mat_free(PA); mpc_mat_free(BPA); return -1;
    }
    for (int j = 0; j < nx; j++) {
        double *col = (double*)malloc((size_t)nu * sizeof(double));
        if (!col) continue;
        for (int i = 0; i < nu; i++) col[i] = BPA[i * nx + j];
        mpc_cholesky_solve(BPB_R, col, col, nu);
        for (int i = 0; i < nu; i++) term->K[i * nx + j] = col[i];
        free(col);
    }
    /* Compute A_cl = A - B*K */
    double *BK = mpc_mat_create(nx, nx);
    if (BK) {
        mpc_mat_mul(B, term->K, BK, nx, nu, nx);
        for (int i = 0; i < nx * nx; i++)
            term->A_cl[i] = A[i] - BK[i];
        mpc_mat_free(BK);
    }
    term->enabled = 1;
    mpc_mat_free(Bt); mpc_mat_free(BP); mpc_mat_free(BPB_R);
    mpc_mat_free(PA); mpc_mat_free(BPA);
    return 0;
}

/* ================================================================
 * Maximal Positively Invariant Set (Gilbert-Tan Algorithm)
 *
 * Computes O_inf = {x : A_cl^k x in X for all k >= 0, -K A_cl^k x in U}
 * via iterative condition: O_{k+1} = O_k intersect {x : A_cl x in O_k}
 * starting from O_0 = {x : x in X, -Kx in U}
 * ================================================================ */

int mpc_terminal_compute_max_invariant(mpc_terminal_t *term,
                                        const double *x_min, const double *x_max,
                                        const double *u_min, const double *u_max,
                                        int max_iter, double tol) {
    if (!term || !term->P) return -1;
    int nx = term->nx, nu = term->nu;
    /* Initial constraint set: O_0 = {x | x_min <= x <= x_max, u_min <= -Kx <= u_max} */
    /* Each constraint is a halfspace: a_i' x <= b_i */
    /* x_max: e_i' x <= x_max_i */
    /* -x_min: -e_i' x <= -x_min_i */
    /* -Kx <= u_max => -K_i x <= u_max_i */
    /* Kx <= -u_min => K_i x <= -u_min_i */
    int n0 = 2 * nx + 2 * nu;
    double *A0 = mpc_mat_create(n0, nx);
    double *b0 = mpc_vec_create(n0);
    if (!A0 || !b0) { mpc_mat_free(A0); mpc_vec_free(b0); return -1; }
    int row = 0;
    /* x <= x_max */
    for (int i = 0; i < nx; i++) {
        if (x_max && x_max[i] < 1e19) {
            A0[row * nx + i] = 1.0;
            b0[row] = x_max[i];
            row++;
        }
    }
    /* -x <= -x_min */
    for (int i = 0; i < nx; i++) {
        if (x_min && x_min[i] > -1e19) {
            A0[row * nx + i] = -1.0;
            b0[row] = -x_min[i];
            row++;
        }
    }
    /* -Kx <= u_max */
    for (int i = 0; i < nu; i++) {
        if (u_max && u_max[i] < 1e19) {
            for (int j = 0; j < nx; j++)
                A0[row * nx + j] = -term->K[i * nx + j];
            b0[row] = u_max[i];
            row++;
        }
    }
    /* Kx <= -u_min */
    for (int i = 0; i < nu; i++) {
        if (u_min && u_min[i] > -1e19) {
            for (int j = 0; j < nx; j++)
                A0[row * nx + j] = term->K[i * nx + j];
            b0[row] = -u_min[i];
            row++;
        }
    }
    int m = row;
    if (m == 0) { mpc_mat_free(A0); mpc_vec_free(b0); return 0; }
    /* Gilbert-Tan iteration */
    double *Ak = mpc_mat_create(m, nx);
    double *bk = mpc_vec_create(m);
    if (!Ak || !bk) { mpc_mat_free(A0); mpc_vec_free(b0); mpc_mat_free(Ak); mpc_vec_free(bk); return -1; }
    memcpy(Ak, A0, (size_t)(m * nx) * sizeof(double));
    memcpy(bk, b0, (size_t)m * sizeof(double));
    for (int iter = 0; iter < max_iter; iter++) {
        int converged = 1;
        int new_m = m;
        /* For each existing constraint, add A_cl propagation */
        double *Ak_new = mpc_mat_create(m * 2, nx);
        double *bk_new = mpc_vec_create(m * 2);
        if (!Ak_new || !bk_new) {
            mpc_mat_free(Ak_new); mpc_vec_free(bk_new); break;
        }
        int nrow = 0;
        for (int r = 0; r < m; r++) {
            /* Copy existing */
            for (int j = 0; j < nx; j++)
                Ak_new[nrow * nx + j] = Ak[r * nx + j];
            bk_new[nrow] = bk[r];
            nrow++;
            /* Add propagated: a_r' * A_cl * x <= b_r */
            for (int j = 0; j < nx; j++) {
                double s = 0.0;
                for (int k = 0; k < nx; k++)
                    s += Ak[r * nx + k] * term->A_cl[k * nx + j];
                Ak_new[nrow * nx + j] = s;
            }
            bk_new[nrow] = bk[r];
            /* Check if this new constraint is redundant */
            int redundant = 0;
            /* Simple check: if identical to existing, skip */
            for (int rr = 0; rr < nrow; rr++) {
                double diff = 0.0;
                for (int j = 0; j < nx; j++)
                    diff += fabs(Ak_new[nrow*nx+j] - Ak_new[rr*nx+j]);
                if (diff < tol && fabs(bk_new[nrow] - bk_new[rr]) < tol) {
                    redundant = 1; break;
                }
            }
            if (!redundant) {
                nrow++;
            } else {
                converged = 0; /* Still finding new constraints */
            }
        }
        if (converged && nrow == m) {
            mpc_mat_free(Ak_new); mpc_vec_free(bk_new);
            break;
        }
        m = nrow;
        mpc_mat_free(Ak); mpc_vec_free(bk);
        Ak = Ak_new;
        bk = bk_new;
    }
    /* Store result */
    term->X_f_A = Ak;
    term->X_f_b = bk;
    term->X_f_rows = m;
    mpc_mat_free(A0); mpc_vec_free(b0);
    return 0;
}

/* ================================================================
 * Query Functions
 * ================================================================ */

int mpc_terminal_contains(const mpc_terminal_t *term, const double *x) {
    if (!term || !x || !term->X_f_A || term->X_f_rows <= 0) return 1;
    for (int i = 0; i < term->X_f_rows; i++) {
        double s = 0.0;
        for (int j = 0; j < term->nx; j++)
            s += term->X_f_A[i * term->nx + j] * x[j];
        if (s > term->X_f_b[i] + 1e-10) return 0;
    }
    return 1;
}

double mpc_terminal_cost(const mpc_terminal_t *term, const double *x_N) {
    if (!term || !x_N || !term->P) return 0.0;
    double *Px = (double*)malloc((size_t)(term->nx) * sizeof(double));
    if (!Px) return 0.0;
    mpc_mat_vec_mul(term->P, x_N, Px, term->nx, term->nx);
    double cost = mpc_vec_dot(x_N, Px, term->nx);
    free(Px);
    return cost;
}

/* ================================================================
 * Lyapunov Decrease Check
 *
 * V(x) = x' P x, with P from DARE satisfying:
 *   (A-BK)' P (A-BK) - P = -Q - K' R K
 *
 * Therefore V(Ax + Bu) - V(x) = -x'(Q + K'RK)x <= -x'Qx < 0 for x != 0.
 * ================================================================ */

int mpc_terminal_lyapunov_check(const mpc_terminal_t *term,
                                  const double *A, const double *B,
                                  const double *Q, const double *R, double tol) {
    if (!term || !A || !B || !Q || !R || !term->P || !term->K) return 0;
    int nx = term->nx, nu = term->nu;
    /* Compute A_cl = A - B*K */
    double *A_cl = mpc_mat_create(nx, nx);
    double *BK = mpc_mat_create(nx, nx);
    if (!A_cl || !BK) { mpc_mat_free(A_cl); mpc_mat_free(BK); return 0; }
    mpc_mat_mul(B, term->K, BK, nx, nu, nx);
    for (int i = 0; i < nx*nx; i++) A_cl[i] = A[i] - BK[i];
    /* Compute A_cl' * P * A_cl - P */
    double *A_clT = mpc_mat_create(nx, nx);
    double *PA_cl = mpc_mat_create(nx, nx);
    double *A_clT_P_A_cl = mpc_mat_create(nx, nx);
    if (!A_clT || !PA_cl || !A_clT_P_A_cl) {
        mpc_mat_free(A_cl); mpc_mat_free(BK); mpc_mat_free(A_clT);
        mpc_mat_free(PA_cl); mpc_mat_free(A_clT_P_A_cl); return 0;
    }
    mpc_mat_transpose(A_cl, A_clT, nx, nx);
    mpc_mat_mul(term->P, A_cl, PA_cl, nx, nx, nx);
    mpc_mat_mul(A_clT, PA_cl, A_clT_P_A_cl, nx, nx, nx);
    /* K' * R * K */
    double *KtR = mpc_mat_create(nx, nu);
    double *KtRK = mpc_mat_create(nx, nx);
    if (!KtR || !KtRK) {
        mpc_mat_free(A_cl); mpc_mat_free(BK); mpc_mat_free(A_clT);
        mpc_mat_free(PA_cl); mpc_mat_free(A_clT_P_A_cl);
        mpc_mat_free(KtR); mpc_mat_free(KtRK); return 0;
    }
    double *Kt = mpc_mat_create(nx, nu);
    mpc_mat_transpose(term->K, Kt, nu, nx);
    mpc_mat_mul(Kt, R, KtR, nx, nu, nu);
    mpc_mat_mul(KtR, term->K, KtRK, nx, nu, nx);
    /* Check: A_cl' P A_cl - P + Q + K'RK = 0 */
    double max_err = 0.0;
    for (int i = 0; i < nx*nx; i++) {
        double err = fabs(A_clT_P_A_cl[i] - term->P[i] + Q[i] + KtRK[i]);
        if (err > max_err) max_err = err;
    }
    mpc_mat_free(A_cl); mpc_mat_free(BK); mpc_mat_free(A_clT);
    mpc_mat_free(PA_cl); mpc_mat_free(A_clT_P_A_cl);
    mpc_mat_free(KtR); mpc_mat_free(KtRK); mpc_mat_free(Kt);
    return (max_err < tol) ? 1 : 0;
}
