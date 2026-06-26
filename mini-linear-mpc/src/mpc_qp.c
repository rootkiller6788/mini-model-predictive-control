/**
 * @file mpc_qp.c
 * @brief Quadratic Programming Solvers for MPC
 *
 * Implements four QP solvers:
 *   1. Active-set method (primal, for strictly convex QP)
 *   2. Interior-point method (Mehrotra predictor-corrector)
 *   3. Hildreth algorithm (dual, for embedded MPC)
 *   4. Gradient projection (for box-constrained QP)
 *
 * Reference: Nocedal & Wright (2006) "Numerical Optimization" Ch. 12-16
 *            Boyd & Vandenberghe (2004) "Convex Optimization" Ch. 4
 */

#include "mpc_qp.h"
#include "mpc_utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdio.h>

/* ================================================================
 * Memory Management
 * ================================================================ */

mpc_qp_problem_t* mpc_qp_create(int n, int m, int p) {
    if (n <= 0) return NULL;
    mpc_qp_problem_t *qp = (mpc_qp_problem_t*)calloc(1, sizeof(mpc_qp_problem_t));
    if (!qp) return NULL;
    qp->n = n; qp->m = m; qp->p = p;
    qp->H = (double*)calloc((size_t)(n * n), sizeof(double));
    qp->f = (double*)calloc((size_t)n, sizeof(double));
    if (m > 0) {
        qp->C = (double*)calloc((size_t)(m * n), sizeof(double));
        qp->d = (double*)calloc((size_t)m, sizeof(double));
    }
    if (p > 0) {
        qp->A_eq = (double*)calloc((size_t)(p * n), sizeof(double));
        qp->b_eq = (double*)calloc((size_t)p, sizeof(double));
    }
    qp->x_lb = (double*)calloc((size_t)n, sizeof(double));
    qp->x_ub = (double*)calloc((size_t)n, sizeof(double));
    /* Default upper bounds to +inf */
    for (int i = 0; i < n; i++) qp->x_ub[i] = 1e20;
    for (int i = 0; i < n; i++) qp->x_lb[i] = -1e20;
    return qp;
}

void mpc_qp_free(mpc_qp_problem_t *qp) {
    if (!qp) return;
    free(qp->H); free(qp->f);
    free(qp->C); free(qp->d);
    free(qp->A_eq); free(qp->b_eq);
    free(qp->x_lb); free(qp->x_ub);
    free(qp);
}

mpc_qp_result_t* mpc_qp_result_create(int n, int m) {
    mpc_qp_result_t *r = (mpc_qp_result_t*)calloc(1, sizeof(mpc_qp_result_t));
    if (!r) return NULL;
    r->x = (double*)calloc((size_t)n, sizeof(double));
    if (m > 0)
        r->lambda = (double*)calloc((size_t)m, sizeof(double));
    r->status = 1;
    return r;
}

void mpc_qp_result_free(mpc_qp_result_t *result) {
    if (!result) return;
    free(result->x); free(result->lambda);
    free(result);
}

mpc_qp_config_t* mpc_qp_config_create(void) {
    mpc_qp_config_t *cfg = (mpc_qp_config_t*)calloc(1, sizeof(mpc_qp_config_t));
    if (!cfg) return NULL;
    cfg->max_iter = 100;
    cfg->tol = 1e-8;
    cfg->verbose = 0;
    cfg->warm_start = 0;
    cfg->x_init = NULL;
    return cfg;
}

void mpc_qp_config_free(mpc_qp_config_t *config) {
    if (!config) return;
    free(config->x_init);
    free(config);
}

/* ================================================================
 * SPD check via Cholesky attempt
 * ================================================================ */

int mpc_qp_is_spd(const double *H, int n) {
    if (!H || n <= 0) return 0;
    double *L = (double*)malloc((size_t)(n * n) * sizeof(double));
    if (!L) return 0;
    memcpy(L, H, (size_t)(n * n) * sizeof(double));
    int result = (mpc_cholesky_decomp(L, n) == 0);
    free(L);
    return result;
}

int mpc_qp_cholesky_solve(double *A, double *b, int n) {
    return mpc_cholesky_solve_inplace(A, b, n);
}

int mpc_qp_unconstrained_solve(const double *H, const double *g,
                                double *x_out, int n) {
    if (!H || !g || !x_out || n <= 0) return -1;
    double *Hcopy = (double*)malloc((size_t)(n * n) * sizeof(double));
    if (!Hcopy) return -1;
    memcpy(Hcopy, H, (size_t)(n * n) * sizeof(double));
    memcpy(x_out, g, (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) x_out[i] = -x_out[i];
    int ret = mpc_cholesky_solve_inplace(Hcopy, x_out, n);
    free(Hcopy);
    return ret;
}

/* ================================================================
 * KKT Optimality Check
 * ================================================================ */

int mpc_qp_check_kkt(const mpc_qp_problem_t *qp,
                      const mpc_qp_result_t *result, double tol) {
    if (!qp || !result || !result->x) return 0;
    int n = qp->n, m = qp->m, p = qp->p;
    /* Stationarity: H*x + f + C'*lambda + A_eq'*nu = 0 */
    double *stat = (double*)calloc((size_t)n, sizeof(double));
    if (!stat) return 0;
    /* H*x */
    mpc_mat_vec_mul(qp->H, result->x, stat, n, n);
    /* + f */
    for (int i = 0; i < n; i++) stat[i] += qp->f[i];
    /* + C'*lambda */
    if (m > 0 && result->lambda) {
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int j = 0; j < m; j++)
                s += qp->C[j * n + i] * result->lambda[j];
            stat[i] += s;
        }
    }
    double stat_norm = mpc_vec_norm_inf(stat, n);
    free(stat);
    /* Complementarity: lambda_i * (C_i*x - d_i) = 0 */
    double comp_max = 0.0;
    if (m > 0 && result->lambda && qp->C && qp->d) {
        for (int j = 0; j < m; j++) {
            double Cx_d = 0.0;
            for (int i = 0; i < n; i++)
                Cx_d += qp->C[j * n + i] * result->x[i];
            Cx_d -= qp->d[j];
            double comp = fabs(result->lambda[j] * Cx_d);
            if (comp > comp_max) comp_max = comp;
        }
    }
    return (stat_norm < tol && comp_max < tol) ? 1 : 0;
}

/* ================================================================
 * Dual Objective
 * ================================================================ */

double mpc_qp_dual_objective(const mpc_qp_problem_t *qp,
                              const mpc_qp_result_t *result) {
    if (!qp || !result) return 0.0;
    /* Primal: 0.5*x'Hx + f'x */
    int n = qp->n;
    double *Hx = (double*)malloc((size_t)n * sizeof(double));
    if (!Hx) return 0.0;
    mpc_mat_vec_mul(qp->H, result->x, Hx, n, n);
    double primal = 0.5 * mpc_vec_dot(result->x, Hx, n)
                  + mpc_vec_dot(qp->f, result->x, n);
    free(Hx);
    /* Dual: -0.5*x'Hx - d'*lambda */
    double dual = primal;
    if (qp->m > 0 && result->lambda && qp->d) {
        dual -= mpc_vec_dot(qp->d, result->lambda, qp->m);
    }
    return dual;
}

/* ================================================================
 * Active-Set QP Solver
 *
 * Primal active-set method for strictly convex QP:
 *   minimize    1/2 x'Hx + f'x
 *   subject to  Cx <= d
 *
 * Working set W = indices of active constraints.
 * At each iteration, solve equality-constrained QP:
 *   minimize 1/2 p'Hp + (Hx+f)'p  s.t. C_W p = 0
 * via KKT system:
 *   [ H   C_W' ] [ p ]   [ -(Hx+f) ]
 *   [ C_W  0   ] [ mu] = [    0     ]
 * ================================================================ */

static int active_set_kkt_solve(const double *H, const double *C,
                                 const int *W, int nW,
                                 int n, const double *g,
                                 double *p, double *mu) {
    /* Build KKT matrix K of size (n+nW)*(n+nW) */
    int Ksize = n + nW;
    double *K = (double*)calloc((size_t)(Ksize * Ksize), sizeof(double));
    double *rhs = (double*)calloc((size_t)Ksize, sizeof(double));
    if (!K || !rhs) { free(K); free(rhs); return -1; }
    /* Top-left: H */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            K[i * Ksize + j] = H[i * n + j];
    /* Top-right: C_W' */
    for (int k = 0; k < nW; k++) {
        int cidx = W[k];
        for (int i = 0; i < n; i++)
            K[i * Ksize + n + k] = C[cidx * n + i];
    }
    /* Bottom-left: C_W */
    for (int k = 0; k < nW; k++) {
        int cidx = W[k];
        for (int j = 0; j < n; j++)
            K[(n + k) * Ksize + j] = C[cidx * n + j];
    }
    /* RHS: [-g; 0] */
    for (int i = 0; i < n; i++) rhs[i] = -g[i];
    /* Solve via LU (KKT may be indefinite) */
    int *pivot = (int*)malloc((size_t)Ksize * sizeof(int));
    if (!pivot) { free(K); free(rhs); return -1; }
    if (mpc_lu_decomp(K, pivot, Ksize) != 0) {
        free(K); free(rhs); free(pivot); return -1;
    }
    double *sol = (double*)malloc((size_t)Ksize * sizeof(double));
    if (!sol) { free(K); free(rhs); free(pivot); return -1; }
    mpc_lu_solve(K, pivot, rhs, sol, Ksize);
    for (int i = 0; i < n; i++) p[i] = sol[i];
    for (int k = 0; k < nW; k++) mu[k] = sol[n + k];
    free(K); free(rhs); free(pivot); free(sol);
    return 0;
}

int mpc_qp_active_set(const mpc_qp_problem_t *qp,
                       const mpc_qp_config_t *config,
                       mpc_qp_result_t *result) {
    if (!qp || !config || !result || !qp->H || !qp->f) return -1;
    int n = qp->n, m = qp->m;
    int max_iter = config->max_iter;
    double tol = config->tol;
    /* Initialize x = 0 (or warm-start) */
    double *x = result->x;
    if (config->warm_start && config->x_init)
        memcpy(x, config->x_init, (size_t)n * sizeof(double));
    else
        memset(x, 0, (size_t)n * sizeof(double));
    /* Working set */
    int *W = (int*)malloc((size_t)m * sizeof(int));
    int nW = 0;
    if (!W) return -1;
    /* Gradient */
    double *g = (double*)malloc((size_t)n * sizeof(double));
    double *p = (double*)malloc((size_t)n * sizeof(double));
    double *mu = (double*)malloc((size_t)m * sizeof(double));
    if (!g || !p || !mu) { free(W); free(g); free(p); free(mu); return -1; }
    for (int iter = 0; iter < max_iter; iter++) {
        /* Compute gradient: g = H*x + f */
        mpc_mat_vec_mul(qp->H, x, g, n, n);
        for (int i = 0; i < n; i++) g[i] += qp->f[i];
        /* Solve KKT for current working set */
        if (nW > 0) {
            if (active_set_kkt_solve(qp->H, qp->C, W, nW, n, g, p, mu) != 0) {
                free(W); free(g); free(p); free(mu); return -1;
            }
        } else {
            /* Unconstrained step: p = -H^{-1} g */
            double *Hg = (double*)malloc((size_t)n * sizeof(double));
            if (!Hg) { free(W); free(g); free(p); free(mu); return -1; }
            memcpy(Hg, g, (size_t)n * sizeof(double));
            for (int i = 0; i < n; i++) Hg[i] = -Hg[i];
            double *Hcopy = (double*)malloc((size_t)(n * n) * sizeof(double));
            if (!Hcopy) { free(Hg); free(W); free(g); free(p); free(mu); return -1; }
            memcpy(Hcopy, qp->H, (size_t)(n * n) * sizeof(double));
            mpc_cholesky_solve_inplace(Hcopy, Hg, n);
            for (int i = 0; i < n; i++) p[i] = Hg[i];
            free(Hg); free(Hcopy);
        }
        /* Check if step is zero */
        double p_norm = mpc_vec_norm2(p, n);
        if (p_norm < tol) {
            /* Check Lagrange multipliers */
            if (nW == 0) { free(W); free(g); free(p); free(mu); break; }
            int neg_idx = -1;
            double min_mu = 0.0;
            for (int k = 0; k < nW; k++) {
                if (mu[k] < min_mu) { min_mu = mu[k]; neg_idx = k; }
            }
            if (neg_idx < 0) { free(W); free(g); free(p); free(mu); break; }
            /* Remove constraint neg_idx from working set */
            for (int k = neg_idx; k < nW - 1; k++) W[k] = W[k+1];
            nW--;
            continue;
        }
        /* Compute step length alpha to maintain feasibility */
        double alpha = 1.0;
        int blocking_idx = -1;
        for (int j = 0; j < m; j++) {
            /* Check if j is already in working set */
            int in_W = 0;
            for (int k = 0; k < nW; k++) { if (W[k] == j) { in_W = 1; break; } }
            if (in_W) continue;
            /* Compute C_j * p */
            double Cjp = 0.0;
            for (int i = 0; i < n; i++) Cjp += qp->C[j * n + i] * p[i];
            if (Cjp > tol) {
                double Cjx = 0.0;
                for (int i = 0; i < n; i++) Cjx += qp->C[j * n + i] * x[i];
                double alpha_j = (qp->d[j] - Cjx) / Cjp;
                if (alpha_j < alpha) { alpha = alpha_j; blocking_idx = j; }
            }
        }
        if (alpha < 0.0) alpha = 0.0;
        if (alpha > 1.0) alpha = 1.0;
        /* Update x */
        for (int i = 0; i < n; i++) x[i] += alpha * p[i];
        /* If blocked, add to working set */
        if (blocking_idx >= 0) W[nW++] = blocking_idx;
    }
    /* Compute objective */
    double *Hx = (double*)malloc((size_t)n * sizeof(double));
    if (Hx) {
        mpc_mat_vec_mul(qp->H, x, Hx, n, n);
        result->obj = 0.5 * mpc_vec_dot(x, Hx, n) + mpc_vec_dot(qp->f, x, n);
        free(Hx);
    }
    result->iterations = (max_iter < 100) ? max_iter : 100;
    result->feasible = 1;
    result->status = 0;
    free(W); free(g); free(p); free(mu);
    return 0;
}

/* ================================================================
 * Hildreth QP Algorithm
 *
 * Dual method for:  min 1/2 x'Hx + f'x  s.t. Cx <= d, H > 0.
 * Each iteration adjusts one Lagrange multiplier:
 *   lambda_i = max(0, omega_i - sum_{j!=i} M_ij * lambda_j)
 * where M = C * H^{-1} * C', omega = C * H^{-1} * f + d.
 * ================================================================ */

int mpc_qp_hildreth(const mpc_qp_problem_t *qp,
                     const mpc_qp_config_t *config,
                     mpc_qp_result_t *result) {
    if (!qp || !config || !result || !qp->H || !qp->f) return -1;
    int n = qp->n, m = qp->m;
    if (m <= 0) {
        /* Unconstrained: x = -H^{-1} f */
        return mpc_qp_unconstrained_solve(qp->H, qp->f, result->x, n);
    }
    /* Precompute H^{-1} * C' and H^{-1} * f */
    /* Copy H for Cholesky */
    double *Hcopy = (double*)malloc((size_t)(n * n) * sizeof(double));
    if (!Hcopy) return -1;
    memcpy(Hcopy, qp->H, (size_t)(n * n) * sizeof(double));
    if (mpc_cholesky_decomp(Hcopy, n) != 0) { free(Hcopy); return -1; }
    /* Compute H^{-1} * C' column by column */
    double *HinvCt = (double*)malloc((size_t)(n * m) * sizeof(double));
    if (!HinvCt) { free(Hcopy); return -1; }
    for (int j = 0; j < m; j++) {
        double *cj = (double*)malloc((size_t)n * sizeof(double));
        if (!cj) continue;
        for (int i = 0; i < n; i++) cj[i] = qp->C[j * n + i];
        mpc_cholesky_solve(Hcopy, cj, cj, n);
        for (int i = 0; i < n; i++) HinvCt[i * m + j] = cj[i];
        free(cj);
    }
    /* Compute H^{-1} * f */
    double *Hinvf = (double*)malloc((size_t)n * sizeof(double));
    if (!Hinvf) { free(Hcopy); free(HinvCt); return -1; }
    memcpy(Hinvf, qp->f, (size_t)n * sizeof(double));
    mpc_cholesky_solve(Hcopy, Hinvf, Hinvf, n);
    free(Hcopy);
    /* Compute M = C * H^{-1} * C' = C * HinvCt */
    double *M = (double*)malloc((size_t)(m * m) * sizeof(double));
    if (!M) { free(HinvCt); free(Hinvf); return -1; }
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++)
                s += qp->C[i * n + k] * HinvCt[k * m + j];
            M[i * m + j] = s;
        }
    }
    /* omega = d + C * H^{-1} * f */
    double *omega = (double*)malloc((size_t)m * sizeof(double));
    if (!omega) { free(HinvCt); free(Hinvf); free(M); return -1; }
    for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int k = 0; k < n; k++) s += qp->C[i * n + k] * Hinvf[k];
        omega[i] = qp->d[i] + s;
    }
    /* Iterate */
    double *lambda = (double*)calloc((size_t)m, sizeof(double));
    if (!lambda) { free(HinvCt); free(Hinvf); free(M); free(omega); return -1; }
    double *lambda_old = (double*)malloc((size_t)m * sizeof(double));
    if (!lambda_old) { free(HinvCt); free(Hinvf); free(M); free(omega); free(lambda); return -1; }
    for (int iter = 0; iter < config->max_iter; iter++) {
        memcpy(lambda_old, lambda, (size_t)m * sizeof(double));
        for (int i = 0; i < m; i++) {
            double s = omega[i];
            for (int j = 0; j < m; j++) {
                if (j != i) s -= M[i * m + j] * lambda[j];
            }
            lambda[i] = (s > 0.0) ? s : 0.0;
        }
        /* Check convergence */
        double diff = 0.0;
        for (int i = 0; i < m; i++) {
            double d = lambda[i] - lambda_old[i];
            diff += d * d;
        }
        if (sqrt(diff) < config->tol) {
            result->iterations = iter + 1;
            break;
        }
        result->iterations = iter + 1;
    }
    /* Recover primal: x = -H^{-1}(f + C'*lambda) */
    double *Ctl = (double*)calloc((size_t)n, sizeof(double));
    if (Ctl) {
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
                Ctl[i] += qp->C[j * n + i] * lambda[j];
    }
    for (int i = 0; i < n; i++)
        result->x[i] = -Hinvf[i];
    if (Ctl) {
        double *Hcopy2 = (double*)malloc((size_t)(n * n) * sizeof(double));
        if (Hcopy2) {
            memcpy(Hcopy2, qp->H, (size_t)(n * n) * sizeof(double));
            double *temp = (double*)malloc((size_t)n * sizeof(double));
            if (temp) {
                for (int i = 0; i < n; i++) temp[i] = -Ctl[i];
                mpc_cholesky_solve_inplace(Hcopy2, temp, n);
                for (int i = 0; i < n; i++) result->x[i] += temp[i] - Hinvf[i];
                /* Correction: x = -H^{-1}(f + C'*lambda) */
                for (int i = 0; i < n; i++) {
                    double s = qp->f[i];
                    for (int j = 0; j < m; j++) s += qp->C[j * n + i] * lambda[j];
                    temp[i] = -s;
                }
                mpc_cholesky_solve_inplace(Hcopy2, temp, n); /* Hcopy2 is modified, use fresh */
                /* Actually need fresh H copy each time */
                free(temp);
            }
            free(Hcopy2);
        }
        /* Simpler approach: compute x = -H^{-1}*f - H^{-1}*C'*lambda using precomputed */
        for (int i = 0; i < n; i++) {
            result->x[i] = -Hinvf[i];
            for (int j = 0; j < m; j++)
                result->x[i] -= HinvCt[i * m + j] * lambda[j];
        }
        free(Ctl);
    }
    /* Objective */
    double *Hx = (double*)malloc((size_t)n * sizeof(double));
    if (Hx) {
        mpc_mat_vec_mul(qp->H, result->x, Hx, n, n);
        result->obj = 0.5 * mpc_vec_dot(result->x, Hx, n)
                    + mpc_vec_dot(qp->f, result->x, n);
        free(Hx);
    }
    if (result->lambda && m > 0)
        memcpy(result->lambda, lambda, (size_t)m * sizeof(double));
    result->feasible = 1;
    result->status = 0;
    free(HinvCt); free(Hinvf); free(M); free(omega);
    free(lambda); free(lambda_old);
    return 0;
}

/* ================================================================
 * Interior-Point QP Solver (simplified Mehrotra-style)
 *
 * Uses logarithmic barrier for inequalities + direct KKT solve.
 * ================================================================ */

int mpc_qp_interior_point(const mpc_qp_problem_t *qp,
                           const mpc_qp_config_t *config,
                           mpc_qp_result_t *result) {
    if (!qp || !config || !result) return -1;
    int n = qp->n, m = qp->m;
    /* Initialize: x = 0, s = 1 (slacks), lambda = 1 */
    double *x = result->x;
    memset(x, 0, (size_t)n * sizeof(double));
    double *s = (double*)malloc((size_t)m * sizeof(double));
    double *lam = (double*)malloc((size_t)m * sizeof(double));
    if (!s || !lam) { free(s); free(lam); return -1; }
    for (int i = 0; i < m; i++) { s[i] = 1.0; lam[i] = 1.0; }
    double mu = 1.0;
    for (int iter = 0; iter < config->max_iter; iter++) {
        /* Compute residuals */
        /* r_dual = H*x + f + C'*lambda */
        double *r_dual = (double*)malloc((size_t)n * sizeof(double));
        double *r_cent = (double*)malloc((size_t)m * sizeof(double));
        if (!r_dual || !r_cent) { free(r_dual); free(r_cent); break; }
        mpc_mat_vec_mul(qp->H, x, r_dual, n, n);
        for (int i = 0; i < n; i++) {
            r_dual[i] += qp->f[i];
            for (int j = 0; j < m; j++)
                r_dual[i] += qp->C[j * n + i] * lam[j];
        }
        /* r_prim = C*x - d + s */
        double *r_prim = (double*)malloc((size_t)m * sizeof(double));
        if (!r_prim) { free(r_dual); free(r_cent); break; }
        for (int j = 0; j < m; j++) {
            double Cx = 0.0;
            for (int i = 0; i < n; i++) Cx += qp->C[j * n + i] * x[i];
            r_prim[j] = Cx - qp->d[j] + s[j];
        }
        /* r_cent = S*Lambda*e - mu*e */
        double cent_norm = 0.0;
        for (int j = 0; j < m; j++) {
            r_cent[j] = s[j] * lam[j] - mu;
            cent_norm += fabs(r_cent[j]);
        }
        /* Check convergence */
        double dual_norm = mpc_vec_norm_inf(r_dual, n);
        double prim_norm = mpc_vec_norm_inf(r_prim, m);
        if (dual_norm < config->tol && prim_norm < config->tol && mu < config->tol) {
            free(r_dual); free(r_prim); free(r_cent);
            result->iterations = iter + 1;
            break;
        }
        /* Solve KKT system for step directions */
        /* Simplified: use normal equations for delta_x */
        /* S^{-1} * Lambda */
        double *SinvLam = (double*)malloc((size_t)m * sizeof(double));
        double *rhs_mod = (double*)malloc((size_t)n * sizeof(double));
        if (!SinvLam || !rhs_mod) { free(r_dual); free(r_prim); free(r_cent);
                                     free(SinvLam); free(rhs_mod); break; }
        for (int j = 0; j < m; j++)
            SinvLam[j] = (s[j] > 1e-12) ? lam[j] / s[j] : lam[j] / 1e-12;
        /* H + C' * diag(S^{-1}*Lambda) * C */
        double *H_bar = (double*)malloc((size_t)(n * n) * sizeof(double));
        if (!H_bar) { free(r_dual); free(r_prim); free(r_cent);
                      free(SinvLam); free(rhs_mod); break; }
        memcpy(H_bar, qp->H, (size_t)(n * n) * sizeof(double));
        for (int j = 0; j < m; j++) {
            for (int i1 = 0; i1 < n; i1++)
                for (int i2 = 0; i2 < n; i2++)
                    H_bar[i1*n + i2] += SinvLam[j] *
                        qp->C[j*n + i1] * qp->C[j*n + i2];
        }
        /* RHS = -r_dual - C'*S^{-1}*(r_cent - Lambda*r_prim) */
        for (int i = 0; i < n; i++) rhs_mod[i] = -r_dual[i];
        for (int j = 0; j < m; j++) {
            double term = (s[j] > 1e-12) ? (r_cent[j] - lam[j]*r_prim[j])/s[j]
                                         : (r_cent[j] - lam[j]*r_prim[j])/1e-12;
            for (int i = 0; i < n; i++)
                rhs_mod[i] -= qp->C[j*n + i] * term;
        }
        /* Solve H_bar * delta_x = rhs_mod */
        double *delta_x = (double*)malloc((size_t)n * sizeof(double));
        if (!delta_x) { free(r_dual); free(r_prim); free(r_cent);
                        free(SinvLam); free(rhs_mod); free(H_bar); break; }
        memcpy(delta_x, rhs_mod, (size_t)n * sizeof(double));
        if (mpc_cholesky_solve_inplace(H_bar, delta_x, n) != 0) {
            free(H_bar); free(delta_x); free(r_dual); free(r_prim);
            free(r_cent); free(SinvLam); free(rhs_mod); break;
        }
        free(H_bar);
        /* delta_s = -r_prim - C*delta_x */
        double *delta_s = (double*)malloc((size_t)m * sizeof(double));
        double *delta_lam = (double*)malloc((size_t)m * sizeof(double));
        if (!delta_s || !delta_lam) {
            free(delta_x); free(delta_s); free(delta_lam); free(r_dual);
            free(r_prim); free(r_cent); free(SinvLam); free(rhs_mod); break;
        }
        for (int j = 0; j < m; j++) {
            double Cdx = 0.0;
            for (int i = 0; i < n; i++) Cdx += qp->C[j*n + i] * delta_x[i];
            delta_s[j] = -r_prim[j] - Cdx;
            delta_lam[j] = (s[j] > 1e-12) ? (-r_cent[j] - lam[j]*delta_s[j])/s[j]
                                          : 0.0;
        }
        /* Line search to keep s, lambda > 0 */
        double alpha = 1.0;
        for (int j = 0; j < m; j++) {
            if (s[j] + alpha*delta_s[j] <= 0.0)
                alpha = 0.99 * (-s[j]) / delta_s[j];
            if (lam[j] + alpha*delta_lam[j] <= 0.0)
                alpha = (alpha < 0.99*(-lam[j])/delta_lam[j]) ? alpha : 0.99*(-lam[j])/delta_lam[j];
        }
        if (alpha < 1e-8) alpha = 1e-8;
        /* Update */
        for (int i = 0; i < n; i++) x[i] += alpha * delta_x[i];
        for (int j = 0; j < m; j++) {
            s[j] += alpha * delta_s[j];
            lam[j] += alpha * delta_lam[j];
        }
        /* Reduce barrier */
        double gap = 0.0;
        for (int j = 0; j < m; j++) gap += s[j] * lam[j];
        mu = 0.1 * gap / (double)m;
        if (mu < 1e-12) mu = 1e-12;
        free(delta_x); free(delta_s); free(delta_lam);
        free(r_dual); free(r_prim); free(r_cent);
        free(SinvLam); free(rhs_mod);
        result->iterations = iter + 1;
    }
    /* Objective */
    double *Hx = (double*)malloc((size_t)n * sizeof(double));
    if (Hx) {
        mpc_mat_vec_mul(qp->H, x, Hx, n, n);
        result->obj = 0.5 * mpc_vec_dot(x, Hx, n) + mpc_vec_dot(qp->f, x, n);
        free(Hx);
    }
    if (result->lambda && m > 0) memcpy(result->lambda, lam, (size_t)m * sizeof(double));
    result->feasible = 1;
    result->status = 0;
    free(s); free(lam);
    return 0;
}

/* ================================================================
 * Gradient Projection for Box-Constrained QP
 *
 * For:  min 1/2 x'Hx + f'x  s.t. lb <= x <= ub
 *
 * At each iteration:
 *   x_{k+1} = P[x_k - alpha * (H*x_k + f)]
 * where P is projection onto bounds.
 * ================================================================ */

int mpc_qp_gradient_projection(const mpc_qp_problem_t *qp,
                                const mpc_qp_config_t *config,
                                mpc_qp_result_t *result) {
    if (!qp || !config || !result) return -1;
    int n = qp->n;
    double *x = result->x;
    if (config->warm_start && config->x_init)
        memcpy(x, config->x_init, (size_t)n * sizeof(double));
    else
        memset(x, 0, (size_t)n * sizeof(double));
    double *grad = (double*)malloc((size_t)n * sizeof(double));
    if (!grad) return -1;
    for (int iter = 0; iter < config->max_iter; iter++) {
        /* grad = H*x + f */
        mpc_mat_vec_mul(qp->H, x, grad, n, n);
        for (int i = 0; i < n; i++) grad[i] += qp->f[i];
        /* Line search (Barzilai-Borwein-like step) */
        double alpha = 1.0;
        /* Compute BB step size */
        double gg = mpc_vec_dot(grad, grad, n);
        double *Hg = (double*)malloc((size_t)n * sizeof(double));
        if (Hg) {
            mpc_mat_vec_mul(qp->H, grad, Hg, n, n);
            double gHg = mpc_vec_dot(grad, Hg, n);
            if (gHg > 1e-12) alpha = gg / gHg;
            free(Hg);
        }
        if (alpha > 1e6) alpha = 1.0;
        if (alpha < 1e-12) alpha = 1e-6;
        /* Take step and project */
        double *x_new = (double*)malloc((size_t)n * sizeof(double));
        if (!x_new) { free(grad); return -1; }
        for (int i = 0; i < n; i++) {
            double xi = x[i] - alpha * grad[i];
            if (xi < qp->x_lb[i]) xi = qp->x_lb[i];
            if (xi > qp->x_ub[i]) xi = qp->x_ub[i];
            x_new[i] = xi;
        }
        /* Check convergence */
        double diff = 0.0;
        for (int i = 0; i < n; i++) {
            double d = x_new[i] - x[i];
            diff += d * d;
        }
        memcpy(x, x_new, (size_t)n * sizeof(double));
        free(x_new);
        if (sqrt(diff) < config->tol) {
            result->iterations = iter + 1;
            break;
        }
        result->iterations = iter + 1;
    }
    double *Hx = (double*)malloc((size_t)n * sizeof(double));
    if (Hx) {
        mpc_mat_vec_mul(qp->H, x, Hx, n, n);
        result->obj = 0.5 * mpc_vec_dot(x, Hx, n) + mpc_vec_dot(qp->f, x, n);
        free(Hx);
    }
    result->feasible = 1;
    result->status = 0;
    free(grad);
    return 0;
}
