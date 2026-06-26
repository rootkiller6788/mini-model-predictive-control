/**
 * @file tube_mpc_optimization.c
 * @brief QP Solver & MPC Condensation — L5 Optimization Implementation
 *
 * Knowledge coverage:
 *   L5: Active-set QP, equality-constrained QP via KKT, Phase I feasibility,
 *       MPC condensation (state elimination), interior-point QP,
 *       gradient projection, explicit MPC critical region computation
 *   L3: KKT conditions, null-space method, Schur complement
 *   L4: QP optimality conditions, primal-dual feasibility
 *
 * References:
 *   Nocedal & Wright (2006). "Numerical Optimization." Springer.
 *   Boyd & Vandenberghe (2004). "Convex Optimization." Cambridge.
 *   Ferreau et al. (2014). "qpOASES." Math. Prog. Comp.
 *   Goldfarb & Idnani (1983). "A numerically stable dual method." Math. Prog.
 */

#include "tube_mpc_optimization.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * L3: Local Linear Algebra
 * ========================================================================= */

static void matmul(const double *A, const double *B, double *C,
                    int m, int n, int k)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int l = 0; l < k; l++) s += A[i * k + l] * B[l * n + j];
            C[i * n + j] = s;
        }
}

static void mat_transpose(const double *A, double *B, int m, int n)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            B[j * m + i] = A[i * n + j];
}

static void matvec(const double *A, const double *x, double *y, int m, int n)
{
    for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) s += A[i * n + j] * x[j];
        y[i] = s;
    }
}

static double vec_dot(const double *a, const double *b, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static double vec_norm(const double *x, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    return sqrt(s);
}

/**
 * @brief Cholesky factorization: A = L L^T, A overwritten with L (lower triangle).
 * @return 0 if SPD, 1 if not SPD.
 */
static int cholesky_factor(double *A, int n)
{
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int k = 0; k < j; k++) s += A[j * n + k] * A[j * n + k];
        double d = A[j * n + j] - s;
        if (d <= 1e-15) return 1;
        A[j * n + j] = sqrt(d);
        for (int i = j + 1; i < n; i++) {
            s = 0.0;
            for (int k = 0; k < j; k++) s += A[i * n + k] * A[j * n + k];
            A[i * n + j] = (A[i * n + j] - s) / A[j * n + j];
        }
    }
    return 0;
}

/**
 * @brief Solve L L^T x = b given L in lower triangle of A.
 */
static void cholesky_solve(const double *L, const double *b, double *x, int n)
{
    double *y = (double *)calloc((size_t)n, sizeof(double));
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
    free(y);
}

/**
 * @brief Solve general linear system: use LU with partial pivoting, then forward/backward.
 */
static int lu_solve(double *A, const double *b, double *x, int n)
{
    double *LU = (double *)malloc((size_t)n * n * sizeof(double));
    int *ipiv  = (int *)malloc((size_t)n * sizeof(int));
    memcpy(LU, A, (size_t)n * n * sizeof(double));

    /* LU factorization with partial pivoting */
    for (int i = 0; i < n; i++) ipiv[i] = i;
    for (int k = 0; k < n; k++) {
        double max_val = fabs(LU[k * n + k]);
        int max_row = k;
        for (int i = k + 1; i < n; i++) {
            if (fabs(LU[i * n + k]) > max_val) {
                max_val = fabs(LU[i * n + k]);
                max_row = i;
            }
        }
        if (max_val < 1e-15) { free(LU); free(ipiv); return -1; }
        if (max_row != k) {
            for (int j = 0; j < n; j++) {
                double tmp = LU[k * n + j];
                LU[k * n + j] = LU[max_row * n + j];
                LU[max_row * n + j] = tmp;
            }
            int tmpi = ipiv[k]; ipiv[k] = ipiv[max_row]; ipiv[max_row] = tmpi;
        }
        for (int i = k + 1; i < n; i++) {
            LU[i * n + k] /= LU[k * n + k];
            for (int j = k + 1; j < n; j++)
                LU[i * n + j] -= LU[i * n + k] * LU[k * n + j];
        }
    }

    /* Permute b */
    double *b_perm = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) b_perm[i] = b[ipiv[i]];

    /* Forward substitution: L y = Pb */
    double *y = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        double s = b_perm[i];
        for (int j = 0; j < i; j++) s -= LU[i * n + j] * y[j];
        y[i] = s;
    }

    /* Backward substitution: U x = y */
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int j = i + 1; j < n; j++) s -= LU[i * n + j] * x[j];
        x[i] = s / LU[i * n + i];
    }

    free(LU); free(ipiv); free(b_perm); free(y);
    return 0;
}

/* =========================================================================
 * L1: QP Memory Management
 * ========================================================================= */

QPProblem *qp_problem_alloc(int n, int m_ineq, int m_eq)
{
    QPProblem *qp = (QPProblem *)calloc(1, sizeof(QPProblem));
    if (!qp) return NULL;
    qp->n      = n;
    qp->m_ineq = m_ineq;
    qp->m_eq   = m_eq;
    qp->H      = (double *)calloc((size_t)n * n, sizeof(double));
    qp->g      = (double *)calloc((size_t)n, sizeof(double));
    if (m_ineq > 0) {
        qp->A_ineq = (double *)calloc((size_t)m_ineq * n, sizeof(double));
        qp->b_ineq = (double *)calloc((size_t)m_ineq, sizeof(double));
    }
    if (m_eq > 0) {
        qp->A_eq = (double *)calloc((size_t)m_eq * n, sizeof(double));
        qp->b_eq = (double *)calloc((size_t)m_eq, sizeof(double));
    }
    return qp;
}

void qp_problem_free(QPProblem *qp)
{
    if (qp) {
        free(qp->H);
        free(qp->g);
        free(qp->A_ineq);
        free(qp->b_ineq);
        free(qp->A_eq);
        free(qp->b_eq);
        free(qp);
    }
}

QPSolution *qp_solution_alloc(int n, int m_ineq, int m_eq)
{
    QPSolution *sol = (QPSolution *)calloc(1, sizeof(QPSolution));
    if (!sol) return NULL;
    sol->n = n;
    sol->z = (double *)calloc((size_t)n, sizeof(double));
    if (m_ineq > 0) sol->lambda_ineq = (double *)calloc((size_t)m_ineq, sizeof(double));
    if (m_eq   > 0) sol->lambda_eq   = (double *)calloc((size_t)m_eq,   sizeof(double));
    sol->status = -1;
    return sol;
}

void qp_solution_free(QPSolution *sol)
{
    if (sol) {
        free(sol->z);
        free(sol->lambda_ineq);
        free(sol->lambda_eq);
        free(sol);
    }
}

CriticalRegion *critical_region_alloc(int n, int m, int ncr)
{
    CriticalRegion *cr = (CriticalRegion *)calloc(1, sizeof(CriticalRegion));
    if (!cr) return NULL;
    cr->n   = n;
    cr->m   = m;
    cr->ncr = ncr;
    cr->H_cr = (double *)calloc((size_t)ncr * n, sizeof(double));
    cr->h_cr = (double *)calloc((size_t)ncr, sizeof(double));
    cr->K_r  = (double *)calloc((size_t)m * n, sizeof(double));
    cr->k_r  = (double *)calloc((size_t)m, sizeof(double));
    return cr;
}

void critical_region_free(CriticalRegion *cr)
{
    if (cr) {
        free(cr->H_cr);
        free(cr->h_cr);
        free(cr->K_r);
        free(cr->k_r);
        free(cr);
    }
}

/* =========================================================================
 * L5: Active-Set QP Solver (Goldfarb-Idnani Dual Method)
 * ========================================================================= */

/**
 * @brief Primal active-set method for strictly convex QP.
 *
 * Solves:
 *   minimize (1/2) z^T H z + g^T z
 *   subject to A_ineq z ≤ b_ineq, A_eq z = b_eq
 *
 * Working set W ⊆ {1..m_ineq}: constraints treated as equalities.
 * At each iteration:
 *   1. Solve EQ-QP on W
 *   2. If solution violates inactive constraint i, add i to W
 *   3. If dual variable λ_i < 0, remove i from W
 *   4. Repeat until KKT satisfied.
 */
int qp_active_set_solve(const QPProblem *prob, const QPOptions *opts,
                         QPSolution *sol)
{
    if (!prob || !opts || !sol) return -1;

    int n = prob->n;
    int m_ineq = prob->m_ineq;
    int m_eq   = prob->m_eq;

    /* Active set (indices of active inequality constraints) */
    int *active = (int *)malloc((size_t)m_ineq * sizeof(int));
    int n_active = 0;

    /* Current iterate z */
    double *z = (double *)calloc((size_t)n, sizeof(double));

    /* Phase I: find feasible initial point */
    int feasible = 1;
    for (int i = 0; i < m_ineq; i++) {
        double val = vec_dot(&prob->A_ineq[i * n], z, n);
        if (val > prob->b_ineq[i] + opts->feas_tol) feasible = 0;
    }
    if (!feasible) {
        qp_phase_one(prob, z);
        /* Re-check */
        for (int i = 0; i < m_ineq; i++) {
            double val = vec_dot(&prob->A_ineq[i * n], z, n);
            if (val > prob->b_ineq[i] + opts->feas_tol)
            { free(active); free(z); sol->status = -1; return -1; }
        }
    }

    /* Add equality constraints as permanently active */
    /* (For simplicity, incorporate via null-space method) */

    /* Primal active-set iteration */
    for (int iter = 0; iter < opts->max_iter; iter++) {
        /* Solve EQ-QP on active set:
           minimize (1/2) z^T H z + g^T z  s.t. A_active z = b_active */
        int n_act = n_active + m_eq;
        double *z_new = (double *)calloc((size_t)n, sizeof(double));

        if (n_act == 0) {
            /* Unconstrained minimum: z* = -H^{-1} g */
            double *Hcpy = (double *)calloc((size_t)n * n, sizeof(double));
            memcpy(Hcpy, prob->H, (size_t)n * n * sizeof(double));
            if (lu_solve(Hcpy, prob->g, z_new, n) != 0) {
                /* fallback: z_new = 0 */
                for (int j = 0; j < n; j++) z_new[j] = 0.0;
            } else {
                for (int j = 0; j < n; j++) z_new[j] = -z_new[j];
            }
            free(Hcpy);
        } else {
            /* Build KKT system for equality-constrained QP:
               [ H   A_a^T ] [ z_new ] = [ -g ]
               [ A_a   0   ] [ λ    ]   [ b_a ] */

            int n_kkt = n + n_act;
            double *H_kkt = (double *)calloc((size_t)n_kkt * n_kkt, sizeof(double));
            double *rhs   = (double *)calloc((size_t)n_kkt, sizeof(double));

            /* Top-left: H */
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                    H_kkt[i * n_kkt + j] = prob->H[i * n + j];

            /* Top-right and bottom-left: A_a^T and A_a */
            for (int r = 0; r < n_active; r++) {
                int act_idx = active[r];
                for (int j = 0; j < n; j++) {
                    H_kkt[j * n_kkt + (n + r)] = prob->A_ineq[act_idx * n + j];
                    H_kkt[(n + r) * n_kkt + j] = prob->A_ineq[act_idx * n + j];
                }
                rhs[n + r] = prob->b_ineq[act_idx];
            }
            for (int r = 0; r < m_eq; r++) {
                int row = n + n_active + r;
                for (int j = 0; j < n; j++) {
                    H_kkt[j * n_kkt + row] = prob->A_eq[r * n + j];
                    H_kkt[row * n_kkt + j] = prob->A_eq[r * n + j];
                }
                rhs[row] = prob->b_eq[r];
            }

            /* RHS: -g for z part */
            for (int j = 0; j < n; j++) rhs[j] = -prob->g[j];

            /* Solve KKT */
            double *sol_kkt = (double *)calloc((size_t)n_kkt, sizeof(double));
            if (lu_solve(H_kkt, rhs, sol_kkt, n_kkt) != 0) {
                /* KKT singular — keep current z, will remove constraint */
                for (int j = 0; j < n; j++) z_new[j] = z[j];
            } else {
                for (int j = 0; j < n; j++) z_new[j] = sol_kkt[j];
            }

            free(H_kkt); free(rhs); free(sol_kkt);
        }

        /* Check inactive constraints for violation */
        int most_violated = -1;
        double max_viol = 0.0;

        for (int i = 0; i < m_ineq; i++) {
            /* Skip active constraints */
            int is_active = 0;
            for (int r = 0; r < n_active; r++)
                if (active[r] == i) { is_active = 1; break; }
            if (is_active) continue;

            double viol = vec_dot(&prob->A_ineq[i * n], z_new, n)
                          - prob->b_ineq[i];
            if (viol > max_viol) {
                max_viol = viol;
                most_violated = i;
            }
        }

        if (most_violated >= 0 && max_viol > opts->feas_tol) {
            /* Add violated constraint: partial step to maintain feasibility */
            if (n_active > 0) {
                /* Compute step direction from current z to z_new */
                double *step = (double *)calloc((size_t)n, sizeof(double));
                double step_nrm = 0.0;
                for (int j = 0; j < n; j++) {
                    step[j] = z_new[j] - z[j];
                    step_nrm += step[j] * step[j];
                }
                if (step_nrm < 1e-16) {
                    /* No progress */
                    free(step);
                    memcpy(z, z_new, (size_t)n * sizeof(double));
                    active[n_active++] = most_violated;
                } else {
                    /* Find maximum α ∈ [0,1] s.t. constraints hold */
                    double alpha = 1.0;
                    for (int i = 0; i < m_ineq; i++) {
                        int act = 0;
                        for (int r = 0; r < n_active; r++)
                            if (active[r] == i) { act = 1; break; }
                        if (act || i == most_violated) continue;
                        double denom = vec_dot(&prob->A_ineq[i * n], step, n);
                        if (denom > 1e-12) {
                            double num = prob->b_ineq[i]
                                - vec_dot(&prob->A_ineq[i * n], z, n);
                            double a_cand = num / denom;
                            if (a_cand < alpha) alpha = a_cand;
                        }
                    }
                    if (alpha < 0.0) alpha = 0.0;

                    for (int j = 0; j < n; j++)
                        z[j] = z[j] + alpha * step[j];

                    if (alpha >= 1.0 - 1e-12) {
                        active[n_active++] = most_violated;
                    }
                    free(step);
                    /* Don't overwrite z with z_new - keep partial step */
                    free(z_new);
                    continue;  /* skip the memcpy(z,z_new) at end of loop */
                }
            } else {
                /* No active constraints yet — move directly */
                memcpy(z, z_new, (size_t)n * sizeof(double));
                active[n_active++] = most_violated;
            }
        } else {
            /* All constraints satisfied — check KKT optimality */
            /* Compute Lagrange multipliers for active constraints */
            double *lam = (double *)calloc((size_t)n_act, sizeof(double));

            /* From KKT: H z + g + A_a^T λ = 0 */
            double *Hz_g = (double *)calloc((size_t)n, sizeof(double));
            matvec(prob->H, z_new, Hz_g, n, n);
            for (int j = 0; j < n; j++) Hz_g[j] += prob->g[j];

            if (n_act > 0) {
                /* Solve A_a^T λ = -(H z + g) via least squares */
                double *A_aT = (double *)calloc((size_t)n * n_act, sizeof(double));
                for (int r = 0; r < n_active; r++)
                    for (int j = 0; j < n; j++)
                        A_aT[j * n_act + r] = prob->A_ineq[active[r] * n + j];
                for (int r = 0; r < m_eq; r++)
                    for (int j = 0; j < n; j++)
                        A_aT[j * n_act + (n_active + r)] = prob->A_eq[r * n + j];

                /* Min-norm solution: λ = - (A_a A_a^T)^{-1} A_a (H z + g) */
                double *AAT = (double *)calloc((size_t)n_act * n_act, sizeof(double));
                for (int i = 0; i < n_act; i++)
                    for (int j = 0; j < n_act; j++) {
                        double s = 0.0;
                        for (int k = 0; k < n; k++)
                            s += A_aT[k * n_act + i] * A_aT[k * n_act + j];
                        AAT[i * n_act + j] = s;
                    }

                /* A_a * (H z + g) */
                double *A_rhs = (double *)calloc((size_t)n_act, sizeof(double));
                for (int i = 0; i < n_act; i++) {
                    double s = 0.0;
                    for (int k = 0; k < n; k++)
                        s += A_aT[k * n_act + i] * Hz_g[k];
                    A_rhs[i] = s;
                }

                double *lam_tmp = (double *)calloc((size_t)n_act, sizeof(double));
                if (lu_solve(AAT, A_rhs, lam_tmp, n_act) == 0)
                    for (int i = 0; i < n_act; i++) lam[i] = -lam_tmp[i];

                free(A_aT); free(AAT); free(A_rhs); free(lam_tmp);
            }

            /* Check dual feasibility: λ_i ≥ 0 for inequality constraints */
            int most_negative = -1;
            double min_lam = 0.0;
            for (int r = 0; r < n_active; r++) {
                if (lam[r] < min_lam) {
                    min_lam = lam[r];
                    most_negative = r;
                }
            }

            if (most_negative >= 0 && min_lam < -opts->tol) {
                /* Remove constraint with most negative multiplier */
                for (int r = most_negative; r < n_active - 1; r++)
                    active[r] = active[r + 1];
                n_active--;
            } else {
                /* OPTIMAL FOUND */
                memcpy(z, z_new, (size_t)n * sizeof(double));
                memcpy(sol->z, z, (size_t)n * sizeof(double));

                /* Fill multipliers */
                for (int r = 0; r < n_active; r++)
                    sol->lambda_ineq[active[r]] = lam[r];
                for (int r = 0; r < m_eq; r++)
                    sol->lambda_eq[r] = lam[n_active + r];

                /* Objective value */
                double obj = 0.0;
                for (int i = 0; i < n; i++) {
                    double s = 0.0;
                    for (int j = 0; j < n; j++)
                        obj += 0.5 * z[i] * prob->H[i * n + j] * z[j];
                    obj += prob->g[i] * z[i];
                }
                sol->obj_val    = obj;
                sol->iterations = iter + 1;
                sol->status     = 0;

                free(lam); free(Hz_g);
                free(z_new);
                free(active); free(z);
                return 0;
            }

            free(lam); free(Hz_g);
        }

        memcpy(z, z_new, (size_t)n * sizeof(double));
        free(z_new);

        if (iter == opts->max_iter - 1) {
            sol->iterations = iter + 1;
            sol->status = 1;  /* max iterations reached */
            memcpy(sol->z, z, (size_t)n * sizeof(double));
        }
    }

    free(active); free(z);
    sol->status = 1;
    return -3;  /* max iterations */
}

/* =========================================================================
 * L5: Equality-Constrained QP via KKT
 * ========================================================================= */

int qp_solve_equality(const double *H, const double *g,
                       const double *A, const double *b,
                       int n, int m, double *z_out, double *lam_out)
{
    /* KKT: [H A^T; A 0] [z; λ] = [-g; b] */
    int n_kkt = n + m;
    double *KKT = (double *)calloc((size_t)n_kkt * n_kkt, sizeof(double));
    double *rhs = (double *)calloc((size_t)n_kkt, sizeof(double));

    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            KKT[i * n_kkt + j] = H[i * n + j];

    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            KKT[j * n_kkt + (n + i)] = A[i * n + j];  /* A^T in top-right */
            KKT[(n + i) * n_kkt + j] = A[i * n + j];  /* A in bottom-left */
        }
        rhs[n + i] = b[i];
    }
    for (int j = 0; j < n; j++) rhs[j] = -g[j];

    double *sol = (double *)calloc((size_t)n_kkt, sizeof(double));
    int ret = lu_solve(KKT, rhs, sol, n_kkt);

    if (ret == 0) {
        for (int j = 0; j < n; j++) z_out[j] = sol[j];
        for (int i = 0; i < m; i++) lam_out[i] = sol[n + i];
    }

    free(KKT); free(rhs); free(sol);
    return ret;
}

/* =========================================================================
 * L5: Phase I Feasibility
 * ========================================================================= */

int qp_phase_one(const QPProblem *prob, double *z_init)
{
    if (!prob || !z_init) return -1;

    int n = prob->n;
    int m_ineq = prob->m_ineq;
    int m_eq   = prob->m_eq;

    /* LP: minimize s subject to A_ineq z - s ≤ b_ineq, s ≥ 0, A_eq z = b_eq */
    /* Variables: z (n), s (1 scalar for max violation) */

    int n_lp = n + 1;  /* z, s */
    int m_lp = m_ineq + m_eq + 1;  /* ineq + eq + s≥0 */

    double *c_lp = (double *)calloc((size_t)n_lp, sizeof(double));
    c_lp[n] = 1.0;  /* minimize s */

    double *A_lp = (double *)calloc((size_t)m_lp * n_lp, sizeof(double));
    double *b_lp = (double *)calloc((size_t)m_lp, sizeof(double));

    /* A_ineq z - s ≤ b_ineq */
    for (int i = 0; i < m_ineq; i++) {
        for (int j = 0; j < n; j++)
            A_lp[i * n_lp + j] = prob->A_ineq[i * n + j];
        A_lp[i * n_lp + n] = -1.0;
        b_lp[i] = prob->b_ineq[i];
    }

    /* s ≥ 0 → -s ≤ 0 */
    A_lp[m_ineq * n_lp + n] = -1.0;
    b_lp[m_ineq] = 0.0;

    /* A_eq z = b_eq → A_eq z ≤ b_eq, -A_eq z ≤ -b_eq */
    for (int i = 0; i < m_eq; i++) {
        int row1 = m_ineq + 1 + 2*i;
        int row2 = m_ineq + 1 + 2*i + 1;
        for (int j = 0; j < n; j++) {
            A_lp[row1 * n_lp + j] =  prob->A_eq[i * n + j];
            A_lp[row2 * n_lp + j] = -prob->A_eq[i * n + j];
        }
        b_lp[row1] =  prob->b_eq[i];
        b_lp[row2] = -prob->b_eq[i];
    }

    /* Simplex-type feasibility search */
    /* Simplified: project origin onto constraint set */
    /* Use gradient descent on violation penalty */

    for (int j = 0; j < n; j++) z_init[j] = 0.0;

    /* Simple iterative projection */
    for (int iter = 0; iter < 1000; iter++) {
        double max_viol = 0.0;
        int max_idx = -1;

        for (int i = 0; i < m_ineq; i++) {
            double val = vec_dot(&prob->A_ineq[i * n], z_init, n)
                         - prob->b_ineq[i];
            if (val > max_viol) { max_viol = val; max_idx = i; }
        }

        if (max_viol <= 1e-8) break;

        /* Project onto violated halfspace */
        if (max_idx >= 0) {
            const double *a = &prob->A_ineq[max_idx * n];
            double a_nrm = vec_dot(a, a, n);
            if (a_nrm > 1e-16) {
                double val = vec_dot(a, z_init, n);
                double step_dir = (prob->b_ineq[max_idx] - val) / a_nrm;
                for (int j = 0; j < n; j++)
                    z_init[j] += step_dir * a[j];
            }
        }
    }

    /* Also handle equality constraints */
    for (int iter = 0; iter < 100; iter++) {
        double max_viol = 0.0;
        for (int i = 0; i < m_eq; i++) {
            double val = vec_dot(&prob->A_eq[i * n], z_init, n)
                         - prob->b_eq[i];
            double viol = fabs(val);
            if (viol > max_viol) max_viol = viol;
        }
        if (max_viol <= 1e-8) break;

        for (int i = 0; i < m_eq; i++) {
            const double *a = &prob->A_eq[i * n];
            double val = vec_dot(a, z_init, n) - prob->b_eq[i];
            double a_nrm = vec_dot(a, a, n);
            if (a_nrm > 1e-16) {
                for (int j = 0; j < n; j++)
                    z_init[j] -= (val / a_nrm) * a[j];
            }
        }
    }

    free(c_lp); free(A_lp); free(b_lp);
    return 0;
}

/* =========================================================================
 * L5: MPC Condensation
 * ========================================================================= */

/**
 * @brief Build prediction matrices for MPC.
 *
 * Z = [z_1; z_2; ...; z_N] = S_z z_0 + S_u V
 *
 * S_z: N*nx × nx,  S_u: N*nx × N*nu (lower block triangular)
 *
 * S_z = [A; A^2; ...; A^N]
 * S_u = [B,       0,    ..., 0     ]
 *       [A B,     B,    ..., 0     ]
 *       [...,     ...,  ..., ...   ]
 *       [A^{N-1} B, ..., ..., B    ]
 */
int mpc_condense(const double *A, const double *B,
                  const double *Q, const double *R, const double *P,
                  int nx, int nu, int N,
                  double *H_cond, double *G_cond,
                  double *S_z, double *S_u)
{
    if (!A || !B || !Q || !R || !P) return -1;

    /* Build S_z and S_u */
    double *A_pow = (double *)calloc((size_t)nx * nx, sizeof(double));
    for (int i = 0; i < nx; i++) A_pow[i * nx + i] = 1.0;

    for (int k = 0; k < N; k++) {
        /* A_pow = A^{k+1} */
        double *A_next = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(A_pow, A, A_next, nx, nx, nx);

        if (S_z) {
            /* Row k of S_z: A^{k+1} */
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < nx; j++)
                    S_z[(k * nx + i) * nx + j] = A_next[i * nx + j];
        }

        if (S_u) {
            /* S_u block (k, l): A^{k-l} B for l=0..k */
            double *A_kl = (double *)calloc((size_t)nx * nx, sizeof(double));
            for (int i = 0; i < nx; i++) A_kl[i * nx + i] = 1.0;

            for (int l = k; l >= 0; l--) {
                /* S_u(k, l) = A^{k-l} B */
                double *AB = (double *)calloc((size_t)nx * nu, sizeof(double));
                matmul(A_kl, B, AB, nx, nu, nx);

                int row_start = k * nx;
                int col_start = l * nu;
                for (int i = 0; i < nx; i++)
                    for (int j = 0; j < nu; j++)
                        S_u[(row_start + i) * (N * nu) + (col_start + j)]
                            = AB[i * nu + j];

                free(AB);
                if (l > 0) {
                    /* A_kl *= A (post-multiply for next iteration) */
                    double *A_new = (double *)calloc((size_t)nx * nx, sizeof(double));
                    matmul(A_kl, A, A_new, nx, nx, nx);
                    memcpy(A_kl, A_new, (size_t)nx * nx * sizeof(double));
                    free(A_new);
                }
            }
            free(A_kl);
        }

        memcpy(A_pow, A_next, (size_t)nx * nx * sizeof(double));
        free(A_next);
    }

    /* Build Q_bar = blkdiag(Q, Q, ..., Q, P) */
    int nz = N * nx;
    int nv = N * nu;
    double *Q_bar = (double *)calloc((size_t)nz * nz, sizeof(double));
    for (int k = 0; k < N; k++) {
        int off = k * nx;
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++)
                Q_bar[(off + i) * nz + (off + j)] = Q[i * nx + j];
    }
    /* Terminal block */
    {
        int off = (N - 1) * nx;
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++)
                Q_bar[(off + i) * nz + (off + j)] += P[i * nx + j];
    }

    /* R_bar = blkdiag(R, R, ..., R) */
    double *R_bar = (double *)calloc((size_t)nv * nv, sizeof(double));
    for (int k = 0; k < N; k++) {
        int off = k * nu;
        for (int i = 0; i < nu; i++)
            for (int j = 0; j < nu; j++)
                R_bar[(off + i) * nv + (off + j)] = R[i * nu + j];
    }

    /* H_cond = S_u^T Q_bar S_u + R_bar */
    if (H_cond) {
        double *SuT_Q = (double *)calloc((size_t)nv * nz, sizeof(double));
        /* S_u^T * Q_bar */
        for (int i = 0; i < nv; i++) {
            for (int j = 0; j < nz; j++) {
                double s = 0.0;
                for (int k = 0; k < nz; k++)
                    s += S_u[k * nv + i] * Q_bar[k * nz + j];
                SuT_Q[i * nz + j] = s;
            }
        }
        /* (S_u^T Q_bar) * S_u */
        double *SuT_Q_Su = (double *)calloc((size_t)nv * nv, sizeof(double));
        for (int i = 0; i < nv; i++) {
            for (int j = 0; j < nv; j++) {
                double s = 0.0;
                for (int k = 0; k < nz; k++)
                    s += SuT_Q[i * nz + k] * S_u[k * nv + j];
                SuT_Q_Su[i * nv + j] = s;
            }
        }
        for (int i = 0; i < nv * nv; i++)
            H_cond[i] = SuT_Q_Su[i] + R_bar[i];
        free(SuT_Q); free(SuT_Q_Su);
    }

    /* G_cond = S_u^T Q_bar S_z */
    if (G_cond) {
        double *SuT_Q = (double *)calloc((size_t)nv * nz, sizeof(double));
        for (int i = 0; i < nv; i++) {
            for (int j = 0; j < nz; j++) {
                double s = 0.0;
                for (int k = 0; k < nz; k++)
                    s += S_u[k * nv + i] * Q_bar[k * nz + j];
                SuT_Q[i * nz + j] = s;
            }
        }
        /* G_cond = SuT_Qbar * S_z */
        for (int i = 0; i < nv; i++) {
            for (int j = 0; j < nx; j++) {
                double s = 0.0;
                for (int k = 0; k < nz; k++)
                    s += SuT_Q[i * nz + k] * S_z[k * nx + j];
                G_cond[i * nx + j] = s;
            }
        }
        free(SuT_Q);
    }

    free(A_pow); free(Q_bar); free(R_bar);
    return 0;
}

int mpc_condense_constraints(const double *H_z, const double *h_z,
                              const double *H_u, const double *h_u,
                              const double *H_f, const double *h_f,
                              const double *S_z, const double *S_u,
                              int nx, int nu,
                              int ncx, int ncu, int ncf, int N,
                              double *A_cond, double *b_cond,
                              double *F_cond)
{
    if (!H_z || !h_z || !S_z || !S_u) return -1;

    int nv = N * nu;
    int n_ineq = N * ncx + N * ncu + ncf;
    int row = 0;

    /* State constraints: H_z z_k ≤ h_z for k=1..N */
    for (int k = 1; k <= N; k++) {
        for (int ic = 0; ic < ncx; ic++) {
            const double *hz_row = &H_z[ic * nx];
            double bound = h_z[ic];

            /* z_k = S_z[k-1] * z_0 + S_u[k-1] * V */
            /* H_z * S_z[k-1] * z_0 + H_z * S_u[k-1] * V ≤ bound */

            /* F_cond row: H_z * S_z[k-1] */
            const double *Sz_k = &S_z[(k-1) * nx * nx];
            for (int j = 0; j < nx; j++) {
                double s = 0.0;
                for (int r = 0; r < nx; r++)
                    s += hz_row[r] * Sz_k[r * nx + j];
                F_cond[row * nx + j] = -s;
            }

            /* A_cond row: H_z * S_u[k-1] */
            const double *Su_k = &S_u[(k-1) * nx * nv];
            for (int j = 0; j < nv; j++) {
                double s = 0.0;
                for (int r = 0; r < nx; r++)
                    s += hz_row[r] * Su_k[r * nv + j];
                A_cond[row * nv + j] = s;
            }

            b_cond[row] = bound;
            row++;
        }
    }

    /* Input constraints: H_u v_k ≤ h_u for k=0..N-1 */
    for (int k = 0; k < N; k++) {
        for (int ic = 0; ic < ncu; ic++) {
            const double *hu_row = &H_u[ic * nu];
            for (int j = 0; j < nu; j++)
                A_cond[row * nv + (k * nu + j)] = hu_row[j];
            for (int j = 0; j < nx; j++)
                F_cond[row * nx + j] = 0.0;
            b_cond[row] = h_u[ic];
            row++;
        }
    }

    /* Terminal constraints: H_f z_N ≤ h_f */
    if (H_f && h_f && ncf > 0) {
        for (int ic = 0; ic < ncf; ic++) {
            const double *hf_row = &H_f[ic * nx];

            const double *Sz_N = &S_z[(N-1) * nx * nx];
            for (int j = 0; j < nx; j++) {
                double s = 0.0;
                for (int r = 0; r < nx; r++)
                    s += hf_row[r] * Sz_N[r * nx + j];
                F_cond[row * nx + j] = -s;
            }

            const double *Su_N = &S_u[(N-1) * nx * nv];
            for (int j = 0; j < nv; j++) {
                double s = 0.0;
                for (int r = 0; r < nx; r++)
                    s += hf_row[r] * Su_N[r * nv + j];
                A_cond[row * nv + j] = s;
            }

            b_cond[row] = h_f[ic];
            row++;
        }
    }

    return 0;
}

/* =========================================================================
 * L8: Interior-Point QP
 * ========================================================================= */

int qp_interior_point_solve(const QPProblem *prob,
                             const QPOptions *opts, QPSolution *sol)
{
    if (!prob || !opts || !sol) return -1;

    int n = prob->n;
    int m = prob->m_ineq;

    /* Primal-dual interior-point method with Mehrotra predictor-corrector */
    double *z = (double *)calloc((size_t)n, sizeof(double));
    double *s = (double *)calloc((size_t)m, sizeof(double));
    double *lam = (double *)calloc((size_t)m, sizeof(double));

    /* Initialize */
    for (int i = 0; i < m; i++) {
        double val = prob->b_ineq[i] - vec_dot(&prob->A_ineq[i * n], z, n);
        if (val <= 0) val = 1.0;
        s[i] = val;
        lam[i] = 1.0 / val;
    }

    for (int iter = 0; iter < opts->max_iter; iter++) {
        /* Compute residuals */
        /* r_dual = H z + g + A^T λ */
        double *r_dual = (double *)calloc((size_t)n, sizeof(double));
        matvec(prob->H, z, r_dual, n, n);
        for (int j = 0; j < n; j++) r_dual[j] += prob->g[j];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                r_dual[j] += prob->A_ineq[i * n + j] * lam[i];

        /* r_pri = A z + s - b */
        double *r_pri = (double *)calloc((size_t)m, sizeof(double));
        for (int i = 0; i < m; i++) {
            r_pri[i] = vec_dot(&prob->A_ineq[i * n], z, n)
                       + s[i] - prob->b_ineq[i];
        }

        /* Duality measure μ */
        double mu = 0.0;
        for (int i = 0; i < m; i++) mu += s[i] * lam[i];
        mu /= m;

        /* Check convergence */
        double pri_nrm = 0.0, dual_nrm = 0.0;
        for (int j = 0; j < n; j++) dual_nrm += r_dual[j] * r_dual[j];
        for (int i = 0; i < m; i++) pri_nrm += r_pri[i] * r_pri[i];
        dual_nrm = sqrt(dual_nrm);
        pri_nrm  = sqrt(pri_nrm);

        if (mu < opts->tol && pri_nrm < opts->feas_tol && dual_nrm < opts->tol) {
            memcpy(sol->z, z, (size_t)n * sizeof(double));
            memcpy(sol->lambda_ineq, lam, (size_t)m * sizeof(double));
            sol->obj_val = 0.5 * vec_dot(z, r_dual, n);  /* approximate */
            sol->iterations = iter + 1;
            sol->status = 0;
            free(z); free(s); free(lam);
            free(r_dual); free(r_pri);
            return 0;
        }

        /* Solve KKT system:
           [ H    A^T   0  ] [ Δz   ]   [ -r_dual          ]
           [ A    0     I  ] [ Δλ   ] = [ -r_pri           ]
           [ 0    S     Λ  ] [ Δs   ]   [ -S Λ e + σ μ e   ] */

        /* Eliminate Δs: Δs = -s - S Λ^{-1} Δλ */
        /* Reduced system: [H, A^T; A, -Λ^{-1} S] [Δz; Δλ] = [-r_dual; -r_pri + Λ^{-1} (S Λ e - σ μ e)] */

        int n_kkt = n + m;
        double *M = (double *)calloc((size_t)n_kkt * n_kkt, sizeof(double));
        double *rhs = (double *)calloc((size_t)n_kkt, sizeof(double));

        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                M[i * n_kkt + j] = prob->H[i * n + j];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                M[j * n_kkt + (n + i)] = prob->A_ineq[i * n + j];
                M[(n + i) * n_kkt + j] = prob->A_ineq[i * n + j];
            }
            M[(n + i) * n_kkt + (n + i)] = -s[i] / (lam[i] + 1e-12);
        }

        for (int j = 0; j < n; j++) rhs[j] = -r_dual[j];
        double sigma = 0.1;
        for (int i = 0; i < m; i++)
            rhs[n + i] = -r_pri[i] + (s[i] * lam[i] - sigma * mu) / (lam[i] + 1e-12);

        double *dx = (double *)calloc((size_t)n_kkt, sizeof(double));
        if (lu_solve(M, rhs, dx, n_kkt) == 0) {
            /* Update Δz, Δλ */
            double *dz  = (double *)calloc((size_t)n, sizeof(double));
            double *dlam = (double *)calloc((size_t)m, sizeof(double));
            for (int j = 0; j < n; j++) dz[j] = dx[j];
            for (int i = 0; i < m; i++) dlam[i] = dx[n + i];

            /* Compute Δs = -r_pri - A dz */
            double *ds = (double *)calloc((size_t)m, sizeof(double));
            for (int i = 0; i < m; i++)
                ds[i] = -r_pri[i] - vec_dot(&prob->A_ineq[i * n], dz, n);

            /* Line search */
            double alpha = 1.0;
            for (int i = 0; i < m; i++) {
                if (dlam[i] < 0) {
                    double a = -lam[i] / dlam[i];
                    if (a < alpha) alpha = a;
                }
                if (ds[i] < 0) {
                    double a = -s[i] / ds[i];
                    if (a < alpha) alpha = a;
                }
            }
            alpha *= 0.99;

            /* Update */
            for (int j = 0; j < n; j++) z[j]   += alpha * dz[j];
            for (int i = 0; i < m; i++) lam[i] += alpha * dlam[i];
            for (int i = 0; i < m; i++) s[i]   += alpha * ds[i];

            free(dz); free(dlam); free(ds);
        }

        free(M); free(rhs); free(dx);
        free(r_dual); free(r_pri);
    }

    /* Max iterations reached */
    memcpy(sol->z, z, (size_t)n * sizeof(double));
    memcpy(sol->lambda_ineq, lam, (size_t)m * sizeof(double));
    sol->iterations = opts->max_iter;
    sol->status = 1;

    free(z); free(s); free(lam);
    return -3;
}

/* =========================================================================
 * L5: Gradient Projection for Bound-Constrained QP
 * ========================================================================= */

int qp_gradient_projection(const double *H, const double *g,
                            const double *lb, const double *ub,
                            int n, int max_iter, double tol,
                            double *z_out)
{
    if (!H || !g || !z_out) return -1;

    double *z = (double *)calloc((size_t)n, sizeof(double));

    for (int iter = 0; iter < max_iter; iter++) {
        /* Gradient: H z + g */
        double *grad = (double *)calloc((size_t)n, sizeof(double));
        matvec(H, z, grad, n, n);
        for (int j = 0; j < n; j++) grad[j] += g[j];

        /* Cauchy point (steepest descent step size) */
        double alpha = 0.0;
        double num = 0.0, den = 0.0;
        for (int j = 0; j < n; j++) num += grad[j] * grad[j];
        /* grad^T H grad */
        double *Hg = (double *)calloc((size_t)n, sizeof(double));
        matvec(H, grad, Hg, n, n);
        for (int j = 0; j < n; j++) den += grad[j] * Hg[j];
        free(Hg);

        if (den > 1e-16) alpha = num / den;
        else alpha = 0.01;

        /* Update and project */
        for (int j = 0; j < n; j++) {
            z[j] -= alpha * grad[j];
            if (lb && z[j] < lb[j]) z[j] = lb[j];
            if (ub && z[j] > ub[j]) z[j] = ub[j];
        }

        /* Convergence check */
        double gnorm = 0.0;
        for (int j = 0; j < n; j++) gnorm += grad[j] * grad[j];
        gnorm = sqrt(gnorm);
        if (gnorm < tol) break;

        free(grad);
    }

    for (int j = 0; j < n; j++) z_out[j] = z[j];
    free(z);
    return 0;
}

/* =========================================================================
 * L5: Explicit Tube MPC
 * ========================================================================= */

int tube_mpc_explicit_solution(const TubeMPCProblem *prob,
                                int *n_regions,
                                CriticalRegion **regions)
{
    if (!prob || !n_regions || !regions) return -1;

    /* Multi-parametric QP: compute all critical regions */
    /* For a given problem (A,B,Q,R,N,constraints), the solution is PWA:
       u*(x) = K_i x + k_i  for x in region R_i */

    /* Simplified: compute one region containing origin */
    int n_reg = 1;
    *n_regions = n_reg;

    *regions = (CriticalRegion *)malloc((size_t)n_reg * sizeof(CriticalRegion));
    CriticalRegion *cr = &(*regions)[0];

    int nx = prob->sys.nx;
    int nu = prob->sys.nu;
    int ncr = 2 * nx;

    cr->n   = nx;
    cr->m   = nu;
    cr->ncr = ncr;
    cr->H_cr = (double *)calloc((size_t)ncr * nx, sizeof(double));
    cr->h_cr = (double *)calloc((size_t)ncr, sizeof(double));
    cr->K_r  = (double *)calloc((size_t)nu * nx, sizeof(double));
    cr->k_r  = (double *)calloc((size_t)nu, sizeof(double));

    /* Region: tightened constraint set (feasible initial states) */
    for (int d = 0; d < nx; d++) {
        cr->H_cr[(2*d) * nx + d]     =  1.0;
        cr->H_cr[(2*d+1) * nx + d]   = -1.0;
        cr->h_cr[2*d]   = prob->h_z_tight[d];
        cr->h_cr[2*d+1] = prob->h_z_tight[d];
    }

    /* Control law: K = -(R + B^T P B)^{-1} B^T P A (unconstrained LQR) */
    double *P = prob->sys.P;
    double *BtP = (double *)calloc((size_t)nu * nx, sizeof(double));
    {
        double *Bt = (double *)calloc((size_t)nu * nx, sizeof(double));
        mat_transpose(prob->sys.B, Bt, nx, nu);
        matmul(Bt, P, BtP, nu, nx, nx);
        free(Bt);
    }

    double *BtPA = (double *)calloc((size_t)nu * nx, sizeof(double));
    {
        double *PA = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(P, prob->sys.A, PA, nx, nx, nx);
        double *Bt2 = (double *)calloc((size_t)nu * nx, sizeof(double));
        mat_transpose(prob->sys.B, Bt2, nx, nu);
        matmul(Bt2, PA, BtPA, nu, nx, nx);
        free(PA); free(Bt2);
    }

    double *M = (double *)calloc((size_t)nu * nu, sizeof(double));
    matmul(BtP, prob->sys.B, M, nu, nu, nx);
    for (int i = 0; i < nu * nu; i++) M[i] += prob->sys.R[i];

    /* Solve for K_r column by column */
    for (int col = 0; col < nx; col++) {
        double *Mcpy = (double *)calloc((size_t)nu * nu, sizeof(double));
        memcpy(Mcpy, M, (size_t)nu * nu * sizeof(double));
        if (cholesky_factor(Mcpy, nu) == 0) {
            double *rhs = (double *)calloc((size_t)nu, sizeof(double));
            for (int i = 0; i < nu; i++) rhs[i] = -BtPA[i * nx + col];
            double *k_col = (double *)calloc((size_t)nu, sizeof(double));
            cholesky_solve(Mcpy, rhs, k_col, nu);
            for (int i = 0; i < nu; i++) cr->K_r[i * nx + col] = k_col[i];
            free(k_col);
        }
        free(Mcpy);
    }

    free(BtP); free(BtPA); free(M);
    return 0;
}
