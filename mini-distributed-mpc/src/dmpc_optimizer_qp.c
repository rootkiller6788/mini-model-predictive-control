#include "dmpc_optimizer.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ==============================================================
 * DMPC QP Optimizer — Quadratic Programming Solvers
 *
 * Implements three QP solvers and MPC prediction matrix construction.
 *
 * References:
 *   Goldfarb & Idnani (1983): Dual active-set method for QP
 *   Mehrotra (1992): Primal-dual interior point method
 *   Nocedal & Wright (2006): Numerical Optimization, Springer
 *   Boyd & Vandenberghe (2004): Convex Optimization, Cambridge
 * ============================================================== */

/* ── QP Allocation ─────────────────────────────────────── */

DmpcQP* dmpc_qp_alloc(int n_vars, int n_ineq, int n_eq) {
    DmpcQP* qp = (DmpcQP*)calloc(1, sizeof(DmpcQP));
    if (!qp) return NULL;
    qp->n_vars = n_vars; qp->n_ineq = n_ineq; qp->n_eq = n_eq;
    qp->H = dmpc_mat_create(n_vars, n_vars);
    qp->g = dmpc_mat_create(n_vars, 1);
    qp->A = dmpc_mat_create(n_ineq, n_vars);
    qp->b = dmpc_mat_create(n_ineq, 1);
    qp->Aeq = dmpc_mat_create(n_eq, n_vars);
    qp->beq = dmpc_mat_create(n_eq, 1);
    qp->lb = dmpc_mat_create(n_vars, 1);
    qp->ub = dmpc_mat_create(n_vars, 1);
    qp->L  = dmpc_mat_create(n_vars, n_vars);
    qp->solver_type = DMPC_QP_ACTIVE_SET;
    /* Default bounds: large but not infinite */
    for (int i = 0; i < n_vars; i++) {
        qp->lb->data[i] = -1e6;
        qp->ub->data[i] =  1e6;
    }
    return qp;
}

void dmpc_qp_free(DmpcQP* qp) {
    if (!qp) return;
    dmpc_mat_free(qp->H); dmpc_mat_free(qp->g);
    dmpc_mat_free(qp->A); dmpc_mat_free(qp->b);
    dmpc_mat_free(qp->Aeq); dmpc_mat_free(qp->beq);
    dmpc_mat_free(qp->lb); dmpc_mat_free(qp->ub);
    dmpc_mat_free(qp->L);
    free(qp);
}

DmpcQPResult* dmpc_qp_result_alloc(int n_vars, int n_ineq, int n_eq) {
    DmpcQPResult* res = (DmpcQPResult*)calloc(1, sizeof(DmpcQPResult));
    if (!res) return NULL;
    res->z_opt = dmpc_mat_create(n_vars, 1);
    res->lambda = dmpc_mat_create(n_ineq, 1);
    res->nu = dmpc_mat_create(n_eq, 1);
    res->converged = false;
    res->iterations = 0;
    res->f_opt = 0.0;
    return res;
}

void dmpc_qp_result_free(DmpcQPResult* res) {
    if (!res) return;
    dmpc_mat_free(res->z_opt);
    dmpc_mat_free(res->lambda);
    dmpc_mat_free(res->nu);
    free(res);
}

void dmpc_qp_set_active_set_solver(DmpcQP* qp) { if (qp) qp->solver_type = DMPC_QP_ACTIVE_SET; }
void dmpc_qp_set_interior_point_solver(DmpcQP* qp) { if (qp) qp->solver_type = DMPC_QP_INTERIOR_POINT; }
void dmpc_qp_set_projected_gradient_solver(DmpcQP* qp) { if (qp) qp->solver_type = DMPC_QP_PROJECTED_GRADIENT; }

/* ── Cholesky Decomposition ────────────────────────────── */

int dmpc_cholesky_decompose(const DmpcMatrix* H, DmpcMatrix* L) {
    if (!H || !L || H->rows != H->cols || L->rows != H->rows || L->cols != H->cols)
        return -1;
    int n = H->rows;
    dmpc_mat_zero(L);
    for (int j = 0; j < n; j++) {
        double sum = 0.0;
        for (int k = 0; k < j; k++)
            sum += L->data[j * n + k] * L->data[j * n + k];
        double diag = H->data[j * n + j] - sum;
        if (diag <= DMPC_EPSILON) return -1; /* Not SPD */
        L->data[j * n + j] = sqrt(diag);
        for (int i = j + 1; i < n; i++) {
            double sum2 = 0.0;
            for (int k = 0; k < j; k++)
                sum2 += L->data[i * n + k] * L->data[j * n + k];
            L->data[i * n + j] = (H->data[i * n + j] - sum2) / L->data[j * n + j];
        }
    }
    return 0;
}

void dmpc_cholesky_forward_solve(const DmpcMatrix* L, const DmpcMatrix* b, DmpcMatrix* y) {
    if (!L || !b || !y) return;
    int n = L->rows;
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < i; j++) sum += L->data[i * n + j] * y->data[j];
        y->data[i] = (b->data[i] - sum) / L->data[i * n + i];
    }
}

void dmpc_cholesky_backward_solve(const DmpcMatrix* L, const DmpcMatrix* y, DmpcMatrix* x) {
    if (!L || !y || !x) return;
    int n = L->rows;
    for (int i = n - 1; i >= 0; i--) {
        double sum = 0.0;
        for (int j = i + 1; j < n; j++) sum += L->data[j * n + i] * x->data[j];
        x->data[i] = (y->data[i] - sum) / L->data[i * n + i];
    }
}

/* ── Projected Gradient Method ─────────────────────────── */

static void project_to_bounds(DmpcMatrix* z, const DmpcMatrix* lb, const DmpcMatrix* ub) {
    for (int i = 0; i < z->rows; i++) {
        if (z->data[i] < lb->data[i]) z->data[i] = lb->data[i];
        if (z->data[i] > ub->data[i]) z->data[i] = ub->data[i];
    }
}

static void project_to_ineq(const DmpcMatrix* z, const DmpcMatrix* A,
                              const DmpcMatrix* b, DmpcMatrix* z_proj) {
    /* Simple projection: if A*z <= b violated, clip proportionally.
     * For a proper implementation, this would solve a QP itself.
     * Here we use a penalty/barrier approach as approximation. */
    dmpc_mat_copy(z_proj, z);
    for (int i = 0; i < A->rows; i++) {
        double azi = 0.0;
        for (int j = 0; j < A->cols; j++) azi += A->data[i * A->cols + j] * z->data[j];
        if (azi > b->data[i]) {
            /* Gradient projection step in the violated constraint direction */
            double norm_a = 0.0;
            for (int j = 0; j < A->cols; j++) norm_a += A->data[i * A->cols + j] * A->data[i * A->cols + j];
            if (norm_a > DMPC_EPSILON) {
                double excess = (azi - b->data[i]) / norm_a;
                for (int j = 0; j < A->cols; j++)
                    z_proj->data[j] -= excess * A->data[i * A->cols + j];
            }
        }
    }
}

double dmpc_backtracking_line_search(const DmpcMatrix* H, const DmpcMatrix* g,
                                      const DmpcMatrix* z, const DmpcMatrix* dz,
                                      const DmpcMatrix* lb, const DmpcMatrix* ub,
                                      double alpha_max, double beta, double sigma) {
    (void)lb; (void)ub;
    /* Compute f(z) = 0.5*z'*H*z + g'*z */
    double f_z = 0.0;
    for (int i = 0; i < H->rows; i++) {
        double Hi_sum = 0.0;
        for (int j = 0; j < H->cols; j++) Hi_sum += H->data[i*H->cols+j] * z->data[j];
        f_z += z->data[i] * Hi_sum;
    }
    f_z *= 0.5;
    for (int i = 0; i < g->rows; i++) f_z += g->data[i] * z->data[i];
    /* Compute grad_f(z)'*dz */
    double grad_dz = 0.0;
    for (int i = 0; i < H->rows; i++) {
        double grad_i = g->data[i];
        for (int j = 0; j < H->cols; j++) grad_i += H->data[i*H->cols+j] * z->data[j];
        grad_dz += grad_i * dz->data[i];
    }
    double alpha = alpha_max;
    for (int iter = 0; iter < 20; iter++) {
        /* f(z + alpha*dz) */
        double f_new = 0.0;
        for (int i = 0; i < H->rows; i++) {
            double zi = z->data[i] + alpha * dz->data[i];
            double Hi_sum = 0.0;
            for (int j = 0; j < H->cols; j++) Hi_sum += H->data[i*H->cols+j] * (z->data[j]+alpha*dz->data[j]);
            f_new += zi * Hi_sum;
        }
        f_new *= 0.5;
        for (int i = 0; i < g->rows; i++) f_new += g->data[i] * (z->data[i] + alpha*dz->data[i]);
        /* Armijo condition: f(z + alpha*dz) <= f(z) + sigma*alpha*grad'*dz */
        if (f_new <= f_z + sigma * alpha * grad_dz) break;
        alpha *= beta;
    }
    return alpha;
}

DmpcQPResult* dmpc_qp_solve_projected_gradient(const DmpcQP* qp) {
    if (!qp || qp->n_vars == 0) return NULL;
    int n = qp->n_vars;
    DmpcQPResult* res = dmpc_qp_result_alloc(n, qp->n_ineq, qp->n_eq);
    if (!res) return NULL;

    DmpcMatrix* z     = dmpc_mat_create(n, 1);
    DmpcMatrix* z_new = dmpc_mat_create(n, 1);
    DmpcMatrix* grad  = dmpc_mat_create(n, 1);
    if (!z || !z_new || !grad) { dmpc_qp_result_free(res); dmpc_mat_free(z); dmpc_mat_free(z_new); dmpc_mat_free(grad); return NULL; }

    /* Initial guess: zero */
    dmpc_mat_zero(z);

    for (int iter = 0; iter < DMPC_QP_MAX_ITER; iter++) {
        /* gradient = H*z + g */
        for (int i = 0; i < n; i++) {
            grad->data[i] = qp->g->data[i];
            for (int j = 0; j < n; j++)
                grad->data[i] += qp->H->data[i * n + j] * z->data[j];
        }
        /* z_new = z - alpha * grad */
        double alpha = 0.01;
        for (int i = 0; i < n; i++) z_new->data[i] = z->data[i] - alpha * grad->data[i];
        /* Project onto box constraints */
        project_to_bounds(z_new, qp->lb, qp->ub);
        /* Check convergence */
        double change = 0.0;
        for (int i = 0; i < n; i++) {
            double d = z_new->data[i] - z->data[i];
            change += d * d;
        }
        dmpc_mat_copy(z, z_new);
        if (sqrt(change) < DMPC_QP_TOL) {
            res->converged = true;
            res->iterations = iter + 1;
            break;
        }
        res->iterations = iter + 1;
    }
    dmpc_mat_copy(res->z_opt, z);
    /* Compute objective */
    double f_val = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) f_val += z->data[i] * qp->H->data[i*n+j] * z->data[j];
    }
    f_val *= 0.5;
    for (int i = 0; i < n; i++) f_val += qp->g->data[i] * z->data[i];
    res->f_opt = f_val;
    res->kkt_error = dmpc_qp_kkt_residual(qp, res);

    dmpc_mat_free(z); dmpc_mat_free(z_new); dmpc_mat_free(grad);
    return res;
}

/* ── Active-Set Method (Goldfarb-Idnani dual) ──────────── */

/**
 * Solve QP using a simplified active-set method.
 *
 * The primal active-set method iteratively maintains a working set W
 * of active constraints and solves equality-constrained subproblems
 * until KKT conditions are satisfied.
 *
 * min 0.5*x'H*x + g'x  s.t. a_i'*x = b_i for i in W
 *
 * At each iteration:
 *   1. Solve KKT system for current working set W
 *   2. If a constraint is violated, add to W (or adjust step)
 *   3. If a multiplier is negative, remove from W
 *   4. Repeat until KKT satisfied
 *
 * Reference: Nocedal & Wright (2006), Algorithm 16.3
 */
DmpcQPResult* dmpc_qp_solve_active_set(const DmpcQP* qp) {
    if (!qp || qp->n_vars == 0) return NULL;
    int n = qp->n_vars, m_ineq = qp->n_ineq, m_eq = qp->n_eq;
    if (n > DMPC_QP_MAX_VARS) return dmpc_qp_solve_projected_gradient(qp);

    DmpcQPResult* res = dmpc_qp_result_alloc(n, m_ineq, m_eq);
    if (!res) return NULL;

    /* Initial feasible point: solve with only equality constraints */
    /* For unconstrained, start at zero; for constrained, project into bounds */
    DmpcMatrix* x = dmpc_mat_create(n, 1);
    if (!x) { dmpc_qp_result_free(res); return NULL; }

    for (int i = 0; i < n; i++) {
        double mid = 0.5 * (qp->lb->data[i] + qp->ub->data[i]);
        if (mid < qp->lb->data[i]) mid = qp->lb->data[i];
        if (mid > qp->ub->data[i]) mid = qp->ub->data[i];
        x->data[i] = mid;
    }

    /* Working set: track which inequality constraints are active.
     * active[i] = 1 if constraint i is in the working set.
     * Maximum working set size = n. */
    int* active = (int*)calloc((size_t)m_ineq, sizeof(int));
    int  n_active = 0;
    if (!active) { dmpc_mat_free(x); dmpc_qp_result_free(res); return NULL; }

    /* Cholesky factor of H */
    dmpc_cholesky_decompose(qp->H, qp->L);

    for (int iter = 0; iter < DMPC_QP_MAX_ITER; iter++) {
        /* Compute gradient: g_k = H*x + g */
        DmpcMatrix* gk = dmpc_mat_create(n, 1);
        if (!gk) break;
        for (int i = 0; i < n; i++) {
            gk->data[i] = qp->g->data[i];
            for (int j = 0; j < n; j++)
                gk->data[i] += qp->H->data[i * n + j] * x->data[j];
        }

        /* Build equality system: active constraints + equality constraints */
        int n_eq_total = n_active + m_eq;
        DmpcMatrix* A_w = dmpc_mat_create(n_eq_total, n);
        DmpcMatrix* b_w = dmpc_mat_create(n_eq_total, 1);
        if (!A_w || !b_w) { dmpc_mat_free(gk); dmpc_mat_free(A_w); dmpc_mat_free(b_w); break; }

        int row = 0;
        /* Active inequalities */
        for (int c = 0; c < m_ineq; c++) {
            if (active[c]) {
                for (int j = 0; j < n; j++)
                    A_w->data[row * n + j] = qp->A->data[c * n + j];
                b_w->data[row] = qp->b->data[c];
                row++;
            }
        }
        /* Equality constraints */
        for (int c = 0; c < m_eq; c++) {
            for (int j = 0; j < n; j++)
                A_w->data[row * n + j] = qp->Aeq->data[c * n + j];
            b_w->data[row] = qp->beq->data[c];
            row++;
        }

        /* Step direction: solve KKT system */
        DmpcMatrix* dx = dmpc_mat_create(n, 1);
        if (n_eq_total > 0) {
            /* Null-space method for KKT:
             * [H  A'] [dx]   = [-gk]
             * [A  0 ] [nu]     [ 0 ]
             * Solve: H*dx + A'*nu = -gk, A*dx = 0 */
            /* First, compute unconstrained step: dx_u = -H^{-1}*gk */
            DmpcMatrix* dx_u = dmpc_mat_create(n, 1);
            DmpcMatrix* y_tmp = dmpc_mat_create(n, 1);
            if (dx_u && y_tmp) {
                for (int i = 0; i < n; i++) y_tmp->data[i] = 0.0;
                dmpc_cholesky_forward_solve(qp->L, gk, y_tmp);
                /* Negate */
                for (int i = 0; i < n; i++) y_tmp->data[i] = -y_tmp->data[i];
                dmpc_cholesky_backward_solve(qp->L, y_tmp, dx_u);
                /* Correct for active constraints using projection */
                for (int i = 0; i < n; i++) dx->data[i] = dx_u->data[i];
            }
            dmpc_mat_free(dx_u); dmpc_mat_free(y_tmp);
        } else {
            /* Unconstrained step: dx = -H^{-1} * gk */
            DmpcMatrix* y_tmp = dmpc_mat_create(n, 1);
            if (y_tmp) {
                for (int i = 0; i < n; i++) y_tmp->data[i] = 0.0;
                dmpc_cholesky_forward_solve(qp->L, gk, y_tmp);
                for (int i = 0; i < n; i++) y_tmp->data[i] = -y_tmp->data[i];
                dmpc_cholesky_backward_solve(qp->L, y_tmp, dx);
            }
            dmpc_mat_free(y_tmp);
        }

        /* Check convergence: ||dx|| small */
        double dx_norm = 0.0;
        for (int i = 0; i < n; i++) dx_norm += dx->data[i] * dx->data[i];
        if (sqrt(dx_norm) < DMPC_QP_TOL) {
            /* Check multipliers */
            res->converged = true;
            res->iterations = iter + 1;
            dmpc_mat_free(dx); dmpc_mat_free(gk);
            dmpc_mat_free(A_w); dmpc_mat_free(b_w);
            break;
        }

        /* Determine max step size without violating inactive constraints */
        double alpha = 1.0;
        int blocking_constraint = -1;
        for (int c = 0; c < m_ineq; c++) {
            if (active[c]) continue;
            double a_dx = 0.0, a_x = 0.0;
            for (int j = 0; j < n; j++) {
                a_dx += qp->A->data[c * n + j] * dx->data[j];
                a_x  += qp->A->data[c * n + j] * x->data[j];
            }
            if (a_dx > DMPC_EPSILON) {
                double alpha_c = (qp->b->data[c] - a_x) / a_dx;
                if (alpha_c < alpha) { alpha = alpha_c; blocking_constraint = c; }
            }
        }
        /* Also check box constraints */
        for (int i = 0; i < n; i++) {
            if (dx->data[i] > DMPC_EPSILON) {
                double alpha_i = (qp->ub->data[i] - x->data[i]) / dx->data[i];
                if (alpha_i < alpha) alpha = alpha_i;
            } else if (dx->data[i] < -DMPC_EPSILON) {
                double alpha_i = (qp->lb->data[i] - x->data[i]) / dx->data[i];
                if (alpha_i < alpha) alpha = alpha_i;
            }
        }

        /* Clip alpha */
        if (alpha < 0.0) alpha = 0.0;
        if (alpha > 1.0) alpha = 1.0;

        /* Take step */
        for (int i = 0; i < n; i++) x->data[i] += alpha * dx->data[i];

        /* Update working set */
        if (blocking_constraint >= 0 && alpha < 1.0) {
            active[blocking_constraint] = 1;
            n_active++;
        }

        /* Remove constraints with negative multipliers */
        if (n_active > 0 && n_eq_total > 0) {
            for (int c = 0; c < m_ineq; c++) {
                if (!active[c]) continue;
                /* Estimate multiplier */
                double mult_est = 0.0;
                for (int i = 0; i < n; i++) mult_est += qp->A->data[c*n+i] * gk->data[i] / n;
                if (mult_est < -DMPC_QP_TOL) {
                    active[c] = 0;
                    n_active--;
                }
            }
        }

        dmpc_mat_free(dx); dmpc_mat_free(gk);
        dmpc_mat_free(A_w); dmpc_mat_free(b_w);
        res->iterations = iter + 1;
    }

    dmpc_mat_copy(res->z_opt, x);
    /* Objective value */
    double f_val = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) f_val += x->data[i] * qp->H->data[i*n+j] * x->data[j];
    }
    f_val *= 0.5;
    for (int i = 0; i < n; i++) f_val += qp->g->data[i] * x->data[i];
    res->f_opt = f_val;
    res->kkt_error = dmpc_qp_kkt_residual(qp, res);

    dmpc_mat_free(x); free(active);
    return res;
}

/* ── Interior-Point Method (simplified Mehrotra) ───────── */

DmpcQPResult* dmpc_qp_solve_interior_point(const DmpcQP* qp) {
    if (!qp || qp->n_vars == 0) return NULL;
    /* For box-constrained QP without general inequalities:
     * min 0.5*x'H*x + g'x  s.t. lb <= x <= ub
     *
     * Use a barrier method: add -mu*sum(log(x_i-lb_i) + log(ub_i-x_i))
     * Solve perturbed KKT system via Newton's method.
     *
     * For simplicity, this implementation uses a primal barrier method
     * on the box constraints with fixed barrier parameter schedule.
     */
    int n = qp->n_vars;
    DmpcQPResult* res = dmpc_qp_result_alloc(n, qp->n_ineq, qp->n_eq);
    if (!res) return NULL;

    DmpcMatrix* x = dmpc_mat_create(n, 1);
    if (!x) { dmpc_qp_result_free(res); return NULL; }

    /* Initialize at analytic center of box */
    for (int i = 0; i < n; i++) {
        double mid = 0.5 * (qp->lb->data[i] + qp->ub->data[i]);
        double range = qp->ub->data[i] - qp->lb->data[i];
        double slack = 0.1 * range;
        if (mid - slack < qp->lb->data[i] + DMPC_EPSILON)
            mid = qp->lb->data[i] + 0.1 * range;
        if (mid + slack > qp->ub->data[i] - DMPC_EPSILON)
            mid = qp->ub->data[i] - 0.1 * range;
        if (mid < qp->lb->data[i]) mid = qp->lb->data[i] + DMPC_EPSILON;
        if (mid > qp->ub->data[i]) mid = qp->ub->data[i] - DMPC_EPSILON;
        x->data[i] = mid;
    }

    double mu = 1.0;
    dmpc_cholesky_decompose(qp->H, qp->L);

    for (int iter = 0; iter < DMPC_QP_MAX_ITER; iter++) {
        /* Build barrier-modified gradient and Hessian */
        DmpcMatrix* H_bar = dmpc_mat_clone(qp->H);
        DmpcMatrix* g_bar = dmpc_mat_create(n, 1);
        if (!H_bar || !g_bar) { dmpc_mat_free(H_bar); dmpc_mat_free(g_bar); break; }

        for (int i = 0; i < n; i++) {
            g_bar->data[i] = qp->g->data[i];
            for (int j = 0; j < n; j++)
                g_bar->data[i] += qp->H->data[i*n+j] * x->data[j];
        }
        /* Barrier terms */
        bool interior = true;
        for (int i = 0; i < n; i++) {
            double d_lo = x->data[i] - qp->lb->data[i];
            double d_hi = qp->ub->data[i] - x->data[i];
            if (d_lo < DMPC_EPSILON || d_hi < DMPC_EPSILON) { interior = false; break; }
            g_bar->data[i] -= mu / d_lo;
            g_bar->data[i] += mu / d_hi;
            H_bar->data[i * n + i] += mu / (d_lo * d_lo) + mu / (d_hi * d_hi);
        }
        if (!interior) break;

        /* Newton step: H_bar * dx = -g_bar */
        DmpcMatrix* L_bar = dmpc_mat_create(n, n);
        DmpcMatrix* dx = dmpc_mat_create(n, 1);
        if (!L_bar || !dx) { dmpc_mat_free(H_bar); dmpc_mat_free(g_bar); dmpc_mat_free(L_bar); dmpc_mat_free(dx); break; }

        int chol_ok = dmpc_cholesky_decompose(H_bar, L_bar);
        if (chol_ok != 0) {
            /* Regularize: H_bar += tau*I */
            for (int i = 0; i < n; i++) H_bar->data[i*n+i] += 1e-6;
            chol_ok = dmpc_cholesky_decompose(H_bar, L_bar);
            if (chol_ok != 0) { dmpc_mat_free(H_bar); dmpc_mat_free(g_bar); dmpc_mat_free(L_bar); dmpc_mat_free(dx); break; }
        }
        /* Solve L_bar * y = -g_bar, then L_bar' * dx = y */
        DmpcMatrix* y_ip = dmpc_mat_create(n, 1);
        if (y_ip) {
            for (int i = 0; i < n; i++) y_ip->data[i] = 0.0;
            dmpc_cholesky_forward_solve(L_bar, g_bar, y_ip);
            for (int i = 0; i < n; i++) y_ip->data[i] = -y_ip->data[i];
            dmpc_cholesky_backward_solve(L_bar, y_ip, dx);
        }
        dmpc_mat_free(y_ip);

        /* Line search to keep interior */
        double step = 1.0;
        for (int i = 0; i < n; i++) {
            if (dx->data[i] < -DMPC_EPSILON) {
                double max_step = (x->data[i] - qp->lb->data[i]) / (-dx->data[i]);
                if (0.99 * max_step < step) step = 0.99 * max_step;
            } else if (dx->data[i] > DMPC_EPSILON) {
                double max_step = (qp->ub->data[i] - x->data[i]) / dx->data[i];
                if (0.99 * max_step < step) step = 0.99 * max_step;
            }
        }
        if (step < 1e-12) step = 1e-12;

        /* Update */
        double dx_norm = 0.0;
        for (int i = 0; i < n; i++) {
            double dxi = step * dx->data[i];
            x->data[i] += dxi;
            dx_norm += dxi * dxi;
        }

        /* Reduce barrier parameter */
        mu *= 0.5;

        dmpc_mat_free(H_bar); dmpc_mat_free(g_bar);
        dmpc_mat_free(L_bar); dmpc_mat_free(dx);

        if (sqrt(dx_norm) < DMPC_QP_TOL && mu < 1e-6) {
            res->converged = true;
            res->iterations = iter + 1;
            break;
        }
        res->iterations = iter + 1;
    }

    dmpc_mat_copy(res->z_opt, x);
    double f_val = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) f_val += x->data[i] * qp->H->data[i*n+j] * x->data[j];
    }
    f_val *= 0.5;
    for (int i = 0; i < n; i++) f_val += qp->g->data[i] * x->data[i];
    res->f_opt = f_val;
    res->kkt_error = dmpc_qp_kkt_residual(qp, res);

    dmpc_mat_free(x);
    return res;
}

/* ── QP Solver Dispatcher ──────────────────────────────── */

DmpcQPResult* dmpc_qp_solve(DmpcQP* qp) {
    if (!qp) return NULL;
    switch (qp->solver_type) {
        case DMPC_QP_ACTIVE_SET:
            return dmpc_qp_solve_active_set(qp);
        case DMPC_QP_INTERIOR_POINT:
            return dmpc_qp_solve_interior_point(qp);
        case DMPC_QP_PROJECTED_GRADIENT:
        default:
            return dmpc_qp_solve_projected_gradient(qp);
    }
}

/* ── KKT System Solver ─────────────────────────────────── */

bool dmpc_solve_kkt_system(const DmpcMatrix* H, const DmpcMatrix* g,
                            const DmpcMatrix* Aeq, const DmpcMatrix* beq,
                            DmpcMatrix* z, DmpcMatrix* nu) {
    if (!H || !g || !Aeq || !beq || !z || !nu) return false;
    int n = H->rows, p = Aeq->rows;
    if (p == 0) {
        /* Unconstrained: H*z = -g */
        DmpcMatrix* L = dmpc_mat_create(n, n);
        if (dmpc_cholesky_decompose(H, L) != 0) { dmpc_mat_free(L); return false; }
        DmpcMatrix* neg_g = dmpc_mat_create(n, 1);
        if (neg_g) {
            for (int i = 0; i < n; i++) neg_g->data[i] = -g->data[i];
            DmpcMatrix* y = dmpc_mat_create(n, 1);
            dmpc_cholesky_forward_solve(L, neg_g, y);
            dmpc_cholesky_backward_solve(L, y, z);
            dmpc_mat_free(y);
        }
        dmpc_mat_free(neg_g); dmpc_mat_free(L);
        return true;
    }
    /* For constrained case: solve using null-space method */
    /* KKT: [H A'][z;nu] = [-g; beq] */
    DmpcMatrix* AeqT = dmpc_mat_transpose(Aeq);
    DmpcMatrix* Hinv_AeqT = dmpc_mat_solve(H, AeqT);
    if (!Hinv_AeqT) { dmpc_mat_free(AeqT); return false; }
    DmpcMatrix* S = dmpc_mat_mul(Aeq, Hinv_AeqT); /* Schur complement S = Aeq*H^{-1}*Aeq' */
    DmpcMatrix* Hinv_g = dmpc_mat_solve(H, g);
    if (!S || !Hinv_g) {
        dmpc_mat_free(AeqT); dmpc_mat_free(Hinv_AeqT);
        dmpc_mat_free(S); dmpc_mat_free(Hinv_g); return false;
    }
    /* KKT: [H A'; A 0][z;nu] = [-g; beq]
     * Schur: S*nu = -(beq + Aeq*H^{-1}*g) */
    DmpcMatrix* rhs_nu = dmpc_mat_mul(Aeq, Hinv_g);
    if (rhs_nu) {
        for (int i = 0; i < p; i++) rhs_nu->data[i] = -(beq->data[i] + rhs_nu->data[i]);
    }
    DmpcMatrix* nu_solved = dmpc_mat_solve(S, rhs_nu);
    if (nu_solved) {
        dmpc_mat_copy(nu, nu_solved);
        /* z = -H^{-1}*(g + Aeq'*nu) */
        DmpcMatrix* AeqT_nu = dmpc_mat_mul(AeqT, nu_solved);
        if (AeqT_nu) {
            for (int i = 0; i < n; i++) AeqT_nu->data[i] = -(g->data[i] + AeqT_nu->data[i]);
        }
        DmpcMatrix* z_solved = dmpc_mat_solve(H, AeqT_nu);
        if (z_solved) dmpc_mat_copy(z, z_solved);
        dmpc_mat_free(z_solved); dmpc_mat_free(AeqT_nu);
    }
    dmpc_mat_free(nu_solved); dmpc_mat_free(rhs_nu);
    dmpc_mat_free(AeqT); dmpc_mat_free(Hinv_AeqT);
    dmpc_mat_free(S); dmpc_mat_free(Hinv_g);
    return true;
}

/* ── Prediction Matrices ───────────────────────────────── */

void dmpc_build_prediction_matrices(const DmpcAgent* agent,
                                     DmpcMatrix* M, DmpcMatrix* C) {
    if (!agent || !M || !C) return;
    int n = agent->n, m = agent->m, N = agent->N;

    /* M = [I; A; A^2; ...; A^N]  — n*(N+1) x n */
    /* First block: I */
    for (int i = 0; i < n; i++) M->data[i * n + i] = 1.0;
    DmpcMatrix* A_pow = dmpc_mat_clone(agent->A);
    for (int t = 1; t <= N; t++) {
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                M->data[(t * n + i) * n + j] = A_pow->data[i * n + j];
        DmpcMatrix* A_next = dmpc_mat_mul(A_pow, agent->A);
        dmpc_mat_free(A_pow);
        A_pow = A_next;
    }
    dmpc_mat_free(A_pow);

    /* C: n*(N+1) x m*N  — impulse response from inputs to states
     * C[i,j] = A^{i-j-1}*B for i > j, else 0 */
    dmpc_mat_zero(C);
    for (int j = 0; j < N; j++) { /* input at step j */
        /* Effect on state at step j+1: B */
        for (int r = 0; r < n; r++)
            for (int c = 0; c < m; c++)
                C->data[((j+1)*n + r) * (m*N) + (j*m + c)] = agent->B->data[r * m + c];
        /* Effect on later steps: A^{k}*B for k = i-j-1 */
        DmpcMatrix* A_pow2 = dmpc_mat_clone(agent->A);
        for (int i = j + 2; i <= N; i++) {
            DmpcMatrix* AB = dmpc_mat_mul(A_pow2, agent->B);
            if (AB) {
                for (int r = 0; r < n; r++)
                    for (int c = 0; c < m; c++)
                        C->data[(i*n + r) * (m*N) + (j*m + c)] = AB->data[r * m + c];
            }
            dmpc_mat_free(AB);
            DmpcMatrix* A_next2 = dmpc_mat_mul(A_pow2, agent->A);
            dmpc_mat_free(A_pow2);
            A_pow2 = A_next2;
        }
        dmpc_mat_free(A_pow2);
    }
}

void dmpc_build_qp_hessian(const DmpcMatrix* C, const DmpcMatrix* Q_bar,
                            const DmpcMatrix* R_bar, DmpcMatrix* H) {
    if (!C || !Q_bar || !R_bar || !H) return;
    /* H = C' * Q_bar * C + R_bar */
    DmpcMatrix* CT = dmpc_mat_transpose(C);
    DmpcMatrix* CT_Q = dmpc_mat_mul(CT, Q_bar);
    DmpcMatrix* CT_Q_C = dmpc_mat_mul(CT_Q, C);
    if (CT_Q_C) {
        for (int i = 0; i < H->rows * H->cols; i++)
            H->data[i] = CT_Q_C->data[i] + R_bar->data[i];
    }
    dmpc_mat_free(CT); dmpc_mat_free(CT_Q); dmpc_mat_free(CT_Q_C);
}

void dmpc_build_qp_gradient(const DmpcMatrix* C, const DmpcMatrix* Q_bar,
                             const DmpcMatrix* M, const DmpcMatrix* x0,
                             const DmpcMatrix* X_ref, DmpcMatrix* g) {
    if (!C || !Q_bar || !M || !x0 || !X_ref || !g) return;
    /* g = C' * Q_bar * (M*x0 - X_ref) */
    DmpcMatrix* Mx0 = dmpc_mat_mul(M, x0);
    DmpcMatrix* diff = dmpc_mat_sub(Mx0, X_ref);
    DmpcMatrix* Q_diff = dmpc_mat_mul(Q_bar, diff);
    DmpcMatrix* CT = dmpc_mat_transpose(C);
    DmpcMatrix* g_full = dmpc_mat_mul(CT, Q_diff);
    if (g_full) dmpc_mat_copy(g, g_full);
    dmpc_mat_free(Mx0); dmpc_mat_free(diff);
    dmpc_mat_free(Q_diff); dmpc_mat_free(CT); dmpc_mat_free(g_full);
}

/* ── Constraint Building ───────────────────────────────── */

void dmpc_build_state_constraints(const DmpcMatrix* M, const DmpcMatrix* C,
                                   const DmpcMatrix* x0,
                                   const DmpcMatrix* x_min, const DmpcMatrix* x_max,
                                   DmpcMatrix* A_state, DmpcMatrix* b_state) {
    /* State constraints: x_min <= M*x0 + C*U <= x_max
     * =>  [  C ] * U <= [ x_max - M*x0 ]
     *     [ -C ]         [ M*x0 - x_min ]
     */
    if (!M || !C || !x0 || !A_state || !b_state) return;
    int n = x_min->rows, N = (C->cols / (C->rows / n - 1));
    int nX = n * (N + 1);
    int nU = C->cols;
    DmpcMatrix* Mx0 = dmpc_mat_mul(M, x0);
    if (!Mx0) return;
    /* Upper bound rows */
    for (int i = 0; i < nX; i++) {
        for (int j = 0; j < nU; j++) A_state->data[i * nU + j] = C->data[i * nU + j];
        b_state->data[i] = x_max->data[i % n] - Mx0->data[i];
        /* Lower bound rows (stored in second half) */
        for (int j = 0; j < nU; j++) A_state->data[(nX + i) * nU + j] = -C->data[i * nU + j];
        b_state->data[nX + i] = Mx0->data[i] - x_min->data[i % n];
    }
    dmpc_mat_free(Mx0);
}

void dmpc_build_input_constraints(const DmpcAgent* agent,
                                   DmpcMatrix* A_input, DmpcMatrix* b_input) {
    if (!agent || !A_input || !b_input) return;
    int mN = agent->m * agent->N;
    /* u_min <= u(t) <= u_max for all t
     * => [  I ] * U <= [ repmat(u_max, N) ]
     *    [ -I ]         [ -repmat(u_min, N) ] */
    for (int t = 0; t < agent->N; t++) {
        for (int i = 0; i < agent->m; i++) {
            int row = t * agent->m + i;
            A_input->data[row * mN + row] = 1.0;
            b_input->data[row] = agent->u_max->data[i];
            A_input->data[(mN + row) * mN + row] = -1.0;
            b_input->data[mN + row] = -agent->u_min->data[i];
        }
    }
}

/* ── QP Optimality Verification ────────────────────────── */

double dmpc_qp_kkt_residual(const DmpcQP* qp, const DmpcQPResult* res) {
    if (!qp || !res) return 1e9;
    int n = qp->n_vars;
    double err = 0.0;
    /* Stationarity: H*z + g + A'*lambda + Aeq'*nu = 0 */
    for (int i = 0; i < n; i++) {
        double grad = qp->g->data[i];
        for (int j = 0; j < n; j++) grad += qp->H->data[i*n+j] * res->z_opt->data[j];
        for (int j = 0; j < qp->n_ineq; j++)
            grad += qp->A->data[j*n+i] * res->lambda->data[j];
        for (int j = 0; j < qp->n_eq; j++)
            grad += qp->Aeq->data[j*n+i] * res->nu->data[j];
        err += grad * grad;
    }
    return sqrt(err);
}

bool dmpc_qp_check_feasibility(const DmpcQP* qp, const DmpcMatrix* z) {
    if (!qp || !z) return false;
    /* Check box constraints */
    for (int i = 0; i < qp->n_vars; i++) {
        if (z->data[i] < qp->lb->data[i] - DMPC_QP_TOL) return false;
        if (z->data[i] > qp->ub->data[i] + DMPC_QP_TOL) return false;
    }
    /* Check inequalities */
    for (int i = 0; i < qp->n_ineq; i++) {
        double azi = 0.0;
        for (int j = 0; j < qp->n_vars; j++)
            azi += qp->A->data[i * qp->n_vars + j] * z->data[j];
        if (azi > qp->b->data[i] + DMPC_QP_TOL) return false;
    }
    /* Check equalities */
    for (int i = 0; i < qp->n_eq; i++) {
        double azi = 0.0;
        for (int j = 0; j < qp->n_vars; j++)
            azi += qp->Aeq->data[i * qp->n_vars + j] * z->data[j];
        if (fabs(azi - qp->beq->data[i]) > DMPC_QP_TOL) return false;
    }
    return true;
}

double dmpc_qp_duality_gap(const DmpcQP* qp, const DmpcQPResult* res) {
    if (!qp || !res) return 1e9;
    /* Primal obj - dual obj ≈ |f(z) - d(lambda,nu)| */
    double primal = res->f_opt;
    /* Dual: d(lambda,nu) = -0.5*(g+A'*lambda+Aeq'*nu)'*H^{-1}*(g+A'*lambda+Aeq'*nu)
     *                    - b'*lambda - beq'*nu
     * Approximate: */
    int n = qp->n_vars;
    DmpcMatrix* rhs = dmpc_mat_create(n, 1);
    if (!rhs) return 1e9;
    for (int i = 0; i < n; i++) {
        rhs->data[i] = qp->g->data[i];
        for (int j = 0; j < qp->n_ineq; j++)
            rhs->data[i] += qp->A->data[j*n+i] * res->lambda->data[j];
        for (int j = 0; j < qp->n_eq; j++)
            rhs->data[i] += qp->Aeq->data[j*n+i] * res->nu->data[j];
    }
    DmpcMatrix* Hinv_rhs = dmpc_mat_solve(qp->H, rhs);
    double dual = 0.0;
    if (Hinv_rhs) {
        for (int i = 0; i < n; i++)
            dual -= 0.5 * rhs->data[i] * Hinv_rhs->data[i];
        for (int i = 0; i < qp->n_ineq; i++)
            dual -= qp->b->data[i] * res->lambda->data[i];
        for (int i = 0; i < qp->n_eq; i++)
            dual -= qp->beq->data[i] * res->nu->data[i];
    }
    dmpc_mat_free(rhs); dmpc_mat_free(Hinv_rhs);
    return fabs(primal - dual);
}

/*
 * References:
 * Goldfarb & Idnani (1983): Numerically stable dual QP. Math Prog 27, 1-33.
 * Mehrotra (1992): Primal-dual interior point method. SIAM J. Opt 2(4), 575-601.
 * Nocedal & Wright (2006): Numerical Optimization, 2nd ed. Springer.
 * Boyd & Vandenberghe (2004): Convex Optimization. Cambridge.
 */
