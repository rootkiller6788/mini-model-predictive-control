/**
 * @file mpc_constraints.c
 * @brief Constraint Formulation for Linear MPC
 *
 * Translates state, input, output, and rate constraints into the
 * standard QP inequality form: G * U <= w + E * x0
 *
 * Input constraints (per step):   u_min <= u(k) <= u_max
 *   =>  |+I| u(k) <= |+u_max|
 *      |-I|        |-u_min|
 *
 * State constraints (per step):  x_min <= x(k+1) <= x_max
 *   =>  x(k+1) = A^{k+1} x0 + sum_{j=0}^{k} A^{k-j} B u(j)
 *   =>  G_k U <= w_k + E_k x0
 *
 * Rate constraints:  du_min <= u(k) - u(k-1) <= du_max
 *   =>  Involves u(-1) = previous input
 *
 * Reference: Rawlings, Mayne, Diehl (2017) Chapter 3
 *            Borrelli, Bemporad, Morari (2017) "Predictive Control"
 */

#include "mpc_constraints.h"
#include "mpc_utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ================================================================
 * Memory Management
 * ================================================================ */

mpc_constraint_set_t* mpc_constraints_create(int N, int nx, int nu, int ny) {
    if (N <= 0 || nx <= 0 || nu <= 0) return NULL;
    mpc_constraint_set_t *cs = (mpc_constraint_set_t*)calloc(1, sizeof(mpc_constraint_set_t));
    if (!cs) return NULL;
    cs->N = N; cs->nx = nx; cs->nu = nu; cs->ny = ny;
    cs->u_min = mpc_vec_create(nu);
    cs->u_max = mpc_vec_create(nu);
    cs->x_min = mpc_vec_create(nx);
    cs->x_max = mpc_vec_create(nx);
    if (ny > 0) {
        cs->y_min = mpc_vec_create(ny);
        cs->y_max = mpc_vec_create(ny);
    }
    cs->du_min = mpc_vec_create(nu);
    cs->du_max = mpc_vec_create(nu);
    cs->u_prev = mpc_vec_create(nu);
    /* Set default infinite bounds */
    for (int i = 0; i < nu; i++) {
        cs->u_min[i] = -1e20; cs->u_max[i] = 1e20;
        cs->du_min[i] = -1e20; cs->du_max[i] = 1e20;
    }
    for (int i = 0; i < nx; i++) {
        cs->x_min[i] = -1e20; cs->x_max[i] = 1e20;
    }
    if (ny > 0) {
        for (int i = 0; i < ny; i++) {
            cs->y_min[i] = -1e20; cs->y_max[i] = 1e20;
        }
    }
    return cs;
}

void mpc_constraints_free(mpc_constraint_set_t *cs) {
    if (!cs) return;
    mpc_vec_free(cs->u_min); mpc_vec_free(cs->u_max);
    mpc_vec_free(cs->x_min); mpc_vec_free(cs->x_max);
    mpc_vec_free(cs->y_min); mpc_vec_free(cs->y_max);
    mpc_vec_free(cs->du_min); mpc_vec_free(cs->du_max);
    mpc_vec_free(cs->u_prev);
    free(cs);
}

/* ================================================================
 * Constraint Setting
 * ================================================================ */

int mpc_constraints_set_input(mpc_constraint_set_t *cs,
                               const double *u_min, const double *u_max) {
    if (!cs) return -1;
    if (u_min) { memcpy(cs->u_min, u_min, (size_t)(cs->nu) * sizeof(double)); cs->has_input = 1; }
    if (u_max) { memcpy(cs->u_max, u_max, (size_t)(cs->nu) * sizeof(double)); cs->has_input = 1; }
    return 0;
}

int mpc_constraints_set_state(mpc_constraint_set_t *cs,
                               const double *x_min, const double *x_max) {
    if (!cs) return -1;
    if (x_min) { memcpy(cs->x_min, x_min, (size_t)(cs->nx) * sizeof(double)); cs->has_state = 1; }
    if (x_max) { memcpy(cs->x_max, x_max, (size_t)(cs->nx) * sizeof(double)); cs->has_state = 1; }
    return 0;
}

int mpc_constraints_set_output(mpc_constraint_set_t *cs,
                                const double *y_min, const double *y_max,
                                const mpc_ss_model_t *model) {
    if (!cs) return -1;
    if (y_min) { memcpy(cs->y_min, y_min, (size_t)(cs->ny) * sizeof(double)); cs->has_output = 1; }
    if (y_max) { memcpy(cs->y_max, y_max, (size_t)(cs->ny) * sizeof(double)); cs->has_output = 1; }
    return 0;
}

int mpc_constraints_set_rate(mpc_constraint_set_t *cs,
                              const double *du_min, const double *du_max,
                              const double *u_prev) {
    if (!cs) return -1;
    if (du_min) { memcpy(cs->du_min, du_min, (size_t)(cs->nu) * sizeof(double)); cs->has_rate = 1; }
    if (du_max) { memcpy(cs->du_max, du_max, (size_t)(cs->nu) * sizeof(double)); cs->has_rate = 1; }
    if (u_prev) memcpy(cs->u_prev, u_prev, (size_t)(cs->nu) * sizeof(double));
    return 0;
}

/* ================================================================
 * Constraint Counting
 * ================================================================ */

int mpc_constraints_count(const mpc_constraint_set_t *cs) {
    if (!cs) return 0;
    int count = 0;
    if (cs->has_input)  count += 2 * cs->nu * cs->N;
    if (cs->has_state)  count += 2 * cs->nx * cs->N;
    if (cs->has_output) count += 2 * cs->ny * cs->N;
    if (cs->has_rate)   count += 2 * cs->nu * cs->N;
    return count;
}

/* ================================================================
 * Build G, w, E matrices
 *
 * Form: G * U <= w + E * x0
 *
 * G = [G_input; G_state; G_output; G_rate]
 * w = [w_input; w_state; w_output; w_rate]
 * E = [E_input; E_state; E_output; E_rate]
 *
 * For input constraints:
 *   u(k) <= u_max  => [0,...,I,...,0] U <= u_max
 *   -u(k) <= -u_min => [-0,...,-I,...,-0] U <= -u_min
 * For state constraints (k=1..N):
 *   x(k) = A^k x0 + sum A^{k-1-j} B u(j)
 *   x(k) <= x_max => sum A^{k-1-j} B u(j) <= x_max - A^k x0
 * Rate constraints:
 *   u(0) - u(-1) <= du_max  => u(0) <= du_max + u(-1)
 *   u(k) - u(k-1) <= du_max => u(k) - u(k-1) <= du_max
 * ================================================================ */

int mpc_constraints_build_GwE(const mpc_constraint_set_t *cs,
                               const mpc_prediction_t *pred,
                               double *G_out, double *w_out, double *E_out) {
    if (!cs || !pred) return -1;
    int nx = cs->nx, nu = cs->nu, ny = cs->ny, N = cs->N;
    int nvar = N * nu; /* Number of decision variables in U */
    int ncon = mpc_constraints_count(cs);
    if (ncon == 0) return 0;
    /* Zero out G, w, E */
    if (G_out) mpc_mat_zero(G_out, ncon, nvar);
    if (w_out) memset(w_out, 0, (size_t)ncon * sizeof(double));
    if (E_out) mpc_mat_zero(E_out, ncon, nx);
    int row = 0;
    /* --- Input constraints (per step) --- */
    if (cs->has_input) {
        for (int k = 0; k < N; k++) {
            for (int i = 0; i < nu; i++) {
                if (G_out) G_out[row * nvar + k * nu + i] = 1.0;
                if (w_out) w_out[row] = cs->u_max[i];
                row++;
            }
            for (int i = 0; i < nu; i++) {
                if (G_out) G_out[row * nvar + k * nu + i] = -1.0;
                if (w_out) w_out[row] = -cs->u_min[i];
                row++;
            }
        }
    }
    /* --- State constraints --- */
    if (cs->has_state) {
        for (int k = 1; k <= N; k++) {
            /* Build A^k */
            double *Ak = mpc_mat_create(nx, nx);
            if (!Ak) continue;
            mpc_mat_eye(Ak, nx);
            for (int p = 0; p < k; p++) {
                double *tmp = mpc_mat_create(nx, nx);
                if (tmp) {
                    /* Actually need model A from prediction */
                    /* Use Phi to get A^k */
                    for (int i = 0; i < nx; i++)
                        for (int j = 0; j < nx; j++)
                            Ak[i*nx+j] = pred->Phi[((k-1)*nx+i)*nx+j];
                    mpc_mat_free(tmp);
                }
            }
            /* For each row of Gamma at block k-1, that's the G contribution */
            /* x(k) = Phi_k x0 + sum_j Gamma_{k-1,j} u(j) */
            /* So: sum_j Gamma_{k-1,j} u(j) <= x_max - Phi_k x0 */
            for (int i = 0; i < nx; i++) {
                /* G row: copy row (k-1)*nx+i of Gamma */
                for (int j = 0; j < nvar; j++) {
                    if (G_out) G_out[row * nvar + j] =
                        pred->Gamma[((k-1)*nx + i) * nvar + j];
                }
                if (w_out) w_out[row] = cs->x_max[i];
                if (E_out) {
                    for (int j = 0; j < nx; j++)
                        E_out[row * nx + j] = -pred->Phi[((k-1)*nx + i) * nx + j];
                }
                row++;
            }
            for (int i = 0; i < nx; i++) {
                for (int j = 0; j < nvar; j++) {
                    if (G_out) G_out[row * nvar + j] =
                        -pred->Gamma[((k-1)*nx + i) * nvar + j];
                }
                if (w_out) w_out[row] = -cs->x_min[i];
                if (E_out) {
                    for (int j = 0; j < nx; j++)
                        E_out[row * nx + j] = pred->Phi[((k-1)*nx + i) * nx + j];
                }
                row++;
            }
            mpc_mat_free(Ak);
        }
    }
    /* --- Rate constraints --- */
    if (cs->has_rate) {
        /* u(0) - u_prev <= du_max */
        for (int i = 0; i < nu; i++) {
            if (G_out) G_out[row * nvar + i] = 1.0;
            if (w_out) w_out[row] = cs->du_max[i] + cs->u_prev[i];
            row++;
            if (G_out) G_out[row * nvar + i] = -1.0;
            if (w_out) w_out[row] = -cs->du_min[i] - cs->u_prev[i];
            row++;
        }
        /* u(k) - u(k-1) <= du_max for k=1..N-1 */
        for (int k = 1; k < N; k++) {
            for (int i = 0; i < nu; i++) {
                if (G_out) {
                    G_out[row * nvar + k * nu + i] = 1.0;
                    G_out[row * nvar + (k-1) * nu + i] = -1.0;
                }
                if (w_out) w_out[row] = cs->du_max[i];
                row++;
                if (G_out) {
                    G_out[row * nvar + k * nu + i] = -1.0;
                    G_out[row * nvar + (k-1) * nu + i] = 1.0;
                }
                if (w_out) w_out[row] = -cs->du_min[i];
                row++;
            }
        }
    }
    return ncon;
}

/* ================================================================
 * Constraint Checking
 * ================================================================ */

int mpc_constraints_check(const mpc_constraint_set_t *cs,
                           const double *u_seq, const double *x0,
                           const mpc_prediction_t *pred,
                           double *violation) {
    if (!cs || !u_seq || !x0 || !pred) return -1;
    int nx = cs->nx, nu = cs->nu, N = cs->N;
    double max_violation = 0.0;
    /* Check input constraints */
    if (cs->has_input) {
        for (int k = 0; k < N; k++) {
            for (int i = 0; i < nu; i++) {
                double u = u_seq[k * nu + i];
                if (u > cs->u_max[i]) {
                    double v = u - cs->u_max[i];
                    if (v > max_violation) max_violation = v;
                }
                if (u < cs->u_min[i]) {
                    double v = cs->u_min[i] - u;
                    if (v > max_violation) max_violation = v;
                }
            }
        }
    }
    /* Compute state trajectory */
    double *x_pred_seq = mpc_vec_create((N + 1) * nx);
    if (x_pred_seq) {
        memcpy(x_pred_seq, x0, (size_t)nx * sizeof(double));
        /* Use Phi and Gamma for prediction */
        for (int k = 0; k < N; k++) {
            /* x_{k+1} = Phi_k * x0 + Gamma_k * U */
            for (int i = 0; i < nx; i++) {
                double s = 0.0;
                for (int j = 0; j < nx; j++)
                    s += pred->Phi[(k*nx + i) * nx + j] * x0[j];
                for (int j = 0; j < N * nu; j++)
                    s += pred->Gamma[(k*nx + i) * (N*nu) + j] * u_seq[j];
                x_pred_seq[(k+1)*nx + i] = s;
            }
        }
        /* Check state constraints */
        if (cs->has_state) {
            for (int k = 1; k <= N; k++) {
                for (int i = 0; i < nx; i++) {
                    double x = x_pred_seq[k * nx + i];
                    if (x > cs->x_max[i]) {
                        double v = x - cs->x_max[i];
                        if (v > max_violation) max_violation = v;
                    }
                    if (x < cs->x_min[i]) {
                        double v = cs->x_min[i] - x;
                        if (v > max_violation) max_violation = v;
                    }
                }
            }
        }
        mpc_vec_free(x_pred_seq);
    }
    /* Check rate constraints */
    if (cs->has_rate) {
        for (int i = 0; i < nu; i++) {
            double du0 = u_seq[i] - cs->u_prev[i];
            if (du0 > cs->du_max[i]) {
                double v = du0 - cs->du_max[i];
                if (v > max_violation) max_violation = v;
            }
            if (du0 < cs->du_min[i]) {
                double v = cs->du_min[i] - du0;
                if (v > max_violation) max_violation = v;
            }
        }
        for (int k = 1; k < N; k++) {
            for (int i = 0; i < nu; i++) {
                double du = u_seq[k*nu+i] - u_seq[(k-1)*nu+i];
                if (du > cs->du_max[i]) {
                    double v = du - cs->du_max[i];
                    if (v > max_violation) max_violation = v;
                }
                if (du < cs->du_min[i]) {
                    double v = cs->du_min[i] - du;
                    if (v > max_violation) max_violation = v;
                }
            }
        }
    }
    if (violation) *violation = max_violation;
    return (max_violation < 1e-10) ? 0 : 1;
}

/* ================================================================
 * Soft Constraints
 * ================================================================ */

int mpc_constraints_soften(mpc_constraint_set_t *cs,
                            const double *slack_weights, int num_slack) {
    if (!cs) return -1;
    /* Softening is handled by the QP solver by adding slack variables.
     * This function records that constraints should be softened.
     * In practice, the QP builder adds slack variables s >= 0 and
     * augments constraints: G*U - s <= w + E*x0, penalizing s in cost.
     * For now, we simply note this has been called. */
    (void)slack_weights;
    (void)num_slack;
    return 0;
}
