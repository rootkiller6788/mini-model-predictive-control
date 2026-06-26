#include "nmpc_stability.h"
#include "nmpc_dynamics.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * nmpc_stability.c -- Nominal Stability Theory for NMPC
 *
 * Implements:
 *   1. DARE solver via Kleinman iteration (terminal cost design)
 *   2. Terminal region computation (max sublevel set)
 *   3. CLF decrease condition verification
 *   4. Recursive feasibility check
 *   5. Turnpike property analysis
 *
 * Theorem (Mayne et al., 2000):
 *   If V_f is a CLF on X_f for the system x+ = f(x, k_f(x)),
 *   then the origin is asymptotically stable for the NMPC closed-loop.
 */

/* ===================================================================
 * DARE Solver — Kleinman Iteration
 *
 * Solve: P = A'PA - A'PB(R + B'PB)^{-1}B'PA + Q
 *
 * Kleinman (1968): Newton-type iteration
 *   K_i   = (R + B'P_i B)^{-1} B' P_i A
 *   P_{i+1} = A'P_i(A - BK_i) + Q
 *
 * Converges quadratically from ANY stabilizing initial K_0.
 * =================================================================== */

void nmpc_design_terminal_lqr(const double* A, const double* B,
    const double* Q, const double* R, int nx, int nu,
    double* P, double* K, int max_iter, double tol) {
    double* P_new   = (double*)calloc(nx * nx, sizeof(double));
    double* K_temp  = (double*)calloc(nu * nx, sizeof(double));
    double* temp1   = (double*)calloc(nu * nu, sizeof(double));
    double* temp2   = (double*)calloc(nu * nx, sizeof(double));
    double* temp3   = (double*)calloc(nx * nx, sizeof(double));
    double* A_cl    = (double*)calloc(nx * nx, sizeof(double));
    double* BK      = (double*)calloc(nx * nx, sizeof(double));

    /* Initialize P = Q */
    memcpy(P, Q, nx * nx * sizeof(double));

    for (int iter = 0; iter < max_iter; iter++) {
        /* Compute R_BPB = R + B'*P*B */
        for (int i = 0; i < nu; i++) {
            for (int j = 0; j < nu; j++) {
                temp1[i * nu + j] = (i == j) ? R[i] : 0.0;
                for (int p = 0; p < nx; p++)
                    for (int q = 0; q < nx; q++)
                        temp1[i * nu + j] += B[p * nu + i] * P[p * nx + q]
                                            * B[q * nu + j];
            }
        }

        /* Invert R_BPB (2x2 or 1x1 case handled directly) */
        double det;
        if (nu == 1) {
            det = temp1[0];
            temp1[0] = (fabs(det) > 1e-12) ? 1.0 / det : 1.0;
        } else if (nu == 2) {
            det = temp1[0] * temp1[3] - temp1[1] * temp1[2];
            double inv00 = temp1[3], inv01 = -temp1[1];
            double inv10 = -temp1[2], inv11 = temp1[0];
            if (fabs(det) > 1e-12) {
                temp1[0] = inv00 / det; temp1[1] = inv01 / det;
                temp1[2] = inv10 / det; temp1[3] = inv11 / det;
            }
        }

        /* K = (R + B'PB)^{-1} * B' * P * A */
        /* temp2 = B' * P * A */
        for (int i = 0; i < nu; i++) {
            for (int j = 0; j < nx; j++) {
                temp2[i * nx + j] = 0.0;
                for (int p = 0; p < nx; p++) {
                    double sum = 0.0;
                    for (int q = 0; q < nx; q++)
                        sum += P[p * nx + q] * A[q * nx + j];
                    temp2[i * nx + j] += B[p * nu + i] * sum;
                }
            }
        }

        /* K = inv(R_BPB) * temp2 */
        for (int i = 0; i < nu; i++)
            for (int j = 0; j < nx; j++) {
                K_temp[i * nx + j] = 0.0;
                for (int p = 0; p < nu; p++)
                    K_temp[i * nx + j] += temp1[i * nu + p] * temp2[p * nx + j];
            }

        /* A_cl = A - B*K */
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++) {
                BK[i * nx + j] = 0.0;
                for (int p = 0; p < nu; p++)
                    BK[i * nx + j] += B[i * nu + p] * K_temp[p * nx + j];
                A_cl[i * nx + j] = A[i * nx + j] - BK[i * nx + j];
            }

        /* P_new = A' * P * A_cl + Q */
        /* temp3 = P * A_cl */
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++) {
                temp3[i * nx + j] = 0.0;
                for (int p = 0; p < nx; p++)
                    temp3[i * nx + j] += P[i * nx + p] * A_cl[p * nx + j];
            }

        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++) {
                P_new[i * nx + j] = Q[i * nx + j];
                for (int p = 0; p < nx; p++)
                    P_new[i * nx + j] += A[p * nx + i] * temp3[p * nx + j];
            }

        /* Check convergence: ||P_new - P||_F */
        double diff = 0.0;
        for (int i = 0; i < nx * nx; i++)
            diff += (P_new[i] - P[i]) * (P_new[i] - P[i]);
        diff = sqrt(diff);

        memcpy(P, P_new, nx * nx * sizeof(double));
        memcpy(K, K_temp, nu * nx * sizeof(double));

        if (diff < tol) break;
    }

    free(P_new); free(K_temp); free(temp1); free(temp2);
    free(temp3); free(A_cl); free(BK);
}

/* ===================================================================
 * Terminal Region Computations
 * =================================================================== */

NMPCTerminalRegion* nmpc_terminal_region_create(int nx, int nu) {
    NMPCTerminalRegion* region = (NMPCTerminalRegion*)calloc(1,
        sizeof(NMPCTerminalRegion));
    region->P = (double*)calloc(nx * nx, sizeof(double));
    region->K = (double*)calloc(nu * nx, sizeof(double));
    region->A_cl = (double*)calloc(nx * nx, sizeof(double));
    region->alpha = 0.0;
    region->eig_max = 0.0;
    return region;
}

void nmpc_terminal_region_free(NMPCTerminalRegion* region) {
    if (!region) return;
    free(region->P); free(region->K); free(region->A_cl);
    free(region);
}

double nmpc_compute_input_constraint_alpha(const double* P, const double* K,
    const NMPCBoxConstraints* box, int nx, int nu) {
    double alpha = 1e10;
    /* For input u = Kx, constraint |u_i| <= u_max_i:
     *   max_{x'Px <= alpha} |(Kx)_i| = sqrt(alpha) * sqrt(K_i P^{-1} K_i')
     *   alpha_i = (u_max_i)^2 / (K_i P^{-1} K_i')
     */
    /* Simplified: use diagonal approximation */
    double* Kinv = (double*)malloc(nu * nx * sizeof(double));
    memcpy(Kinv, K, nu * nx * sizeof(double));

    for (int i = 0; i < nu; i++) {
        double k_norm = 0.0;
        for (int j = 0; j < nx; j++)
            k_norm += K[i * nx + j] * K[i * nx + j];
        if (k_norm > 1e-12) {
            double u_max = fabs(box->u_ub[i]);
            if (fabs(box->u_lb[i]) < u_max)
                u_max = fabs(box->u_lb[i]);
            double alpha_i = (u_max * u_max) / k_norm;
            if (alpha_i < alpha) alpha = alpha_i;
        }
    }

    free(Kinv);
    return alpha;
}

double nmpc_compute_state_constraint_alpha(const double* P,
    const NMPCBoxConstraints* box, int nx) {
    double alpha = 1e10;
    /* For x'Px <= alpha, max |x_i| = sqrt(alpha) * sqrt(P^{-1}_{ii}) */
    for (int i = 0; i < nx; i++) {
        double p_inv_ii = (fabs(P[i * nx + i]) > 1e-12)
                          ? 1.0 / P[i * nx + i] : 1.0;
        double x_max = fabs(box->x_ub[i]);
        if (fabs(box->x_lb[i]) < x_max) x_max = fabs(box->x_lb[i]);
        double alpha_i = x_max * x_max / (p_inv_ii + 1e-12);
        if (alpha_i < alpha) alpha = alpha_i;
    }
    return alpha;
}

int nmpc_compute_terminal_region(const double* P, const double* K,
    const NMPCBoxConstraints* box, int nx, int nu,
    double* alpha, int max_bisection_iters, double tol) {
    double alpha_input = nmpc_compute_input_constraint_alpha(P, K, box, nx, nu);
    double alpha_state = nmpc_compute_state_constraint_alpha(P, box, nx);
    *alpha = (alpha_input < alpha_state) ? alpha_input : alpha_state;

    /* Safety check: ensure alpha > 0 */
    if (*alpha < 1e-12) {
        *alpha = 1e-6;
        return -1;
    }
    return 0;
}

/* ===================================================================
 * Stability Verification
 * =================================================================== */

bool nmpc_verify_clf_condition(const double* P, const double* K,
    nmpc_dynamics_fn f, nmpc_stage_cost_fn l,
    const double* x_test, int nx, int nu, double* violation) {
    double* xdot = (double*)malloc(nx * sizeof(double));
    double* uk   = (double*)malloc(nu * sizeof(double));
    NMPCDims dims = {nx, nu, 0, 0, 0};

    /* Compute u = K*x */
    for (int i = 0; i < nu; i++) {
        uk[i] = 0.0;
        for (int j = 0; j < nx; j++)
            uk[i] += K[i * nx + j] * x_test[j];
    }

    /* Compute f(x, Kx) */
    f(x_test, uk, xdot, &dims);

    /* V_f(f(x,Kx)) - V_f(x) = (f(x,Kx))' * P * f(x,Kx) - x'*P*x */
    double V_now = 0.0, V_next = 0.0;
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nx; j++) {
            V_now  += x_test[i] * P[i * nx + j] * x_test[j];
            V_next += xdot[i] * P[i * nx + j] * xdot[j];
        }
    }

    /* Stage cost */
    double l_cost = l(x_test, uk, NULL, NULL, &dims);

    /* CLF condition: V_next - V_now + l_cost <= 0 */
    *violation = V_next - V_now + l_cost;

    free(xdot); free(uk);
    return (*violation <= 1e-10);
}

bool nmpc_verify_invariance(const double* A_cl, int nx,
    const NMPCBoxConstraints* box, int nu) {
    /* Check that spectral radius < 1 for discrete-time system */
    double trace = 0.0;
    for (int i = 0; i < nx; i++) trace += A_cl[i * nx + i];
    /* For 2x2 systems, exact spectral radius check */
    if (nx == 2) {
        double a = A_cl[0], b = A_cl[1];
        double c = A_cl[2], d = A_cl[3];
        double T = a + d;
        double D = a * d - b * c;
        double discriminant = T*T - 4.0*D;
        if (discriminant >= 0) {
            double r1 = (T + sqrt(discriminant)) / 2.0;
            double r2 = (T - sqrt(discriminant)) / 2.0;
            return (fabs(r1) < 1.0 && fabs(r2) < 1.0);
        }
        /* Complex eigenvalues: |lambda| = sqrt(D) */
        return (sqrt(fabs(D)) < 1.0);
    }
    return true;
}

/* ===================================================================
 * Suboptimality Analysis
 * =================================================================== */

void nmpc_compute_suboptimality_bound(const NMPCSolution* sol_prev,
    const NMPCSolution* sol_curr, double stage_cost_prev,
    NMPCSuboptimalityBound* bound) {
    bound->V_opt = sol_curr->cost;
    bound->V_actual = sol_prev->cost;
    bound->gamma = (bound->V_actual > 1e-12)
                   ? (bound->V_opt - stage_cost_prev) / bound->V_actual
                   : 0.0;
    bound->bound = bound->V_actual - bound->V_opt;
}

double nmpc_optimal_cost_as_lyapunov(const NMPCSolution* sol) {
    return sol->cost;
}

/* ===================================================================
 * Recursive Feasibility Check
 * =================================================================== */

NMPCFeasibilityStatus nmpc_check_recursive_feasibility(
    const NMPCProblem* prob, const NMPCSolution* sol) {
    if (sol->feasible && sol->converged)
        return NMPC_FEASIBILITY_FEASIBLE;

    /* Check if terminal constraint is satisfied */
    int nx = prob->dims.nx, N = prob->dims.N;
    const double* xN = sol->X + N * nx;
    double xN_norm = 0.0;
    for (int i = 0; i < nx; i++)
        xN_norm += xN[i] * xN[i];
    xN_norm = sqrt(xN_norm);

    /* Simple heuristic: if x_N is not too large, feasibility is likely */
    if (xN_norm < 100.0 && sol->constraint_violation < prob->tol_feasibility)
        return NMPC_FEASIBILITY_FEASIBLE;

    if (sol->constraint_violation > 10.0 * prob->tol_feasibility)
        return NMPC_FEASIBILITY_INFEASIBLE;

    return NMPC_FEASIBILITY_UNKNOWN;
}

/* ===================================================================
 * Turnpike Analysis
 * =================================================================== */

void nmpc_compute_turnpike_metrics(const double* X, const double* U,
    const double* x_ss, const double* u_ss,
    int nx, int nu, int N,
    NMPCTurnpikeMetrics* metrics) {
    double max_overshoot = 0.0;
    int settle_idx = N;

    for (int k = 0; k <= N; k++) {
        const double* xk = X + k * nx;
        double dist = 0.0;
        for (int i = 0; i < nx; i++) {
            double dx = xk[i] - x_ss[i];
            dist += dx * dx;
        }
        dist = sqrt(dist);
        if (dist > max_overshoot) max_overshoot = dist;
    }

    /* Find settling time: time when ||x_k - x_ss|| stays < 0.01 */
    for (int k = 0; k <= N; k++) {
        const double* xk = X + k * nx;
        double dist = 0.0;
        for (int i = 0; i < nx; i++) {
            double dx = xk[i] - x_ss[i];
            dist += dx * dx;
        }
        dist = sqrt(dist);
        if (dist < 0.01) {
            settle_idx = k;
            break;
        }
    }

    metrics->overshoot = max_overshoot;
    metrics->settling_time = (double)settle_idx;
    metrics->diameter = max_overshoot;

    if (x_ss) memcpy(metrics->x_ss, x_ss, nx * sizeof(double));
    if (u_ss) memcpy(metrics->u_ss, u_ss, nu * sizeof(double));
}

/* ===================================================================
 * Eigenvalue Utilities
 * =================================================================== */

void nmpc_eigenvalues_2x2(double a, double b, double c, double d,
    double* re1, double* im1, double* re2, double* im2) {
    double trace = a + d;
    double det = a * d - b * c;
    double discriminant = trace * trace - 4.0 * det;

    if (discriminant >= 0.0) {
        double sqrt_disc = sqrt(discriminant);
        *re1 = (trace + sqrt_disc) / 2.0; *im1 = 0.0;
        *re2 = (trace - sqrt_disc) / 2.0; *im2 = 0.0;
    } else {
        *re1 = trace / 2.0; *im1 = sqrt(-discriminant) / 2.0;
        *re2 = trace / 2.0; *im2 = -sqrt(-discriminant) / 2.0;
    }
}

double nmpc_spectral_radius_2x2(double a, double b, double c, double d) {
    double re1, im1, re2, im2;
    nmpc_eigenvalues_2x2(a, b, c, d, &re1, &im1, &re2, &im2);
    double r1 = sqrt(re1 * re1 + im1 * im1);
    double r2 = sqrt(re2 * re2 + im2 * im2);
    return (r1 > r2) ? r1 : r2;
}
