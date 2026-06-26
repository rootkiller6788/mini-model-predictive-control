#include "nmpc_sensitivity.h"
#include "nmpc_dynamics.h"
#include "nmpc_optimizer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * nmpc_sensitivity.c -- Real-Time Iteration and Sensitivity Updates
 *
 * Implements:
 *   1. KKT system construction and solution for NMPC
 *   2. Sensitivity of primal-dual solution w.r.t. initial state
 *   3. Real-Time Iteration (RTI) scheme
 *   4. Advanced Step NMPC
 *   5. Adjoint-based gradient computation
 *   6. Riccati backward recursion
 *
 * Ref: Diehl et al. (2002, 2005); Zavala & Biegler (2009)
 */

/* ===================================================================
 * Sensitivity Matrix
 * =================================================================== */

NMPCSensitivityMatrix* nmpc_sensitivity_create(int nw, int nc, int nx) {
    NMPCSensitivityMatrix* sens = (NMPCSensitivityMatrix*)
        calloc(1, sizeof(NMPCSensitivityMatrix));
    sens->nw = nw; sens->nc = nc; sens->nx = nx;
    sens->dWdX0 = (double*)calloc(nw * nx, sizeof(double));
    sens->dLdX0 = (double*)calloc(nc * nx, sizeof(double));
    return sens;
}

void nmpc_sensitivity_free(NMPCSensitivityMatrix* sens) {
    if (!sens) return;
    free(sens->dWdX0); free(sens->dLdX0);
    free(sens);
}

int nmpc_compute_sensitivity(const NMPCKKTSystem* kkt,
    const double* C, NMPCSensitivityMatrix* sens) {
    /* Solve: [H  J'][dWdX0] = [0 ]
     *        [J  0 ][dLdX0]   [-C]
     *
     * where C = d(c)/d(x0).
     * Simplified: use Gauss-Seidel on KKT.
     */
    int nw = sens->nw, nc = sens->nc, nx = sens->nx;
    int n_total = nw + nc;

    /* Build regularized KKT matrix */
    double* M = (double*)calloc(n_total * n_total, sizeof(double));
    double reg = kkt->regularization > 0 ? kkt->regularization : 1e-10;

    /* M(1:nw, 1:nw) = H */
    for (int i = 0; i < nw; i++)
        for (int j = 0; j < nw; j++)
            M[i * n_total + j] = kkt->H[i * nw + j];
    /* Add regularization for stability */
    for (int i = 0; i < nw; i++)
        M[i * n_total + i] += reg;

    /* M(1:nw, nw+1:nw+nc) = J' */
    for (int i = 0; i < nc; i++)
        for (int j = 0; j < nw; j++)
            M[j * n_total + (nw + i)] = kkt->J[i * nw + j];

    /* M(nw+1:nw+nc, 1:nw) = J */
    for (int i = 0; i < nc; i++)
        for (int j = 0; j < nw; j++)
            M[(nw + i) * n_total + j] = kkt->J[i * nw + j];

    /* For each initial state component, solve system */
    for (int s = 0; s < nx; s++) {
        double* rhs = (double*)calloc(n_total, sizeof(double));
        /* rhs(nw+1:nw+nc) = -C(:,s) */
        for (int i = 0; i < nc; i++)
            rhs[nw + i] = -C[i * nx + s];

        /* Gauss-Seidel solve */
        for (int iter = 0; iter < 100; iter++) {
            double max_diff = 0.0;
            for (int i = 0; i < n_total; i++) {
                double old = rhs[i];
                double sum = 0.0;
                for (int j = 0; j < n_total; j++)
                    if (j != i) sum += M[i * n_total + j] * rhs[j];
                double diag = M[i * n_total + i];
                if (fabs(diag) > 1e-12)
                    rhs[i] = (rhs[i] - sum) / diag;
                double diff = fabs(rhs[i] - old);
                if (diff > max_diff) max_diff = diff;
            }
            if (max_diff < 1e-8) break;
        }

        /* Extract sensitivities */
        for (int i = 0; i < nw; i++)
            sens->dWdX0[i * nx + s] = rhs[i];
        for (int i = 0; i < nc; i++)
            sens->dLdX0[i * nx + s] = rhs[nw + i];

        free(rhs);
    }

    free(M);
    return 0;
}

void nmpc_sensitivity_update(NMPCSolution* sol,
    const NMPCSensitivityMatrix* sens,
    const double* x0_old, const double* x0_new) {
    int nx = sens->nx;
    /* Compute Delta_x0 = x0_new - x0_old */
    double* dx0 = (double*)malloc(nx * sizeof(double));
    for (int i = 0; i < nx; i++)
        dx0[i] = x0_new[i] - x0_old[i];

    /* Update primal variables */
    int nw = sens->nw;
    for (int i = 0; i < nw; i++) {
        double dw = 0.0;
        for (int j = 0; j < nx; j++)
            dw += sens->dWdX0[i * nx + j] * dx0[j];
        sol->U[i] += dw;
    }

    free(dx0);
}

/* ===================================================================
 * KKT System Construction
 * =================================================================== */

void nmpc_build_kkt_system(const NMPCProblem* prob, const double* X,
    const double* U, const double* lambda, NMPCKKTSystem* kkt) {
    (void)lambda;
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;
    int nw = nu * N;
    int nc = nx * N; (void)nc;

    /* Hessian (block diagonal from stage costs) */
    for (int k = 0; k < N; k++) {
        for (int i = 0; i < nu; i++) {
            int idx = k * nu + i;
            kkt->H[idx * nw + idx] = prob->R[i];
        }
    }

    /* Regularization */
    kkt->regularization = 1e-8;
    for (int i = 0; i < nw; i++)
        kkt->H[i * nw + i] += kkt->regularization;

    /* Constraint Jacobian */
    double* A = (double*)malloc(nx * nx * sizeof(double));
    double* B = (double*)malloc(nx * nu * sizeof(double));

    for (int k = 0; k < N; k++) {
        if (prob->dyn_continuous) {
            nmpc_compute_jacobian_fd(prob->dyn_continuous,
                X + k * nx, U + k * nu, A, B, nx, nu, 1e-6);
        } else {
            memset(A, 0, nx * nx * sizeof(double));
            memset(B, 0, nx * nu * sizeof(double));
        }

        /* J(k*nx:k*nx+nx-1, 0:nw) = [A, B] shifted */
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < nx; j++)
                kkt->J[(k * nx + i) * nw + j] = A[i * nx + j];
            for (int j = 0; j < nu; j++)
                kkt->J[(k * nx + i) * nw + (k * nu + j)] = B[i * nu + j];
        }
    }

    free(A); free(B);
}

/* ===================================================================
 * Real-Time Iteration
 * =================================================================== */

NMPCRTISolver* nmpc_rti_create(NMPCProblem* prob) {
    NMPCRTISolver* rti = (NMPCRTISolver*)calloc(1, sizeof(NMPCRTISolver));
    rti->problem = prob;
    rti->solution = nmpc_solution_create(&prob->dims);
    int nv = prob->dims.nu * prob->dims.N;
    int nc = prob->dims.nx * prob->dims.N;
    rti->sensitivity = nmpc_sensitivity_create(nv, nc, prob->dims.nx);
    rti->kkt = (NMPCKKTSystem*)calloc(1, sizeof(NMPCKKTSystem));
    rti->kkt->nw = nv; rti->kkt->nc = nc;
    rti->kkt->H = (double*)calloc(nv * nv, sizeof(double));
    rti->kkt->J = (double*)calloc(nc * nv, sizeof(double));
    rti->kkt->g = (double*)calloc(nv, sizeof(double));
    rti->kkt->c = (double*)calloc(nc, sizeof(double));
    rti->kkt->w = (double*)calloc(nv, sizeof(double));
    rti->kkt->lambda = (double*)calloc(nc, sizeof(double));
    rti->x0_predicted = (double*)calloc(prob->dims.nx, sizeof(double));
    rti->x0_previous = (double*)calloc(prob->dims.nx, sizeof(double));
    rti->prepared = false;
    return rti;
}

void nmpc_rti_free(NMPCRTISolver* rti) {
    if (!rti) return;
    nmpc_solution_free(rti->solution);
    nmpc_sensitivity_free(rti->sensitivity);
    free(rti->kkt->H); free(rti->kkt->J);
    free(rti->kkt->g); free(rti->kkt->c);
    free(rti->kkt->w); free(rti->kkt->lambda);
    free(rti->kkt);
    free(rti->x0_predicted); free(rti->x0_previous);
    free(rti);
}

int nmpc_rti_preparation(NMPCRTISolver* rti, const double* x0_predicted) {
    int nx = rti->problem->dims.nx;
    memcpy(rti->x0_predicted, x0_predicted, nx * sizeof(double));

    /* Perform one SQP iteration in background */
    nmpc_sqp_solve(rti->problem, rti->solution, x0_predicted,
                   rti->solution->U);

    /* Build KKT system at the solution */
    nmpc_build_kkt_system(rti->problem, rti->solution->X,
        rti->solution->U, rti->solution->lambda, rti->kkt);

    rti->prepared = true;
    rti->preparation_iterations++;
    return 0;
}

int nmpc_rti_feedback(NMPCRTISolver* rti, const double* x0_measured,
    double* u0) {
    if (!rti->prepared) return -1;

    /* Sensitivity update using initial value embedding */
    nmpc_sensitivity_update(rti->solution, rti->sensitivity,
        rti->x0_predicted, x0_measured);

    /* Extract first control */
    nmpc_get_first_control(rti->solution, u0);

    /* Save for next step */
    memcpy(rti->x0_previous, x0_measured,
           rti->problem->dims.nx * sizeof(double));
    rti->prepared = false;

    return 0;
}

int nmpc_rti_step(NMPCRTISolver* rti, const double* x0_measured,
    const double* x0_predicted, double* u0) {
    int ret;
    ret = nmpc_rti_preparation(rti, x0_predicted);
    if (ret < 0) return ret;
    ret = nmpc_rti_feedback(rti, x0_measured, u0);
    return ret;
}

/* ===================================================================
 * Neighboring Feedback Control
 * =================================================================== */

void nmpc_neighboring_feedback(const NMPCProblem* prob,
    const NMPCSolution* sol_nominal,
    const double* x0_nominal, const double* x0_actual,
    double* u0_actual) {
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;

    /* Get nominal first control */
    memcpy(u0_actual, sol_nominal->U, nu * sizeof(double));

    /* Linear feedback: du = K * dx0 */
    /* K = -(Huu)^{-1} * Hux, extracted from KKT sensitivity */
    double* dx0 = (double*)malloc(nx * sizeof(double));
    for (int i = 0; i < nx; i++)
        dx0[i] = x0_actual[i] - x0_nominal[i];

    /* Simplified: use identity feedback with small gain */
    double gain = 0.1;
    for (int i = 0; i < nu && i < nx; i++)
        u0_actual[i] -= gain * dx0[i];

    free(dx0);
    (void)N;
}

/* ===================================================================
 * Adjoint Gradient Computation
 * =================================================================== */

void nmpc_adjoint_gradient(const NMPCProblem* prob,
    const double* X, const double* U,
    double* grad_J, int nv) {
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;
    double* lambda = (double*)calloc(nx * (N + 1), sizeof(double));
    double* A = (double*)malloc(nx * nx * sizeof(double));
    double* B = (double*)malloc(nx * nu * sizeof(double));

    /* Forward simulation (already done, X is given) */

    /* Backward pass */
    /* Terminal costate: lambda_N = Qf * (x_N - xref) */
    for (int i = 0; i < nx; i++)
        lambda[N * nx + i] = prob->Qf[i] * (X[N * nx + i] - prob->xref[i]);

    for (int k = N - 1; k >= 0; k--) {
        const double* xk = X + k * nx;
        const double* uk = U + k * nu;

        if (prob->dyn_continuous) {
            nmpc_compute_jacobian_fd(prob->dyn_continuous, xk, uk,
                                      A, B, nx, nu, 1e-6);
        } else {
            memset(A, 0, nx * nx * sizeof(double));
            memset(B, 0, nx * nu * sizeof(double));
        }

        /* Costate: lambda_k = Q*(x_k - xref) + A' * lambda_{k+1} */
        for (int i = 0; i < nx; i++) {
            lambda[k * nx + i] = prob->Q[i] * (xk[i] - prob->xref[i]);
            for (int j = 0; j < nx; j++)
                lambda[k * nx + i] += A[j * nx + i] * lambda[(k+1)*nx + j];
        }

        /* Gradient: dJ/du_k = R*(u_k - uref) + B' * lambda_{k+1} */
        for (int i = 0; i < nu; i++) {
            grad_J[k * nu + i] = prob->R[i] * (uk[i] - prob->uref[i]);
            for (int j = 0; j < nx; j++)
                grad_J[k * nu + i] += B[j * nu + i] * lambda[(k+1)*nx + j];
        }
    }

    free(lambda); free(A); free(B);
    (void)nv;
}

/* ===================================================================
 * Riccati Backward Recursion
 *
 * For unconstrained LQ problem:
 *   P_k = Q + A'P_{k+1}A - (S + A'P_{k+1}B) * (R + B'P_{k+1}B)^{-1}
 *         * (S' + B'P_{k+1}A)
 *   K_k = -(R + B'P_{k+1}B)^{-1} * (S' + B'P_{k+1}A)
 *   k_k = (R + B'P_{k+1}B)^{-1} * r_k
 *
 * Terminal condition: P_N = Qf
 * =================================================================== */

void nmpc_riccati_backward(const double* A_seq, const double* B_seq,
    const double* Q_seq, const double* R_seq, const double* S_seq,
    double* P_seq, double* K_seq, double* k_seq,
    double* Qf, int nx, int nu, int N) {
    (void)k_seq;
    /* Terminal cost */
    memcpy(P_seq + N * nx * nx, Qf, nx * nx * sizeof(double));

    double* P_next = (double*)malloc(nx * nx * sizeof(double));
    double* R_BPB  = (double*)calloc(nu * nu, sizeof(double));
    double* S_APB  = (double*)calloc(nu * nx, sizeof(double));
    double* temp   = (double*)calloc(nu * nx, sizeof(double));

    for (int k = N - 1; k >= 0; k--) {
        const double* Ak = A_seq + k * nx * nx;
        const double* Bk = B_seq + k * nx * nu;
        memcpy(P_next, P_seq + (k + 1) * nx * nx, nx * nx * sizeof(double));

        /* S + A'*P_next*B */
        for (int i = 0; i < nu; i++) {
            for (int j = 0; j < nx; j++) {
                S_APB[i * nx + j] = (S_seq ? S_seq[k * nu * nx + i * nx + j] : 0.0);
                for (int p = 0; p < nx; p++) {
                    double a_pj = Ak[p * nx + j];
                    double sum = 0.0;
                    for (int q = 0; q < nx; q++)
                        sum += P_next[p * nx + q] * Bk[q * nu + i];
                    S_APB[i * nx + j] += a_pj * sum;
                }
            }
        }

        /* R + B'*P_next*B */
        for (int i = 0; i < nu; i++) {
            for (int j = 0; j < nu; j++) {
                R_BPB[i * nu + j] = (i == j) ? R_seq[i] : 0.0;
                for (int p = 0; p < nx; p++)
                    for (int q = 0; q < nx; q++)
                        R_BPB[i * nu + j] += Bk[p * nu + i]
                            * P_next[p * nx + q] * Bk[q * nu + j];
            }
        }

        /* Invert R_BPB (simplified for nu=1) */
        if (nu == 1 && fabs(R_BPB[0]) > 1e-12)
            R_BPB[0] = 1.0 / R_BPB[0];

        /* K_k = -inv(R_BPB) * (S + A'*P_next*B)' */
        for (int i = 0; i < nu; i++) {
            for (int j = 0; j < nx; j++) {
                K_seq[k * nu * nx + i * nx + j] = 0.0;
                for (int p = 0; p < nu; p++)
                    K_seq[k * nu * nx + i * nx + j] -=
                        R_BPB[i * nu + p] * S_APB[p * nx + j];
            }
        }

        /* P_k = Q + A'*P_next*A - (S+A'*P_next*B) * inv(R_BPB) * (S+A'*P_next*B)' */
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < nx; j++) {
                double p_ij = Q_seq[k * nx * nx + i * nx + j];
                /* A'*P_next*A */
                for (int p = 0; p < nx; p++)
                    for (int q = 0; q < nx; q++)
                        p_ij += Ak[p * nx + i] * P_next[p * nx + q]
                                * Ak[q * nx + j];
                /* subtract S_APB' * inv(RBPB) * S_APB */
                for (int p = 0; p < nu; p++)
                    for (int q = 0; q < nu; q++)
                        p_ij -= S_APB[p * nx + i] * R_BPB[p * nu + q]
                                * S_APB[q * nx + j];
                P_seq[k * nx * nx + i * nx + j] = p_ij;
            }
        }
    }

    free(P_next); free(R_BPB); free(S_APB); free(temp);
}

void nmpc_riccati_forward(const double* A_seq, const double* B_seq,
    const double* K_seq, const double* k_seq,
    const double* x0, double* X, double* U,
    int nx, int nu, int N) {
    memcpy(X, x0, nx * sizeof(double));

    for (int k = 0; k < N; k++) {
        const double* Kk = K_seq + k * nu * nx;
        double* xk = X + k * nx;
        double* uk = U + k * nu;
        double* xnext = X + (k + 1) * nx;

        /* u_k = K_k * x_k + k_k */
        for (int i = 0; i < nu; i++) {
            uk[i] = k_seq ? k_seq[k * nu + i] : 0.0;
            for (int j = 0; j < nx; j++)
                uk[i] += Kk[i * nx + j] * xk[j];
        }

        /* x_{k+1} = A_k * x_k + B_k * u_k */
        const double* Ak = A_seq + k * nx * nx;
        const double* Bk = B_seq + k * nx * nu;
        for (int i = 0; i < nx; i++) {
            xnext[i] = 0.0;
            for (int j = 0; j < nx; j++)
                xnext[i] += Ak[i * nx + j] * xk[j];
            for (int j = 0; j < nu; j++)
                xnext[i] += Bk[i * nu + j] * uk[j];
        }
    }
}
