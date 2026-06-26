/**
 * @file rti_condensing.c
 * @brief Condensing algorithm: eliminate state variables from QP in RTI.
 *
 * L5 Algorithms: Forward recursion for sensitivity matrix S, Hessian
 *     condensing, gradient condensing, constraint condensing.
 * L3 Math Structures: Block-sparse matrix operations, S matrix construction.
 * L4 Theorems: Equivalence of full-space and condensed QP under LICQ.
 *
 * The condensing is the computational core of RTI. By eliminating
 * state variables via the linearized continuity constraints:
 *
 *   dx_{k+1} = A_k * dx_k + B_k * du_k + r_k
 *
 * we express all dx_k in terms of du only:
 *
 *   dx = S * du + e
 *
 * where S is the (N+1)*nx x N*nu sensitivity matrix and e is the
 * open-loop state prediction.
 *
 * The condensed QP then has only N*nu variables (vs (N+1)*nx+N*nu),
 * dramatically reducing problem size for typical nx >> nu.
 */
#include "rti_condensing.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ================================================================
 * L5: Compute sensitivity matrix S and open-loop prediction e.
 *
 * Forward recursion over the shooting intervals k = 0..N-1:
 *
 *   S_{k+1} = A_k * S_k + B_k * E_k
 *   e_{k+1} = A_k * e_k + r_k
 *
 * with initial conditions: S_0 = 0, e_0 = 0 (x_0 is fixed).
 *
 * Here E_k is a selection matrix that maps du to du_k:
 *   E_k = [0_{nu x (k*nu)}, I_{nu}, 0_{nu x ((N-1-k)*nu)}]
 *
 * S is stored as (N+1)*nx rows, N*nu columns (row-major).
 * S_0 (first nx rows) is always zero.
 *
 * Complexity: O(N^2 * nx^2 * nu) for naive implementation.
 * Can be reduced to O(N^2 * nx * nu * min(nx,nu)) with structure.
 * ================================================================ */
void rti_condensing_compute_Se(const double *A, const double *B,
                                const double *r, int N, int nx, int nu,
                                double *S_out, double *e_out) {
    if (!A || !B || !r || !S_out || !e_out || N <= 0 || nx <= 0 || nu <= 0)
        return;

    int nv = N * nu;
    int ns = (N + 1) * nx;
    int i, j, k, l;

    /* Initialize S = 0, e = 0 */
    for (i = 0; i < ns * nv; i++) S_out[i] = 0.0;
    for (i = 0; i < ns; i++) e_out[i] = 0.0;

    /* S_0 = 0 (already), e_0 = 0 (already) */

    for (k = 0; k < N; k++) {
        const double *Ak = &A[k * nx * nx];
        const double *Bk = &B[k * nx * nu];
        const double *rk = &r[k * nx];

        /* S_{k+1} row range: [(k+1)*nx .. (k+2)*nx-1] */
        double *S_k   = &S_out[k * nx * nv];       /* current S_k block */
        double *S_kp1 = &S_out[(k+1) * nx * nv];   /* S_{k+1} block */
        double *e_k   = &e_out[k * nx];
        double *e_kp1 = &e_out[(k+1) * nx];

        /* S_{k+1} = A_k * S_k */
        for (i = 0; i < nx; i++)
            for (j = 0; j < nv; j++) {
                double sum = 0.0;
                for (l = 0; l < nx; l++)
                    sum += Ak[i*nx + l] * S_k[l*nv + j];
                S_kp1[i*nv + j] = sum;
            }

        /* S_{k+1} += B_k * E_k (only columns k*nu .. (k+1)*nu-1 are affected) */
        for (i = 0; i < nx; i++)
            for (j = 0; j < nu; j++)
                S_kp1[i*nv + k*nu + j] += Bk[i*nu + j];

        /* e_{k+1} = A_k * e_k + r_k */
        for (i = 0; i < nx; i++) {
            double sum = 0.0;
            for (l = 0; l < nx; l++)
                sum += Ak[i*nx + l] * e_k[l];
            e_kp1[i] = sum + rk[i];
        }
    }
}

/* ================================================================
 * L5: Condense the Hessian: Hc = S' * Q_blk * S + R_blk
 *
 * Full Hessian has block-diagonal structure:
 *   H_full = diag(Q, R, Q, R, ..., Q, R, P)
 * where Q (nx x nx) is the state cost, R (nu x nu) is the control
 * cost, and P (nx x nx) is the terminal cost.
 *
 * Condensed: Hc = sum_{k=0}^{N-1} (S_k' * Q * S_k) + R_blk
 *                 + S_N' * P * S_N
 *
 * For diagonal Q/R (most common in MPC):
 *   Hc[i][j] = sum_{k=0}^{N} Q_diag * S_k_col[i] * S_k_col[j]
 *              + delta_{ij} * R_diag[mod(i, nu)]
 *
 * Complexity: O((N*nu)^2 * (N*nx)) for dense Hc assembly.
 * ================================================================ */
void rti_condense_hessian(const double *S, const double *Q_diag,
                           const double *R_diag, const double *P_diag,
                           int N, int nx, int nu, double *Hc_out) {
    if (!S || !Q_diag || !R_diag || !P_diag || !Hc_out || N <= 0) return;
    int nv = N * nu;
    int ns = (N + 1) * nx;
    int i, j, k;

    /* Zero Hc */
    for (i = 0; i < nv * nv; i++) Hc_out[i] = 0.0;

    /* Stage cost contribution: S' * diag(Q,...,Q,P) * S */
    for (k = 0; k < N; k++) {
        /* State cost Q at stage k */
        for (i = 0; i < nv; i++)
            for (j = 0; j < nv; j++) {
                double sum = 0.0;
                for (int l = 0; l < nx; l++) {
                    int row = k * nx + l;
                    sum += S[row * nv + i] * Q_diag[l] * S[row * nv + j];
                }
                Hc_out[i*nv + j] += sum;
            }
    }
    /* Terminal cost P */
    for (i = 0; i < nv; i++)
        for (j = 0; j < nv; j++) {
            double sum = 0.0;
            for (int l = 0; l < nx; l++) {
                int row = N * nx + l;
                sum += S[row * nv + i] * P_diag[l] * S[row * nv + j];
            }
            Hc_out[i*nv + j] += sum;
        }

    /* Control cost R (diagonal) */
    for (i = 0; i < nv; i++)
        Hc_out[i*nv + i] += R_diag[i % nu];
}

/* ================================================================
 * L5: Condense the gradient: gc = g_u + S' * g_x
 *
 * Full gradient: g_full = [g_x; g_u] with
 *   g_x = Q * (x_k - x_ref_k)   (state part)
 *   g_u = R * (u_k - u_ref_k)   (control part)
 *
 * After substitution dx = S*du + e, the objective becomes:
 *   0.5*(S*du+e)'*H_x*(S*du+e) + g_x'*(S*du+e) + 0.5*du'*H_u*du + g_u'*du
 *
 * Collecting linear terms in du:
 *   gc = g_u + S' * H_x * e + S' * g_x
 *
 * For diagonal costs, this simplifies to:
 *   gc = g_u + S' * g_x  (since the quadratic expansion includes the e term)
 *
 * Complexity: O((N*nu) * (N*nx)) for S' * g_x.
 * ================================================================ */
void rti_condense_gradient(const double *S, const double *g_x,
                            const double *g_u, int N, int nx, int nu,
                            double *gc_out) {
    if (!S || !g_x || !g_u || !gc_out || N <= 0) return;
    int nv = N * nu;
    int ns = (N + 1) * nx;
    int i, j;

    /* gc = g_u */
    for (i = 0; i < nv; i++) gc_out[i] = g_u[i];

    /* gc += S' * g_x */
    for (i = 0; i < nv; i++) {
        double sum = 0.0;
        for (j = 0; j < ns; j++)
            sum += S[j*nv + i] * g_x[j];
        gc_out[i] += sum;
    }
}

/* ================================================================
 * L5: Condense inequality constraints.
 *
 * Full inequalities: C_x * dx + C_u * du + d_lb >= 0,
 *                    C_x * dx + C_u * du + d_ub <= 0
 *
 * Substituting dx = S * du + e:
 *   (C_x * S + C_u) * du + (C_x * e + d_lb) >= 0
 *   (C_x * S + C_u) * du + (C_x * e + d_ub) <= 0
 *
 * So: Cc = C_x * S + C_u,  dc_lb = C_x * e + d_lb,  dc_ub = C_x * e + d_ub
 *
 * Complexity: O(nin * (N*nx) * (N*nu)) for Cc computation.
 * ================================================================ */
void rti_condense_constraints(const double *S, const double *C_x,
                               const double *C_u, const double *d_lb,
                               const double *d_ub, const double *e,
                               int N, int nx, int nu, int nin,
                               double *Cc_out, double *dc_lb_out,
                               double *dc_ub_out) {
    if (!S || !C_x || !C_u || !d_lb || !d_ub || !e ||
        !Cc_out || !dc_lb_out || !dc_ub_out) return;
    int nv = N * nu;
    int ns = (N + 1) * nx;
    int i, j, k;

    /* Cc = C_x * S */
    for (i = 0; i < nin; i++)
        for (j = 0; j < nv; j++) {
            double sum = 0.0;
            for (k = 0; k < ns; k++)
                sum += C_x[i*ns + k] * S[k*nv + j];
            Cc_out[i*nv + j] = sum;
        }

    /* Cc += C_u */
    for (i = 0; i < nin; i++)
        for (j = 0; j < nv; j++)
            Cc_out[i*nv + j] += C_u[i*nv + j];

    /* dc_lb = C_x * e + d_lb */
    for (i = 0; i < nin; i++) {
        double sum = 0.0;
        for (k = 0; k < ns; k++)
            sum += C_x[i*ns + k] * e[k];
        dc_lb_out[i] = sum + d_lb[i];
    }

    /* dc_ub = C_x * e + d_ub */
    for (i = 0; i < nin; i++) {
        double sum = 0.0;
        for (k = 0; k < ns; k++)
            sum += C_x[i*ns + k] * e[k];
        dc_ub_out[i] = sum + d_ub[i];
    }
}

/* ================================================================
 * L5: Recover state step from control step.
 *
 * After solving the condensed QP for du*, recover:
 *   dx = S * du* + e
 *
 * Complexity: O((N*nx) * (N*nu)).
 * ================================================================ */
void rti_recover_dx(const double *S, const double *du, const double *e,
                     int N, int nx, int nu, double *dx_out) {
    if (!S || !du || !e || !dx_out || N <= 0) return;
    int nv = N * nu;
    int ns = (N + 1) * nx;
    int i, j;

    /* dx = e */
    for (i = 0; i < ns; i++) dx_out[i] = e[i];

    /* dx += S * du */
    for (i = 0; i < ns; i++) {
        double sum = 0.0;
        for (j = 0; j < nv; j++)
            sum += S[i*nv + j] * du[j];
        dx_out[i] += sum;
    }
}
/* ================================================================
 * L5: Structured condensing exploiting sparsity.
 *
 * The full condensing computes S as a dense (N+1)*nx x N*nu matrix,
 * which has O(N^2 * nx * nu) entries. For large horizons, this is
 * impractical. Structured condensing avoids forming S explicitly
 * by exploiting the block-banded structure of the dynamics Jacobian.
 *
 * Instead of storing the full S, we compute matrix-vector products
 * with S and its transpose on-the-fly using forward/backward sweeps.
 *
 * Forward sweep (S * du):
 *   dx_0 = 0
 *   for k=0..N-1: dx_{k+1} = A_k * dx_k + B_k * du_k
 *
 * Backward sweep (S' * v):
 *   lambda_N = v_N
 *   for k=N-1..0: lambda_k = v_k + A_k' * lambda_{k+1}
 *   w_k = B_k' * lambda_{k+1}
 *
 * Complexity: O(N * (nx^2 + nx*nu)) vs O(N^2 * nx * nu) for dense.
 * ================================================================ */

/**
 * @brief Structured forward sweep: compute S * du without forming S.
 *
 * Given A_k, B_k, and control step du, compute state step dx = S * du.
 * Uses forward recursion only, O(N * nx^2) time.
 *
 * @param A       dynamics Jacobians (N * nx * nx)
 * @param B       control Jacobians   (N * nx * nu)
 * @param du      control step vector (N * nu)
 * @param N,nx,nu dimensions
 * @param dx_out  output: state step ((N+1) * nx)
 */
void rti_condensing_forward_sweep(const double *A, const double *B,
                                   const double *du, int N, int nx, int nu,
                                   double *dx_out) {
    if (!A || !B || !du || !dx_out || N <= 0) return;
    /* dx_0 = 0 */
    for (int i = 0; i < nx; i++) dx_out[i] = 0.0;
    for (int k = 0; k < N; k++) {
        const double *Ak = &A[k*nx*nx];
        const double *Bk = &B[k*nx*nu];
        const double *du_k = &du[k*nu];
        double *dx_k   = &dx_out[k*nx];
        double *dx_kp1 = &dx_out[(k+1)*nx];
        for (int i = 0; i < nx; i++) {
            double sumA = 0.0, sumB = 0.0;
            for (int j = 0; j < nx; j++)
                sumA += Ak[i*nx + j] * dx_k[j];
            for (int j = 0; j < nu; j++)
                sumB += Bk[i*nu + j] * du_k[j];
            dx_kp1[i] = sumA + sumB;
        }
    }
}

/**
 * @brief Structured backward sweep: compute S' * v without forming S.
 *
 * Given A_k, B_k and adjoint vector v on state space,
 * compute w = S' * v (the adjoint on control space).
 *
 * @param A       dynamics Jacobians (N * nx * nx)
 * @param B       control Jacobians   (N * nx * nu)
 * @param v       adjoint state vector ((N+1) * nx)
 * @param N,nx,nu dimensions
 * @param w_out   output: adjoint control (N * nu)
 */
void rti_condensing_backward_sweep(const double *A, const double *B,
                                    const double *v, int N, int nx, int nu,
                                    double *w_out) {
    if (!A || !B || !v || !w_out || N <= 0) return;
    /* lambda_N = v_N */
    double *lambda = (double*)calloc((N+1)*nx, sizeof(double));
    if (!lambda) return;
    for (int i = 0; i < nx; i++)
        lambda[N*nx + i] = v[N*nx + i];
    /* Backward recursion */
    for (int k = N-1; k >= 0; k--) {
        const double *Ak = &A[k*nx*nx];
        const double *Bk = &B[k*nx*nu];
        /* lambda_k = v_k + A_k' * lambda_{k+1} */
        for (int i = 0; i < nx; i++) {
            double sum = 0.0;
            for (int j = 0; j < nx; j++)
                sum += Ak[j*nx + i] * lambda[(k+1)*nx + j]; /* A_k' */
            lambda[k*nx + i] = v[k*nx + i] + sum;
        }
        /* w_k = B_k' * lambda_{k+1} */
        for (int i = 0; i < nu; i++) {
            double sum = 0.0;
            for (int j = 0; j < nx; j++)
                sum += Bk[j*nu + i] * lambda[(k+1)*nx + j]; /* B_k' */
            w_out[k*nu + i] = sum;
        }
    }
    free(lambda);
}

/**
 * @brief Check condensing consistency: verify that S*du + e matches
 * the forward sweep result for a given test vector du.
 *
 * This is a sanity check for debugging: the dense S matrix and
 * the structured forward sweep should produce identical results
 * (up to numerical precision).
 *
 * @return max absolute difference, should be < 1e-10
 */
double rti_condensing_consistency_check(const double *S, const double *e,
                                         const double *A, const double *B,
                                         int N, int nx, int nu) {
    if (!S || !e || !A || !B || N <= 0) return INFINITY;
    int nv = N * nu;
    int ns = (N + 1) * nx;
    /* Generate random test vector du */
    double *du_test = (double*)calloc(nv, sizeof(double));
    double *dx_dense = (double*)calloc(ns, sizeof(double));
    double *dx_sweep = (double*)calloc(ns, sizeof(double));
    if (!du_test || !dx_dense || !dx_sweep) {
        free(du_test); free(dx_dense); free(dx_sweep);
        return INFINITY;
    }
    /* Simple deterministic "random" values using sine */
    for (int i = 0; i < nv; i++)
        du_test[i] = sin((double)(i + 1) * 1.234);

    /* Dense: rti_recover_dx */
    rti_recover_dx(S, du_test, e, N, nx, nu, dx_dense);

    /* Structured forward sweep */
    rti_condensing_forward_sweep(A, B, du_test, N, nx, nu, dx_sweep);
    /* Add e offset */
    for (int i = 0; i < ns; i++)
        dx_sweep[i] += e[i];

    double max_diff = 0.0;
    for (int i = 0; i < ns; i++) {
        double diff = fabs(dx_dense[i] - dx_sweep[i]);
        if (diff > max_diff) max_diff = diff;
    }
    free(du_test); free(dx_dense); free(dx_sweep);
    return max_diff;
}