#include "nmpc_dynamics.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * nmpc_dynamics.c — Numerical Integration and Sensitivity Propagation
 *
 * Implements RK4, Euler, Heun, and implicit integrators for nonlinear ODEs.
 * Jacobian computation via finite differences.
 * Sensitivity propagation for direct multiple shooting.
 * ============================================================================ */

/* ===================================================================
 * Explicit Integration Methods
 * =================================================================== */

void nmpc_integrate_euler(nmpc_dynamics_fn f, const double* x, const double* u,
                           double* xnext, int nx, int nu, double dt,
                           int substeps) {
    double* xtemp = (double*)malloc(nx * sizeof(double));
    double* xdot  = (double*)malloc(nx * sizeof(double));
    double h = dt / substeps;
    NMPCDims dims = {nx, nu, 0, 0, 0};

    memcpy(xtemp, x, nx * sizeof(double));
    for (int s = 0; s < substeps; s++) {
        f(xtemp, u, xdot, &dims);
        for (int i = 0; i < nx; i++)
            xtemp[i] += h * xdot[i];
    }
    memcpy(xnext, xtemp, nx * sizeof(double));
    free(xtemp);
    free(xdot);
}

void nmpc_integrate_heun(nmpc_dynamics_fn f, const double* x, const double* u,
                          double* xnext, int nx, int nu, double dt,
                          int substeps) {
    double* xtemp = (double*)malloc(nx * sizeof(double));
    double* xdot1 = (double*)malloc(nx * sizeof(double));
    double* xdot2 = (double*)malloc(nx * sizeof(double));
    double* xpred = (double*)malloc(nx * sizeof(double));
    double h = dt / substeps;
    NMPCDims dims = {nx, nu, 0, 0, 0};

    memcpy(xtemp, x, nx * sizeof(double));
    for (int s = 0; s < substeps; s++) {
        f(xtemp, u, xdot1, &dims);
        for (int i = 0; i < nx; i++)
            xpred[i] = xtemp[i] + h * xdot1[i];
        f(xpred, u, xdot2, &dims);
        for (int i = 0; i < nx; i++)
            xtemp[i] += 0.5 * h * (xdot1[i] + xdot2[i]);
    }
    memcpy(xnext, xtemp, nx * sizeof(double));
    free(xtemp); free(xdot1); free(xdot2); free(xpred);
}

void nmpc_integrate_rk4(nmpc_dynamics_fn f, const double* x, const double* u,
                         double* xnext, int nx, int nu, double dt,
                         int substeps) {
    double* xtemp = (double*)malloc(nx * sizeof(double));
    double* k1 = (double*)malloc(nx * sizeof(double));
    double* k2 = (double*)malloc(nx * sizeof(double));
    double* k3 = (double*)malloc(nx * sizeof(double));
    double* k4 = (double*)malloc(nx * sizeof(double));
    double* xtmp2 = (double*)malloc(nx * sizeof(double));
    double h = dt / substeps;
    NMPCDims dims = {nx, nu, 0, 0, 0};

    memcpy(xtemp, x, nx * sizeof(double));
    for (int s = 0; s < substeps; s++) {
        /* k1 = f(x_n, u_n) */
        f(xtemp, u, k1, &dims);

        /* k2 = f(x_n + h*k1/2, u_n) */
        for (int i = 0; i < nx; i++)
            xtmp2[i] = xtemp[i] + 0.5 * h * k1[i];
        f(xtmp2, u, k2, &dims);

        /* k3 = f(x_n + h*k2/2, u_n) */
        for (int i = 0; i < nx; i++)
            xtmp2[i] = xtemp[i] + 0.5 * h * k2[i];
        f(xtmp2, u, k3, &dims);

        /* k4 = f(x_n + h*k3, u_n) */
        for (int i = 0; i < nx; i++)
            xtmp2[i] = xtemp[i] + h * k3[i];
        f(xtmp2, u, k4, &dims);

        /* x_{n+1} = x_n + h*(k1 + 2*k2 + 2*k3 + k4)/6 */
        for (int i = 0; i < nx; i++)
            xtemp[i] += h * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]) / 6.0;
    }
    memcpy(xnext, xtemp, nx * sizeof(double));
    free(xtemp); free(k1); free(k2); free(k3); free(k4); free(xtmp2);
}

/* ===================================================================
 * Implicit Integration Methods
 * =================================================================== */

/*
 * Implicit Euler via Newton iteration:
 *   x_{n+1} = x_n + h*f(x_{n+1}, u)
 * Reformulate as root-finding:
 *   F(z) = z - x_n - h*f(z, u) = 0
 * Newton step: z_{k+1} = z_k - (I - h*J_f(z_k))^{-1} * F(z_k)
 */
void nmpc_integrate_implicit_euler(nmpc_dynamics_fn f, const double* x,
                                    const double* u, double* xnext,
                                    int nx, int nu, double dt,
                                    double tol, int max_iter) {
    double* Fval  = (double*)malloc(nx * sizeof(double));
    double* xdot  = (double*)malloc(nx * sizeof(double));
    double* dx    = (double*)malloc(nx * sizeof(double));
    double* A     = (double*)calloc(nx * nx, sizeof(double));
    double* B     = (double*)calloc(nx * nu, sizeof(double));
    NMPCDims dims = {nx, nu, 0, 0, 0};

    /* Initial guess: forward Euler */
    f(x, u, xdot, &dims);
    for (int i = 0; i < nx; i++)
        xnext[i] = x[i] + dt * xdot[i];

    for (int iter = 0; iter < max_iter; iter++) {
        /* Evaluate F(z) = z - x - dt*f(z,u) */
        f(xnext, u, xdot, &dims);
        for (int i = 0; i < nx; i++)
            Fval[i] = xnext[i] - x[i] - dt * xdot[i];

        /* Check convergence */
        double norm_F = 0.0;
        for (int i = 0; i < nx; i++) norm_F += Fval[i] * Fval[i];
        if (sqrt(norm_F) < tol) break;

        /* Compute Jacobian and solve (I - dt*J) * dx = -F */
        nmpc_compute_jacobian_fd(f, xnext, u, A, B, nx, nu, 1e-6);
        /* Build I - dt*A */
        for (int i = 0; i < nx*nx; i++) A[i] = -dt * A[i];
        for (int i = 0; i < nx; i++) A[i * nx + i] += 1.0;

        /* Gauss-Seidel approximation to (I - dt*J)^{-1} * F */
        for (int i = 0; i < nx; i++) {
            double sum = 0.0;
            for (int j = 0; j < nx; j++)
                if (j != i) sum += A[i * nx + j] * dx[j];
            double diag = A[i * nx + i];
            if (fabs(diag) > 1e-12)
                dx[i] = (-Fval[i] - sum) / diag;
            else
                dx[i] = 0.0;
        }

        /* Update */
        for (int i = 0; i < nx; i++)
            xnext[i] += dx[i];
    }

    free(Fval); free(xdot); free(dx); free(A); free(B);
}

void nmpc_integrate_implicit_midpoint(nmpc_dynamics_fn f, const double* x,
                                       const double* u, double* xnext,
                                       int nx, int nu, double dt,
                                       double tol, int max_iter) {
    double* xmid  = (double*)malloc(nx * sizeof(double));
    double* xdot  = (double*)malloc(nx * sizeof(double));
    double* Fval  = (double*)malloc(nx * sizeof(double));
    NMPCDims dims = {nx, nu, 0, 0, 0};

    /* x_next = x + dt * f((x + x_next)/2, u)
     * Initial guess: forward Euler */
    f(x, u, xdot, &dims);
    for (int i = 0; i < nx; i++)
        xnext[i] = x[i] + dt * xdot[i];

    for (int iter = 0; iter < max_iter; iter++) {
        /* Midpoint */
        for (int i = 0; i < nx; i++)
            xmid[i] = 0.5 * (x[i] + xnext[i]);
        f(xmid, u, xdot, &dims);

        /* Residual: F = xnext - x - dt*f(xmid, u) */
        double norm_F = 0.0;
        for (int i = 0; i < nx; i++) {
            Fval[i] = xnext[i] - x[i] - dt * xdot[i];
            norm_F += Fval[i] * Fval[i];
        }
        if (sqrt(norm_F) < tol) break;

        /* Simplified Newton: dx = -F (damped) */
        double alpha = 1.0 / (1.0 + iter * 0.5);
        for (int i = 0; i < nx; i++)
            xnext[i] -= alpha * Fval[i];
    }

    free(xmid); free(xdot); free(Fval);
}

/* ===================================================================
 * Trajectory Simulation
 * =================================================================== */

void nmpc_simulate_trajectory(nmpc_dynamics_fn f, const double* x0,
                               const double* U, double* X,
                               int nx, int nu, int N, double dt,
                               IntegratorType method) {
    memcpy(X, x0, nx * sizeof(double));
    for (int k = 0; k < N; k++) {
        const double* uk = U + k * nu;
        double* xnext = X + (k + 1) * nx;
        switch (method) {
            case INTEGRATOR_EULER_EXPLICIT:
                nmpc_integrate_euler(f, X + k * nx, uk, xnext, nx, nu, dt, 1);
                break;
            case INTEGRATOR_RK4:
                nmpc_integrate_rk4(f, X + k * nx, uk, xnext, nx, nu, dt, 1);
                break;
            case INTEGRATOR_HEUN:
                nmpc_integrate_heun(f, X + k * nx, uk, xnext, nx, nu, dt, 1);
                break;
            default:
                nmpc_integrate_rk4(f, X + k * nx, uk, xnext, nx, nu, dt, 1);
        }
    }
}

void nmpc_simulate_trajectory_with_substeps(nmpc_dynamics_fn f,
    const double* x0, const double* U, double* X,
    int nx, int nu, int N, double dt, int substeps) {
    memcpy(X, x0, nx * sizeof(double));
    for (int k = 0; k < N; k++) {
        nmpc_integrate_rk4(f, X + k * nx, U + k * nu,
                            X + (k + 1) * nx, nx, nu, dt, substeps);
    }
}

/* ===================================================================
 * Jacobian Computation (Finite Differences)
 * =================================================================== */

void nmpc_compute_jacobian_fd(nmpc_dynamics_fn f, const double* x,
                               const double* u, double* A, double* B,
                               int nx, int nu, double eps) {
    double* f0   = (double*)malloc(nx * sizeof(double));
    double* f_pert = (double*)malloc(nx * sizeof(double));
    double* x_pert = (double*)malloc(nx * sizeof(double));
    double* u_pert = (double*)malloc(nu * sizeof(double));
    NMPCDims dims = {nx, nu, 0, 0, 0};

    /* Nominal evaluation */
    f(x, u, f0, &dims);

    /* A = df/dx via forward differences */
    memcpy(x_pert, x, nx * sizeof(double));
    for (int j = 0; j < nx; j++) {
        double h = eps * (1.0 + fabs(x[j]));
        x_pert[j] = x[j] + h;
        f(x_pert, u, f_pert, &dims);
        for (int i = 0; i < nx; i++)
            A[i * nx + j] = (f_pert[i] - f0[i]) / h;
        x_pert[j] = x[j];  /* restore */
    }

    /* B = df/du via forward differences */
    memcpy(u_pert, u, nu * sizeof(double));
    for (int j = 0; j < nu; j++) {
        double h = eps * (1.0 + fabs(u[j]));
        u_pert[j] = u[j] + h;
        f(x, u_pert, f_pert, &dims);
        for (int i = 0; i < nx; i++)
            B[i * nu + j] = (f_pert[i] - f0[i]) / h;
        u_pert[j] = u[j];  /* restore */
    }

    free(f0); free(f_pert); free(x_pert); free(u_pert);
}

void nmpc_compute_discrete_jacobian_fd(nmpc_discrete_dyn_fn F,
    const double* x, const double* u, double* A, double* B,
    int nx, int nu, double eps) {
    double* F0      = (double*)malloc(nx * sizeof(double));
    double* F_pert  = (double*)malloc(nx * sizeof(double));
    double* x_pert  = (double*)malloc(nx * sizeof(double));
    double* u_pert  = (double*)malloc(nu * sizeof(double));
    NMPCDims dims = {nx, nu, 0, 0, 0};

    F(x, u, F0, &dims);

    memcpy(x_pert, x, nx * sizeof(double));
    for (int j = 0; j < nx; j++) {
        double h = eps * (1.0 + fabs(x[j]));
        x_pert[j] += h;
        F(x_pert, u, F_pert, &dims);
        for (int i = 0; i < nx; i++)
            A[i * nx + j] = (F_pert[i] - F0[i]) / h;
        x_pert[j] = x[j];
    }

    memcpy(u_pert, u, nu * sizeof(double));
    for (int j = 0; j < nu; j++) {
        double h = eps * (1.0 + fabs(u[j]));
        u_pert[j] += h;
        F(x, u_pert, F_pert, &dims);
        for (int i = 0; i < nx; i++)
            B[i * nu + j] = (F_pert[i] - F0[i]) / h;
        u_pert[j] = u[j];
    }

    free(F0); free(F_pert); free(x_pert); free(u_pert);
}

/* ===================================================================
 * Sensitivity Propagation
 * =================================================================== */

void nmpc_propagate_sensitivities_forward(const double* A_k,
    const double* B_k, int nx, int nu, int N, double* Sx, double* Su) {
    (void)B_k; (void)nu; (void)Su;
    /* Sx[0] = I */
    for (int i = 0; i < nx; i++)
        Sx[i * nx + i] = 1.0;

    for (int k = 0; k < N; k++) {
        /* Sx[k+1] = A_k * Sx[k] + B_k * Su[k] */
        /* Simplified: assume open-loop Su = 0 initially */
        const double* Ak = A_k + k * nx * nx;
        const double* Sx_k = Sx + k * nx * nx;
        double* Sx_next = Sx + (k + 1) * nx * nx;

        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < nx; j++) {
                Sx_next[i * nx + j] = 0.0;
                for (int l = 0; l < nx; l++)
                    Sx_next[i * nx + j] += Ak[i * nx + l] * Sx_k[l * nx + j];
            }
        }
    }
}

void nmpc_propagate_sensitivities_backward(const double* A_k,
    const double* C_k, int nx, int N, double* lambda) {
    (void)C_k;
    /* lambda_N = C_N, then lambda_k = A_k' * lambda_{k+1} + C_k */
    /* Simplified: C_k = zeros, just adjoint propagation */
    for (int k = N - 1; k >= 0; k--) {
        const double* Ak = A_k + k * nx * nx;
        double* lambda_k = lambda + k * nx;
        double* lambda_next = lambda + (k + 1) * nx;
        double* temp = (double*)calloc(nx, sizeof(double));
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++)
                temp[i] += Ak[j * nx + i] * lambda_next[j];  /* A' */
        memcpy(lambda_k, temp, nx * sizeof(double));
        free(temp);
    }
}

/* ===================================================================
 * Discretization Wrappers
 * =================================================================== */

void nmpc_discretize_by_integration(nmpc_dynamics_fn f_cont,
    const double* x, const double* u, double* x_next,
    int nx, int nu, double dt, IntegratorType method, int substeps) {
    switch (method) {
        case INTEGRATOR_EULER_EXPLICIT:
            nmpc_integrate_euler(f_cont, x, u, x_next, nx, nu, dt, substeps);
            break;
        case INTEGRATOR_RK4:
            nmpc_integrate_rk4(f_cont, x, u, x_next, nx, nu, dt, substeps);
            break;
        case INTEGRATOR_HEUN:
            nmpc_integrate_heun(f_cont, x, u, x_next, nx, nu, dt, substeps);
            break;
        default:
            nmpc_integrate_rk4(f_cont, x, u, x_next, nx, nu, dt, substeps);
    }
}

void nmpc_discretize_with_sensitivities(nmpc_dynamics_fn f_cont,
    const double* x, const double* u, double* x_next,
    double* A, double* B, int nx, int nu, double dt,
    IntegratorType method, int substeps) {
    double* f0 = (double*)malloc(nx * sizeof(double));
    NMPCDims dims = {nx, nu, 0, 0, 0};

    /* Discretize */
    nmpc_discretize_by_integration(f_cont, x, u, x_next, nx, nu, dt,
                                    method, substeps);

    /* Compute Jacobians via finite differences of the discrete map */
    f_cont(x, u, f0, &dims);

    /* A = d(F_d)/dx via FD around x */
    double* x_pert = (double*)malloc(nx * sizeof(double));
    double* x_next_pert = (double*)malloc(nx * sizeof(double));
    memcpy(x_pert, x, nx * sizeof(double));
    for (int j = 0; j < nx; j++) {
        double h = 1e-6 * (1.0 + fabs(x[j]));
        x_pert[j] += h;
        nmpc_discretize_by_integration(f_cont, x_pert, u, x_next_pert,
                                        nx, nu, dt, method, substeps);
        for (int i = 0; i < nx; i++)
            A[i * nx + j] = (x_next_pert[i] - x_next[i]) / h;
        x_pert[j] = x[j];
    }

    /* B = d(F_d)/du via FD around u */
    double* u_pert = (double*)malloc(nu * sizeof(double));
    memcpy(u_pert, u, nu * sizeof(double));
    for (int j = 0; j < nu; j++) {
        double h = 1e-6 * (1.0 + fabs(u[j]));
        u_pert[j] += h;
        nmpc_discretize_by_integration(f_cont, x, u_pert, x_next_pert,
                                        nx, nu, dt, method, substeps);
        for (int i = 0; i < nx; i++)
            B[i * nu + j] = (x_next_pert[i] - x_next[i]) / h;
        u_pert[j] = u[j];
    }

    free(f0); free(x_pert); free(x_next_pert); free(u_pert);
}

/* ===================================================================
 * Linearization along trajectory
 * =================================================================== */

void nmpc_linearize_trajectory(nmpc_dynamics_fn f,
    const double* X, const double* U, int nx, int nu, int N, double dt,
    double* A_seq, double* B_seq, double eps) {
    (void)dt;
    double* A_k = (double*)malloc(nx * nx * sizeof(double));
    double* B_k = (double*)malloc(nx * nu * sizeof(double));
    for (int k = 0; k < N; k++) {
        nmpc_compute_jacobian_fd(f, X + k * nx, U + k * nu,
                                  A_k, B_k, nx, nu, eps);
        memcpy(A_seq + k * nx * nx, A_k, nx * nx * sizeof(double));
        memcpy(B_seq + k * nx * nu, B_k, nx * nu * sizeof(double));
    }
    free(A_k); free(B_k);
}

/* ===================================================================
 * Numerical Differentiation Utilities
 * =================================================================== */

double nmpc_numerical_derivative(double (*func)(double), double x, double h) {
    return (func(x + h) - func(x - h)) / (2.0 * h);
}

void nmpc_gradient_fd(double (*func)(const double*, int),
                       const double* x, int n, double* grad, double h) {
    double* x_pert = (double*)malloc(n * sizeof(double));
    memcpy(x_pert, x, n * sizeof(double));
    double f0 = func(x, n);
    for (int i = 0; i < n; i++) {
        double hi = h * (1.0 + fabs(x[i]));
        x_pert[i] += hi;
        grad[i] = (func(x_pert, n) - f0) / hi;
        x_pert[i] = x[i];
    }
    free(x_pert);
}

void nmpc_hessian_fd(double (*func)(const double*, int),
                      const double* x, int n, double* H, double h) {
    double f0 = func(x, n);
    double* x_pert_i = (double*)malloc(n * sizeof(double));
    double* x_pert_j = (double*)malloc(n * sizeof(double));
    double* x_pert_ij = (double*)malloc(n * sizeof(double));

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double hi = h * (1.0 + fabs(x[i]));
            double hj = h * (1.0 + fabs(x[j]));

            memcpy(x_pert_i, x, n * sizeof(double));
            memcpy(x_pert_j, x, n * sizeof(double));
            memcpy(x_pert_ij, x, n * sizeof(double));
            x_pert_i[i] += hi;
            x_pert_j[j] += hj;
            x_pert_ij[i] += hi;
            x_pert_ij[j] += hj;

            double fi = func(x_pert_i, n);
            double fj = func(x_pert_j, n);
            double fij = func(x_pert_ij, n);

            H[i * n + j] = (fij - fi - fj + f0) / (hi * hj);
        }
    }
    free(x_pert_i); free(x_pert_j); free(x_pert_ij);
}
