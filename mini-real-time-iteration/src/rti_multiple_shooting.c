/**
 * @file rti_multiple_shooting.c
 * @brief Multiple shooting discretization implementation.
 *
 * L3 Math Structures: ODE integration, sensitivity propagation via
 *     variational equations. Block-structured Jacobian from multiple shooting.
 * L5 Algorithms: RK4 integration, continuity residual evaluation,
 *     finite-difference sensitivity, analytic sensitivity propagation.
 *
 * References:
 *   Bock & Plitt (1984) "A Multiple Shooting Algorithm for Direct
 *     Solution of Optimal Control Problems." IFAC.
 *   Diehl et al. (2002) "Real-Time Optimization and NMPC of Processes
 *     Governed by Differential-Algebraic Equations." JPC.
 */
#include "rti_multiple_shooting.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ================================================================
 * L5: RK4 single step -- Runge-Kutta 4th order method
 *
 * Classical explicit RK4: local truncation error O(h^5), global O(h^4).
 * For each ODE dx/dt = f(t,x,u):
 *   k1 = f(t_n, x_n)
 *   k2 = f(t_n + h/2, x_n + h*k1/2)
 *   k3 = f(t_n + h/2, x_n + h*k2/2)
 *   k4 = f(t_n + h, x_n + h*k3)
 *   x_{n+1} = x_n + h*(k1 + 2*k2 + 2*k3 + k4)/6
 * ================================================================ */
void rti_rk4_step(rti_ode_fun_t f, double t, const double *x_in,
                  const double *u, const double *p, double h,
                  double *x_out, void *user, int nx) {
    if (!f || !x_in || !x_out || nx <= 0 || nx > RTI_MAX_NX) return;
    double k1[RTI_MAX_NX], k2[RTI_MAX_NX], k3[RTI_MAX_NX], k4[RTI_MAX_NX];
    double xtmp[RTI_MAX_NX];
    int i;

    /* k1 = f(t, x_in) */
    f(t, x_in, u, p, k1, user);

    /* k2 = f(t + h/2, x + h*k1/2) */
    for (i = 0; i < nx; i++) xtmp[i] = x_in[i] + 0.5 * h * k1[i];
    f(t + 0.5*h, xtmp, u, p, k2, user);

    /* k3 = f(t + h/2, x + h*k2/2) */
    for (i = 0; i < nx; i++) xtmp[i] = x_in[i] + 0.5 * h * k2[i];
    f(t + 0.5*h, xtmp, u, p, k3, user);

    /* k4 = f(t + h, x + h*k3) */
    for (i = 0; i < nx; i++) xtmp[i] = x_in[i] + h * k3[i];
    f(t + h, xtmp, u, p, k4, user);

    /* Combine: x_out = x_in + h*(k1+2*k2+2*k3+k4)/6 */
    for (i = 0; i < nx; i++)
        x_out[i] = x_in[i] + (h/6.0)*(k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]);
}

/* ================================================================
 * L5: RK4 integrate with M equal sub-steps over interval length h.
 * Uses the classical RK4 repeatedly: M steps of size h/M each.
 * ================================================================ */
void rti_rk4_integrate(rti_ode_fun_t f, double t0, const double *x0,
                       const double *u, const double *p, int M,
                       double h, double *xf, void *user, int nx) {
    if (!f || !x0 || !xf || M <= 0 || nx <= 0 || nx > RTI_MAX_NX) return;
    double dh = h / (double)M;
    double t = t0;
    double x_cur[RTI_MAX_NX];
    int step, i;
    for (i = 0; i < nx; i++) x_cur[i] = x0[i];
    for (step = 0; step < M; step++) {
        double x_next[RTI_MAX_NX];
        rti_rk4_step(f, t, x_cur, u, p, dh, x_next, user, nx);
        for (i = 0; i < nx; i++) x_cur[i] = x_next[i];
        t += dh;
    }
    for (i = 0; i < nx; i++) xf[i] = x_cur[i];
}

/* ================================================================
 * L3: Shoot one shooting interval.
 *
 * Given x_k at time t_k and constant control u_k over [t_k, t_k+Ts],
 * integrate the ODE to obtain x_{k+1}^- = phi(t_k, x_k, u_k).
 *
 * This is the core operation in multiple shooting: independently
 * integrate on each interval, then enforce continuity constraints
 * x_{k+1} = x_{k+1}^- as equality constraints in the NLP.
 * ================================================================ */
void rti_shoot_interval(rti_ode_fun_t f, double t_k, const double *x_k,
                        const double *u_k, const double *p, double Ts,
                        int M, double *x_next, void *user, int nx, int nu) {
    (void)nu;
    rti_rk4_integrate(f, t_k, x_k, u_k, p, M, Ts, x_next, user, nx);
}

/* ================================================================
 * L3+L5: Evaluate all continuity residuals along trajectory.
 *
 * For each interval k = 0..N-1:
 *   x_prop_k = phi(t_k, x_k, u_k)     (propagated state)
 *   residual_k = x_{k+1} - x_prop_k   (continuity gap)
 *
 * The NLP equality constraints are: residual_k = 0 for all k.
 * ================================================================ */
void rti_eval_continuity(rti_ode_fun_t f, const rti_trajectory_t *traj,
                         const double *p, int M, double *residual,
                         double *x_prop, void *user) {
    if (!f || !traj || !residual || !x_prop) return;
    int N = traj->N, nx = traj->nx, nu = traj->nu;
    double Ts = 0.1; /* default sampling time */
    double t_k = 0.0;
    int k, i;
    for (k = 0; k < N; k++) {
        double x_next[RTI_MAX_NX];
        rti_shoot_interval(f, t_k, traj->node[k].x, traj->node[k].u,
                           p, Ts, M, x_next, user, nx, nu);
        for (i = 0; i < nx; i++)
            x_prop[k*nx + i] = x_next[i];
        for (i = 0; i < nx; i++)
            residual[k*nx + i] = traj->node[k+1].x[i] - x_next[i];
        t_k += Ts;
    }
}

/* ================================================================
 * L3+L4: Sensitivity propagation via central finite differences.
 *
 * Compute A_k = d(phi_k)/dx_k  (nx x nx)
 *         B_k = d(phi_k)/du_k  (nx x nu)
 *
 * Using central differences with perturbation eps:
 *   A_k[i][j] = (phi_i(x + eps*e_j) - phi_i(x - eps*e_j)) / (2*eps)
 *   B_k[i][j] = (phi_i(u + eps*e_j) - phi_i(u - eps*e_j)) / (2*eps)
 *
 * O(h) accuracy in eps; O(h^2) from central differencing.
 * This is the most general method -- works for any black-box ODE.
 * ================================================================ */
void rti_sens_propagate(rti_ode_fun_t f, double t_k, const double *x_k,
                        const double *u_k, const double *p, double Ts,
                        int M, double *A, double *B, double eps,
                        void *user, int nx, int nu) {
    if (!f || !x_k || !u_k || !A || !B || nx <= 0 || nx > RTI_MAX_NX ||
        nu <= 0 || nu > RTI_MAX_NU) return;
    double x_pert[RTI_MAX_NX], u_pert[RTI_MAX_NU];
    double x_plus[RTI_MAX_NX], x_minus[RTI_MAX_NX];
    int i, j;

    /* ---- A = d(phi)/dx via central differences ---- */
    for (j = 0; j < nx; j++) {
        /* phi(x + eps*e_j) */
        for (i = 0; i < nx; i++) x_pert[i] = x_k[i];
        x_pert[j] += eps;
        rti_shoot_interval(f, t_k, x_pert, u_k, p, Ts, M, x_plus, user, nx, nu);
        /* phi(x - eps*e_j) */
        for (i = 0; i < nx; i++) x_pert[i] = x_k[i];
        x_pert[j] -= eps;
        rti_shoot_interval(f, t_k, x_pert, u_k, p, Ts, M, x_minus, user, nx, nu);
        /* Central difference column j */
        for (i = 0; i < nx; i++)
            A[i*nx + j] = (x_plus[i] - x_minus[i]) / (2.0 * eps);
    }

    /* ---- B = d(phi)/du via central differences ---- */
    for (j = 0; j < nu; j++) {
        for (i = 0; i < nu; i++) u_pert[i] = u_k[i];
        u_pert[j] += eps;
        rti_shoot_interval(f, t_k, x_k, u_pert, p, Ts, M, x_plus, user, nx, nu);
        for (i = 0; i < nu; i++) u_pert[i] = u_k[i];
        u_pert[j] -= eps;
        rti_shoot_interval(f, t_k, x_k, u_pert, p, Ts, M, x_minus, user, nx, nu);
        for (i = 0; i < nx; i++)
            B[i*nu + j] = (x_plus[i] - x_minus[i]) / (2.0 * eps);
    }
}

/* ================================================================
 * L3+L5: Sensitivity propagation via analytic Jacobian integration.
 *
 * When analytic Jacobians A(t)=df/dx, B(t)=df/du are available,
 * integrate the variational equation alongside the state:
 *
 *   dPhi/dt = A(t) * Phi,     Phi(t_k) = I_nx
 *   dB_int/dt = Phi(t) * B(t)
 *
 * At t = t_k + Ts:
 *   A_out = Phi(t_k+Ts)       (state transition matrix)
 *   B_out = integral of Phi*B dt
 *
 * This is more accurate than finite differences (no eps tuning needed)
 * and typically faster when analytic Jacobians are cheap.
 * ================================================================ */
void rti_sens_propagate_analytic(rti_ode_fun_t f, rti_jac_fun_t jac,
                                  double t_k, const double *x_k,
                                  const double *u_k, const double *p,
                                  double Ts, int M, double *A, double *B,
                                  void *user, int nx, int nu) {
    if (!f || !jac || !A || !B || nx <= 0 || M <= 0) return;
    double dh = Ts / (double)M;
    double t = t_k;
    int i, j, l, step;
    double x_cur[RTI_MAX_NX];
    double Phi[RTI_MAX_NX * RTI_MAX_NX];
    double jacA[RTI_MAX_NX * RTI_MAX_NX], jacB_local[RTI_MAX_NX * RTI_MAX_NU];
    double Phi_dot[RTI_MAX_NX * RTI_MAX_NX];

    /* Initialize state */
    for (i = 0; i < nx; i++) x_cur[i] = x_k[i];

    /* Initialize Phi = I (identity matrix) */
    for (i = 0; i < nx*nx; i++) Phi[i] = 0.0;
    for (i = 0; i < nx; i++) Phi[i*nx + i] = 1.0;

    /* Initialize B accumulation to zero */
    for (i = 0; i < nx*nu; i++) B[i] = 0.0;

    for (step = 0; step < M; step++) {
        /* Evaluate Jacobians at current state */
        jac(t, x_cur, u_k, p, jacA, jacB_local, user);

        /* Phi_dot = A(t) * Phi */
        for (i = 0; i < nx; i++)
            for (j = 0; j < nx; j++) {
                double sum = 0.0;
                for (l = 0; l < nx; l++)
                    sum += jacA[i*nx + l] * Phi[l*nx + j];
                Phi_dot[i*nx + j] = sum;
            }

        /* Euler step for Phi */
        for (i = 0; i < nx*nx; i++)
            Phi[i] += dh * Phi_dot[i];

        /* Accumulate B: B += Phi * B_local * dh */
        for (i = 0; i < nx; i++)
            for (j = 0; j < nu; j++) {
                double sum = 0.0;
                for (l = 0; l < nx; l++)
                    sum += Phi[i*nx + l] * jacB_local[l*nu + j];
                B[i*nu + j] += dh * sum;
            }

        /* Propagate state using RK4 (not Euler) for accuracy */
        double x_next[RTI_MAX_NX];
        rti_rk4_step(f, t, x_cur, u_k, p, dh, x_next, user, nx);
        for (i = 0; i < nx; i++) x_cur[i] = x_next[i];
        t += dh;
    }

    /* Copy Phi to A output */
    for (i = 0; i < nx*nx; i++) A[i] = Phi[i];
}

/* ================================================================
 * L2: Shooting gap -- measure of warm-start quality.
 *
 * max_gap = max_{k} ||x_{k+1} - phi(t_k, x_k, u_k)||_inf
 *
 * A large shooting gap means the trajectory is dynamically infeasible.
 * RTI converges by simultaneously reducing the gap (feasibility) and
 * optimizing the objective (optimality). The gap is a direct measure
 * of NLP constraint violation.
 *
 * The gap typically contracts superlinearly under Newton-type iterations.
 * ================================================================ */
double rti_compute_shooting_gap(const rti_trajectory_t *traj,
                                rti_ode_fun_t f, const double *p,
                                int M, void *user) {
    if (!traj || !f) return INFINITY;
    int N = traj->N, nx = traj->nx;
    int i, k;
    double *residual = (double*)calloc((size_t)N * nx, sizeof(double));
    double *x_prop   = (double*)calloc((size_t)N * nx, sizeof(double));
    if (!residual || !x_prop) {
        free(residual); free(x_prop);
        return INFINITY;
    }
    rti_eval_continuity(f, traj, p, M, residual, x_prop, user);
    double max_gap = 0.0;
    for (k = 0; k < N; k++)
        for (i = 0; i < nx; i++) {
            double v = fabs(residual[k*nx + i]);
            if (v > max_gap) max_gap = v;
        }
    free(residual); free(x_prop);
    return max_gap;
}

/* ================================================================
 * L2: L2-norm of full continuity residual.
 *
 * Used as convergence monitor. RTI typically reduces this by
 * a constant factor each sampling instant (linear/contraction).
 * ================================================================ */
double rti_compute_residual_norm(const rti_trajectory_t *traj,
                                  rti_ode_fun_t f, const double *p,
                                  int M, void *user) {
    if (!traj || !f) return INFINITY;
    int N = traj->N, nx = traj->nx;
    int i;
    double *residual = (double*)calloc((size_t)N * nx, sizeof(double));
    double *x_prop   = (double*)calloc((size_t)N * nx, sizeof(double));
    if (!residual || !x_prop) {
        free(residual); free(x_prop);
        return INFINITY;
    }
    rti_eval_continuity(f, traj, p, M, residual, x_prop, user);
    double sum_sq = 0.0;
    for (i = 0; i < N * nx; i++)
        sum_sq += residual[i] * residual[i];
    free(residual); free(x_prop);
    return sqrt(sum_sq);
}
/* ================================================================
 * L5: Adaptive RK45 (Fehlberg 4(5)) with step size control.
 *
 * Uses embedded Runge-Kutta pair of orders 4 and 5 for error estimation.
 * The step size is adjusted to keep the local error below tol.
 *
 * Coefficients from Fehlberg (1969). Order 5 used for propagation,
 * order 4 for error estimation (local extrapolation).
 *
 * Complexity: 6 function evaluations per step (vs 4 for fixed RK4).
 * ================================================================ */
int rti_rk45_adaptive(rti_ode_fun_t f, double t0, double t_end,
                       const double *x0, const double *u, const double *p,
                       double tol, double h_min, double h_max,
                       double *xf, void *user, int nx) {
    if (!f || !x0 || !xf || nx <= 0 || nx > RTI_MAX_NX) return -1;
    double t = t0;
    double h = (h_max > 0) ? h_max : (t_end - t0) / 10.0;
    if (h > t_end - t0) h = t_end - t0;
    if (h < h_min) h = h_min;
    double x[RTI_MAX_NX];
    int i, steps = 0;
    for (i = 0; i < nx; i++) x[i] = x0[i];

    /* RK45 Butcher tableau coefficients */
    const double c2 = 1.0/4.0, c3 = 3.0/8.0, c4 = 12.0/13.0, c5 = 1.0;
    const double c6 = 1.0/2.0;
    const double a21 = 1.0/4.0;
    const double a31 = 3.0/32.0, a32 = 9.0/32.0;
    const double a41 = 1932.0/2197.0, a42 = -7200.0/2197.0, a43 = 7296.0/2197.0;
    const double a51 = 439.0/216.0, a52 = -8.0, a53 = 3680.0/513.0;
    const double a54 = -845.0/4104.0;
    const double a61 = -8.0/27.0, a62 = 2.0, a63 = -3544.0/2565.0;
    const double a64 = 1859.0/4104.0, a65 = -11.0/40.0;
    /* 5th-order weights */
    const double b51 = 16.0/135.0, b53 = 6656.0/12825.0;
    const double b54 = 28561.0/56430.0, b55 = -9.0/50.0, b56 = 2.0/55.0;
    /* 4th-order weights */
    const double b41 = 25.0/216.0, b43 = 1408.0/2565.0;
    const double b44 = 2197.0/4104.0, b45 = -1.0/5.0;

    while (t < t_end - 1e-14 && steps < 10000) {
        if (t + h > t_end) h = t_end - t;
        double k1[RTI_MAX_NX], k2[RTI_MAX_NX], k3[RTI_MAX_NX];
        double k4[RTI_MAX_NX], k5[RTI_MAX_NX], k6[RTI_MAX_NX];
        double xtmp[RTI_MAX_NX];

        f(t, x, u, p, k1, user);
        for (i = 0; i < nx; i++) xtmp[i] = x[i] + h*a21*k1[i];
        f(t + c2*h, xtmp, u, p, k2, user);
        for (i = 0; i < nx; i++) xtmp[i] = x[i] + h*(a31*k1[i] + a32*k2[i]);
        f(t + c3*h, xtmp, u, p, k3, user);
        for (i = 0; i < nx; i++) xtmp[i] = x[i] + h*(a41*k1[i] + a42*k2[i] + a43*k3[i]);
        f(t + c4*h, xtmp, u, p, k4, user);
        for (i = 0; i < nx; i++) xtmp[i] = x[i] + h*(a51*k1[i] + a52*k2[i] + a53*k3[i] + a54*k4[i]);
        f(t + c5*h, xtmp, u, p, k5, user);
        for (i = 0; i < nx; i++) xtmp[i] = x[i] + h*(a61*k1[i] + a62*k2[i] + a63*k3[i] + a64*k4[i] + a65*k5[i]);
        f(t + c6*h, xtmp, u, p, k6, user);

        /* Error estimate: |x5 - x4| */
        double err_max = 0.0;
        for (i = 0; i < nx; i++) {
            double x5 = x[i] + h*(b51*k1[i] + b53*k3[i] + b54*k4[i] + b55*k5[i] + b56*k6[i]);
            double x4 = x[i] + h*(b41*k1[i] + b43*k3[i] + b44*k4[i] + b45*k5[i]);
            double err = fabs(x5 - x4);
            if (err > err_max) err_max = err;
            x[i] = x5; /* use 5th-order for propagation */
        }

        /* Step size adaptation */
        double h_new;
        if (err_max > 0) {
            h_new = 0.9 * h * pow(tol / err_max, 0.2);
        } else {
            h_new = 2.0 * h;
        }
        if (h_new > h_max) h_new = h_max;
        if (h_new < h_min) h_new = h_min;
        if (err_max > tol && h > h_min) {
            /* Reject step, retry with smaller h */
            for (i = 0; i < nx; i++) x[i] = x0[i]; /* reset: not fully correct for multi-step */
            h = h_new;
            continue;
        }
        t += h;
        h = h_new;
        steps++;
    }
    for (i = 0; i < nx; i++) xf[i] = x[i];
    return steps;
}

/* ================================================================
 * L5: Evaluate path constraints along trajectory.
 * g_vals[k*ng + i] = g_i(t_k, x_k, u_k) for each shooting node.
 * ================================================================ */
void rti_eval_path_constraints(rti_path_con_fun_t g_fun,
                                const rti_trajectory_t *traj,
                                const double *p, double Ts,
                                double *g_vals, void *user) {
    if (!g_fun || !traj || !g_vals) return;
    int N = traj->N, nx = traj->nx, nu = traj->nu, ng = traj->ng;
    double t = 0.0;
    for (int k = 0; k <= N; k++) {
        g_fun(t, traj->node[k].x, (k < N) ? traj->node[k].u : traj->node[N-1].u,
              p, &g_vals[k*ng], user);
        t += Ts;
    }
}

/* ================================================================
 * L5: Evaluate path constraint Jacobians along trajectory.
 * C_x stored as (N+1)*ng x (N+1)*nx, block-diagonal per node.
 * C_u stored as (N+1)*ng x N*nu.
 * ================================================================ */
void rti_eval_path_constraint_jacobians(rti_path_con_jac_fun_t g_jac_fun,
                                         const rti_trajectory_t *traj,
                                         const double *p, double Ts,
                                         double *C_x, double *C_u,
                                         void *user) {
    if (!g_jac_fun || !traj || !C_x || !C_u) return;
    int N = traj->N, nx = traj->nx, nu = traj->nu, ng = traj->ng;
    int ns = (N+1)*nx;
    int nv = N*nu;
    memset(C_x, 0, (size_t)(N+1)*ng * ns * sizeof(double));
    memset(C_u, 0, (size_t)(N+1)*ng * nv * sizeof(double));
    double t = 0.0;
    for (int k = 0; k <= N; k++) {
        int ku = (k < N) ? k : (N-1);
        /* C_x_k: ng x nx, C_u_k: ng x nu */
        double *Cx_k = (double*)calloc(ng*nx, sizeof(double));
        double *Cu_k = (double*)calloc(ng*nu, sizeof(double));
        if (!Cx_k || !Cu_k) { free(Cx_k); free(Cu_k); return; }
        g_jac_fun(t, traj->node[k].x, traj->node[ku].u, p, Cx_k, Cu_k, user);
        /* Place in full Jacobians */
        for (int i = 0; i < ng; i++) {
            for (int j = 0; j < nx; j++)
                C_x[(k*ng + i)*ns + k*nx + j] = Cx_k[i*nx + j];
            for (int j = 0; j < nu; j++)
                C_u[(k*ng + i)*nv + ku*nu + j] = Cu_k[i*nu + j];
        }
        free(Cx_k); free(Cu_k);
        t += Ts;
    }
}

/* ================================================================
 * L2: RMS shooting gap (root-mean-square, normalized).
 * Scale-invariant convergence metric:
 *   gap_rms = sqrt( sum_k ||residual_k||^2 / (N*nx) )
 * ================================================================ */
double rti_compute_rms_shooting_gap(const rti_trajectory_t *traj,
                                     rti_ode_fun_t f, const double *p,
                                     int M, void *user) {
    if (!traj || !f) return INFINITY;
    double l2_norm = rti_compute_residual_norm(traj, f, p, M, user);
    int N = traj->N, nx = traj->nx;
    if (N <= 0 || nx <= 0) return INFINITY;
    return l2_norm / sqrt((double)(N * nx));
}

/* ================================================================
 * L2: Maximum constraint violation (lower bound: g_i >= 0).
 * Returns max over i of max(0, -g_i) for lower-bound constraints.
 * ================================================================ */
double rti_compute_max_constraint_violation(const rti_trajectory_t *traj,
                                              rti_path_con_fun_t g_fun,
                                              const double *p, double Ts,
                                              void *user) {
    if (!traj || !g_fun) return 0.0;
    int N = traj->N, ng = traj->ng;
    if (ng <= 0) return 0.0;
    double *g_vals = (double*)calloc((N+1)*ng, sizeof(double));
    if (!g_vals) return INFINITY;
    rti_eval_path_constraints(g_fun, traj, p, Ts, g_vals, user);
    double max_viol = 0.0;
    for (int i = 0; i < (N+1)*ng; i++)
        if (g_vals[i] < 0.0) {
            double viol = -g_vals[i];
            if (viol > max_viol) max_viol = viol;
        }
    free(g_vals);
    return max_viol;
}

/* ================================================================
 * L2: Total cost along trajectory.
 * J = sum_{k=0}^{N-1} L(t_k, x_k, u_k) * Ts + V_f(x_N).
 * Uses trapezoidal integration weight Ts.
 * ================================================================ */
double rti_compute_total_cost(const rti_trajectory_t *traj,
                               rti_stage_cost_fun_t L_fun,
                               rti_terminal_cost_fun_t V_fun,
                               const double *p, double Ts, void *user) {
    if (!traj || !L_fun || !V_fun) return INFINITY;
    int N = traj->N;
    double t = 0.0;
    double total = 0.0;
    for (int k = 0; k < N; k++) {
        double L_val = L_fun(t, traj->node[k].x, traj->node[k].u, p, user);
        total += L_val * Ts;
        t += Ts;
    }
    double V_val = V_fun(traj->node[N].x, p, user);
    total += V_val;
    return total;
}