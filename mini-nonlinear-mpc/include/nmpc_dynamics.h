#ifndef NMPC_DYNAMICS_H
#define NMPC_DYNAMICS_H

#include "nmpc_core.h"

/*
 * nmpc_dynamics.h -- Nonlinear Dynamics Models and Numerical Integration
 *
 * Methods for simulating and discretizing continuous-time nonlinear systems:
 *   xdot = f(x, u)
 *
 * Runge-Kutta 4 (RK4):
 *   k1 = f(x_n, u_n)
 *   k2 = f(x_n + h*k1/2, u_n)
 *   k3 = f(x_n + h*k2/2, u_n)
 *   k4 = f(x_n + h*k3, u_n)
 *   x_{n+1} = x_n + h*(k1 + 2*k2 + 2*k3 + k4)/6
 *
 * Ref: Hairer, Noersett, Wanner -- Solving ODE I (1993)
 */

typedef enum {
    INTEGRATOR_EULER_EXPLICIT = 0,
    INTEGRATOR_RK4            = 1,
    INTEGRATOR_HEUN           = 2,
    INTEGRATOR_EULER_IMPLICIT = 3,
    INTEGRATOR_RK4_IMPLICIT   = 4
} IntegratorType;

typedef struct {
    IntegratorType type;
    double dt;
    int substeps;
    double newton_tol;
    int max_newton_iters;
} IntegratorConfig;

typedef struct {
    nmpc_dynamics_fn f;
    int nx, nu;
    double* x_scale;
    double* u_scale;
} ContinuousSystem;

typedef struct {
    nmpc_discrete_dyn_fn F;
    double dt;
} DiscreteSystem;

typedef struct {
    double* A;  /* df/dx [nx*nx] */
    double* B;  /* df/du [nx*nu] */
} LinearizedDynamics;

/* --- Explicit Integration --- */
void nmpc_integrate_rk4(nmpc_dynamics_fn f, const double* x, const double* u,
    double* xnext, int nx, int nu, double dt, int substeps);
void nmpc_integrate_euler(nmpc_dynamics_fn f, const double* x, const double* u,
    double* xnext, int nx, int nu, double dt, int substeps);
void nmpc_integrate_heun(nmpc_dynamics_fn f, const double* x, const double* u,
    double* xnext, int nx, int nu, double dt, int substeps);

/* --- Implicit Integration --- */
void nmpc_integrate_implicit_euler(nmpc_dynamics_fn f, const double* x,
    const double* u, double* xnext, int nx, int nu, double dt,
    double tol, int max_iter);
void nmpc_integrate_implicit_midpoint(nmpc_dynamics_fn f, const double* x,
    const double* u, double* xnext, int nx, int nu, double dt,
    double tol, int max_iter);

/* --- Trajectory Simulation --- */
void nmpc_simulate_trajectory(nmpc_dynamics_fn f, const double* x0,
    const double* U, double* X, int nx, int nu, int N, double dt,
    IntegratorType method);
void nmpc_simulate_trajectory_with_substeps(nmpc_dynamics_fn f,
    const double* x0, const double* U, double* X,
    int nx, int nu, int N, double dt, int substeps);

/* --- Jacobian Computation (Finite Differences) --- */
void nmpc_compute_jacobian_fd(nmpc_dynamics_fn f, const double* x,
    const double* u, double* A, double* B, int nx, int nu, double eps);
void nmpc_compute_discrete_jacobian_fd(nmpc_discrete_dyn_fn F,
    const double* x, const double* u, double* A, double* B,
    int nx, int nu, double eps);
void nmpc_compute_jacobian_analytic(nmpc_dynamics_fn f,
    nmpc_dynamics_fn dfdx, nmpc_dynamics_fn dfdu,
    const double* x, const double* u, double* A, double* B,
    int nx, int nu);

/* --- Sensitivity Propagation --- */
void nmpc_propagate_sensitivities_forward(const double* A_k, const double* B_k,
    int nx, int nu, int N, double* Sx, double* Su);
void nmpc_propagate_sensitivities_backward(const double* A_k,
    const double* C_k, int nx, int N, double* lambda);

/* --- Discretization --- */
void nmpc_discretize_by_integration(nmpc_dynamics_fn f_cont,
    const double* x, const double* u, double* x_next,
    int nx, int nu, double dt, IntegratorType method, int substeps);
void nmpc_discretize_with_sensitivities(nmpc_dynamics_fn f_cont,
    const double* x, const double* u, double* x_next,
    double* A, double* B, int nx, int nu, double dt,
    IntegratorType method, int substeps);

/* --- Multiple Shooting --- */
typedef struct {
    double* Xk;       /* shooting nodes [nx*(N+1)] */
    double* Uk;       /* controls at nodes [nu*N] */
    double* defects;  /* continuity gaps [nx*N] */
    int N; int nx; int nu;
} MultipleShootingData;

MultipleShootingData* nmpc_ms_create(int nx, int nu, int N);
void nmpc_ms_free(MultipleShootingData* ms);
void nmpc_ms_compute_defects(const MultipleShootingData* ms,
    nmpc_dynamics_fn f, double dt, const double* U,
    double* defects);
void nmpc_ms_compute_defect_jacobians(const MultipleShootingData* ms,
    nmpc_dynamics_fn f, double dt, const double* X, const double* U,
    double* A_all, double* B_all);

/* --- Collocation --- */
typedef enum {
    COLLOC_RADAU_IIA = 0,
    COLLOC_GAUSS_LEGENDRE = 1,
    COLLOC_LOBATTO_IIIA = 2
} CollocationMethod;

typedef struct {
    int N; int nx; int nu; int d;  /* d = collocation degree */
    double* C;    /* collocation points */
    double* A_mat; /* Butcher tableau A */
    double* B_vec; /* Butcher tableau b */
} CollocationScheme;

void nmpc_collocation_create_scheme(CollocationMethod method, int degree,
    CollocationScheme* scheme);
void nmpc_collocation_free_scheme(CollocationScheme* scheme);
void nmpc_collocation_discretize(const CollocationScheme* scheme,
    nmpc_dynamics_fn f, const double* x0, const double* U,
    double* X, int N);

/* --- Numerical Differentiation Utilities --- */
double nmpc_numerical_derivative(double (*func)(double), double x, double h);
void nmpc_gradient_fd(double (*func)(const double*, int),
    const double* x, int n, double* grad, double h);
void nmpc_hessian_fd(double (*func)(const double*, int),
    const double* x, int n, double* H, double h);

/* --- Linearization along trajectory --- */
void nmpc_linearize_trajectory(nmpc_dynamics_fn f,
    const double* X, const double* U, int nx, int nu, int N, double dt,
    double* A_seq, double* B_seq, double eps);

#endif /* NMPC_DYNAMICS_H */
