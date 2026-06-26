/**
 * @file rti_multiple_shooting.h
 * @brief Multiple shooting discretization for RTI-NMPC.
 *
 * Reference: Bock & Plitt (1984), Diehl et al. (2002, 2005).
 *
 * L3 Math Structures: Multiple shooting partitions the horizon into N
 *   intervals with independent ODE integration per interval. Continuity
 *   constraints x_{k+1} = phi(t_k, x_k, u_k) form the NLP equalities.
 *   Sensitivity propagation computes A_k = d(phi)/dx, B_k = d(phi)/du.
 *
 * L5 Algorithms: RK4 integration, continuity residual evaluation,
 *   finite-difference sensitivity, analytic variational equation
 *   integration, shooting gap computation.
 *
 * L2 Concepts: Shooting gap as warm-start quality metric.
 */
#ifndef RTI_MULTIPLE_SHOOTING_H
#define RTI_MULTIPLE_SHOOTING_H
#include "rti_types.h"

/* ---- Nonlinear system model callbacks (L3 user-defined dynamics) ---- */

/** ODE right-hand side: dx/dt = f(t, x, u, p).
 *  @param t     current time
 *  @param x     state vector [nx]
 *  @param u     control vector [nu]
 *  @param p     parameter vector (user-defined)
 *  @param xdot  output: time derivative [nx]
 *  @param user  user data pointer */
typedef void (*rti_ode_fun_t)(double t, const double *x, const double *u,
                               const double *p, double *xdot, void *user);

/** Analytic Jacobian: A=df/dx, B=df/du.
 *  Used in variational equation integration for sensitivity propagation. */
typedef void (*rti_jac_fun_t)(double t, const double *x, const double *u,
                               const double *p, double *A, double *B, void *user);

/** Path constraint: g(t, x, u, p) >= 0 (element-wise).
 *  Evaluated at each shooting node. */
typedef void (*rti_path_con_fun_t)(double t, const double *x, const double *u,
                                    const double *p, double *g, void *user);

/** Path constraint Jacobian: Cx = dg/dx, Cu = dg/du. */
typedef void (*rti_path_con_jac_fun_t)(double t, const double *x, const double *u,
                                        const double *p, double *Cx, double *Cu,
                                        void *user);

/** Terminal constraint: g_N(x_N) >= 0 (element-wise). */
typedef void (*rti_terminal_con_fun_t)(const double *x, const double *p,
                                        double *gN, void *user);

/** Terminal constraint Jacobian: d(g_N)/dx. */
typedef void (*rti_terminal_con_jac_fun_t)(const double *x, const double *p,
                                            double *CxN, void *user);

/** Stage cost: L(t, x, u, p) >= 0. Returns scalar. */
typedef double (*rti_stage_cost_fun_t)(double t, const double *x,
                                        const double *u, const double *p,
                                        void *user);

/** Terminal cost: V_f(x, p) >= 0. Returns scalar. */
typedef double (*rti_terminal_cost_fun_t)(const double *x, const double *p,
                                           void *user);

/* ---- Numerical integration (L5) ---- */

/** RK4 single step. Local truncation error O(h^5).
 *  @param f      ODE RHS callback
 *  @param t      current time
 *  @param x_in   state at t [nx]
 *  @param u      control (constant over step) [nu]
 *  @param p      parameters
 *  @param h      step size
 *  @param x_out  state at t+h [nx]
 *  @param user   user data
 *  @param nx     state dimension */
void rti_rk4_step(rti_ode_fun_t f, double t, const double *x_in,
                  const double *u, const double *p, double h,
                  double *x_out, void *user, int nx);

/** RK4 integration with M equal sub-steps.
 *  @param f   ODE RHS
 *  @param t0  start time
 *  @param x0  initial state [nx]
 *  @param u   constant control [nu]
 *  @param p   parameters
 *  @param M   number of sub-steps
 *  @param h   total interval length
 *  @param xf  final state [nx]
 *  @param user user data
 *  @param nx  state dimension */
void rti_rk4_integrate(rti_ode_fun_t f, double t0, const double *x0,
                       const double *u, const double *p, int M,
                       double h, double *xf, void *user, int nx);

/** Adaptive RK4 (RK4(5) pair) with error control.
 *  Uses Fehlberg 4(5) embedded pair for step size adaptation.
 *  @return number of steps taken, -1 on failure */
int rti_rk45_adaptive(rti_ode_fun_t f, double t0, double t_end,
                       const double *x0, const double *u, const double *p,
                       double tol, double h_min, double h_max,
                       double *xf, void *user, int nx);

/* ---- Multiple shooting core (L3) ---- */

/** Shoot one interval: x_next = phi(t_k, x_k, u_k).
 *  Integrates ODE over [t_k, t_k+Ts] using M sub-steps. */
void rti_shoot_interval(rti_ode_fun_t f, double t_k, const double *x_k,
                        const double *u_k, const double *p, double Ts,
                        int M, double *x_next, void *user, int nx, int nu);

/** Evaluate continuity residuals along full trajectory.
 *  residual[k*nx+i] = x_{k+1}[i] - phi_i(t_k, x_k, u_k)
 *  x_prop stores the propagated states for Jacobian computation. */
void rti_eval_continuity(rti_ode_fun_t f, const rti_trajectory_t *traj,
                         const double *p, int M, double *residual,
                         double *x_prop, void *user);

/* ---- Sensitivity propagation (L3+L4) ---- */

/** Sensitivity via central finite differences.
 *  A[i][j] = d(phi_i)/dx_j,  B[i][j] = d(phi_i)/du_j.
 *  O(eps^2) accuracy. Requires 2*(nx+nu) ODE integrations. */
void rti_sens_propagate(rti_ode_fun_t f, double t_k, const double *x_k,
                        const double *u_k, const double *p, double Ts,
                        int M, double *A, double *B, double eps,
                        void *user, int nx, int nu);

/** Sensitivity via analytic Jacobian integration.
 *  Integrates variational equation dPhi/dt = A(t)*Phi alongside state.
 *  More accurate than finite differences when analytic Jacobians available. */
void rti_sens_propagate_analytic(rti_ode_fun_t f, rti_jac_fun_t jac,
                                  double t_k, const double *x_k,
                                  const double *u_k, const double *p,
                                  double Ts, int M, double *A, double *B,
                                  void *user, int nx, int nu);

/** Evaluate path constraint values along trajectory.
 *  g_vals[k*ng + i] = g_i(t_k, x_k, u_k). */
void rti_eval_path_constraints(rti_path_con_fun_t g_fun,
                                const rti_trajectory_t *traj,
                                const double *p, double Ts,
                                double *g_vals, void *user);

/** Compute path constraint Jacobians along trajectory.
 *  C_x and C_u are stored row-wise per shooting node. */
void rti_eval_path_constraint_jacobians(rti_path_con_jac_fun_t g_jac_fun,
                                         const rti_trajectory_t *traj,
                                         const double *p, double Ts,
                                         double *C_x, double *C_u,
                                         void *user);

/* ---- Shooting gap and infeasibility (L2) ---- */

/** Maximum infinity-norm shooting gap.
 *  Returns 0 for dynamically feasible trajectories. */
double rti_compute_shooting_gap(const rti_trajectory_t *traj,
                                rti_ode_fun_t f, const double *p,
                                int M, void *user);

/** L2 norm of full continuity residual.
 *  Convergence monitor for SQP/RTI iterations. */
double rti_compute_residual_norm(const rti_trajectory_t *traj,
                                  rti_ode_fun_t f, const double *p,
                                  int M, void *user);

/** RMS shooting gap (normalized by sqrt(N*nx)).
 *  Scale-invariant convergence metric. */
double rti_compute_rms_shooting_gap(const rti_trajectory_t *traj,
                                     rti_ode_fun_t f, const double *p,
                                     int M, void *user);

/** Maximum constraint violation along trajectory.
 *  Returns max(g_i, 0) for lower-bound constraints g_i >= 0. */
double rti_compute_max_constraint_violation(const rti_trajectory_t *traj,
                                              rti_path_con_fun_t g_fun,
                                              const double *p, double Ts,
                                              void *user);

/** Compute total stage cost along trajectory.
 *  sum_{k=0}^{N-1} L(t_k, x_k, u_k) + V_f(x_N). */
double rti_compute_total_cost(const rti_trajectory_t *traj,
                               rti_stage_cost_fun_t L_fun,
                               rti_terminal_cost_fun_t V_fun,
                               const double *p, double Ts, void *user);

#endif /* RTI_MULTIPLE_SHOOTING_H */