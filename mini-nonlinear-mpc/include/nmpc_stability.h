#ifndef NMPC_STABILITY_H
#define NMPC_STABILITY_H

#include "nmpc_core.h"

/*
 * nmpc_stability.h -- Nominal Stability Theory for NMPC
 *
 * Key results (Mayne et al., 2000; Gruene & Pannek, 2017):
 *
 * Theorem 1 (Terminal Cost as CLF): If the terminal cost V_f is a
 *   Control Lyapunov Function on the terminal region X_f, then
 *   the closed-loop NMPC system is asymptotically stable.
 *
 * Theorem 2 (Sufficient Conditions):
 *   (i)   X_f is positively invariant under k_f(x)
 *   (ii)  V_f(f(x,k_f(x))) - V_f(x) <= -l(x,k_f(x))  for all x in X_f
 *   (iii) k_f(x) in U, X_f subset of X
 *   Then the origin is asymptotically stable for the closed-loop system.
 *
 * Theorem 3 (Suboptimal MPC Stability): If the warm-started solution
 *   produces a cost decrease, stability is preserved even with
 *   suboptimal solutions (Scokaert, Mayne, Rawlings, 1999).
 *
 * Theorem 4 (Turnpike Property): For sufficiently long horizon N,
 *   the optimal NMPC trajectory spends most time near the optimal
 *   steady state (Gruene, 2013).
 */

/* --- LQR-based Terminal Cost Design --- */
void nmpc_design_terminal_lqr(const double* A, const double* B,
    const double* Q, const double* R, int nx, int nu,
    double* P, double* K, int max_iter, double tol);

/*
 * Solve discrete-time algebraic Riccati equation (DARE):
 *   P = A'PA - A'PB(R + B'PB)^{-1}B'PA + Q
 * via Kleinman's iterative method.
 */

/* --- Terminal Region Computation --- */
typedef struct {
    double* P;          /* Lyapunov matrix [nx*nx] */
    double* K;          /* LQR gain [nu*nx] */
    double alpha;       /* sublevel set scaling: V_f(x) <= alpha */
    double* A_cl;       /* closed-loop A - BK [nx*nx] */
    double eig_max;     /* max |eig(A_cl)| */
} NMPCTerminalRegion;

NMPCTerminalRegion* nmpc_terminal_region_create(int nx, int nu);
void nmpc_terminal_region_free(NMPCTerminalRegion* region);

/*
 * Compute terminal region as sublevel set of V_f(x) = x'Px:
 *   X_f = { x : x'Px <= alpha }
 * where alpha is chosen so that:
 *   (a) X_f subset of X (state constraints respected)
 *   (b) K*x subset of U (input constraints respected)
 *   (c) V_f(f(x,Kx)) - V_f(x) + l(x,Kx) <= 0  (CLF decrease condition)
 */
int nmpc_compute_terminal_region(const double* P, const double* K,
    const NMPCBoxConstraints* box, int nx, int nu,
    double* alpha, int max_bisection_iters, double tol);

/* --- Stability Verification --- */
bool nmpc_verify_clf_condition(const double* P, const double* K,
    nmpc_dynamics_fn f, nmpc_stage_cost_fn l,
    const double* x_test, int nx, int nu, double* violation);

bool nmpc_verify_invariance(const double* A_cl, int nx,
    const NMPCBoxConstraints* box, int nu);

/*
 * Compute max sublevel set alpha such that Kx in U for all x with x'Px <= alpha.
 * alpha = min_i (u_max_i^2 / (K_i P^{-1} K_i'))
 */
double nmpc_compute_input_constraint_alpha(const double* P, const double* K,
    const NMPCBoxConstraints* box, int nx, int nu);

/*
 * Compute max sublevel set alpha such that x in X for all x with x'Px <= alpha.
 */
double nmpc_compute_state_constraint_alpha(const double* P,
    const NMPCBoxConstraints* box, int nx);

/* --- Suboptimality Analysis --- */
typedef struct {
    double V_opt;       /* optimal cost */
    double V_actual;    /* achieved cost (suboptimal) */
    double gamma;       /* contraction factor */
    double bound;       /* suboptimality bound */
} NMPCSuboptimalityBound;

/*
 * Suboptimal MPC: if V_N(x) - V_N(x_prev) <= -l(x_0, u_0) + epsilon,
 * then stability is preserved with epsilon tolerance.
 * (Scokaert, Mayne, Rawlings, 1999)
 */
void nmpc_compute_suboptimality_bound(const NMPCSolution* sol_prev,
    const NMPCSolution* sol_curr, double stage_cost_prev,
    NMPCSuboptimalityBound* bound);

/* --- Lyapunov Function for MPC --- */
double nmpc_optimal_cost_as_lyapunov(const NMPCSolution* sol);

/*
 * Theorem (Mayne et al., 2000): Under standard assumptions,
 *   V_N^0(x) = J_N^*(x)
 * is a Lyapunov function for the closed-loop system, i.e.:
 *   V_N^0(x(k+1)) - V_N^0(x(k)) <= -l(x(k), u^*(0; x(k)))
 */

/* --- Feasibility Analysis --- */
typedef enum {
    NMPC_FEASIBILITY_FEASIBLE = 0,
    NMPC_FEASIBILITY_INFEASIBLE = 1,
    NMPC_FEASIBILITY_UNKNOWN = 2
} NMPCFeasibilityStatus;

NMPCFeasibilityStatus nmpc_check_recursive_feasibility(
    const NMPCProblem* prob, const NMPCSolution* sol);

/*
 * Recursive feasibility: If the problem is feasible at time t,
 * and the terminal constraint ensures x_N in X_f, then by
 * shifting and appending the terminal controller, the problem
 * is feasible at time t+1.
 */

/* --- Turnpike Analysis --- */
typedef struct {
    double* x_ss;       /* optimal steady state */
    double* u_ss;       /* optimal steady-state input */
    double overshoot;   /* ||x_k - x_ss||_max */
    double settling_time; /* time to reach neighborhood */
    double diameter;    /* trajectory diameter */
} NMPCTurnpikeMetrics;

void nmpc_compute_turnpike_metrics(const double* X, const double* U,
    const double* x_ss, const double* u_ss,
    int nx, int nu, int N,
    NMPCTurnpikeMetrics* metrics);

/* --- Eigenvalue computation (for stability margin) --- */
void nmpc_eigenvalues_2x2(double a, double b, double c, double d,
    double* re1, double* im1, double* re2, double* im2);
double nmpc_spectral_radius_2x2(double a, double b, double c, double d);

#endif /* NMPC_STABILITY_H */
