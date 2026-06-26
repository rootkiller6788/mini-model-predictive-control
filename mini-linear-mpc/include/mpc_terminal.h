/**
 * @file mpc_terminal.h
 * @brief Terminal Cost and Terminal Constraint for MPC Stability
 *
 * Terminal ingredients ensure recursive feasibility and closed-loop
 * stability of MPC (Mayne et al., 2000, Automatica).
 *
 * Terminal cost P: solution to discrete algebraic Riccati equation (DARE)
 *   P = A'PA - A'PB(R + B'PB)^{-1}B'PA + Q
 * This gives the infinite-horizon LQR cost-to-go.
 *
 * Terminal constraint X_f: a positively invariant set under local
 * controller u = -Kx, usually the maximal output admissible set.
 *
 * Reference: Mayne, Rawlings, Rao, Scokaert (2000)
 *            "Constrained model predictive control: Stability and optimality"
 *            Automatica, 36(6), 789-814.
 */

#ifndef MPC_TERMINAL_H
#define MPC_TERMINAL_H

#include "mpc_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double *P;           /* Terminal cost matrix, size nx*nx */
    double *K;           /* Local LQR gain, size nu*nx */
    double *A_cl;        /* Closed-loop A - B*K, size nx*nx */
    double *X_f_A;       /* Terminal constraint: X_f = {x | A_f*x <= b_f} */
    double *X_f_b;
    int     X_f_rows;     /* Number of halfspace constraints */
    int     enabled;      /* 1 if terminal ingredients active */
    int     nx;           int nu;
} mpc_terminal_t;

/* Create terminal ingredients struct */
mpc_terminal_t* mpc_terminal_create(int nx, int nu);
void mpc_terminal_free(mpc_terminal_t *term);

/* Compute P and K from DARE for given (A,B,Q,R) */
int mpc_terminal_compute_cost(mpc_terminal_t *term,
                               const double *A, const double *B,
                               const double *Q, const double *R,
                               int nx, int nu, int max_iter, double tol);

/* Compute maximal positively invariant set O_inf under u = -Kx
 * for constraints x_min <= x <= x_max, u_min <= -Kx <= u_max.
 * Uses Gilbert-Tan algorithm (1991). */
int mpc_terminal_compute_max_invariant(mpc_terminal_t *term,
                                        const double *x_min, const double *x_max,
                                        const double *u_min, const double *u_max,
                                        int max_iter, double tol);

/* Check if x is in terminal set X_f */
int mpc_terminal_contains(const mpc_terminal_t *term, const double *x);

/* Add terminal cost term x_N' P x_N to objective */
double mpc_terminal_cost(const mpc_terminal_t *term, const double *x_N);

/* Lyapunov decrease condition: V(f(x,u)) - V(x) <= -l(x,u)
 * where V(x) = x'Px, f(x,u) = Ax + Bu, l(x,u) = x'Qx + u'Ru */
int mpc_terminal_lyapunov_check(const mpc_terminal_t *term,
                                  const double *A, const double *B,
                                  const double *Q, const double *R, double tol);

#ifdef __cplusplus
}
#endif
#endif
