/**
 * @file    empc_terminal.h
 * @brief   Terminal cost and constraint design for Economic MPC
 *
 * Terminal cost V_f and terminal constraint X_f are essential for
 * ensuring stability of MPC. For economic MPC, the standard
 * LQR-based terminal cost is NOT directly applicable because
 * the cost is economic rather than tracking.
 *
 * This module implements three approaches:
 * 1. Dissipativity-based terminal cost: V_f(x) = lambda(x)
 * 2. Lyapunov-based terminal cost: V_f from Riccati for rotated cost
 * 3. No terminal cost/constraint (long horizon approach, Grune 2013)
 *
 * References:
 *   - Chen, Allgower (1998). "A quasi-infinite horizon nonlinear
 *     MPC with guaranteed stability." Automatica 34(10):1205-1217.
 *   - Diehl, Amrit, Rawlings (2011). IEEE TAC 56(3):703-707.
 *   - Grune (2013). "Economic receding horizon control without
 *     terminal constraints." Automatica 49(3):725-734.
 */

#ifndef EMPC_TERMINAL_H
#define EMPC_TERMINAL_H

#include "empc_core.h"
#include "empc_stage_cost.h"
#include "empc_dissipativity.h"
#include "empc_stability.h"

/* ================================================================
 * L4: Terminal cost design strategies
 * ================================================================ */

typedef enum {
    EMPC_TERMINAL_ZERO             = 0,   /* V_f(x) = 0 (no terminal cost) */
    EMPC_TERMINAL_LQR              = 1,   /* V_f from LQR on rotated system */
    EMPC_TERMINAL_STORAGE          = 2,   /* V_f(x) = lambda(x) (dissipativity) */
    EMPC_TERMINAL_ROTATED_STORAGE  = 3,   /* V_f(x) = lambda(x) + l(x_s,u_s) */
    EMPC_TERMINAL_LYAPUNOV         = 4,   /* V_f from Riccati with economic offset */
    EMPC_TERMINAL_CONSTANT_OFFSET  = 5    /* V_f(x) = (x-xs)'P(x-xs) + c */
} EMPCTerminalType;

/**
 * @brief Terminal cost design result
 */
typedef struct {
    EMPCTerminalType  type;
    int               nx;
    double            P[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
    double            x_s[EMPC_MAX_STATE_DIM];
    double            constant_term;
    double            decay_rate;    /* Lyapunov decrease rate */
    int               is_valid;      /* 1 = satisfies Lyapunov inequality */
} EMPCTerminalDesign;

/**
 * @brief Design terminal cost for economic MPC
 *
 * Implements the Lyapunov-based terminal cost design:
 * Find P > 0 s.t.  V_f(f(x,u_f)) - V_f(x) + l(x,u_f) - l(x_s,u_s) <= 0
 * where u_f = K_f * (x - x_s) + u_s is a locally stabilizing controller.
 *
 * For LTI with quadratic cost, this reduces to solving
 *   (A+BK)'P(A+BK) - P + Q + K'RK + (A+BK)'q + K'r <= 0
 * which is an LMI (Linear Matrix Inequality).
 */
EMPCTerminalDesign empc_terminal_cost_design(const EMPCProblem *prob,
                                              const EMPCSteadyState *ss,
                                              EMPCTerminalType type);

/**
 * @brief Evaluate terminal cost at state x
 */
double empc_terminal_cost_eval(const EMPCTerminalDesign *td, const double *x);

/* ================================================================
 * L4: Terminal constraint design
 *
 * The terminal constraint set X_f must satisfy:
 * 1. x_s in X_f
 * 2. For all x in X_f, exists u = K_f*(x-xs)+us s.t. f(x,u) in X_f
 * 3. V_f(f(x,u_f)) - V_f(x) + l(x,u_f) - l(x_s,u_s) <= 0
 *
 * This makes X_f a positively invariant set under the local controller.
 * ================================================================ */

typedef struct {
    int      type;     /* 0 = ellipsoid {x: (x-xs)'M(x-xs) <= r}, 1 = box */
    int      nx;
    double   M[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];  /* Ellipsoid matrix */
    double   radius;                                       /* Ellipsoid radius */
    double   box_min[EMPC_MAX_STATE_DIM];                  /* Box lower bounds */
    double   box_max[EMPC_MAX_STATE_DIM];                  /* Box upper bounds */
    int      is_invariant;   /* 1 = verified as invariant */
} EMPCTerminalConstraint;

/**
 * @brief Design terminal constraint set for EMPC
 *
 * Computes the maximum positively invariant ellipsoid for the
 * closed-loop system under the local controller K_f.
 *
 * For LTI, this is the largest sublevel set of the terminal cost
 * that is contained in the constraint set.
 */
EMPCTerminalConstraint empc_terminal_constraint_design(
    const EMPCProblem *prob, const EMPCSteadyState *ss,
    const EMPCTerminalDesign *td);

/**
 * @brief Check if state x is in the terminal constraint set
 */
int empc_terminal_constraint_check(const EMPCTerminalConstraint *tc,
                                    const double *x);

/**
 * @brief Compute the maximum radius of the terminal set
 */
double empc_terminal_constraint_radius(const EMPCTerminalConstraint *tc);

/* ================================================================
 * L4: Economic MPC with terminal conditions ? Stability Theorem
 *
 * THEOREM (Diehl et al. 2011):
 * Consider EMPC with:
 * - Economic stage cost l(x,u)
 * - Terminal cost V_f from dissipativity (lambda or Riccati on rotated cost)
 * - Terminal constraint X_f = invariant set for local controller
 * Then:
 *   V(x) = J_N^*(x) - N * l(x_s, u_s) + lambda(x)
 * is a Lyapunov function for the closed-loop, proving asymptotic stability.
 *
 * This is verified by empc_terminal_stability_certificate().
 * ================================================================ */

/**
 * @brief Generate a stability certificate for EMPC with terminal conditions
 *
 * Returns 1 if the terminal cost + constraint guarantee closed-loop
 * stability, 0 otherwise. The certificate includes the Lyapunov
 * function parameters and the computed decrease rate.
 */
int empc_terminal_stability_certificate(const EMPCProblem *prob,
                                         const EMPCTerminalDesign *td,
                                         const EMPCTerminalConstraint *tc,
                                         const EMPCSteadyState *ss,
                                         EMPCLyapunovFunction *lyap_out);

/**
 * @brief Compute optimal terminal penalty using the quasi-infinite horizon method
 *
 * The quasi-infinite horizon MPC (Chen & Allgower 1998) chooses the
 * terminal penalty P to bound the infinite-horizon cost:
 *   V_f(x) >= sum_{k=N}^{inf} l(x_k, u_k) - l(x_s, u_s)
 *
 * This ensures V = J_N^* - N*l(x_s,u_s) is a Lyapunov function.
 */
int empc_quasi_infinite_terminal_cost(const EMPCProblem *prob,
                                       const EMPCSteadyState *ss,
                                       double *P, double *alpha);

#endif /* EMPC_TERMINAL_H */
