/**
 * @file mpc_constraints.h
 * @brief Constraint Formulation for Linear MPC
 *
 * Translates state, input, output, and rate constraints into the
 * standard QP inequality form: G * U <= w + E * x0
 *
 * Reference: Rawlings, Mayne, Diehl (2017) Chapters 3-4
 *            Borrelli, Bemporad, Morari (2017) Predictive Control
 */

#ifndef MPC_CONSTRAINTS_H
#define MPC_CONSTRAINTS_H

#include "mpc_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double *u_min;    double *u_max;
    double *x_min;    double *x_max;
    double *y_min;    double *y_max;
    double *du_min;   double *du_max;
    double *u_prev;
    int     has_input;    int has_state;
    int     has_output;   int has_rate;
    int     nx;           int nu;       int ny;
    int     N;
} mpc_constraint_set_t;

mpc_constraint_set_t* mpc_constraints_create(int N, int nx, int nu, int ny);
void mpc_constraints_free(mpc_constraint_set_t *cs);
int mpc_constraints_set_input(mpc_constraint_set_t *cs,
                               const double *u_min, const double *u_max);
int mpc_constraints_set_state(mpc_constraint_set_t *cs,
                               const double *x_min, const double *x_max);
int mpc_constraints_set_output(mpc_constraint_set_t *cs,
                                const double *y_min, const double *y_max,
                                const mpc_ss_model_t *model);
int mpc_constraints_set_rate(mpc_constraint_set_t *cs,
                              const double *du_min, const double *du_max,
                              const double *u_prev);
int mpc_constraints_count(const mpc_constraint_set_t *cs);
int mpc_constraints_build_GwE(const mpc_constraint_set_t *cs,
                               const mpc_prediction_t *pred,
                               double *G_out, double *w_out, double *E_out);
int mpc_constraints_check(const mpc_constraint_set_t *cs,
                           const double *u_seq, const double *x0,
                           const mpc_prediction_t *pred,
                           double *violation);
int mpc_constraints_soften(mpc_constraint_set_t *cs,
                            const double *slack_weights, int num_slack);

#ifdef __cplusplus
}
#endif
#endif
