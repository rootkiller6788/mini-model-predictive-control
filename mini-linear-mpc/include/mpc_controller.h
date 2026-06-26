/**
 * @file mpc_controller.h
 * @brief MPC Controller -- Receding Horizon Implementation
 *
 * Reference: Rawlings, Mayne, Diehl (2017) Chapters 2-3
 */

#ifndef MPC_CONTROLLER_H
#define MPC_CONTROLLER_H

#include "mpc_model.h"
#include "mpc_qp.h"
#include "mpc_constraints.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    mpc_ss_model_t    *model;
    mpc_tuning_t      *tuning;
    mpc_prediction_t  *pred;
    mpc_constraint_set_t *constraints;
    mpc_qp_config_t   *qp_config;
    int                qp_solver_type;
    double            *x_est;
    double            *u_prev;
    double            *u_opt_ws;
    int                initialized;
} mpc_controller_t;

mpc_controller_t* mpc_controller_create(const mpc_ss_model_t *model, int N, int M);
void mpc_controller_free(mpc_controller_t *ctrl);
void mpc_controller_set_weights(mpc_controller_t *ctrl, double q_scale, double r_scale);
int mpc_controller_set_weights_full(mpc_controller_t *ctrl, const double *Q, const double *R);
int mpc_controller_set_reference(mpc_controller_t *ctrl, const double *x_ref, const double *u_ref, int const_ref);
int mpc_controller_set_input_constraints(mpc_controller_t *ctrl, const double *u_min, const double *u_max);
int mpc_controller_set_state_constraints(mpc_controller_t *ctrl, const double *x_min, const double *x_max);
int mpc_controller_set_output_constraints(mpc_controller_t *ctrl, const double *y_min, const double *y_max);
int mpc_controller_set_rate_constraints(mpc_controller_t *ctrl, const double *du_min, const double *du_max, const double *u_prev);
int mpc_controller_enable_terminal_cost(mpc_controller_t *ctrl);
int mpc_controller_enable_terminal_constraint(mpc_controller_t *ctrl);
void mpc_controller_set_qp_solver(mpc_controller_t *ctrl, int solver_type);
int mpc_controller_initialize(mpc_controller_t *ctrl);
int mpc_controller_step(mpc_controller_t *ctrl, const double *x, double *u_out);
int mpc_controller_get_prediction(const mpc_controller_t *ctrl, double *u_pred, double *x_pred, double *cost);
int mpc_controller_get_iterations(const mpc_controller_t *ctrl);
int mpc_controller_is_feasible(const mpc_controller_t *ctrl);
void mpc_controller_reset(mpc_controller_t *ctrl);
int mpc_controller_build_qp(const mpc_controller_t *ctrl, const double *x0, double *H_out, double *f_out);
int mpc_controller_closed_loop_step(const mpc_controller_t *ctrl, const double *x, double *x_next);

#ifdef __cplusplus
}
#endif
#endif
