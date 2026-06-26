/**
 * @file mpc_applications.c
 * @brief Real-World MPC Applications
 *
 * Demonstrates MPC on canonical problems drawn from industry and
 * research literature. Each application includes system definition,
 * constraint setup, controller configuration, and closed-loop simulation.
 *
 * Applications (L7):
 *   - DC motor speed control (industrial drives)
 *   - Quadrotor attitude control (aerospace, Tesla/SpaceX relevance)
 *   - Double integrator (canonical benchmark)
 *   - Smart grid frequency regulation (energy systems)
 *   - Toyota-style adaptive cruise control (automotive)
 *
 * Reference: Rawlings, Mayne, Diehl (2017) Chapter 8 (Applications)
 *            Qin & Badgwell (2003) "A survey of industrial MPC technology"
 *            Control Engineering Practice, 11(7), 733-764.
 */

#include "mpc_model.h"
#include "mpc_controller.h"
#include "mpc_constraints.h"
#include "mpc_utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ================================================================
 * Application 1: Double Integrator
 *
 * System:  x1_dot = x2,  x2_dot = u
 * Discretized with dt = 0.1s:
 *   A = [1, 0.1; 0, 1],  B = [0.005; 0.1]
 *
 * This is the simplest second-order system and the canonical
 * MPC benchmark (Maciejowski, 2002).
 * ================================================================ */

int mpc_app_double_integrator(mpc_ss_model_t **model_out,
                               mpc_controller_t **ctrl_out) {
    int nx = 2, nu = 1, ny = 2;
    double dt = 0.1;
    /* Continuous matrices */
    double Ac[4] = {0.0, 1.0, 0.0, 0.0};
    double Bc[2] = {0.0, 1.0};
    double Cc[4] = {1.0, 0.0, 0.0, 1.0};
    double Dc[2] = {0.0, 0.0};
    /* Create discrete model */
    mpc_ss_model_t *model = mpc_model_create(nx, nu, ny);
    if (!model) return -1;
    mpc_model_discretize_zoh(Ac, Bc, Cc, Dc, nx, nu, ny, dt, model);
    /* Create controller */
    mpc_controller_t *ctrl = mpc_controller_create(model, 20, 10);
    if (!ctrl) { mpc_model_free(model); return -1; }
    mpc_controller_set_weights(ctrl, 1.0, 0.1);
    /* Input constraints: -5 <= u <= 5 */
    double u_min[1] = {-5.0}, u_max[1] = {5.0};
    mpc_controller_set_input_constraints(ctrl, u_min, u_max);
    /* State constraints: -10 <= x1 <= 10, -5 <= x2 <= 5 */
    double x_min[2] = {-10.0, -5.0}, x_max[2] = {10.0, 5.0};
    mpc_controller_set_state_constraints(ctrl, x_min, x_max);
    /* Enable terminal cost for stability */
    mpc_controller_enable_terminal_cost(ctrl);
    mpc_controller_initialize(ctrl);
    *model_out = model;
    *ctrl_out = ctrl;
    return 0;
}

/* ================================================================
 * Application 2: DC Motor Speed Control
 *
 * System: armature-controlled DC motor
 *   J dw/dt + b w = K_t i
 *   L di/dt + R i = V - K_e w
 *
 * State: x = [omega, i] (angular velocity, armature current)
 * Input: u = V (armature voltage)
 *
 * Parameters (small DC motor, typical robotics application):
 *   J = 0.01 kg.m^2, b = 0.1 N.m.s
 *   K_t = K_e = 0.01 N.m/A
 *   R = 1 Ohm, L = 0.5 H
 * ================================================================ */

int mpc_app_dc_motor(mpc_ss_model_t **model_out,
                      mpc_controller_t **ctrl_out) {
    int nx = 2, nu = 1, ny = 2;
    double dt = 0.01;
    /* Physical parameters */
    double J = 0.01, b = 0.1, K = 0.01, R = 1.0, L = 0.5;
    /* Continuous state-space: dx/dt = Ac x + Bc u */
    /* x = [omega, i] */
    double Ac[4] = {-b/J, K/J, -K/L, -R/L};
    double Bc[2] = {0.0, 1.0/L};
    double Cc[4] = {1.0, 0.0, 0.0, 1.0};
    double Dc[2] = {0.0, 0.0};
    mpc_ss_model_t *model = mpc_model_create(nx, nu, ny);
    if (!model) return -1;
    mpc_model_discretize_zoh(Ac, Bc, Cc, Dc, nx, nu, ny, dt, model);
    mpc_controller_t *ctrl = mpc_controller_create(model, 15, 15);
    if (!ctrl) { mpc_model_free(model); return -1; }
    mpc_controller_set_weights(ctrl, 10.0, 0.01);
    /* Input: 0 <= V <= 12 (typical DC supply) */
    double u_min[1] = {0.0}, u_max[1] = {12.0};
    mpc_controller_set_input_constraints(ctrl, u_min, u_max);
    /* State: -100 <= omega <= 100 rad/s, -5 <= i <= 5 A */
    double x_min[2] = {-100.0, -5.0}, x_max[2] = {100.0, 5.0};
    mpc_controller_set_state_constraints(ctrl, x_min, x_max);
    mpc_controller_enable_terminal_cost(ctrl);
    mpc_controller_initialize(ctrl);
    *model_out = model;
    *ctrl_out = ctrl;
    return 0;
}

/* ================================================================
 * Application 3: Quadrotor Attitude Control (1-axis)
 *
 * Simplified single-axis attitude dynamics:
 *   J * theta_ddot = tau
 *
 * State: x = [theta, theta_dot]
 * Input: u = tau (torque)
 *
 * Parameters (small quadrotor, e.g., DJI Phantom class):
 *   J = 0.01 kg.m^2 (moment of inertia about axis)
 *   Max torque = 0.2 N.m
 *
 * Relevant to: Tesla (drone technology), SpaceX (attitude control)
 * ================================================================ */

int mpc_app_quadrotor_attitude(mpc_ss_model_t **model_out,
                                mpc_controller_t **ctrl_out) {
    int nx = 2, nu = 1, ny = 2;
    double dt = 0.05;
    double J_rotor = 0.01;
    double Ac[4] = {0.0, 1.0, 0.0, 0.0};
    double Bc[2] = {0.0, 1.0 / J_rotor};
    double Cc[4] = {1.0, 0.0, 0.0, 1.0};
    double Dc[2] = {0.0, 0.0};
    mpc_ss_model_t *model = mpc_model_create(nx, nu, ny);
    if (!model) return -1;
    mpc_model_discretize_zoh(Ac, Bc, Cc, Dc, nx, nu, ny, dt, model);
    mpc_controller_t *ctrl = mpc_controller_create(model, 10, 10);
    if (!ctrl) { mpc_model_free(model); return -1; }
    mpc_controller_set_weights(ctrl, 1.0, 0.001);
    /* Torque limits: -0.2 <= tau <= 0.2 N.m */
    double u_min[1] = {-0.2}, u_max[1] = {0.2};
    mpc_controller_set_input_constraints(ctrl, u_min, u_max);
    /* Attitude limits: -pi/2 <= theta <= pi/2, -5 <= omega <= 5 rad/s */
    double x_min[2] = {-M_PI/2.0, -5.0}, x_max[2] = {M_PI/2.0, 5.0};
    mpc_controller_set_state_constraints(ctrl, x_min, x_max);
    mpc_controller_enable_terminal_cost(ctrl);
    mpc_controller_initialize(ctrl);
    *model_out = model;
    *ctrl_out = ctrl;
    return 0;
}

/* ================================================================
 * Application 4: Smart Grid Frequency Regulation
 *
 * Simplified single-area power system frequency model:
 *   df/dt = (1/M) * (P_m - P_e - D*f)
 *   dP_m/dt = (1/T_t) * (P_v - P_m)
 *   dP_v/dt = (1/T_g) * (u - P_v - f/R)
 *
 * State: x = [f, P_m, P_v] (frequency deviation, mechanical power, valve position)
 * Input: u = P_ref (reference power setpoint)
 *
 * Parameters (typical):
 *   M = 10 (inertia constant), D = 1 (damping)
 *   T_t = 0.3 (turbine time constant), T_g = 0.1 (governor time constant)
 *   R = 0.05 (speed regulation)
 *
 * Relevant to: Smart grid, ISO New England, frequency control
 * ================================================================ */

int mpc_app_smart_grid_frequency(mpc_ss_model_t **model_out,
                                  mpc_controller_t **ctrl_out) {
    int nx = 3, nu = 1, ny = 3;
    double dt = 0.05;
    double M = 10.0, D = 1.0, T_t = 0.3, T_g = 0.1, R = 0.05;
    double Ac[9] = {
        -D/M,  1.0/M,  0.0,
        0.0,  -1.0/T_t, 1.0/T_t,
        -1.0/(R*T_g), 0.0, -1.0/T_g
    };
    double Bc[3] = {0.0, 0.0, 1.0/T_g};
    double Cc[9] = {1,0,0, 0,1,0, 0,0,1};
    double Dc[3] = {0,0,0};
    mpc_ss_model_t *model = mpc_model_create(nx, nu, ny);
    if (!model) return -1;
    mpc_model_discretize_zoh(Ac, Bc, Cc, Dc, nx, nu, ny, dt, model);
    mpc_controller_t *ctrl = mpc_controller_create(model, 20, 10);
    if (!ctrl) { mpc_model_free(model); return -1; }
    mpc_controller_set_weights(ctrl, 100.0, 0.1);
    /* Input: -0.5 <= u <= 0.5 (per-unit power) */
    double u_min[1] = {-0.5}, u_max[1] = {0.5};
    mpc_controller_set_input_constraints(ctrl, u_min, u_max);
    /* State constraints */
    double x_min[3] = {-0.5, -0.5, -0.5}, x_max[3] = {0.5, 0.5, 0.5};
    mpc_controller_set_state_constraints(ctrl, x_min, x_max);
    mpc_controller_enable_terminal_cost(ctrl);
    mpc_controller_initialize(ctrl);
    *model_out = model;
    *ctrl_out = ctrl;
    return 0;
}

/* ================================================================
 * Application 5: Adaptive Cruise Control (Toyota-style)
 *
 * Simplified longitudinal vehicle dynamics:
 *   d_pos/dt = v
 *   dv/dt = (1/m) * (F_traction - F_drag)
 *   F_drag = c_r * m * g + 0.5 * rho * C_d * A * v^2
 *
 * Linearized around v0 = 20 m/s:
 *   dv/dt ~= (1/m) * u - (rho*C_d*A*v0 / m) * v
 *
 * State: x = [d_rel, v_rel] (relative distance, relative velocity to lead vehicle)
 * Input: u = traction force (linearized)
 *
 * Parameters (Toyota Camry class):
 *   m = 1500 kg, C_d = 0.28, A = 2.2 m^2, rho = 1.225, c_r = 0.01
 *
 * Reference: ISO 15622:2018 Adaptive Cruise Control Systems
 * ================================================================ */

int mpc_app_adaptive_cruise_control(mpc_ss_model_t **model_out,
                                     mpc_controller_t **ctrl_out) {
    int nx = 2, nu = 1, ny = 2;
    double dt = 0.2;
    double m = 1500.0, v0 = 20.0;
    double rho = 1.225, Cd = 0.28, A = 2.2;
    double drag_coeff = rho * Cd * A * v0 / m;
    /* Linearized model: d_rel_dot = v_rel, v_rel_dot = -drag_coeff*v_rel + u/m */
    double Ac[4] = {0.0, 1.0, 0.0, -drag_coeff};
    double Bc[2] = {0.0, 1.0/m};
    double Cc[4] = {1.0, 0.0, 0.0, 1.0};
    double Dc[2] = {0.0, 0.0};
    mpc_ss_model_t *model = mpc_model_create(nx, nu, ny);
    if (!model) return -1;
    mpc_model_discretize_zoh(Ac, Bc, Cc, Dc, nx, nu, ny, dt, model);
    mpc_controller_t *ctrl = mpc_controller_create(model, 25, 15);
    if (!ctrl) { mpc_model_free(model); return -1; }
    /* Heavy weight on safety (distance), lighter on comfort (control) */
    mpc_controller_set_weights(ctrl, 10.0, 0.001);
    /* Input: -5000 <= F <= 5000 N */
    double u_min[1] = {-5000.0}, u_max[1] = {5000.0};
    mpc_controller_set_input_constraints(ctrl, u_min, u_max);
    /* State: d_rel >= -50 m (no collision), v_rel in [-10, 10] m/s */
    double x_min[2] = {-50.0, -10.0}, x_max[2] = {200.0, 10.0};
    mpc_controller_set_state_constraints(ctrl, x_min, x_max);
    mpc_controller_enable_terminal_cost(ctrl);
    mpc_controller_initialize(ctrl);
    *model_out = model;
    *ctrl_out = ctrl;
    return 0;
}

/* ================================================================
 * Application Launcher
 * ================================================================ */

int mpc_app_create(int app_id, mpc_ss_model_t **model_out,
                    mpc_controller_t **ctrl_out) {
    switch (app_id) {
        case 0: return mpc_app_double_integrator(model_out, ctrl_out);
        case 1: return mpc_app_dc_motor(model_out, ctrl_out);
        case 2: return mpc_app_quadrotor_attitude(model_out, ctrl_out);
        case 3: return mpc_app_smart_grid_frequency(model_out, ctrl_out);
        case 4: return mpc_app_adaptive_cruise_control(model_out, ctrl_out);
        default: return -1;
    }
}

void mpc_app_destroy(mpc_ss_model_t *model, mpc_controller_t *ctrl) {
    mpc_controller_free(ctrl);
    mpc_model_free(model);
}

/* ================================================================
 * Simulation Runner
 * ================================================================ */

int mpc_app_simulate(mpc_controller_t *ctrl, const double *x0,
                      int sim_steps, double *x_traj, double *u_traj,
                      double *cost) {
    if (!ctrl || !x0 || !x_traj || !u_traj || sim_steps <= 0) return -1;
    int nx = ctrl->model->nx, nu = ctrl->model->nu;
    double *x = (double*)malloc((size_t)nx * sizeof(double));
    double *u = (double*)malloc((size_t)nu * sizeof(double));
    if (!x || !u) { free(x); free(u); return -1; }
    memcpy(x, x0, (size_t)nx * sizeof(double));
    *cost = 0.0;
    for (int k = 0; k < sim_steps; k++) {
        /* Store state */
        memcpy(&x_traj[k * nx], x, (size_t)nx * sizeof(double));
        /* Compute control */
        int ret = mpc_controller_step(ctrl, x, u);
        if (ret != 0) { free(x); free(u); return ret; }
        memcpy(&u_traj[k * nu], u, (size_t)nu * sizeof(double));
        /* Accumulate stage cost */
        double *Qx = (double*)malloc((size_t)nx * sizeof(double));
        if (Qx) {
            mpc_mat_vec_mul(ctrl->tuning->Q, x, Qx, nx, nx);
            *cost += mpc_vec_dot(x, Qx, nx) + mpc_vec_dot(u, u, nu) * ctrl->tuning->R[0];
            free(Qx);
        }
        /* Simulate one step */
        double *x_next = (double*)malloc((size_t)nx * sizeof(double));
        if (!x_next) { free(x); free(u); return -1; }
        mpc_mat_vec_mul(ctrl->model->A, x, x_next, nx, nx);
        for (int i = 0; i < nx; i++) {
            double s = 0.0;
            for (int j = 0; j < nu; j++)
                s += ctrl->model->B[i*nu + j] * u[j];
            x_next[i] += s;
        }
        memcpy(x, x_next, (size_t)nx * sizeof(double));
        free(x_next);
    }
    free(x); free(u);
    return 0;
}
