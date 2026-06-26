/**
 * @file    empc_dynamics.h
 * @brief   System dynamics models for Economic MPC
 *
 * Defines standard dynamics models used in economic MPC:
 * - Linear time-invariant (LTI): x_{k+1} = A x_k + B u_k
 * - Linear time-varying (LTV): x_{k+1} = A_k x_k + B_k u_k
 * - Bilinear systems
 * - Additive nonlinear systems
 * - CSTR reactor model (canonical problem)
 * - Building thermal model (canonical problem)
 *
 * References:
 *   - Rawlings, Mayne (2009). Model Predictive Control: Theory and Design.
 *   - Maciejowski (2002). Predictive Control with Constraints.
 *   - Qin, Badgwell (2003). "A survey of industrial MPC technology."
 *     Control Engineering Practice 11(7):733-764.
 */

#ifndef EMPC_DYNAMICS_H
#define EMPC_DYNAMICS_H

#include "empc_core.h"

/* ================================================================
 * L1/L3: Linear Time-Invariant (LTI) System
 * x_{k+1} = A x_k + B u_k
 * ================================================================ */

typedef struct {
    int     nx, nu;
    double  A[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
    double  B[EMPC_MAX_STATE_DIM * EMPC_MAX_INPUT_DIM];
} EMPCLTISystem;

int empc_lti_dynamics(const double *x, const double *u, double *x_next, void *params);
int empc_lti_init(EMPCLTISystem *sys, int nx, int nu, const double *A, const double *B);
int empc_lti_step_response(const EMPCLTISystem *sys, double *y, int n_steps);
void empc_lti_controllability_matrix(const EMPCLTISystem *sys, double *Cmat);
int empc_lti_is_controllable(const EMPCLTISystem *sys);
int empc_lti_discretize(const double *Ac, const double *Bc, int nx, int nu,
                         double dt, double *Ad, double *Bd);

/* ================================================================
 * L3: Linear Time-Varying (LTV) System
 * ================================================================ */

typedef struct {
    int      nx, nu, num_timesteps;
    double  *A_sequence;
    double  *B_sequence;
} EMPCLTVSystem;

int empc_ltv_dynamics(const double *x, const double *u, double *x_next, void *params, int k);
int empc_ltv_init(EMPCLTVSystem *sys, int nx, int nu, int N,
                   const double *A_seq, const double *B_seq);
void empc_ltv_free(EMPCLTVSystem *sys);

/* ================================================================
 * L3: Additive nonlinear system
 * x_{k+1} = A x_k + B u_k + f_nl(x_k)
 * ================================================================ */

typedef struct {
    int      nx, nu;
    double   A[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
    double   B[EMPC_MAX_STATE_DIM * EMPC_MAX_INPUT_DIM];
    int    (*nonlinear_term)(const double *x, double *f_out, void *params);
    void   *nl_params;
} EMPCAdditiveNonlinearSystem;

int empc_additive_nl_dynamics(const double *x, const double *u,
                               double *x_next, void *params);
int empc_additive_nl_init(EMPCAdditiveNonlinearSystem *sys, int nx, int nu,
                           const double *A, const double *B,
                           int (*nl_func)(const double*, double*, void*),
                           void *nl_params);

/* ================================================================
 * L3: Bilinear system
 * x_{k+1} = A x_k + sum_{j} u_{k,j} N_j x_k + B u_k
 * ================================================================ */

typedef struct {
    int      nx, nu;
    double   A[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
    double   B[EMPC_MAX_STATE_DIM * EMPC_MAX_INPUT_DIM];
    double   N[EMPC_MAX_INPUT_DIM][EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
} EMPCBilinearSystem;

int empc_bilinear_dynamics(const double *x, const double *u,
                            double *x_next, void *params);
int empc_bilinear_init(EMPCBilinearSystem *sys, int nx, int nu,
                        const double *A, const double *B, const double *N_matrices);

/* ================================================================
 * L6: CSTR (Continuous Stirred-Tank Reactor) Model
 *
 * Canonical problem for economic MPC:
 *   dx1/dt = (1 - x1)/theta - k0*exp(-E/(R*x2)) * x1
 *   dx2/dt = (Tf - x2)/theta + k0*beta*exp(-E/(R*x2))*x1 - alpha*(x2 - Tc)
 * x1=concentration, x2=temperature, u=Tc (cooling temperature)
 * ================================================================ */

typedef struct {
    double  theta, k0, E_over_R, beta, alpha, Tf, Tc_nominal;
} EMPCCSTRParams;

int empc_cstr_ode(const double *x, const double *u, double *dxdt, void *params);
int empc_cstr_step(const double *x, const double *u, double *x_next,
                    void *params, double dt);
int empc_cstr_dynamics(const double *x, const double *u, double *x_next, void *params);
int empc_cstr_init(EMPCCSTRParams *cstr, double theta, double k0,
                    double E_R, double beta, double alpha, double Tf);

/* ================================================================
 * L6: Building Thermal Model
 * dT/dt = (T_amb - T)/(R*C) + Q_heat/C - Q_cool/C
 * Economic objective: minimize energy cost + comfort penalty
 * ================================================================ */

typedef struct {
    int      n_zones;
    double   R_wall, C_thermal, T_amb;
    double   COP_heat, COP_cool;
    double   T_min, T_max;
    double   electricity_price;
} EMPCBuildingParams;

int empc_building_thermal_dynamics(const double *x, const double *u,
                                    double *x_next, void *params);
int empc_building_thermal_init(EMPCBuildingParams *b, int n_zones,
                                double R, double C, double T_amb);

/* ================================================================
 * L5: Multiple shooting dynamics propagation
 * ================================================================ */

int empc_simulate_open_loop(const EMPCProblem *prob, const EMPCState *x0,
                             const double *u_seq, double *x_traj, int N,
                             double *total_cost);
int empc_sensitivity_matrix(const EMPCProblem *prob, const EMPCState *x0,
                             const double *u_seq, int N, double *dxdu, int stride);

#endif /* EMPC_DYNAMICS_H */
