/**
 * @file    empc_stage_cost.h
 * @brief   Economic stage cost functions for Economic MPC
 *
 * Economic stage costs are the core distinguishing feature of EMPC.
 * Unlike tracking MPC where l(x,u)=(x-xs)'Q(x-xs)+(u-us)'R(u-us),
 * economic stage costs directly encode business/engineering objectives.
 *
 * References:
 *   - Amrit, Rawlings, Angeli (2011). "Economic optimization using
 *     MPC with a terminal cost." Annual Reviews in Control 35:178-186.
 *   - Diehl, Amrit, Rawlings (2011). "A Lyapunov function for
 *     economic MPC." IEEE TAC 56(3):703-707.
 *   - Ellis, Durand, Christofides (2014). "A tutorial review of
 *     economic MPC methods." J. Process Control 24(8):1156-1178.
 */

#ifndef EMPC_STAGE_COST_H
#define EMPC_STAGE_COST_H

#include "empc_core.h"

/* ================================================================
 * L1: Linear economic cost: l(x,u) = c_x'*x + c_u'*u + const
 * ================================================================ */

typedef struct {
    int      nx, nu;
    double   c_x[EMPC_MAX_STATE_DIM];
    double   c_u[EMPC_MAX_INPUT_DIM];
    double   constant_term;
} EMPCLinearCost;

double empc_linear_stage_cost(const double *x, const double *u, void *params);
int empc_linear_cost_init(EMPCLinearCost *c, int nx, int nu,
                           const double *cx, const double *cu, double const_term);

/* ================================================================
 * L1: Quadratic economic cost
 * l(x,u) = -(x'Px*x + u'Pu*u + 2*x'Pxu*u) + r'x + s'u + const
 * (negative quadratic for revenue max; convexity required for u)
 * ================================================================ */

typedef struct {
    int      nx, nu;
    double   P_x[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
    double   P_u[EMPC_MAX_INPUT_DIM * EMPC_MAX_INPUT_DIM];
    double   P_xu[EMPC_MAX_STATE_DIM * EMPC_MAX_INPUT_DIM];
    double   r_x[EMPC_MAX_STATE_DIM];
    double   s_u[EMPC_MAX_INPUT_DIM];
    double   constant_term;
} EMPCQuadraticCost;

double empc_quadratic_stage_cost(const double *x, const double *u, void *params);
int empc_quadratic_cost_init(EMPCQuadraticCost *c, int nx, int nu,
                              const double *Px, const double *Pu,
                              const double *Pxu, const double *rx,
                              const double *su, double const_term);

/* ================================================================
 * L2: General nonlinear economic cost with gradient
 * ================================================================ */

typedef struct {
    int      nx, nu;
    double (*cost_func)(const double *x, const double *u);
    void  (*gradient)(const double *x, const double *u,
                       double *grad_x, double *grad_u);
    void   *user_params;
} EMPCNonlinearCost;

double empc_nonlinear_stage_cost(const double *x, const double *u, void *params);
int empc_nonlinear_cost_init(EMPCNonlinearCost *c, int nx, int nu,
                              double (*f)(const double*, const double*),
                              void (*grad)(const double*, const double*, double*, double*),
                              void *user_params);

/* ================================================================
 * L6: CSTR economic objective
 * maximize yield rate - energy consumption cost
 * ================================================================ */

typedef struct {
    double  w_yield, w_energy, w_concentration;
    double  raw_material_price, product_price, energy_price;
    double  alpha;
} EMPCCSTRCostParams;

double empc_cstr_economic_cost(const double *x, const double *u, void *params);
int empc_cstr_cost_init(EMPCCSTRCostParams *cp, double w_yield,
                         double w_energy, double raw_price,
                         double prod_price, double energy_price);

/* ================================================================
 * L6: Building energy cost
 * electricity_price * (Q_heat/COP + Q_cool/COP) + comfort_penalty
 * ================================================================ */

typedef struct {
    double  elec_price, elec_price_peak;
    double  peak_hour_start, peak_hour_end;
    double  comfort_penalty;
    double  COP_heat, COP_cool;
    double  T_min, T_max;
} EMPCBuildingCostParams;

double empc_building_economic_cost(const double *x, const double *u, void *params);
int empc_building_cost_init(EMPCBuildingCostParams *cp, double elec_price,
                             double comfort_penalty, double cop_heat,
                             double cop_cool, double T_min, double T_max);

/* ================================================================
 * L6: Production planning cost
 * -profit + holding_cost + backlog_penalty
 * ================================================================ */

typedef struct {
    double  selling_price, production_cost;
    double  holding_cost_rate, backlog_penalty;
    double  demand_forecast, max_production;
} EMPCProductionCostParams;

double empc_production_economic_cost(const double *x, const double *u, void *params);
int empc_production_cost_init(EMPCProductionCostParams *cp, double sell_price,
                               double prod_cost, double hold_cost,
                               double backlog_pen, double demand);

/* ================================================================
 * L2: Composite economic cost (weighted sum)
 * ================================================================ */

typedef struct {
    int      num_components;
    double  *weights;
    EMPCStageCostFunc *sub_costs;
    void   **sub_params;
} EMPCCompositeCost;

double empc_composite_stage_cost(const double *x, const double *u, void *params);
int empc_composite_cost_init(EMPCCompositeCost *cc, int n_comp,
                              const double *w, EMPCStageCostFunc *costs,
                              void **params_arr);
void empc_composite_cost_free(EMPCCompositeCost *cc);

/* ================================================================
 * L5: Optimal steady-state computation
 * min_{x,u} l(x,u) s.t. x = f(x,u)
 * ================================================================ */

int empc_compute_optimal_steady_state(const EMPCProblem *prob,
                                       EMPCSteadyState *ss,
                                       const EMPCState *x_guess,
                                       const EMPCInput *u_guess);
int empc_compute_steady_state_for_input(const EMPCProblem *prob,
                                         const EMPCInput *u, EMPCState *x_ss,
                                         double tol, int max_iter);
int empc_compute_input_for_steady_state(const EMPCProblem *prob,
                                         const EMPCState *x, EMPCInput *u_ss,
                                         double tol, int max_iter);
int empc_is_steady_state(const EMPCProblem *prob, const EMPCState *x,
                          const EMPCInput *u, double tol);

#endif /* EMPC_STAGE_COST_H */
