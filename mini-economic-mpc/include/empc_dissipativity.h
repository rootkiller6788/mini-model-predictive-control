/**
 * @file    empc_dissipativity.h
 * @brief   Dissipativity and turnpike theory for Economic MPC
 *
 * Dissipativity is the KEY theoretical tool for proving stability
 * of economic MPC. (Angeli, Amrit, Rawlings 2012)
 *
 * Definition: System is strictly dissipative w.r.t. supply rate
 * s(x,u)=l(x,u)-l(x_s,u_s) if there exists lambda(x)>=0 and alpha in K
 * s.t. lambda(f(x,u))-lambda(x) <= s(x,u) - alpha(|x-x_s|)
 *
 * Rotated cost: L(x,u) = l(x,u) + lambda(x) - lambda(f(x,u))
 * Makes economic MPC equivalent to tracking MPC.
 *
 * References:
 *   - Angeli, Amrit, Rawlings (2012). IEEE TAC 57(7):1615-1626.
 *   - Muller, Angeli, Allgower (2013). IEEE TAC 60(6):1671-1676.
 *   - Grune (2013). Automatica 49(3):725-734.
 *   - Faulwasser, Grune, Muller (2018). Foundations and Trends.
 */

#ifndef EMPC_DISSIPATIVITY_H
#define EMPC_DISSIPATIVITY_H

#include "empc_core.h"
#include "empc_dynamics.h"

/* ================================================================
 * L1: Storage function
 * ================================================================ */

typedef struct {
    int      nx;
    double   S[EMPC_MAX_STATE_DIM * EMPC_MAX_STATE_DIM];
    double   x_s[EMPC_MAX_STATE_DIM];
    int      quadratic;
    double (*general_func)(const double *x, void *params);
    void    *func_params;
} EMPCStorageFunction;

double empc_storage_eval(const EMPCStorageFunction *lambda, const double *x);
int empc_storage_init_quadratic(EMPCStorageFunction *lambda, int nx,
                                 const double *S, const double *x_s);
int empc_storage_init_general(EMPCStorageFunction *lambda, int nx,
                               double (*func)(const double*, void*), void *params);

/* ================================================================
 * L2: Dissipativity verification
 * ================================================================ */

typedef struct {
    EMPCStorageFunction  lambda;
    EMPCSteadyState      ss;
    double               rho;
    int                  verified;
    double               max_violation;
    int                  num_samples;
} EMPCDissipativityResult;

EMPCDissipativityResult empc_verify_dissipativity(const EMPCProblem *prob,
                                                   const EMPCStorageFunction *lambda,
                                                   const EMPCSteadyState *ss,
                                                   double rho, int n_samples);
double empc_dissipativity_margin(const EMPCProblem *prob,
                                  const EMPCStorageFunction *lambda,
                                  const EMPCSteadyState *ss, int n_samples);

/* ================================================================
 * L3: Rotated cost construction
 * ================================================================ */

double empc_rotated_stage_cost(const EMPCProblem *prob,
                                const EMPCStorageFunction *lambda,
                                const double *x, const double *u);
int empc_construct_rotated_problem(const EMPCProblem *prob_in,
                                    const EMPCStorageFunction *lambda,
                                    EMPCProblem *prob_out);
int empc_lti_optimal_storage(const EMPCLTISystem *sys,
                              const double *Q, const double *R,
                              const double *q, const double *r,
                              EMPCStorageFunction *lambda);

/* ================================================================
 * L4: Turnpike property
 * ================================================================ */

typedef struct {
    int      turnpike_holds;
    double   turnpike_duration;
    double   approach_time;
    double   leave_time;
    double   epsilon_ball;
    int      N_horizon;
    double   fraction_at_ss;
} EMPCTurnpikeResult;

EMPCTurnpikeResult empc_check_turnpike(const EMPCProblem *prob,
                                        const EMPCState *x0,
                                        const EMPCSteadyState *ss,
                                        int N, double epsilon);
int empc_estimate_turnpike_horizon(const EMPCProblem *prob,
                                    const EMPCState *x0,
                                    const EMPCSteadyState *ss, double epsilon);

/* ================================================================
 * L4: Rotated Cost Equivalence Theorem (Diehl et al. 2011)
 * ================================================================ */

int empc_rotated_equivalence_check(const EMPCProblem *prob_econ,
                                    const EMPCProblem *prob_rotated,
                                    int n_samples, double tol);

#endif /* EMPC_DISSIPATIVITY_H */
