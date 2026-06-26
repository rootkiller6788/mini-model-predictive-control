/**
 * @file stochastic_mpc.h
 * @brief Stochastic Model Predictive Control — Core API
 *
 * Implements constraint-tightening and scenario-based stochastic MPC
 * for linear systems with additive Gaussian disturbances:
 *   x_{k+1} = A x_k + B u_k + w_k,   w_k ~ N(0, Σ_w)
 *
 * Key references:
 * - Rawlings, Mayne, Diehl: "Model Predictive Control" (2017), Ch. 10
 * - Kouvaritakis & Cannon: "Model Predictive Control" (2016), Ch. 3
 * - Mesbah: "Stochastic MPC" (2016) tutorial
 *
 * Course mapping:
 *   MIT 16.323 Optimal Ctrl — Stochastic optimal control
 *   Stanford AA203 Optimal Ctrl — Chance-constrained optimization
 *   Cambridge 4F2 Robust Ctrl — Constraint tightening
 *   Oxford B4 Predictive Ctrl — Stochastic MPC
 */

#ifndef STOCHASTIC_MPC_H
#define STOCHASTIC_MPC_H

#include "stochastic_model.h"
#include "chance_constraints.h"
#include "cost_function.h"
#include "risk_measures.h"
#include <stddef.h>

/* ─── L1: Core Definitions ─────────────────────────────────────────── */

/** Solver status enumeration */
typedef enum {
    SMPC_SOLVED = 0,
    SMPC_INFEASIBLE = 1,
    SMPC_MAX_ITER = 2,
    SMPC_UNBOUNDED = 3,
    SMPC_NUMERICAL_ERROR = 4
} smpc_status_t;

/** Constraint tightening strategy (L2 concept) */
typedef enum {
    TIGHTENING_NONE = 0,
    TIGHTENING_CHEBYSHEV = 1,
    TIGHTENING_GAUSSIAN = 2,
    TIGHTENING_SCENARIO = 3,
    TIGHTENING_CANTELLI = 4
} tightening_strategy_t;

/** Stochastic MPC problem definition (L1: core struct) */
typedef struct {
    stochastic_linear_system_t system;
    chance_constraint_set_t constraints;
    stochastic_cost_t cost;
    risk_measure_config_t risk_config;
    size_t horizon;
    tightening_strategy_t tightening;
    double slack_penalty;
    size_t max_qp_iter;
    double qp_tolerance;
    int warm_start;
    int enable_tube;
} smpc_problem_t;

/** SMPC solution (L3: mathematical structure) */
typedef struct {
    double *u_opt;
    double *x_pred;
    double *x_cov_diag;
    double J_opt;
    double constraint_margin;
    smpc_status_t status;
    size_t qp_iterations;
    int feasible;
} smpc_solution_t;

/** SMPC runtime workspace (L3: mathematical structure) */
typedef struct {
    double *Q_bar;
    double *R_bar;
    double *H;
    double *g;
    double *A_ineq;
    double *lb;
    double *ub;
    double *tightening;
    double *z;
    double *grad;
    double *search_dir;
    double *tmp1, *tmp2;
    size_t n_decision;
    size_t n_constraints;
} smpc_workspace_t;

/* ─── L5: Core Algorithm API ───────────────────────────────────────── */

int smpc_init(smpc_problem_t *prob,
              const double *A, const double *B, const double *Sigma_w,
              size_t nx, size_t nu, size_t N);

int smpc_set_chance_constraints(smpc_problem_t *prob,
                                const double *x_min, const double *x_max,
                                const double *u_min, const double *u_max,
                                double eps_x);

int smpc_set_cost(smpc_problem_t *prob,
                  const double *Q, const double *R, const double *P);

int smpc_set_terminal_constraint(smpc_problem_t *prob,
                                 const double *F, const double *f, size_t n_f);

int smpc_solve(smpc_problem_t *prob, const double *x0,
               smpc_solution_t *sol, smpc_workspace_t *ws);

double smpc_compute_tightening(const smpc_problem_t *prob, size_t k,
                               double sigma_k, double eps_k);

int smpc_solve_dare(const double *A, const double *B,
                    const double *Q, const double *R,
                    double *P, size_t nx, size_t nu,
                    size_t max_iter, double tol);

void smpc_propagate_covariance(const double *A, const double *Sigma_w,
                               double *Sigma_k, size_t nx, size_t N);

void smpc_solution_free(smpc_solution_t *sol);

void smpc_workspace_free(smpc_workspace_t *ws);

void smpc_problem_free(smpc_problem_t *prob);

void smpc_solution_print(const smpc_solution_t *sol);

int smpc_check_recursive_feasibility(const smpc_problem_t *prob,
                                     const smpc_solution_t *sol);

#endif /* STOCHASTIC_MPC_H */
