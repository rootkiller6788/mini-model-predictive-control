#ifndef DMPC_DECOMPOSITION_H
#define DMPC_DECOMPOSITION_H
#include "dmpc_core.h"
#include "dmpc_optimizer.h"

/* ==============================================================
 * DMPC Decomposition Methods
 *
 * Approaches for decomposing the centralized MPC problem into
 * per-agent subproblems:
 *
 * 1. Primal Decomposition  — allocate resources (shared inputs)
 *    Reference: Palomar & Chiang (2006), "A tutorial on decomposition
 *    methods for network utility maximization", IEEE JSAC.
 *
 * 2. Dual Decomposition — price-based coordination via Lagrange
 *    multipliers on coupling constraints.
 *    Reference: Bertsekas (1999), "Nonlinear Programming".
 *
 * 3. ADMM (Alternating Direction Method of Multipliers) —
 *    combines dual ascent with augmented Lagrangian penalty.
 *    Reference: Boyd, Parikh, Chu, Peleato, Eckstein (2011),
 *    "Distributed Optimization and Statistical Learning via ADMM".
 *
 * 4. ALADIN (Augmented Lagrangian Alternating Direction Inexact
 *    Newton) — for non-convex problems with local convergence.
 *    Reference: Houska, Frasch, Diehl (2016),
 *    "An augmented Lagrangian based algorithm for distributed
 *    non-convex optimization", SIAM J. Optimization.
 *
 * Companion source: dmpc_decomposition_*.c
 * ============================================================== */

/* ── Primal Decomposition ──────────────────────────────── */

/**
 * Primal decomposition: fix shared resource allocation, each agent
 * optimizes locally, then update allocation via subgradient.
 *
 * Applicable when agents share a total resource budget:
 *   sum_i u_i <= U_total  (shared input constraint)
 *
 * Algorithm (per timestep):
 *   1. Master allocates resource quotas t_i to each agent
 *   2. Agents solve local MPC with constraint u_i <= t_i
 *   3. Agents report marginal cost λ_i (Lagrange multiplier)
 *   4. Master updates: t_i ← t_i - α*(λ_i - λ_mean)
 *   5. Project t onto simplex: sum t_i = U_total
 *   6. Repeat until convergence
 */

/** Per-agent primal decomposition state */
typedef struct {
    DmpcMatrix* t_alloc;     /* m x 1  resource allocation to this agent */
    DmpcMatrix* lambda_local; /* m x 1  marginal cost (subgradient) */
    DmpcMatrix* lambda_avg;   /* m x 1  average marginal cost across agents */
    DmpcMatrix* t_total;      /* m x 1  total resource budget */
} DmpcPrimalDecomp;

DmpcPrimalDecomp* dmpc_primal_decomp_create(int m);
void              dmpc_primal_decomp_free(DmpcPrimalDecomp* pd);
void              dmpc_primal_decomp_allocate(DmpcPrimalDecomp* pd,
                                               const DmpcMatrix* t_total,
                                               int num_agents, int my_idx);
void              dmpc_primal_decomp_update(DmpcPrimalDecomp* pd,
                                             const DmpcMatrix* lambda_local,
                                             const DmpcMatrix* lambda_avg,
                                             double step_size);
double            dmpc_primal_decomp_consensus_error(
                     const DmpcPrimalDecomp** pds, int num_agents);

/* ── Dual Decomposition ────────────────────────────────── */

/**
 * Dual decomposition: relax coupling constraints with Lagrange
 * multipliers λ. Each agent solves an augmented local problem.
 *
 * Coupling constraint: sum_i E_i * u_i <= e_shared
 *
 * Augmented local cost: J_i + λ' * E_i * u_i
 *
 * Master updates: λ ← max(0, λ + α*(sum_i E_i*u_i - e_shared))
 *
 * This is effectively a subgradient method on the dual function.
 */

typedef struct {
    DmpcMatrix* lambda;        /* n_lambda x 1  coupling prices */
    DmpcMatrix* coupling_residual; /* n_lambda x 1  constraint violation */
    DmpcMatrix* E_i;           /* n_lambda x m  coupling matrix for this agent */
    DmpcMatrix* e_shared;      /* n_lambda x 1  shared resource bound */
    double      step_size;
    double      best_dual;     /* best dual value seen */
    int         n_lambda;
    double      residual_norm;
} DmpcDualDecomp;

DmpcDualDecomp* dmpc_dual_decomp_create(int n_lambda, int m);
void            dmpc_dual_decomp_free(DmpcDualDecomp* dd);
void            dmpc_dual_decomp_set_coupling(DmpcDualDecomp* dd,
                                               const double* E_data,
                                               const double* e_data);
void            dmpc_dual_decomp_update_prices(DmpcDualDecomp* dd,
                                                const DmpcMatrix* u_local,
                                                double step_size);
double          dmpc_dual_decomp_lagrangian(const DmpcDualDecomp* dd,
                                             double local_cost,
                                             const DmpcMatrix* u_local);

/* ── ADMM-Based Consensus DMPC ─────────────────────────── */

/**
 * ADMM for consensus optimization:
 *
 *   min sum_i f_i(z_i)  s.t. z_i = θ  (all agree on consensus variable θ)
 *
 * ADMM iterations (at each MPC timestep k):
 *   z_i^{t+1} = argmin_z [ f_i(z) + (ρ/2)||z - θ^t + u_i^t||^2 ]
 *   θ^{t+1}  = (1/N) sum_i (z_i^{t+1} + u_i^t)
 *   u_i^{t+1} = u_i^t + z_i^{t+1} - θ^{t+1}
 *
 * where u_i is the scaled dual variable.
 *
 * In DMPC context:
 *   f_i = local MPC cost for agent i
 *   z_i = trajectory variables to be coordinated (typically inputs)
 *   θ = consensus trajectory
 *
 * Convergence: O(1/k) for convex f_i, under mild conditions.
 * Fejér monotonicity of (z^k - z^*, u^k - u^*) is guaranteed.
 */

typedef struct {
    /* ADMM state per agent */
    DmpcMatrix* z;         /* n_vars x 1  local primal variable */
    DmpcMatrix* theta;     /* n_vars x 1  consensus variable (global) */
    DmpcMatrix* u;         /* n_vars x 1  scaled dual variable */
    DmpcMatrix* z_prev;    /* previous iteration z */

    /* Residuals for stopping criterion */
    double primal_residual;   /* ||z - theta|| */
    double dual_residual;     /* ||rho*(theta - theta_prev)|| */

    double rho;            /* penalty parameter */
    int    n_vars;
} DmpcADMM;

DmpcADMM* dmpc_admm_create(int n_vars, double rho);
void      dmpc_admm_free(DmpcADMM* admm);
void      dmpc_admm_local_update(DmpcADMM* admm,
                                  const DmpcMatrix* z_new);
void      dmpc_admm_consensus_update(DmpcADMM** admm_list, int n_agents);
void      dmpc_admm_dual_update(DmpcADMM* admm);
bool      dmpc_admm_check_convergence(const DmpcADMM** admm_list,
                                       int n_agents, double tol_abs,
                                       double tol_rel);
void      dmpc_admm_compute_residuals(DmpcADMM* admm,
                                       const DmpcMatrix* theta_prev);

/* ── ALADIN ────────────────────────────────────────────── */

/**
 * ALADIN: Augmented Lagrangian Alternating Direction Inexact Newton.
 *
 * Unlike ADMM, ALADIN can handle non-convex problems (e.g., nonlinear
 * dynamics) with local quadratic convergence. It uses a consensus step
 * solved via a coupled QP rather than simple averaging.
 *
 * Algorithm:
 *   1. Each agent solves decoupled NLP (with augmented Lagrangian)
 *   2. Agents communicate gradients and Hessians to coordinator
 *   3. Coordinator solves a coupled equality-constrained QP
 *   4. Update primal and dual variables
 *
 * Reference: Houska, Frasch, Diehl (2016), SIAM J. Optimization.
 */

typedef struct {
    DmpcMatrix* z;           /* local primal */
    DmpcMatrix* lambda;      /* local dual */
    DmpcMatrix* grad_i;      /* gradient of local objective at current z */
    DmpcMatrix* hess_i;      /* Hessian approximation (diagonal) */
    DmpcMatrix* delta_z;     /* step computed in consensus QP */
    DmpcMatrix* sigma_i;     /* BFGS approximation of sensitivity */
    double      rho;         /* penalty parameter */
    int         n_vars;
} DmpcALADIN;

DmpcALADIN* dmpc_aladin_create(int n_vars, double rho);
void        dmpc_aladin_free(DmpcALADIN* al);
void        dmpc_aladin_local_solve(DmpcALADIN* al,
                                     const DmpcMatrix* theta_prev,
                                     const DmpcMatrix* lambda_prev);
void        dmpc_aladin_consensus_step(DmpcALADIN** al_list,
                                        int n_agents,
                                        DmpcMatrix* delta_theta);
void        dmpc_aladin_update_multipliers(DmpcALADIN** al_list,
                                            int n_agents,
                                            const DmpcMatrix* delta_theta);

/* ── Subgradient Method for Distributed Optimization ───── */

/**
 * Distributed subgradient method on the dual function.
 *
 * For coupling constraint sum_i g_i(z_i) <= 0:
 *   λ^{k+1} = max(0, λ^k + α_k * sum_i g_i(z_i^k))
 *
 * Step size rules:
 *   - Constant: α_k = α
 *   - Diminishing: α_k = α_0 / sqrt(k)
 *   - Polyak: α_k = (f^k - f*) / ||g^k||^2  (requires f* estimate)
 */
typedef enum {
    DMPC_STEPSIZE_CONSTANT,
    DMPC_STEPSIZE_DIMINISHING,
    DMPC_STEPSIZE_POLYAK
} DmpcStepSizeRule;

double dmpc_subgradient_step_size(DmpcStepSizeRule rule, int iteration,
                                   double f_current, double f_best,
                                   double grad_norm, double alpha_0);

/* ── Distributed Coordinate Descent ────────────────────── */

/**
 * Coordinate descent for separable problems with sparse coupling.
 *
 * Each agent optimizes over its own variables while neighbors' variables
 * are fixed. Convergence to block-coordinate minimum guaranteed for
 * convex problems with separable nonsmooth parts.
 *
 * Reference: Tseng (2001), "Convergence of a block coordinate descent
 * method for nondifferentiable minimization", JOTA.
 */
bool dmpc_coordinate_descent_step(DmpcAgent** agents, int n_agents,
                                   const DmpcConfig* cfg,
                                   DmpcPrediction** preds,
                                   int* iter_count, double* prim_res);

#endif /* DMPC_DECOMPOSITION_H */
