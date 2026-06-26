#include "dmpc_decomposition.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ==============================================================
 * DMPC Primal Decomposition
 *
 * Implements primal decomposition for resource allocation problems
 * where agents share a common resource budget.
 *
 * Problem: min_{u_i} sum_i f_i(u_i)  s.t. sum_i u_i <= U_total
 *
 * The primal master allocates resource quotas t_i to each agent.
 * Each agent solves: min f_i(u_i) s.t. u_i <= t_i
 * The master adjusts t_i based on marginal costs (subgradients).
 *
 * Convergence: O(1/sqrt(k)) for diminishing step sizes.
 *
 * References:
 *   Palomar & Chiang (2006): Tutorial on decomposition methods. IEEE JSAC.
 *   Bertsekas (1999): Nonlinear Programming. Athena Scientific.
 *   Boyd et al. (2007): Convex Optimization, §5.5. Cambridge.
 * ============================================================== */

/* ── Primal Decomposition ──────────────────────────────── */

DmpcPrimalDecomp* dmpc_primal_decomp_create(int m) {
    DmpcPrimalDecomp* pd = (DmpcPrimalDecomp*)calloc(1, sizeof(DmpcPrimalDecomp));
    if (!pd) return NULL;
    pd->t_alloc      = dmpc_mat_create(m, 1);
    pd->lambda_local = dmpc_mat_create(m, 1);
    pd->lambda_avg   = dmpc_mat_create(m, 1);
    pd->t_total      = dmpc_mat_create(m, 1);
    if (!pd->t_alloc || !pd->lambda_local || !pd->lambda_avg || !pd->t_total) {
        dmpc_primal_decomp_free(pd); return NULL;
    }
    return pd;
}

void dmpc_primal_decomp_free(DmpcPrimalDecomp* pd) {
    if (!pd) return;
    dmpc_mat_free(pd->t_alloc);
    dmpc_mat_free(pd->lambda_local);
    dmpc_mat_free(pd->lambda_avg);
    dmpc_mat_free(pd->t_total);
    free(pd);
}

/**
 * Initial allocation: equal share of total resource.
 * t_i = U_total / N  (feasible since sum_i t_i = U_total)
 */
void dmpc_primal_decomp_allocate(DmpcPrimalDecomp* pd,
                                  const DmpcMatrix* t_total,
                                  int num_agents, int my_idx) {
    if (!pd || !t_total || num_agents <= 0) return;
    dmpc_mat_copy(pd->t_total, t_total);
    for (int i = 0; i < t_total->rows; i++)
        pd->t_alloc->data[i] = t_total->data[i] / (double)num_agents;
    (void)my_idx;
}

/**
 * Update allocation using subgradient projection.
 *
 * t_i ← t_i - α*(λ_i - λ_avg)
 *
 * The update moves allocation from agents with low marginal value
 * to agents with high marginal value.
 *
 * After update, project t onto the simplex: sum_i t_i = U_total, t_i >= 0.
 */
void dmpc_primal_decomp_update(DmpcPrimalDecomp* pd,
                                const DmpcMatrix* lambda_local,
                                const DmpcMatrix* lambda_avg,
                                double step_size) {
    if (!pd || !lambda_local || !lambda_avg) return;
    int m = pd->t_alloc->rows;

    /* Update allocation */
    for (int i = 0; i < m; i++)
        pd->t_alloc->data[i] -= step_size * (lambda_local->data[i] - lambda_avg->data[i]);

    /* Project onto non-negative orthant */
    for (int i = 0; i < m; i++)
        if (pd->t_alloc->data[i] < 0.0) pd->t_alloc->data[i] = 0.0;

    /* Project onto simplex: sum_i t_i = U_total
     * If sum exceeds total, scale down proportionally.
     * If sum is less than total, distribute remainder equally. */
    double sum = 0.0, total = 0.0;
    for (int i = 0; i < m; i++) {
        sum += pd->t_alloc->data[i];
        total += pd->t_total->data[i];
    }
    if (total < DMPC_EPSILON) return;
    if (fabs(sum - total) < DMPC_EPSILON) return;

    if (sum > total) {
        /* Scale down: the simplex projection requires sorting,
         * here we use a simplified uniform scaling that preserves
         * feasibility but may not be the exact Euclidean projection. */
        double scale = total / sum;
        for (int i = 0; i < m; i++) pd->t_alloc->data[i] *= scale;
    } else {
        /* Distribute the slack equally among positive allocations */
        double slack = total - sum;
        int n_pos = 0;
        for (int i = 0; i < m; i++) if (pd->t_alloc->data[i] > DMPC_EPSILON) n_pos++;
        if (n_pos > 0) {
            double add = slack / n_pos;
            for (int i = 0; i < m; i++)
                if (pd->t_alloc->data[i] > DMPC_EPSILON) pd->t_alloc->data[i] += add;
        }
    }

    /* Store local lambda */
    dmpc_mat_copy(pd->lambda_local, lambda_local);
    dmpc_mat_copy(pd->lambda_avg, lambda_avg);
}

/**
 * Compute maximum allocation disagreement across agents.
 *
 * This serves as a convergence measure: when all agents agree
 * on the allocation (or the marginal costs are equalized),
 * the primal decomposition has converged.
 */
double dmpc_primal_decomp_consensus_error(const DmpcPrimalDecomp** pds, int num_agents) {
    if (!pds || num_agents <= 1) return 0.0;
    /* Compute mean lambda */
    int m = pds[0]->lambda_local->rows;
    DmpcMatrix* lambda_mean = dmpc_mat_create(m, 1);
    if (!lambda_mean) return 1e9;
    for (int a = 0; a < num_agents; a++)
        for (int i = 0; i < m; i++)
            lambda_mean->data[i] += pds[a]->lambda_local->data[i];
    for (int i = 0; i < m; i++) lambda_mean->data[i] /= num_agents;
    /* Compute max deviation */
    double max_err = 0.0;
    for (int a = 0; a < num_agents; a++) {
        double err = 0.0;
        for (int i = 0; i < m; i++) {
            double d = pds[a]->lambda_local->data[i] - lambda_mean->data[i];
            err += d * d;
        }
        if (sqrt(err) > max_err) max_err = sqrt(err);
    }
    dmpc_mat_free(lambda_mean);
    return max_err;
}

/* ── Subgradient Step Size Rules ───────────────────────── */

/**
 * Compute step size for subgradient methods based on chosen rule.
 *
 * - Constant: α_k = α_0 (not guaranteed to converge but simple)
 * - Diminishing: α_k = α_0 / sqrt(k+1) (guaranteed O(1/sqrt(k)))
 * - Polyak: α_k = (f_k - f*) / ||g_k||^2 (optimal if f* known)
 *
 * Reference: Boyd, Xiao, Mutapcic (2003): Subgradient Methods. Stanford.
 */
double dmpc_subgradient_step_size(DmpcStepSizeRule rule, int iteration,
                                   double f_current, double f_best,
                                   double grad_norm, double alpha_0) {
    switch (rule) {
        case DMPC_STEPSIZE_CONSTANT:
            return alpha_0;
        case DMPC_STEPSIZE_DIMINISHING:
            return alpha_0 / sqrt((double)(iteration + 1));
        case DMPC_STEPSIZE_POLYAK:
            if (grad_norm < DMPC_EPSILON) return 0.0;
            return (f_current - f_best) / (grad_norm * grad_norm);
        default:
            return alpha_0;
    }
}

/* ── Block Coordinate Descent for Distributed DMPC ─────── */

/**
 * One round of block coordinate descent for DMPC.
 *
 * Each agent i optimizes its local MPC problem with neighbors'
 * trajectories fixed at their current values. Agents update
 * sequentially (Gauss-Seidel style) or in parallel (Jacobi style).
 *
 * For sequential: each agent uses most recent neighbor trajectories.
 * For parallel: all agents use trajectories from previous iteration.
 *
 * Returns true if the overall primal residual has dropped below
 * convergence tolerance.
 *
 * Reference: Tseng (2001): Convergence of block coordinate descent.
 *             JOTA 109(3), 475-494.
 */
bool dmpc_coordinate_descent_step(DmpcAgent** agents, int n_agents,
                                   const DmpcConfig* cfg,
                                   DmpcPrediction** preds,
                                   int* iter_count, double* prim_res) {
    if (!agents || !cfg || !preds || n_agents <= 0) return false;

    double max_change = 0.0;
    int max_iter = cfg->max_iterations;

    for (int iter = 0; iter < max_iter; iter++) {
        max_change = 0.0;

        /* Each agent updates its prediction */
        for (int i = 0; i < n_agents; i++) {
            if (!agents[i] || !preds[i]) continue;

            DmpcMatrix* U_old = dmpc_mat_clone(preds[i]->U);
            if (!U_old) continue;

            /* Build neighbor state arrays for coupling */
            const DmpcMatrix* neighbor_states[DMPC_MAX_NEIGHBORS];
            for (int ng = 0; ng < agents[i]->num_neighbors; ng++) {
                int nid = agents[i]->neighbor_ids[ng];
                neighbor_states[ng] = (nid >= 0 && nid < n_agents && preds[nid])
                                       ? preds[nid]->X : NULL;
            }

            /* Solve local subproblem (simplified: gradient step) */
            /* In a full implementation, this would call the QP solver.
             * Here we do one projected gradient step as an SQP iteration. */
            int mN = agents[i]->m * agents[i]->N;
            for (int v = 0; v < mN; v++) {
                /* Move toward unconstrained optimum */
                double grad = 0.0;
                for (int w = 0; w < mN; w++)
                    grad += agents[i]->R->data[(v % agents[i]->m) * agents[i]->m + (w % agents[i]->m)] * preds[i]->U->data[w];
                preds[i]->U->data[v] -= 0.1 * grad;
                /* Project onto input bounds */
                if (preds[i]->U->data[v] < agents[i]->u_min->data[v % agents[i]->m])
                    preds[i]->U->data[v] = agents[i]->u_min->data[v % agents[i]->m];
                if (preds[i]->U->data[v] > agents[i]->u_max->data[v % agents[i]->m])
                    preds[i]->U->data[v] = agents[i]->u_max->data[v % agents[i]->m];
            }

            /* Rollout to get new state prediction */
            dmpc_agent_rollout(agents[i], preds[i]->U, neighbor_states, preds[i]->X);
            preds[i]->cost = dmpc_agent_cost(agents[i], preds[i]->X, preds[i]->U);

            /* Track change */
            double change = 0.0;
            for (int v = 0; v < mN; v++) {
                double dv = preds[i]->U->data[v] - U_old->data[v];
                change += dv * dv;
            }
            if (sqrt(change) > max_change) max_change = sqrt(change);

            dmpc_mat_free(U_old);
        }

        *iter_count = iter + 1;
        *prim_res = max_change;

        if (max_change < cfg->convergence_tol) return true;
    }
    return (max_change < cfg->convergence_tol);
}

/*
 * References:
 * Palomar, Chiang (2006): A tutorial on decomposition methods for
 *   network utility maximization. IEEE JSAC 24(8), 1439-1451.
 * Bertsekas (1999): Nonlinear Programming, 2nd ed. Athena Scientific.
 * Tseng (2001): Convergence of block coordinate descent method.
 *   JOTA 109(3), 475-494.
 */
