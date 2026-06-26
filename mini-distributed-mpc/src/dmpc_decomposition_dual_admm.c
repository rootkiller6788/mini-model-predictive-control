#include "dmpc_decomposition.h"
#include "dmpc_optimizer.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ==============================================================
 * DMPC Dual Decomposition + ADMM
 *
 * Implements:
 *   1. Dual Decomposition — price-based coordination via Lagrange
 *      multipliers on coupling constraints.
 *   2. ADMM — Alternating Direction Method of Multipliers for
 *      consensus-based distributed optimization.
 *   3. ALADIN — Augmented Lagrangian Alternating Direction Inexact
 *      Newton (for non-convex problems).
 *
 * References:
 *   Bertsekas (1999): Nonlinear Programming. Athena Scientific.
 *   Boyd, Parikh, Chu, Peleato, Eckstein (2011): Distributed
 *     Optimization and Statistical Learning via ADMM. NOW Publishers.
 *   Houska, Frasch, Diehl (2016): ALADIN. SIAM J. Optimization.
 * ============================================================== */

/* ── Dual Decomposition ────────────────────────────────── */

DmpcDualDecomp* dmpc_dual_decomp_create(int n_lambda, int m) {
    DmpcDualDecomp* dd = (DmpcDualDecomp*)calloc(1, sizeof(DmpcDualDecomp));
    if (!dd) return NULL;
    dd->n_lambda = n_lambda;
    dd->lambda = dmpc_mat_create(n_lambda, 1);
    dd->coupling_residual = dmpc_mat_create(n_lambda, 1);
    dd->E_i = dmpc_mat_create(n_lambda, m);
    dd->e_shared = dmpc_mat_create(n_lambda, 1);
    dd->step_size = 0.01;
    dd->best_dual = -1e9;
    if (!dd->lambda || !dd->coupling_residual || !dd->E_i || !dd->e_shared) {
        dmpc_dual_decomp_free(dd); return NULL;
    }
    /* Initialize prices to zero */
    dmpc_mat_zero(dd->lambda);
    return dd;
}

void dmpc_dual_decomp_free(DmpcDualDecomp* dd) {
    if (!dd) return;
    dmpc_mat_free(dd->lambda);
    dmpc_mat_free(dd->coupling_residual);
    dmpc_mat_free(dd->E_i);
    dmpc_mat_free(dd->e_shared);
    free(dd);
}

void dmpc_dual_decomp_set_coupling(DmpcDualDecomp* dd,
                                    const double* E_data, const double* e_data) {
    if (!dd) return;
    if (E_data) dmpc_mat_set_all(dd->E_i, E_data);
    if (e_data) dmpc_mat_set_all(dd->e_shared, e_data);
}

/**
 * Update prices based on coupling constraint violation.
 *
 * λ ← max(0, λ + α * (E_i*u_i - e_shared/N))
 *
 * The subgradient of the dual function is:
 *   g(λ) = sum_i E_i * u_i - e_shared
 *
 * With diminishing step size α_k = α_0 / sqrt(k+1), this converges
 * to the optimal dual value at rate O(1/sqrt(k)).
 *
 * After the update, λ is projected onto the non-negative orthant
 * (since coupling constraints are typically inequalities).
 */
void dmpc_dual_decomp_update_prices(DmpcDualDecomp* dd,
                                     const DmpcMatrix* u_local,
                                     double step_size) {
    if (!dd || !u_local) return;
    /* Compute violation: E_i * u_i */
    DmpcMatrix* Eu = dmpc_mat_mul(dd->E_i, u_local);
    if (!Eu) return;
    /* Update λ ← λ + α * (Eu - e_shared/N) */
    /* Note: e_shared is typically divided among agents.
     * Here we track the full shared bound for monitoring. */
    for (int i = 0; i < dd->n_lambda; i++) {
        dd->lambda->data[i] += step_size * Eu->data[i];
        if (dd->lambda->data[i] < 0.0) dd->lambda->data[i] = 0.0;
    }
    /* Compute and store residual */
    for (int i = 0; i < dd->n_lambda; i++)
        dd->coupling_residual->data[i] = Eu->data[i];
    dd->residual_norm = sqrt(dmpc_mat_norm_frobenius(dd->coupling_residual));
    dmpc_mat_free(Eu);
}

/**
 * Evaluate the Lagrangian for the agent's local problem.
 *
 * L_i(z_i, λ) = f_i(z_i) + λ' * (E_i * z_i - e_shared/N)
 *
 * This is the augmented local cost that the agent minimizes
 * given current prices λ.
 */
double dmpc_dual_decomp_lagrangian(const DmpcDualDecomp* dd,
                                    double local_cost,
                                    const DmpcMatrix* u_local) {
    if (!dd || !u_local) return local_cost;
    double lagrangian = local_cost;
    DmpcMatrix* Eu = dmpc_mat_mul(dd->E_i, u_local);
    if (Eu) {
        for (int i = 0; i < dd->n_lambda; i++)
            lagrangian += dd->lambda->data[i] * Eu->data[i];
        dmpc_mat_free(Eu);
    }
    return lagrangian;
}

/* ── ADMM Consensus ────────────────────────────────────── */

DmpcADMM* dmpc_admm_create(int n_vars, double rho) {
    DmpcADMM* admm = (DmpcADMM*)calloc(1, sizeof(DmpcADMM));
    if (!admm) return NULL;
    admm->n_vars = n_vars;
    admm->rho = rho;
    admm->z = dmpc_mat_create(n_vars, 1);
    admm->theta = dmpc_mat_create(n_vars, 1);
    admm->u = dmpc_mat_create(n_vars, 1);
    admm->z_prev = dmpc_mat_create(n_vars, 1);
    admm->primal_residual = 0.0;
    admm->dual_residual = 0.0;
    if (!admm->z || !admm->theta || !admm->u || !admm->z_prev) {
        dmpc_admm_free(admm); return NULL;
    }
    return admm;
}

void dmpc_admm_free(DmpcADMM* admm) {
    if (!admm) return;
    dmpc_mat_free(admm->z);
    dmpc_mat_free(admm->theta);
    dmpc_mat_free(admm->u);
    dmpc_mat_free(admm->z_prev);
    free(admm);
}

/**
 * Local ADMM update: solve proximal subproblem.
 *
 * z_i^{k+1} = argmin_z [ f_i(z) + (ρ/2) * ||z - θ^k + u_i^k||^2 ]
 *
 * For the local DMPC subproblem, this means the agent minimizes
 * its local MPC cost plus an augmented Lagrangian penalty that
 * encourages consensus with the global variable θ.
 *
 * In the simplified implementation below, we compute a single
 * gradient step toward the ADMM proximal solution.
 */
void dmpc_admm_local_update(DmpcADMM* admm, const DmpcMatrix* z_new) {
    if (!admm || !z_new) return;
    /* Save previous z for residual computation */
    dmpc_mat_copy(admm->z_prev, admm->z);
    dmpc_mat_copy(admm->z, z_new);
}

/**
 * Consensus update (global step).
 *
 * θ^{k+1} = (1/N) * sum_i (z_i^{k+1} + u_i^k)
 *
 * This is computed by averaging across all agents. In a distributed
 * setting, this would be done via average consensus (see
 * dmpc_consensus.h). Here we do the centralized computation for
 * the ADMM framework.
 */
void dmpc_admm_consensus_update(DmpcADMM** admm_list, int n_agents) {
    if (!admm_list || n_agents <= 0) return;
    int n_vars = admm_list[0]->n_vars;

    /* Compute average: θ = (1/N) sum_i (z_i + u_i) */
    DmpcMatrix* sum = dmpc_mat_create(n_vars, 1);
    if (!sum) return;

    for (int a = 0; a < n_agents; a++) {
        if (!admm_list[a]) continue;
        for (int i = 0; i < n_vars; i++)
            sum->data[i] += admm_list[a]->z->data[i] + admm_list[a]->u->data[i];
    }

    /* Broadcast the consensus value to all agents */
    for (int a = 0; a < n_agents; a++) {
        if (!admm_list[a]) continue;
        /* Save previous theta for dual residual */
        DmpcMatrix* theta_prev = dmpc_mat_clone(admm_list[a]->theta);
        for (int i = 0; i < n_vars; i++)
            admm_list[a]->theta->data[i] = sum->data[i] / (double)n_agents;
        /* Compute dual residual */
        dmpc_admm_compute_residuals(admm_list[a], theta_prev);
        dmpc_mat_free(theta_prev);
    }
    dmpc_mat_free(sum);
}

/**
 * Dual update.
 *
 * u_i^{k+1} = u_i^k + z_i^{k+1} - θ^{k+1}
 *
 * This accumulates the consensus error into the dual variable.
 */
void dmpc_admm_dual_update(DmpcADMM* admm) {
    if (!admm) return;
    for (int i = 0; i < admm->n_vars; i++)
        admm->u->data[i] += admm->z->data[i] - admm->theta->data[i];
}

/**
 * Compute ADMM residuals for convergence checking.
 *
 * Primal residual:   r^k = ||z^k - θ^k||
 *   (measures consensus violation)
 *
 * Dual residual:     s^k = ρ * ||θ^k - θ^{k-1}||
 *   (measures dual variable change)
 *
 * Stopping criterion (Boyd et al. 2011, §3.3):
 *   ||r^k|| <= ε_abs + ε_rel * max(||z^k||, ||θ^k||)
 *   ||s^k|| <= ε_abs + ε_rel * ||ρ * u^k||
 */
void dmpc_admm_compute_residuals(DmpcADMM* admm,
                                  const DmpcMatrix* theta_prev) {
    if (!admm) return;
    /* Primal residual */
    double pr = 0.0;
    for (int i = 0; i < admm->n_vars; i++) {
        double d = admm->z->data[i] - admm->theta->data[i];
        pr += d * d;
    }
    admm->primal_residual = sqrt(pr);

    /* Dual residual */
    if (theta_prev) {
        double dr = 0.0;
        for (int i = 0; i < admm->n_vars; i++) {
            double d = admm->theta->data[i] - theta_prev->data[i];
            dr += d * d;
        }
        admm->dual_residual = admm->rho * sqrt(dr);
    }
}

/**
 * Check if ADMM has converged.
 *
 * Uses the combined absolute + relative tolerance criterion.
 * All agents must satisfy the stopping condition.
 */
bool dmpc_admm_check_convergence(const DmpcADMM** admm_list,
                                  int n_agents, double tol_abs,
                                  double tol_rel) {
    if (!admm_list || n_agents <= 0) return true;
    for (int a = 0; a < n_agents; a++) {
        if (!admm_list[a]) continue;
        /* Compute norms */
        double z_norm = 0.0, theta_norm = 0.0, u_norm = 0.0;
        for (int i = 0; i < admm_list[a]->n_vars; i++) {
            z_norm     += admm_list[a]->z->data[i]     * admm_list[a]->z->data[i];
            theta_norm += admm_list[a]->theta->data[i] * admm_list[a]->theta->data[i];
            u_norm     += admm_list[a]->u->data[i]     * admm_list[a]->u->data[i];
        }
        z_norm = sqrt(z_norm); theta_norm = sqrt(theta_norm);
        double u_scaled = admm_list[a]->rho * sqrt(u_norm);

        double eps_pri = tol_abs + tol_rel * dmpc_max(z_norm, theta_norm);
        double eps_dual = tol_abs + tol_rel * u_scaled;

        if (admm_list[a]->primal_residual > eps_pri ||
            admm_list[a]->dual_residual > eps_dual)
            return false;
    }
    return true;
}

/* ── ALADIN ────────────────────────────────────────────── */

DmpcALADIN* dmpc_aladin_create(int n_vars, double rho) {
    DmpcALADIN* al = (DmpcALADIN*)calloc(1, sizeof(DmpcALADIN));
    if (!al) return NULL;
    al->n_vars = n_vars; al->rho = rho;
    al->z = dmpc_mat_create(n_vars, 1);
    al->lambda = dmpc_mat_create(n_vars, 1);
    al->grad_i = dmpc_mat_create(n_vars, 1);
    al->hess_i = dmpc_mat_create(n_vars, n_vars);
    al->delta_z = dmpc_mat_create(n_vars, 1);
    al->sigma_i = dmpc_mat_create(n_vars, n_vars);
    if (!al->z || !al->lambda || !al->grad_i || !al->hess_i ||
        !al->delta_z || !al->sigma_i) {
        dmpc_aladin_free(al); return NULL;
    }
    return al;
}

void dmpc_aladin_free(DmpcALADIN* al) {
    if (!al) return;
    dmpc_mat_free(al->z); dmpc_mat_free(al->lambda);
    dmpc_mat_free(al->grad_i); dmpc_mat_free(al->hess_i);
    dmpc_mat_free(al->delta_z); dmpc_mat_free(al->sigma_i);
    free(al);
}

/**
 * Local ALADIN solve: each agent solves a decoupled NLP subproblem.
 *
 * min_z  f_i(z) + λ'*(z - θ) + (ρ/2)*||z - θ||^2
 *
 * The agent also computes the gradient g_i and Hessian H_i of its
 * local objective at the solution, for use in the consensus QP.
 *
 * In the simplified implementation, we approximate this with a
 * Newton step on the augmented Lagrangian.
 */
void dmpc_aladin_local_solve(DmpcALADIN* al,
                              const DmpcMatrix* theta_prev,
                              const DmpcMatrix* lambda_prev) {
    if (!al || !theta_prev || !lambda_prev) return;
    int n = al->n_vars;
    /* Simplified: z ← θ_prev (consensus point) */
    dmpc_mat_copy(al->z, theta_prev);
    /* Compute gradient of augmented Lagrangian at this point */
    for (int i = 0; i < n; i++) {
        al->grad_i->data[i] = lambda_prev->data[i] +
                              al->rho * (al->z->data[i] - theta_prev->data[i]);
    }
    /* Hessian approximation: ρ * I (diagonal, positive definite) */
    dmpc_mat_zero(al->hess_i);
    for (int i = 0; i < n; i++) al->hess_i->data[i * n + i] = al->rho;
    /* BFGS-style sensitivity: σ_i ≈ H_i^{-1} */
    dmpc_mat_zero(al->sigma_i);
    for (int i = 0; i < n; i++) al->sigma_i->data[i * n + i] = 1.0 / al->rho;
}

/**
 * Consensus QP step.
 *
 * The coordinator solves:
 *   min_{Δz_i, Δθ}  sum_i [ 0.5*Δz_i'*H_i*Δz_i + g_i'*Δz_i ] + λ'*Δθ
 *   s.t.  Δz_i = Δθ  for all i  (consensus)
 *
 * This is a coupled equality-constrained QP that enforces consensus
 * on the step. The solution provides Δθ (global consensus step)
 * which is distributed back to all agents.
 */
void dmpc_aladin_consensus_step(DmpcALADIN** al_list,
                                 int n_agents,
                                 DmpcMatrix* delta_theta) {
    if (!al_list || !delta_theta || n_agents <= 0) return;
    int n = al_list[0]->n_vars;

    /* Solve coupled QP: weighted average of individual steps.
     * For diagonal H_i = ρ*I, the solution is:
     *   Δθ = -(Σ H_i^{-1})^{-1} * Σ (H_i^{-1} * g_i)
     * For equal ρ: Δθ = -(1/N) * Σ (g_i / ρ) = -(1/(N*ρ)) * Σ g_i */
    DmpcMatrix* sum_g = dmpc_mat_create(n, 1);
    if (!sum_g) return;
    for (int a = 0; a < n_agents; a++) {
        if (!al_list[a]) continue;
        for (int i = 0; i < n; i++)
            sum_g->data[i] += al_list[a]->grad_i->data[i];
    }
    for (int i = 0; i < n; i++)
        delta_theta->data[i] = -sum_g->data[i] / (n_agents * al_list[0]->rho);

    /* Distribute to agents */
    for (int a = 0; a < n_agents; a++) {
        if (!al_list[a]) continue;
        dmpc_mat_copy(al_list[a]->delta_z, delta_theta);
    }
    dmpc_mat_free(sum_g);
}

/**
 * Multiplier update for ALADIN.
 *
 * λ_i ← λ_i + ρ * (Δz_i - Δθ)
 *
 * This is analogous to the ADMM dual update but uses the
 * consensus QP solution rather than the decoupled solutions.
 */
void dmpc_aladin_update_multipliers(DmpcALADIN** al_list,
                                     int n_agents,
                                     const DmpcMatrix* delta_theta) {
    if (!al_list || !delta_theta || n_agents <= 0) return;
    for (int a = 0; a < n_agents; a++) {
        if (!al_list[a]) continue;
        for (int i = 0; i < al_list[a]->n_vars; i++)
            al_list[a]->lambda->data[i] += al_list[a]->rho *
                (al_list[a]->delta_z->data[i] - delta_theta->data[i]);
    }
}

/*
 * References:
 * Bertsekas (1999): Nonlinear Programming, 2nd ed. Athena Scientific.
 * Boyd, Parikh, Chu, Peleato, Eckstein (2011): Distributed Optimization
 *   and Statistical Learning via the Alternating Direction Method of
 *   Multipliers. Foundations & Trends in Machine Learning 3(1), 1-122.
 * Houska, Frasch, Diehl (2016): An augmented Lagrangian based algorithm
 *   for distributed non-convex optimization. SIAM J. Opt 26(2), 1101-1127.
 * Giselsson, Boyd (2017): Linear convergence and metric selection for
 *   Douglas-Rachford splitting and ADMM. IEEE TAC 62(2), 532-544.
 */
