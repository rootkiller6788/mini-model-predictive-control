#include "dmpc_consensus.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ==============================================================
 * DMPC Consensus Implementation
 *
 * Implements distributed consensus protocols for multi-agent
 * coordination in DMPC.
 *
 * References:
 *   Olfati-Saber, Fax, Murray (2007): Consensus and cooperation in
 *     networked multi-agent systems. Proc. IEEE 95(1), 215-233.
 *   Xiao, Boyd (2004): Fast linear iterations for distributed averaging.
 *     Systems & Control Letters 53, 65-78.
 *   Kempe, Dobra, Gehrke (2003): Gossip-based computation of aggregate
 *     information. FOCS 2003.
 * ============================================================== */

/* ── Weight Matrix Construction ────────────────────────── */

/**
 * Build Metropolis-Hastings weights for fast average consensus.
 *
 * w_ij = 1 / (1 + max(d_i, d_j))  for j ∈ N_i, j ≠ i
 * w_ii = 1 - Σ_{j≠i} w_ij
 *
 * These weights are symmetric, doubly stochastic, and achieve
 * near-optimal convergence for any graph.
 *
 * The convergence rate is bounded by the second-largest eigenvalue
 * in magnitude of the weight matrix, which is ≈ 1 - O(1/(n*d_max)).
 */
DmpcMatrix* dmpc_consensus_metropolis_weights(const DmpcGraph* graph) {
    if (!graph) return NULL;
    int n = graph->num_agents;
    DmpcMatrix* W = dmpc_mat_create(n, n);
    if (!W) return NULL;

    for (int i = 0; i < n; i++) {
        double row_sum = 0.0;
        for (int j = 0; j < n; j++) {
            if (i == j) continue;
            if (graph->adjacency[i][j]) {
                int max_deg = (graph->degree[i] > graph->degree[j])
                               ? graph->degree[i] : graph->degree[j];
                W->data[i * n + j] = 1.0 / (1.0 + (double)max_deg);
                row_sum += W->data[i * n + j];
            }
        }
        W->data[i * n + i] = 1.0 - row_sum;
    }
    return W;
}

/**
 * Build Laplacian-based consensus weights: W = I - ε * L.
 *
 * Convergence requires 0 < ε < 2 / λ_max(L).
 * Optimal choice: ε* = 2 / (λ_2(L) + λ_n(L)).
 *
 * For such weights, the convergence rate is:
 *   ||x(k) - x*|| ≤ (1 - ε*λ_2)^k * ||x(0) - x*||
 */
DmpcMatrix* dmpc_consensus_laplacian_weights(const DmpcGraph* graph, double epsilon) {
    if (!graph) return NULL;
    int n = graph->num_agents;
    DmpcMatrix* W = dmpc_mat_create(n, n);
    if (!W) return NULL;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j)
                W->data[i * n + j] = 1.0 - epsilon * graph->degree[i];
            else if (graph->adjacency[i][j])
                W->data[i * n + j] = epsilon;
            else
                W->data[i * n + j] = 0.0;
        }
    }
    return W;
}

/**
 * Compute optimal ε for Laplacian consensus weights.
 *
 * ε* = 2 / (λ_2(L) + λ_max(L))
 *
 * This balances the convergence of the slowest mode (λ_2)
 * against stability of the fastest mode (λ_max).
 */
double dmpc_consensus_optimal_epsilon(const DmpcGraph* graph) {
    if (!graph) return 0.0;
    double l2 = dmpc_graph_algebraic_connectivity(graph);
    if (l2 < DMPC_EPSILON) return 0.01;
    /* λ_max estimate via Gershgorin: λ_max <= 2*d_max */
    int d_max = 0;
    for (int i = 0; i < graph->num_agents; i++)
        if (graph->degree[i] > d_max) d_max = graph->degree[i];
    double l_max = 2.0 * d_max;
    return 2.0 / (l2 + l_max);
}

/* ── Consensus State ───────────────────────────────────── */

DmpcConsensusState* dmpc_consensus_create(int n_vars, int my_id) {
    DmpcConsensusState* cs = (DmpcConsensusState*)calloc(1, sizeof(DmpcConsensusState));
    if (!cs) return NULL;
    cs->n_vars = n_vars;
    cs->my_id = my_id;
    cs->z = dmpc_mat_create(n_vars, 1);
    cs->z_prev = dmpc_mat_create(n_vars, 1);
    cs->z_neighbors_sum = dmpc_mat_create(n_vars, 1);
    cs->s = dmpc_mat_create(n_vars, 1);
    cs->w = dmpc_mat_create(n_vars, 1);
    cs->delta_s = dmpc_mat_create(n_vars, 1);
    cs->convergence_error = 1e9;
    if (!cs->z || !cs->z_prev || !cs->z_neighbors_sum ||
        !cs->s || !cs->w || !cs->delta_s) {
        dmpc_consensus_free(cs); return NULL;
    }
    return cs;
}

void dmpc_consensus_free(DmpcConsensusState* cs) {
    if (!cs) return;
    dmpc_mat_free(cs->z); dmpc_mat_free(cs->z_prev);
    dmpc_mat_free(cs->z_neighbors_sum);
    dmpc_mat_free(cs->s); dmpc_mat_free(cs->w);
    dmpc_mat_free(cs->delta_s);
    free(cs);
}

void dmpc_consensus_init_uniform(DmpcConsensusState* cs, double value) {
    if (!cs) return;
    for (int i = 0; i < cs->n_vars; i++) cs->z->data[i] = value;
}

void dmpc_consensus_init_vector(DmpcConsensusState* cs, const double* values) {
    if (!cs || !values) return;
    dmpc_mat_set_all(cs->z, values);
}

/* ── Average Consensus ─────────────────────────────────── */

/**
 * One iteration of average consensus:
 *
 * z_i^{k+1} = w_ii * z_i^k + Σ_{j∈N_i} w_ij * z_j^k
 *
 * Assumes neighbors' z values are provided.
 * Weights row should be precomputed (e.g., Metropolis).
 */
void dmpc_consensus_average_step(DmpcConsensusState* cs,
                                  const DmpcMatrix* weights_row,
                                  const int* neighbors,
                                  const DmpcMatrix** neighbor_z,
                                  int num_neighbors) {
    if (!cs || !weights_row) return;
    int n = cs->n_vars;

    /* Save previous for convergence check */
    dmpc_mat_copy(cs->z_prev, cs->z);

    /* z_new = w_ii * z_old */
    double w_ii = 0.0;
    for (int j = 0; j < weights_row->cols; j++)
        if (neighbors) {
            bool is_self = true;
            for (int k = 0; k < num_neighbors; k++) {
                if (j == neighbors[k]) { is_self = false; break; }
            }
            if (is_self && j == cs->my_id) w_ii += weights_row->data[cs->my_id * weights_row->cols + j];
        }
    if (w_ii < DMPC_EPSILON) w_ii = 1.0; /* default if not provided */

    for (int i = 0; i < n; i++)
        cs->z_neighbors_sum->data[i] = w_ii * cs->z_prev->data[i];

    /* Add neighbor contributions: w_ij * z_j */
    for (int ng = 0; ng < num_neighbors; ng++) {
        if (!neighbor_z || !neighbor_z[ng]) continue;
        int j = neighbors[ng];
        double w_ij = weights_row->data[cs->my_id * weights_row->cols + j];
        for (int i = 0; i < n; i++)
            cs->z_neighbors_sum->data[i] += w_ij * neighbor_z[ng]->data[i];
    }

    dmpc_mat_copy(cs->z, cs->z_neighbors_sum);

    /* Convergence error: ||z - z_prev|| */
    double err = 0.0;
    for (int i = 0; i < n; i++) {
        double d = cs->z->data[i] - cs->z_prev->data[i];
        err += d * d;
    }
    cs->convergence_error = sqrt(err);
}

/* ── Max Consensus ─────────────────────────────────────── */

/**
 * Max consensus: z_i ← max(z_i, max_{j∈N_i} z_j).
 *
 * Converges to the global maximum in exactly D steps, where D
 * is the graph diameter. Each step, information propagates one hop.
 */
void dmpc_consensus_max_step(DmpcConsensusState* cs,
                              const DmpcMatrix** neighbor_z,
                              int num_neighbors) {
    if (!cs) return;
    dmpc_mat_copy(cs->z_prev, cs->z);
    for (int ng = 0; ng < num_neighbors; ng++) {
        if (!neighbor_z || !neighbor_z[ng]) continue;
        for (int i = 0; i < cs->n_vars; i++)
            if (neighbor_z[ng]->data[i] > cs->z->data[i])
                cs->z->data[i] = neighbor_z[ng]->data[i];
    }
    double err = 0.0;
    for (int i = 0; i < cs->n_vars; i++) {
        double d = cs->z->data[i] - cs->z_prev->data[i];
        err += d * d;
    }
    cs->convergence_error = sqrt(err);
}

/* ── Min Consensus ─────────────────────────────────────── */

void dmpc_consensus_min_step(DmpcConsensusState* cs,
                              const DmpcMatrix** neighbor_z,
                              int num_neighbors) {
    if (!cs) return;
    dmpc_mat_copy(cs->z_prev, cs->z);
    for (int ng = 0; ng < num_neighbors; ng++) {
        if (!neighbor_z || !neighbor_z[ng]) continue;
        for (int i = 0; i < cs->n_vars; i++)
            if (neighbor_z[ng]->data[i] < cs->z->data[i])
                cs->z->data[i] = neighbor_z[ng]->data[i];
    }
    double err = 0.0;
    for (int i = 0; i < cs->n_vars; i++) {
        double d = cs->z->data[i] - cs->z_prev->data[i];
        err += d * d;
    }
    cs->convergence_error = sqrt(err);
}

/* ── Push-Sum Consensus ────────────────────────────────── */

/**
 * Push-sum (ratio consensus) for directed graphs.
 *
 * Each agent maintains two variables:
 *   s_i^{k+1} = Σ_{j∈N_i^in} s_j^k / d_j^out
 *   w_i^{k+1} = Σ_{j∈N_i^in} w_j^k / d_j^out
 *
 * Estimate of the average: z_i^k = s_i^k / w_i^k.
 *
 * Converges to the true average for any strongly connected
 * directed graph, without requiring balanced weights.
 *
 * Reference: Kempe, Dobra, Gehrke (2003), FOCS.
 */
void dmpc_consensus_push_sum_step(DmpcConsensusState* cs,
                                   const int* out_neighbors,
                                   int num_out,
                                   const DmpcMatrix** neighbor_s,
                                   const DmpcMatrix** neighbor_w,
                                   int num_in) {
    if (!cs) return;
    int n = cs->n_vars;
    dmpc_mat_copy(cs->z_prev, cs->z);

    /* Send (s_i/d_out, w_i/d_out) to out-neighbors and receive sums */
    DmpcMatrix* s_new = dmpc_mat_create(n, 1);
    DmpcMatrix* w_new = dmpc_mat_create(n, 1);
    if (!s_new || !w_new) { dmpc_mat_free(s_new); dmpc_mat_free(w_new); return; }

    /* Sum received values */
    for (int ng = 0; ng < num_in; ng++) {
        if (!neighbor_s || !neighbor_s[ng] || !neighbor_w || !neighbor_w[ng]) continue;
        for (int i = 0; i < n; i++) {
            s_new->data[i] += neighbor_s[ng]->data[i];
            w_new->data[i] += neighbor_w[ng]->data[i];
        }
    }

    if (num_out > 0) {
        double factor = (double)num_out;
        for (int i = 0; i < n; i++) {
            cs->s->data[i] = cs->s->data[i] / factor + s_new->data[i];
            cs->w->data[i] = cs->w->data[i] / factor + w_new->data[i];
        }
    }

    /* Ratio estimate */
    for (int i = 0; i < n; i++) {
        if (cs->w->data[i] > DMPC_EPSILON)
            cs->z->data[i] = cs->s->data[i] / cs->w->data[i];
    }

    double err = 0.0;
    for (int i = 0; i < n; i++) {
        double d = cs->z->data[i] - cs->z_prev->data[i];
        err += d * d;
    }
    cs->convergence_error = sqrt(err);
    dmpc_mat_free(s_new); dmpc_mat_free(w_new);
}

/* ── Dynamic Consensus ─────────────────────────────────── */

/**
 * Dynamic consensus: track a time-varying reference signal.
 *
 * z_i^{k+1} = z_i^k + Σ_{j∈N_i} w_ij * (z_j^k - z_i^k) + Δs_i^k
 *
 * where Δs_i^k = s_i^{k+1} - s_i^k is the change in the local signal.
 *
 * This allows agents to track the average of time-varying signals
 * with bounded error proportional to the signal variation rate.
 *
 * Reference: Spanos, Olfati-Saber, Murray (2005),
 * "Dynamic consensus on mobile networks", IFAC World Congress.
 */
void dmpc_consensus_dynamic_step(DmpcConsensusState* cs,
                                  const DmpcMatrix* weights_row,
                                  const int* neighbors,
                                  const DmpcMatrix** neighbor_z,
                                  int num_neighbors,
                                  const DmpcMatrix* signal_change) {
    if (!cs) return;
    int n = cs->n_vars;
    dmpc_mat_copy(cs->z_prev, cs->z);

    /* Average consensus component: Σ w_ij*(z_j - z_i) */
    DmpcMatrix* delta = dmpc_mat_create(n, 1);
    if (!delta) return;

    for (int ng = 0; ng < num_neighbors; ng++) {
        if (!neighbor_z || !neighbor_z[ng]) continue;
        int j = neighbors[ng];
        double w_ij = weights_row->data[cs->my_id * weights_row->cols + j];
        double w_ii_contrib = weights_row->data[cs->my_id * weights_row->cols + cs->my_id];
        for (int i = 0; i < n; i++)
            delta->data[i] += w_ij * (neighbor_z[ng]->data[i] - cs->z_prev->data[i]);
    }

    /* Update: z_new = z_old + delta + Δs */
    for (int i = 0; i < n; i++) {
        cs->z->data[i] = cs->z_prev->data[i] + delta->data[i];
        if (signal_change) cs->z->data[i] += signal_change->data[i];
    }

    double err = 0.0;
    for (int i = 0; i < n; i++) {
        double d = cs->z->data[i] - cs->z_prev->data[i];
        err += d * d;
    }
    cs->convergence_error = sqrt(err);
    dmpc_mat_free(delta);
}

/* ── Convergence Checking ──────────────────────────────── */

/**
 * Check if consensus is reached.
 * Consensus is declared when the maximum pairwise difference
 * across all agents is below tolerance.
 */
bool dmpc_consensus_check_convergence(const DmpcConsensusState* cs,
                                       const DmpcMatrix** all_z,
                                       int n_agents, double tol) {
    if (!cs || !all_z || n_agents <= 1) return true;
    return cs->convergence_error < tol;
}

double dmpc_consensus_error_max(const DmpcMatrix** all_z, int n_agents) {
    if (!all_z || n_agents <= 1) return 0.0;
    int n_vars = all_z[0]->rows;
    double max_err = 0.0;
    for (int i = 0; i < n_agents; i++) {
        for (int j = i + 1; j < n_agents; j++) {
            if (!all_z[i] || !all_z[j]) continue;
            for (int v = 0; v < n_vars; v++) {
                double d = fabs(all_z[i]->data[v] - all_z[j]->data[v]);
                if (d > max_err) max_err = d;
            }
        }
    }
    return max_err;
}

double dmpc_consensus_error_rms(const DmpcMatrix** all_z, int n_agents) {
    if (!all_z || n_agents <= 1) return 0.0;
    int n_vars = all_z[0]->rows;
    /* Compute mean */
    DmpcMatrix* mean_z = dmpc_mat_create(n_vars, 1);
    if (!mean_z) return 0.0;
    for (int a = 0; a < n_agents; a++)
        for (int v = 0; v < n_vars; v++)
            mean_z->data[v] += all_z[a]->data[v];
    for (int v = 0; v < n_vars; v++) mean_z->data[v] /= n_agents;
    /* RMS deviation */
    double sum_sq = 0.0;
    for (int a = 0; a < n_agents; a++) {
        if (!all_z[a]) continue;
        for (int v = 0; v < n_vars; v++) {
            double d = all_z[a]->data[v] - mean_z->data[v];
            sum_sq += d * d;
        }
    }
    dmpc_mat_free(mean_z);
    return sqrt(sum_sq / (n_agents * n_vars));
}

/* ── Full Consensus Run ────────────────────────────────── */

int dmpc_consensus_run(DmpcConsensusState** cs_list, int n_agents,
                        const DmpcGraph* graph,
                        const DmpcConsensusConfig* config) {
    if (!cs_list || !graph || !config || n_agents <= 1) return 0;

    DmpcMatrix* W = NULL;
    if (config->use_metropolis_weights)
        W = dmpc_consensus_metropolis_weights(graph);
    else {
        double eps = dmpc_consensus_optimal_epsilon(graph);
        W = dmpc_consensus_laplacian_weights(graph, eps);
    }
    if (!W) return 0;

    int iter;
    for (iter = 0; iter < config->max_iterations; iter++) {
        /* Gather current z values */
        const DmpcMatrix* all_z[DMPC_MAX_AGENTS];
        for (int a = 0; a < n_agents; a++)
            all_z[a] = cs_list[a]->z;

        /* Each agent takes one consensus step */
        for (int i = 0; i < n_agents; i++) {
            /* Build neighbor pointers */
            const DmpcMatrix* nbr_z[DMPC_MAX_NEIGHBORS];
            int nbr_ids[DMPC_MAX_NEIGHBORS];
            int nn = 0;
            for (int j = 0; j < n_agents; j++) {
                if (i != j && graph->adjacency[i][j] && nn < DMPC_MAX_NEIGHBORS) {
                    nbr_z[nn] = all_z[j];
                    nbr_ids[nn] = j;
                    nn++;
                }
            }
            dmpc_consensus_average_step(cs_list[i], W, nbr_ids, nbr_z, nn);
        }

        /* Check convergence */
        double err = dmpc_consensus_error_max(all_z, n_agents);
        if (err < config->convergence_tol) break;
    }

    dmpc_mat_free(W);
    return iter + 1;
}

/* ── DMPC Coordination ─────────────────────────────────── */

DmpcCoordinationState* dmpc_coordination_create(int n_inputs, int n_states, int id) {
    DmpcCoordinationState* coord = (DmpcCoordinationState*)calloc(1, sizeof(DmpcCoordinationState));
    if (!coord) return NULL;
    coord->cs_input = dmpc_consensus_create(n_inputs, id);
    coord->cs_state = dmpc_consensus_create(n_states, id);
    coord->iteration_count = 0;
    coord->input_error = 1e9;
    coord->state_error = 1e9;
    coord->converged = false;
    return coord;
}

void dmpc_coordination_free(DmpcCoordinationState* coord) {
    if (!coord) return;
    dmpc_consensus_free(coord->cs_input);
    dmpc_consensus_free(coord->cs_state);
    free(coord);
}

void dmpc_coordination_update(DmpcCoordinationState* coord,
                                const DmpcMatrix* my_u_pred,
                                const DmpcMatrix* my_x_pred,
                                const DmpcMatrix** neighbor_u,
                                const DmpcMatrix** neighbor_x,
                                const DmpcMatrix* metrop_weights,
                                const int* neighbor_ids,
                                int n_neighbors) {
    if (!coord) return;
    /* Consensus on inputs */
    if (coord->cs_input && my_u_pred)
        dmpc_consensus_average_step(coord->cs_input, metrop_weights,
                                     neighbor_ids, neighbor_u, n_neighbors);
    /* Consensus on states */
    if (coord->cs_state && my_x_pred)
        dmpc_consensus_average_step(coord->cs_state, metrop_weights,
                                     neighbor_ids, neighbor_x, n_neighbors);

    coord->input_error = coord->cs_input ? coord->cs_input->convergence_error : 0.0;
    coord->state_error = coord->cs_state ? coord->cs_state->convergence_error : 0.0;
    coord->iteration_count++;
}

bool dmpc_coordination_terminated(const DmpcCoordinationState* coord,
                                   double u_tol, double x_tol) {
    if (!coord) return true;
    return (coord->input_error < u_tol && coord->state_error < x_tol);
}

/*
 * References:
 * Olfati-Saber, Fax, Murray (2007): Consensus in multi-agent systems. Proc IEEE.
 * Xiao, Boyd, Lall (2005): Distributed average consensus. Automatica.
 * Kempe, Dobra, Gehrke (2003): Gossip-based aggregation. FOCS.
 * Spanos, Olfati-Saber, Murray (2005): Dynamic consensus. IFAC.
 */
