#ifndef DMPC_CONSENSUS_H
#define DMPC_CONSENSUS_H
#include "dmpc_core.h"

/* ==============================================================
 * DMPC Consensus Protocols
 *
 * Consensus is the process by which agents agree on shared quantities
 * (trajectories, prices, resource allocations) through local
 * communication only.
 *
 * Protocols implemented:
 *
 * 1. Average Consensus (linear iteration)
 *    z_i^{k+1} = w_ii * z_i^k + sum_{j in N_i} w_ij * z_j^k
 *    Converges to average if weights form doubly stochastic matrix.
 *    Reference: Olfati-Saber, Fax, Murray (2007),
 *    "Consensus and cooperation in networked multi-agent systems", Proc IEEE.
 *
 * 2. Max/Min Consensus — converge to global max/min in finite steps
 *    equal to graph diameter.
 *    Reference: Iutzeler, Ciblat, Jakubowicz (2012),
 *    "Analysis of max-consensus algorithms in wireless channels", IEEE TSP.
 *
 * 3. Push-Sum (ratio consensus) — works on directed graphs without
 *    requiring doubly stochastic weights.
 *    Reference: Kempe, Dobra, Gehrke (2003),
 *    "Gossip-based computation of aggregate information", FOCS.
 *
 * 4. Dynamic Consensus — track time-varying signals:
 *    z_i^{k+1} = z_i^k + sum_{j in N_i} w_ij*(z_j^k - z_i^k) + Δs_i^k
 *    Reference: Spanos, Olfati-Saber, Murray (2005),
 *    "Dynamic consensus on mobile networks", IFAC.
 *
 * 5. ADMM Consensus — consensus via augmented Lagrangian (see
 *    dmpc_decomposition.h for the DMPC-specific version).
 *
 * Convergence theory:
 *   - For static undirected graphs: λ_2(L) determines speed
 *   - For time-varying graphs: joint connectivity is sufficient
 *   - Metropolis weights achieve fastest convergence
 *
 * Companion source: dmpc_consensus_impl.c
 * ============================================================== */

/* ── Consensus Configuration ───────────────────────────── */

typedef enum {
    DMPC_CONSENSUS_AVERAGE,
    DMPC_CONSENSUS_MAX,
    DMPC_CONSENSUS_MIN,
    DMPC_CONSENSUS_PUSH_SUM,
    DMPC_CONSENSUS_DYNAMIC
} DmpcConsensusType;

typedef struct {
    DmpcConsensusType type;
    int     max_iterations;
    double  convergence_tol;
    double  mixing_alpha;    /* Metropolis weight parameter, default 0.5 */
    bool    use_metropolis_weights;
} DmpcConsensusConfig;

/* ── Consensus State ───────────────────────────────────── */

typedef struct {
    DmpcMatrix* z;         /* n_vars x 1  current local estimate */
    DmpcMatrix* z_prev;    /* previous estimate (for convergence check) */
    DmpcMatrix* z_neighbors_sum;  /* workspace: sum of neighbor values */
    DmpcMatrix* s;         /* push-sum: sum variable */
    DmpcMatrix* w;         /* push-sum: weight variable */
    DmpcMatrix* delta_s;   /* dynamic consensus: signal change */
    int n_vars;
    int my_id;
    double convergence_error;
} DmpcConsensusState;

/* ── Weight Matrix Construction ────────────────────────── */

/**
 * Build Metropolis-Hastings weights for fast consensus on a graph.
 *
 * w_ij = 1 / (1 + max(d_i, d_j))  for j in N_i, j != i
 * w_ii = 1 - sum_{j != i} w_ij
 *
 * These weights form a doubly stochastic matrix that achieves
 * near-optimal convergence rate for average consensus.
 *
 * Reference: Xiao, Boyd, Lall (2005),
 * "A scheme for robust distributed sensor fusion", IPSN.
 */
DmpcMatrix* dmpc_consensus_metropolis_weights(const DmpcGraph* graph);

/**
 * Build Laplacian-based weights: W = I - ε*L
 * Converges for 0 < ε < 2/λ_max(L).
 * Optimal ε = 2/(λ_2(L) + λ_max(L))
 */
DmpcMatrix* dmpc_consensus_laplacian_weights(const DmpcGraph* graph, double epsilon);

/**
 * Compute optimal step size ε for Laplacian consensus:
 * ε* = 2 / (λ_2(L) + λ_n(L))
 */
double dmpc_consensus_optimal_epsilon(const DmpcGraph* graph);

/* ── Consensus Functions ───────────────────────────────── */

DmpcConsensusState* dmpc_consensus_create(int n_vars, int my_id);
void                dmpc_consensus_free(DmpcConsensusState* cs);
void                dmpc_consensus_init_uniform(DmpcConsensusState* cs, double value);
void                dmpc_consensus_init_vector(DmpcConsensusState* cs,
                                                const double* values);

/* Average consensus: one iteration of z ← W*z */
void dmpc_consensus_average_step(DmpcConsensusState* cs,
                                  const DmpcMatrix* weights_row,
                                  const int* neighbors,
                                  const DmpcMatrix** neighbor_z,
                                  int num_neighbors);

/* Max consensus: z_i = max(z_i, max_{j in N_i} z_j) */
void dmpc_consensus_max_step(DmpcConsensusState* cs,
                              const DmpcMatrix** neighbor_z,
                              int num_neighbors);

/* Min consensus: z_i = min(z_i, min_{j in N_i} z_j) */
void dmpc_consensus_min_step(DmpcConsensusState* cs,
                              const DmpcMatrix** neighbor_z,
                              int num_neighbors);

/* Push-sum consensus: one iteration */
void dmpc_consensus_push_sum_step(DmpcConsensusState* cs,
                                   const int* out_neighbors,
                                   int num_out,
                                   const DmpcMatrix** neighbor_s,
                                   const DmpcMatrix** neighbor_w,
                                   int num_in);

/* Dynamic consensus: track changing reference */
void dmpc_consensus_dynamic_step(DmpcConsensusState* cs,
                                  const DmpcMatrix* weights_row,
                                  const int* neighbors,
                                  const DmpcMatrix** neighbor_z,
                                  int num_neighbors,
                                  const DmpcMatrix* signal_change);

/* Check if consensus reached (max pairwise distance < tol) */
bool dmpc_consensus_check_convergence(const DmpcConsensusState* cs,
                                       const DmpcMatrix** all_z,
                                       int n_agents, double tol);

/* Compute consensus error: max_{i,j} ||z_i - z_j||_∞ */
double dmpc_consensus_error_max(const DmpcMatrix** all_z, int n_agents);
double dmpc_consensus_error_rms(const DmpcMatrix** all_z, int n_agents);

/* Run full consensus protocol until convergence or max iterations */
int dmpc_consensus_run(DmpcConsensusState** cs_list, int n_agents,
                        const DmpcGraph* graph,
                        const DmpcConsensusConfig* config);

/* ── Consensus-based DMPC Coordination ─────────────────── */

/**
 * For iterative DMPC, agents exchange predicted trajectories and
 * iterate until consensus on coupling variables is reached.
 */
typedef struct {
    DmpcConsensusState* cs_input;    /* consensus on input trajectories */
    DmpcConsensusState* cs_state;    /* consensus on state trajectories */
    int    iteration_count;
    double input_error;
    double state_error;
    bool   converged;
} DmpcCoordinationState;

DmpcCoordinationState* dmpc_coordination_create(int n_inputs, int n_states, int id);
void                   dmpc_coordination_free(DmpcCoordinationState* coord);
void                   dmpc_coordination_update(DmpcCoordinationState* coord,
                                                  const DmpcMatrix* my_u_pred,
                                                  const DmpcMatrix* my_x_pred,
                                                  const DmpcMatrix** neighbor_u,
                                                  const DmpcMatrix** neighbor_x,
                                                  const DmpcMatrix* metrop_weights,
                                                  const int* neighbor_ids,
                                                  int n_neighbors);
bool dmpc_coordination_terminated(const DmpcCoordinationState* coord,
                                   double u_tol, double x_tol);

#endif /* DMPC_CONSENSUS_H */
