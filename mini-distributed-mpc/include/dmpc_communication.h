#ifndef DMPC_COMMUNICATION_H
#define DMPC_COMMUNICATION_H
#include "dmpc_core.h"

/* ==============================================================
 * DMPC Communication Layer
 *
 * Abstraction of inter-agent message passing for DMPC coordination.
 *
 * Communication patterns in DMPC:
 *   1. Neighbor-to-neighbor: agent i ↔ agent j if (i,j) in edge set
 *   2. Broadcast: agent sends to all neighbors simultaneously
 *   3. Gossip: random pairwise exchanges for robust averaging
 *   4. Hierarchical: coordinator collects/redistributes (not DMPC)
 *
 * Information exchanged:
 *   - Predicted trajectories (state + input sequences)
 *   - Coupling terms (W_ij * x_j predictions)
 *   - Lagrange multipliers (for dual-based methods)
 *   - Consensus variables (for ADMM)
 *   - Convergence flags
 *
 * This module provides:
 *   - Message buffer management
 *   - Send/receive primitives
 *   - Topology-aware routing
 *   - Asynchronous message handling
 *   - Communication delay modeling
 *
 * Reference: Gupta, Chow (2010),
 * "Networked control system: Overview and research trends",
 * IEEE Trans. Industrial Electronics.
 *
 * Companion source: dmpc_communication_impl.c
 * ============================================================== */

/* ── Message Types ─────────────────────────────────────── */

typedef enum {
    DMPC_MSG_PREDICTED_TRAJECTORY,
    DMPC_MSG_CONSENSUS_VARIABLE,
    DMPC_MSG_LAGRANGE_MULTIPLIER,
    DMPC_MSG_COUPLING_TERM,
    DMPC_MSG_GRADIENT_INFO,
    DMPC_MSG_HESSIAN_INFO,
    DMPC_MSG_CONVERGENCE_FLAG,
    DMPC_MSG_TERMINATION_REQUEST
} DmpcMessageType;

/** Single inter-agent message */
typedef struct {
    DmpcMessageType type;
    int    sender_id;
    int    receiver_id;
    int    data_size;       /* number of doubles in payload */
    double payload[DMPC_MAX_HORIZON * DMPC_MAX_STATE * 2];
    int    sequence_number;
    double timestamp;       /* logical time */
    bool   delivered;
} DmpcMessage;

/** Message buffer (FIFO) for each agent */
#define DMPC_MSG_BUFFER_SIZE 32
typedef struct {
    DmpcMessage messages[DMPC_MSG_BUFFER_SIZE];
    int         head;        /* read index */
    int         tail;        /* write index */
    int         count;
} DmpcMessageBuffer;

/** Communication topology manager for one agent */
typedef struct {
    int    my_id;
    int    num_neighbors;
    int    neighbor_ids[DMPC_MAX_NEIGHBORS];

    /* Per-neighbor buffers */
    DmpcMessageBuffer outbox[DMPC_MAX_NEIGHBORS];
    DmpcMessageBuffer inbox[DMPC_MAX_NEIGHBORS];

    /* Round-trip time estimates (for delay modeling) */
    double rtt_estimate[DMPC_MAX_NEIGHBORS];

    /* Communication statistics */
    int    messages_sent;
    int    messages_received;
    int    messages_dropped;
    double comm_overhead;    /* fraction of time spent communicating */
} DmpcCommAgent;

/* ── Communication Topology ────────────────────────────── */

/**
 * Build communication topology from a coupling graph.
 * Two agents communicate if they have a coupling edge.
 */
DmpcCommAgent* dmpc_comm_agent_create(int my_id, const int* neighbor_ids,
                                       int num_neighbors);
void           dmpc_comm_agent_free(DmpcCommAgent* ca);

/* ── Message Operations ────────────────────────────────── */

void dmpc_message_init(DmpcMessage* msg, DmpcMessageType type,
                        int sender, int receiver);
void dmpc_message_set_payload(DmpcMessage* msg,
                               const double* data, int size);
void dmpc_message_get_payload(const DmpcMessage* msg,
                               double* data, int max_size);

/* Buffer operations */
void dmpc_buffer_init(DmpcMessageBuffer* buf);
bool dmpc_buffer_push(DmpcMessageBuffer* buf, const DmpcMessage* msg);
bool dmpc_buffer_pop(DmpcMessageBuffer* buf, DmpcMessage* msg);
int  dmpc_buffer_count(const DmpcMessageBuffer* buf);
bool dmpc_buffer_is_empty(const DmpcMessageBuffer* buf);
bool dmpc_buffer_is_full(const DmpcMessageBuffer* buf);

/* ── Communication Primitives ──────────────────────────── */

/**
 * Send predicted trajectory to all neighbors (broadcast).
 * Encodes state sequence X and input sequence U into message payload.
 */
void dmpc_comm_send_trajectory(DmpcCommAgent* ca,
                                const DmpcMatrix* X_pred,
                                const DmpcMatrix* U_pred);

/** Send consensus variable to a specific neighbor */
void dmpc_comm_send_consensus(DmpcCommAgent* ca, int neighbor_idx,
                               const DmpcMatrix* z);

/** Send Lagrange multiplier to a neighbor */
void dmpc_comm_send_multiplier(DmpcCommAgent* ca, int neighbor_idx,
                                const DmpcMatrix* lambda);

/** Send coupling term (W_ij * x_j) to neighbor i */
void dmpc_comm_send_coupling(DmpcCommAgent* ca, int neighbor_idx,
                              const DmpcMatrix* coupling_term);

/** Broadcast convergence flag */
void dmpc_comm_broadcast_convergence(DmpcCommAgent* ca, bool converged);

/* ── Message Reception & Processing ────────────────────── */

/**
 * Collect all pending messages from all neighbors.
 * Returns total number of messages received.
 */
int dmpc_comm_collect_messages(DmpcCommAgent* ca);

/**
 * Extract the latest trajectory message from neighbor.
 * Returns true if a message was available.
 */
bool dmpc_comm_get_latest_trajectory(const DmpcCommAgent* ca,
                                       int neighbor_id,
                                       DmpcMatrix* X_pred,
                                       DmpcMatrix* U_pred);

/** Get latest consensus variable from neighbor */
bool dmpc_comm_get_latest_consensus(const DmpcCommAgent* ca,
                                      int neighbor_id,
                                      DmpcMatrix* z);

/** Get latest multiplier from neighbor */
bool dmpc_comm_get_latest_multiplier(const DmpcCommAgent* ca,
                                       int neighbor_id,
                                       DmpcMatrix* lambda);

/** Check if all neighbors have sent convergence flag = true */
bool dmpc_comm_all_neighbors_converged(const DmpcCommAgent* ca);

/* ── Routing & Topology ────────────────────────────────── */

/** Find the index of neighbor_id in the neighbor list.
 *  Returns -1 if not found. */
int dmpc_comm_find_neighbor(const DmpcCommAgent* ca, int neighbor_id);

/** Check if a given agent is a direct neighbor */
bool dmpc_comm_is_neighbor(const DmpcCommAgent* ca, int agent_id);

/**
 * Relay a message to its destination through the network.
 * Uses shortest-path routing if not a direct neighbor.
 * Returns the number of hops needed.
 */
int dmpc_comm_relay_message(DmpcCommAgent** all_agents, int n_agents,
                              const DmpcMessage* msg);

/* ── Delay Modeling ────────────────────────────────────── */

/**
 * Model communication delay between two agents.
 *
 * Models: constant, uniform random, exponential, or measured RTT.
 * The delay is in units of the discrete-time step.
 */
typedef enum {
    DMPC_DELAY_NONE,
    DMPC_DELAY_CONSTANT,
    DMPC_DELAY_UNIFORM_RANDOM,
    DMPC_DELAY_MEASURED
} DmpcDelayModel;

typedef struct {
    DmpcDelayModel model;
    double         min_delay;    /* minimum delay (time steps) */
    double         max_delay;    /* maximum delay */
    double         packet_loss_rate; /* probability of message loss */
} DmpcDelayConfig;

/**
 * Compute the effective delay for a message between two agents.
 * Returns delay in number of discrete-time steps.
 */
double dmpc_comm_compute_delay(const DmpcDelayConfig* config);

/**
 * Apply delay to a message: timestamp is shifted forward.
 * If packet is lost (based on loss_rate), returns false.
 */
bool dmpc_comm_apply_delay(DmpcMessage* msg, const DmpcDelayConfig* config);

/* ── Asynchronous DMPC Support ─────────────────────────── */

/**
 * Check if sufficient neighbor information has been received
 * to perform a local MPC update.
 *
 * In asynchronous DMPC, an agent can update its control
 * as soon as it receives k_out_of_n neighbor messages,
 * rather than waiting for all neighbors.
 */
bool dmpc_comm_ready_to_update(const DmpcCommAgent* ca,
                                 int min_neighbors_required);

/**
 * Age of Information (AoI): time since last update from neighbor.
 * High AoI may degrade DMPC performance.
 * Reference: Kaul, Yates, Gruteser (2012),
 * "Real-time status: How often should one update?", INFOCOM.
 */
double dmpc_comm_age_of_information(const DmpcCommAgent* ca,
                                      int neighbor_id, double current_time);

/* ── Communication Cost Analysis ───────────────────────── */

/**
 * Estimate the communication complexity per DMPC timestep:
 *   - Messages per agent: O(d * N_iterations)
 *   - Bits per message: O((n + m) * N * sizeof(double))
 * where d = degree, n = state dim, m = input dim, N = horizon.
 */
void dmpc_comm_complexity_estimate(int num_agents, int avg_degree,
                                     int state_dim, int input_dim,
                                     int horizon, int iterations,
                                     double* messages_per_step,
                                     double* bytes_per_step);

#endif /* DMPC_COMMUNICATION_H */
