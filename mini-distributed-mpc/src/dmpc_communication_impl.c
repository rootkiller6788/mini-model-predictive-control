#include "dmpc_communication.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ==============================================================
 * DMPC Communication Layer Implementation
 *
 * Message passing and topology management for DMPC coordination.
 *
 * References:
 *   Gupta, Chow (2010): Networked control system overview.
 *     IEEE Trans. Industrial Electronics 57(7), 2527-2535.
 *   Kaul, Yates, Gruteser (2012): Age of Information. INFOCOM.
 *   Olfati-Saber, Fax, Murray (2007): Consensus in multi-agent
 *     networked systems. Proc. IEEE.
 * ============================================================== */

/* ── Communication Agent ───────────────────────────────── */

DmpcCommAgent* dmpc_comm_agent_create(int my_id, const int* neighbor_ids,
                                       int num_neighbors) {
    DmpcCommAgent* ca = (DmpcCommAgent*)calloc(1, sizeof(DmpcCommAgent));
    if (!ca) return NULL;
    ca->my_id = my_id;
    ca->num_neighbors = (num_neighbors <= DMPC_MAX_NEIGHBORS)
                         ? num_neighbors : DMPC_MAX_NEIGHBORS;
    for (int i = 0; i < ca->num_neighbors; i++)
        ca->neighbor_ids[i] = neighbor_ids[i];
    for (int i = 0; i < DMPC_MAX_NEIGHBORS; i++) {
        dmpc_buffer_init(&ca->outbox[i]);
        dmpc_buffer_init(&ca->inbox[i]);
        ca->rtt_estimate[i] = 1.0;
    }
    ca->messages_sent = 0;
    ca->messages_received = 0;
    ca->messages_dropped = 0;
    ca->comm_overhead = 0.0;
    return ca;
}

void dmpc_comm_agent_free(DmpcCommAgent* ca) {
    free(ca);
}

/* ── Message Operations ────────────────────────────────── */

void dmpc_message_init(DmpcMessage* msg, DmpcMessageType type,
                        int sender, int receiver) {
    if (!msg) return;
    msg->type = type;
    msg->sender_id = sender;
    msg->receiver_id = receiver;
    msg->data_size = 0;
    msg->sequence_number = 0;
    msg->timestamp = 0.0;
    msg->delivered = false;
}

void dmpc_message_set_payload(DmpcMessage* msg, const double* data, int size) {
    if (!msg || !data || size <= 0) return;
    int max_size = (int)(sizeof(msg->payload) / sizeof(double));
    if (size > max_size) size = max_size;
    memcpy(msg->payload, data, (size_t)size * sizeof(double));
    msg->data_size = size;
}

void dmpc_message_get_payload(const DmpcMessage* msg, double* data, int max_size) {
    if (!msg || !data) return;
    int copy_size = (msg->data_size < max_size) ? msg->data_size : max_size;
    if (copy_size > 0) memcpy(data, msg->payload, (size_t)copy_size * sizeof(double));
}

/* ── Buffer Operations ─────────────────────────────────── */

void dmpc_buffer_init(DmpcMessageBuffer* buf) {
    if (!buf) return;
    buf->head = 0; buf->tail = 0; buf->count = 0;
}

bool dmpc_buffer_push(DmpcMessageBuffer* buf, const DmpcMessage* msg) {
    if (!buf || !msg || buf->count >= DMPC_MSG_BUFFER_SIZE) return false;
    memcpy(&buf->messages[buf->tail], msg, sizeof(DmpcMessage));
    buf->tail = (buf->tail + 1) % DMPC_MSG_BUFFER_SIZE;
    buf->count++;
    return true;
}

bool dmpc_buffer_pop(DmpcMessageBuffer* buf, DmpcMessage* msg) {
    if (!buf || !msg || buf->count <= 0) return false;
    memcpy(msg, &buf->messages[buf->head], sizeof(DmpcMessage));
    buf->head = (buf->head + 1) % DMPC_MSG_BUFFER_SIZE;
    buf->count--;
    return true;
}

int dmpc_buffer_count(const DmpcMessageBuffer* buf) {
    return buf ? buf->count : 0;
}

bool dmpc_buffer_is_empty(const DmpcMessageBuffer* buf) {
    return buf ? (buf->count == 0) : true;
}

bool dmpc_buffer_is_full(const DmpcMessageBuffer* buf) {
    return buf ? (buf->count >= DMPC_MSG_BUFFER_SIZE) : false;
}

/* ── Send Operations ───────────────────────────────────── */

static int find_neighbor_idx(const DmpcCommAgent* ca, int neighbor_id) {
    for (int i = 0; i < ca->num_neighbors; i++)
        if (ca->neighbor_ids[i] == neighbor_id) return i;
    return -1;
}

static void push_to_all_neighbors(DmpcCommAgent* ca, const DmpcMessage* msg) {
    for (int i = 0; i < ca->num_neighbors; i++) {
        DmpcMessage out_msg = *msg;
        out_msg.receiver_id = ca->neighbor_ids[i];
        if (dmpc_buffer_push(&ca->outbox[i], &out_msg))
            ca->messages_sent++;
        else
            ca->messages_dropped++;
    }
}

void dmpc_comm_send_trajectory(DmpcCommAgent* ca,
                                const DmpcMatrix* X_pred,
                                const DmpcMatrix* U_pred) {
    if (!ca || !X_pred || !U_pred) return;
    DmpcMessage msg;
    dmpc_message_init(&msg, DMPC_MSG_PREDICTED_TRAJECTORY, ca->my_id, -1);
    /* Pack X then U */
    int nX = X_pred->rows * X_pred->cols;
    int nU = U_pred->rows * U_pred->cols;
    int total = nX + nU;
    int max_payload = (int)(sizeof(msg.payload) / sizeof(double));
    if (total > max_payload) total = max_payload;
    /* Pack: [X_size, U_size, X_data..., U_data...] */
    double* pack = msg.payload;
    pack[0] = (double)nX; pack[1] = (double)nU;
    int idx = 2;
    for (int i = 0; i < nX && idx < max_payload; i++, idx++)
        pack[idx] = X_pred->data[i];
    for (int i = 0; i < nU && idx < max_payload; i++, idx++)
        pack[idx] = U_pred->data[i];
    msg.data_size = idx;
    push_to_all_neighbors(ca, &msg);
}

void dmpc_comm_send_consensus(DmpcCommAgent* ca, int neighbor_idx,
                               const DmpcMatrix* z) {
    if (!ca || !z || neighbor_idx < 0 || neighbor_idx >= ca->num_neighbors) return;
    DmpcMessage msg;
    dmpc_message_init(&msg, DMPC_MSG_CONSENSUS_VARIABLE, ca->my_id,
                       ca->neighbor_ids[neighbor_idx]);
    dmpc_message_set_payload(&msg, z->data, z->rows * z->cols);
    if (dmpc_buffer_push(&ca->outbox[neighbor_idx], &msg))
        ca->messages_sent++;
}

void dmpc_comm_send_multiplier(DmpcCommAgent* ca, int neighbor_idx,
                                const DmpcMatrix* lambda) {
    if (!ca || !lambda || neighbor_idx < 0 || neighbor_idx >= ca->num_neighbors) return;
    DmpcMessage msg;
    dmpc_message_init(&msg, DMPC_MSG_LAGRANGE_MULTIPLIER, ca->my_id,
                       ca->neighbor_ids[neighbor_idx]);
    dmpc_message_set_payload(&msg, lambda->data, lambda->rows * lambda->cols);
    if (dmpc_buffer_push(&ca->outbox[neighbor_idx], &msg))
        ca->messages_sent++;
}

void dmpc_comm_send_coupling(DmpcCommAgent* ca, int neighbor_idx,
                              const DmpcMatrix* coupling_term) {
    if (!ca || !coupling_term || neighbor_idx < 0 || neighbor_idx >= ca->num_neighbors) return;
    DmpcMessage msg;
    dmpc_message_init(&msg, DMPC_MSG_COUPLING_TERM, ca->my_id,
                       ca->neighbor_ids[neighbor_idx]);
    dmpc_message_set_payload(&msg, coupling_term->data,
                              coupling_term->rows * coupling_term->cols);
    if (dmpc_buffer_push(&ca->outbox[neighbor_idx], &msg))
        ca->messages_sent++;
}

void dmpc_comm_broadcast_convergence(DmpcCommAgent* ca, bool converged) {
    if (!ca) return;
    DmpcMessage msg;
    dmpc_message_init(&msg, DMPC_MSG_CONVERGENCE_FLAG, ca->my_id, -1);
    msg.payload[0] = converged ? 1.0 : 0.0;
    msg.data_size = 1;
    push_to_all_neighbors(ca, &msg);
}

/* ── Receive Operations ────────────────────────────────── */

int dmpc_comm_collect_messages(DmpcCommAgent* ca) {
    if (!ca) return 0;
    /* In a real system, this would poll network sockets.
     * Here we simulate by moving messages from outbox to inbox
     * of the receiving agents. This function counts total pending. */
    int total = 0;
    for (int i = 0; i < ca->num_neighbors; i++)
        total += ca->inbox[i].count;
    return total;
}

static DmpcMessage* find_latest_message(DmpcMessageBuffer* buf, DmpcMessageType type) {
    if (!buf || buf->count == 0) return NULL;
    /* Search backward (most recent first) */
    int idx = (buf->tail - 1 + DMPC_MSG_BUFFER_SIZE) % DMPC_MSG_BUFFER_SIZE;
    for (int i = 0; i < buf->count; i++) {
        if (buf->messages[idx].type == type)
            return &buf->messages[idx];
        idx = (idx - 1 + DMPC_MSG_BUFFER_SIZE) % DMPC_MSG_BUFFER_SIZE;
    }
    return NULL;
}

bool dmpc_comm_get_latest_trajectory(const DmpcCommAgent* ca,
                                       int neighbor_id,
                                       DmpcMatrix* X_pred,
                                       DmpcMatrix* U_pred) {
    if (!ca || !X_pred || !U_pred) return false;
    int idx = find_neighbor_idx(ca, neighbor_id);
    if (idx < 0) return false;
    DmpcMessage* msg = find_latest_message(
        (DmpcMessageBuffer*)&ca->inbox[idx], DMPC_MSG_PREDICTED_TRAJECTORY);
    if (!msg) return false;
    /* Unpack */
    int nX = (int)msg->payload[0];
    int nU = (int)msg->payload[1];
    int p = 2;
    for (int i = 0; i < nX && i < X_pred->rows * X_pred->cols; i++)
        X_pred->data[i] = msg->payload[p++];
    for (int i = 0; i < nU && i < U_pred->rows * U_pred->cols; i++)
        U_pred->data[i] = msg->payload[p++];
    return true;
}

bool dmpc_comm_get_latest_consensus(const DmpcCommAgent* ca,
                                      int neighbor_id, DmpcMatrix* z) {
    if (!ca || !z) return false;
    int idx = find_neighbor_idx(ca, neighbor_id);
    if (idx < 0) return false;
    DmpcMessage* msg = find_latest_message(
        (DmpcMessageBuffer*)&ca->inbox[idx], DMPC_MSG_CONSENSUS_VARIABLE);
    if (!msg) return false;
    dmpc_message_get_payload(msg, z->data, z->rows * z->cols);
    return true;
}

bool dmpc_comm_get_latest_multiplier(const DmpcCommAgent* ca,
                                       int neighbor_id, DmpcMatrix* lambda) {
    if (!ca || !lambda) return false;
    int idx = find_neighbor_idx(ca, neighbor_id);
    if (idx < 0) return false;
    DmpcMessage* msg = find_latest_message(
        (DmpcMessageBuffer*)&ca->inbox[idx], DMPC_MSG_LAGRANGE_MULTIPLIER);
    if (!msg) return false;
    dmpc_message_get_payload(msg, lambda->data, lambda->rows * lambda->cols);
    return true;
}

bool dmpc_comm_all_neighbors_converged(const DmpcCommAgent* ca) {
    if (!ca) return false;
    for (int i = 0; i < ca->num_neighbors; i++) {
        DmpcMessage* msg = find_latest_message(
            (DmpcMessageBuffer*)&ca->inbox[i], DMPC_MSG_CONVERGENCE_FLAG);
        if (!msg || msg->payload[0] < 0.5) return false;
    }
    return true;
}

/* ── Topology ──────────────────────────────────────────── */

int dmpc_comm_find_neighbor(const DmpcCommAgent* ca, int neighbor_id) {
    return find_neighbor_idx(ca, neighbor_id);
}

bool dmpc_comm_is_neighbor(const DmpcCommAgent* ca, int agent_id) {
    return find_neighbor_idx(ca, agent_id) >= 0;
}

int dmpc_comm_relay_message(DmpcCommAgent** all_agents, int n_agents,
                              const DmpcMessage* msg) {
    if (!all_agents || !msg || n_agents <= 1) return 0;
    /* Simple flooding: each agent forwards to neighbors except sender.
     * Returns the number of hops (bounded by diameter). */
    int sender = msg->sender_id;
    int receiver = msg->receiver_id;
    if (receiver < 0 || receiver >= n_agents) return -1;
    /* If direct neighbor, 1 hop */
    if (dmpc_comm_is_neighbor(all_agents[sender], receiver)) return 1;
    /* Otherwise, estimate hops via BFS on the communication graph */
    /* Build BFS from sender */
    int dist[DMPC_MAX_AGENTS];
    for (int i = 0; i < n_agents; i++) dist[i] = -1;
    int queue[DMPC_MAX_AGENTS], head = 0, tail = 0;
    queue[tail++] = sender; dist[sender] = 0;
    while (head < tail) {
        int u = queue[head++];
        if (u == receiver) return dist[u];
        for (int v = 0; v < n_agents; v++) {
            if (dist[v] < 0 && dmpc_comm_is_neighbor(all_agents[u], v)) {
                dist[v] = dist[u] + 1;
                queue[tail++] = v;
            }
        }
    }
    return -1; /* unreachable */
}

/* ── Delay Modeling ────────────────────────────────────── */

double dmpc_comm_compute_delay(const DmpcDelayConfig* config) {
    if (!config) return 0.0;
    switch (config->model) {
        case DMPC_DELAY_NONE:
            return 0.0;
        case DMPC_DELAY_CONSTANT:
            return config->min_delay;
        case DMPC_DELAY_UNIFORM_RANDOM: {
            /* Simple linear congruential generator */
            static unsigned seed = 12345;
            seed = seed * 1103515245U + 12345U;
            double r = (double)(seed & 0x7fffffff) / 0x7fffffff;
            return config->min_delay + r * (config->max_delay - config->min_delay);
        }
        case DMPC_DELAY_MEASURED:
            return config->min_delay; /* measured RTT estimate default fallback */
        default:
            return 0.0;
    }
}

bool dmpc_comm_apply_delay(DmpcMessage* msg, const DmpcDelayConfig* config) {
    if (!msg || !config) return true;
    /* Packet loss check */
    if (config->packet_loss_rate > 0.0) {
        static unsigned seed2 = 54321;
        seed2 = seed2 * 1103515245U + 12345U;
        double r2 = (double)(seed2 & 0x7fffffff) / 0x7fffffff;
        if (r2 < config->packet_loss_rate) return false; /* dropped */
    }
    /* Add delay to timestamp */
    double delay = dmpc_comm_compute_delay(config);
    msg->timestamp += delay;
    return true;
}

/* ── Asynchronous Support ──────────────────────────────── */

bool dmpc_comm_ready_to_update(const DmpcCommAgent* ca,
                                 int min_neighbors_required) {
    if (!ca) return false;
    int received = 0;
    for (int i = 0; i < ca->num_neighbors; i++) {
        DmpcMessage* msg = find_latest_message(
            (DmpcMessageBuffer*)&ca->inbox[i], DMPC_MSG_PREDICTED_TRAJECTORY);
        if (msg) received++;
    }
    return received >= min_neighbors_required;
}

double dmpc_comm_age_of_information(const DmpcCommAgent* ca,
                                      int neighbor_id, double current_time) {
    if (!ca) return 1e9;
    int idx = find_neighbor_idx(ca, neighbor_id);
    if (idx < 0) return 1e9;
    DmpcMessage* msg = find_latest_message(
        (DmpcMessageBuffer*)&ca->inbox[idx], DMPC_MSG_PREDICTED_TRAJECTORY);
    if (!msg) return 1e9;
    return current_time - msg->timestamp;
}

/* ── Communication Cost ────────────────────────────────── */

void dmpc_comm_complexity_estimate(int num_agents, int avg_degree,
                                     int state_dim, int input_dim,
                                     int horizon, int iterations,
                                     double* messages_per_step,
                                     double* bytes_per_step) {
    if (messages_per_step)
        *messages_per_step = (double)num_agents * (double)avg_degree * (double)iterations;
    if (bytes_per_step) {
        double data_per_msg = (state_dim * (horizon + 1) + input_dim * horizon)
                               * (double)sizeof(double);
        *bytes_per_step = *messages_per_step * data_per_msg;
    }
}

/*
 * References:
 * Gupta, Chow (2010): Networked control system overview. IEEE TIE.
 * Kaul, Yates, Gruteser (2012): Real-time status: How often should
 *   one update? IEEE INFOCOM.
 */
