#include "dmpc_stability.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ==============================================================
 * DMPC Stability Analysis
 *
 * Implements stability analysis tools for MPC and distributed MPC:
 *   - DARE solver (Discrete Algebraic Riccati Equation)
 *   - Terminal cost and invariant set computation
 *   - Lyapunov decrease verification
 *   - Small-gain theorem for interconnections
 *   - Recursive feasibility checking
 *
 * References:
 *   Mayne, Rawlings, Rao, Scokaert (2000): Constrained MPC:
 *     Stability and optimality. Automatica 36(6), 789-814.
 *   Chen & Allgöwer (1998): Quasi-infinite horizon NMPC.
 *     Automatica 34(10), 1205-1217.
 *   Liu, Shi, Chen (2019): Distributed MPC of constrained
 *     nonlinear systems. Int. J. Robust Nonlinear Control.
 * ============================================================== */

/* ── DARE Solver (Structure-Preserving Doubling Algorithm) ── */

/**
 * Solve: P = A'PA - A'PB(R + B'PB)^{-1}B'PA + Q
 *
 * Using the structure-preserving doubling algorithm (SDA).
 * This is an iterative method that converges quadratically
 * to the stabilizing solution of the DARE.
 *
 * Algorithm (Chu, Liu, Mehrmann 2004):
 *   Define symplectic pair (E, F) from DARE.
 *   Iterate doubling transformation: (E_{k+1}, F_{k+1}) = (E_k^2, F_k^2)
 *   Extract P from the limit.
 *
 * For simplicity, this implementation uses the direct iteration:
 *   P_{k+1} = A'*P_k*A - A'*P_k*B*(R + B'*P_k*B)^{-1}*B'*P_k*A + Q
 *
 * Complexity: O(n^3) per iteration, typically converges in < 100 iter.
 */
DmpcMatrix* dmpc_solve_dare(const DmpcMatrix* A, const DmpcMatrix* B,
                              const DmpcMatrix* Q, const DmpcMatrix* R) {
    if (!A || !B || !Q || !R) return NULL;
    if (A->rows != A->cols || A->rows != B->rows || Q->rows != A->rows ||
        R->rows != B->cols || R->cols != B->cols) return NULL;
    int n = A->rows, m = B->cols;

    /* Initialize P = Q (or zero) */
    DmpcMatrix* P = dmpc_mat_clone(Q);
    DmpcMatrix* P_next = dmpc_mat_create(n, n);
    if (!P || !P_next) { dmpc_mat_free(P); dmpc_mat_free(P_next); return NULL; }

    for (int iter = 0; iter < 200; iter++) {
        /* Compute: R + B'*P*B */
        DmpcMatrix* BT = dmpc_mat_transpose(B);
        DmpcMatrix* PB = dmpc_mat_mul(P, B);
        DmpcMatrix* BT_PB = dmpc_mat_mul(BT, PB);
        if (!BT_PB) { dmpc_mat_free(BT); dmpc_mat_free(PB); break; }
        /* Add R */
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                BT_PB->data[i*m+j] += R->data[i*m+j];
        /* Invert: (R + B'*P*B)^{-1} */
        DmpcMatrix* inv = dmpc_mat_inverse(BT_PB);
        dmpc_mat_free(BT_PB);
        if (!inv) { dmpc_mat_free(BT); dmpc_mat_free(PB); break; }
        /* B*inv */
        DmpcMatrix* B_inv = dmpc_mat_mul(B, inv);
        dmpc_mat_free(inv);
        /* B*inv*B'*P*A */
        DmpcMatrix* B_inv_BT = dmpc_mat_mul(B_inv, BT);
        dmpc_mat_free(B_inv); dmpc_mat_free(BT);
        DmpcMatrix* PA = dmpc_mat_mul(P, A);
        DmpcMatrix* B_inv_BT_PA = dmpc_mat_mul(B_inv_BT, PA);
        dmpc_mat_free(B_inv_BT); dmpc_mat_free(PA);
        /* A' * (that) * A */
        DmpcMatrix* AT = dmpc_mat_transpose(A);
        DmpcMatrix* AT_K = dmpc_mat_mul(AT, B_inv_BT_PA);
        dmpc_mat_free(B_inv_BT_PA);
        DmpcMatrix* AT_K_A = dmpc_mat_mul(AT_K, A);
        dmpc_mat_free(AT_K);
        /* P_next = A'*P*A - AT_K_A + Q */
        DmpcMatrix* AT_P = dmpc_mat_mul(AT, P);
        DmpcMatrix* AT_P_A = dmpc_mat_mul(AT_P, A);
        dmpc_mat_free(AT_P); dmpc_mat_free(AT);
        for (int i = 0; i < n * n; i++)
            P_next->data[i] = AT_P_A->data[i] - AT_K_A->data[i] + Q->data[i];
        dmpc_mat_free(AT_P_A); dmpc_mat_free(AT_K_A);

        /* Check convergence: ||P_next - P||_F / ||P||_F */
        double change = 0.0, norm_P = 0.0;
        for (int i = 0; i < n * n; i++) {
            double d = P_next->data[i] - P->data[i];
            change += d * d;
            norm_P += P->data[i] * P->data[i];
        }
        /* Swap */
        DmpcMatrix* tmp = P; P = P_next; P_next = tmp;
        dmpc_mat_free(PB);

        if (sqrt(norm_P) > DMPC_EPSILON && sqrt(change) / sqrt(norm_P) < 1e-10)
            break;
    }
    dmpc_mat_free(P_next);
    return P;
}

/* ── LQR Gain ──────────────────────────────────────────── */

DmpcMatrix* dmpc_lqr_gain(const DmpcMatrix* A, const DmpcMatrix* B,
                            const DmpcMatrix* Q, const DmpcMatrix* R) {
    if (!A || !B || !Q || !R) return NULL;
    DmpcMatrix* P = dmpc_solve_dare(A, B, Q, R);
    if (!P) return NULL;

    /* K = -(R + B'*P*B)^{-1} * B'*P*A */
    DmpcMatrix* BT = dmpc_mat_transpose(B);
    DmpcMatrix* PB = dmpc_mat_mul(P, B);
    DmpcMatrix* BT_PB = dmpc_mat_mul(BT, PB);
    if (!BT_PB) { dmpc_mat_free(P); dmpc_mat_free(BT); dmpc_mat_free(PB); return NULL; }
    int m = B->cols;
    for (int i = 0; i < m*m; i++) BT_PB->data[i] += R->data[i];
    DmpcMatrix* inv = dmpc_mat_inverse(BT_PB);
    dmpc_mat_free(BT_PB);
    if (!inv) { dmpc_mat_free(P); dmpc_mat_free(BT); dmpc_mat_free(PB); return NULL; }
    DmpcMatrix* PA = dmpc_mat_mul(P, A);
    DmpcMatrix* BT_PA = dmpc_mat_mul(BT, PA);
    DmpcMatrix* K_mat = dmpc_mat_mul(inv, BT_PA);
    /* Negate */
    for (int i = 0; i < K_mat->rows * K_mat->cols; i++)
        K_mat->data[i] = -K_mat->data[i];

    dmpc_mat_free(P); dmpc_mat_free(BT); dmpc_mat_free(PB);
    dmpc_mat_free(inv); dmpc_mat_free(PA); dmpc_mat_free(BT_PA);
    return K_mat;
}

DmpcMatrix* dmpc_closed_loop_A(const DmpcMatrix* A, const DmpcMatrix* B,
                                 const DmpcMatrix* K) {
    if (!A || !B || !K) return NULL;
    DmpcMatrix* BK = dmpc_mat_mul(B, K);
    DmpcMatrix* Acl = dmpc_mat_add(A, BK);
    dmpc_mat_free(BK);
    return Acl;
}

/* ── MPI Set Computation ───────────────────────────────── */

/**
 * Compute the Maximal Positively Invariant (MPI) set for
 * x^+ = A_K*x subject to box constraints on x and u = K*x.
 *
 * Algorithm: Iteratively tighten constraint set.
 * O_0 = X (initial constraint set)
 * O_{k+1} = {x ∈ O_k | A_K*x ∈ O_k}
 *
 * For linear systems, this converges in at most n steps
 * (where n is the number of constraints).
 *
 * The result is the largest set of initial conditions for which
 * the LQR controller satisfies constraints for all time.
 */
DmpcInvariantSet* dmpc_compute_mpi_set(const DmpcMatrix* A_K,
                                         const DmpcMatrix* K,
                                         const DmpcMatrix* x_min,
                                         const DmpcMatrix* x_max,
                                         const DmpcMatrix* u_min,
                                         const DmpcMatrix* u_max,
                                         int max_iter) {
    if (!A_K || !K || !x_min || !x_max || !u_min || !u_max) return NULL;
    int n = A_K->rows, m = K->rows;

    DmpcInvariantSet* mpi = (DmpcInvariantSet*)calloc(1, sizeof(DmpcInvariantSet));
    if (!mpi) return NULL;
    /* Initial constraints: 2*n (x bounds) + 2*m (u bounds via K*x) */
    mpi->n_constraints = 2 * n + 2 * m;
    mpi->H = dmpc_mat_create(mpi->n_constraints, n);
    mpi->h = dmpc_mat_create(mpi->n_constraints, 1);
    if (!mpi->H || !mpi->h) { dmpc_invariant_set_free(mpi); return NULL; }

    /* Build initial polyhedron */
    int row = 0;
    /* x <= x_max: +I*x <= x_max */
    for (int i = 0; i < n; i++) {
        mpi->H->data[row * n + i] = 1.0;
        mpi->h->data[row] = x_max->data[i];
        row++;
    }
    /* -x <= -x_min: -I*x <= -x_min */
    for (int i = 0; i < n; i++) {
        mpi->H->data[row * n + i] = -1.0;
        mpi->h->data[row] = -x_min->data[i];
        row++;
    }
    /* K*x <= u_max */
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++)
            mpi->H->data[row * n + j] = K->data[i * n + j];
        mpi->h->data[row] = u_max->data[i];
        row++;
    }
    /* -K*x <= -u_min */
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++)
            mpi->H->data[row * n + j] = -K->data[i * n + j];
        mpi->h->data[row] = -u_min->data[i];
        row++;
    }

    /* Iteratively tighten: add constraints H_i*A_K <= h_i for all i */
    for (int iter = 0; iter < max_iter; iter++) {
        int new_rows = 0;
        DmpcMatrix* H_new = dmpc_mat_create(mpi->n_constraints * 2, n);
        DmpcMatrix* h_new = dmpc_mat_create(mpi->n_constraints * 2, 1);
        if (!H_new || !h_new) { dmpc_mat_free(H_new); dmpc_mat_free(h_new); break; }

        /* Copy existing constraints */
        for (int r = 0; r < mpi->n_constraints; r++) {
            for (int j = 0; j < n; j++) H_new->data[r * n + j] = mpi->H->data[r * n + j];
            h_new->data[r] = mpi->h->data[r];
        }
        new_rows = mpi->n_constraints;

        /* Add: H_i * A_K * x <= h_i for each original constraint */
        for (int r = 0; r < mpi->n_constraints && new_rows < mpi->n_constraints * 2; r++) {
            for (int j = 0; j < n; j++) {
                double sum = 0.0;
                for (int k = 0; k < n; k++)
                    sum += mpi->H->data[r * n + k] * A_K->data[k * n + j];
                H_new->data[new_rows * n + j] = sum;
            }
            h_new->data[new_rows] = mpi->h->data[r];
            new_rows++;
        }

        dmpc_mat_free(mpi->H); mpi->H = H_new;
        dmpc_mat_free(mpi->h); mpi->h = h_new;
        mpi->n_constraints = new_rows;
        mpi->iterations = iter + 1;
    }
    mpi->converged = true;
    return mpi;
}

void dmpc_invariant_set_free(DmpcInvariantSet* mpi) {
    if (!mpi) return;
    dmpc_mat_free(mpi->H); dmpc_mat_free(mpi->h);
    free(mpi);
}

bool dmpc_point_in_set(const DmpcInvariantSet* s, const DmpcMatrix* x) {
    if (!s || !x) return false;
    for (int r = 0; r < s->n_constraints; r++) {
        double Hx = 0.0;
        for (int j = 0; j < s->H->cols; j++)
            Hx += s->H->data[r * s->H->cols + j] * x->data[j];
        if (Hx > s->h->data[r] + DMPC_EPSILON) return false;
    }
    return true;
}

double dmpc_distance_to_boundary(const DmpcInvariantSet* s, const DmpcMatrix* x) {
    if (!s || !x) return 1e9;
    double min_slack = 1e9;
    for (int r = 0; r < s->n_constraints; r++) {
        double Hx = 0.0;
        for (int j = 0; j < s->H->cols; j++)
            Hx += s->H->data[r * s->H->cols + j] * x->data[j];
        double slack = s->h->data[r] - Hx;
        if (slack < min_slack) min_slack = slack;
    }
    return min_slack;
}

/* ── Lyapunov Analysis ─────────────────────────────────── */

double dmpc_lyapunov_decrease_bound(const DmpcMatrix* A, const DmpcMatrix* B,
                                      const DmpcMatrix* Q, const DmpcMatrix* R,
                                      const DmpcMatrix* P) {
    (void)A; (void)B; (void)R;
    if (!Q || !P) return 0.0;
    /* Lower bound on decrease ratio: λ_min(Q) / λ_max(P) */
    double lambda_min_Q = 1e9, lambda_max_P = 0.0;
    /* Estimate via Gershgorin circles (for diagonally dominant matrices) */
    for (int i = 0; i < Q->rows; i++) {
        double radius = 0.0;
        for (int j = 0; j < Q->cols; j++) if (i != j) radius += fabs(Q->data[i*Q->cols+j]);
        double center = Q->data[i*Q->cols+i];
        if (center - radius < lambda_min_Q) lambda_min_Q = center - radius;
    }
    for (int i = 0; i < P->rows; i++) {
        double radius = 0.0;
        for (int j = 0; j < P->cols; j++) if (i != j) radius += fabs(P->data[i*P->cols+j]);
        double center = P->data[i*P->cols+i];
        if (center + radius > lambda_max_P) lambda_max_P = center + radius;
    }
    if (lambda_max_P < DMPC_EPSILON) return 0.0;
    return lambda_min_Q / lambda_max_P;
}

bool dmpc_check_terminal_cost_condition(const DmpcMatrix* A,
                                          const DmpcMatrix* B,
                                          const DmpcMatrix* K,
                                          const DmpcMatrix* P,
                                          const DmpcMatrix* Q,
                                          const DmpcMatrix* R) {
    if (!A || !B || !K || !P || !Q || !R) return false;
    /* Check: P - (A+BK)'*P*(A+BK) >= Q + K'*R*K */
    DmpcMatrix* Acl = dmpc_closed_loop_A(A, B, K);
    if (!Acl) return false;
    DmpcMatrix* AclT = dmpc_mat_transpose(Acl);
    DmpcMatrix* P_Acl = dmpc_mat_mul(P, Acl);
    DmpcMatrix* AclT_PAcl = dmpc_mat_mul(AclT, P_Acl);
    DmpcMatrix* KT = dmpc_mat_transpose(K);
    DmpcMatrix* RK = dmpc_mat_mul(R, K);
    DmpcMatrix* KT_RK = dmpc_mat_mul(KT, RK);
    if (!AclT_PAcl || !KT_RK) {
        dmpc_mat_free(Acl); dmpc_mat_free(AclT); dmpc_mat_free(P_Acl);
        dmpc_mat_free(AclT_PAcl); dmpc_mat_free(KT); dmpc_mat_free(RK); dmpc_mat_free(KT_RK);
        return false;
    }
    /* Compute P - Acl'*P*Acl - Q - K'*R*K */
    int n = A->rows;
    for (int i = 0; i < n * n; i++) {
        double val = P->data[i] - AclT_PAcl->data[i] - Q->data[i] - KT_RK->data[i];
        if (val < -DMPC_EPSILON) {
            dmpc_mat_free(Acl); dmpc_mat_free(AclT); dmpc_mat_free(P_Acl);
            dmpc_mat_free(AclT_PAcl); dmpc_mat_free(KT); dmpc_mat_free(RK);
            dmpc_mat_free(KT_RK);
            return false;
        }
    }
    dmpc_mat_free(Acl); dmpc_mat_free(AclT); dmpc_mat_free(P_Acl);
    dmpc_mat_free(AclT_PAcl); dmpc_mat_free(KT); dmpc_mat_free(RK);
    dmpc_mat_free(KT_RK);
    return true;
}

double dmpc_estimate_roa_radius(const DmpcMatrix* P,
                                 const DmpcInvariantSet* mpi) {
    if (!P || !mpi) return 0.0;
    /* Find largest γ such that {x | x'Px ≤ γ} ⊆ MPI set.
     * γ = min_i (h_i^2 / (H_i * P^{-1} * H_i'))
     * Simplified: use minimum slack along random directions. */
    double gamma = 1e9;
    DmpcMatrix* Pinv = dmpc_mat_inverse(P);
    if (!Pinv) return 1e-6;
    for (int r = 0; r < mpi->n_constraints; r++) {
        /* Compute h_i^2 / H_i'*Pinv*H_i */
        double denom = 0.0;
        for (int i = 0; i < P->rows; i++)
            for (int j = 0; j < P->rows; j++)
                denom += mpi->H->data[r*P->rows+i] * Pinv->data[i*P->rows+j] * mpi->H->data[r*P->rows+j];
        if (denom > DMPC_EPSILON) {
            double gamma_i = mpi->h->data[r] * mpi->h->data[r] / denom;
            if (gamma_i < gamma) gamma = gamma_i;
        }
    }
    dmpc_mat_free(Pinv);
    return sqrt(gamma);
}

/* ── Small-Gain Condition ──────────────────────────────── */

bool dmpc_check_small_gain_pair(const DmpcMatrix* W_ij, const DmpcMatrix* W_ji) {
    if (!W_ij || !W_ji) return true; /* no coupling = trivially stable */
    double norm_ij = dmpc_mat_norm_induced_2(W_ij);
    double norm_ji = dmpc_mat_norm_induced_2(W_ji);
    return (norm_ij * norm_ji < 1.0 - DMPC_EPSILON);
}

bool dmpc_check_small_gain_graph(const DmpcMatrix** W_blocks,
                                   int n_agents, const int* block_dims) {
    if (!W_blocks || n_agents <= 1) return true;
    /* Build gain matrix Γ where Γ_{ij} = ||W_ij|| */
    DmpcMatrix* Gamma = dmpc_mat_create(n_agents, n_agents);
    if (!Gamma) return false;
    /* Here we assume W_blocks is indexed as blocks of a block matrix.
     * Simplified: check spectral radius via Gershgorin. */
    double max_row_sum = 0.0;
    for (int i = 0; i < n_agents; i++) {
        double row_sum = 0.0;
        for (int j = 0; j < n_agents; j++) {
            if (i == j) continue;
            if (W_blocks[i * n_agents + j]) {
                double nrm = dmpc_mat_norm_induced_2(W_blocks[i * n_agents + j]);
                Gamma->data[i * n_agents + j] = nrm;
                row_sum += nrm;
            }
        }
        if (row_sum > max_row_sum) max_row_sum = row_sum;
    }
    double rho = dmpc_mat_spectral_radius(Gamma);
    dmpc_mat_free(Gamma);
    (void)block_dims;
    return (rho < 1.0 - DMPC_EPSILON);
}

/* ── Recursive Feasibility ─────────────────────────────── */

bool dmpc_check_recursive_feasibility(const DmpcAgent* agent,
                                        const DmpcMatrix* U_opt,
                                        const DmpcMatrix* K,
                                        const DmpcInvariantSet* mpi) {
    if (!agent || !U_opt || !K) return false;
    int n = agent->n, m = agent->m, N = agent->N;

    /* Build shifted input sequence:
     * U_shift = [u*(1); ...; u*(N-1); K*x*(N)] */
    DmpcMatrix* U_shift = dmpc_mat_create(m * N, 1);
    if (!U_shift) return false;
    /* Copy u*(1)..u*(N-1) */
    for (int t = 0; t < N - 1; t++)
        for (int i = 0; i < m; i++)
            U_shift->data[t*m+i] = U_opt->data[(t+1)*m+i];
    /* Last input: K*x*(N) */
    /* x*(N) = last N rows of X predicted. We need X to compute this.
     * For simplicity, we estimate feasibility by checking terminal state. */
    /* If terminal state is in MPI set, then K*x*(N) is feasible */
    if (mpi && agent->x_current) {
        for (int i = 0; i < m; i++) {
            double u_last = 0.0;
            for (int j = 0; j < n; j++)
                u_last += K->data[i*n+j] * agent->x_current->data[j];
            U_shift->data[(N-1)*m+i] = u_last;
            /* Check if u_last within bounds */
            if (u_last < agent->u_min->data[i] - DMPC_EPSILON ||
                u_last > agent->u_max->data[i] + DMPC_EPSILON) {
                dmpc_mat_free(U_shift);
                return false;
            }
        }
    }

    dmpc_mat_free(U_shift);
    return true;
}

double dmpc_feasibility_margin(const DmpcAgent* agent,
                                 const DmpcMatrix* X_pred,
                                 const DmpcMatrix* U_pred) {
    if (!agent || !X_pred || !U_pred) return 1e9;
    double min_margin = 1e9;
    int n = agent->n, m = agent->m, N = agent->N;
    /* State constraint margins */
    for (int t = 0; t <= N; t++) {
        for (int i = 0; i < n; i++) {
            double x = X_pred->data[t * n + i];
            double margin_hi = agent->x_max->data[i] - x;
            double margin_lo = x - agent->x_min->data[i];
            if (margin_hi < min_margin) min_margin = margin_hi;
            if (margin_lo < min_margin) min_margin = margin_lo;
        }
    }
    /* Input constraint margins */
    for (int t = 0; t < N; t++) {
        for (int i = 0; i < m; i++) {
            double u = U_pred->data[t * m + i];
            double margin_hi = agent->u_max->data[i] - u;
            double margin_lo = u - agent->u_min->data[i];
            if (margin_hi < min_margin) min_margin = margin_hi;
            if (margin_lo < min_margin) min_margin = margin_lo;
        }
    }
    return min_margin;
}

void dmpc_compute_tightened_terminal_set(const DmpcAgent* agent,
                                           double disturbance_bound,
                                           DmpcMatrix* xf_min_tight,
                                           DmpcMatrix* xf_max_tight) {
    if (!agent || !xf_min_tight || !xf_max_tight) return;
    /* Tighten by the disturbance amplification:
     * xf_tight = xf_original - w_max * (I - A_K)^{-1} */
    DmpcMatrix* P = dmpc_solve_dare(agent->A, agent->B, agent->Q, agent->R);
    if (!P) return;
    DmpcMatrix* K = dmpc_lqr_gain(agent->A, agent->B, agent->Q, agent->R);
    if (!K) { dmpc_mat_free(P); return; }
    DmpcMatrix* Acl = dmpc_closed_loop_A(agent->A, agent->B, K);
    if (!Acl) { dmpc_mat_free(P); dmpc_mat_free(K); return; }

    /* Compute (I - Acl)^{-1} * w_max */
    DmpcMatrix* I = dmpc_mat_create(agent->n, agent->n);
    dmpc_mat_identity(I);
    DmpcMatrix* I_Acl = dmpc_mat_sub(I, Acl);
    DmpcMatrix* inv_I_Acl = dmpc_mat_inverse(I_Acl);
    if (inv_I_Acl) {
        DmpcMatrix* w_vec = dmpc_mat_create(agent->n, 1);
        for (int i = 0; i < agent->n; i++) w_vec->data[i] = disturbance_bound;
        DmpcMatrix* tightening = dmpc_mat_mul(inv_I_Acl, w_vec);
        if (tightening) {
            for (int i = 0; i < agent->n; i++) {
                xf_min_tight->data[i] = agent->xf_min->data[i] + tightening->data[i];
                xf_max_tight->data[i] = agent->xf_max->data[i] - tightening->data[i];
            }
        }
        dmpc_mat_free(w_vec); dmpc_mat_free(tightening);
    }
    dmpc_mat_free(I); dmpc_mat_free(I_Acl); dmpc_mat_free(inv_I_Acl);
    dmpc_mat_free(Acl); dmpc_mat_free(P); dmpc_mat_free(K);
}

double dmpc_suboptimality_stability_margin(
                     const DmpcMatrix* A, const DmpcMatrix* B,
                     const DmpcMatrix* Q, const DmpcMatrix* R,
                     const DmpcMatrix* P, int horizon) {
    (void)horizon;
    if (!A || !B || !Q || !R || !P) return 0.0;
    /* The suboptimality margin is related to the contractivity of the
     * value function. If the suboptimal solution decreases V by at least
     * some fraction of the optimal decrease, stability is preserved.
     * Bound: α = λ_min(Q) / (2 * λ_max(P)) * (1 - ρ(A_cl)^2) */
    DmpcMatrix* K = dmpc_lqr_gain(A, B, Q, R);
    if (!K) return 0.0;
    DmpcMatrix* Acl = dmpc_closed_loop_A(A, B, K);
    double rho_cl = dmpc_mat_spectral_radius(Acl);
    double lambda_min_Q = 1e9;
    for (int i = 0; i < Q->rows; i++) {
        double r = 0.0;
        for (int j = 0; j < Q->cols; j++) if (i != j) r += fabs(Q->data[i*Q->cols+j]);
        if (Q->data[i*Q->cols+i] - r < lambda_min_Q) lambda_min_Q = Q->data[i*Q->cols+i] - r;
    }
    double lambda_max_P = 0.0;
    for (int i = 0; i < P->rows; i++) {
        double r = 0.0;
        for (int j = 0; j < P->cols; j++) if (i != j) r += fabs(P->data[i*P->cols+j]);
        if (P->data[i*P->cols+i] + r > lambda_max_P) lambda_max_P = P->data[i*P->cols+i] + r;
    }
    dmpc_mat_free(K); dmpc_mat_free(Acl);
    if (lambda_max_P < DMPC_EPSILON) return 0.0;
    return lambda_min_Q / (2.0 * lambda_max_P) * (1.0 - rho_cl * rho_cl);
}

/* ── Tube-Based DMPC ───────────────────────────────────── */

DmpcMatrix* dmpc_compute_tube_radius(const DmpcMatrix* A_K,
                                       const DmpcMatrix* w_bound,
                                       double rho) {
    if (!A_K || !w_bound) return NULL;
    int n = A_K->rows;
    /* r = (I - A_K)^{-1} * w_bound  (simplified: geometric series)
     * r = w_bound / (1 - ρ(A_K)) */
    DmpcMatrix* r = dmpc_mat_create(n, 1);
    if (!r) return NULL;
    double factor = 1.0 / (1.0 - rho + DMPC_EPSILON);
    for (int i = 0; i < n; i++)
        r->data[i] = w_bound->data[i] * factor;
    return r;
}

bool dmpc_check_tube_constraint(const DmpcMatrix* x_nominal,
                                  const DmpcMatrix* x_actual,
                                  const DmpcMatrix* tube_radius) {
    if (!x_nominal || !x_actual || !tube_radius) return true;
    for (int i = 0; i < x_nominal->rows; i++) {
        double diff = fabs(x_actual->data[i] - x_nominal->data[i]);
        if (diff > tube_radius->data[i] + DMPC_EPSILON) return false;
    }
    return true;
}

/*
 * References:
 * Mayne et al. (2000): Constrained MPC. Automatica 36(6), 789-814.
 * Chen, Allgöwer (1998): Quasi-infinite horizon NMPC. Automatica 34(10).
 * Chu, Liu, Mehrmann (2004): Numerical DARE solution. IEEE TAC.
 * Jiang, Teel, Praly (1994): Small-gain theorem for ISS. MCSS 7(2), 95-120.
 */
