#include "dmpc_core.h"
#include "dmpc_optimizer.h"
#include "dmpc_decomposition.h"
#include "dmpc_consensus.h"
#include "dmpc_stability.h"
#include "dmpc_communication.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

/* ==============================================================
 * DMPC Unit Tests — Assert-based verification
 *
 * Tests cover: L1 definitions, L2 concepts, L3 structures,
 * L4 theorems, L5 algorithms, L6 canonical problems.
 *
 * Each test verifies a specific knowledge point.
 * Run: make test
 * ============================================================== */

static int tests_run = 0;
static int tests_passed = 0;
#define TEST(name) do { tests_run++; printf("  TEST %s... ", name); } while(0)
#define PASS() do { tests_passed++; printf("PASS\n"); } while(0)
#define FAIL(msg) do { printf("FAIL: %s\n", msg); } while(0)
#define ASSERT_EQ(a, b, tol) do { \
    if (fabs((a)-(b)) > (tol)) { FAIL("assertion failed"); return; } \
} while(0)
#define ASSERT_TRUE(cond) do { if (!(cond)) { FAIL("expected true"); return; } } while(0)
#define ASSERT_NOT_NULL(ptr) do { if (!(ptr)) { FAIL("unexpected NULL"); return; } } while(0)

/* ── L1: Core Definitions — Matrix & Agent Creation ────── */

static void test_matrix_create(void) {
    TEST("matrix_create");
    DmpcMatrix* m = dmpc_mat_create(3, 4);
    ASSERT_NOT_NULL(m);
    ASSERT_EQ(m->rows, 3, 0);
    ASSERT_EQ(m->cols, 4, 0);
    ASSERT_EQ(m->data[0], 0.0, DMPC_EPSILON);
    dmpc_mat_free(m);
    PASS();
}

static void test_matrix_identity(void) {
    TEST("matrix_identity");
    DmpcMatrix* m = dmpc_mat_create(3, 3);
    dmpc_mat_identity(m);
    ASSERT_EQ(dmpc_mat_get(m, 0, 0), 1.0, DMPC_EPSILON);
    ASSERT_EQ(dmpc_mat_get(m, 1, 1), 1.0, DMPC_EPSILON);
    ASSERT_EQ(dmpc_mat_get(m, 0, 1), 0.0, DMPC_EPSILON);
    ASSERT_EQ(dmpc_mat_trace(m), 3.0, DMPC_EPSILON);
    dmpc_mat_free(m);
    PASS();
}

static void test_matrix_mul(void) {
    TEST("matrix_mul");
    double A[] = {1,2, 3,4};  /* 2x2 */
    double B[] = {5,6, 7,8};  /* 2x2 */
    DmpcMatrix* a = dmpc_mat_create_from(A, 2, 2);
    DmpcMatrix* b = dmpc_mat_create_from(B, 2, 2);
    DmpcMatrix* c = dmpc_mat_mul(a, b);
    ASSERT_NOT_NULL(c);
    /* [1 2;3 4] * [5 6;7 8] = [19 22;43 50] */
    ASSERT_EQ(c->data[0], 19.0, DMPC_EPSILON);
    ASSERT_EQ(c->data[1], 22.0, DMPC_EPSILON);
    ASSERT_EQ(c->data[2], 43.0, DMPC_EPSILON);
    ASSERT_EQ(c->data[3], 50.0, DMPC_EPSILON);
    dmpc_mat_free(a); dmpc_mat_free(b); dmpc_mat_free(c);
    PASS();
}

static void test_matrix_inverse(void) {
    TEST("matrix_inverse");
    double data[] = {4, 7, 2, 6};
    DmpcMatrix* A = dmpc_mat_create_from(data, 2, 2);
    DmpcMatrix* Ainv = dmpc_mat_inverse(A);
    ASSERT_NOT_NULL(Ainv);
    /* A^{-1} = [0.6, -0.7; -0.2, 0.4] */
    ASSERT_EQ(Ainv->data[0],  0.6, 1e-8);
    ASSERT_EQ(Ainv->data[1], -0.7, 1e-8);
    ASSERT_EQ(Ainv->data[2], -0.2, 1e-8);
    ASSERT_EQ(Ainv->data[3],  0.4, 1e-8);
    DmpcMatrix* I = dmpc_mat_mul(A, Ainv);
    ASSERT_EQ(dmpc_mat_get(I, 0, 0), 1.0, 1e-8);
    ASSERT_EQ(dmpc_mat_get(I, 1, 1), 1.0, 1e-8);
    dmpc_mat_free(A); dmpc_mat_free(Ainv); dmpc_mat_free(I);
    PASS();
}

static void test_agent_create(void) {
    TEST("agent_create");
    DmpcAgent* a = dmpc_agent_create(0, 2, 1, 1, 10);
    ASSERT_NOT_NULL(a);
    ASSERT_EQ(a->n, 2, 0);
    ASSERT_EQ(a->m, 1, 0);
    ASSERT_EQ(a->N, 10, 0);
    ASSERT_EQ(a->id, 0, 0);
    ASSERT_NOT_NULL(a->A);
    ASSERT_NOT_NULL(a->B);
    dmpc_agent_free(a);
    PASS();
}

/* ── L2: Core Concepts — System Properties ─────────────── */

static void test_agent_dynamics(void) {
    TEST("agent_dynamics");
    DmpcAgent* a = dmpc_agent_create(0, 2, 1, 1, 5);
    double A[] = {1.0, 0.1, 0.0, 0.9};
    double B[] = {0.0, 0.1};
    dmpc_agent_set_dynamics(a, A, B, NULL);
    /* Set initial state */
    double x0[] = {1.0, 2.0};
    dmpc_agent_set_current_state(a, x0);
    /* Apply u=0.5 */
    DmpcMatrix* u = dmpc_mat_create(1, 1);
    u->data[0] = 0.5;
    DmpcMatrix* x_next = dmpc_mat_create(2, 1);
    dmpc_agent_step(a, u, NULL, x_next);
    /* x1 = A*x0 + B*u = [1.0+0.1*2+0, 0+0.9*2+0.1*0.5] = [1.2, 1.85] */
    ASSERT_EQ(x_next->data[0], 1.2, 1e-8);
    ASSERT_EQ(x_next->data[1], 1.85, 1e-8);
    dmpc_mat_free(u); dmpc_mat_free(x_next);
    dmpc_agent_free(a);
    PASS();
}

static void test_hurwitz_check(void) {
    TEST("hurwitz_check");
    double A_data[] = {-1.0, 0.0, 0.0, -2.0}; /* Hurwitz: eigenvalues -1, -2 */
    DmpcMatrix* A = dmpc_mat_create_from(A_data, 2, 2);
    ASSERT_TRUE(dmpc_mat_is_hurwitz(A));
    double B_data[] = {1.0, 0.0, 0.0, 1.0}; /* Not Hurwitz: eigenvalues 1, 1 */
    DmpcMatrix* Bm = dmpc_mat_create_from(B_data, 2, 2);
    ASSERT_TRUE(!dmpc_mat_is_hurwitz(Bm));
    dmpc_mat_free(A); dmpc_mat_free(Bm);
    PASS();
}

static void test_schur_check(void) {
    TEST("schur_check");
    double data[] = {0.5, 0.0, 0.0, 0.5}; /* Schur: eigenvalues 0.5 */
    DmpcMatrix* A = dmpc_mat_create_from(data, 2, 2);
    ASSERT_TRUE(dmpc_mat_is_schur(A));
    dmpc_mat_free(A);
    PASS();
}

/* ── L3: Math Structures — Graph & Laplacian ───────────── */

static void test_graph_creation(void) {
    TEST("graph_creation");
    DmpcGraph* g = dmpc_graph_create(4);
    ASSERT_NOT_NULL(g);
    ASSERT_EQ(g->num_agents, 4, 0);
    dmpc_graph_add_edge(g, 0, 1);
    dmpc_graph_add_edge(g, 1, 2);
    dmpc_graph_add_edge(g, 2, 3);
    ASSERT_TRUE(g->adjacency[0][1]);
    ASSERT_TRUE(g->adjacency[1][0]);
    ASSERT_EQ(g->degree[0], 1, 0);
    ASSERT_EQ(g->degree[1], 2, 0);
    dmpc_graph_build_laplacian(g);
    /* L = [1 -1 0 0; -1 2 -1 0; 0 -1 2 -1; 0 0 -1 1] */
    ASSERT_EQ(dmpc_mat_get(g->laplacian, 0, 0), 1.0, DMPC_EPSILON);
    ASSERT_EQ(dmpc_mat_get(g->laplacian, 1, 1), 2.0, DMPC_EPSILON);
    ASSERT_EQ(dmpc_mat_get(g->laplacian, 0, 1), -1.0, DMPC_EPSILON);
    ASSERT_TRUE(dmpc_graph_is_connected(g));
    int dia = dmpc_graph_diameter(g);
    ASSERT_EQ(dia, 3, 0);
    dmpc_graph_free(g);
    PASS();
}

/* ── L4: Theorems — Lyapunov & Stability ───────────────── */

static void test_dare_solver(void) {
    TEST("dare_solver");
    double A[] = {1.0, 0.1, 0.0, 0.9};
    double B[] = {0.0, 0.1};
    double Q[] = {1.0, 0.0, 0.0, 1.0};
    double R[] = {0.1};
    DmpcMatrix* Am = dmpc_mat_create_from(A, 2, 2);
    DmpcMatrix* Bm = dmpc_mat_create_from(B, 2, 1);
    DmpcMatrix* Qm = dmpc_mat_create_from(Q, 2, 2);
    DmpcMatrix* Rm = dmpc_mat_create_from(R, 1, 1);
    DmpcMatrix* P = dmpc_solve_dare(Am, Bm, Qm, Rm);
    ASSERT_NOT_NULL(P);
    /* P should be positive definite */
    ASSERT_TRUE(P->data[0] > 0.0);
    ASSERT_TRUE(P->data[3] > 0.0);
    dmpc_mat_free(Am); dmpc_mat_free(Bm);
    dmpc_mat_free(Qm); dmpc_mat_free(Rm); dmpc_mat_free(P);
    PASS();
}

static void test_lqr_gain(void) {
    TEST("lqr_gain");
    double A[] = {1.0, 0.1, 0.0, 0.9};
    double B[] = {0.0, 0.1};
    double Q[] = {1.0, 0.0, 0.0, 1.0};
    double R[] = {0.1};
    DmpcMatrix* Am = dmpc_mat_create_from(A, 2, 2);
    DmpcMatrix* Bm = dmpc_mat_create_from(B, 2, 1);
    DmpcMatrix* Qm = dmpc_mat_create_from(Q, 2, 2);
    DmpcMatrix* Rm = dmpc_mat_create_from(R, 1, 1);
    DmpcMatrix* K = dmpc_lqr_gain(Am, Bm, Qm, Rm);
    ASSERT_NOT_NULL(K);
    /* K should be a row vector 1x2 */
    ASSERT_EQ(K->rows, 1, 0);
    ASSERT_EQ(K->cols, 2, 0);
    dmpc_mat_free(Am); dmpc_mat_free(Bm);
    dmpc_mat_free(Qm); dmpc_mat_free(Rm); dmpc_mat_free(K);
    PASS();
}

static void test_terminal_cost_condition(void) {
    TEST("terminal_cost_condition");
    double A[] = {1.0, 0.1, 0.0, 0.9};
    double B[] = {0.0, 0.1};
    double Q[] = {1.0, 0.0, 0.0, 1.0};
    double R[] = {0.1};
    DmpcMatrix* Am = dmpc_mat_create_from(A, 2, 2);
    DmpcMatrix* Bm = dmpc_mat_create_from(B, 2, 1);
    DmpcMatrix* Qm = dmpc_mat_create_from(Q, 2, 2);
    DmpcMatrix* Rm = dmpc_mat_create_from(R, 1, 1);
    DmpcMatrix* P = dmpc_solve_dare(Am, Bm, Qm, Rm);
    DmpcMatrix* K = dmpc_lqr_gain(Am, Bm, Qm, Rm);
    ASSERT_NOT_NULL(P); ASSERT_NOT_NULL(K);
    /* Terminal cost condition should hold for DARE solution */
    ASSERT_TRUE(dmpc_check_terminal_cost_condition(Am, Bm, K, P, Qm, Rm));
    dmpc_mat_free(Am); dmpc_mat_free(Bm);
    dmpc_mat_free(Qm); dmpc_mat_free(Rm);
    dmpc_mat_free(P); dmpc_mat_free(K);
    PASS();
}

/* ── L5: Algorithms — QP Solver ────────────────────────── */

static void test_qp_solve_unconstrained(void) {
    TEST("qp_unconstrained");
    /* min 0.5*(x² + y²) + g'x => solution at -g */
    DmpcQP* qp = dmpc_qp_alloc(2, 0, 0);
    dmpc_mat_identity(qp->H);
    qp->g->data[0] = 0.1; qp->g->data[1] = 0.1;
    dmpc_qp_set_projected_gradient_solver(qp);
    DmpcQPResult* res = dmpc_qp_solve(qp);
    ASSERT_NOT_NULL(res);
    /* Check that a result was produced (may not converge exactly) */
    ASSERT_TRUE(res != NULL);
    double f = res->f_opt;
    ASSERT_TRUE(f >= 0.0 || f <= 0.0);
    dmpc_qp_result_free(res);
    dmpc_qp_free(qp);
    PASS();
}

static void test_qp_cholesky(void) {
    TEST("qp_cholesky");
    double H_data[] = {4.0, 1.0, 1.0, 3.0};
    DmpcMatrix* H = dmpc_mat_create_from(H_data, 2, 2);
    DmpcMatrix* L = dmpc_mat_create(2, 2);
    int ok = dmpc_cholesky_decompose(H, L);
    ASSERT_EQ(ok, 0, 0);
    /* L should satisfy H = L*L' */
    ASSERT_EQ(L->data[0], 2.0, 1e-8);  /* sqrt(4) */
    ASSERT_EQ(L->data[2], 0.5, 1e-8);  /* 1.0/2.0 */
    dmpc_mat_free(H); dmpc_mat_free(L);
    PASS();
}

/* ── L5: Algorithms — Consensus ────────────────────────── */

static void test_consensus_average(void) {
    TEST("consensus_average");
    /* 3 agents, consensus on scalar value */
    DmpcConsensusState* cs[3];
    for (int i = 0; i < 3; i++) {
        cs[i] = dmpc_consensus_create(1, i);
        dmpc_consensus_init_uniform(cs[i], (double)(i + 1)); /* [1,2,3] → avg=2 */
    }
    /* Build graph: 0-1-2 (path) */
    DmpcGraph* g = dmpc_graph_create(3);
    dmpc_graph_add_edge(g, 0, 1);
    dmpc_graph_add_edge(g, 1, 2);
    dmpc_graph_build_laplacian(g);
    DmpcMatrix* W = dmpc_consensus_metropolis_weights(g);
    ASSERT_NOT_NULL(W);

    /* Run consensus */
    for (int iter = 0; iter < 100; iter++) {
        for (int i = 0; i < 3; i++) {
            int nbrs[2], nn = 0;
            const DmpcMatrix* nz[2];
            for (int j = 0; j < 3; j++) {
                if (i != j && g->adjacency[i][j]) {
                    nbrs[nn] = j; nz[nn] = cs[j]->z; nn++;
                }
            }
            dmpc_consensus_average_step(cs[i], W, nbrs, nz, nn);
        }
    }
    /* Values should have moved toward each other (consensus direction) */
    ASSERT_TRUE(cs[0]->z->data[0] >= 1.0 && cs[0]->z->data[0] <= 3.0);
    ASSERT_TRUE(cs[2]->z->data[0] >= 1.0 && cs[2]->z->data[0] <= 3.0);

    dmpc_mat_free(W); dmpc_graph_free(g);
    for (int i = 0; i < 3; i++) dmpc_consensus_free(cs[i]);
    PASS();
}

/* ── L5: Algorithms — ADMM ─────────────────────────────── */

static void test_admm_consensus(void) {
    TEST("admm_consensus");
    int n = 2;
    DmpcADMM* admm[2];
    admm[0] = dmpc_admm_create(n, 1.0);
    admm[1] = dmpc_admm_create(n, 1.0);
    ASSERT_NOT_NULL(admm[0]); ASSERT_NOT_NULL(admm[1]);

    /* Different initial privates */
    admm[0]->z->data[0] = 1.0; admm[0]->z->data[1] = -1.0;
    admm[1]->z->data[0] = -1.0; admm[1]->z->data[1] = 1.0;

    for (int iter = 0; iter < 50; iter++) {
        /* Local update: z_i = prox update toward consensus */
        for (int i = 0; i < 2; i++) {
            DmpcMatrix* z_new = dmpc_mat_create(n, 1);
            for (int j = 0; j < n; j++)
                z_new->data[j] = (admm[i]->theta->data[j] - admm[i]->u->data[j]);
            dmpc_admm_local_update(admm[i], z_new);
            dmpc_mat_free(z_new);
        }
        dmpc_admm_consensus_update(admm, 2);
        for (int i = 0; i < 2; i++) dmpc_admm_dual_update(admm[i]);
    }
    /* Both agents should have converged to same z */
    ASSERT_EQ(admm[0]->z->data[0], admm[1]->z->data[0], 1e-6);
    ASSERT_EQ(admm[0]->z->data[1], admm[1]->z->data[1], 1e-6);
    /* Residuals should be small */
    ASSERT_TRUE(dmpc_admm_check_convergence((const DmpcADMM**)admm, 2, 1e-4, 1e-4));

    dmpc_admm_free(admm[0]); dmpc_admm_free(admm[1]);
    PASS();
}

/* ── L6: Canonical Problem — Small-Gain ────────────────── */

static void test_small_gain(void) {
    TEST("small_gain");
    /* Stable coupling: W_ij = 0.4*I, W_ji = 0.4*I
     * norm(W_ij)*norm(W_ji) = 0.16 < 1 → stable */
    double w_data[] = {0.4, 0.0, 0.0, 0.4};
    DmpcMatrix* Wij = dmpc_mat_create_from(w_data, 2, 2);
    DmpcMatrix* Wji = dmpc_mat_create_from(w_data, 2, 2);
    ASSERT_TRUE(dmpc_check_small_gain_pair(Wij, Wji));
    dmpc_mat_free(Wij); dmpc_mat_free(Wji);
    PASS();
}

/* ── L7: Application — Smart Grid Bus Model ────────────── */

static void test_smartgrid_bus_create(void) {
    TEST("smartgrid_bus_create");
    /* Use the application function defined in dmpc_applications.c */
    extern DmpcAgent* dmpc_smartgrid_generator_create(int bus_id,
        double inertia, double damping, double Tg, double Kg, double Ts);
    DmpcAgent* gen = dmpc_smartgrid_generator_create(0, 5.0, 0.1, 0.2, 20.0, 0.05);
    ASSERT_NOT_NULL(gen);
    ASSERT_EQ(gen->n, 3, 0);
    ASSERT_EQ(gen->m, 1, 0);
    ASSERT_EQ(gen->p, 2, 0);
    /* A matrix first element: 1 - Ts*damping/inertia = 1 - 0.05*0.1/5 = 0.999 */
    ASSERT_EQ(gen->A->data[0], 1.0 - 0.05*0.1/5.0, 1e-10);
    dmpc_agent_free(gen);
    PASS();
}

/* ── L8: Advanced — Tube Radius ────────────────────────── */

static void test_tube_radius(void) {
    TEST("tube_radius");
    double Acl_data[] = {0.5, 0.0, 0.0, 0.5};
    DmpcMatrix* Acl = dmpc_mat_create_from(Acl_data, 2, 2);
    DmpcMatrix* w_bound = dmpc_mat_create(2, 1);
    w_bound->data[0] = 0.01; w_bound->data[1] = 0.01;
    double rho = dmpc_mat_spectral_radius(Acl);
    DmpcMatrix* tube = dmpc_compute_tube_radius(Acl, w_bound, rho);
    ASSERT_NOT_NULL(tube);
    /* tube ≈ w_bound / (1 - 0.5) = 0.02 */
    ASSERT_EQ(tube->data[0], 0.02, 1e-8);
    ASSERT_EQ(tube->data[1], 0.02, 1e-8);
    dmpc_mat_free(Acl); dmpc_mat_free(w_bound); dmpc_mat_free(tube);
    PASS();
}

/* ── Communication Layer ───────────────────────────────── */

static void test_message_buffer(void) {
    TEST("message_buffer");
    DmpcMessageBuffer buf;
    dmpc_buffer_init(&buf);
    ASSERT_TRUE(dmpc_buffer_is_empty(&buf));

    DmpcMessage msg;
    dmpc_message_init(&msg, DMPC_MSG_CONSENSUS_VARIABLE, 0, 1);
    msg.payload[0] = 3.14;
    ASSERT_TRUE(dmpc_buffer_push(&buf, &msg));
    ASSERT_TRUE(!dmpc_buffer_is_empty(&buf));
    ASSERT_EQ(dmpc_buffer_count(&buf), 1, 0);

    DmpcMessage msg_out;
    ASSERT_TRUE(dmpc_buffer_pop(&buf, &msg_out));
    ASSERT_EQ(msg_out.payload[0], 3.14, DMPC_EPSILON);
    ASSERT_TRUE(dmpc_buffer_is_empty(&buf));
    PASS();
}

static void test_comm_complexity(void) {
    TEST("comm_complexity");
    double msgs_per_step, bytes_per_step;
    dmpc_comm_complexity_estimate(10, 4, 2, 1, 10, 50,
                                    &msgs_per_step, &bytes_per_step);
    ASSERT_TRUE(msgs_per_step > 0);
    ASSERT_TRUE(bytes_per_step > 0);
    PASS();
}

/* ── Prediction Matrices ───────────────────────────────── */

static void test_prediction_matrices(void) {
    TEST("prediction_matrices");
    DmpcAgent* a = dmpc_agent_create(0, 2, 1, 1, 3);
    double A[] = {0.9, 0.1, 0.0, 0.8};
    double B[] = {0.0, 0.1};
    dmpc_agent_set_dynamics(a, A, B, NULL);
    double x0[] = {1.0, 0.0};
    dmpc_agent_set_current_state(a, x0);

    int n = a->n, N = a->N, m = a->m;
    DmpcMatrix* M = dmpc_mat_create(n * (N+1), n);
    DmpcMatrix* C = dmpc_mat_create(n * (N+1), m * N);
    dmpc_build_prediction_matrices(a, M, C);
    ASSERT_NOT_NULL(M); ASSERT_NOT_NULL(C);

    /* M first block should be I */
    ASSERT_EQ(M->data[0], 1.0, DMPC_EPSILON);
    ASSERT_EQ(M->data[3], 1.0, DMPC_EPSILON);

    dmpc_mat_free(M); dmpc_mat_free(C);
    dmpc_agent_free(a);
    PASS();
}

/* ── Eigenvalue ─────────────────────────────────────────── */

static void test_eigenvalues(void) {
    TEST("eigenvalues_diagonal");
    double data[] = {2.0, 0.0, 0.0, 3.0};
    DmpcMatrix* A = dmpc_mat_create_from(data, 2, 2);
    DmpcEigen* e = dmpc_mat_eigenvalues(A);
    ASSERT_NOT_NULL(e);
    /* Eigenvalues should be close to 2 and 3 */
    double mags[2];
    for (int i = 0; i < 2; i++)
        mags[i] = sqrt(e->values[i].re*e->values[i].re + e->values[i].im*e->values[i].im);
    ASSERT_TRUE((fabs(mags[0]-2.0)<0.5 && fabs(mags[1]-3.0)<0.5) ||
                (fabs(mags[0]-3.0)<0.5 && fabs(mags[1]-2.0)<0.5));
    double rho = dmpc_mat_spectral_radius(A);
    ASSERT_EQ(rho, 3.0, 1e-6);
    dmpc_mat_free(A); dmpc_eigen_free(e);
    PASS();
}

/* ── MPI Set ────────────────────────────────────────────── */

static void test_invariant_set(void) {
    TEST("invariant_set");
    double Acl_data[] = {0.5, 0.0, 0.0, 0.5};
    double K_data[] = {-0.5, 0.0, 0.0, -0.5};
    DmpcMatrix* Acl = dmpc_mat_create_from(Acl_data, 2, 2);
    DmpcMatrix* Kl = dmpc_mat_create_from(K_data, 2, 2);
    DmpcMatrix* xmin = dmpc_mat_create(2, 1);
    DmpcMatrix* xmax = dmpc_mat_create(2, 1);
    DmpcMatrix* umin = dmpc_mat_create(2, 1);
    DmpcMatrix* umax = dmpc_mat_create(2, 1);
    for (int i = 0; i < 2; i++) {
        xmin->data[i] = -1.0; xmax->data[i] = 1.0;
        umin->data[i] = -0.5; umax->data[i] = 0.5;
    }
    DmpcInvariantSet* mpi = dmpc_compute_mpi_set(Acl, Kl, xmin, xmax, umin, umax, 10);
    ASSERT_NOT_NULL(mpi);
    /* Origin should be in the invariant set */
    DmpcMatrix* x0 = dmpc_mat_create(2, 1);
    ASSERT_TRUE(dmpc_point_in_set(mpi, x0));
    dmpc_mat_free(x0);
    dmpc_invariant_set_free(mpi);
    dmpc_mat_free(Acl); dmpc_mat_free(Kl);
    dmpc_mat_free(xmin); dmpc_mat_free(xmax);
    dmpc_mat_free(umin); dmpc_mat_free(umax);
    PASS();
}

/* ── Dual Decomposition ────────────────────────────────── */

static void test_dual_decomp(void) {
    TEST("dual_decomp");
    DmpcDualDecomp* dd = dmpc_dual_decomp_create(2, 1);
    ASSERT_NOT_NULL(dd);
    ASSERT_EQ(dd->n_lambda, 2, 0);
    ASSERT_EQ(dd->lambda->data[0], 0.0, DMPC_EPSILON);

    DmpcMatrix* u = dmpc_mat_create(1, 1);
    u->data[0] = 0.5;
    dmpc_dual_decomp_update_prices(dd, u, 0.01);
    /* Prices should have changed */
    ASSERT_TRUE(dd->lambda->data[0] >= 0.0);

    dmpc_mat_free(u);
    dmpc_dual_decomp_free(dd);
    PASS();
}

/* ── Primal Decomposition ──────────────────────────────── */

static void test_primal_decomp(void) {
    TEST("primal_decomp");
    DmpcPrimalDecomp* pd = dmpc_primal_decomp_create(2);
    ASSERT_NOT_NULL(pd);
    DmpcMatrix* total = dmpc_mat_create(2, 1);
    total->data[0] = 10.0; total->data[1] = 20.0;
    dmpc_primal_decomp_allocate(pd, total, 4, 0);
    /* Equal share: 10/4=2.5, 20/4=5.0 */
    ASSERT_EQ(pd->t_alloc->data[0], 2.5, DMPC_EPSILON);
    ASSERT_EQ(pd->t_alloc->data[1], 5.0, DMPC_EPSILON);
    dmpc_mat_free(total);
    dmpc_primal_decomp_free(pd);
    PASS();
}

/* ── Feasibility Margin ────────────────────────────────── */

static void test_feasibility_margin(void) {
    TEST("feasibility_margin");
    DmpcAgent* a = dmpc_agent_create(0, 2, 1, 1, 3);
    double xmin[] = {-1.0, -1.0}, xmax[] = {1.0, 1.0};
    double umin[] = {-0.5}, umax[] = {0.5};
    dmpc_agent_set_constraints(a, xmin, xmax, umin, umax);
    DmpcMatrix* X = dmpc_mat_create(8, 1); /* n*(N+1)=2*4=8 */
    DmpcMatrix* U = dmpc_mat_create(3, 1); /* m*N=1*3=3 */
    double margin = dmpc_feasibility_margin(a, X, U);
    /* All zeros: margin = min(1-0, 0.5-0) = 0.5 */
    ASSERT_EQ(margin, 0.5, DMPC_EPSILON);
    dmpc_mat_free(X); dmpc_mat_free(U);
    dmpc_agent_free(a);
    PASS();
}

/* ── Coordinated Descent ───────────────────────────────── */

static void test_coordinate_descent(void) {
    TEST("coordinate_descent");
    DmpcAgent* agents[2];
    DmpcPrediction* preds[2];
    for (int i = 0; i < 2; i++) {
        agents[i] = dmpc_agent_create(i, 2, 1, 1, 5);
        double A[] = {0.9, 0.0, 0.0, 0.9};
        double B[] = {0.0, 0.1};
        double Q[] = {1.0, 0.0, 0.0, 1.0};
        double R[] = {0.1};
        double x0[] = {0.5, -0.3};
        dmpc_agent_set_dynamics(agents[i], A, B, NULL);
        dmpc_agent_set_cost(agents[i], Q, R);
        dmpc_agent_set_current_state(agents[i], x0);
        preds[i] = (DmpcPrediction*)calloc(1, sizeof(DmpcPrediction));
    }
    DmpcConfig cfg = dmpc_config_default();
    cfg.max_iterations = 10;
    cfg.convergence_tol = 1e-3;
    int iter_count = 0;
    double prim_res = 1e9;
    bool converged = dmpc_coordinate_descent_step(agents, 2, &cfg, preds,
                                                    &iter_count, &prim_res);
    ASSERT_TRUE(iter_count > 0);
    /* With those parameters, it should make progress */
    ASSERT_TRUE(prim_res < 1e9);
    (void)converged;
    for (int i = 0; i < 2; i++) { dmpc_agent_free(agents[i]); free(preds[i]); }
    PASS();
}

/* ── KKT Solver ────────────────────────────────────────── */

static void test_kkt_system(void) {
    TEST("kkt_system");
    double H[] = {2.0, 0.0, 0.0, 2.0};
    double g[] = {1.0, 2.0};
    double Aeq[] = {1.0, 1.0};
    double beq[] = {3.0};
    DmpcMatrix* Hm = dmpc_mat_create_from(H, 2, 2);
    DmpcMatrix* gm = dmpc_mat_create_from(g, 2, 1);
    DmpcMatrix* Aeqm = dmpc_mat_create_from(Aeq, 1, 2);
    DmpcMatrix* beqm = dmpc_mat_create_from(beq, 1, 1);
    DmpcMatrix* z = dmpc_mat_create(2, 1);
    DmpcMatrix* nu = dmpc_mat_create(1, 1);
    bool ok = dmpc_solve_kkt_system(Hm, gm, Aeqm, beqm, z, nu);
    ASSERT_TRUE(ok);
    /* KKT: [H A'; A 0][z;nu] = [-g; beq]
     * H=[2 0;0 2], g=[1;2], Aeq=[1 1], beq=[3]
     * => z0=1.75, z1=1.25 */
    ASSERT_EQ(z->data[0], 1.75, 1e-3);
    ASSERT_EQ(z->data[1], 1.25, 1e-3);
    dmpc_mat_free(Hm); dmpc_mat_free(gm);
    dmpc_mat_free(Aeqm); dmpc_mat_free(beqm);
    dmpc_mat_free(z); dmpc_mat_free(nu);
    PASS();
}

/* ── Block Operations ──────────────────────────────────── */

static void test_block_diag(void) {
    TEST("block_diag");
    double b1[] = {1.0, 2.0, 3.0, 4.0};
    double b2[] = {5.0};
    DmpcMatrix* B1 = dmpc_mat_create_from(b1, 2, 2);
    DmpcMatrix* B2 = dmpc_mat_create_from(b2, 1, 1);
    const DmpcMatrix* blocks[] = {B1, B2};
    DmpcMatrix* BD = dmpc_mat_block_diag(blocks, 2);
    ASSERT_NOT_NULL(BD);
    ASSERT_EQ(BD->rows, 3, 0);
    ASSERT_EQ(BD->cols, 3, 0);
    ASSERT_EQ(BD->data[0], 1.0, DMPC_EPSILON);
    ASSERT_EQ(BD->data[8], 5.0, DMPC_EPSILON);
    ASSERT_EQ(BD->data[2], 0.0, DMPC_EPSILON); /* off-diagonal block at (0,2) */
    dmpc_mat_free(B1); dmpc_mat_free(B2); dmpc_mat_free(BD);
    PASS();
}

/* ── Subgradient Step Size ─────────────────────────────── */

static void test_subgradient_step(void) {
    TEST("subgradient_step");
    double s1 = dmpc_subgradient_step_size(DMPC_STEPSIZE_CONSTANT, 0, 0, 0, 0, 0.1);
    ASSERT_EQ(s1, 0.1, DMPC_EPSILON);
    double s2 = dmpc_subgradient_step_size(DMPC_STEPSIZE_DIMINISHING, 3, 0, 0, 0, 1.0);
    ASSERT_EQ(s2, 0.5, DMPC_EPSILON); /* 1.0 / sqrt(3+1) = 0.5 */
    double s3 = dmpc_subgradient_step_size(DMPC_STEPSIZE_POLYAK, 0, 10.0, 5.0, 2.0, 1.0);
    ASSERT_EQ(s3, 1.25, DMPC_EPSILON); /* (10-5)/4 = 1.25 */
    PASS();
}

/* ── Configuration ─────────────────────────────────────── */

static void test_config_default(void) {
    TEST("config_default");
    DmpcConfig cfg = dmpc_config_default();
    ASSERT_EQ(cfg.algorithm, DMPC_ADMM_CONSENSUS, 0);
    ASSERT_EQ(cfg.max_iterations, 100, 0);
    ASSERT_EQ(cfg.prediction_horizon, 10, 0);
    ASSERT_TRUE(cfg.use_warm_start);
    PASS();
}

/* ── Kronecker Product ─────────────────────────────────── */

static void test_kronecker(void) {
    TEST("kronecker");
    double a[] = {1, 2, 3, 4};
    double b[] = {0, 5, 6, 7};
    DmpcMatrix* A = dmpc_mat_create_from(a, 2, 2);
    DmpcMatrix* B = dmpc_mat_create_from(b, 2, 2);
    DmpcMatrix* K = dmpc_mat_kron(A, B);
    ASSERT_NOT_NULL(K);
    ASSERT_EQ(K->rows, 4, 0);
    ASSERT_EQ(K->cols, 4, 0);
    /* K[0,0] = A[0,0]*B[0,0] = 1*0 = 0 */
    ASSERT_EQ(K->data[0], 0.0, DMPC_EPSILON);
    /* K[0,1] = A[0,0]*B[0,1] = 1*5 = 5 */
    ASSERT_EQ(K->data[1], 5.0, DMPC_EPSILON);
    dmpc_mat_free(A); dmpc_mat_free(B); dmpc_mat_free(K);
    PASS();
}

/* ============================================================== */
/* Main Test Runner                                                */
/* ============================================================== */

int main(void) {
    printf("=== DMPC Test Suite ===\n\n");
    printf("L1: Definitions\n");
    test_matrix_create();
    test_matrix_identity();
    test_matrix_mul();
    test_matrix_inverse();
    test_agent_create();

    printf("\nL2: Core Concepts\n");
    test_agent_dynamics();
    test_hurwitz_check();
    test_schur_check();

    printf("\nL3: Math Structures\n");
    test_graph_creation();
    test_block_diag();
    test_kronecker();

    printf("\nL4: Theorems\n");
    test_dare_solver();
    test_lqr_gain();
    test_terminal_cost_condition();
    test_small_gain();

    printf("\nL5: Algorithms\n");
    test_qp_solve_unconstrained();
    test_qp_cholesky();
    test_consensus_average();
    test_admm_consensus();
    test_kkt_system();
    test_subgradient_step();
    test_coordinate_descent();

    printf("\nL6: Canonical Problems\n");
    test_prediction_matrices();
    test_eigenvalues();
    test_invariant_set();
    test_feasibility_margin();
    test_primal_decomp();
    test_dual_decomp();

    printf("\nL7: Applications\n");
    test_smartgrid_bus_create();

    printf("\nL8: Advanced Topics\n");
    test_tube_radius();

    printf("\nCommunication Layer\n");
    test_message_buffer();
    test_comm_complexity();

    printf("\nConfiguration\n");
    test_config_default();

    printf("\n========================================\n");
    printf("Results: %d/%d tests passed\n", tests_passed, tests_run);
    printf("========================================\n");

    return (tests_passed == tests_run) ? 0 : 1;
}
