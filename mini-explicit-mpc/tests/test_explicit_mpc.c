/* ============================================================================
 * test_explicit_mpc.c - Assert-based tests for explicit MPC module
 * ============================================================================ */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <assert.h>
#include "explicit_mpc.h"
#include "polyhedron.h"
#include "mp_qp.h"
#include "region_search.h"
#include "pwa_utils.h"

static int tests_run = 0;
static int tests_passed = 0;

#define TEST(name) do { tests_run++; printf("  TEST %s... ", name); } while(0)
#define PASS() do { tests_passed++; printf("PASS\n"); } while(0)
#define FAIL(msg) do { printf("FAIL: %s\n", msg); } while(0)
#define CHECK(cond, msg) do { if (!(cond)) { FAIL(msg); return; } } while(0)

static void test_empc_create(void) {
    TEST("empc_create");
    ExplicitMPC* e = empc_create(2, 1, 5);
    CHECK(e != NULL, "create failed");
    CHECK(e->state_dim == 2, "state_dim");
    CHECK(e->input_dim == 1, "input_dim");
    CHECK(e->horizon == 5, "horizon");
    CHECK(e->n_regions == 0, "n_regions initial");
    empc_free(e);
    PASS();
}

static void test_empc_add_region(void) {
    TEST("empc_add_region");
    ExplicitMPC* e = empc_create(2, 1, 5);
    CHECK(e != NULL, "create");
    double A[] = {1,0, 0,1, -1,0, 0,-1};
    double b[] = {1,1,1,1};
    double K[] = {-0.5, -0.2};
    double c[] = {0.0};
    int id = empc_add_region(e, A, b, 4, K, c);
    CHECK(id == 0, "region id");
    CHECK(e->n_regions == 1, "n_regions");
    empc_free(e);
    PASS();
}

static void test_empc_find_region(void) {
    TEST("empc_find_region");
    ExplicitMPC* e = empc_create(1, 1, 3);
    double A[] = {1.0, -1.0};
    double b[] = {1.0, 1.0};
    double K[] = {-0.5};
    double c[] = {0.0};
    empc_add_region(e, A, b, 2, K, c);
    double x1[] = {0.0};
    double x2[] = {2.0};
    int r1 = empc_find_region(e, x1);
    int r2 = empc_find_region(e, x2);
    CHECK(r1 == 0, "interior point");
    CHECK(r2 == -1, "exterior point");
    empc_free(e);
    PASS();
}

static void test_empc_evaluate(void) {
    TEST("empc_evaluate");
    ExplicitMPC* e = empc_create(2, 1, 5);
    double A[] = {1,0, -1,0, 0,1, 0,-1};
    double b[] = {5,5,5,5};
    double K[] = {-1.0, -0.5};
    double c[] = {0.0};
    empc_add_region(e, A, b, 4, K, c);
    double x[] = {1.0, 2.0};
    double u[1];
    int ret = empc_evaluate(e, x, u);
    CHECK(ret == 0, "evaluate returned error");
    CHECK(fabs(u[0] - (-2.0)) < 1e-6, "control value");
    empc_free(e);
    PASS();
}

static void test_polyhedron_create(void) {
    TEST("poly_create");
    Polyhedron* P = poly_create(3);
    CHECK(P != NULL, "create");
    CHECK(P->n == 3, "dim");
    poly_free(P);
    PASS();
}

static void test_poly_contains(void) {
    TEST("poly_contains");
    Polyhedron* P = poly_create(2);
    double* H = (double*)malloc(4*2*sizeof(double));
    double* K = (double*)malloc(4*sizeof(double));
    H[0]=1;H[1]=0;K[0]=1;
    H[2]=0;H[3]=1;K[1]=1;
    H[4]=-1;H[5]=0;K[2]=1;
    H[6]=0;H[7]=-1;K[3]=1;
    poly_set_hrep(P, H, K, 4);
    double x1[] = {0,0};
    double x2[] = {2,0};
    CHECK(poly_contains_point(P, x1, 1e-9), "inside");
    CHECK(!poly_contains_point(P, x2, 1e-9), "outside");
    poly_free(P);
    PASS();
}

static void test_mpqp_create(void) {
    TEST("mpqp_create");
    MPQP_Problem* p = mpqp_create(2, 2, 4);
    CHECK(p != NULL, "create");
    CHECK(p->m == 2, "m");
    CHECK(p->n == 2, "n");
    mpqp_free(p);
    PASS();
}

static void test_active_set(void) {
    TEST("active_set");
    ActiveSet* as = active_set_create(4);
    CHECK(as != NULL, "create");
    active_set_add(as, 1);
    active_set_add(as, 3);
    CHECK(active_set_contains(as, 1), "contains 1");
    CHECK(!active_set_contains(as, 0), "!contains 0");
    active_set_remove(as, 1);
    CHECK(!active_set_contains(as, 1), "removed");
    active_set_free(as);
    PASS();
}

static void test_lti_system(void) {
    TEST("lti_system");
    LTI_System* s = lti_create(2, 1, 0.1);
    CHECK(s != NULL, "create");
    double A[] = {1,0,0,1};
    double B[] = {0.1, 0};
    lti_set_dynamics(s, A, B);
    CHECK(fabs(s->A[0] - 1.0) < 1e-9, "A[0]");
    lti_free(s);
    PASS();
}

static void test_simulation(void) {
    TEST("simulation");
    ExplicitMPC* e = empc_create(2, 1, 3);
    double A_reg[] = {1,0, -1,0, 0,1, 0,-1};
    double b_reg[] = {10,10,10,10};
    double K[] = {-0.5, -0.2};
    double c[] = {0.0};
    empc_add_region(e, A_reg, b_reg, 4, K, c);
    LTI_System* sys = lti_create(2, 1, 0.1);
    double A_sys[] = {1,0.1,0,1};
    double B_sys[] = {0,0.1};
    lti_set_dynamics(sys, A_sys, B_sys);
    EMPC_SimState* sim = empc_sim_create(2, 1, 20);
    CHECK(sim != NULL, "sim create");
    double x0[] = {1.0, 0.0};
    memcpy(sim->x, x0, 2*sizeof(double));
    empc_sim_run(sim, e, sys, 10);
    CHECK(sim->iteration > 0, "sim stepped");
    CHECK(!empc_check_constraint_violation(sim, e), "no violation");
    empc_sim_free(sim);
    lti_free(sys);
    empc_free(e);
    PASS();
}

static void test_value_function(void) {
    TEST("value_function");
    ExplicitMPC* e = empc_create(2, 1, 3);
    double Q[] = {1,0,0,1};
    double R[] = {0.1};
    double P[] = {1,0,0,1};
    empc_set_weights(e, Q, R, P);
    double A[] = {1,0,-1,0,0,1,0,-1};
    double b[] = {5,5,5,5};
    double K[] = {-0.3, -0.1};
    double c[] = {0.0};
    empc_add_region(e, A, b, 4, K, c);
    double x[] = {1.0, 2.0};
    double J = empc_value_function(e, x);
    CHECK(J >= 0.0, "J non-negative");
    CHECK(J < INFINITY, "J finite");
    empc_free(e);
    PASS();
}

static void test_bbox_search(void) {
    TEST("bbox_search");
    ExplicitMPC* e = empc_create(2, 1, 3);
    double A[] = {1,0,-1,0,0,1,0,-1};
    double b[] = {2,2,2,2};
    double K[] = {-0.5, -0.3};
    double c[] = {0.0};
    empc_add_region(e, A, b, 4, K, c);
    BoundingBoxIndex* bb = region_bbox_build(e);
    CHECK(bb != NULL, "bb build");
    double x[] = {0.5, 0.5};
    int rid = region_search_bbox(e, x, bb);
    CHECK(rid == 0, "found via bbox");
    region_bbox_free(bb);
    empc_free(e);
    PASS();
}

static void test_pwa_lipschitz(void) {
    TEST("pwa_lipschitz");
    ExplicitMPC* e = empc_create(2, 1, 3);
    double A[] = {1,0,-1,0,0,1,0,-1};
    double b[] = {3,3,3,3};
    double K[] = {-0.5, -0.2};
    double c[] = {0.0};
    empc_add_region(e, A, b, 4, K, c);
    double L = pwa_lipschitz_constant(e);
    CHECK(L > 0.0, "L positive");
    empc_free(e);
    PASS();
}

static void test_region_count(void) {
    TEST("region_count");
    ExplicitMPC* e = empc_create(2, 1, 3);
    double A[] = {1,0,-1,0,0,1,0,-1};
    double b[] = {1,1,1,1};
    double K[] = {-0.1, -0.1};
    double c[] = {0.0};
    empc_add_region(e, A, b, 4, K, c);
    CHECK(pwa_count_regions(e) == 1, "count");
    empc_free(e);
    PASS();
}

int main(void) {
    printf("============================================================\n");
    printf("  mini-explicit-mpc Test Suite\n");
    printf("============================================================\n");
    test_empc_create();
    test_empc_add_region();
    test_empc_find_region();
    test_empc_evaluate();
    test_polyhedron_create();
    test_poly_contains();
    test_mpqp_create();
    test_active_set();
    test_lti_system();
    test_simulation();
    test_value_function();
    test_bbox_search();
    test_pwa_lipschitz();
    test_region_count();
    printf("------------------------------------------------------------\n");
    printf("  Results: %d/%d tests passed\n", tests_passed, tests_run);
    printf("============================================================\n");
    return (tests_passed == tests_run) ? 0 : 1;
}
