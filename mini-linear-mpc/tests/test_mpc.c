/**
 * @file test_mpc.c
 * @brief Assert-based tests for Linear MPC module
 */

#include "mpc_model.h"
#include "mpc_qp.h"
#include "mpc_utils.h"
#include "mpc_controller.h"
#include "mpc_constraints.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOL 1e-6

static int tests_run = 0;
static int tests_passed = 0;
static int tests_failed = 0;

static void test_model_create(void) {
    tests_run++;
    printf("  TEST model_create ... ");
    mpc_ss_model_t *m = mpc_model_create(2, 1, 2);
    if (!m) { tests_failed++; printf("FAIL: null model\n"); return; }
    if (m->nx != 2) { tests_failed++; printf("FAIL: nx\n"); mpc_model_free(m); return; }
    if (m->nu != 1) { tests_failed++; printf("FAIL: nu\n"); mpc_model_free(m); return; }
    mpc_model_free(m);
    tests_passed++; printf("PASS\n");
}

static void test_tuning_create(void) {
    tests_run++;
    printf("  TEST tuning_create ... ");
    mpc_tuning_t *t = mpc_tuning_create(10, 5, 2, 1);
    if (!t) { tests_failed++; printf("FAIL: null\n"); return; }
    if (t->N != 10) { tests_failed++; printf("FAIL: N\n"); mpc_tuning_free(t); return; }
    mpc_tuning_free(t);
    tests_passed++; printf("PASS\n");
}

static void test_vec_ops(void) {
    tests_run++;
    printf("  TEST vector_ops ... ");
    double a[] = {1,2,3}, b[] = {4,5,6}, c[3];
    mpc_vec_add(a, b, c, 3);
    if (fabs(c[0]-5.0) > TOL || fabs(c[1]-7.0) > TOL || fabs(c[2]-9.0) > TOL) {
        tests_failed++; printf("FAIL: add\n"); return;
    }
    double dot = mpc_vec_dot(a, b, 3);
    if (fabs(dot - 32.0) > TOL) { tests_failed++; printf("FAIL: dot\n"); return; }
    if (fabs(mpc_vec_norm2(a,3) - sqrt(14.0)) > TOL) {
        tests_failed++; printf("FAIL: norm2\n"); return;
    }
    tests_passed++; printf("PASS\n");
}

static void test_mat_ops(void) {
    tests_run++;
    printf("  TEST matrix_ops ... ");
    double A[] = {1,2,3,4}, B[] = {5,6,7,8}, C[4];
    mpc_mat_mul(A, B, C, 2, 2, 2);
    if (fabs(C[0]-19)>TOL || fabs(C[1]-22)>TOL || fabs(C[2]-43)>TOL || fabs(C[3]-50)>TOL) {
        tests_failed++; printf("FAIL: mul\n"); return;
    }
    tests_passed++; printf("PASS\n");
}

static void test_cholesky(void) {
    tests_run++;
    printf("  TEST cholesky ... ");
    double H[] = {4,1,1,3};
    int ret = mpc_cholesky_decomp(H, 2);
    if (ret != 0) { tests_failed++; printf("FAIL: decomp\n"); return; }
    if (fabs(H[0]-2.0) > TOL) { tests_failed++; printf("FAIL: L[0,0]\n"); return; }
    tests_passed++; printf("PASS\n");
}

static void test_spectral_radius(void) {
    tests_run++;
    printf("  TEST spectral_radius ... ");
    double A[] = {0.5, 0, 0, 0.3};
    double rho = mpc_spectral_radius(A, 2);
    if (rho >= 1.0) { tests_failed++; printf("FAIL: rho=%.4f\n", rho); return; }
    if (fabs(rho - 0.5) > 0.01) { tests_failed++; printf("FAIL: rho mismatch\n"); return; }
    tests_passed++; printf("PASS\n");
}

static void test_dare(void) {
    tests_run++;
    printf("  TEST dare_solver ... ");
    double A[] = {0.9, 0, 0, 0.9}, B[] = {1, 0, 0, 1};
    double Q[] = {1,0,0,1}, R[] = {1,0,0,1}, P[4];
    int ret = mpc_dare_solve(A, B, Q, R, 2, 2, P, 100, 1e-8);
    if (ret <= 0) { tests_failed++; printf("FAIL: no convergence (ret=%d)\n", ret); return; }
    if (P[0] <= 0 || P[3] <= 0) { tests_failed++; printf("FAIL: P not PD\n"); return; }
    tests_passed++; printf("PASS\n");
}

static void test_lqr_gain(void) {
    tests_run++;
    printf("  TEST lqr_gain ... ");
    double A[] = {0.9, 0, 0, 0.9}, B[] = {1, 0, 0, 1};
    double Q[] = {1,0,0,1}, R[] = {1,0,0,1}, K[4], P[4];
    int ret = mpc_lqr_gain(A, B, Q, R, 2, 2, K, P, 100, 1e-8);
    if (ret <= 0) { tests_failed++; printf("FAIL: LQR fail (ret=%d)\n", ret); return; }
    double A_cl[] = {A[0]-B[0]*K[0]-B[1]*K[2], A[1]-B[0]*K[1]-B[1]*K[3],
                     A[2]-B[2]*K[0]-B[3]*K[2], A[3]-B[2]*K[1]-B[3]*K[3]};
    if (mpc_spectral_radius(A_cl, 2) >= 1.0) {
        tests_failed++; printf("FAIL: A_cl not stable\n"); return;
    }
    tests_passed++; printf("PASS\n");
}

static void test_qp_unconstrained(void) {
    tests_run++;
    printf("  TEST qp_unconstrained ... ");
    double H[] = {2,0,0,2}, f[] = {-2,-4}, x[2];
    if (mpc_qp_unconstrained_solve(H, f, x, 2) != 0) {
        tests_failed++; printf("FAIL: solve\n"); return;
    }
    if (fabs(x[0]-1.0) > TOL || fabs(x[1]-2.0) > TOL) {
        tests_failed++; printf("FAIL: x wrong\n"); return;
    }
    tests_passed++; printf("PASS\n");
}

static void test_hildreth_qp(void) {
    tests_run++;
    printf("  TEST hildreth_qp ... ");
    mpc_qp_problem_t *qp = mpc_qp_create(2, 2, 0);
    if (!qp) { tests_failed++; printf("FAIL: qp create\n"); return; }
    qp->H[0]=2; qp->H[1]=0; qp->H[2]=0; qp->H[3]=2;
    qp->f[0]=-2; qp->f[1]=-4;
    qp->C[0]=1; qp->C[1]=1; qp->C[2]=-1; qp->C[3]=0;
    qp->d[0]=10; qp->d[1]=0;
    mpc_qp_config_t *cfg = mpc_qp_config_create();
    mpc_qp_result_t *res = mpc_qp_result_create(2, 2);
    int ret = mpc_qp_hildreth(qp, cfg, res);
    if (ret != 0) { tests_failed++; printf("FAIL: solve\n"); goto cleanup; }
    tests_passed++; printf("PASS\n");
cleanup:
    mpc_qp_free(qp); mpc_qp_config_free(cfg); mpc_qp_result_free(res);
}

static void test_discretization(void) {
    tests_run++;
    printf("  TEST discretization ... ");
    double Ac[] = {0,1,0,0}, Bc[] = {0,1};
    double Cc[] = {1,0,0,1}, Dc[] = {0,0};
    double Ad[4], Bd[2], Cd[4], Dd[2];
    int ret = mpc_c2d_zoh(Ac, Bc, Cc, Dc, 2, 1, 2, 0.1, Ad, Bd, Cd, Dd);
    if (ret != 0) { tests_failed++; printf("FAIL: discretize\n"); return; }
    if (fabs(Ad[0]-1.0)>TOL || fabs(Ad[1]-0.1)>TOL) {
        tests_failed++; printf("FAIL: Ad\n"); return;
    }
    tests_passed++; printf("PASS\n");
}

static void test_controllability(void) {
    tests_run++;
    printf("  TEST controllability ... ");
    double A[] = {1,0.1,0,1}, B[] = {0,0.1};
    if (!mpc_is_stabilizable(A, B, 2, 1)) {
        tests_failed++; printf("FAIL: not stabilizable\n"); return;
    }
    tests_passed++; printf("PASS\n");
}

static void test_prediction(void) {
    tests_run++;
    printf("  TEST prediction ... ");
    mpc_ss_model_t *m = mpc_model_create(2, 1, 2);
    m->A[0]=1; m->A[1]=0.1; m->A[2]=0; m->A[3]=1;
    m->B[0]=0; m->B[1]=0.1;
    mpc_prediction_t *p = mpc_prediction_create(3, 2, 1, 0);
    if (mpc_prediction_build(m, 3, p) != 0) {
        tests_failed++; printf("FAIL: build\n"); mpc_prediction_free(p); mpc_model_free(m); return;
    }
    mpc_prediction_free(p); mpc_model_free(m);
    tests_passed++; printf("PASS\n");
}

static void test_controller_create(void) {
    tests_run++;
    printf("  TEST controller_create ... ");
    mpc_ss_model_t *m = mpc_model_create(2, 1, 2);
    mpc_controller_t *c = mpc_controller_create(m, 10, 5);
    if (!c) { tests_failed++; printf("FAIL: null\n"); mpc_model_free(m); return; }
    mpc_controller_free(c); mpc_model_free(m);
    tests_passed++; printf("PASS\n");
}

int main(void) {
    printf("=== Linear MPC Test Suite ===\n\n");
    test_model_create();
    test_tuning_create();
    test_vec_ops();
    test_mat_ops();
    test_cholesky();
    test_spectral_radius();
    test_dare();
    test_lqr_gain();
    test_qp_unconstrained();
    test_hildreth_qp();
    test_discretization();
    test_controllability();
    test_prediction();
    test_controller_create();
    printf("\n=== %d run, %d passed, %d failed ===\n",
           tests_run, tests_passed, tests_failed);
    return tests_failed > 0 ? 1 : 0;
}
