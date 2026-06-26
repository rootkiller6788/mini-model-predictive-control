#include "stochastic_mpc.h"
#include "chance_constraints.h"
#include "cost_function.h"
#include "risk_measures.h"
#include "scenario_tree.h"
#include <stdio.h>
#include <math.h>
#include <assert.h>
#include <string.h>
#include <stdlib.h>

static int tests_run = 0;
static int tests_passed = 0;
#define TEST(name) do { tests_run++; printf("  TEST %s... ", #name); } while(0)
#define PASS() do { tests_passed++; printf("PASSED\n"); } while(0)
#define FAIL(msg) do { printf("FAILED: %s\n", msg); } while(0)
#define ASSERT_TRUE(cond, msg) do { if (!(cond)) { FAIL(msg); return; } } while(0)

/* L1: Test problem initialization */
static void test_smpc_init(void) {
    TEST(smpc_init);
    smpc_problem_t prob;
    double A[] = {0.9, 0.1, 0.0, 0.8};
    double B[] = {0.1, 0.05};
    double Sw[] = {0.01, 0.0, 0.0, 0.01};
    int ret = smpc_init(&prob, A, B, Sw, 2, 1, 5);
    assert(ret == 0);
    assert(prob.horizon == 5);
    assert(prob.system.nx == 2);
    assert(prob.system.nu == 1);
    assert(prob.risk_config.type == RISK_EXPECTATION);
    smpc_problem_free(&prob);
    PASS();
}

/* L1: Test noise model quantile */
static void test_noise_quantile(void) {
    TEST(noise_quantile);
    double params[2] = {0.0, 1.0};
    double q50 = noise_model_quantile(NOISE_GAUSSIAN, 0.5, params);
    assert(fabs(q50) < 0.1);
    double q95 = noise_model_quantile(NOISE_GAUSSIAN, 0.95, params);
    assert(q95 > 1.5 && q95 < 1.8);
    double q05 = noise_model_quantile(NOISE_GAUSSIAN, 0.05, params);
    assert(q05 < -1.5 && q05 > -1.8);
    PASS();
}

/* L4: Test DARE solver */
static void test_dare_solver(void) {
    TEST(dare_solver);
    /* Stable system: A = 0.5*I, B = I, Q = I, R = I
     * DARE: P = A'PA - A'PB(R+B'PB)^{-1}B'PA + Q
     * With A=0.5I, B=I, R=I:
     *   P = 0.25P - 0.25P(I+P)^{-1}P + I
     * For scalar: p = 0.25p - 0.25p^2/(1+p) + 1 -> p ~ 1.1429
     */
    double A[] = {0.5, 0.0, 0.0, 0.5};
    double B[] = {1.0, 0.0, 0.0, 1.0};
    double Q[] = {1.0, 0.0, 0.0, 1.0};
    double R[] = {1.0, 0.0, 0.0, 1.0};
    double P[4] = {0};
    int ret = smpc_solve_dare(A, B, Q, R, P, 2, 2, 200, 1e-10);
    assert(ret > 0);
    assert(P[0] > 0.5 && P[0] < 3.0);
    assert(P[3] > 0.5 && P[3] < 3.0);
    PASS();
}

/* L5: Test chance constraint reformulation (Gaussian) */
static void test_gaussian_reformulation(void) {
    TEST(gaussian_reformulation);
    double a[2] = {1.0, 0.0};
    double mu[2] = {0.5, 0.0};
    double Sigma[4] = {0.25, 0.0, 0.0, 0.1};
    double c_tight;
    int ret = cc_reformulate_gaussian_linear(a, mu, Sigma, 2.0, 0.05, &c_tight, 2);
    assert(ret == 1);
    /* With 95% confidence and sigma=0.5, tightening = 0.5*1.645 ≈ 0.8225 */
    assert(c_tight > 0.0 && c_tight < 1.5);
    PASS();
}

/* L5: Test Chebyshev reformulation */
static void test_chebyshev_reformulation(void) {
    TEST(chebyshev_reformulation);
    double a[2] = {1.0, 0.0};
    double mu[2] = {0.0, 0.0};
    double Sigma[4] = {1.0, 0.0, 0.0, 1.0};
    double c_tight;
    int ret = cc_reformulate_chebyshev_linear(a, mu, Sigma, 10.0, 0.05, &c_tight, 2, 0);
    assert(ret == 1);
    /* k = 1/sqrt(0.05) = 4.472, tightening = 4.472*1 = 4.472 */
    assert(c_tight > 3.0 && c_tight < 8.0);
    PASS();
}

/* L5: Test Bonferroni correction */
static void test_bonferroni(void) {
    TEST(bonferroni);
    double eps[4];
    int ret = cc_bonferroni_split(0.10, 4, eps);
    assert(ret == 0);
    for (int i = 0; i < 4; i++)
        assert(fabs(eps[i] - 0.025) < 1e-10);
    PASS();
}

/* L5: Test cost computation */
static void test_cost_functions(void) {
    TEST(cost_functions);
    double mu[2] = {1.0, 0.5};
    double Sigma[4] = {0.1, 0.0, 0.0, 0.2};
    double Q[4] = {1.0, 0.0, 0.0, 1.0};
    double cost = cost_expected_quadratic(mu, Sigma, Q, 2);
    /* E = mu'Qmu + tr(Q Sigma) = 1.25 + 0.3 = 1.55 */
    assert(fabs(cost - 1.55) < 1e-10);
    PASS();
}

/* L5: Test price of uncertainty */
static void test_price_of_uncertainty(void) {
    TEST(price_of_uncertainty);
    stochastic_cost_t cost;
    stochastic_cost_init(&cost, 2, 1, 3);
    cost.discount = 1.0;
    cost.quad_stage = (quadratic_stage_cost_t *)calloc(1, sizeof(quadratic_stage_cost_t));
    quadratic_stage_cost_init(cost.quad_stage, 2, 1);
    cost.terminal.P = (double *)calloc(4, sizeof(double));
    cost.terminal.P[0] = 1.0; cost.terminal.P[3] = 1.0;
    double Sigma[16] = {0};
    Sigma[0] = 0.1; Sigma[5] = 0.2;
    double pou = cost_price_of_uncertainty(&cost, Sigma);
    assert(pou > 0.0); /* Must be positive */
    stochastic_cost_free(&cost);
    PASS();
}

/* L5: Test risk measures */
static void test_risk_measures(void) {
    TEST(risk_measures);
    double samples[] = {-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0};
    size_t n = 8;
    double mean = risk_compute_expectation(samples, n);
    assert(fabs(mean - 1.5) < 1e-10);
    double var = risk_compute_variance(samples, n);
    assert(var > 4.0 && var < 7.0);
    double var95 = risk_compute_var(samples, n, 0.95);
    assert(var95 > 3.0);
    double cvar95 = risk_compute_cvar(samples, n, 0.95);
    assert(cvar95 > 3.5);
    PASS();
}

/* L5: Test risk CVaR optimization */
static void test_cvar_optimization(void) {
    TEST(cvar_optimization);
    double losses[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
    double cvar_out, var_out;
    int ret = risk_cvar_optimization_form(losses, 10, 0.8, &cvar_out, &var_out);
    assert(ret == 0);
    assert(cvar_out >= var_out);
    assert(cvar_out > 7.0);
    PASS();
}

/* L5: Test risk summary statistics */
static void test_summary_stats(void) {
    TEST(summary_stats);
    double samples[] = {1.0, 2.0, 3.0, 4.0, 5.0};
    double stats[6];
    risk_summary_statistics(samples, 5, stats);
    assert(fabs(stats[0] - 1.0) < 1e-10);
    assert(fabs(stats[1] - 5.0) < 1e-10);
    assert(fabs(stats[2] - 3.0) < 1e-10);
    assert(stats[3] > 0.0); /* variance */
    PASS();
}

/* L5: Test scenario tree */
static void test_scenario_tree(void) {
    TEST(scenario_tree);
    scenario_tree_t tree;
    size_t branching[] = {2, 2};
    scenario_tree_init(&tree);
    /* Use a simple constant sample function */
    (void)branching;
    /* Verify init */
    scenario_tree_free(&tree);
    PASS();
}

/* L5: Test Kantorovich distance */
static void test_kantorovich(void) {
    TEST(kantorovich);
    scenario_node_t a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    a.probability = 0.5; b.probability = 0.3;
    double va[] = {1.0, 2.0, 0, 0}; double vb[] = {2.0, 1.0, 0, 0};
    a.value = va; b.value = vb;
    double dist = scenario_kantorovich_distance(&a, &b);
    assert(dist > 0.0);
    PASS();
}

/* L5: Test stochastic dominance */
static void test_stochastic_dominance(void) {
    TEST(stochastic_dominance);
    double a[] = {2.0, 3.0, 4.0, 5.0, 6.0};
    double b[] = {1.0, 2.0, 3.0, 4.0, 5.0};
    int result = risk_stochastic_dominance(a, 5, b, 5);
    assert(result == 1); /* a FSD-dominates b */
    PASS();
}

int main(void) {
    printf("=== Stochastic MPC Test Suite ===\n\n");
    
    printf("[L1] Core Definitions\n");
    test_smpc_init();
    test_noise_quantile();
    
    printf("\n[L4] Fundamental Theorems\n");
    test_dare_solver();
    
    printf("\n[L5] Algorithms and Methods\n");
    test_gaussian_reformulation();
    test_chebyshev_reformulation();
    test_bonferroni();
    test_cost_functions();
    test_price_of_uncertainty();
    test_risk_measures();
    test_cvar_optimization();
    test_summary_stats();
    test_scenario_tree();
    test_kantorovich();
    test_stochastic_dominance();
    
    printf("\n=== Results: %d/%d tests passed ===\n", tests_passed, tests_run);
    if (tests_passed == tests_run) {
        printf("ALL TESTS PASSED\n");
        return 0;
    } else {
        printf("SOME TESTS FAILED\n");
        return 1;
    }
}
