/**
 * Example 1: Inventory Control under Demand Uncertainty
 *
 * Problem: A retailer must decide order quantities u_k to maintain
 * inventory x_k while facing uncertain demand w_k ~ N(mu_d, sigma_d^2).
 *
 * Dynamics: x_{k+1} = x_k + u_k - w_k
 * Cost: J = E[ sum (h * max(0, x_k) + p * max(0, -x_k) + c * u_k^2) ]
 * Constraint: P(0 <= x_k <= x_max) >= 0.95
 *
 * This is a canonical stochastic MPC problem (L6).
 * Reference: Bertsekas, "Dynamic Programming & Optimal Control", Vol 1, Ch 4
 *
 * Course: MIT 16.323 Optimal Ctrl, Oxford B4 Predictive Ctrl
 */
#include "stochastic_mpc.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

int main(void)
{
    printf("=== Stochastic MPC: Inventory Control ===\n\n");

    /* System: 1D inventory with uncertain demand */
    size_t nx = 1, nu = 1, N = 10;
    double A[1] = {1.0};
    double B[1] = {1.0};
    double Sigma_w[1] = {4.0};  /* Demand variance sigma_d^2 = 4 */

    smpc_problem_t prob;
    if (smpc_init(&prob, A, B, Sigma_w, nx, nu, N) != 0) {
        printf("Init failed\n"); return 1;
    }

    /* Cost: holding cost h=1, shortage cost p=5, ordering cost c=0.5 */
    double Q[1] = {1.0};   /* Holding cost */
    double R[1] = {0.5};   /* Ordering cost */
    smpc_set_cost(&prob, Q, R, NULL);

    /* Chance constraints: P(0 <= x_k <= 20) >= 0.95 */
    double x_min[1] = {0.0};
    double x_max[1] = {20.0};
    double u_min[1] = {0.0};
    double u_max[1] = {10.0};
    smpc_set_chance_constraints(&prob, x_min, x_max, u_min, u_max, 0.05);

    /* Use Gaussian constraint tightening */
    prob.tightening = TIGHTENING_GAUSSIAN;

    /* Current inventory level */
    double x0[1] = {5.0};

    /* Solve */
    smpc_solution_t sol;
    if (smpc_solve(&prob, x0, &sol, NULL) != 0) {
        printf("Solve failed\n"); smpc_problem_free(&prob); return 1;
    }

    smpc_solution_print(&sol);

    printf("\nOptimal control sequence:\n");
    for (size_t k = 0; k < N; k++)
        printf("  u[%zu] = %.3f\n", k, sol.u_opt[k]);

    printf("\nPredicted state trajectory:\n");
    for (size_t k = 0; k <= N; k++)
        printf("  x[%zu] = %.3f (sigma=%.3f)\n",
               k, sol.x_pred[k], sqrt(fmax(0, sol.x_cov_diag[k])));

    /* Check recursive feasibility (L4) */
    int rf = smpc_check_recursive_feasibility(&prob, &sol);
    printf("\nRecursively feasible: %s\n", rf ? "YES" : "NO");

    /* Price of uncertainty */
    size_t n2 = nx * nx;
    double *Sigma_traj = (double *)calloc((N+1)*n2, sizeof(double));
    if (prob.system.x0_cov) memcpy(Sigma_traj, prob.system.x0_cov, n2*sizeof(double));
    smpc_propagate_covariance(prob.system.A, prob.system.w.covariance,
                              Sigma_traj, nx, N);
    double pou = cost_price_of_uncertainty(&prob.cost, Sigma_traj);
    printf("Price of uncertainty: %.4f\n", pou);
    free(Sigma_traj);

    smpc_solution_free(&sol);
    smpc_problem_free(&prob);
    printf("\nExample 1 complete.\n");
    return 0;
}
