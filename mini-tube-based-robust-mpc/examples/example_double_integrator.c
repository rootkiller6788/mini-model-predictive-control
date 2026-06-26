/**
 * @file example_double_integrator.c
 * @brief Tube-Based Robust MPC — Double Integrator with Bounded Disturbance
 *
 * L6 Canonical Problem: Double integrator is the simplest second-order
 * system and serves as a benchmark for MPC algorithms.
 *
 * System:  x₁⁺ = x₁ + dt·x₂ + 0.5·dt²·u + w₁
 *          x₂⁺ = x₂ + dt·u + w₂
 *
 * where w ∈ W = {w | ‖w‖_∞ ≤ 0.02} is bounded disturbance.
 *
 * Constraints: |x₁| ≤ 5, |x₂| ≤ 3, |u| ≤ 2
 * Horizon: N = 10
 * Cost: Q = diag(1, 1), R = 0.1, P = DARE solution
 *
 * This example demonstrates:
 *   - Tube construction and constraint tightening
 *   - Ancillary feedback controller (LQR)
 *   - Comparison of nominal-only vs tube-based MPC under disturbance
 *
 * References:
 *   Mayne, D. Q. et al. (2005). Automatica, 41(2):219-224.
 *
 * Nine-school course alignment:
 *   MIT 6.832 — Robust MPC for double integrator
 *   Stanford AA203 — Tube MPC benchmark
 *   Berkeley EE222 — Robustness example
 *   CMU 18-879 — Disturbance rejection
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "tube_mpc_defs.h"
#include "tube_mpc_controller.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int main(void)
{
    printf("============================================================\n");
    printf("  Tube-Based Robust MPC Example\n");
    printf("  Double Integrator with Bounded Disturbance\n");
    printf("============================================================\n\n");

    /* Parameters */
    int nx = 2, nu = 1, nw = 2;
    int N  = 10;       /* prediction horizon */
    int N_sim = 50;    /* simulation steps */
    double dt = 0.1;   /* sampling time */

    printf("System: Double integrator, dt=%.2f, N=%d, N_sim=%d\n", dt, N, N_sim);
    printf("Disturbance: ‖w‖_∞ ≤ 0.02\n");
    printf("Constraints: |x₁| ≤ 5, |x₂| ≤ 3, |u| ≤ 2\n\n");

    /* Allocate problem */
    TubeMPCProblem *prob = tube_mpc_problem_alloc(nx, nu, nw, 4, 2, 0, N);
    if (!prob) {
        printf("ERROR: Failed to allocate problem\n");
        return 1;
    }

    /* System matrices */
    /* A = [1  dt; 0  1], B = [0.5*dt²; dt] */
    prob->sys.A[0] = 1.0; prob->sys.A[1] = dt;
    prob->sys.A[2] = 0.0; prob->sys.A[3] = 1.0;

    prob->sys.B[0] = 0.5 * dt * dt;
    prob->sys.B[1] = dt;

    /* Cost matrices */
    prob->sys.Q[0] = 1.0; prob->sys.Q[3] = 1.0;
    prob->sys.R[0] = 0.1;

    /* State constraints: |x₁| ≤ 5, |x₂| ≤ 3 */
    prob->H_x[0] =  1.0; prob->H_x[1] = 0.0; prob->h_x[0] = 5.0;
    prob->H_x[2] = -1.0; prob->H_x[3] = 0.0; prob->h_x[1] = 5.0;
    prob->H_x[4] = 0.0; prob->H_x[5] = 1.0; prob->h_x[2] = 3.0;
    prob->H_x[6] = 0.0; prob->H_x[7] = -1.0; prob->h_x[3] = 3.0;

    /* Input constraints: |u| ≤ 2 */
    prob->H_u[0] =  1.0; prob->h_u[0] = 2.0;
    prob->H_u[1] = -1.0; prob->h_u[1] = 2.0;

    /* Disturbance */
    prob->disturb.nw = nw;
    prob->disturb.nwh = 4;
    prob->disturb.H_w = (double *)calloc(8, sizeof(double));
    prob->disturb.h_w = (double *)calloc(4, sizeof(double));
    prob->disturb.w_max = 0.02;

    /* Initialize */
    TubeMPCOptions opts;
    opts.max_iter = 200;
    opts.tol = 1e-4;
    opts.feas_tol = 1e-6;
    opts.use_warm_start = 0;
    opts.verbose = 0;

    printf("Initializing tube MPC... ");
    int ret = tube_mpc_initialize(prob, &opts);
    if (ret != 0) {
        printf("FAILED (ret=%d)\n", ret);
        printf("Note: initialization may fail if system is not stabilizable\n");
        printf("or if tightened constraints become empty.\n");
        printf("Try with larger constraint bounds or smaller disturbance.\n");
        tube_mpc_problem_free(prob);
        return 1;
    }
    printf("OK\n");

    /* Print tube info */
    printf("  Tube initialized: ");
    printf("tightened_ok=%d, alpha=%.4f\n",
           prob->tightened_ok, prob->tube.alpha);
    printf("  A_K spectral radius: ");
    {
        double A_K[4];
        for (int i = 0; i < 4; i++) A_K[i] = prob->sys.A[i];
        A_K[0] -= prob->sys.B[0] * prob->sys.K_anc[0];
        A_K[1] -= prob->sys.B[0] * prob->sys.K_anc[1];
        A_K[2] -= prob->sys.B[1] * prob->sys.K_anc[0];
        A_K[3] -= prob->sys.B[1] * prob->sys.K_anc[1];
        double rho = matrix_spectral_radius(A_K, 2);
        printf("%.6f\n", rho);
    }

    /* Initial state */
    double x0[2] = {2.0, 0.5};
    printf("\nInitial state: x0 = [%.2f, %.2f]\n", x0[0], x0[1]);

    /* Allocate simulation */
    TubeMPCSimulation *sim = tube_mpc_sim_alloc(N_sim, nx, nu, nw);
    if (!sim) {
        printf("ERROR: Failed to allocate simulation\n");
        tube_mpc_problem_free(prob);
        return 1;
    }

    /* Run simulation */
    printf("Running simulation (%d steps)... ", N_sim);
    ret = tube_mpc_simulate(prob, x0, NULL, N_sim, &opts, sim);
    printf("%s\n", (ret == 0) ? "OK" : "FAILED");

    /* Results */
    printf("\n--- Results ---\n");
    printf("Final actual state:   x_N = [%.4f, %.4f]\n",
           sim->x_traj[N_sim * nx], sim->x_traj[N_sim * nx + 1]);
    printf("Final nominal state:  z_N = [%.4f, %.4f]\n",
           sim->z_traj[N_sim * nx], sim->z_traj[N_sim * nx + 1]);
    printf("Constraint violations: %d / %d\n", sim->n_violations, N_sim);
    printf("Always in tube:       %s\n", sim->always_in_tube ? "YES" : "NO");
    printf("Max tube deviation:   %.6f\n", sim->max_tube_dev);
    printf("Avg tube deviation:   %.6f\n", sim->avg_tube_dev);
    printf("Convergence rate:     %.6f\n", sim->convergence);

    /* Trajectory (first and last few steps) */
    printf("\n--- Trajectory ---\n");
    printf("  k     x1        x2        z1        z2        u         w1        w2\n");
    for (int k = 0; k <= N_sim; k += (N_sim > 10 ? N_sim / 10 : 1)) {
        if (k > N_sim) k = N_sim;
        printf(" %3d  % 8.4f  % 8.4f  % 8.4f  % 8.4f",
               k,
               sim->x_traj[k * nx], sim->x_traj[k * nx + 1],
               sim->z_traj[k * nx], sim->z_traj[k * nx + 1]);
        if (k < N_sim) {
            printf("  % 8.4f  % 8.4f  % 8.4f",
                   sim->u_traj[k * nu],
                   sim->w_traj[k * nw], sim->w_traj[k * nw + 1]);
        }
        printf("\n");
    }

    /* Performance analysis */
    printf("\n--- Performance ---\n");
    printf("Actual cost:  J_actual  = %.6f\n", sim->J_actual);
    printf("Nominal cost: J_nominal = %.6f\n", sim->J_nominal);
    printf("Cost ratio:   J_actual/J_nominal = %.4f\n",
           sim->J_nominal > 1e-10 ? sim->J_actual / sim->J_nominal : 0.0);

    /* Stability check */
    {
        int stable = tube_mpc_verify_robust_stability(prob, 1e-4);
        printf("Robust stability verified: %s\n", stable ? "YES" : "NO");
    }

    /* Recursive feasibility */
    {
        int feas = tube_mpc_verify_recursive_feasibility(prob);
        printf("Recursive feasibility:     %s\n", feas ? "YES" : "NO");
    }

    /* Cleanup */
    tube_mpc_sim_free(sim);
    tube_mpc_problem_free(prob);

    printf("\n============================================================\n");
    printf("  Example complete.\n");
    printf("============================================================\n");

    return 0;
}
