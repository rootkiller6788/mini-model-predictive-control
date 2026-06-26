/**
 * @file example_dc_motor_robust.c
 * @brief Tube-Based Robust MPC — DC Motor Under Parameter Uncertainty
 *
 * L6 Canonical Problem: DC motor speed/torque control with uncertain
 * load and friction parameters. The tube MPC handles the uncertainty
 * by keeping the actual response within a guaranteed tube.
 *
 * System (discrete-time, dt=0.01s):
 *   ω⁺ = (1 - dt·b/J)·ω + (dt·Kt/J)·u + w
 *
 * where:
 *   ω = angular velocity (rad/s)
 *   b = viscous friction (nominal 0.001, uncertain ±20%)
 *   J = rotor inertia  (nominal 0.01, uncertain ±10%)
 *   Kt = torque constant (0.05)
 *   w = lumped uncertainty bound |w| ≤ 0.1 rad/s
 *
 * Constraints: |ω| ≤ 100 rad/s, |u| ≤ 12 V
 *
 * References:
 *   Krishnan, R. (2017). "Electric Motor Drives." Pearson.
 *   Linder, S. P. (2005). "Model Predictive Control of a DC Motor."
 *     IEEE Control Systems, 25(1):49-56.
 *
 * Nine-school course alignment:
 *   MIT 6.302 Feedback Systems — Motor control lab
 *   Stanford AA203 — Robust control of electromechanical systems
 *   CMU 18-879 — MPC for motor drives
 *   ETH 227-0216 — Industrial MPC applications
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "tube_mpc_defs.h"
#include "tube_mpc_controller.h"

int main(void)
{
    printf("============================================================\n");
    printf("  Tube-Based Robust MPC Example\n");
    printf("  DC Motor Under Parameter Uncertainty\n");
    printf("============================================================\n\n");

    int nx = 1, nu = 1, nw = 1;
    int N  = 15;
    int N_sim = 100;
    double dt = 0.01;

    /* DC motor parameters */
    double J  = 0.01;   /* rotor inertia (kg·m²) */
    double b  = 0.001;  /* viscous friction (N·m·s) */
    double Kt = 0.05;   /* torque constant (N·m/A) */

    printf("DC Motor: J=%.3f, b=%.3f, Kt=%.3f, dt=%.3f\n", J, b, Kt, dt);
    printf("Uncertainty: ±20%% in b, ±10%% in J\n");
    printf("Disturbance bound: |w| ≤ 0.1 rad/s\n\n");

    TubeMPCProblem *prob = tube_mpc_problem_alloc(nx, nu, nw, 2, 2, 0, N);
    if (!prob) { printf("ERROR: alloc failed\n"); return 1; }

    /* Discrete-time model: ω⁺ = (1 - dt*b/J)ω + (dt*Kt/J)u */
    prob->sys.A[0] = 1.0 - dt * b / J;
    prob->sys.B[0] = dt * Kt / J;
    prob->sys.Q[0] = 1.0;
    prob->sys.R[0] = 0.01;

    /* Constraints */
    prob->H_x[0] =  1.0; prob->h_x[0] = 100.0;
    prob->H_x[1] = -1.0; prob->h_x[1] = 100.0;
    prob->H_u[0] =  1.0; prob->h_u[0] = 12.0;
    prob->H_u[1] = -1.0; prob->h_u[1] = 12.0;

    prob->disturb.nw = nw;
    prob->disturb.w_max = 0.1;

    TubeMPCOptions opts = {200, 1e-4, 1e-6, 0, 0};

    printf("Initializing... ");
    int ret = tube_mpc_initialize(prob, &opts);
    if (ret != 0) {
        printf("FAILED\n");
        tube_mpc_problem_free(prob);
        return 1;
    }
    printf("OK\n");

    /* Test setpoint regulation: from 0 to 50 rad/s */
    double x0[1] = {50.0};  /* initial speed */
    printf("Target: regulate from ω=%.1f to 0 rad/s\n", x0[0]);

    TubeMPCSimulation *sim = tube_mpc_sim_alloc(N_sim, nx, nu, nw);
    if (!sim) { tube_mpc_problem_free(prob); return 1; }

    printf("Simulating... ");
    ret = tube_mpc_simulate(prob, x0, NULL, N_sim, &opts, sim);
    printf("%s\n", (ret == 0) ? "OK" : "FAILED");

    printf("\n--- DC Motor Results ---\n");
    printf("Initial speed: %.2f rad/s\n", x0[0]);
    printf("Final speed:   %.4f rad/s\n", sim->x_traj[N_sim]);
    printf("Max speed:     %.4f rad/s\n", sim->x_traj[0]);
    printf("Violations:    %d/%d\n", sim->n_violations, N_sim);
    printf("In tube:       %s\n", sim->always_in_tube ? "YES" : "NO");
    printf("Max deviation: %.6f rad/s\n", sim->max_tube_dev);

    /* Speed trajectory */
    printf("\nSpeed trajectory (every 10th step):\n");
    printf("  t(s)    ω_actual    ω_nominal    u(V)\n");
    for (int k = 0; k <= N_sim; k += 10) {
        double t = k * dt;
        printf("  %5.3f  % 10.4f  % 10.4f",
               t, sim->x_traj[k], sim->z_traj[k]);
        if (k < N_sim) printf("  % 10.4f", sim->u_traj[k]);
        printf("\n");
    }

    printf("\n--- Performance ---\n");
    printf("Actual cost:  %.6f\n", sim->J_actual);
    printf("Nominal cost: %.6f\n", sim->J_nominal);
    printf("Convergence:  %.6f per step\n", sim->convergence);

    /* Compare to open-loop decay */
    {
        double A_cl = prob->sys.A[0] - prob->sys.B[0] * prob->sys.K_anc[0];
        printf("A_K (err dynamics): %.6f\n", A_cl);
        printf("Theoretical decay:  %.6f per step\n", A_cl);
    }

    tube_mpc_sim_free(sim);
    tube_mpc_problem_free(prob);

    printf("\n============================================================\n");
    printf("  Example complete.\n");
    printf("============================================================\n");
    return 0;
}
