#include "nmpc_core.h"
#include "nmpc_dynamics.h"
#include "nmpc_models.h"
#include "nmpc_stability.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * quadrotor_nmpc_demo.c
 * Nonlinear MPC for planar quadrotor position tracking.
 * Controls two rotors to track a desired (y,z) position.
 *
 * State: x = [y, z, phi, vy, vz, phi_dot]
 * Input: u = [F1, F2]  (thrust per rotor, N)
 *
 * Demonstrates trajectory tracking with nonlinear dynamics
 * and input constraints.
 */

int main(void) {
    printf("=== NMPC Quadrotor Position Tracking ===\n\n");
    int nx = 6, nu = 2, N = 10;
    double dt = 0.1;
    NMPCProblem* prob = nmpc_problem_create(nx, nu, N, dt);
    nmpc_set_dynamics_continuous(prob, quadrotor_dynamics);

    /* Cost weights: heavily penalize position errors */
    double Q[] = {10.0, 10.0, 5.0, 0.1, 0.1, 0.1};
    double R[] = {0.01, 0.01};
    nmpc_set_stage_cost_quadratic(prob, Q, R);
    double xref[] = {1.0, 2.0, 0.0, 0.0, 0.0, 0.0};
    double uref[] = {2.4525, 2.4525};  /* hover thrust */
    nmpc_set_reference(prob, xref, uref);

    double u_lb[] = {0.0, 0.0}, u_ub[] = {10.0, 10.0};
    nmpc_set_box_constraints(prob, NULL, NULL, u_lb, u_ub);

    /* Start from origin at rest */
    double x0[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    NMPCConfig cfg = {0.1, 30, true, false, 1.0, 1};
    NMPCLoop* loop = nmpc_loop_create(prob, &cfg, x0);

    printf("Initial: y=%.2f, z=%.2f, phi=%.2f\n", x0[0], x0[1], x0[2]);
    printf("Target:  y=%.2f, z=%.2f, phi=%.2f\n", xref[0], xref[1], xref[2]);
    printf("Horizon: N=%d, dt=%.2fs\n\n", N, dt);
    printf("%5s %8s %8s %8s %8s %8s\n",
           "Step", "y", "z", "phi", "F1", "F2");
    printf("----- -------- -------- -------- -------- --------\n");

    for (int k = 0; k < 8; k++) {
        nmpc_solve(loop);
        double u0[2];
        nmpc_get_first_control(loop->solution, u0);
        double xdot[6];
        quadrotor_dynamics(loop->x_current, u0, xdot, &prob->dims);
        for (int i = 0; i < nx; i++)
            loop->x_current[i] += dt * xdot[i];
        printf("%5d %8.3f %8.3f %8.3f %8.3f %8.3f\n",
               k, loop->x_current[0], loop->x_current[1],
               loop->x_current[2], u0[0], u0[1]);
    }
    printf("\nFinal: y=%.3f, z=%.3f, phi=%.3f\n",
           loop->x_current[0], loop->x_current[1],
           loop->x_current[2]);
    printf("Quadrotor NMPC demo complete.\n");

    nmpc_loop_free(loop);
    nmpc_problem_free(prob);
    return 0;
}
