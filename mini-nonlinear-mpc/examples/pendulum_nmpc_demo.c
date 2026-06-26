#include "nmpc_core.h"
#include "nmpc_dynamics.h"
#include "nmpc_models.h"
#include "nmpc_stability.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * pendulum_nmpc_demo.c
 * Nonlinear MPC for inverted pendulum swing-up and stabilization.
 * Starts from hanging-down (theta~pi), swings up to upright (theta=0).
 */

int main(void) {
    printf("=== NMPC Pendulum Swing-Up ===\n\n");
    int nx = 2, nu = 1, N = 20;
    double dt = 0.05;
    NMPCProblem* prob = nmpc_problem_create(nx, nu, N, dt);
    nmpc_set_dynamics_continuous(prob, pendulum_dynamics);
    double Q[] = {100.0, 1.0}, R[] = {0.01};
    nmpc_set_stage_cost_quadratic(prob, Q, R);
    double xref[] = {0.0, 0.0}, uref[] = {0.0};
    nmpc_set_reference(prob, xref, uref);
    double x_lb[] = {-3.1416, -10.0}, x_ub[] = {3.1416, 10.0};
    double u_lb[] = {-5.0}, u_ub[] = {5.0};
    nmpc_set_box_constraints(prob, x_lb, x_ub, u_lb, u_ub);

    double x0[] = {3.0, 0.0};
    NMPCConfig cfg = {0.05, 50, true, false, 1.0, 1};
    NMPCLoop* loop = nmpc_loop_create(prob, &cfg, x0);

    printf("Initial: theta=%.2f rad (hanging down)\n", x0[0]);
    printf("Target:  theta=0.00 rad (upright)\n");
    printf("Horizon: N=%d, dt=%.3fs (%.1fs look-ahead)\n\n", N, dt, N*dt);
    printf("%5s %10s %10s %10s\n", "Step", "theta", "theta_d", "torque");
    printf("----- ---------- ---------- ----------\n");

    for (int k = 0; k < 10; k++) {
        nmpc_solve(loop);
        double u0;
        nmpc_get_first_control(loop->solution, &u0);
        double xdot[2];
        pendulum_dynamics(loop->x_current, &u0, xdot, &prob->dims);
        for (int i = 0; i < nx; i++)
            loop->x_current[i] += dt * xdot[i];
        printf("%5d %10.4f %10.4f %10.4f\n",
               k, loop->x_current[0], loop->x_current[1], u0);
    }
    printf("\nFinal: theta=%.4f rad, theta_dot=%.4f rad/s\n",
           loop->x_current[0], loop->x_current[1]);
    printf("Cost: %.2f\n", loop->solution->cost);

    nmpc_loop_free(loop);
    nmpc_problem_free(prob);
    return 0;
}
