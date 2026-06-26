#include "nmpc_core.h"
#include "nmpc_dynamics.h"
#include "nmpc_models.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * cstr_nmpc_demo.c
 * Nonlinear MPC for CSTR (Continuous Stirred Tank Reactor) temperature control.
 * Controls jacket temperature Tj to track concentration setpoint.
 *
 * Exothermic reaction A -> B. Open-loop can be unstable at middle conversion.
 * NMPC stabilizes the reactor at the desired operating point.
 *
 * State: x = [Ca (mol/L), T (K)]
 * Input: u = [Tj (K)]
 */

int main(void) {
    printf("=== NMPC CSTR Temperature Control ===\n\n");
    int nx = 2, nu = 1, N = 15;
    double dt = 0.5;
    NMPCProblem* prob = nmpc_problem_create(nx, nu, N, dt);
    nmpc_set_dynamics_continuous(prob, cstr_dynamics);

    /* Cost: track Ca=0.1, T~350K */
    double Q[] = {100.0, 0.01};
    double R[] = {0.001};
    nmpc_set_stage_cost_quadratic(prob, Q, R);
    double xref[] = {0.1, 350.0}, uref[] = {300.0};
    nmpc_set_reference(prob, xref, uref);

    /* Constraints */
    double x_lb[] = {0.0, 300.0}, x_ub[] = {2.0, 450.0};
    double u_lb[] = {280.0}, u_ub[] = {370.0};
    nmpc_set_box_constraints(prob, x_lb, x_ub, u_lb, u_ub);

    /* Start at low conversion steady state */
    double x0[] = {0.9, 340.0};
    NMPCConfig cfg = {0.5, 40, true, false, 1.0, 1};
    NMPCLoop* loop = nmpc_loop_create(prob, &cfg, x0);

    printf("Initial: Ca=%.4f mol/L, T=%.1f K\n", x0[0], x0[1]);
    printf("Target:  Ca=%.4f mol/L, T=%.1f K\n", xref[0], xref[1]);
    printf("Horizon: N=%d, dt=%.2fs (%.1fs look-ahead)\n\n", N, dt, N*dt);
    printf("%5s %10s %10s %10s %10s\n",
           "Step", "Ca", "T(K)", "Tj(K)", "Cost");
    printf("----- ---------- ---------- ---------- ----------\n");

    for (int k = 0; k < 8; k++) {
        nmpc_solve(loop);
        double u0;
        nmpc_get_first_control(loop->solution, &u0);
        double xdot[2];
        cstr_dynamics(loop->x_current, &u0, xdot, &prob->dims);
        for (int i = 0; i < nx; i++)
            loop->x_current[i] += dt * xdot[i];
        printf("%5d %10.4f %10.1f %10.1f %10.2f\n",
               k, loop->x_current[0], loop->x_current[1],
               u0, loop->solution->cost);
    }
    printf("\nFinal: Ca=%.4f mol/L, T=%.1f K\n",
           loop->x_current[0], loop->x_current[1]);
    printf("CSTR NMPC demo complete.\n");

    nmpc_loop_free(loop);
    nmpc_problem_free(prob);
    return 0;
}
