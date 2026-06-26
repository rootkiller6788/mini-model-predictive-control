/**
 * @file example_pendulum.c
 * @brief L6: Inverted pendulum swing-up with RTI-NMPC.
 *
 * This example demonstrates the RTI scheme on the classic
 * inverted pendulum problem (MIT 6.832 Underactuated Robotics).
 *
 * Dynamics: theta'' = (g/L)*sin(theta) - (b/(m*L^2))*theta' + (1/(m*L^2))*u
 *
 * Problem: Swing up from downward (theta=pi) to upward (theta=0)
 * using RTI-NMPC with N=20 horizon.
 *
 * Demonstrates: multiple shooting, condensing, preparation/feedback,
 * warm-start benefit, contraction of shooting gap.
 */
#include "rti_types.h"
#include "rti_multiple_shooting.h"
#include "rti_scheme.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Pendulum parameters */
#define G  9.81
#define L  1.0
#define M  1.0
#define B  0.1

static void pendulum_ode(double t, const double *x, const double *u,
                          const double *p, double *xdot, void *user) {
    (void)t; (void)p; (void)user;
    /* x[0]=theta, x[1]=omega */
    xdot[0] = x[1];
    xdot[1] = (G/L)*sin(x[0]) - (B/(M*L*L))*x[1] + (1.0/(M*L*L))*u[0];
}

int main(void) {
    printf("=== Example: Inverted Pendulum Swing-up with RTI-NMPC ===\n\n");

    int N = 20, nx = 2, nu = 1, ng = 1; /* ng=1 for torque limit */
    int M_sub = 5; /* integration sub-steps per shooting interval */
    double Ts = 0.05; /* 50 ms sampling */

    /* Allocate RTI solver */
    rti_solver_t *rti = rti_solver_alloc(N, nx, nu, ng, ng);
    if (!rti) { printf("ERROR: solver allocation failed\n"); return 1; }
    rti->config.Ts = Ts;
    rti->config.Q_diag_val = 10.0;   /* penalize angular error */
    rti->config.R_diag_val = 0.01;   /* light control penalty */
    rti->config.QN_diag_val = 100.0; /* strong terminal cost */

    /* Initial trajectory: hanging down (theta=pi, omega=0), zero torque */
    double *x_init = (double*)calloc((N+1)*nx, sizeof(double));
    double *u_init = (double*)calloc(N*nu, sizeof(double));
    for (int k = 0; k <= N; k++) {
        x_init[k*nx+0] = M_PI; /* hanging down */
        x_init[k*nx+1] = 0.0;
    }
    for (int k = 0; k < N; k++) u_init[k] = 0.0;

    if (rti_init(rti, x_init, u_init) != 0) {
        printf("ERROR: init failed\n"); free(x_init); free(u_init); rti_solver_free(rti); return 1;
    }

    /* Simulate 200 RTI steps (10 seconds) */
    printf("%8s %12s %12s %12s %12s\n", "Step", "theta", "omega", "torque", "gap");
    double x_plant[2] = {M_PI, 0.0}; /* plant state */
    for (int step = 0; step < 200; step++) {
        /* 1. Preparation (would happen between t_{k-1} and t_k) */
        rti_preparation(rti, pendulum_ode, NULL, NULL, M_sub);

        /* 2. Feedback (as soon as measurement arrives) */
        double u0[1];
        rti_feedback(rti, x_plant, u0);

        /* 3. Apply control to plant (simple Euler simulation) */
        double xdot[2];
        pendulum_ode(0.0, x_plant, u0, NULL, xdot, NULL);
        x_plant[0] += Ts * xdot[0];
        x_plant[1] += Ts * xdot[1];

        /* 4. Shift trajectory for next step */
        rti_shift_trajectory(rti);

        /* Report every 20 steps */
        if (step % 20 == 0) {
            double gap = rti_compute_shooting_gap(&rti->traj, pendulum_ode, NULL, M_sub, NULL);
            printf("%8d %12.4f %12.4f %12.4f %12.6f\n",
                   step, x_plant[0], x_plant[1], u0[0], gap);
        }
    }

    printf("\nFinal state: theta=%.4f (target: 0=up, PI=down), omega=%.4f\n",
           x_plant[0], x_plant[1]);
    printf("The pendulum should have swung up toward the upright position.\n");

    /* Cleanup */
    free(x_init); free(u_init);
    rti_solver_free(rti);
    return 0;
}