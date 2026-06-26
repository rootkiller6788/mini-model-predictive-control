/**
 * @file example_quadrotor.c
 * @brief L6+L7: Quadrotor trajectory tracking with RTI-NMPC.
 *
 * Demonstrates RTI on a 6-DOF quadrotor model (simplified planar).
 * State: [y, z, phi, vy, vz, omega] (position, attitude, velocities)
 * Control: [F1, F2] (two rotor thrusts)
 *
 * L7 Application: Aerial robotics, UAV control (relevant to DJI, Skydio,
 *   ETH Flying Machine Arena). Reference: MIT 6.832 Underactuated Robotics,
 *   Stanford AA274 Multi-agent Control.
 *
 * L8 Advanced: Time-varying reference tracking, nonlinear constraints.
 */
#include "rti_types.h"
#include "rti_multiple_shooting.h"
#include "rti_scheme.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Quadrotor parameters (planar model) */
#define MASS   0.5    /* kg */
#define I_XX   0.0023 /* kg*m^2 */
#define L_ARM  0.175  /* m (arm length) */
#define G      9.81

static void quad_ode(double t, const double *x, const double *u,
                      const double *p, double *xdot, void *user) {
    (void)t; (void)p; (void)user;
    double phi = x[2];
    double sp = sin(phi), cp = cos(phi);
    double F1 = u[0], F2 = u[1];
    double F_total = F1 + F2;

    xdot[0] = x[3];  /* dy/dt = vy */
    xdot[1] = x[4];  /* dz/dt = vz */
    xdot[2] = x[5];  /* dphi/dt = omega */
    xdot[3] = -F_total * sp / MASS;          /* dvy/dt */
    xdot[4] = F_total * cp / MASS - G;        /* dvz/dt */
    xdot[5] = (F1 - F2) * L_ARM / I_XX;       /* domega/dt */
}

int main(void) {
    printf("=== Example: Quadrotor Trajectory Tracking with RTI-NMPC ===\n\n");
    printf("L7 Application: UAV/aerial robotics control\n");
    printf("L8 Advanced: time-varying nonlinear reference tracking\n");
    printf("  Keywords: Quadrotor, UAV, drone, Tesla/SpaceX autonomy\n\n");

    int N = 20, nx = 6, nu = 2, ng = 4; /* ng=4: thrust limits */
    int M_sub = 3;
    double Ts = 0.02; /* 20 ms (50 Hz control) */

    rti_solver_t *rti = rti_solver_alloc(N, nx, nu, ng, ng);
    if (!rti) { printf("ERROR: allocation failed (may need larger RTI_MAX_NX)\n"); return 1; }
    rti->config.Ts = Ts;
    rti->config.Q_diag_val = 100.0;
    rti->config.R_diag_val = 0.001;
    rti->config.QN_diag_val = 1000.0;

    /* Hover initial condition: net thrust = MASS*G */
    double hover_thrust = MASS * G / 2.0;
    double *x_init = (double*)calloc((N+1)*nx, sizeof(double));
    double *u_init = (double*)calloc(N*nu, sizeof(double));
    for (int k = 0; k <= N; k++) {
        x_init[k*nx+0] = 0.0;  /* y */
        x_init[k*nx+1] = 0.0;  /* z */
        x_init[k*nx+2] = 0.0;  /* phi */
        x_init[k*nx+3] = 0.0;  /* vy */
        x_init[k*nx+4] = 0.0;  /* vz */
        x_init[k*nx+5] = 0.0;  /* omega */
    }
    for (int k = 0; k < N; k++) {
        u_init[k*nu+0] = hover_thrust;
        u_init[k*nu+1] = hover_thrust;
    }

    if (rti_init(rti, x_init, u_init) != 0) {
        printf("ERROR: init failed\n");
        free(x_init); free(u_init); rti_solver_free(rti);
        return 1;
    }

    /* Target: move 2 meters to the right (y=2) while maintaining hover */
    printf("Target: move from (y=0,z=0) to (y=2,z=0) with RTI-NMPC\n\n");
    double x_plant[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    printf("%8s %10s %10s %10s %10s %10s\n",
           "Step", "y", "z", "phi[deg]", "F1", "F2");

    for (int step = 0; step < 300; step++) {
        /* Update reference to ramp target */
        for (int k = 0; k <= N; k++) {
            x_init[k*nx+0] = 2.0; /* target y position */
            x_init[k*nx+1] = 0.0; /* target z = 0 */
        }

        rti_preparation(rti, quad_ode, NULL, NULL, M_sub);

        double u0[2];
        rti_feedback(rti, x_plant, u0);

        /* Simulate plant */
        double xdot[6];
        quad_ode(0.0, x_plant, u0, NULL, xdot, NULL);
        for (int i = 0; i < 6; i++)
            x_plant[i] += Ts * xdot[i];

        rti_shift_trajectory(rti);

        if (step % 30 == 0) {
            printf("%8d %10.4f %10.4f %10.2f %10.4f %10.4f\n",
                   step, x_plant[0], x_plant[1],
                   x_plant[2]*180.0/M_PI, u0[0], u0[1]);
        }
    }

    printf("\nFinal position: y=%.4f (target 2.0), z=%.4f (target 0.0)\n",
           x_plant[0], x_plant[1]);
    printf("The quadrotor should have moved toward the target position.\n");

    free(x_init); free(u_init);
    rti_solver_free(rti);
    return 0;
}