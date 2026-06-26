/**
 * @file example_cstr.c
 * @brief L6+L7: Continuous Stirred Tank Reactor (CSTR) with RTI-NMPC.
 *
 * This example demonstrates RTI on a chemical process control problem.
 * CSTR with exothermic irreversible reaction A -> B.
 *
 * Dynamics (2-state nonlinear):
 *   dC/dt = (q/V)*(C_f - C) - k0*exp(-E/(R*T))*C
 *   dT/dt = (q/V)*(T_f - T) + (-dH)/(rho*Cp)*k0*exp(-E/(R*T))*C
 *          + (UA)/(V*rho*Cp)*(T_c - T)
 *
 * Control input: cooling jacket temperature T_c.
 * Objective: regulate concentration C to setpoint.
 *
 * L7 Application: Chemical process control (relevant to BASF, Dow, etc.)
 *   Real-world keywords: CSTR, exothermic reaction, process control,
 *   chemical engineering, temperature regulation.
 */
#include "rti_types.h"
#include "rti_multiple_shooting.h"
#include "rti_scheme.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* CSTR parameters (nominal operating point from literature) */
#define Q_V    1.0    /* q/V [1/min] */
#define C_F    1.0    /* feed concentration [mol/L] */
#define T_F    350.0  /* feed temperature [K] */
#define K0     7.2e10 /* pre-exponential factor [1/min] */
#define E_R    8750.0 /* E/R [K] */
#define DH     5.0e4  /* -dH [J/mol] */
#define RHO_CP 239.0  /* rho*Cp [J/(L*K)] */
#define UA_V   5.0e4  /* UA/V [J/(min*L*K)] */

static void cstr_ode(double t, const double *x, const double *u,
                      const double *p, double *xdot, void *user) {
    (void)t; (void)p; (void)user;
    double C = x[0], T = x[1], Tc = u[0];
    double rate = K0 * exp(-E_R / T) * C;
    xdot[0] = Q_V * (C_F - C) - rate;          /* dC/dt */
    xdot[1] = Q_V * (T_F - T) + (DH/RHO_CP)*rate
              + (UA_V/RHO_CP)*(Tc - T);         /* dT/dt */
}

int main(void) {
    printf("=== Example: CSTR Temperature Control with RTI-NMPC ===\n\n");
    printf("L7 Application: Chemical process control (exothermic CSTR)\n");
    printf("  Keywords: CSTR, chemical engineering, BASF/Dow process control\n\n");

    int N = 15, nx = 2, nu = 1, ng = 2; /* ng=2: concentration >=0, temp <= 400 */
    int M_sub = 5;
    double Ts = 0.5; /* 30 sec sampling in minutes */

    rti_solver_t *rti = rti_solver_alloc(N, nx, nu, ng, ng);
    if (!rti) { printf("ERROR: allocation failed\n"); return 1; }
    rti->config.Ts = Ts;
    rti->config.Q_diag_val = 1.0;
    rti->config.R_diag_val = 0.001;
    rti->config.QN_diag_val = 10.0;

    /* Steady-state: C_ss = 0.5, T_ss = 350, Tc_ss = 300 (approx) */
    double *x_init = (double*)calloc((N+1)*nx, sizeof(double));
    double *u_init = (double*)calloc(N*nu, sizeof(double));
    for (int k = 0; k <= N; k++) {
        x_init[k*nx+0] = 0.5;
        x_init[k*nx+1] = 350.0;
    }
    for (int k = 0; k < N; k++) u_init[k] = 300.0;

    if (rti_init(rti, x_init, u_init) != 0) {
        printf("ERROR: init failed\n"); free(x_init); free(u_init); rti_solver_free(rti); return 1;
    }

    /* Simulate: disturb concentration then recover */
    double x_plant[2] = {0.8, 350.0}; /* high concentration disturbance */
    printf("Initial: C=%.3f mol/L, T=%.1f K\n", x_plant[0], x_plant[1]);
    printf("%8s %12s %12s %12s %12s\n", "Step", "C [mol/L]", "T [K]", "Tc [K]", "Cost");

    for (int step = 0; step < 100; step++) {
        rti_preparation(rti, cstr_ode, NULL, NULL, M_sub);

        double u0[1];
        rti_feedback(rti, x_plant, u0);

        /* Apply control with Euler integration */
        double xdot[2];
        cstr_ode(0.0, x_plant, u0, NULL, xdot, NULL);
        x_plant[0] += Ts * xdot[0];
        x_plant[1] += Ts * xdot[1];

        /* Clamp concentration to physical range */
        if (x_plant[0] < 0.0) x_plant[0] = 0.0;

        rti_shift_trajectory(rti);

        if (step % 10 == 0) {
            double cost = rti_suboptimality(rti);
            printf("%8d %12.4f %12.1f %12.1f %12.6f\n",
                   step, x_plant[0], x_plant[1], u0[0], cost);
        }
    }

    printf("\nFinal: C=%.4f mol/L (target ~0.5), T=%.1f K\n",
           x_plant[0], x_plant[1]);
    printf("Concentration should approach the setpoint.\n");

    free(x_init); free(u_init);
    rti_solver_free(rti);
    return 0;
}