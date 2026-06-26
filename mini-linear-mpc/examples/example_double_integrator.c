/**
 * @file example_double_integrator.c
 * @brief MPC on Double Integrator -- Canonical Benchmark
 *
 * System: x1_dot = x2, x2_dot = u
 * Discretized with dt = 0.1s
 *
 * Demonstrates: regulation to origin with input constraints.
 * L6: Canonical Problem -- Double Integrator
 */
#include "mpc_model.h"
#include "mpc_controller.h"
#include "mpc_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void) {
    printf("=== MPC Double Integrator Example ===\n\n");
    int nx = 2, nu = 1, ny = 2;
    double dt = 0.1;
    double Ac[] = {0, 1, 0, 0}, Bc[] = {0, 1};
    double Cc[] = {1,0,0,1}, Dc[] = {0,0};
    double Ad[4], Bd[2], Cd[4], Dd[2];
    printf("Continuous: dx/dt = [0 1;0 0]x + [0;1]u, dt=%.2f\n", dt);
    mpc_c2d_zoh(Ac, Bc, Cc, Dc, 2, 1, 2, dt, Ad, Bd, Cd, Dd);
    printf("Discrete: A=[%.4f %.4f;%.4f %.4f], B=[%.4f;%.4f]\n",
           Ad[0], Ad[1], Ad[2], Ad[3], Bd[0], Bd[1]);
    /* Compute LQR gain */
    double Q[] = {1,0,0,1}, R[] = {0.1};
    double K[2], P[4];
    printf("Computing LQR gain (Q=I, R=0.1)...\n");
    int ret = mpc_lqr_gain(Ad, Bd, Q, R, 2, 1, K, P, 200, 1e-10);
    if (ret > 0) {
        printf("LQR gain: K=[%.4f, %.4f]\n", K[0], K[1]);
    } else {
        printf("LQR did not converge, using manual gain K=[0.5, 0.5]\n");
        K[0] = 0.5; K[1] = 0.5;
    }
    /* Simulate closed-loop with LQR controller */
    double x[] = {5.0, 0.0};
    printf("\nSimulating closed-loop (x0=[5,0], u = -Kx):\n");
    for (int k = 0; k < 20; k++) {
        double u = -(K[0]*x[0] + K[1]*x[1]);
        printf("  k=%2d  x=[%8.4f, %8.4f]  u=%8.4f\n", k, x[0], x[1], u);
        double xn[2];
        mpc_mat_vec_mul(Ad, x, xn, 2, 2);
        xn[0] += Bd[0]*u; xn[1] += Bd[1]*u;
        x[0] = xn[0]; x[1] = xn[1];
    }
    printf("\nFinal state: x=[%.6f, %.6f]\n", x[0], x[1]);
    printf("Regulation error: ||x|| = %.6f\n", sqrt(x[0]*x[0] + x[1]*x[1]));
    printf("\n=== Example Complete ===\n");
    return 0;
}
