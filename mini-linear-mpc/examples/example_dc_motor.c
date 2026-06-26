/**
 * @file example_dc_motor.c
 * @brief MPC for DC Motor Speed Control
 *
 * DC motor parameters: J=0.01, b=0.1, K=0.01, R=1, L=0.5
 * State: [omega (rad/s), i (A)], Input: V (volts)
 * L7: Application -- DC Motor (industrial drives)
 */
#include "mpc_model.h"
#include "mpc_controller.h"
#include "mpc_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void) {
    printf("=== MPC DC Motor Speed Control ===\n\n");
    int nx = 2, nu = 1, ny = 2;
    double dt = 0.01;
    double J=0.01, b=0.1, K=0.01, R=1.0, L=0.5;
    double Ac[] = {-b/J, K/J, -K/L, -R/L};
    double Bc[] = {0, 1.0/L};
    double Cc[] = {1,0,0,1}, Dc[] = {0,0};
    double Ad[4], Bd[2], Cd[4], Dd[2];
    printf("DC Motor: J=%.3f, b=%.2f, K=%.3f, R=%.2f, L=%.2f, dt=%.3f\n",
           J, b, K, R, L, dt);
    mpc_c2d_zoh(Ac, Bc, Cc, Dc, 2, 1, 2, dt, Ad, Bd, Cd, Dd);
    printf("Discretized: A=[%.4f %.4f;%.4f %.4f]\n", Ad[0],Ad[1],Ad[2],Ad[3]);
    /* LQR design */
    double Q[] = {10,0,0,1}, Rgain[] = {0.01};
    double Klqr[2], Plqr[4];
    printf("Computing LQR gain...\n");
    int ret = mpc_lqr_gain(Ad, Bd, Q, Rgain, 2, 1, Klqr, Plqr, 200, 1e-10);
    if (ret > 0) {
        printf("LQR gain: K=[%.4f, %.4f]\n", Klqr[0], Klqr[1]);
    } else {
        printf("LQR not converged, using manual gain\n");
        Klqr[0] = 0.5; Klqr[1] = 0.1;
    }
    /* Simulate step response to 50 rad/s */
    double x[] = {0.0, 0.0};
    double target = 50.0;
    printf("\nStep response to omega_ref=%.0f rad/s:\n", target);
    for (int k = 0; k < 30; k++) {
        double u = -(Klqr[0]*(x[0]-target) + Klqr[1]*x[1]);
        if (u > 12) u = 12;
        if (u < 0) u = 0;
        printf("  k=%2d  omega=%7.2f  i=%6.3f  V=%6.2f\n", k, x[0], x[1], u);
        double xn[2];
        mpc_mat_vec_mul(Ad, x, xn, 2, 2);
        xn[0] += Bd[0]*u; xn[1] += Bd[1]*u;
        x[0] = xn[0]; x[1] = xn[1];
    }
    printf("\nFinal speed: %.2f rad/s (target: %.0f)\n", x[0], target);
    printf("Speed error: %.2f rad/s\n", fabs(x[0]-target));
    printf("\n=== Example Complete ===\n");
    return 0;
}
