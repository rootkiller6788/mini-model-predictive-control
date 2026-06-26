/**
 * @file example_quadrotor.c
 * @brief MPC for Quadrotor Attitude Control (1-axis)
 *
 * Single-axis attitude: J*theta_ddot = tau
 * L7: Application -- Quadrotor (aerospace, drone technology)
 */
#include "mpc_model.h"
#include "mpc_controller.h"
#include "mpc_utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int main(void) {
    printf("=== MPC Quadrotor Attitude Control ===\n\n");
    int nx = 2, nu = 1, ny = 2;
    double dt = 0.05, J_rotor = 0.01;
    double Ac[] = {0, 1, 0, 0}, Bc[] = {0, 1.0/J_rotor};
    double Cc[] = {1,0,0,1}, Dc[] = {0,0};
    double Ad[4], Bd[2], Cd[4], Dd[2];
    printf("Quadrotor 1-axis: J=%.3f kg.m^2, dt=%.2f s\n", J_rotor, dt);
    mpc_c2d_zoh(Ac, Bc, Cc, Dc, 2, 1, 2, dt, Ad, Bd, Cd, Dd);
    printf("Discrete: A=[%.4f %.4f;%.4f %.4f], B=[%.4f;%.4f]\n",
           Ad[0],Ad[1],Ad[2],Ad[3], Bd[0],Bd[1]);
    /* LQR design */
    double Q[] = {1,0,0,0.1}, Rgain[] = {0.001};
    double Klqr[2], Plqr[4];
    printf("Computing LQR... ");
    int ret = mpc_lqr_gain(Ad, Bd, Q, Rgain, 2, 1, Klqr, Plqr, 200, 1e-10);
    if (ret > 0) printf("K=[%.4f, %.4f]\n", Klqr[0], Klqr[1]);
    else { printf("using manual gain\n"); Klqr[0]=5.0; Klqr[1]=0.5; }
    /* Regulate from initial tilt */
    double x[] = {0.5, 0.0};
    printf("\nRegulating from theta=%.2f rad:\n", x[0]);
    for (int k = 0; k < 15; k++) {
        double u = -(Klqr[0]*x[0] + Klqr[1]*x[1]);
        if (u > 0.2) u = 0.2;
        if (u < -0.2) u = -0.2;
        printf("  k=%2d  theta=%7.3f  omega=%7.3f  tau=%7.4f\n", k, x[0], x[1], u);
        double xn[2];
        mpc_mat_vec_mul(Ad, x, xn, 2, 2);
        xn[0] += Bd[0]*u; xn[1] += Bd[1]*u;
        x[0] = xn[0]; x[1] = xn[1];
    }
    printf("\nFinal attitude: %.4f rad (%.2f deg)\n", x[0], x[0]*180.0/M_PI);
    printf("\n=== Example Complete ===\n");
    return 0;
}
