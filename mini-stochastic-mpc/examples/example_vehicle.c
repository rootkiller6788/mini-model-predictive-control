/**
 * Example 2: Autonomous Vehicle Lane Keeping under Wind Disturbance
 *
 * A vehicle must maintain its lane position while subjected to
 * random crosswind gusts. This demonstrates stochastic MPC
 * for autonomous systems (L7: Application).
 *
 * State: x = [lateral position y; lateral velocity dy/dt]
 * Input: u = steering angle
 * Disturbance: w = crosswind force (Gaussian)
 *
 * Reference: Falcone et al., "Predictive Active Steering Control"
 *            IEEE Trans. Control Systems Technology, 2007
 *
 * Course: Stanford AA203, MIT 6.832 Underactuated Robotics
 */
#include "stochastic_mpc.h"
#include "risk_measures.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(void)
{
    printf("=== Stochastic MPC: Autonomous Vehicle Lane Keeping ===\n\n");

    /* Vehicle lateral dynamics (discretized at 0.1s)
     * A = [1, dt; 0, 1 - dt*C_f/m]
     * With m=1500kg, C_f=80000 N/rad, dt=0.1s */
    size_t nx = 2, nu = 1, N = 15;
    double A[] = {1.0, 0.1, 0.0, 0.467};
    double B[] = {0.0, 0.0533};
    double Sigma_w[] = {0.01, 0.0, 0.0, 0.25};  /* Wind variance */

    smpc_problem_t prob;
    if (smpc_init(&prob, A, B, Sigma_w, nx, nu, N) != 0) {
        printf("Init failed\n"); return 1;
    }

    /* Cost: penalize lane deviation and steering effort */
    double Q[] = {10.0, 0.0, 0.0, 1.0};
    double R[] = {0.1};
    smpc_set_cost(&prob, Q, R, NULL);

    /* Chance constraints: P(|y| <= 0.5m) >= 0.95, steering bounded */
    double x_min[] = {-0.5, -2.0};
    double x_max[] = {0.5, 2.0};
    double u_min[] = {-0.5};
    double u_max[] = {0.5};
    smpc_set_chance_constraints(&prob, x_min, x_max, u_min, u_max, 0.05);

    prob.tightening = TIGHTENING_GAUSSIAN;
    prob.risk_config.type = RISK_CVAR;
    prob.risk_config.alpha = 0.90;

    /* Initial state: offset 0.3m from center */
    double x0[] = {0.3, 0.0};

    smpc_solution_t sol;
    if (smpc_solve(&prob, x0, &sol, NULL) != 0) {
        printf("Solve failed\n"); smpc_problem_free(&prob); return 1;
    }

    smpc_solution_print(&sol);

    printf("\nLane keeping performance:\n");
    for (size_t k = 0; k <= N; k++) {
        printf("  k=%2zu: position=%.4f m  velocity=%.4f m/s  sigma=%.4f\n",
               k, sol.x_pred[k*nx], sol.x_pred[k*nx+1],
               sqrt(fmax(0, sol.x_cov_diag[k*nx])));
    }

    printf("\nSteering commands (rad):\n");
    for (size_t k = 0; k < N; k++)
        printf("  u[%zu] = %.4f\n", k, sol.u_opt[k]);

    /* Risk assessment: CVaR of final lateral position */
    double pos_samples[] = {sol.x_pred[N*nx]};
    double cvar = risk_compute_cvar(pos_samples, 1, 0.90);
    printf("\nCVaR(0.90) of final position: %.4f m\n", cvar);

    int rf = smpc_check_recursive_feasibility(&prob, &sol);
    printf("Recursively feasible: %s\n", rf ? "YES" : "NO");

    smpc_solution_free(&sol);
    smpc_problem_free(&prob);
    printf("\nExample 2 complete.\n");
    return 0;
}
