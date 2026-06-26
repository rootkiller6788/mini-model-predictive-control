/**
 * Example 3: Building Energy Management under Weather Uncertainty
 *
 * A smart building controller manages HVAC power to maintain
 * comfortable temperature while minimizing energy cost, subject
 * to uncertain outdoor temperature and solar radiation.
 *
 * This is a real-world stochastic MPC application (L7).
 *
 * Reference: Oldewurtel et al., "Use of weather forecasts
 *   for energy efficient building climate control"
 *   Energy and Buildings, 2012
 *
 * Course: ETH 227-0216 System Identification, Oxford B4 Predictive Ctrl
 */
#include "stochastic_mpc.h"
#include "chance_constraints.h"
#include "cost_function.h"
#include "risk_measures.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

int main(void)
{
    printf("=== Stochastic MPC: Building Energy Management (Tesla Solar) ===\n\n");

    /* Building thermal dynamics (RC model, 1h sampling)
     * x = indoor temperature deviation from setpoint
     * u = HVAC power input
     * w = weather disturbance (outdoor temp + solar) */
    size_t nx = 1, nu = 1, N = 24;  /* 24-hour horizon */
    double A[] = {0.85};   /* Thermal time constant */
    double B[] = {0.10};   /* HVAC effectiveness */
    double Sigma_w[] = {2.25};  /* Weather uncertainty variance */

    smpc_problem_t prob;
    if (smpc_init(&prob, A, B, Sigma_w, nx, nu, N) != 0) {
        printf("Init failed\n"); return 1;
    }

    /* Cost: energy cost + comfort penalty
     * Q = comfort (deviation from setpoint penalty)
     * R = energy cost */
    double Q[] = {5.0};   /* Comfort: heavy penalty for deviation */
    double R[] = {1.0};   /* Energy: proportional to power */
    smpc_set_cost(&prob, Q, R, NULL);

    /* Constraints:
     * Temperature: 20-26C (setpoint at 23C means +/- 3C)
     * Power: 0-15 kW */
    double x_min[] = {-3.0};
    double x_max[] = {3.0};
    double u_min[] = {0.0};
    double u_max[] = {15.0};
    smpc_set_chance_constraints(&prob, x_min, x_max, u_min, u_max, 0.10);

    prob.tightening = TIGHTENING_GAUSSIAN;

    /* Morning: building needs heating (1C below setpoint) */
    double x0[] = {-1.0};

    smpc_solution_t sol;
    if (smpc_solve(&prob, x0, &sol, NULL) != 0) {
        printf("Solve failed\n"); smpc_problem_free(&prob); return 1;
    }

    smpc_solution_print(&sol);

    printf("\n24-hour HVAC schedule (hourly, kW):\n");
    double total_energy = 0.0;
    for (size_t k = 0; k < N; k++) {
        printf("  Hour %2zu: power=%6.2f kW\n", k, sol.u_opt[k]);
        total_energy += sol.u_opt[k];
    }
    printf("Total daily energy: %.2f kWh\n", total_energy);

    printf("\nIndoor temperature (hourly, deg C deviation):\n");
    for (size_t k = 0; k <= N; k++)
        printf("  Hour %2zu: temp=%+5.2f C  sigma=%.2f\n",
               k, sol.x_pred[k], sqrt(fmax(0, sol.x_cov_diag[k])));

    /* Risk analysis: what's the CVaR of energy cost? */
    double cost_samples[1];
    cost_samples[0] = sol.J_opt;
    double cvar_cost = risk_compute_cvar(cost_samples, 1, 0.90);
    printf("\nRisk analysis: CVaR(0.90) of daily cost = %.2f\n", cvar_cost);

    /* Price of uncertainty for this system */
    size_t n2 = nx * nx;
    double *Sigma_traj = (double *)calloc((N+1)*n2, sizeof(double));
    if (prob.system.x0_cov) memcpy(Sigma_traj, prob.system.x0_cov, n2*sizeof(double));
    smpc_propagate_covariance(prob.system.A, prob.system.w.covariance,
                              Sigma_traj, nx, N);
    double pou = cost_price_of_uncertainty(&prob.cost, Sigma_traj);
    printf("Price of uncertainty: %.4f\n", pou);
    free(Sigma_traj);

    int rf = smpc_check_recursive_feasibility(&prob, &sol);
    printf("Recursively feasible: %s\n", rf ? "YES" : "NO");

    smpc_solution_free(&sol);
    smpc_problem_free(&prob);
    printf("\nExample 3 complete.\n");
    return 0;
}
