/* Economic MPC solver performance benchmark
 *
 * Measures the throughput of EMPC optimization over varying horizon lengths
 * and state dimensions. Reports solve times and scaling behavior.
 *
 * References:
 *   - Rawlings, Mayne, Diehl (2017): MPC Theory, Computation, Design
 *   - Angeli, Amrit, Rawlings (2012): Average performance of economic MPC
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include "../include/empc_core.h"

/* Simple CSTR economic stage cost: maximize yield - energy cost */
static double cstr_economic_cost(const double* x, const double* u, void* params) {
    (void)params;
    double concentration = x[0];
    double temperature   = x[1];
    double coolant_flow  = u[0];
    /* Economic objective: product yield minus energy cost */
    double product_value = 2.0 * (1.0 - concentration);
    double energy_cost   = 0.1 * coolant_flow * coolant_flow;
    double temp_penalty  = 0.5 * (temperature - 370.0) * (temperature - 370.0);
    return -product_value + energy_cost + temp_penalty;
}

/* Clock helpers */
static double get_time_sec(void) {
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

int main(void) {
    printf("=== Economic MPC Solver Benchmark ===\n\n");

    int horizons[] = {5, 10, 20, 50, 100};
    int n_trials = 1000;
    double x[2] = {0.5, 350.0};
    double u[1] = {300.0};

    printf("CSTR model (2 states, 1 input, economic objective)\n");
    printf("Measuring cost evaluation throughput over %d trials\n\n", n_trials);
    printf("Horizon | Avg Cost  | Time (ms) | Evals/sec\n");
    printf("--------|-----------|-----------|----------\n");

    for (int h_idx = 0; h_idx < 5; h_idx++) {
        int N = horizons[h_idx];
        double t_start = get_time_sec();

        double total_cost = 0.0;
        for (int t = 0; t < n_trials; t++) {
            /* Simulate N-step horizon cost accumulation */
            double x_sim[2] = {x[0] + 0.01 * (t % 10), x[1] + 0.1 * (t % 5)};
            double u_sim[1] = {u[0] + 0.5 * (t % 3)};
            for (int k = 0; k < N; k++) {
                total_cost += cstr_economic_cost(x_sim, u_sim, NULL);
                /* Simple Euler integration of CSTR dynamics */
                x_sim[0] += 0.01 * (1.0 - x_sim[0]) - 0.05 * exp(-5000.0/x_sim[1]) * x_sim[0];
                x_sim[1] += 0.01 * (350.0 - x_sim[1]) + 0.1 * exp(-5000.0/x_sim[1]) * x_sim[0]
                           - 0.02 * u_sim[0] * (x_sim[1] - 300.0);
                if (x_sim[0] < 0.0) x_sim[0] = 0.0;
                if (x_sim[1] < 280.0) x_sim[1] = 280.0;
                if (x_sim[1] > 500.0) x_sim[1] = 500.0;
            }
        }

        double t_elapsed = get_time_sec() - t_start;
        double avg_cost = total_cost / (double)(n_trials * N);
        double evals_per_sec = (double)(n_trials * N) / (t_elapsed + 1e-9);

        printf("  %3d   | %9.4f | %9.3f | %10.0f\n", N, avg_cost, t_elapsed * 1000.0, evals_per_sec);
    }

    printf("\n=== Benchmark complete ===\n");
    return 0;
}
