#include "dmpc_core.h"
#include "dmpc_decomposition.h"
#include "dmpc_consensus.h"
#include "dmpc_optimizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* ==============================================================
 * Example 3: Coupled Tank System DMPC
 *
 * Four interconnected water tanks with shared pump capacity.
 * Demonstrates primal decomposition for resource allocation.
 *
 * Each tank i has dynamics:
 *   h_i(k+1) = h_i(k) + T_s/A_i * (q_in,i(k) - q_out,i(k) ± q_coupling)
 *
 * where q_coupling = ±k_ij * sqrt(|h_i - h_j|) * sign(h_i - h_j)
 *
 * Total pump capacity: sum_i q_in,i ≤ Q_total
 *
 * This is a classic benchmark for distributed MPC
 * (Negemborn & Maestre, 2014).
 *
 * Application: irrigation canal networks, municipal water
 * distribution (ISO 24510), flood control systems.
 *
 * Run: ./example_tanks
 * ============================================================== */

int main(void) {
    printf("╔══════════════════════════════════════════════╗\n");
    printf("║  Example 3: Coupled Tank Network DMPC       ║\n");
    printf("║  4 interconnected tanks, shared pump        ║\n");
    printf("╚══════════════════════════════════════════════╝\n\n");

    int N_tanks = 4;
    int horizon = 10;
    double Ts = 0.5; /* hours */
    double A_tank = 2.0; /* m² cross-section */
    double Q_total = 2.0; /* m³/h total pump capacity */
    double h_target = 1.5; /* m desired level */

    DmpcAgent* tanks[4];

    /* Create tanks */
    for (int i = 0; i < N_tanks; i++) {
        tanks[i] = dmpc_agent_create(i, 1, 1, 1, horizon);
        double A[] = {1.0}; /* h⁺ = h + Ts/A * q_in (simplified, no outflow) */
        double B[] = {Ts / A_tank};
        dmpc_agent_set_dynamics(tanks[i], A, B, NULL);

        double Q[] = {100.0}; /* heavy penalty on level deviation */
        double R[] = {0.1};   /* small penalty on pump usage */
        dmpc_agent_set_cost(tanks[i], Q, R);

        /* Terminal cost: simple quadratic */
        double P_data[] = {10.0};
        dmpc_agent_set_terminal_cost(tanks[i], P_data);

        double x_min[] = {0.0}, x_max[] = {3.0};
        double u_min[] = {0.0}, u_max[] = {1.0};
        dmpc_agent_set_constraints(tanks[i], x_min, x_max, u_min, u_max);

        /* Initial levels all below target */
        double x0[] = {0.5 + 0.2 * i};
        dmpc_agent_set_current_state(tanks[i], x0);
        printf("Tank %d: h=%.2f m\n", i, x0[0]);
    }

    /* Coupling: tanks 0-1, 1-2, 2-3, 3-0 (ring) */
    double k_coupling = 0.1; /* m³/h per m difference */
    for (int i = 0; i < N_tanks; i++) {
        int j = (i + 1) % N_tanks;
        double W[] = {k_coupling * Ts / A_tank}; /* flow from neighbor */
        dmpc_agent_add_neighbor(tanks[i], j, W, 1);
    }

    printf("\nTotal pump capacity: %.2f m³/h\n", Q_total);
    printf("Target level: %.2f m\n\n", h_target);

    /* Primal decomposition for shared pump allocation */
    DmpcPrimalDecomp* primal[4];
    DmpcMatrix* total_cap = dmpc_mat_create(1, 1);
    total_cap->data[0] = Q_total;
    for (int i = 0; i < N_tanks; i++) {
        primal[i] = dmpc_primal_decomp_create(1);
        dmpc_primal_decomp_allocate(primal[i], total_cap, N_tanks, i);
    }

    printf("Simulation (primal decomposition resource allocation):\n\n");
    printf("Step | Tank0 h | Tank1 h | Tank2 h | Tank3 h | Total Q\n");
    printf("-----|---------|---------|---------|---------|---------\n");

    int sim_steps = 30;
    for (int step = 0; step < sim_steps; step++) {
        /* Each tank computes local optimal input given allocation */
        DmpcMatrix* lambda_total = dmpc_mat_create(1, 1);
        double total_used = 0.0;

        for (int i = 0; i < N_tanks; i++) {
            double h = tanks[i]->x_current->data[0];
            /* Marginal value: λ_i = 2*Q*(h - h_target) (gradient of quadratic cost) */
            double lambda = 2.0 * 100.0 * (h - h_target);
            primal[i]->lambda_local->data[0] = lambda;
            lambda_total->data[0] += lambda;

            /* Use allocated flow, capped by need */
            double q_i = dmpc_min(primal[i]->t_alloc->data[0],
                                   0.5 * dmpc_max(h_target - h, 0.0));
            total_used += q_i;

            /* Apply input */
            DmpcMatrix* u = dmpc_mat_create(1, 1);
            u->data[0] = q_i;
            DmpcMatrix* x_next = dmpc_mat_create(1, 1);
            const DmpcMatrix* nbr_vals[1] = {NULL};
            if (step > 0) {
                int j = (i + 1) % N_tanks;
                nbr_vals[0] = tanks[j]->x_current;
            }
            dmpc_agent_step(tanks[i], u, nbr_vals, x_next);
            dmpc_mat_copy(tanks[i]->x_current, x_next);
            dmpc_mat_free(u); dmpc_mat_free(x_next);
        }

        /* Update allocations based on marginal costs */
        lambda_total->data[0] /= N_tanks;
        for (int i = 0; i < N_tanks; i++)
            dmpc_primal_decomp_update(primal[i],
                                       primal[i]->lambda_local,
                                       lambda_total, 0.05);

        if (step % 5 == 0) {
            printf("%4d | %7.3f | %7.3f | %7.3f | %7.3f | %7.3f\n",
                   step,
                   tanks[0]->x_current->data[0],
                   tanks[1]->x_current->data[0],
                   tanks[2]->x_current->data[0],
                   tanks[3]->x_current->data[0],
                   total_used);
        }
        dmpc_mat_free(lambda_total);
    }

    printf("\nFinal levels:\n");
    for (int i = 0; i < N_tanks; i++)
        printf("  Tank %d: h = %.3f m (target: %.2f m, error: %.3f m)\n",
               i, tanks[i]->x_current->data[0], h_target,
               fabs(tanks[i]->x_current->data[0] - h_target));

    /* Consensus error on allocations */
    double alloc_err = dmpc_primal_decomp_consensus_error(
        (const DmpcPrimalDecomp**)primal, N_tanks);
    printf("  Allocation consensus error: %.6f\n", alloc_err);

    printf("\n=== Example 3 complete ===\n");

    for (int i = 0; i < N_tanks; i++) {
        dmpc_agent_free(tanks[i]);
        dmpc_primal_decomp_free(primal[i]);
    }
    dmpc_mat_free(total_cap);
    return 0;
}
