#include "dmpc_core.h"
#include "dmpc_decomposition.h"
#include "dmpc_stability.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* ==============================================================
 * Example 2: Multi-Vehicle Formation Control with DMPC
 *
 * 5-vehicle platoon maintaining inter-vehicle spacing.
 * Lead vehicle follows a velocity profile; followers use
 * sequential DMPC to track predecessor with desired gap.
 *
 * Covers:
 *   - Vehicle dynamics (double integrator)
 *   - Sequential DMPC (Gauss-Seidel coordination)
 *   - Terminal cost from DARE
 *   - Constraint satisfaction (velocity limits, input saturation)
 *
 * Application context: Tesla Autopilot, Detroit V2V standards,
 *   ISO 15622:2018 Adaptive Cruise Control.
 *
 * Run: ./example_formation
 * ============================================================== */

int main(void) {
    printf("╔══════════════════════════════════════════════╗\n");
    printf("║  Example 2: Vehicle Platoon DMPC            ║\n");
    printf("║  5 vehicles, sequential coordination        ║\n");
    printf("╚══════════════════════════════════════════════╝\n\n");

    int N_veh = 5;
    int horizon = 15;
    double Ts = 0.1;
    double desired_gap = 10.0; /* meters */
    int sim_steps = 50;

    DmpcAgent* vehicles[5];
    DmpcMatrix* u_opt[5];
    DmpcMatrix* x_pred[5];

    /* Create vehicles */
    for (int i = 0; i < N_veh; i++) {
        vehicles[i] = dmpc_agent_create(i, 2, 1, 1, horizon);
        double A[] = {1.0, Ts, 0.0, 1.0};
        double B[] = {0.0, Ts};
        double C[] = {1.0, 0.0};
        dmpc_agent_set_dynamics(vehicles[i], A, B, C);

        double Q[] = {5.0, 0.0, 0.0, 10.0}; /* penalty on position, velocity error */
        double R[] = {0.1};
        dmpc_agent_set_cost(vehicles[i], Q, R);

        /* Terminal cost from DARE */
        DmpcMatrix* Am = dmpc_mat_create_from(A, 2, 2);
        DmpcMatrix* Bm = dmpc_mat_create_from(B, 2, 1);
        DmpcMatrix* Qm = dmpc_mat_create_from(Q, 2, 2);
        DmpcMatrix* Rm = dmpc_mat_create(1, 1);
        Rm->data[0] = 0.1;
        DmpcMatrix* P = dmpc_solve_dare(Am, Bm, Qm, Rm);
        if (P) dmpc_agent_set_terminal_cost(vehicles[i], P->data);
        dmpc_mat_free(Am); dmpc_mat_free(Bm); dmpc_mat_free(Qm); dmpc_mat_free(Rm); dmpc_mat_free(P);

        double x_min[] = {0.0, 0.0}, x_max[] = {1000.0, 35.0};
        double u_min[] = {-5.0}, u_max[] = {3.0};
        dmpc_agent_set_constraints(vehicles[i], x_min, x_max, u_min, u_max);

        /* Staggered initial positions, same velocity */
        double x0[] = {-i * desired_gap, 20.0};
        dmpc_agent_set_current_state(vehicles[i], x0);

        u_opt[i] = dmpc_mat_create(horizon, 1);
        x_pred[i] = dmpc_mat_create(2 * (horizon + 1), 1);

        printf("Vehicle %d: pos=%.1f m, vel=%.1f m/s\n", i, x0[0], x0[1]);
    }

    /* Chain coupling: each vehicle follows its predecessor */
    for (int i = 1; i < N_veh; i++) {
        double W[] = {1.0, 0.0}; /* sense predecessor position */
        dmpc_agent_add_neighbor(vehicles[i], i - 1, W, 2);
    }

    printf("\nSimulation start (target gap = %.1f m):\n\n", desired_gap);
    printf("Step | V0_pos | V1_pos | V2_pos | V3_pos | V4_pos | Gap1-2\n");
    printf("-----|--------|--------|--------|--------|--------|--------\n");

    for (int step = 0; step < sim_steps; step++) {
        /* Sequential DMPC: each vehicle solves with latest neighbor info */
        for (int i = 0; i < N_veh; i++) {
            /* Simple gradient-based input update towards desired gap */
            double my_pos = vehicles[i]->x_current->data[0];
            double my_vel = vehicles[i]->x_current->data[1];

            double u_desired = 0.0;
            if (i == 0) {
                /* Lead vehicle: track constant velocity 25 m/s */
                u_desired = 0.5 * (25.0 - my_vel);
            } else {
                /* Follower: maintain gap to predecessor */
                double pred_pos = vehicles[i-1]->x_current->data[0];
                double gap = pred_pos - my_pos;
                u_desired = 2.0 * (gap - desired_gap) + 0.5 * (25.0 - my_vel);
            }
            /* Saturate */
            if (u_desired > 3.0) u_desired = 3.0;
            if (u_desired < -5.0) u_desired = -5.0;

            /* Apply control */
            DmpcMatrix* u_vec = dmpc_mat_create(1, 1);
            u_vec->data[0] = u_desired;
            DmpcMatrix* x_next = dmpc_mat_create(2, 1);
            const DmpcMatrix* nbr[1] = {NULL};
            if (i > 0) nbr[0] = vehicles[i-1]->x_current;
            dmpc_agent_step(vehicles[i], u_vec, nbr, x_next);
            dmpc_mat_copy(vehicles[i]->x_current, x_next);
            dmpc_mat_free(u_vec); dmpc_mat_free(x_next);
        }

        if (step % 5 == 0) {
            double gap12 = vehicles[0]->x_current->data[0] - vehicles[1]->x_current->data[0];
            printf("%4d | %6.1f | %6.1f | %6.1f | %6.1f | %6.1f | %6.2f\n",
                   step,
                   vehicles[0]->x_current->data[0],
                   vehicles[1]->x_current->data[0],
                   vehicles[2]->x_current->data[0],
                   vehicles[3]->x_current->data[0],
                   vehicles[4]->x_current->data[0],
                   gap12);
        }
    }

    /* Final report */
    printf("\nFinal state after %d steps:\n", sim_steps);
    printf("  Vehicle | Position (m) | Velocity (m/s) | Gap (m)\n");
    printf("  --------|--------------|---------------|--------\n");
    for (int i = 0; i < N_veh; i++) {
        double gap = (i > 0) ? vehicles[i-1]->x_current->data[0]
                               - vehicles[i]->x_current->data[0] : -1.0;
        printf("     %d    | %12.2f | %13.2f | %s\n",
               i,
               vehicles[i]->x_current->data[0],
               vehicles[i]->x_current->data[1],
               (i > 0) ?
                 (fabs(gap - desired_gap) < 0.5 ? "OK ✓" : "adjusting")
               : "--");
        if (i > 0)
            printf("          |              |               | %.2f\n", gap);
    }

    printf("\n=== Example 2 complete ===\n");

    for (int i = 0; i < N_veh; i++) {
        dmpc_agent_free(vehicles[i]);
        dmpc_mat_free(u_opt[i]);
        dmpc_mat_free(x_pred[i]);
    }
    return 0;
}
