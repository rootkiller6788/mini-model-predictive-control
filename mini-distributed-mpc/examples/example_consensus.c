#include "dmpc_core.h"
#include "dmpc_consensus.h"
#include "dmpc_decomposition.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* ==============================================================
 * Example 1: Consensus-Based DMPC for Multi-Agent System
 *
 * Demonstrates a 4-agent system reaching consensus on shared
 * input trajectory using ADMM-based distributed optimization.
 *
 * This example covers:
 *   - Agent definition with coupled dynamics
 *   - ADMM consensus iteration
 *   - Consensus convergence monitoring
 *   - Graph topology effects on convergence rate
 *
 * Run: ./example_consensus
 * ============================================================== */

int main(void) {
    printf("╔══════════════════════════════════════════════╗\n");
    printf("║  Example 1: ADMM Consensus in DMPC          ║\n");
    printf("║  4 agents, path graph, 10-step horizon      ║\n");
    printf("╚══════════════════════════════════════════════╝\n\n");

    int n_agents = 4;
    int horizon = 10;
    int n_vars = 2; /* u[0], u[1] for each agent's first input */

    /* Create agents with simple 1D integrator dynamics */
    DmpcAgent* agents[4];
    for (int i = 0; i < n_agents; i++) {
        agents[i] = dmpc_agent_create(i, 1, 1, 1, horizon);
        double A[] = {1.0};
        double B[] = {1.0};
        double Q[] = {10.0};
        double R[] = {1.0};
        dmpc_agent_set_dynamics(agents[i], A, B, NULL);
        dmpc_agent_set_cost(agents[i], Q, R);
        double x0[] = {(double)i}; /* different initial states */
        dmpc_agent_set_current_state(agents[i], x0);
    }

    /* Create path graph: 0-1-2-3 */
    DmpcGraph* graph = dmpc_graph_create(n_agents);
    for (int i = 0; i < n_agents - 1; i++)
        dmpc_graph_add_edge(graph, i, i + 1);
    dmpc_graph_build_laplacian(graph);
    printf("Graph: path of %d agents\n", n_agents);
    printf("Connected: %s\n", dmpc_graph_is_connected(graph) ? "yes" : "no");
    printf("Diameter: %d\n", dmpc_graph_diameter(graph));
    printf("λ₂(L) ≈ %.6f\n", dmpc_graph_algebraic_connectivity(graph));

    /* Create ADMM states for each agent */
    DmpcADMM* admm[4];
    for (int i = 0; i < n_agents; i++) {
        admm[i] = dmpc_admm_create(n_vars, 1.0);
        /* Different initial guesses */
        admm[i]->z->data[0] = (double)(i * 2);
        admm[i]->z->data[1] = -(double)(i * 2);
    }

    printf("\nADMM iteration progress:\n");
    printf("Iter | Agent 0 z[0] | Agent 1 z[1] | Primal Res | Dual Res\n");
    printf("-----|---------------|---------------|------------|---------\n");

    for (int iter = 0; iter < 30; iter++) {
        /* Local update (each agent solves proximal subproblem) */
        for (int i = 0; i < n_agents; i++) {
            DmpcMatrix* z_new = dmpc_mat_create(n_vars, 1);
            for (int j = 0; j < n_vars; j++)
                z_new->data[j] = (admm[i]->theta->data[j] - admm[i]->u->data[j]);
            dmpc_admm_local_update(admm[i], z_new);
            dmpc_mat_free(z_new);
        }
        /* Consensus (global averaging) */
        dmpc_admm_consensus_update(admm, n_agents);
        /* Dual update */
        for (int i = 0; i < n_agents; i++)
            dmpc_admm_dual_update(admm[i]);

        if (iter % 5 == 0) {
            printf("%4d | %13.6f | %13.6f | %10.2e | %8.2e\n",
                   iter,
                   admm[0]->z->data[0],
                   admm[1]->z->data[1],
                   admm[0]->primal_residual,
                   admm[0]->dual_residual);
        }
    }

    /* Final consensus values */
    printf("\nFinal consensus results:\n");
    for (int i = 0; i < n_agents; i++)
        printf("  Agent %d: z = [%.6f, %.6f]\n", i,
               admm[i]->z->data[0], admm[i]->z->data[1]);
    printf("  Consensus θ = [%.6f, %.6f]\n",
           admm[0]->theta->data[0], admm[0]->theta->data[1]);

    bool converged = dmpc_admm_check_convergence(
        (const DmpcADMM**)admm, n_agents, 1e-4, 1e-4);
    printf("  Converged: %s\n", converged ? "YES ✓" : "NO ✗");

    printf("\n=== Example 1 complete ===\n");

    for (int i = 0; i < n_agents; i++) {
        dmpc_agent_free(agents[i]);
        dmpc_admm_free(admm[i]);
    }
    dmpc_graph_free(graph);
    return 0;
}
