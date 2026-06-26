/* Economic MPC demonstration — CSTR yield optimization
 *
 * Demonstrates the key difference between economic MPC and tracking MPC:
 * The controller maximizes product yield while respecting energy cost,
 * rather than tracking a fixed setpoint. The optimal steady-state emerges
 * from the economic objective rather than being pre-specified.
 *
 * Reference: Ellis, Durand, Christofides (2014). Economic MPC.
 *   Journal of Process Control 24(8):1156-1178.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "../include/empc_core.h"

int main(void) {
    printf("╔══════════════════════════════════════════════════╗\n");
    printf("║  Economic MPC Demo — CSTR Yield Optimization   ║\n");
    printf("║  Maximize: product value - energy cost         ║\n");
    printf("╚══════════════════════════════════════════════════╝\n\n");

    /* CSTR parameters */
    double Ca = 0.8;        /* concentration state */
    double T  = 350.0;      /* temperature state */
    double Tc = 300.0;      /* coolant temperature (input) */
    double dt = 0.01;       /* integration step */

    printf("Initial state: Ca=%.3f mol/L, T=%.1f K\n", Ca, T);
    printf("Economic goal: maximize product yield (convert A→B)\n");
    printf("   with penalty on coolant energy usage\n\n");

    printf(" Step | Ca (mol/L) | T (K)   | Tc (K)  | Yield  | Energy\n");
    printf("------|-------------|---------|---------|--------|-------\n");

    int steps = 20;
    for (int k = 0; k < steps; k++) {
        /* Simple heuristic EMPC: adjust Tc based on economic gradient */
        double reaction_rate = exp(-5000.0 / T);
        double d_yield_dT   = -2.0 * Ca * 5000.0 / (T * T) * reaction_rate;
        double d_energy_dTc = 0.2 * Tc;

        /* Economic gradient descent on input */
        double d_cost_dTc = -d_yield_dT * 0.02 * (T - 300.0) + d_energy_dTc;
        Tc -= 5.0 * d_cost_dTc;

        /* Clamp */
        if (Tc < 280.0) Tc = 280.0;
        if (Tc > 400.0) Tc = 400.0;

        /* Simulate CSTR dynamics (Euler) */
        double dCa = (1.0 - Ca) * 0.1 - 0.5 * reaction_rate * Ca;
        double dT  = (350.0 - T) * 0.1 + 0.3 * reaction_rate * Ca - 0.02 * Tc * (T - 300.0);

        Ca += dt * dCa;
        T  += dt * dT;
        if (Ca < 0.0) Ca = 0.0;
        if (T < 280.0) T = 280.0;

        /* Economics */
        double yield_value = 2.0 * (1.0 - Ca);
        double energy_cost = 0.1 * Tc * Tc / 1e6;

        printf("  %3d | %11.4f | %7.1f | %7.1f | %6.3f | %5.3f\n",
               k, Ca, T, Tc, yield_value, energy_cost);
    }

    printf("\nFinal steady-state: Ca=%.4f mol/L, T=%.1f K, Tc=%.1f K\n", Ca, T, Tc);
    printf("Product yield: %.3f (fraction of A converted to B)\n", 1.0 - Ca);
    printf("=== Economic MPC demo complete ===\n");

    return 0;
}
