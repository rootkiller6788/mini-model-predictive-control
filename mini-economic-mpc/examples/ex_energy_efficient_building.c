#include "empc_core.h"
#include "empc_dynamics.h"
#include "empc_stage_cost.h"
#include <stdio.h>
#include <stdlib.h>
int main(void) {
 printf("=== Economic MPC: Energy-Efficient Building ===\n");
 EMPCBuildingParams bp; empc_building_thermal_init(&bp, 1, 5.0, 100.0, 25.0);
 EMPCProblem prob; empc_problem_init(&prob);
 empc_problem_set_dims(&prob, 1, 2, 1, 24);
 prob.dynamics = empc_building_thermal_dynamics; prob.dynamics_params = &bp;
 EMPCBuildingCostParams bcp;
 empc_building_cost_init(&bcp, 0.12, 10.0, 3.0, 3.0, 20.0, 26.0);
 prob.stage_cost = empc_building_economic_cost; prob.stage_cost_params = &bcp;
 prob.u_min[0]=0; prob.u_max[0]=5; prob.u_min[1]=0; prob.u_max[1]=5;
 prob.dt = 0.25;
 EMPCState x0; x0.dim=1; x0.data[0]=30.0;
 EMPCSteadyState ss; memset(&ss,0,sizeof(ss));
 ss.x.dim=1; ss.x.data[0]=23.0; ss.u.dim=2; ss.u.data[0]=1.0; ss.u.data[1]=1.0;
 EMPCSolverState sv; empc_solver_init(&sv, &prob, EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg));
 cfg.max_sim_steps=48; cfg.verbose=1;
 EMPCTrajectory tr; empc_trajectory_init(&tr, 48);
 empc_run_closed_loop(&prob, &sv, &x0, &cfg, &tr);
 printf("\nBuilding EMPC simulation complete.\n");
 printf("Steps: %d, Comfort maintained: %s\n", tr.num_steps,
        tr.conv_status==EMPC_CONV_STEADY_STATE?"YES":"NO");
 double avg = empc_asymptotic_average(&tr, 6);
 printf("Avg energy cost: %.4f\n", avg);
 empc_solver_free(&sv); empc_trajectory_free(&tr);
 return 0;
}
