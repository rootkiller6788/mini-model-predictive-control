#include "empc_core.h"
#include "empc_dynamics.h"
#include "empc_stage_cost.h"
#include <stdio.h>
#include <stdlib.h>
int main(void) {
 printf("=== Economic MPC: Batch Reactor Example ===\n");
 EMPCCSTRParams cstr; empc_cstr_init(&cstr, 1.0, 300.0, 8750.0, 7.0, 1.5, 350.0);
 EMPCProblem prob; empc_problem_init(&prob);
 empc_problem_set_dims(&prob, 2, 1, 1, 10);
 prob.dynamics = empc_cstr_dynamics; prob.dynamics_params = &prob;
 prob.dynamics_params = &cstr;
 EMPCCSTRCostParams ccp; empc_cstr_cost_init(&ccp, 1.0, 0.1, 5.0, 20.0, 0.05);
 prob.stage_cost = empc_cstr_economic_cost; prob.stage_cost_params = &ccp;
 prob.u_min[0]=330.0; prob.u_max[0]=390.0;
 prob.dt = 0.05;
 EMPCState x0; x0.dim=2; x0.data[0]=0.8; x0.data[1]=360.0;
 EMPCSteadyState ss; memset(&ss,0,sizeof(ss));
 ss.x.dim=2; ss.x.data[0]=0.5; ss.x.data[1]=370.0;
 ss.u.dim=1; ss.u.data[0]=350.0; ss.economic_cost=0.0;
 EMPCSolverState sv; empc_solver_init(&sv, &prob, EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg));
 cfg.max_sim_steps=30; cfg.verbose=1;
 EMPCTrajectory tr; empc_trajectory_init(&tr, 30);
 empc_run_closed_loop(&prob, &sv, &x0, &cfg, &tr);
 printf("\nCSTR EMPC simulation complete.\n");
 printf("Steps: %d, Final cost: %.4f\n", tr.num_steps, tr.final_steady_state_cost);
 double avg = empc_asymptotic_average(&tr, 5);
 printf("Asymptotic avg cost: %.4f\n", avg);
 empc_solver_free(&sv); empc_trajectory_free(&tr);
 return 0;
}
