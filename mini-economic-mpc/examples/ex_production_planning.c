#include "empc_core.h"
#include "empc_dynamics.h"
#include "empc_stage_cost.h"
#include "empc_performance.h"
#include <stdio.h>
#include <stdlib.h>
int main(void) {
 printf("=== Economic MPC: Production Planning ===\n");
 EMPCLTISystem sys; double A[4]={1,0,0,1}, B[4]={0.5,0,0.3,0};
 empc_lti_init(&sys, 2, 2, A, B);
 EMPCProblem prob; empc_problem_init(&prob);
 empc_problem_set_dims(&prob, 2, 2, 1, 12);
 prob.dynamics = empc_lti_dynamics; prob.dynamics_params = &sys;
 EMPCProductionCostParams pcp;
 empc_production_cost_init(&pcp, 100.0, 30.0, 2.0, 50.0, 10.0);
 prob.stage_cost = empc_production_economic_cost; prob.stage_cost_params = &pcp;
 prob.u_min[0]=0; prob.u_max[0]=20; prob.u_min[1]=0; prob.u_max[1]=5;
 prob.dt = 1.0;
 EMPCState x0; x0.dim=2; x0.data[0]=5; x0.data[1]=2;
 EMPCSteadyState ss; memset(&ss,0,sizeof(ss));
 ss.x.dim=2; ss.x.data[0]=10; ss.x.data[1]=0;
 ss.u.dim=2; ss.u.data[0]=0; ss.u.data[1]=0;
 EMPCSolverState sv; empc_solver_init(&sv, &prob, EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg));
 cfg.max_sim_steps=24; cfg.verbose=1;
 EMPCTrajectory tr; empc_trajectory_init(&tr, 24);
 empc_run_closed_loop(&prob, &sv, &x0, &cfg, &tr);
 printf("\nProduction planning EMPC complete.\n");
 EMPCPerformanceReport rpt = empc_performance_analyze(&prob, &x0, &ss, 24);
 empc_performance_report_print(&rpt);
 empc_solver_free(&sv); empc_trajectory_free(&tr);
 return 0;
}
