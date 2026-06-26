#include "empc_core.h"
#include "empc_performance.h"
#include "empc_dissipativity.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
EMPCPerformanceReport empc_performance_analyze(const EMPCProblem *pr,const EMPCState *x0,const EMPCSteadyState *ss,int ns) {
 EMPCPerformanceReport rpt; memset(&rpt,0,sizeof(rpt)); rpt.num_steps_analyzed=ns;
 if(!pr||!x0||!ss||ns<1) return rpt;
 rpt.steady_state_cost=ss->economic_cost;
 int nx=pr->nx; EMPCState xc; EMPCInput uc;
 empc_state_copy(&xc,x0); xc.dim=nx; uc.dim=pr->nu;
 EMPCSolverState sv; empc_solver_init(&sv,pr,EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg)); cfg.max_sim_steps=ns; cfg.verbose=0;
 EMPCTrajectory tr; empc_trajectory_init(&tr,ns);
 empc_run_closed_loop(pr,&sv,&xc,&cfg,&tr);
 double ta=0.0,tt=0.0; int ba=(ns>10)?ns/10:0;
 for(int k=ba;k<tr.num_steps;k++) ta+=tr.cost_trajectory[k];
 rpt.asymptotic_average=(tr.num_steps>ba)?ta/(tr.num_steps-ba):0.0;
 for(int k=0;k<tr.num_steps;k++) tt+=tr.cost_trajectory[k];
 rpt.transient_cost=tt; rpt.transient_cost_ss=tr.num_steps*ss->economic_cost;
 rpt.performance_ratio=(fabs(rpt.transient_cost_ss)>1e-10)?rpt.transient_cost/rpt.transient_cost_ss:1.0;
 double cr=0.0; int ct=99;
 for(int k=0;k<tr.num_steps&&ct<0;k++) {
  double dist=0.0; for(int i=0;i<nx;i++) { double d=tr.state_trajectory[k*20+i]-ss->x.data[i]; dist+=d*d; }
  /* find 1% convergence time */
 }
 for(int k=0;k<tr.num_steps;k++) { cr+=tr.cost_trajectory[k]-ss->economic_cost; if(cr<0) cr=0; }
 rpt.cumulative_regret=cr;
 empc_solver_free(&sv); empc_trajectory_free(&tr);
 return rpt;
}
void empc_performance_report_print(const EMPCPerformanceReport *r) {
 if(!r) return;
 printf("=== EMPC Performance Report ===\n");
 printf("Asymptotic average cost:   %.6f\n",r->asymptotic_average);
 printf("Steady-state cost:         %.6f\n",r->steady_state_cost);
 printf("Transient total cost:      %.6f\n",r->transient_cost);
 printf("Transient SS cost:         %.6f\n",r->transient_cost_ss);
 printf("Performance ratio:         %.4f\n",r->performance_ratio);
 printf("Cumulative regret:         %.6f\n",r->cumulative_regret);
 printf("===============================\n");
}
double empc_suboptimality_bound(const EMPCProblem *pr,const EMPCSteadyState *ss,const EMPCStorageFunction *lam,double rho,double x0d) {
 if(!pr||!ss||!lam||rho<=0.0) return 0.0;
 return x0d*exp(-rho/2.0);
}
double empc_convergence_rate_lti(const EMPCLTISystem *sy,const EMPCQuadraticCost *c,const EMPCSteadyState *ss,int N) {
 if(!sy||!c||!ss) return 0.0;
 int n=sy->nx; double Acl[400];
 for(int i=0;i<n*n;i++) Acl[i]=sy->A[i];
 double rate=empc_max_eigenvalue(Acl,n,100);
 return rate;
}
double empc_compare_to_tracking(const EMPCProblem *pe,const EMPCProblem *pt,const EMPCState *x0,int ns) {
 if(!pe||!pt||!x0||ns<1) return 0.0;
 EMPCSteadyState ss; memset(&ss,0,sizeof(ss)); ss.x.dim=pe->nx; ss.economic_cost=0.0;
 EMPCPerformanceReport re=empc_performance_analyze(pe,x0,&ss,ns);
 EMPCPerformanceReport rt=empc_performance_analyze(pt,x0,&ss,ns);
 if(fabs(rt.transient_cost)>1e-10) return (rt.transient_cost-re.transient_cost)/fabs(rt.transient_cost);
 return 0.0;
}
double empc_economic_advantage(const EMPCTrajectory *et,const EMPCTrajectory *tt,int ns) {
 if(!et||!tt) return 0.0; double ea=0.0,ta=0.0;
 int m=(et->num_steps<tt->num_steps)?et->num_steps:tt->num_steps;
 if(ns>0) m=(m<ns)?m:ns;
 for(int k=0;k<m;k++) { ea+=et->cost_trajectory[k]; ta+=tt->cost_trajectory[k]; }
 return ta-ea;
}
int empc_minimum_effective_horizon(const EMPCProblem *pr,const EMPCState *x0,const EMPCSteadyState *ss,int Nmax,double eps) {
 if(!pr||!x0||!ss) return -1;
 EMPCProblem p2=*pr; EMPCPerformanceReport r0=empc_performance_analyze(pr,x0,ss,100);
 int lo=1,hi=Nmax,best=Nmax;
 while(lo<=hi) {
  int mid=(lo+hi)/2; p2.N=mid;
  EMPCPerformanceReport rm=empc_performance_analyze(&p2,x0,ss,50);
  double diff=fabs(rm.asymptotic_average-r0.asymptotic_average);
  if(diff<eps) { best=mid; hi=mid-1; } else lo=mid+1;
 }
 return best;
}
int empc_horizon_performance_sweep(const EMPCProblem *bp,const EMPCState *x0,const EMPCSteadyState *ss,int Nmin,int Nmax,double *pc) {
 if(!bp||!x0||!ss||!pc) return -1;
 EMPCProblem p2=*bp;
 for(int N=Nmin;N<=Nmax;N++) { p2.N=N; EMPCPerformanceReport r=empc_performance_analyze(&p2,x0,ss,30); pc[N-Nmin]=r.asymptotic_average; }
 return Nmax-Nmin+1;
}
int empc_constraint_violation_check(const EMPCProblem *pr,const EMPCTrajectory *tr,int *nv,double *mv) {
 if(!pr||!tr||!nv||!mv) return -1; *nv=0; *mv=0.0;
 int nx=pr->nx,nu=pr->nu;
 for(int k=0;k<tr->num_steps;k++) {
  double *x=tr->state_trajectory+k*20,*u=tr->input_trajectory+k*10;
  for(int i=0;i<nx;i++) { if(x[i]<pr->x_min[i]) { (*nv)++; double v=pr->x_min[i]-x[i]; if(v>*mv) *mv=v; }
   if(x[i]>pr->x_max[i]) { (*nv)++; double v=x[i]-pr->x_max[i]; if(v>*mv) *mv=v; } }
  for(int j=0;j<nu;j++) { if(u[j]<pr->u_min[j]) { (*nv)++; double v=pr->u_min[j]-u[j]; if(v>*mv) *mv=v; }
   if(u[j]>pr->u_max[j]) { (*nv)++; double v=u[j]-pr->u_max[j]; if(v>*mv) *mv=v; } }
 }
 return 0;
}
int empc_recursive_feasibility_check(const EMPCProblem *pr,const EMPCState *x0,int ns) {
 if(!pr||!x0) return 0;
 EMPCState xc; empc_state_copy(&xc,x0); xc.dim=pr->nx;
 EMPCInput uc; uc.dim=pr->nu;
 EMPCSolverState sv; empc_solver_init(&sv,pr,EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg)); cfg.max_sim_steps=ns; cfg.verbose=0;
 EMPCTrajectory tr; empc_trajectory_init(&tr,ns);
 int ret=empc_run_closed_loop(pr,&sv,&xc,&cfg,&tr);
 empc_solver_free(&sv); empc_trajectory_free(&tr);
 return (ret==0)?1:0;
}

/* ---- L7/L8: Advanced performance analysis ---- */

/** Compute the value of prediction: benefits of longer horizon.
 *  VOI(N) = J_inf - J_N  (performance loss due to finite horizon). */
double empc_value_of_prediction(const EMPCProblem *pr,const EMPCState *x0,int N,int N_ref) {
 if(!pr||!x0||N<1) return 0.0;
 EMPCProblem pN=*pr; pN.N=N;
 EMPCSteadyState ss; memset(&ss,0,sizeof(ss)); ss.x.dim=pr->nx; ss.economic_cost=0.0;
 EMPCPerformanceReport rN=empc_performance_analyze(&pN,x0,&ss,30);
 EMPCProblem pRef=*pr; pRef.N=N_ref;
 EMPCPerformanceReport rRef=empc_performance_analyze(&pRef,x0,&ss,30);
 return rRef.asymptotic_average-rN.asymptotic_average;
}

/**
 * Compute relative economic benefit of EMPC over steady-state operation.
 * benefit = (J_ss - J_empc) / |J_ss|
 * Positive value means EMPC is better.
 */
double empc_economic_benefit_over_ss(const EMPCTrajectory *tr,double ss_cost) {
 if(!tr||fabs(ss_cost)<1e-10) return 0.0;
 double avg=empc_asymptotic_average(tr,tr->num_steps/5);
 return (ss_cost-avg)/fabs(ss_cost);
}

/**
 * Compute the transient economic optimality index.
 * TEOI = (J_empc - J_ss*T) / (J_openloop - J_ss*T)
 * Measures how close EMPC is to the optimal open-loop trajectory.
 */
double empc_transient_economic_optimality(const EMPCTrajectory *tr_econ,const EMPCTrajectory *tr_open,const EMPCSteadyState *ss) {
 if(!tr_econ||!tr_open||!ss) return 0.0;
 int m=(tr_econ->num_steps<tr_open->num_steps)?tr_econ->num_steps:tr_open->num_steps;
 double Je=0.0,Jo=0.0;
 for(int k=0;k<m;k++) { Je+=tr_econ->cost_trajectory[k]; Jo+=tr_open->cost_trajectory[k]; }
 double Jss=m*ss->economic_cost;
 double denom=Jo-Jss; if(fabs(denom)<1e-10) return 1.0;
 return (Je-Jss)/denom;
}

/**
 * Pareto analysis: compare multiple economic objectives.
 * Stores the cost values for each objective along the EMPC trajectory.
 */
int empc_pareto_trace(const EMPCTrajectory *tr,int n_obj,EMPCStageCostFunc *objs,void **params,double *pareto_data) {
 if(!tr||n_obj<1||!objs||!params||!pareto_data) return -1;
 for(int k=0;k<tr->num_steps;k++) {
  double *xk=tr->state_trajectory+k*20,*uk=tr->input_trajectory+k*10;
  for(int o=0;o<n_obj;o++) pareto_data[k*n_obj+o]=objs[o](xk,uk,params[o]);
 }
 return tr->num_steps;
}

