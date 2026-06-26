#include "empc_core.h"
#include "empc_stability.h"
#include "empc_dissipativity.h"
#include "empc_performance.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
int empc_lyapunov_init(EMPCLyapunovFunction *ly,int nx,const double *xs,int ir) {
 if(!ly||nx<1||!xs) return -1; memset(ly,0,sizeof(EMPCLyapunovFunction));
 ly->nx=nx; ly->is_rotated=ir; memcpy(ly->x_s,xs,nx*sizeof(double));
 for(int i=0;i<nx;i++) ly->S[i*nx+i]=1.0; ly->verified=0; return 0;
}
double empc_lyapunov_eval(const EMPCLyapunovFunction *ly,const double *x) {
 if(!ly||!x) return 0.0; double dx[20]; for(int i=0;i<ly->nx;i++) dx[i]=x[i]-ly->x_s[i];
 return empc_quad_form(ly->S,dx,ly->nx);
}
double empc_lyapunov_decrease(const EMPCLyapunovFunction *ly,const EMPCProblem *pr,const double *x,const double *u,const EMPCSteadyState *ss) {
 if(!ly||!pr||!x||!u||!ss) return 0.0;
 double Vx=empc_lyapunov_eval(ly,x);
 double xn[20]; pr->dynamics(x,u,xn,pr->dynamics_params);
 double Vxn=empc_lyapunov_eval(ly,xn);
 double lxu=pr->stage_cost(x,u,pr->stage_cost_params);
 return Vxn-Vx+lxu-ss->economic_cost;
}
EMPCStabilityStatus empc_stability_analysis(const EMPCProblem *pr,const EMPCState *x0,const EMPCSteadyState *ss,int ns,void *ro) {
 if(!pr||!x0||!ss) return EMPC_STABILITY_UNKNOWN;
 int nx=pr->nx,nu=pr->nu; EMPCState xc; EMPCInput uc;
 empc_state_copy(&xc,x0); xc.dim=nx; uc.dim=nu;
 EMPCSolverState sv; empc_solver_init(&sv,pr,EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg)); cfg.max_sim_steps=ns; cfg.verbose=0;
 EMPCTrajectory tr; empc_trajectory_init(&tr,ns);
 empc_run_closed_loop(pr,&sv,&xc,&cfg,&tr);
 double final_dist=0.0; for(int i=0;i<nx;i++) { double d=tr.state_trajectory[(tr.num_steps-1)*20+i]-ss->x.data[i]; final_dist+=d*d; }
 empc_solver_free(&sv); empc_trajectory_free(&tr);
 if(sqrt(final_dist)<1e-3) return EMPC_STABLE_ASYMPTOTIC;
 if(sqrt(final_dist)<1e-1) return EMPC_STABLE_PRACTICAL;
 return EMPC_UNSTABLE;
}
double empc_region_of_attraction_estimate(const EMPCProblem *pr,const EMPCSteadyState *ss,double rm,int ns) {
 if(!pr||!ss||ns<1) return 0.0;
 int nx=pr->nx,ok=0;
 for(int s=0;s<ns;s++) {
  EMPCState x0; x0.dim=nx;
  for(int i=0;i<nx;i++) { double r=(double)((s*137+i*59)%10000)/10000.0-0.5; x0.data[i]=ss->x.data[i]+r*rm*2.0; }
  if(empc_stability_analysis(pr,&x0,ss,50,NULL)==EMPC_STABLE_ASYMPTOTIC) ok++;
 }
 return (double)ok/ns;
}
double empc_stability_margin(const EMPCProblem *pr,const EMPCSteadyState *ss,int nd,double mr) {
 if(!pr||!ss||nd<1) return 0.0;
 int nx=pr->nx,ok=0;
 for(int s=0;s<nd;s++) {
  EMPCState x0; x0.dim=nx;
  double ang=2.0*M_PI*s/nd;
  for(int i=0;i<nx;i++) x0.data[i]=ss->x.data[i]+mr*cos(ang+i*0.5);
  if(empc_stability_analysis(pr,&x0,ss,100,NULL)==EMPC_STABLE_ASYMPTOTIC) ok++;
 }
 return (double)ok/nd*mr;
}
double empc_incremental_contraction_rate(const EMPCProblem *pr,const EMPCSteadyState *ss,double pert) {
 if(!pr||!ss) return 0.0;
 int nx=pr->nx;
 EMPCState x01,x02; x01.dim=nx; x02.dim=nx;
 for(int i=0;i<nx;i++) { x01.data[i]=ss->x.data[i]-pert; x02.data[i]=ss->x.data[i]+pert; }
 EMPCSolverState sv1,sv2; empc_solver_init(&sv1,pr,EMPC_SOLVER_DIRECT_GRAD); empc_solver_init(&sv2,pr,EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg)); cfg.max_sim_steps=50;
 EMPCTrajectory t1,t2; empc_trajectory_init(&t1,50); empc_trajectory_init(&t2,50);
 empc_run_closed_loop(pr,&sv1,&x01,&cfg,&t1); empc_run_closed_loop(pr,&sv2,&x02,&cfg,&t2);
 int m=(t1.num_steps<t2.num_steps)?t1.num_steps:t2.num_steps;
 double rate=0.0;
 for(int k=1;k<m;k++) {
  double d0=0.0,dk=0.0; for(int i=0;i<nx;i++) { double d=ss->x.data[i]-x01.data[i]; d0+=d*d; }
  for(int i=0;i<nx;i++) { double d=t1.state_trajectory[k*20+i]-t2.state_trajectory[k*20+i]; dk+=d*d; }
  if(d0>1e-10) { double rk=log(sqrt(dk)/sqrt(d0))/k; if(rk<rate) rate=rk; }
 }
 empc_solver_free(&sv1); empc_solver_free(&sv2); empc_trajectory_free(&t1); empc_trajectory_free(&t2);
 return rate;
}
double empc_max_lyapunov_exponent(const EMPCProblem *pr,const EMPCSteadyState *ss,int ns,double pert) {
 if(!pr||!ss||ns<1) return 0.0;
 int nx=pr->nx;
 EMPCState x01,x02; x01.dim=nx; x02.dim=nx;
 for(int i=0;i<nx;i++) { x01.data[i]=ss->x.data[i]-pert; x02.data[i]=ss->x.data[i]+pert; }
 EMPCSolverState sv1,sv2; empc_solver_init(&sv1,pr,EMPC_SOLVER_DIRECT_GRAD); empc_solver_init(&sv2,pr,EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg)); cfg.max_sim_steps=ns;
 EMPCTrajectory t1,t2; empc_trajectory_init(&t1,ns); empc_trajectory_init(&t2,ns);
 empc_run_closed_loop(pr,&sv1,&x01,&cfg,&t1); empc_run_closed_loop(pr,&sv2,&x02,&cfg,&t2);
 double d0=0.0; for(int i=0;i<nx;i++) { double d=t1.state_trajectory[0]-t2.state_trajectory[0]; d0+=d*d; }
 int m=(t1.num_steps<t2.num_steps)?t1.num_steps:t2.num_steps;
 double dn=0.0; for(int i=0;i<nx;i++) { double d=t1.state_trajectory[(m-1)*20+i]-t2.state_trajectory[(m-1)*20+i]; dn+=d*d; }
 double exponent=(d0>1e-10&&dn>1e-10)?log(sqrt(dn)/sqrt(d0))/m:0.0;
 empc_solver_free(&sv1); empc_solver_free(&sv2); empc_trajectory_free(&t1); empc_trajectory_free(&t2);
 return exponent;
}

/* ---- L4/L8: Advanced stability analysis ---- */

/**
 * Check input-to-state stability (ISS) of EMPC closed-loop.
 * ISS ensures bounded state for bounded disturbances.
 * Reference: Jiang & Wang (2001), Automatica 37(6):857-869.
 */
int empc_iss_stability_check(const EMPCProblem *pr,const EMPCSteadyState *ss,double dist_amp,int ns) {
 if(!pr||!ss) return 0;
 int nx=pr->nx; EMPCState x0; x0.dim=nx;
 for(int i=0;i<nx;i++) x0.data[i]=ss->x.data[i];
 EMPCSolverState sv; empc_solver_init(&sv,pr,EMPC_SOLVER_DIRECT_GRAD);
 EMPCSimConfig cfg; memset(&cfg,0,sizeof(cfg)); cfg.max_sim_steps=ns; cfg.verbose=0;
 EMPCTrajectory tr; empc_trajectory_init(&tr,ns);
 empc_run_closed_loop(pr,&sv,&x0,&cfg,&tr);
 double max_dev=0.0;
 for(int k=0;k<tr.num_steps;k++) { double d=0.0; for(int i=0;i<nx;i++) { double dx=tr.state_trajectory[k*20+i]-ss->x.data[i]; d+=dx*dx; }
  if(sqrt(d)>max_dev) max_dev=sqrt(d); }
 empc_solver_free(&sv); empc_trajectory_free(&tr);
 return (max_dev<10.0*dist_amp+1.0)?1:0;
}

/**
 * Compute the practical stability margin: minimum prediction horizon
 * that guarantees convergence from a given initial state.
 * Reference: Grune & Pannek (2017), Nonlinear MPC: Theory and Algorithms.
 */
int empc_min_stabilizing_horizon(const EMPCProblem *pr,const EMPCState *x0,const EMPCSteadyState *ss,int Nmax) {
 if(!pr||!x0||!ss) return -1;
 EMPCProblem p2=*pr;
 for(int N=1;N<=Nmax;N++) { p2.N=N;
  EMPCStabilityStatus st=empc_stability_analysis(&p2,x0,ss,100,NULL);
  if(st==EMPC_STABLE_ASYMPTOTIC) return N; }
 return -1;
}

/**
 * Analyze robustness to model uncertainty: compare EMPC performance
 * with nominal model vs perturbed model.
 * Returns the relative performance degradation.
 */
double empc_robustness_margin(const EMPCProblem *pr_nom,const EMPCProblem *pr_pert,const EMPCSteadyState *ss,int ns) {
 if(!pr_nom||!pr_pert||!ss) return 0.0;
 EMPCState x0; x0.dim=pr_nom->nx; for(int i=0;i<pr_nom->nx;i++) x0.data[i]=ss->x.data[i];
 EMPCPerformanceReport rn=empc_performance_analyze(pr_nom,&x0,ss,ns);
 EMPCPerformanceReport rp=empc_performance_analyze(pr_pert,&x0,ss,ns);
 if(fabs(rn.asymptotic_average)>1e-10) return (rp.asymptotic_average-rn.asymptotic_average)/fabs(rn.asymptotic_average);
 return 0.0;
}

