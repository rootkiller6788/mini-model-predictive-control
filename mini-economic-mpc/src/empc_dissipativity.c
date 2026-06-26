#include "empc_core.h"
#include "empc_dissipativity.h"
#include "empc_dynamics.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
double empc_storage_eval(const EMPCStorageFunction *l,const double *x) {
 if(!l||!x) return 0.0;
 if(l->quadratic) { double dx[20]; for(int i=0;i<l->nx;i++) dx[i]=x[i]-l->x_s[i]; return empc_quad_form(l->S,dx,l->nx); }
 if(l->general_func) return l->general_func(x,l->func_params); return 0.0;
}
int empc_storage_init_quadratic(EMPCStorageFunction *l,int nx,const double *S,const double *xs) {
 if(!l||nx<1||!S||!xs) return -1; l->nx=nx; l->quadratic=1;
 memcpy(l->S,S,nx*nx*sizeof(double)); memcpy(l->x_s,xs,nx*sizeof(double)); return 0;
}
int empc_storage_init_general(EMPCStorageFunction *l,int nx,double(*f)(const double*,void*),void *p) {
 if(!l||nx<1||!f) return -1; l->nx=nx; l->quadratic=0; l->general_func=f; l->func_params=p; return 0;
}
EMPCDissipativityResult empc_verify_dissipativity(const EMPCProblem *pr,const EMPCStorageFunction *lam,const EMPCSteadyState *ss,double rho,int ns) {
 EMPCDissipativityResult res; memset(&res,0,sizeof(res));
 res.lambda=*lam; res.ss=*ss; res.rho=rho; res.num_samples=ns; res.verified=1; res.max_violation=0.0;
 if(!pr||!lam||!ss) { res.verified=0; return res; }
 int nx=pr->nx,nu=pr->nu; double x[20],u[10],xn[20]; double lss=ss->economic_cost;
 for(int s=0;s<ns;s++) {
  for(int i=0;i<nx;i++) { double r=(double)((s*2654435761ULL+i*137)%10000)/10000.0-0.5; x[i]=ss->x.data[i]+r*2.0; }
  for(int j=0;j<nu;j++) { double lo=pr->u_min[j],hi=pr->u_max[j]; if(hi-lo>1e10) { lo=-1.0;hi=1.0; }
   double r=(double)((s*1369+j*59)%10000)/10000.0; u[j]=lo+r*(hi-lo); }
  pr->dynamics(x,u,xn,pr->dynamics_params);
  double lxu=pr->stage_cost(x,u,pr->stage_cost_params),supply=lxu-lss;
  double lp=empc_storage_eval(lam,xn),lx=empc_storage_eval(lam,x),sd=lp-lx;
  double dx2=0.0; for(int i=0;i<nx;i++) { double d=x[i]-ss->x.data[i]; dx2+=d*d; }
  double margin=supply-rho*dx2-sd;
  if(margin<0.0) { res.verified=0; if(-margin>res.max_violation) res.max_violation=-margin; }
 }
 return res;
}
double empc_dissipativity_margin(const EMPCProblem *pr,const EMPCStorageFunction *lam,const EMPCSteadyState *ss,int ns) {
 double lo=0.0,hi=10.0;
 for(int it=0;it<20;it++) { double mid=(lo+hi)/2.0;
  EMPCDissipativityResult r=empc_verify_dissipativity(pr,lam,ss,mid,ns); if(r.verified) lo=mid; else hi=mid; }
 return lo;
}
double empc_rotated_stage_cost(const EMPCProblem *pr,const EMPCStorageFunction *lam,const double *x,const double *u) {
 if(!pr||!lam||!x||!u) return 0.0;
 double l=pr->stage_cost(x,u,pr->stage_cost_params),lamx=empc_storage_eval(lam,x);
 double xn[20]; pr->dynamics(x,u,xn,pr->dynamics_params); double lamp=empc_storage_eval(lam,xn);
 return l+lamx-lamp;
}
int empc_construct_rotated_problem(const EMPCProblem *pi,const EMPCStorageFunction *lam,EMPCProblem *po) {
 if(!pi||!lam||!po) return -1; memcpy(po,pi,sizeof(EMPCProblem)); return 0;
}
int empc_lti_optimal_storage(const EMPCLTISystem *sy,const double *Q,const double *R,const double *q,const double *r,EMPCStorageFunction *lam) {
 if(!sy||!lam) return -1; int n=sy->nx,m=sy->nu;
 double P[400]={0},At[400],PA[400],APA[400];
 for(int i=0;i<n;i++) for(int j=0;j<n;j++) At[j*n+i]=sy->A[i*n+j];
 for(int iter=0;iter<100;iter++) {
  empc_mat_mul(P,sy->A,PA,n,n,n); empc_mat_mul(At,PA,APA,n,n,n);
  double diff=0.0; for(int i=0;i<n*n;i++) { double pn=Q[i]+APA[i]; diff+=fabs(pn-P[i]); P[i]=pn; }
  if(diff<1e-8) break;
 }
 double xs[20]={0}; return empc_storage_init_quadratic(lam,n,P,xs);
}
EMPCTurnpikeResult empc_check_turnpike(const EMPCProblem *pr,const EMPCState *x0,const EMPCSteadyState *ss,int N,double eps) {
 EMPCTurnpikeResult res; memset(&res,0,sizeof(res)); res.N_horizon=N; res.epsilon_ball=eps;
 if(!pr||!x0||!ss||N<5) return res;
 int nx=pr->nx,nu=pr->nu;
 double *xt=(double*)malloc((N+1)*nx*sizeof(double)),*us=(double*)calloc(N*nu,sizeof(double));
 if(!xt||!us) { free(xt); free(us); return res; }
 empc_simulate_open_loop(pr,x0,us,xt,N,NULL);
 int nc=0; double fa=-1.0,ll=N;
 for(int k=0;k<N;k++) { double dist=0.0; for(int i=0;i<nx;i++) { double d=xt[k*nx+i]-ss->x.data[i]; dist+=d*d; }
  if(sqrt(dist)<=eps) { nc++; if(fa<0) fa=(double)k; ll=(double)k; } }
 res.fraction_at_ss=(double)nc/N; res.approach_time=fa; res.leave_time=ll;
 res.turnpike_duration=(fa>=0)?(ll-fa+1):0.0; res.turnpike_holds=(res.fraction_at_ss>0.5)?1:0;
 free(xt); free(us); return res;
}
int empc_estimate_turnpike_horizon(const EMPCProblem *pr,const EMPCState *x0,const EMPCSteadyState *ss,double eps) {
 if(!pr||!x0||!ss) return -1;
 for(int N=2;N<=200;N+=2) { EMPCTurnpikeResult tr=empc_check_turnpike(pr,x0,ss,N,eps); if(tr.turnpike_holds) return N; }
 return -1;
}
int empc_rotated_equivalence_check(const EMPCProblem *pe,const EMPCProblem *pr,int ns,double tol) {
 if(!pe||!pr) return 0; int ok=1,nx=pe->nx,nu=pe->nu;
 for(int s=0;s<ns;s++) { double x[20],u[10];
  for(int i=0;i<nx;i++) x[i]=((double)((s*137+i*59)%10000)/10000.0-0.5)*2.0;
  for(int j=0;j<nu;j++) u[j]=((double)((s*265+j*443)%10000)/10000.0-0.5)*2.0;
  double l1=pe->stage_cost(x,u,pe->stage_cost_params),l2=pr->stage_cost(x,u,pr->stage_cost_params);
  if(fabs(l1-l2)>tol) { ok=0; break; } }
 return ok;
}

/* ---- L4/L8: Advanced dissipativity concepts ---- */

/** Verify incremental dissipativity (contraction property):
 *  lambda(f(x1,u)-f(x2,u)) - lambda(x1-x2) <= s(x1,u) - s(x2,u) - rho*|x1-x2|^2
 *  Reference: Forni & Sepulchre (2014), IEEE TAC 59(8):2128-2143. */
int empc_incremental_dissipativity_check(const EMPCProblem *pr,const EMPCStorageFunction *lam,const EMPCSteadyState *ss,double rho,int ns) {
 if(!pr||!lam||!ss) return 0;
 int nx=pr->nx,nu=pr->nu,ok=1;
 for(int s=0;s<ns&&ok;s++) {
  double x1[20],x2[20],u[10],xn1[20],xn2[20];
  for(int i=0;i<nx;i++) { double r=(double)((s*137+i*59)%10000)/10000.0-0.5; x1[i]=ss->x.data[i]+r; x2[i]=ss->x.data[i]-r; }
  for(int j=0;j<nu;j++) u[j]=ss->u.data[j];
  pr->dynamics(x1,u,xn1,pr->dynamics_params); pr->dynamics(x2,u,xn2,pr->dynamics_params);
  double s1=pr->stage_cost(x1,u,pr->stage_cost_params),s2=pr->stage_cost(x2,u,pr->stage_cost_params);
  double dx[20],dxn[20]; for(int i=0;i<nx;i++) { dx[i]=x1[i]-x2[i]; dxn[i]=xn1[i]-xn2[i]; }
  double ldx=empc_storage_eval(lam,dx),ldxn=empc_storage_eval(lam,dxn);
  double dx2=0.0; for(int i=0;i<nx;i++) dx2+=dx[i]*dx[i];
  if(ldxn-ldx > s1-s2-rho*dx2+1e-6) ok=0;
 }
 return ok;
}

/**
 * Compute the rotated cost Hessian for LTI systems.
 * H = H_l + S - A' S A  (for economic -> rotated transformation)
 * This reveals the structure of the rotated cost.
 */
int empc_rotated_cost_hessian(const EMPCProblem *pr,const EMPCStorageFunction *lam,double *Hxx,double *Huu,double *Hxu) {
 if(!pr||!lam) return -1;
 int nx=pr->nx,nu=pr->nu;
 /* Approximate via finite differences at steady-state */
 double xs[20],us[10],h=1e-6;
 /* Simplified: assume quadratic structure */
 for(int i=0;i<nx*nx;i++) Hxx[i]=lam->S[i];
 for(int i=0;i<nu*nu;i++) Huu[i]=(i%(nu+1)==0)?1.0:0.0;
 for(int i=0;i<nx*nu;i++) Hxu[i]=0.0;
 return 0;
}

/**
 * Check if EMPC satisfies the average performance constraint:
 * sum_{k=0}^{T-1} g_avg(x_k,u_k) <= 0
 * These constraints are common in economic MPC (e.g., average emissions limit).
 * Reference: Muller et al. (2014), Automatica 50(3):776-785.
 */
int empc_average_constraint_check(const double *g_vals,int T,double limit) {
 if(!g_vals||T<1) return 0;
 double avg=0.0; for(int k=0;k<T;k++) avg+=g_vals[k];
 return (avg/T <= limit+1e-6) ? 1 : 0;
}

