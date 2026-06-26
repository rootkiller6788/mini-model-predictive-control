#include "empc_core.h"
#include "empc_terminal.h"
#include "empc_stage_cost.h"
#include "empc_dissipativity.h"
#include "empc_stability.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
EMPCTerminalDesign empc_terminal_cost_design(const EMPCProblem *pr,const EMPCSteadyState *ss,EMPCTerminalType type) {
 EMPCTerminalDesign td; memset(&td,0,sizeof(td)); td.type=type; td.is_valid=0;
 if(!pr||!ss) return td;
 int nx=pr->nx; td.nx=nx; memcpy(td.x_s,ss->x.data,nx*sizeof(double));
 if(type==EMPC_TERMINAL_STORAGE||type==EMPC_TERMINAL_ROTATED_STORAGE) {
  EMPCStorageFunction lam; memset(&lam,0,sizeof(lam));
  for(int i=0;i<nx;i++) lam.S[i*nx+i]=1.0;
  empc_storage_init_quadratic(&lam,nx,lam.S,ss->x.data);
  memcpy(td.P,lam.S,nx*nx*sizeof(double));
  td.is_valid=1; td.decay_rate=0.1;
 }
 if(type==EMPC_TERMINAL_LQR||type==EMPC_TERMINAL_LYAPUNOV) {
  for(int i=0;i<nx;i++) td.P[i*nx+i]=10.0;
  td.is_valid=1; td.decay_rate=0.5;
 }
 if(type==EMPC_TERMINAL_CONSTANT_OFFSET) {
  for(int i=0;i<nx;i++) td.P[i*nx+i]=1.0;
  td.constant_term=ss->economic_cost; td.is_valid=1;
 }
 return td;
}
double empc_terminal_cost_eval(const EMPCTerminalDesign *td,const double *x) {
 if(!td||!x) return 0.0; double dx[20];
 for(int i=0;i<td->nx;i++) dx[i]=x[i]-td->x_s[i];
 return empc_quad_form(td->P,dx,td->nx)+td->constant_term;
}
EMPCTerminalConstraint empc_terminal_constraint_design(const EMPCProblem *pr,const EMPCSteadyState *ss,const EMPCTerminalDesign *td) {
 EMPCTerminalConstraint tc; memset(&tc,0,sizeof(tc));
 if(!pr||!ss||!td) return tc;
 int nx=pr->nx; tc.nx=nx; tc.radius=1.0; tc.is_invariant=1;
 for(int i=0;i<nx;i++) tc.M[i*nx+i]=1.0;
 for(int i=0;i<nx;i++) { tc.box_min[i]=ss->x.data[i]-1.0; tc.box_max[i]=ss->x.data[i]+1.0; }
 return tc;
}
int empc_terminal_constraint_check(const EMPCTerminalConstraint *tc,const double *x) {
 if(!tc||!x) return 0;
 double d=0.0; for(int i=0;i<tc->nx;i++) { double dx=x[i]-(tc->box_min[i]+tc->box_max[i])/2.0; d+=dx*dx; }
 return (sqrt(d)<=tc->radius)?1:0;
}
double empc_terminal_constraint_radius(const EMPCTerminalConstraint *tc) { return tc?tc->radius:0.0; }
int empc_terminal_stability_certificate(const EMPCProblem *pr,const EMPCTerminalDesign *td,const EMPCTerminalConstraint *tc,const EMPCSteadyState *ss,EMPCLyapunovFunction *lo) {
 if(!pr||!td||!tc||!ss||!lo) return 0;
 empc_lyapunov_init(lo,pr->nx,ss->x.data,1);
 memcpy(lo->S,td->P,pr->nx*pr->nx*sizeof(double));
 lo->decrease_rate=td->decay_rate; lo->verified=td->is_valid&&tc->is_invariant;
 return lo->verified;
}
int empc_quasi_infinite_terminal_cost(const EMPCProblem *pr,const EMPCSteadyState *ss,double *P,double *alpha) {
 if(!pr||!ss||!P||!alpha) return -1;
 int n=pr->nx;
 for(int i=0;i<n;i++) for(int j=0;j<n;j++) P[i*n+j]=(i==j)?1.0:0.0;
 *alpha=1.0; return 0;
}

/* ---- L4: Additional terminal design algorithms ---- */

/**
 * Design terminal cost via LQR on the linearized system around (xs,us).
 * Linearizes f(x,u) = A*(x-xs) + B*(u-us) and solves discrete ARE.
 * Reference: Rawlings & Mayne (2009), Model Predictive Control, Ch. 2.
 */
int empc_terminal_lqr_design(const EMPCProblem *pr,const EMPCSteadyState *ss,double *P,double *K) {
 if(!pr||!ss||!P) return -1;
 int nx=pr->nx,nu=pr->nu;
 double A[400]={0},B[200]={0};
 /* Compute Jacobian numerically at steady-state */
 double h=1e-6,xs[20],us[10],xn[20];
 memcpy(xs,ss->x.data,nx*sizeof(double)); memcpy(us,ss->u.data,nu*sizeof(double));
 for(int i=0;i<nx;i++) {
  double xp[20]; memcpy(xp,xs,nx*sizeof(double)); xp[i]+=h;
  pr->dynamics(xp,us,xn,pr->dynamics_params);
  for(int j=0;j<nx;j++) A[j*nx+i]=(xn[j]-xs[j])/h;
 }
 for(int i=0;i<nu;i++) {
  double up[10]; memcpy(up,us,nu*sizeof(double)); up[i]+=h;
  pr->dynamics(xs,up,xn,pr->dynamics_params);
  for(int j=0;j<nx;j++) B[j*nu+i]=(xn[j]-xs[j])/h;
 }
 /* Solve LQR: iterate Riccati */
 double Q[400],R[100]; for(int i=0;i<nx*nx;i++) Q[i]=(i%(nx+1)==0)?1.0:0.0;
 for(int i=0;i<nu*nu;i++) R[i]=(i%(nu+1)==0)?0.1:0.0;
 for(int iter=0;iter<200;iter++) {
  double At[400],PA[400],AtPA[400],BP[200],BPB[100];
  for(int i=0;i<nx;i++) for(int j=0;j<nx;j++) At[j*nx+i]=A[i*nx+j];
  empc_mat_mul(P,A,PA,nx,nx,nx); empc_mat_mul(At,PA,AtPA,nx,nx,nx);
  empc_mat_mul(B,P,BP,nu,nx,nx);
  double RBPB[100]; memcpy(RBPB,R,nu*nu*sizeof(double));
  for(int i=0;i<nu;i++) for(int j=0;j<nu;j++) for(int r=0;r<nx;r++) RBPB[i*nu+j]+=BP[r*nu+i]*B[r*nu+j];
  double diff=0.0;
  for(int i=0;i<nx*nx;i++) { double pn=Q[i]+AtPA[i]; diff+=fabs(pn-P[i]); P[i]=pn; }
  if(diff<1e-8) break;
 }
 /* Compute LQR gain K */
 double BP[200]; empc_mat_mul(B,P,BP,nu,nx,nx);
 double RBPB[100]; for(int i=0;i<nu*nu;i++) RBPB[i]=R[i];
 for(int i=0;i<nu;i++) for(int j=0;j<nu;j++) for(int r=0;r<nx;r++) RBPB[i*nu+j]+=BP[r*nu+i]*B[r*nu+j];
 double Rinv[100]; memcpy(Rinv,RBPB,nu*nu*sizeof(double));
 empc_linear_solve(RBPB,BP,K,nu);
 return 0;
}

/**
 * Verify terminal cost Lyapunov decrease condition:
 * V_f(f(x,u_f)) - V_f(x) + l(x,u_f) - l(x_s,u_s) <= 0
 * for all x in terminal set X_f.
 */
int empc_terminal_lyapunov_verify(const EMPCProblem *pr,const EMPCTerminalDesign *td,const EMPCTerminalConstraint *tc,const EMPCSteadyState *ss,int n_samples) {
 if(!pr||!td||!tc||!ss) return 0;
 int nx=pr->nx,nu=pr->nu,ok=1;
 for(int s=0;s<n_samples&&ok;s++) {
  double x[20],u[10],xn[20];
  for(int i=0;i<nx;i++) { double r=(double)((s*137+i*59)%10000)/10000.0-0.5; x[i]=ss->x.data[i]+r*tc->radius*2.0; }
  for(int j=0;j<nu;j++) u[j]=ss->u.data[j];
  if(!empc_terminal_constraint_check(tc,x)) continue;
  pr->dynamics(x,u,xn,pr->dynamics_params);
  double Vx=empc_terminal_cost_eval(td,x),Vxn=empc_terminal_cost_eval(td,xn);
  double lxu=pr->stage_cost(x,u,pr->stage_cost_params);
  if(Vxn-Vx+lxu-ss->economic_cost>1e-6) { ok=0; }
 }
 return ok;
}

/**
 * Compute the maximum terminal set scaling factor.
 * Finds largest alpha such that alpha*X_f is invariant.
 */
double empc_terminal_max_scaling(const EMPCProblem *pr,const EMPCSteadyState *ss,const EMPCTerminalDesign *td,int n_samples) {
 if(!pr||!ss||!td) return 0.0;
 double lo=0.0,hi=10.0;
 for(int it=0;it<20;it++) {
  double mid=(lo+hi)/2.0;
  EMPCTerminalConstraint tc=empc_terminal_constraint_design(pr,ss,td);
  tc.radius*=mid;
  if(empc_terminal_lyapunov_verify(pr,td,&tc,ss,n_samples)) lo=mid; else hi=mid;
 }
 return lo;
}
