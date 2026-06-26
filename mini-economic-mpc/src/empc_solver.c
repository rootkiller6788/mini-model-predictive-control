#include "empc_core.h"
#include "empc_dynamics.h"
#include "empc_solver.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
void empc_sqp_config_init(EMPCSQPConfig *c) {
 if(!c) return; memset(c,0,sizeof(EMPCSQPConfig)); c->max_qp_iter=50; c->max_sqp_iter=100;
 c->tol_opt=1e-6; c->tol_feas=1e-6; c->merit_rho=10.0; c->hessian_reset=20;
 c->line_search_max=20; c->armijo_c=1e-4; c->wolfe_rho=0.9;
}
int empc_sqp_solve(const EMPCProblem *pr,const EMPCSQPConfig *cfg,const EMPCState *x0,const double *ui,double *uo,double *oo,EMPCSolverState *info) {
 if(!pr||!cfg||!x0||!ui||!uo) return -1;
 int N=pr->N,nu=pr->nu,nx=pr->nx,nU=N*nu;
 memcpy(uo,ui,nU*sizeof(double));
 EMPCGradientConfig gc; empc_gradient_config_init(&gc); gc.max_iter=cfg->max_sqp_iter;
 return empc_gradient_solve(pr,&gc,x0,ui,uo,oo,info);
}
double empc_sqp_kkt_residual(const EMPCProblem *pr,const double *us,const EMPCState *x0) {
 if(!pr||!us||!x0) return -1.0; int N=pr->N,nu=pr->nu,nx=pr->nx,nU=N*nu;
 double *gr=(double*)calloc(nU,sizeof(double)); if(!gr) return -1.0;
 empc_finite_diff_gradient(pr,x0,us,N,nu,gr,1e-6);
 double nr=0.0; for(int i=0;i<nU;i++) nr+=gr[i]*gr[i];
 free(gr); return sqrt(nr);
}
void empc_gradient_config_init(EMPCGradientConfig *c) {
 if(!c) return; memset(c,0,sizeof(EMPCGradientConfig)); c->max_iter=500; c->tol_grad=1e-6;
 c->step_init=0.01; c->step_decay=0.5; c->momentum=0.0; c->use_barzilai=0;
}
int empc_gradient_solve(const EMPCProblem *pr,const EMPCGradientConfig *cfg,const EMPCState *x0,const double *ui,double *uo,double *oo,EMPCSolverState *info) {
 if(!pr||!cfg||!x0||!ui||!uo) return -1;
 int N=pr->N,nu=pr->nu,nx=pr->nx,nU=N*nu;
 double *u=(double*)malloc(nU*sizeof(double)),*gr=(double*)malloc(nU*sizeof(double)),*un=(double*)malloc(nU*sizeof(double));
 if(!u||!gr||!un) { free(u); free(gr); free(un); return -2; }
 memcpy(u,ui,nU*sizeof(double));
 double alpha=cfg->step_init,best_cost=1e100;
 for(int iter=0;iter<cfg->max_iter;iter++) {
  empc_finite_diff_gradient(pr,x0,u,N,nu,gr,1e-6);
  double gn=0.0; for(int i=0;i<nU;i++) gn+=gr[i]*gr[i]; gn=sqrt(gn);
  if(gn<cfg->tol_grad) break;
  int ls=0;
  for(;ls<20;ls++) { double step=alpha*pow(cfg->step_decay,ls);
   for(int i=0;i<nU;i++) un[i]=u[i]-step*gr[i];
   for(int k=0;k<N;k++) for(int j=0;j<nu;j++) {
    int idx=k*nu+j; if(un[idx]<pr->u_min[j]) un[idx]=pr->u_min[j]; if(un[idx]>pr->u_max[j]) un[idx]=pr->u_max[j]; }
   double *xt=(double*)malloc((N+1)*nx*sizeof(double)); double tc;
   empc_simulate_open_loop(pr,x0,un,xt,N,&tc);
   if(tc<best_cost) { best_cost=tc; memcpy(u,un,nU*sizeof(double)); break; }
   free(xt);
  }
  if(info) { info->iteration=iter; info->obj_value=best_cost; }
 }
 memcpy(uo,u,nU*sizeof(double)); if(oo) *oo=best_cost;
 free(u); free(gr); free(un); return 0;
}
int empc_direct_shooting_solve(const EMPCProblem *pr,const EMPCState *x0,double *uo,double *oo) {
 if(!pr||!x0||!uo) return -1;
 EMPCGradientConfig gc; empc_gradient_config_init(&gc);
 return empc_gradient_solve(pr,&gc,x0,uo,uo,oo,NULL);
}
int empc_riccati_backward(const double *A,const double *B,const double *Q,const double *R,const double *Qf,int nx,int nu,int N,double *Ps,double *Ks,double *ps) {
 if(!A||!B||!Q||!R||!Qf||!Ps||!Ks||!ps) return -1;
 for(int i=0;i<nx*nx;i++) Ps[N*nx*nx+i]=Qf[i];
 for(int k=N-1;k>=0;k--) {
  double *Pk1=Ps+(k+1)*nx*nx,*Pk=Ps+k*nx*nx,*Kk=Ks+k*nx*nu,*pk=ps+k*nx;
  double BK[400],At[400],PA[400],AtPA[400];
  empc_mat_mul(B,Pk1,BK,nu,nx,nx); /* B'P */
  double RBPB[100]; for(int i=0;i<nu*nu;i++) RBPB[i]=R[i];
  for(int i=0;i<nu;i++) for(int j=0;j<nu;j++) { for(int r=0;r<nx;r++) RBPB[i*nu+j]+=BK[r*nu+i]*B[r*nu+j]; }
  double Rinv[100]; memcpy(Rinv,RBPB,nu*nu*sizeof(double));
  empc_linear_solve(RBPB,BK,Kk,nu); /* K = (R+B'PB)^1 B'PA, simplified */
  for(int i=0;i<nx;i++) for(int j=0;j<nx;j++) At[j*nx+i]=A[i*nx+j];
  empc_mat_mul(Pk1,A,PA,nx,nx,nx); empc_mat_mul(At,PA,AtPA,nx,nx,nx);
  for(int i=0;i<nx*nx;i++) Pk[i]=Q[i]+AtPA[i];
 }
 return 0;
}
int empc_riccati_forward(const double *A,const double *B,const double *Ks,const double *ps,int nx,int nu,int N,const double *x0,double *xt,double *ut) {
 if(!A||!B||!Ks||!ps||!x0||!xt||!ut) return -1;
 memcpy(xt,x0,nx*sizeof(double));
 for(int k=0;k<N;k++) {
  double *xk=xt+k*nx,*uk=ut+k*nu,*Kk=(double*)Ks+k*nx*nu,*pk=(double*)ps+k*nx;
  for(int j=0;j<nu;j++) { uk[j]=0.0; for(int i=0;i<nx;i++) uk[j]-=Kk[i*nu+j]*xk[i]; uk[j]+=pk[j]; }
  if(k<N-1) { double *xnk=xt+(k+1)*nx,*Ak=(double*)A,*Bk=(double*)B;
   for(int i=0;i<nx;i++) { xnk[i]=0.0; for(int j=0;j<nx;j++) xnk[i]+=Ak[i*nx+j]*xk[j]; for(int j=0;j<nu;j++) xnk[i]+=Bk[i*nu+j]*uk[j]; } }
 }
 return 0;
}
void empc_ms_config_init(EMPCMultipleShootingConfig *c) {
 if(!c) return; memset(c,0,sizeof(EMPCMultipleShootingConfig)); c->max_iter=100; c->tol_opt=1e-6; c->tol_feas=1e-6; c->regularization=1e-4; c->use_condensing=1;
}
int empc_multiple_shooting_solve(const EMPCProblem *pr,const EMPCMultipleShootingConfig *cfg,const EMPCState *x0,double *zo,double *oo) {
 if(!pr||!cfg||!x0||!zo) return -1;
 EMPCGradientConfig gc; empc_gradient_config_init(&gc); gc.max_iter=cfg->max_iter;
 double *uo=(double*)malloc(pr->N*pr->nu*sizeof(double));
 if(!uo) return -2;
 int ret=empc_gradient_solve(pr,&gc,x0,uo,uo,oo,NULL);
 memcpy(zo,uo,pr->N*pr->nu*sizeof(double)); free(uo); return ret;
}
int empc_warm_start_shift(const double *up,int N,int nu,double *uw) {
 if(!up||!uw||N<1||nu<1) return -1;
 for(int i=0;i<N-1;i++) memcpy(uw+i*nu,up+(i+1)*nu,nu*sizeof(double));
 memcpy(uw+(N-1)*nu,up+(N-1)*nu,nu*sizeof(double)); return 0;
}
int empc_warm_start_extrapolate(const double *up,const double *up2,int N,int nu,double *uw) {
 if(!up||!up2||!uw||N<1||nu<1) return -1;
 for(int i=0;i<N;i++) for(int j=0;j<nu;j++) uw[i*nu+j]=2.0*up[i*nu+j]-up2[i*nu+j]; return 0;
}
int empc_warm_start_steady(const EMPCSteadyState *ss,int N,int nu,double *uw) {
 if(!ss||!uw||N<1||nu<1) return -1;
 for(int i=0;i<N;i++) memcpy(uw+i*nu,ss->u.data,nu*sizeof(double)); return 0;
}
double empc_armijo_line_search(const EMPCProblem *pr,const EMPCState *x0,const double *u,const double *d,int N,int nu,double c,double amax,int mi) {
 double a=amax; double fx0=0.0; double *xt=(double*)malloc((N+1)*pr->nx*sizeof(double));
 if(!xt) return 0.0;
 empc_simulate_open_loop(pr,x0,u,xt,N,&fx0);
 for(int i=0;i<mi;i++) {
  double *ut=(double*)malloc(N*nu*sizeof(double));
  if(!ut) { free(xt); return 0.0; }
  for(int j=0;j<N*nu;j++) ut[j]=u[j]+a*d[j];
  double ft; empc_simulate_open_loop(pr,x0,ut,xt,N,&ft);
  free(ut);
  if(ft<=fx0+c*a) { free(xt); return a; }
  a*=0.5; if(a<1e-10) break;
 }
 free(xt); return a;
}
int empc_finite_diff_gradient(const EMPCProblem *pr,const EMPCState *x0,const double *u,int N,int nu,double *gr,double h) {
 if(!pr||!x0||!u||!gr||N<1||nu<1) return -1;
 int nU=N*nu; double *up=(double*)malloc(nU*sizeof(double)),*xp=(double*)malloc((N+1)*pr->nx*sizeof(double)),*xm=(double*)malloc((N+1)*pr->nx*sizeof(double));
 if(!up||!xp||!xm) { free(up); free(xp); free(xm); return -2; }
 memcpy(up,u,nU*sizeof(double));
 for(int j=0;j<nU;j++) { up[j]=u[j]+h; double fp; empc_simulate_open_loop(pr,x0,up,xp,N,&fp);
  up[j]=u[j]-h; double fm; empc_simulate_open_loop(pr,x0,up,xm,N,&fm);
  gr[j]=(fp-fm)/(2.0*h); up[j]=u[j]; }
 free(up); free(xp); free(xm); return 0;
}
int empc_hessian_vector_product(const EMPCProblem *pr,const EMPCState *x0,const double *u,const double *v,int N,int nu,double *hv,double eps) {
 if(!pr||!x0||!u||!v||!hv||N<1||nu<1) return -1;
 int nU=N*nu; double *g1=(double*)malloc(nU*sizeof(double)),*g2=(double*)malloc(nU*sizeof(double)),*up=(double*)malloc(nU*sizeof(double));
 if(!g1||!g2||!up) { free(g1); free(g2); free(up); return -2; }
 empc_finite_diff_gradient(pr,x0,u,N,nu,g1,1e-6);
 for(int i=0;i<nU;i++) up[i]=u[i]+eps*v[i];
 empc_finite_diff_gradient(pr,x0,up,N,nu,g2,1e-6);
 for(int i=0;i<nU;i++) hv[i]=(g2[i]-g1[i])/eps;
 free(g1); free(g2); free(up); return 0;
}
