
#include "empc_core.h"
#include "empc_dynamics.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
int empc_lti_dynamics(const double *x, const double *u, double *xn, void *p) {
 const EMPCLTISystem *s=(const EMPCLTISystem*)p;
 if(!s||!x||!u||!xn) return -1;
 empc_mat_vec_mul(s->A,x,xn,s->nx,s->nx);
 double Bu[20]; empc_mat_vec_mul(s->B,u,Bu,s->nx,s->nu);
 for(int i=0;i<s->nx;i++) xn[i]+=Bu[i]; return 0;
}
int empc_lti_init(EMPCLTISystem *s,int nx,int nu,const double *A,const double *B) {
 if(!s||nx<1||nu<1||!A||!B) return -1;
 if(nx>20||nu>10) return -2; s->nx=nx; s->nu=nu;
 memcpy(s->A,A,nx*nx*sizeof(double)); memcpy(s->B,B,nx*nu*sizeof(double)); return 0;
}
int empc_lti_step_response(const EMPCLTISystem *s,double *y,int ns) {
 if(!s||!y||ns<1) return -1;
 double x[20]={0},u[10]={0},xn[20];
 for(int k=0;k<ns;k++) { u[0]=1.0; empc_lti_dynamics(x,u,xn,(void*)s); y[k]=xn[0]; memcpy(x,xn,s->nx*sizeof(double)); }
 return 0;
}
void empc_lti_controllability_matrix(const EMPCLTISystem *s,double *C) {
 if(!s||!C) return; int n=s->nx,m=s->nu;
 double Ak[400],AkB[200]; memcpy(Ak,s->A,n*n*sizeof(double));
 for(int i=0;i<n;i++) for(int j=0;j<m;j++) C[i*(n*m)+j]=s->B[i*m+j];
 for(int k=1;k<n;k++) {
  empc_mat_mul(Ak,s->B,AkB,n,n,m);
  for(int i=0;i<n;i++) for(int j=0;j<m;j++) C[i*(n*m)+k*m+j]=AkB[i*m+j];
  double At[400]; empc_mat_mul(Ak,s->A,At,n,n,n); memcpy(Ak,At,n*n*sizeof(double));
 }
}
int empc_lti_is_controllable(const EMPCLTISystem *s) {
 if(!s) return 0; int n=s->nx,m=s->nu,nm=n*m;
 double *Cmat=(double*)calloc(n*nm,sizeof(double));
 if(!Cmat) return -1; empc_lti_controllability_matrix(s,Cmat);
 double tr=0.0; for(int i=0;i<nm;i++) for(int r=0;r<n;r++) tr+=Cmat[r*nm+i]*Cmat[r*nm+i];
 free(Cmat); return (fabs(tr)>1e-12)?1:0;
}
int empc_lti_discretize(const double *Ac,const double *Bc,int nx,int nu,double dt,double *Ad,double *Bd) {
 if(!Ac||!Bc||!Ad||!Bd||nx<1||dt<=0.0) return -1;
 if(nx>20) return -2; int ns=nx+nu;
 double M[30][30]; memset(M,0,sizeof(M));
 for(int i=0;i<nx;i++) { for(int j=0;j<nx;j++) M[i][j]=Ac[i*nx+j]*dt; for(int j=0;j<nu;j++) M[i][nx+j]=Bc[i*nu+j]*dt; }
 double norm=0.0; for(int i=0;i<ns;i++) for(int j=0;j<ns;j++) norm+=M[i][j]*M[i][j];
 norm=sqrt(norm); int s=(norm>1.0)?(int)ceil(log2(norm))+1:0;
 double sc=pow(0.5,s),Ms[30][30]; for(int i=0;i<ns;i++) for(int j=0;j<ns;j++) Ms[i][j]=M[i][j]*sc;
 double eM[30][30]; memset(eM,0,sizeof(eM)); for(int i=0;i<ns;i++) eM[i][i]=1.0;
 for(int i=0;i<ns;i++) for(int j=0;j<ns;j++) eM[i][j]+=Ms[i][j];
 double M2[30][30]; memset(M2,0,sizeof(M2));
 for(int i=0;i<ns;i++) for(int j=0;j<ns;j++) for(int k=0;k<ns;k++) M2[i][j]+=Ms[i][k]*Ms[k][j];
 for(int i=0;i<ns;i++) for(int j=0;j<ns;j++) eM[i][j]+=M2[i][j]/2.0;
 for(int p=0;p<s;p++) {
  double tmp[30][30]; memset(tmp,0,sizeof(tmp));
  for(int i=0;i<ns;i++) for(int j=0;j<ns;j++) for(int k=0;k<ns;k++) tmp[i][j]+=eM[i][k]*eM[k][j];
  memcpy(eM,tmp,sizeof(tmp));
 }
 for(int i=0;i<nx;i++) { for(int j=0;j<nx;j++) Ad[i*nx+j]=eM[i][j]; for(int j=0;j<nu;j++) Bd[i*nu+j]=eM[i][nx+j]; }
 return 0;
}
int empc_ltv_dynamics(const double *x,const double *u,double *xn,void *p,int k) {
 const EMPCLTVSystem *s=(const EMPCLTVSystem*)p;
 if(!s||!x||!u||!xn) return -1;
 if(k<0||k>=s->num_timesteps) return -2;
 const double *Ak=s->A_sequence+k*s->nx*s->nx,*Bk=s->B_sequence+k*s->nx*s->nu;
 empc_mat_vec_mul(Ak,x,xn,s->nx,s->nx);
 double Bu[20]; empc_mat_vec_mul(Bk,u,Bu,s->nx,s->nu);
 for(int i=0;i<s->nx;i++) xn[i]+=Bu[i]; return 0;
}
int empc_ltv_init(EMPCLTVSystem *s,int nx,int nu,int N,const double *Aseq,const double *Bseq) {
 if(!s||nx<1||nu<1||N<1) return -1;
 s->nx=nx; s->nu=nu; s->num_timesteps=N;
 s->A_sequence=(double*)malloc(N*nx*nx*sizeof(double));
 s->B_sequence=(double*)malloc(N*nx*nu*sizeof(double));
 if(!s->A_sequence||!s->B_sequence) { empc_ltv_free(s); return -2; }
 if(Aseq) memcpy(s->A_sequence,Aseq,N*nx*nx*sizeof(double));
 if(Bseq) memcpy(s->B_sequence,Bseq,N*nx*nu*sizeof(double)); return 0;
}
void empc_ltv_free(EMPCLTVSystem *s) { if(!s) return; free(s->A_sequence); free(s->B_sequence); s->A_sequence=s->B_sequence=NULL; }
int empc_additive_nl_dynamics(const double *x,const double *u,double *xn,void *p) {
 const EMPCAdditiveNonlinearSystem *s=(const EMPCAdditiveNonlinearSystem*)p;
 if(!s||!x||!u||!xn) return -1;
 empc_mat_vec_mul(s->A,x,xn,s->nx,s->nx);
 double Bu[20],fnl[20]={0}; empc_mat_vec_mul(s->B,u,Bu,s->nx,s->nu);
 if(s->nonlinear_term) s->nonlinear_term(x,fnl,s->nl_params);
 for(int i=0;i<s->nx;i++) xn[i]+=Bu[i]+fnl[i]; return 0;
}
int empc_additive_nl_init(EMPCAdditiveNonlinearSystem *s,int nx,int nu,const double *A,const double *B,int(*nl)(const double*,double*,void*),void *nlp) {
 if(!s||nx<1||nu<1||!A||!B) return -1;
 s->nx=nx; s->nu=nu; memcpy(s->A,A,nx*nx*sizeof(double)); memcpy(s->B,B,nx*nu*sizeof(double));
 s->nonlinear_term=nl; s->nl_params=nlp; return 0;
}
int empc_bilinear_dynamics(const double *x,const double *u,double *xn,void *p) {
 const EMPCBilinearSystem *s=(const EMPCBilinearSystem*)p;
 if(!s||!x||!u||!xn) return -1; int nx=s->nx,nu=s->nu;
 empc_mat_vec_mul(s->A,x,xn,nx,nx);
 double Bu[20]; empc_mat_vec_mul(s->B,u,Bu,nx,nu);
 for(int i=0;i<nx;i++) { double sn=0.0; for(int j=0;j<nu;j++) { double njx=0.0; for(int k=0;k<nx;k++) njx+=s->N[j][i*nx+k]*x[k]; sn+=u[j]*njx; } xn[i]+=Bu[i]+sn; }
 return 0;
}
int empc_bilinear_init(EMPCBilinearSystem *s,int nx,int nu,const double *A,const double *B,const double *Nm) {
 if(!s||nx<1||nu<1||!A||!B) return -1; s->nx=nx; s->nu=nu;
 memcpy(s->A,A,nx*nx*sizeof(double)); memcpy(s->B,B,nx*nu*sizeof(double));
 if(Nm) for(int j=0;j<nu;j++) memcpy(s->N[j],Nm+j*nx*nx,nx*nx*sizeof(double)); return 0;
}
int empc_cstr_ode(const double *x,const double *u,double *dx,void *p) {
 const EMPCCSTRParams *c=(const EMPCCSTRParams*)p; if(!c||!x||!u||!dx) return -1;
 double Ca=x[0],T=x[1],Tc=u[0],rate=c->k0*exp(-c->E_over_R/T)*Ca;
 dx[0]=(1.0-Ca)/c->theta-rate; dx[1]=(c->Tf-T)/c->theta+c->beta*rate-c->alpha*(T-Tc); return 0;
}
int empc_cstr_step(const double *x,const double *u,double *xn,void *p,double dt) {
 double dx[2]; if(empc_cstr_ode(x,u,dx,p)!=0) return -1;
 xn[0]=x[0]+dt*dx[0]; xn[1]=x[1]+dt*dx[1]; return 0;
}
int empc_cstr_dynamics(const double *x,const double *u,double *xn,void *p) {
 const EMPCProblem *pr=(const EMPCProblem*)p; if(!pr) return -1;
 return empc_cstr_step(x,u,xn,pr->dynamics_params,pr->dt);
}
int empc_cstr_init(EMPCCSTRParams *c,double th,double k0,double ER,double be,double al,double Tf) {
 if(!c) return -1; c->theta=th; c->k0=k0; c->E_over_R=ER; c->beta=be; c->alpha=al; c->Tf=Tf; c->Tc_nominal=Tf; return 0;
}
int empc_building_thermal_dynamics(const double *x,const double *u,double *xn,void *p) {
 const EMPCBuildingParams *b=(const EMPCBuildingParams*)p; if(!b||!x||!u||!xn) return -1;
 double dt=0.25;
 for(int i=0;i<b->n_zones&&i<20;i++) {
  double T=x[i],Qh=(2*i<10)?u[2*i]:0.0,Qc=(2*i+1<10)?u[2*i+1]:0.0;
  xn[i]=T+dt*((b->T_amb-T)/(b->R_wall*b->C_thermal)+Qh/b->C_thermal-Qc/b->C_thermal);
 }
 return 0;
}
int empc_building_thermal_init(EMPCBuildingParams *b,int nz,double R,double C,double Ta) {
 if(!b||nz<1) return -1; b->n_zones=nz; b->R_wall=R; b->C_thermal=C; b->T_amb=Ta;
 b->COP_heat=3.0; b->COP_cool=3.0; b->T_min=20.0; b->T_max=26.0; b->electricity_price=0.12; return 0;
}
int empc_simulate_open_loop(const EMPCProblem *pr,const EMPCState *x0,const double *us,double *xt,int N,double *tc) {
 if(!pr||!x0||!us||!xt||N<1) return -1; int nx=pr->nx,nu=pr->nu;
 double *xc=xt; memcpy(xc,x0->data,nx*sizeof(double)); if(tc) *tc=0.0;
 for(int k=0;k<N;k++) { const double *uk=us+k*nu; if(tc) *tc+=pr->stage_cost(xc,uk,pr->stage_cost_params);
  if(k<N-1) { double *xn=xt+(k+1)*nx; pr->dynamics(xc,uk,xn,pr->dynamics_params); xc=xn; } }
 if(tc&&pr->use_terminal_cost&&pr->terminal_cost) *tc+=pr->terminal_cost(xc,pr->terminal_cost_params); return 0;
}
int empc_sensitivity_matrix(const EMPCProblem *pr,const EMPCState *x0,const double *us,int N,double *dxdu,int stride) {
 if(!pr||!x0||!us||!dxdu||N<1) return -1; int nx=pr->nx,nu=pr->nu,nU=N*nu;
 double *xp=(double*)malloc((N+1)*nx*sizeof(double)),*xm=(double*)malloc((N+1)*nx*sizeof(double)),*up=(double*)malloc(nU*sizeof(double));
 if(!xp||!xm||!up) { free(xp); free(xm); free(up); return -2; }
 double h=1e-6; int st=(stride>0)?stride:nU;
 for(int j=0;j<nU;j++) { memcpy(up,us,nU*sizeof(double)); up[j]+=h; empc_simulate_open_loop(pr,x0,up,xp,N,NULL);
  up[j]-=2.0*h; empc_simulate_open_loop(pr,x0,up,xm,N,NULL);
  for(int i=0;i<nx;i++) dxdu[i*st+j]=(xp[N*nx+i]-xm[N*nx+i])/(2.0*h); }
 free(xp); free(xm); free(up); return 0;
}
