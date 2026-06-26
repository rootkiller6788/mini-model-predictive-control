#include "empc_core.h"
#include "empc_stage_cost.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
double empc_linear_stage_cost(const double *x,const double *u,void *p) {
 const EMPCLinearCost *c=(const EMPCLinearCost*)p; if(!c||!x||!u) return 0.0;
 double v=c->constant_term; for(int i=0;i<c->nx&&i<20;i++) v+=c->c_x[i]*x[i];
 for(int i=0;i<c->nu&&i<10;i++) v+=c->c_u[i]*u[i]; return v;
}
int empc_linear_cost_init(EMPCLinearCost *c,int nx,int nu,const double *cx,const double *cu,double ct) {
 if(!c||nx<1||nu<1) return -1; c->nx=nx; c->nu=nu; c->constant_term=ct;
 if(cx) memcpy(c->c_x,cx,nx*sizeof(double)); if(cu) memcpy(c->c_u,cu,nu*sizeof(double)); return 0;
}
double empc_quadratic_stage_cost(const double *x,const double *u,void *p) {
 const EMPCQuadraticCost *c=(const EMPCQuadraticCost*)p; if(!c||!x||!u) return 0.0;
 double v=c->constant_term;
 for(int i=0;i<c->nx&&i<20;i++) { double rs=0.0; for(int j=0;j<c->nx&&j<20;j++) rs+=c->P_x[i*c->nx+j]*x[j]; v-=x[i]*rs; }
 for(int i=0;i<c->nu&&i<10;i++) { double rs=0.0; for(int j=0;j<c->nu&&j<10;j++) rs+=c->P_u[i*c->nu+j]*u[j]; v-=u[i]*rs; }
 for(int i=0;i<c->nx&&i<20;i++) { double rs=0.0; for(int j=0;j<c->nu&&j<10;j++) rs+=c->P_xu[i*c->nu+j]*u[j]; v-=2.0*x[i]*rs; }
 for(int i=0;i<c->nx&&i<20;i++) v+=c->r_x[i]*x[i];
 for(int i=0;i<c->nu&&i<10;i++) v+=c->s_u[i]*u[i]; return v;
}
int empc_quadratic_cost_init(EMPCQuadraticCost *c,int nx,int nu,const double *Px,const double *Pu,const double *Pxu,const double *rx,const double *su,double ct) {
 if(!c||nx<1||nu<1) return -1; c->nx=nx; c->nu=nu; c->constant_term=ct;
 if(Px) memcpy(c->P_x,Px,nx*nx*sizeof(double)); if(Pu) memcpy(c->P_u,Pu,nu*nu*sizeof(double));
 if(Pxu) memcpy(c->P_xu,Pxu,nx*nu*sizeof(double)); if(rx) memcpy(c->r_x,rx,nx*sizeof(double));
 if(su) memcpy(c->s_u,su,nu*sizeof(double)); return 0;
}
double empc_nonlinear_stage_cost(const double *x,const double *u,void *p) {
 const EMPCNonlinearCost *c=(const EMPCNonlinearCost*)p; if(!c||!c->cost_func) return 0.0; return c->cost_func(x,u);
}
int empc_nonlinear_cost_init(EMPCNonlinearCost *c,int nx,int nu,double(*f)(const double*,const double*),void(*g)(const double*,const double*,double*,double*),void *up) {
 if(!c||!f) return -1; c->nx=nx; c->nu=nu; c->cost_func=f; c->gradient=g; c->user_params=up; return 0;
}
double empc_cstr_economic_cost(const double *x,const double *u,void *p) {
 const EMPCCSTRCostParams *cp=(const EMPCCSTRCostParams*)p; if(!cp||!x||!u) return 0.0;
 double Ca=x[0],T=x[1],Tc=u[0];
 double yield=cp->w_yield*cp->product_price*(1.0-Ca);
 double energy=cp->w_energy*cp->energy_price*cp->alpha*(Tc-T)*(Tc-T);
 double mat=cp->raw_material_price*Ca; return mat-yield+energy;
}
int empc_cstr_cost_init(EMPCCSTRCostParams *cp,double wy,double we,double rp,double pp,double ep) {
 if(!cp) return -1; cp->w_yield=wy; cp->w_energy=we; cp->raw_material_price=rp;
 cp->product_price=pp; cp->energy_price=ep; cp->alpha=1.0; return 0;
}
double empc_building_economic_cost(const double *x,const double *u,void *p) {
 const EMPCBuildingCostParams *cp=(const EMPCBuildingCostParams*)p; if(!cp||!x||!u) return 0.0;
 double cost=0.0,Qh=u[0],Qc=u[1],T=x[0],price=cp->elec_price;
 if(Qh+Qc>0.5*(cp->COP_heat+cp->COP_cool)) price=cp->elec_price_peak;
 cost+=price*(Qh/cp->COP_heat+Qc/cp->COP_cool);
 if(T<cp->T_min) cost+=cp->comfort_penalty*(cp->T_min-T)*(cp->T_min-T);
 if(T>cp->T_max) cost+=cp->comfort_penalty*(T-cp->T_max)*(T-cp->T_max); return cost;
}
int empc_building_cost_init(EMPCBuildingCostParams *cp,double ep,double cpen,double coph,double copc,double Tmin,double Tmax) {
 if(!cp) return -1; cp->elec_price=ep; cp->elec_price_peak=ep*2.0; cp->comfort_penalty=cpen;
 cp->COP_heat=coph; cp->COP_cool=copc; cp->T_min=Tmin; cp->T_max=Tmax; return 0;
}
double empc_production_economic_cost(const double *x,const double *u,void *p) {
 const EMPCProductionCostParams *cp=(const EMPCProductionCostParams*)p; if(!cp||!x||!u) return 0.0;
 double inv=x[0],backlog=x[1],pr=u[0],sales=(inv<cp->demand_forecast)?inv:cp->demand_forecast;
 double revenue=cp->selling_price*sales,pcost=cp->production_cost*pr;
 double hcost=cp->holding_cost_rate*inv,bcost=cp->backlog_penalty*backlog;
 return pcost+hcost+bcost-revenue;
}
int empc_production_cost_init(EMPCProductionCostParams *cp,double sp,double pc,double hc,double bp,double d) {
 if(!cp) return -1; cp->selling_price=sp; cp->production_cost=pc; cp->holding_cost_rate=hc;
 cp->backlog_penalty=bp; cp->demand_forecast=d; cp->max_production=100.0; return 0;
}
double empc_composite_stage_cost(const double *x,const double *u,void *p) {
 const EMPCCompositeCost *cc=(const EMPCCompositeCost*)p; if(!cc||!x||!u) return 0.0;
 double v=0.0; for(int i=0;i<cc->num_components;i++) v+=cc->weights[i]*cc->sub_costs[i](x,u,cc->sub_params[i]); return v;
}
int empc_composite_cost_init(EMPCCompositeCost *cc,int n,const double *w,EMPCStageCostFunc *cs,void **pa) {
 if(!cc||n<1||!w||!cs) return -1; cc->num_components=n;
 cc->weights=(double*)malloc(n*sizeof(double)); cc->sub_costs=(EMPCStageCostFunc*)malloc(n*sizeof(EMPCStageCostFunc));
 cc->sub_params=(void**)malloc(n*sizeof(void*));
 if(!cc->weights||!cc->sub_costs||!cc->sub_params) { empc_composite_cost_free(cc); return -2; }
 memcpy(cc->weights,w,n*sizeof(double)); memcpy(cc->sub_costs,cs,n*sizeof(EMPCStageCostFunc));
 if(pa) memcpy(cc->sub_params,pa,n*sizeof(void*)); return 0;
}
void empc_composite_cost_free(EMPCCompositeCost *cc) { if(!cc) return; free(cc->weights); free(cc->sub_costs); free(cc->sub_params); cc->weights=NULL; cc->sub_costs=NULL; cc->sub_params=NULL; }
int empc_compute_optimal_steady_state(const EMPCProblem *pr,EMPCSteadyState *ss,const EMPCState *xg,const EMPCInput *ug) {
 if(!pr||!ss) return -1; int nx=pr->nx,nu=pr->nu;
 double x[20],u[10],xn[20]; if(xg) memcpy(x,xg->data,nx*sizeof(double)); else memset(x,0,nx*sizeof(double));
 if(ug) memcpy(u,ug->data,nu*sizeof(double)); else memset(u,0,nu*sizeof(double));
 for(int iter=0;iter<200;iter++) {
  pr->dynamics(x,u,xn,pr->dynamics_params);
  double err=0.0; for(int i=0;i<nx;i++) { double e=xn[i]-x[i]; err+=e*e; x[i]=xn[i]; }
  if(sqrt(err)<1e-8) {
   double bc=pr->stage_cost(x,u,pr->stage_cost_params),bu[10]; memcpy(bu,u,nu*sizeof(double));
   for(int j=0;j<nu;j++) { double uo=u[j];
    for(int s=-1;s<=1;s+=2) { u[j]=uo+s*0.01; if(u[j]<pr->u_min[j]) u[j]=pr->u_min[j]; if(u[j]>pr->u_max[j]) u[j]=pr->u_max[j];
     EMPCState xt; EMPCInput ut; ut.dim=nu; memcpy(ut.data,u,nu*sizeof(double));
     if(empc_compute_steady_state_for_input(pr,&ut,&xt,1e-8,50)==0) { double c=pr->stage_cost(xt.data,u,pr->stage_cost_params); if(c<bc) { bc=c; memcpy(bu,u,nu*sizeof(double)); } } }
    u[j]=uo; }
   memcpy(u,bu,nu*sizeof(double)); EMPCState xt2; EMPCInput ut2; ut2.dim=nu; memcpy(ut2.data,u,nu*sizeof(double));
   empc_compute_steady_state_for_input(pr,&ut2,&xt2,1e-8,200);
   memcpy(ss->x.data,xt2.data,nx*sizeof(double)); ss->x.dim=nx;
   memcpy(ss->u.data,u,nu*sizeof(double)); ss->u.dim=nu; ss->economic_cost=bc; return 0;
  }
 }
 return -2;
}
int empc_compute_steady_state_for_input(const EMPCProblem *pr,const EMPCInput *u,EMPCState *xs,double tol,int mi) {
 if(!pr||!u||!xs) return -1; int nx=pr->nx;
 double x[20]={0},xn[20];
 for(int iter=0;iter<mi;iter++) { pr->dynamics(x,u->data,xn,pr->dynamics_params); double err=0.0;
  for(int i=0;i<nx;i++) { double e=xn[i]-x[i]; err+=e*e; x[i]=xn[i]; }
  if(sqrt(err)<tol) { memcpy(xs->data,x,nx*sizeof(double)); xs->dim=nx; return 0; } }
 return -1;
}
int empc_compute_input_for_steady_state(const EMPCProblem *pr,const EMPCState *x,EMPCInput *us,double tol,int mi) {
 if(!pr||!x||!us) return -1; int nx=pr->nx,nu=pr->nu;
 double u[10]={0},xn[20];
 for(int iter=0;iter<mi;iter++) { pr->dynamics(x->data,u,xn,pr->dynamics_params);
  double gu[10],h=1e-6;
  for(int j=0;j<nu;j++) { double up[10],xp[20],xm[20]; memcpy(up,u,nu*sizeof(double)); up[j]+=h;
   pr->dynamics(x->data,up,xp,pr->dynamics_params); up[j]-=2.0*h; pr->dynamics(x->data,up,xm,pr->dynamics_params);
   double dp=0.0,dm=0.0; for(int i=0;i<nx;i++) { double ep=xp[i]-x->data[i],em=xm[i]-x->data[i]; dp+=ep*ep; dm+=em*em; }
   gu[j]=(dp-dm)/(2.0*h); u[j]-=0.01*gu[j]; }
  double err=0.0; for(int i=0;i<nx;i++) { double e=xn[i]-x->data[i]; err+=e*e; }
  if(sqrt(err)<tol) { memcpy(us->data,u,nu*sizeof(double)); us->dim=nu; return 0; } }
 return -1;
}
int empc_is_steady_state(const EMPCProblem *pr,const EMPCState *x,const EMPCInput *u,double tol) {
 if(!pr||!x||!u) return 0; double xn[20]; pr->dynamics(x->data,u->data,xn,pr->dynamics_params);
 double err=0.0; for(int i=0;i<pr->nx;i++) { double e=xn[i]-x->data[i]; err+=e*e; } return (sqrt(err)<tol)?1:0;
}
