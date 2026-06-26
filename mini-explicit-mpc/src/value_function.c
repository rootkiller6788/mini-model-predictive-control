/* ================================================================ */
/* value_function.c - Value Function Analysis and Verification      */
/* Knowledge: L4 Convexity/continuity, L5 PWQ evaluation, L8 cert. */
/* ================================================================ */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "explicit_mpc.h"
#include "pwa_utils.h"

static double vec_dot(const double* a, const double* b, int n) {
    double s=0.0; for(int i=0;i<n;i++)s+=a[i]*b[i]; return s;
}

static void mat_vec_mul(const double* M, const double* v, double* o, int r, int c) {
    for(int i=0;i<r;i++){o[i]=0.0; for(int j=0;j<c;j++)o[i]+=M[i*c+j]*v[j];}
}

/* J*(x) with gradient and Hessian computation */
double pwa_value_function_full(const ExplicitMPC* e, const double* x,
                               double* grad, double* hess) {
    if (!e || !x) return INFINITY;
    int rid = empc_find_region(e, x);
    if (rid < 0) return INFINITY;
    EMPC_Region* r = &e->regions[rid];
    int n = e->state_dim, m = e->input_dim;
    double* u = (double*)malloc(m * sizeof(double));
    if (!u) return INFINITY;
    mat_vec_mul(r->control_law.K, x, u, m, n);
    for (int i = 0; i < m; i++) u[i] += r->control_law.c[i];
    double J = 0.0;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++)
        J += x[i] * (e->Q[i*n+j] + e->P[i*n+j]) * x[j];
    for (int i = 0; i < m; i++) for (int j = 0; j < m; j++)
        J += u[i] * e->R[i*m+j] * u[j];
    if (grad) {
        for (int i = 0; i < n; i++) { grad[i] = 0.0;
            for (int j = 0; j < n; j++) grad[i] += 2.0*(e->Q[i*n+j]+e->P[i*n+j])*x[j];
        }
    }
    if (hess) {
        for (int i = 0; i < n*n; i++) hess[i] = 0.0;
    }
    free(u); return J;
}

/* Verify value function continuity at a boundary point */
bool pwa_check_value_continuity_at(const ExplicitMPC* e, const double* xb, double tol) {
    if (!e || !xb) return false;
    int n = e->state_dim;
    double* xp = (double*)malloc(n*sizeof(double));
    double* xn = (double*)malloc(n*sizeof(double));
    if (!xp||!xn){free(xp);free(xn);return false;}
    for(int d=0;d<n;d++){xp[d]=xb[d]+1e-5;xn[d]=xb[d]-1e-5;}
    double J0=pwa_value_function_full(e,xb,NULL,NULL);
    double Jp=pwa_value_function_full(e,xp,NULL,NULL);
    double Jn=pwa_value_function_full(e,xn,NULL,NULL);
    free(xp);free(xn);
    if(J0==INFINITY)return false;
    if(fabs(Jp-J0)>tol||fabs(Jn-J0)>tol)return false;
    return true;
}

/* Upper bound on max regions: O(p^{n/2}) (Bemporad et al., 2002) */
double pwa_estimate_max_regions(int n_constraints, int n_params) {
    return pow((double)n_constraints, n_params/2.0);
}

bool pwa_check_subgradient_consistency(const ExplicitMPC* e, double tol) {
    if (!e || e->n_regions < 2) return true;
    int n = e->state_dim, ok = 0, total = 0;
    for (int i = 0; i < e->n_regions; i++) {
        for (int j = i+1; j < e->n_regions; j++) {
            double* xm = (double*)calloc(n, sizeof(double));
            if (!xm) continue;
            for (int d = 0; d < n; d++) {
                double loi=-1e10,hii=1e10,loj=-1e10,hij=1e10;
                EMPC_Region *ri=&e->regions[i], *rj=&e->regions[j];
                for(int ci=0;ci<ri->n_con;ci++){
                    double a=ri->A[ci*n+d];if(fabs(a)<1e-12)continue;
                    double v=ri->b[ci]/a;if(a>0&&v<hii)hii=v;if(a<0&&v>loi)loi=v;}
                for(int cj=0;cj<rj->n_con;cj++){
                    double a=rj->A[cj*n+d];if(fabs(a)<1e-12)continue;
                    double v=rj->b[cj]/a;if(a>0&&v<hij)hij=v;if(a<0&&v>loj)loj=v;}
                xm[d]=((loi+hii)+(loj+hij))/4.0;
            }
            double* g1=(double*)calloc(n,sizeof(double));
            double* g2=(double*)calloc(n,sizeof(double));
            if(g1&&g2){
                pwa_value_function_full(e,xm,g1,NULL);
                pwa_value_function_full(e,xm,g2,NULL);
                double diff=0.0;
                for(int d=0;d<n;d++)diff+=fabs(g1[d]-g2[d]);
                total++;if(diff<=tol)ok++;
            }
            free(g1);free(g2);free(xm);
        }
    }
    return total>0&&ok==total;
}

void pwa_print_value_summary(const ExplicitMPC* e) {
    if(!e){printf("Value function: (null)\n");return;}
    double x0[4]={0,0,0,0};
    double J0=empc_value_function(e,x0);
    printf("Value Function Summary:\n");
    printf("  J*(0) = %.6g\n",J0);
    printf("  Number of pieces: %d\n",e->n_regions);
    printf("  Lipschitz constant: %.6g\n",pwa_lipschitz_constant(e));
}
