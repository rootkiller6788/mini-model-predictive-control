/* explicit_mpc.c helpers */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "explicit_mpc.h"

static double vec_dot(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static void mat_vec_mul(const double* M, const double* v, double* out, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        out[i] = 0.0;
        for (int j = 0; j < cols; j++) out[i] += M[i * cols + j] * v[j];
    }
}

static void vec_add(const double* a, const double* b, double* out, int n) {
    for (int i = 0; i < n; i++) out[i] = a[i] + b[i];
}

static void vec_sub(const double* a, const double* b, double* out, int n) {
    for (int i = 0; i < n; i++) out[i] = a[i] - b[i];
}

static double vec_norm(const double* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    return sqrt(s);
}

static int gauss_solve(double* A, double* b, int n) {
    for (int col = 0; col < n; col++) {
        int max_row = col;
        double max_val = fabs(A[col * n + col]);
        for (int row = col + 1; row < n; row++) {
            double val = fabs(A[row * n + col]);
            if (val > max_val) { max_val = val; max_row = row; }
        }
        if (max_val < 1e-12) return -1;
        if (max_row != col) {
            for (int j = col; j < n; j++) {
                double tmp = A[col * n + j];
                A[col * n + j] = A[max_row * n + j];
                A[max_row * n + j] = tmp;
            }
            double tmp = b[col]; b[col] = b[max_row]; b[max_row] = tmp;
        }
        for (int row = col + 1; row < n; row++) {
            double factor = A[row * n + col] / A[col * n + col];
            A[row * n + col] = 0.0;
            for (int j = col + 1; j < n; j++)
                A[row * n + j] -= factor * A[col * n + j];
            b[row] -= factor * b[col];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++) b[i] -= A[i * n + j] * b[j];
        b[i] /= A[i * n + i];
    }
    return 0;
}

static int cholesky_decomp(double* A, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = A[i * n + j];
            for (int k = 0; k < j; k++) sum -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (sum <= 1e-12) return -1;
                A[i * n + i] = sqrt(sum);
            } else {
                A[i * n + j] = sum / A[j * n + j];
                A[j * n + i] = A[i * n + j];
            }
        }
    }
    return 0;
}

static void cholesky_solve(const double* L_m, const double* b, double* x, int n) {
    double* y = (double*)malloc(n * sizeof(double));
    if (!y) return;
    for (int i = 0; i < n; i++) {
        y[i] = b[i];
        for (int j = 0; j < i; j++) y[i] -= L_m[i * n + j] * y[j];
        y[i] /= L_m[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        x[i] = y[i];
        for (int j = i + 1; j < n; j++) x[i] -= L_m[j * n + i] * x[j];
        x[i] /= L_m[i * n + i];
    }
    free(y);
}

static int mat_inv_cholesky(const double* A, double* A_inv, int n) {
    double* Lm = (double*)malloc(n * n * sizeof(double));
    double* bv = (double*)calloc(n, sizeof(double));
    double* xv = (double*)malloc(n * sizeof(double));
    if (!Lm || !bv || !xv) { free(Lm); free(bv); free(xv); return -1; }
    memcpy(Lm, A, n * n * sizeof(double));
    if (cholesky_decomp(Lm, n) != 0) { free(Lm); free(bv); free(xv); return -1; }
    for (int col = 0; col < n; col++) {
        for (int i = 0; i < n; i++) bv[i] = 0.0;
        bv[col] = 1.0;
        cholesky_solve(Lm, bv, xv, n);
        for (int i = 0; i < n; i++) A_inv[i * n + col] = xv[i];
    }
    free(Lm); free(bv); free(xv);
    return 0;
}

static int mat_inv_general(const double* A, double* A_inv, int n) {
    int n2 = 2 * n;
    double* aug = (double*)malloc(n * n2 * sizeof(double));
    if (!aug) return -1;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) aug[i * n2 + j] = A[i * n + j];
        for (int j = 0; j < n; j++) aug[i * n2 + n + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int col = 0; col < n; col++) {
        int max_row = col;
        double max_val = fabs(aug[col * n2 + col]);
        for (int row = col + 1; row < n; row++) {
            double val = fabs(aug[row * n2 + col]);
            if (val > max_val) { max_val = val; max_row = row; }
        }
        if (max_val < 1e-12) { free(aug); return -1; }
        if (max_row != col)
            for (int j = 0; j < n2; j++) {
                double t = aug[col * n2 + j];
                aug[col * n2 + j] = aug[max_row * n2 + j];
                aug[max_row * n2 + j] = t;
            }
        double piv = aug[col * n2 + col];
        for (int j = 0; j < n2; j++) aug[col * n2 + j] /= piv;
        for (int row = 0; row < n; row++) {
            if (row == col) continue;
            double fac = aug[row * n2 + col];
            for (int j = 0; j < n2; j++) aug[row * n2 + j] -= fac * aug[col * n2 + j];
        }
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            A_inv[i * n + j] = aug[i * n2 + n + j];
    free(aug);
    return 0;
}

/* ===== L5: EMPC Construction ===== */

ExplicitMPC* empc_create(int state_dim, int input_dim, int horizon) {
    if (state_dim <= 0 || input_dim <= 0 || horizon <= 0) return NULL;
    ExplicitMPC* empc = (ExplicitMPC*)calloc(1, sizeof(ExplicitMPC));
    if (!empc) return NULL;
    empc->state_dim = state_dim; empc->input_dim = input_dim;
    empc->horizon = horizon; empc->capacity = 16; empc->n_regions = 0;
    empc->regions = (EMPC_Region*)calloc(empc->capacity, sizeof(EMPC_Region));
    if (!empc->regions) { free(empc); return NULL; }
    int nn = state_dim * state_dim, mm = input_dim * input_dim;
    empc->Q = (double*)calloc(nn, sizeof(double));
    empc->R = (double*)calloc(mm, sizeof(double));
    empc->P = (double*)calloc(nn, sizeof(double));
    if (!empc->Q || !empc->R || !empc->P) { empc_free(empc); return NULL; }
    empc->x_min = (double*)malloc(state_dim * sizeof(double));
    empc->x_max = (double*)malloc(state_dim * sizeof(double));
    empc->u_min = (double*)malloc(input_dim * sizeof(double));
    empc->u_max = (double*)malloc(input_dim * sizeof(double));
    if (!empc->x_min || !empc->x_max || !empc->u_min || !empc->u_max) { empc_free(empc); return NULL; }
    for (int i = 0; i < state_dim; i++) { empc->x_min[i] = -1e10; empc->x_max[i] = 1e10; }
    for (int i = 0; i < input_dim; i++) { empc->u_min[i] = -1e10; empc->u_max[i] = 1e10; }
    empc->feasible_volume = 0.0; empc->chebyshev_radius = 0.0;
    return empc;
}

void empc_free(ExplicitMPC* empc) {
    if (!empc) return;
    for (int i = 0; i < empc->n_regions; i++) {
        EMPC_Region* r = &empc->regions[i];
        free(r->A); free(r->b); free(r->control_law.K); free(r->control_law.c);
        free(r->cost_quadratic); free(r->cost_linear);
        free(r->neighbors); free(r->shared_facets);
    }
    free(empc->regions); free(empc->Q); free(empc->R); free(empc->P);
    free(empc->x_min); free(empc->x_max); free(empc->u_min); free(empc->u_max);
    free(empc);
}

void empc_set_weights(ExplicitMPC* e, const double* Q, const double* R, const double* P) {
    if (!e) return;
    int nn = e->state_dim * e->state_dim, mm = e->input_dim * e->input_dim;
    if (Q) memcpy(e->Q, Q, nn * sizeof(double));
    if (R) memcpy(e->R, R, mm * sizeof(double));
    if (P) memcpy(e->P, P, nn * sizeof(double));
}

void empc_set_state_bounds(ExplicitMPC* e, const double* xmin, const double* xmax) {
    if (!e) return;
    if (xmin) memcpy(e->x_min, xmin, e->state_dim * sizeof(double));
    if (xmax) memcpy(e->x_max, xmax, e->state_dim * sizeof(double));
}

void empc_set_input_bounds(ExplicitMPC* e, const double* umin, const double* umax) {
    if (!e) return;
    if (umin) memcpy(e->u_min, umin, e->input_dim * sizeof(double));
    if (umax) memcpy(e->u_max, umax, e->input_dim * sizeof(double));
}

static void empc_grow_regions(ExplicitMPC* e) {
    int nc = e->capacity * 2;
    EMPC_Region* nr = (EMPC_Region*)realloc(e->regions, nc * sizeof(EMPC_Region));
    if (!nr) return;
    memset(nr + e->capacity, 0, e->capacity * sizeof(EMPC_Region));
    e->regions = nr; e->capacity = nc;
}

int empc_add_region(ExplicitMPC* e, const double* A, const double* b,
                    int nc, const double* K, const double* c) {
    if (!e || !A || !b || !K || !c || nc <= 0) return -1;
    if (e->n_regions >= e->capacity) empc_grow_regions(e);
    int id = e->n_regions;
    EMPC_Region* r = &e->regions[id];
    r->id = id; r->n_con = nc; r->n_dim = e->state_dim;
    int Asz = nc * e->state_dim;
    r->A = (double*)malloc(Asz * sizeof(double));
    if (!r->A) return -1;
    memcpy(r->A, A, Asz * sizeof(double));
    r->b = (double*)malloc(nc * sizeof(double));
    if (!r->b) { free(r->A); return -1; }
    memcpy(r->b, b, nc * sizeof(double));
    int Ksz = e->input_dim * e->state_dim;
    r->control_law.K = (double*)malloc(Ksz * sizeof(double));
    r->control_law.c = (double*)malloc(e->input_dim * sizeof(double));
    if (!r->control_law.K || !r->control_law.c) {
        free(r->A); free(r->b); free(r->control_law.K); free(r->control_law.c);
        return -1;
    }
    memcpy(r->control_law.K, K, Ksz * sizeof(double));
    memcpy(r->control_law.c, c, e->input_dim * sizeof(double));
    r->control_law.m = e->input_dim; r->control_law.n = e->state_dim;
    int nn = e->state_dim * e->state_dim;
    r->cost_quadratic = (double*)calloc(nn, sizeof(double));
    r->cost_linear = (double*)calloc(e->state_dim, sizeof(double));
    if (!r->cost_quadratic || !r->cost_linear) {
        free(r->A); free(r->b); free(r->control_law.K); free(r->control_law.c);
        free(r->cost_quadratic); free(r->cost_linear);
        return -1;
    }
    r->is_explored = false; r->neighbors = NULL;
    r->shared_facets = NULL; r->n_neighbors = 0;
    e->n_regions++;
    return id;
}

int empc_find_region(const ExplicitMPC* e, const double* x) {
    if (!e || !x) return -1;
    const double tol = 1e-9;
    for (int i = 0; i < e->n_regions; i++) {
        const EMPC_Region* r = &e->regions[i];
        bool inside = true;
        for (int j = 0; j < r->n_con && inside; j++) {
            double lhs = vec_dot(&r->A[j * r->n_dim], x, r->n_dim);
            if (lhs > r->b[j] + tol) inside = false;
        }
        if (inside) return i;
    }
    return -1;
}

int empc_evaluate(const ExplicitMPC* e, const double* x, double* u) {
    if (!e || !x || !u) return -1;
    int rid = empc_find_region(e, x);
    if (rid < 0) return -1;
    const EMPC_Region* r = &e->regions[rid];
    mat_vec_mul(r->control_law.K, x, u, r->control_law.m, r->control_law.n);
    for (int i = 0; i < r->control_law.m; i++) u[i] += r->control_law.c[i];
    return 0;
}

bool empc_check_constraint_violation(const EMPC_SimState* s, const ExplicitMPC* e) {
    if (!s || !e) return true;
    int nv=0, n=e->state_dim, m=e->input_dim;
    for (int k=0; k<=s->iteration && k<=s->max_steps; k++) {
        const double* xk=&s->x_trajectory[k*n];
        for (int i=0; i<n; i++) if (xk[i]<e->x_min[i]-1e-6 || xk[i]>e->x_max[i]+1e-6) nv++;
        if (k<s->iteration) {
            const double* uk=&s->u_trajectory[k*m];
            for (int i=0; i<m; i++) if (uk[i]<e->u_min[i]-1e-6 || uk[i]>e->u_max[i]+1e-6) nv++;
        }
    }
    return nv>0;
}

double empc_total_cost(const EMPC_SimState* s) { return s?s->cost:INFINITY; }

bool empc_verify_partition(const ExplicitMPC* e) {
    if (!e||e->n_regions==0) return false;
    int n=e->state_dim;
    double* pt=(double*)malloc(n*sizeof(double));
    if (!pt) return false;
    for (int i=0; i<e->n_regions; i++) {
        EMPC_Region* r=&e->regions[i];
        for (int d=0; d<n; d++) {
            double lo=-1e10, hi=1e10;
            for (int j=0; j<r->n_con; j++) {
                double ad=r->A[j*n+d]; if (fabs(ad)<1e-12) continue;
                double v=r->b[j]/ad;
                if (ad>0) { if (v<hi) hi=v; } else { if (v>lo) lo=v; }
            }
            if (lo>hi+1e-6) { free(pt); return false; }
            pt[d]=(lo+hi)/2.0;
        }
    }
    free(pt); return true;
}

bool empc_check_continuity(const ExplicitMPC* e, double tol) {
    if (!e||e->n_regions<2) return true;
    int n=e->state_dim, m=e->input_dim;
    for (int i=0; i<e->n_regions; i++) {
        for (int j=i+1; j<e->n_regions; j++) {
            EMPC_Region *ri=&e->regions[i], *rj=&e->regions[j];
            double *bp=(double*)calloc(n,sizeof(double));
            double *ui=(double*)calloc(m,sizeof(double));
            double *uj=(double*)calloc(m,sizeof(double));
            if (!bp||!ui||!uj) { free(bp); free(ui); free(uj); continue; }
            for (int d=0; d<n; d++) {
                double loi=-1e10,hii=1e10,loj=-1e10,hij=1e10;
                for (int ci=0; ci<ri->n_con; ci++) {
                    double a=ri->A[ci*n+d]; if(fabs(a)<1e-12) continue;
                    double v=ri->b[ci]/a;
                    if(a>0&&v<hii)hii=v; if(a<0&&v>loi)loi=v;
                }
                for (int cj=0; cj<rj->n_con; cj++) {
                    double a=rj->A[cj*n+d]; if(fabs(a)<1e-12) continue;
                    double v=rj->b[cj]/a;
                    if(a>0&&v<hij)hij=v; if(a<0&&v>loj)loj=v;
                }
                bp[d]=((loi+hii)+(loj+hij))/4.0;
            }
            mat_vec_mul(ri->control_law.K,bp,ui,m,n);
            for(int k=0;k<m;k++)ui[k]+=ri->control_law.c[k];
            mat_vec_mul(rj->control_law.K,bp,uj,m,n);
            for(int k=0;k<m;k++)uj[k]+=rj->control_law.c[k];
            double md=0.0;
            for(int k=0;k<m;k++){double dk=fabs(ui[k]-uj[k]);if(dk>md)md=dk;}
            free(bp);free(ui);free(uj);
            if(md>tol)return false;
        }
    }
    return true;
}

bool empc_check_optimality(const ExplicitMPC* e, const LTI_System* sys, const double* x, double tol) {
    if(!e||!sys||!x)return false;
    int m=e->input_dim,n=e->state_dim;
    double* us=(double*)malloc(m*sizeof(double));
    if(!us)return false;
    if(empc_evaluate(e,x,us)<0){free(us);return false;}
    double Js=0.0;
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)Js+=x[i]*e->Q[i*n+j]*x[j];
    for(int i=0;i<m;i++)for(int j=0;j<m;j++)Js+=us[i]*e->R[i*m+j]*us[j];
    double* up=(double*)malloc(m*sizeof(double));
    if(!up){free(us);return false;}
    bool opt=true; double eps=1e-4;
    for(int d=0;d<m&&opt;d++){
        memcpy(up,us,m*sizeof(double));up[d]+=eps;
        bool feas=true;
        for(int i=0;i<m;i++)if(up[i]<e->u_min[i]||up[i]>e->u_max[i])feas=false;
        if(!feas)continue;
        double Jp=0.0;
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)Jp+=x[i]*e->Q[i*n+j]*x[j];
        for(int i=0;i<m;i++)for(int j=0;j<m;j++)Jp+=up[i]*e->R[i*m+j]*up[j];
        if(Jp+tol<Js)opt=false;
    }
    free(us);free(up);return opt;
}

double empc_value_function(const ExplicitMPC* e, const double* x) {
    if(!e||!x)return INFINITY;
    int rid=empc_find_region(e,x);
    if(rid<0)return INFINITY;
    EMPC_Region* r=&e->regions[rid];
    int n=e->state_dim,m=e->input_dim;
    double* u=(double*)malloc(m*sizeof(double));
    if(!u)return INFINITY;
    mat_vec_mul(r->control_law.K,x,u,m,n);
    for(int i=0;i<m;i++)u[i]+=r->control_law.c[i];
    double J=0.0;
    for(int i=0;i<n;i++)for(int j=0;j<n;j++)
        J+=x[i]*(e->Q[i*n+j]+e->P[i*n+j])*x[j];
    for(int i=0;i<m;i++)for(int j=0;j<m;j++)
        J+=u[i]*e->R[i*m+j]*u[j];
    free(u);return J;
}


void empc_print_solution(const ExplicitMPC* e) {
    if (!e) { printf("ExplicitMPC: (null)\n"); return; }
    printf("============================================================\n");
    printf("  Explicit MPC Solution Summary\n");
    printf("============================================================\n");
    printf("  State dimension:    %d\n", e->state_dim);
    printf("  Input dimension:    %d\n", e->input_dim);
    printf("  Horizon:            %d\n", e->horizon);
    printf("  Number of regions:  %d\n", e->n_regions);
    printf("  Feasible volume:    %.6g\n", e->feasible_volume);
    printf("  Chebyshev radius:   %.6g\n", e->chebyshev_radius);
    printf("------------------------------------------------------------\n");
    for (int i = 0; i < e->n_regions; i++) {
        EMPC_Region* r = &e->regions[i];
        printf("  Region %d: %d constraints\n", i, r->n_con);
        printf("    Gain K (%dx%d):\n", e->input_dim, e->state_dim);
        for (int mi = 0; mi < e->input_dim; mi++) {
            printf("      [");
            for (int nj = 0; nj < e->state_dim; nj++)
                printf(" %8.4f", r->control_law.K[mi * e->state_dim + nj]);
            printf(" ]\n");
        }
        printf("    Affine c: [");
        for (int mi = 0; mi < e->input_dim; mi++) printf(" %8.4f", r->control_law.c[mi]);
        printf(" ]\n");
    }
    printf("============================================================\n");
}

void empc_print_simulation(const EMPC_SimState* s) {
    if (!s) { printf("Simulation: (null)\n"); return; }
    printf("============================================================\n");
    printf("  Simulation: %d steps, cost=%.6g, region=%d\n",
           s->iteration, s->cost, s->active_region);
    printf("  %-6s  %-10s %-10s  %-10s  %-6s\n", "Step", "x[0]", "x[1]", "u[0]", "Region");
    for (int k = 0; k <= s->iteration && k <= s->max_steps; k++) {
        printf("  %-6d  %10.4f %10.4f",
               k, s->x_trajectory[k * 2], s->x_trajectory[k * 2 + 1]);
        if (k < s->iteration) printf("  %10.4f", s->u_trajectory[k]);
        else printf("  %10s", "--");
        printf("  %-6d\n", s->region_trajectory[k]);
    }
    printf("============================================================\n");
}
void empc_compute_feasibility_metrics(ExplicitMPC* empc) {
    if (!empc || empc->n_regions == 0) return;
    int n = empc->state_dim;
    double* xmin = (double*)malloc(n * sizeof(double));
    double* xmax = (double*)malloc(n * sizeof(double));
    if (!xmin || !xmax) { free(xmin); free(xmax); return; }
    for (int d = 0; d < n; d++) { xmin[d] = 1e10; xmax[d] = -1e10; }
    for (int i = 0; i < empc->n_regions; i++) {
        EMPC_Region* r = &empc->regions[i];
        for (int d = 0; d < n; d++) {
            double lo = -1e10, hi = 1e10;
            for (int j = 0; j < r->n_con; j++) {
                double a_d = r->A[j * n + d];
                if (fabs(a_d) < 1e-12) continue;
                double val = r->b[j] / a_d;
                if (a_d > 0) { if (val < hi) hi = val; }
                else { if (val > lo) lo = val; }
            }
            if (lo < xmin[d]) xmin[d] = lo;
            if (hi > xmax[d]) xmax[d] = hi;
        }
    }
    int samples = 10000, inside = 0;
    for (int s = 0; s < samples; s++) {
        double* xs = (double*)malloc(n * sizeof(double));
        if (!xs) continue;
        for (int d = 0; d < n; d++) {
            double range = xmax[d] - xmin[d];
            xs[d] = xmin[d] + range * ((double)rand() / RAND_MAX);
        }
        if (empc_find_region(empc, xs) >= 0) inside++;
        free(xs);
    }
    double bbv = 1.0;
    for (int d = 0; d < n; d++) bbv *= (xmax[d] - xmin[d]);
    empc->feasible_volume = bbv * inside / samples;
    empc->chebyshev_radius = 1e10;
    for (int i = 0; i < empc->n_regions; i++) {
        EMPC_Region* r = &empc->regions[i];
        double ri = 1e10;
        for (int j = 0; j < r->n_con; j++) {
            double na = vec_norm(&r->A[j * n], n);
            if (na < 1e-12) continue;
            double d = r->b[j] / na;
            if (d < ri) ri = d;
        }
        if (ri < empc->chebyshev_radius) empc->chebyshev_radius = ri;
    }
    free(xmin); free(xmax);
}

LTI_System* lti_create(int n, int m, double Ts) {
    if (n <= 0 || m <= 0) return NULL;
    LTI_System* s = (LTI_System*)calloc(1, sizeof(LTI_System));
    if (!s) return NULL;
    s->n = n; s->m = m; s->Ts = Ts;
    s->A = (double*)calloc(n * n, sizeof(double));
    s->B = (double*)calloc(n * m, sizeof(double));
    if (!s->A || !s->B) { lti_free(s); return NULL; }
    return s;
}

void lti_free(LTI_System* s) { if (s) { free(s->A); free(s->B); free(s); } }

void lti_set_dynamics(LTI_System* s, const double* A, const double* B) {
    if (!s) return;
    if (A) memcpy(s->A, A, s->n * s->n * sizeof(double));
    if (B) memcpy(s->B, B, s->n * s->m * sizeof(double));
}

EMPC_SimState* empc_sim_create(int n, int m, int max_steps) {
    if (n <= 0 || m <= 0 || max_steps <= 0) return NULL;
    EMPC_SimState* s = (EMPC_SimState*)calloc(1, sizeof(EMPC_SimState));
    if (!s) return NULL;
    s->x = (double*)calloc(n, sizeof(double));
    s->u = (double*)calloc(m, sizeof(double));
    s->x_ref = (double*)calloc(n, sizeof(double));
    s->u_ref = (double*)calloc(m, sizeof(double));
    s->x_trajectory = (double*)calloc(n * (max_steps + 1), sizeof(double));
    s->u_trajectory = (double*)calloc(m * max_steps, sizeof(double));
    s->region_trajectory = (int*)malloc((max_steps + 1) * sizeof(int));
    if (!s->x || !s->u || !s->x_trajectory || !s->u_trajectory || !s->region_trajectory) {
        empc_sim_free(s); return NULL;
    }
    s->max_steps = max_steps; s->traj_count = 0;
    s->active_region = -1; s->iteration = 0; s->cost = 0.0;
    return s;
}
void empc_sim_free(EMPC_SimState* s) {
    if (!s) return;
    free(s->x); free(s->u); free(s->x_ref); free(s->u_ref);
    free(s->x_trajectory); free(s->u_trajectory); free(s->region_trajectory);
    free(s);
}

void empc_sim_init(EMPC_SimState* s, const double* x0) {
    if (!s || !x0) return;
    s->iteration = 0; s->cost = 0.0; s->active_region = -1; s->traj_count = 0;
}

int empc_sim_step(EMPC_SimState* s, const ExplicitMPC* e, const LTI_System* sys) {
    if (!s || !e || !sys) return -1;
    if (empc_evaluate(e, s->x, s->u) < 0) return -1;
    s->active_region = empc_find_region(e, s->x);
    for (int i = 0; i < e->input_dim; i++) {
        if (s->u[i] < e->u_min[i]) s->u[i] = e->u_min[i];
        if (s->u[i] > e->u_max[i]) s->u[i] = e->u_max[i];
    }
    int n = e->state_dim, m = e->input_dim, step = s->iteration;
    memcpy(&s->x_trajectory[step * n], s->x, n * sizeof(double));
    memcpy(&s->u_trajectory[step * m], s->u, m * sizeof(double));
    s->region_trajectory[step] = s->active_region;
    double xQx = 0.0, uRu = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) xQx += s->x[i] * e->Q[i * n + j] * s->x[j];
    for (int i = 0; i < m; i++)
        for (int j = 0; j < m; j++) uRu += s->u[i] * e->R[i * m + j] * s->u[j];
    s->cost += (xQx + uRu);
    double* xn = (double*)malloc(n * sizeof(double));
    double* ax = (double*)calloc(n, sizeof(double));
    double* bu = (double*)calloc(n, sizeof(double));
    if (!xn || !ax || !bu) { free(xn); free(ax); free(bu); return -1; }
    mat_vec_mul(sys->A, s->x, ax, n, n);
    mat_vec_mul(sys->B, s->u, bu, n, m);
    vec_add(ax, bu, xn, n);
    memcpy(s->x, xn, n * sizeof(double));
    s->iteration++; free(xn); free(ax); free(bu);
    s->traj_count = s->iteration;
    return 0;
}

void empc_sim_run(EMPC_SimState* s, const ExplicitMPC* e, const LTI_System* sys, int steps) {
    if (!s || !e || !sys || steps <= 0) return;
    int n = e->state_dim;
    memcpy(&s->x_trajectory[0], s->x, n * sizeof(double));
    s->region_trajectory[0] = empc_find_region(e, s->x);
    s->traj_count = 0;
    for (int k = 0; k < steps; k++) {
        if (empc_sim_step(s, e, sys) < 0) break;
        if (s->iteration >= s->max_steps) break;
    }
}

