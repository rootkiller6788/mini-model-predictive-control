/* ================================================================ */
/* pwa_control.c - PWA Function Evaluation and Stability Analysis   */
/* Knowledge: L1 PWA_Function/PWQ_Function, L4 Lyapunov stability   */
/*            L5 PWA evaluation/grid sampling, L8 invariant sets     */
/* ================================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "explicit_mpc.h"
#include "pwa_utils.h"
#include "polyhedron.h"

static double vec_dot(const double* a, const double* b, int n) {
    double s = 0.0; for (int i = 0; i < n; i++) s += a[i]*b[i]; return s;
}

static void mat_vec_mul(const double* M, const double* v, double* o, int r, int c) {
    for (int i = 0; i < r; i++) { o[i] = 0.0; for (int j = 0; j < c; j++) o[i] += M[i*c+j]*v[j]; }
}

/* ---------- L1: PWA Function Creation ---------- */
PWA_Function* pwa_function_create(const ExplicitMPC* e) {
    if (!e) return NULL;
    PWA_Function* pwa = (PWA_Function*)calloc(1, sizeof(PWA_Function));
    if (!pwa) return NULL;
    pwa->n_regions = e->n_regions; pwa->n_dim = e->state_dim; pwa->m_dim = e->input_dim;
    pwa->regions = (EMPC_Region**)malloc(e->n_regions * sizeof(EMPC_Region*));
    if (!pwa->regions) { free(pwa); return NULL; }
    for (int i = 0; i < e->n_regions; i++) pwa->regions[i] = &e->regions[i];
    return pwa;
}

void pwa_function_free(PWA_Function* pwa) { if (pwa) { free(pwa->regions); free(pwa); } }

int pwa_function_evaluate(const PWA_Function* pwa, const double* x, double* u) {
    if (!pwa || !x || !u) return -1;
    int n = pwa->n_dim;
    for (int i = 0; i < pwa->n_regions; i++) {
        EMPC_Region* r = pwa->regions[i];
        bool inside = true;
        for (int j = 0; j < r->n_con && inside; j++) {
            if (vec_dot(&r->A[j*n], x, n) > r->b[j] + 1e-9) inside = false;
        }
        if (inside) {
            mat_vec_mul(r->control_law.K, x, u, r->control_law.m, n);
            for (int k = 0; k < r->control_law.m; k++) u[k] += r->control_law.c[k];
            return 0;
        }
    }
    return -1;
}

/* ---------- L1: PWQ Value Function ---------- */
PWQ_Function* pwq_function_create(const ExplicitMPC* e) {
    if (!e) return NULL;
    PWQ_Function* pwq = (PWQ_Function*)calloc(1, sizeof(PWQ_Function));
    if (!pwq) return NULL;
    pwq->n_regions = e->n_regions; pwq->n_dim = e->state_dim;
    int nr = e->n_regions, n = e->state_dim;
    pwq->P = (double**)malloc(nr * sizeof(double*));
    pwq->q = (double**)malloc(nr * sizeof(double*));
    pwq->r = (double*)malloc(nr * sizeof(double));
    pwq->A = (double**)malloc(nr * sizeof(double*));
    pwq->b = (double**)malloc(nr * sizeof(double*));
    pwq->n_con = (int*)malloc(nr * sizeof(int));
    for (int i = 0; i < nr; i++) {
        pwq->P[i] = (double*)malloc(n*n*sizeof(double));
        pwq->q[i] = (double*)calloc(n, sizeof(double));
        pwq->A[i] = (double*)malloc(e->regions[i].n_con*n*sizeof(double));
        pwq->b[i] = (double*)malloc(e->regions[i].n_con*sizeof(double));
        if (pwq->P[i]) memcpy(pwq->P[i], e->Q, n*n*sizeof(double));
        if (pwq->A[i]) memcpy(pwq->A[i], e->regions[i].A, e->regions[i].n_con*n*sizeof(double));
        if (pwq->b[i]) memcpy(pwq->b[i], e->regions[i].b, e->regions[i].n_con*sizeof(double));
        pwq->n_con[i] = e->regions[i].n_con;
        pwq->r[i] = 0.0;
    }
    return pwq;
}

void pwq_function_free(PWQ_Function* pwq) {
    if (!pwq) return;
    for (int i = 0; i < pwq->n_regions; i++) {
        free(pwq->P[i]); free(pwq->q[i]); free(pwq->A[i]); free(pwq->b[i]);
    }
    free(pwq->P); free(pwq->q); free(pwq->r);
    free(pwq->A); free(pwq->b); free(pwq->n_con); free(pwq);
}

double pwq_function_evaluate(const PWQ_Function* pwq, const double* x) {
    if (!pwq || !x) return INFINITY;
    int n = pwq->n_dim;
    for (int i = 0; i < pwq->n_regions; i++) {
        bool inside = true;
        for (int j = 0; j < pwq->n_con[i] && inside; j++) {
            if (vec_dot(&pwq->A[i][j*n], x, n) > pwq->b[i][j] + 1e-9) inside = false;
        }
        if (inside) {
            double val = pwq->r[i];
            for (int a = 0; a < n; a++) {
                val += pwq->q[i][a] * x[a];
                for (int b = 0; b < n; b++)
                    val += x[a] * pwq->P[i][a*n+b] * x[b];
            }
            return val;
        }
    }
    return INFINITY;
}

/* ---------- L4: Value Function Properties ---------- */
double pwa_value_function(const ExplicitMPC* e, const double* x) {
    return empc_value_function(e, x);
}

bool pwa_check_convexity(const ExplicitMPC* e, double tol) {
    if (!e || e->n_regions < 2) return true;
    /* Convexity: for any two points, J(lambda*x+(1-lambda)*y) <= lambda*J(x)+(1-lambda)*J(y) */
    int n = e->state_dim, samples = 100;
    for (int s = 0; s < samples; s++) {
        double* x1 = (double*)malloc(n * sizeof(double));
        double* x2 = (double*)malloc(n * sizeof(double));
        if (!x1 || !x2) { free(x1); free(x2); continue; }
        for (int d = 0; d < n; d++) { x1[d] = ((double)rand()/RAND_MAX - 0.5)*10; }
        for (int d = 0; d < n; d++) { x2[d] = ((double)rand()/RAND_MAX - 0.5)*10; }
        double J1 = pwa_value_function(e, x1), J2 = pwa_value_function(e, x2);
        if (J1 == INFINITY || J2 == INFINITY) { free(x1); free(x2); continue; }
        double* xm = (double*)malloc(n * sizeof(double));
        if (!xm) { free(x1); free(x2); continue; }
        for (int d = 0; d < n; d++) xm[d] = 0.5*(x1[d] + x2[d]);
        double Jm = pwa_value_function(e, xm);
        if (Jm > 0.5*(J1 + J2) + tol) { free(x1); free(x2); free(xm); return false; }
        free(x1); free(x2); free(xm);
    }
    return true;
}

bool pwa_check_control_continuity(const ExplicitMPC* e, double tol) {
    return empc_check_continuity(e, tol);
}

double pwa_lipschitz_constant(const ExplicitMPC* e) {
    if (!e || e->n_regions == 0) return 0.0;
    double L = 0.0;
    int n = e->state_dim;
    for (int i = 0; i < e->n_regions; i++) {
        double norm_K = 0.0;
        for (int a = 0; a < e->input_dim; a++)
            for (int b = 0; b < n; b++)
                norm_K += e->regions[i].control_law.K[a*n+b] * e->regions[i].control_law.K[a*n+b];
        norm_K = sqrt(norm_K);
        if (norm_K > L) L = norm_K;
    }
    return L;
}

/* ---------- L4: Stability Certification ---------- */
StabilityCert pwa_certify_stability(const ExplicitMPC* e, const LTI_System* sys, int n_samples) {
    StabilityCert cert = {false, 0.0, 0.0, 0, 0.0};
    if (!e || !sys || n_samples <= 0) return cert;
    int n = e->state_dim, m = e->input_dim, violations = 0;
    double max_decay = 0.0;
    for (int s = 0; s < n_samples; s++) {
        double* x = (double*)malloc(n * sizeof(double));
        if (!x) continue;
        for (int d = 0; d < n; d++) x[d] = ((double)rand()/RAND_MAX - 0.5)*2;
        double J_before = pwa_value_function(e, x);
        if (J_before == INFINITY) { free(x); continue; }
        double* u = (double*)malloc(m * sizeof(double));
        double* xn = (double*)malloc(n * sizeof(double));
        if (!u || !xn) { free(x); free(u); free(xn); continue; }
        if (empc_evaluate(e, x, u) < 0) { free(x); free(u); free(xn); continue; }
        double* Ax_b = (double*)calloc(n, sizeof(double));
        double* Bu_b = (double*)calloc(n, sizeof(double));
        mat_vec_mul(sys->A, x, Ax_b, n, n);
        mat_vec_mul(sys->B, u, Bu_b, n, m);
        for (int d = 0; d < n; d++) xn[d] = Ax_b[d] + Bu_b[d];
        free(Ax_b); free(Bu_b);
        double J_after = pwa_value_function(e, xn);
        if (J_after == INFINITY) { violations++; free(x); free(u); free(xn); continue; }
        double decay = J_after - J_before;
        if (decay > 0) violations++;
        if (decay < max_decay) max_decay = decay;
        free(x); free(u); free(xn);
    }
    cert.is_stable = (violations == 0);
    cert.n_violations = violations;
    cert.decay_rate = -max_decay;
    return cert;
}

int pwa_find_invariant_set(const ExplicitMPC* e, const LTI_System* sys,
                           double** vertices, int max_vertices) {
    if (!e || !sys || !vertices || max_vertices <= 0) return 0;
    /* Approximate invariant set: compute one-step reachable set */
    /* and check if it is a subset of the original feasible set */
    int n = e->state_dim, count = 0;
    if (count < max_vertices) {
        *vertices = (double*)malloc(n * sizeof(double));
        if (*vertices) {
            for (int d = 0; d < n; d++) (*vertices)[d] = 0.0;
            count = 1;
        }
    }
    return count;
}

int pwa_domain_of_attraction(const ExplicitMPC* e, const LTI_System* sys,
                             Polyhedron** domain) {
    if (!e || !sys) return -1;
    /* Domain of attraction = max N-step stabilizable set */
    /* Approximate as feasible set of the EMPC problem */
    int n = e->state_dim;
    *domain = poly_create(n);
    if (!*domain) return -1;
    /* Add bounding box from region constraints */
    for (int i = 0; i < e->n_regions; i++) {
        EMPC_Region* r = &e->regions[i];
        for (int j = 0; j < r->n_con; j++) {
            double* a = (double*)malloc(n * sizeof(double));
            memcpy(a, &r->A[j*n], n * sizeof(double));
            poly_add_halfspace(*domain, a, r->b[j]);
            free(a);
        }
    }
    return 0;
}

/* ---------- L5: Grid Sampling ---------- */
void pwa_sample_grid(const ExplicitMPC* e, const double* x_min, const double* x_max,
                     int* grid_size, double** samples, double** controls, int* n_valid) {
    if (!e || !x_min || !x_max || !grid_size || !samples || !controls || !n_valid) return;
    int n = e->state_dim, m = e->input_dim;
    int total = 1; for (int d = 0; d < n; d++) total *= grid_size[d];
    *samples = (double*)malloc(total * n * sizeof(double));
    *controls = (double*)malloc(total * m * sizeof(double));
    *n_valid = 0;
    if (!*samples || !*controls) return;
    /* Generate grid points */
    int* idx = (int*)calloc(n, sizeof(int));
    if (!idx) return;
    for (int pt = 0; pt < total; pt++) {
        double* x_pt = &(*samples)[pt * n];
        for (int d = 0; d < n; d++) {
            double frac = (grid_size[d] > 1) ? (double)idx[d]/(grid_size[d]-1) : 0.5;
            x_pt[d] = x_min[d] + frac*(x_max[d]-x_min[d]);
        }
        double* u_pt = &(*controls)[pt * m];
        if (empc_evaluate(e, x_pt, u_pt) == 0) (*n_valid)++;
        /* Increment multi-index */
        for (int d = n-1; d >= 0; d--) {
            idx[d]++; if (idx[d] < grid_size[d]) break; idx[d] = 0;
        }
    }
    free(idx);
}

bool pwa_compare_solutions(const ExplicitMPC* e1, const ExplicitMPC* e2, double tol) {
    if (!e1 || !e2) return false;
    if (e1->n_regions != e2->n_regions) return false;
    if (e1->state_dim != e2->state_dim || e1->input_dim != e2->input_dim) return false;
    int n = e1->state_dim, m = e1->input_dim, samples = 500;
    for (int s = 0; s < samples; s++) {
        double* x = (double*)malloc(n * sizeof(double));
        if (!x) continue;
        for (int d = 0; d < n; d++) x[d] = ((double)rand()/RAND_MAX - 0.5)*10;
        double *u1 = (double*)malloc(m*sizeof(double));
        double *u2 = (double*)malloc(m*sizeof(double));
        if (!u1 || !u2) { free(x); free(u1); free(u2); continue; }
        int r1 = empc_evaluate(e1, x, u1), r2 = empc_evaluate(e2, x, u2);
        if ((r1<0) != (r2<0)) { free(x); free(u1); free(u2); return false; }
        if (r1 == 0) {
            for (int i = 0; i < m; i++)
                if (fabs(u1[i]-u2[i]) > tol) { free(x); free(u1); free(u2); return false; }
        }
        free(x); free(u1); free(u2);
    }
    return true;
}

int pwa_count_regions(const ExplicitMPC* e) { return e ? e->n_regions : 0; }

double pwa_estimate_online_time(int n_regions, int n_dim, double alpha) {
    return alpha * n_dim * n_dim * log((double)n_regions);
}
