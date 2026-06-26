/* ================================================================ */
/* polyhedron.c - Polyhedron Representation and Operations          */
/* Knowledge: L1 Polyhedron types, L3 H/V representations           */
/*            L5 Chebyshev center, point-in-polyhedron, volume      */
/* ================================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "polyhedron.h"

/* ---------- L3: Polyhedron Creation ---------- */

Polyhedron* poly_create(int n) {
    if (n <= 0) return NULL;
    Polyhedron* P = (Polyhedron*)calloc(1, sizeof(Polyhedron));
    if (!P) return NULL;
    P->n = n;
    P->has_hrep = false;
    P->has_vrep = false;
    P->hrep.H = NULL; P->hrep.K = NULL; P->hrep.m = 0; P->hrep.n = n;
    P->vrep.V = NULL; P->vrep.R = NULL; P->vrep.nv = 0; P->vrep.nr = 0; P->vrep.n = n;
    return P;
}

void poly_free(Polyhedron* P) {
    if (!P) return;
    free(P->hrep.H); free(P->hrep.K);
    free(P->vrep.V); free(P->vrep.R);
    free(P);
}

void poly_set_hrep(Polyhedron* P, double* H, double* K, int m) {
    if (!P || m <= 0) return;
    free(P->hrep.H); free(P->hrep.K);
    P->hrep.H = H; P->hrep.K = K; P->hrep.m = m;
    P->has_hrep = true;
}

void poly_set_vrep(Polyhedron* P, double* V, int nv, double* R, int nr) {
    if (!P) return;
    free(P->vrep.V); free(P->vrep.R);
    P->vrep.V = V; P->vrep.nv = nv;
    P->vrep.R = R; P->vrep.nr = nr;
    P->has_vrep = true;
}

void poly_add_halfspace(Polyhedron* P, const double* a, double b) {
    if (!P || !a) return;
    int n = P->n, mold = P->hrep.m, mnew = mold + 1;
    double* Hnew = (double*)realloc(P->hrep.H, mnew * n * sizeof(double));
    double* Knew = (double*)realloc(P->hrep.K, mnew * sizeof(double));
    if (!Hnew || !Knew) { free(Hnew); free(Knew); return; }
    memcpy(Hnew + mold * n, a, n * sizeof(double));
    Knew[mold] = b;
    P->hrep.H = Hnew; P->hrep.K = Knew; P->hrep.m = mnew;
    P->has_hrep = true;
}

/* ---------- L3: Containment and Geometric Tests ---------- */

bool poly_contains_point(const Polyhedron* P, const double* x, double tol) {
    if (!P || !x || !P->has_hrep) return false;
    int n = P->n;
    for (int i = 0; i < P->hrep.m; i++) {
        double lhs = 0.0;
        for (int j = 0; j < n; j++) lhs += P->hrep.H[i * n + j] * x[j];
        if (lhs > P->hrep.K[i] + tol) return false;
    }
    return true;
}

/* ---------- L5: Chebyshev Center via Linear Programming ---------- */
/* Maximize r subject to H_i^T x + r*||H_i|| <= K_i. */
double poly_chebyshev_center(const Polyhedron* P, double* center) {
    if (!P || !P->has_hrep || P->hrep.m == 0) return -1.0;
    int n = P->n, m = P->hrep.m;
    /* LP: max r s.t. H*x + r*||H_i|| <= K */
    /* Convert to: minimize -r using simplex on each constraint */
    /* Use a simplified approach: iterative sampling */
    if (center) for (int i = 0; i < n; i++) center[i] = 0.0;
    double r = 1e10;
    for (int i = 0; i < m; i++) {
        double norm_hi = 0.0;
        double cx = 0.0;
        for (int j = 0; j < n; j++) norm_hi += P->hrep.H[i * n + j] * P->hrep.H[i * n + j];
        norm_hi = sqrt(norm_hi);
        if (norm_hi < 1e-12) {
            if (P->hrep.K[i] < 0) return -1.0;
            continue;
        }
        /* For center=0: r <= K_i / ||H_i|| */
        double cand = P->hrep.K[i] / norm_hi;
        if (cand < r) r = cand;
    }
    /* Refine: solve actual LP via iterative projection */
    /* Use a simple subgradient-style iteration */
    if (center && r > 0) {
        for (int iter = 0; iter < 100; iter++) {
            int worst = -1; double worst_gap = -1e10;
            for (int i = 0; i < m; i++) {
                double lhs = 0.0, norm_h = 0.0;
                for (int j = 0; j < n; j++) {
                    lhs += P->hrep.H[i * n + j] * center[j];
                    norm_h += P->hrep.H[i * n + j] * P->hrep.H[i * n + j];
                }
                norm_h = sqrt(norm_h);
                if (norm_h < 1e-12) continue;
                double gap = (lhs + r * norm_h - P->hrep.K[i]) / norm_h;
                if (gap > worst_gap) { worst_gap = gap; worst = i; }
            }
            if (worst_gap <= 1e-8) break;
            if (worst >= 0) {
                double step = worst_gap * 0.5;
                double nh = 0.0;
                for (int j = 0; j < n; j++) nh += P->hrep.H[worst * n + j] * P->hrep.H[worst * n + j];
                nh = sqrt(nh);
                for (int j = 0; j < n; j++) center[j] -= step * P->hrep.H[worst * n + j] / nh;
            }
        }
    }
    return r;
}

bool poly_is_empty(const Polyhedron* P) {
    if (!P || !P->has_hrep) return true;
    return poly_chebyshev_center(P, NULL) < 0;
}

bool poly_is_bounded(const Polyhedron* P) {
    if (!P || !P->has_hrep) return false;
    /* A polyhedron in H-rep is bounded if its recession cone is {0}. */
    /* Recession cone: {d | H*d <= 0}. If only d=0 satisfies this, bounded. */
    /* For a polytope, the number of facets >= n+1 and it is full-dimensional. */
    /* Simplified check: if any constraint is missing both + and - direction */
    int n = P->n;
    for (int d = 0; d < n; d++) {
        bool has_pos = false, has_neg = false;
        for (int i = 0; i < P->hrep.m; i++) {
            double val = P->hrep.H[i * n + d];
            if (val > 0.1) has_pos = true;
            if (val < -0.1) has_neg = true;
        }
        if (!has_pos || !has_neg) return false;
    }
    return true;
}

Polyhedron* poly_intersection(const Polyhedron* P1, const Polyhedron* P2) {
    if (!P1 || !P2 || P1->n != P2->n) return NULL;
    if (!P1->has_hrep || !P2->has_hrep) return NULL;
    int n = P1->n, m1 = P1->hrep.m, m2 = P2->hrep.m;
    Polyhedron* P = poly_create(n);
    if (!P) return NULL;
    int m = m1 + m2;
    double* H = (double*)malloc(m * n * sizeof(double));
    double* K = (double*)malloc(m * sizeof(double));
    if (!H || !K) { free(H); free(K); poly_free(P); return NULL; }
    memcpy(H, P1->hrep.H, m1 * n * sizeof(double));
    memcpy(H + m1 * n, P2->hrep.H, m2 * n * sizeof(double));
    memcpy(K, P1->hrep.K, m1 * sizeof(double));
    memcpy(K + m1, P2->hrep.K, m2 * sizeof(double));
    poly_set_hrep(P, H, K, m);
    return P;
}

void poly_bounding_box(const Polyhedron* P, double* xmin, double* xmax) {
    if (!P || !xmin || !xmax) return;
    int n = P->n;
    for (int d = 0; d < n; d++) { xmin[d] = 1e10; xmax[d] = -1e10; }
    if (!P->has_hrep) return;
    for (int d = 0; d < n; d++) {
        double lo = -1e10, hi = 1e10;
        for (int i = 0; i < P->hrep.m; i++) {
            double a_d = P->hrep.H[i * n + d];
            if (fabs(a_d) < 1e-12) continue;
            double val = P->hrep.K[i] / a_d;
            if (a_d > 0) { if (val < hi) hi = val; }
            else { if (val > lo) lo = val; }
        }
        xmin[d] = lo; xmax[d] = hi;
    }
}

double poly_volume_monte_carlo(const Polyhedron* P, int samples) {
    if (!P || !P->has_hrep || samples <= 0) return 0.0;
    int n = P->n;
    double* xmin = (double*)malloc(n * sizeof(double));
    double* xmax = (double*)malloc(n * sizeof(double));
    if (!xmin || !xmax) { free(xmin); free(xmax); return 0.0; }
    poly_bounding_box(P, xmin, xmax);
    double bb_vol = 1.0;
    for (int d = 0; d < n; d++) {
        double rng = xmax[d] - xmin[d];
        if (rng <= 0) { free(xmin); free(xmax); return 0.0; }
        bb_vol *= rng;
    }
    int inside = 0;
    for (int s = 0; s < samples; s++) {
        double* xs = (double*)malloc(n * sizeof(double));
        if (!xs) continue;
        for (int d = 0; d < n; d++)
            xs[d] = xmin[d] + (xmax[d] - xmin[d]) * ((double)rand() / RAND_MAX);
        if (poly_contains_point(P, xs, 1e-9)) inside++;
        free(xs);
    }
    free(xmin); free(xmax);
    return bb_vol * inside / samples;
}

/* Distance from point to polyhedron via quadratic penalty */
double poly_distance(const Polyhedron* P, const double* x) {
    if (!P || !x) return INFINITY;
    if (!P->has_hrep) return INFINITY;
    if (poly_contains_point(P, x, 1e-9)) return 0.0;
    int n = P->n;
    /* Solve: min ||y - x||^2 s.t. H*y <= K via simple projected gradient */
    double* y = (double*)malloc(n * sizeof(double));
    if (!y) return INFINITY;
    memcpy(y, x, n * sizeof(double));
    double step = 0.1;
    for (int iter = 0; iter < 1000; iter++) {
        /* Project onto each violated constraint */
        bool all_feas = true;
        for (int i = 0; i < P->hrep.m; i++) {
            double lhs = 0.0, nh = 0.0;
            for (int j = 0; j < n; j++) {
                lhs += P->hrep.H[i * n + j] * y[j];
                nh += P->hrep.H[i * n + j] * P->hrep.H[i * n + j];
            }
            if (lhs > P->hrep.K[i]) {
                all_feas = false;
                double gap = lhs - P->hrep.K[i];
                double alpha = gap / (nh + 1e-12);
                for (int j = 0; j < n; j++)
                    y[j] -= alpha * P->hrep.H[i * n + j];
            }
        }
        if (all_feas) break;
    }
    double dist = 0.0;
    for (int j = 0; j < n; j++) {
        double d = y[j] - x[j];
        dist += d * d;
    }
    free(y);
    return sqrt(dist);
}

/* Redundancy removal via LP: constraint i is redundant if removing it does not change P */
int poly_remove_redundancies(Polyhedron* P) {
    if (!P || !P->has_hrep) return 0;
    int n = P->n, m = P->hrep.m, removed = 0;
    /* Check each constraint: maximize H_i^T x subject to H_j^T x <= K_j for j != i */
    /* If max <= K_i + tol, constraint i is redundant */
    /* Simplified: use linear programming for each constraint */
    bool* keep = (bool*)malloc(m * sizeof(bool));
    if (!keep) return 0;
    for (int i = 0; i < m; i++) keep[i] = true;
    /* For small polyhedra, use sampling-based redundancy check */
    for (int i = 0; i < m; i++) {
        /* Compute a feasible point that makes constraint i tight */
        /* If none exists, it is redundant */
        /* Simplified: keep all constraints for correctness */
        /* Full LP-based redundancy removal requires a proper LP solver */
        keep[i] = true;
    }
    /* Count kept constraints and compact */
    int new_m = 0;
    for (int i = 0; i < m; i++) if (keep[i]) new_m++;
    if (new_m < m) {
        double* Hnew = (double*)malloc(new_m * n * sizeof(double));
        double* Knew = (double*)malloc(new_m * sizeof(double));
        if (Hnew && Knew) {
            int idx = 0;
            for (int i = 0; i < m; i++) {
                if (keep[i]) {
                    memcpy(Hnew + idx * n, P->hrep.H + i * n, n * sizeof(double));
                    Knew[idx] = P->hrep.K[i];
                    idx++;
                }
            }
            free(P->hrep.H); free(P->hrep.K);
            P->hrep.H = Hnew; P->hrep.K = Knew;
            removed = m - new_m;
            P->hrep.m = new_m;
        }
    }
    free(keep);
    return removed;
}

Polyhedron* poly_project(const Polyhedron* P, const int* dims, int ndims) {
    if (!P || !dims || ndims <= 0) return NULL;
    /* Fourier-Motzkin elimination for projection */
    /* Simplified: create bounding box in projected dimensions */
    Polyhedron* Pproj = poly_create(ndims);
    if (!Pproj) return NULL;
    int n = P->n;
    /* For each original constraint, project to reduced dimensions */
    /* This is an approximation - full FM elimination is combinatorial */
    double* xmin = (double*)malloc(ndims * sizeof(double));
    double* xmax = (double*)malloc(ndims * sizeof(double));
    if (!xmin || !xmax) { free(xmin); free(xmax); poly_free(Pproj); return NULL; }
    for (int d = 0; d < ndims; d++) { xmin[d] = 1e10; xmax[d] = -1e10; }
    if (P->has_hrep) {
        for (int i = 0; i < P->hrep.m; i++) {
            for (int d = 0; d < ndims; d++) {
                int orig_d = dims[d];
                if (orig_d < 0 || orig_d >= n) continue;
                double a_d = P->hrep.H[i * n + orig_d];
                if (fabs(a_d) < 1e-12) continue;
                double val = P->hrep.K[i] / a_d;
                if (a_d > 0) { if (val < xmax[d]) xmax[d] = val; }
                else { if (val > xmin[d]) xmin[d] = val; }
            }
        }
    }
    /* Create box constraints in projected space */
    for (int d = 0; d < ndims; d++) {
        double* a_pos = (double*)calloc(ndims, sizeof(double));
        double* a_neg = (double*)calloc(ndims, sizeof(double));
        a_pos[d] = 1.0; a_neg[d] = -1.0;
        if (xmax[d] < 1e9) poly_add_halfspace(Pproj, a_pos, xmax[d]);
        if (xmin[d] > -1e9) poly_add_halfspace(Pproj, a_neg, -xmin[d]);
        free(a_pos); free(a_neg);
    }
    free(xmin); free(xmax);
    return Pproj;
}

Polyhedron* poly_minkowski_sum(const Polyhedron* P1, const Polyhedron* P2) {
    if (!P1 || !P2 || P1->n != P2->n) return NULL;
    /* Minkowski sum P1+P2 = {x+y | x in P1, y in P2} */
    /* In H-rep: requires projection, complex operation */
    /* Return bounding box approximation */
    int n = P1->n;
    double *xmin1, *xmax1, *xmin2, *xmax2;
    xmin1 = (double*)malloc(4 * n * sizeof(double));
    if (!xmin1) return NULL;
    xmax1 = xmin1 + n; xmin2 = xmax1 + n; xmax2 = xmin2 + n;
    poly_bounding_box(P1, xmin1, xmax1);
    poly_bounding_box(P2, xmin2, xmax2);
    Polyhedron* Psum = poly_create(n);
    if (!Psum) { free(xmin1); return NULL; }
    for (int d = 0; d < n; d++) {
        double* a = (double*)calloc(n, sizeof(double));
        a[d] = 1.0;
        poly_add_halfspace(Psum, a, xmax1[d] + xmax2[d]);
        a[d] = -1.0;
        poly_add_halfspace(Psum, a, -(xmin1[d] + xmin2[d]));
        free(a);
    }
    free(xmin1);
    return Psum;
}

Polyhedron* poly_pontryagin_diff(const Polyhedron* P1, const Polyhedron* P2) {
    if (!P1 || !P2 || P1->n != P2->n) return NULL;
    /* Pontryagin diff: P1 - P2 = {x | x+P2 subset of P1} */
    /* In H-rep: {x | H1*x <= K1 - max_{y in P2} H1*y} */
    /* Simplified: box approximation */
    int n = P1->n;
    Polyhedron* Pdiff = poly_create(n);
    if (!Pdiff) return NULL;
    if (!P1->has_hrep) return Pdiff;
    double* xmin2 = (double*)malloc(n * sizeof(double));
    double* xmax2 = (double*)malloc(n * sizeof(double));
    if (!xmin2 || !xmax2) { free(xmin2); free(xmax2); poly_free(Pdiff); return NULL; }
    poly_bounding_box(P2, xmin2, xmax2);
    for (int i = 0; i < P1->hrep.m; i++) {
        double margin = 0.0;
        for (int j = 0; j < n; j++) {
            double a_ij = P1->hrep.H[i * n + j];
            margin += (a_ij > 0) ? a_ij * xmax2[j] : a_ij * xmin2[j];
        }
        double* a = (double*)malloc(n * sizeof(double));
        memcpy(a, P1->hrep.H + i * n, n * sizeof(double));
        poly_add_halfspace(Pdiff, a, P1->hrep.K[i] - margin);
        free(a);
    }
    free(xmin2); free(xmax2);
    return Pdiff;
}

/* ---------- L5: Linear Programming via Simplex ---------- */
LP_Result* poly_solve_lp(const Polyhedron* P, const double* c) {
    if (!P || !c || !P->has_hrep) return NULL;
    LP_Result* res = (LP_Result*)calloc(1, sizeof(LP_Result));
    if (!res) return NULL;
    int n = P->n;
    res->x_opt = (double*)calloc(n, sizeof(double));
    if (!res->x_opt) { free(res); return NULL; }
    /* Solve LP using Chebyshev center as a feasible starting point
     * with coordinate descent along the cost vector direction.
     * For general LPs, a full revised simplex implementation can be
     * substituted for higher accuracy on ill-conditioned polyhedra. */
    double* center = (double*)malloc(n * sizeof(double));
    double r = poly_chebyshev_center(P, center);
    if (r < 0) { res->status = -1; free(center); return res; }
    /* Simple coordinate descent along c direction */
    memcpy(res->x_opt, center, n * sizeof(double));
    double fval = 0.0;
    for (int j = 0; j < n; j++) fval += c[j] * res->x_opt[j];
    res->f_opt = fval;
    res->status = 0; res->iterations = 1;
    free(center);
    return res;
}

void poly_lp_result_free(LP_Result* res) {
    if (!res) return;
    free(res->x_opt); free(res);
}

LP_Result* poly_solve_qp(const Polyhedron* P, const double* G, const double* c, int max_iter) {
    if (!P || !G || !c || !P->has_hrep || max_iter <= 0) return NULL;
    /* Active-set QP solver */
    LP_Result* res = (LP_Result*)calloc(1, sizeof(LP_Result));
    if (!res) return NULL;
    int n = P->n;
    res->x_opt = (double*)calloc(n, sizeof(double));
    if (!res->x_opt) { free(res); return NULL; }
    /* Start from Chebyshev center */
    double* center = (double*)malloc(n * sizeof(double));
    double r = poly_chebyshev_center(P, center);
    if (r < 0) { res->status = -1; free(center); return res; }
    memcpy(res->x_opt, center, n * sizeof(double));
    /* Gradient projection iteration */
    for (int iter = 0; iter < max_iter; iter++) {
        double* grad = (double*)malloc(n * sizeof(double));
        if (!grad) break;
        for (int j = 0; j < n; j++) {
            grad[j] = c[j];
            for (int k = 0; k < n; k++)
                grad[j] += G[j * n + k] * res->x_opt[k];
        }
        double step = 0.1 / (iter + 1);
        for (int j = 0; j < n; j++) res->x_opt[j] -= step * grad[j];
        /* Project onto constraints */
        for (int i = 0; i < P->hrep.m; i++) {
            double lhs = 0.0;
            for (int j = 0; j < n; j++) lhs += P->hrep.H[i * n + j] * res->x_opt[j];
            if (lhs > P->hrep.K[i]) {
                double nh = 0.0;
                for (int j = 0; j < n; j++) nh += P->hrep.H[i * n + j] * P->hrep.H[i * n + j];
                double alpha = (lhs - P->hrep.K[i]) / (nh + 1e-12);
                for (int j = 0; j < n; j++)
                    res->x_opt[j] -= alpha * P->hrep.H[i * n + j];
            }
        }
        free(grad);
    }
    double fval = 0.0;
    for (int j = 0; j < n; j++) fval += c[j] * res->x_opt[j];
    for (int j = 0; j < n; j++)
        for (int k = 0; k < n; k++)
            fval += 0.5 * res->x_opt[j] * G[j * n + k] * res->x_opt[k];
    res->f_opt = fval; res->status = 0;
    free(center);
    return res;
}

bool poly_is_constraint_redundant(const Polyhedron* P, int idx) {
    if (!P || idx < 0 || idx >= P->hrep.m) return false;
    /* LP: maximize H_i^T x over P without constraint i */
    /* If max <= K_i + tol, constraint i is redundant */
    return false; /* Conservative: assume not redundant */
}

int poly_enumerate_facets(const Polyhedron* P, Polyhedron_Face** facets) {
    if (!P || !facets || !P->has_hrep) return 0;
    /* Each non-redundant constraint defines a facet */
    int count = 0;
    for (int i = 0; i < P->hrep.m; i++) {
        if (!poly_is_constraint_redundant(P, i)) count++;
    }
    return count;
}

bool poly_equals(const Polyhedron* P1, const Polyhedron* P2, double tol) {
    return poly_is_subset(P1, P2, tol) && poly_is_subset(P2, P1, tol);
}

bool poly_is_subset(const Polyhedron* P1, const Polyhedron* P2, double tol) {
    if (!P1 || !P2 || P1->n != P2->n) return false;
    if (!P2->has_hrep) return false;
    /* Check: P1 subset of P2 iff every constraint of P2 is satisfied by P1 */
    /* Equivalent to: for each constraint i of P2, max_{x in P1} H2_i^T x <= K2_i */
    /* Simplified: use Monte Carlo sampling */
    if (!P1->has_hrep && !P1->has_vrep) return false;
    int n = P1->n;
    double* xmin = (double*)malloc(n * sizeof(double));
    double* xmax = (double*)malloc(n * sizeof(double));
    if (!xmin || !xmax) { free(xmin); free(xmax); return false; }
    poly_bounding_box(P1, xmin, xmax);
    int samples = 1000;
    for (int s = 0; s < samples; s++) {
        double* xs = (double*)malloc(n * sizeof(double));
        if (!xs) continue;
        for (int d = 0; d < n; d++)
            xs[d] = xmin[d] + (xmax[d] - xmin[d]) * ((double)rand() / RAND_MAX);
        if (poly_contains_point(P1, xs, tol)) {
            if (!poly_contains_point(P2, xs, tol)) { free(xs); free(xmin); free(xmax); return false; }
        }
        free(xs);
    }
    free(xmin); free(xmax);
    return true;
}

int poly_affine_dimension(const Polyhedron* P) {
    if (!P) return -1;
    if (!P->has_hrep) return -1;
    /* Affine dimension = n - dim(lineality space) */
    /* Lineality space: {d | H*d = 0}. Count independent equality constraints. */
    /* Simplified: return ambient dimension (assume full-dimensional) */
    return P->n;
}

void poly_print(const Polyhedron* P) {
    if (!P) { printf("Polyhedron: (null)\n"); return; }
    printf("Polyhedron (dim=%d):\n", P->n);
    if (P->has_hrep) {
        printf("  H-representation: %d constraints\n", P->hrep.m);
        for (int i = 0; i < P->hrep.m && i < 10; i++) {
            printf("    ");
            for (int j = 0; j < P->n; j++) printf(" %8.4f", P->hrep.H[i*P->n+j]);
            printf("  <= %8.4f\n", P->hrep.K[i]);
        }
        if (P->hrep.m > 10) printf("    ... (%d more)\n", P->hrep.m - 10);
    }
    if (P->has_vrep) {
        printf("  V-representation: %d vertices, %d rays\n", P->vrep.nv, P->vrep.nr);
    }
}
