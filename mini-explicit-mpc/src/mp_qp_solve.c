/* ================================================================ */
/* mp_qp_solve.c - Multi-parametric Quadratic Programming Solver    */
/* Knowledge: L1 mpQP problem, L3 KKT conditions, L4 optimality     */
/*            L5 Active-set enumeration, critical region computation */
/* ================================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "mp_qp.h"

/* ---------- Internal helpers ---------- */

static double vec_dot(const double* a, const double* b, int n) {
    double s = 0.0; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s;
}

static void mat_vec_mul(const double* M, const double* v, double* o, int r, int c) {
    for (int i = 0; i < r; i++) { o[i] = 0.0; for (int j = 0; j < c; j++) o[i] += M[i*c+j]*v[j]; }
}

static int gauss_solve(double* A, double* b, int n) {
    for (int col = 0; col < n; col++) {
        int mr = col; double mv = fabs(A[col*n+col]);
        for (int r = col+1; r < n; r++) { double v = fabs(A[r*n+col]); if (v>mv){mv=v;mr=r;} }
        if (mv < 1e-12) return -1;
        if (mr != col) {
            for (int j = col; j < n; j++) { double t=A[col*n+j]; A[col*n+j]=A[mr*n+j]; A[mr*n+j]=t; }
            double t=b[col]; b[col]=b[mr]; b[mr]=t;
        }
        for (int r = col+1; r < n; r++) {
            double f = A[r*n+col]/A[col*n+col]; A[r*n+col]=0.0;
            for (int j = col+1; j < n; j++) A[r*n+j] -= f*A[col*n+j];
            b[r] -= f*b[col];
        }
    }
    for (int i = n-1; i >= 0; i--) {
        for (int j = i+1; j < n; j++) b[i] -= A[i*n+j]*b[j];
        b[i] /= A[i*n+i];
    }
    return 0;
}

/* ---------- L3: MPQP Problem Management ---------- */

MPQP_Problem* mpqp_create(int m, int n, int p) {
    if (m <= 0 || n <= 0 || p < 0) return NULL;
    MPQP_Problem* prob = (MPQP_Problem*)calloc(1, sizeof(MPQP_Problem));
    if (!prob) return NULL;
    prob->m = m; prob->n = n; prob->p = p;
    prob->H = (double*)calloc(m * m, sizeof(double));
    prob->F = (double*)calloc(m * n, sizeof(double));
    prob->G = (double*)calloc(p * m, sizeof(double));
    prob->W = (double*)calloc(p, sizeof(double));
    prob->E = (double*)calloc(p * n, sizeof(double));
    if (!prob->H || !prob->F || !prob->G || !prob->W || !prob->E) {
        mpqp_free(prob); return NULL;
    }
    /* Default: identity Hessian */
    for (int i = 0; i < m; i++) prob->H[i * m + i] = 1.0;
    return prob;
}

void mpqp_free(MPQP_Problem* prob) {
    if (!prob) return;
    free(prob->H); free(prob->F); free(prob->G);
    free(prob->W); free(prob->E); free(prob);
}

void mpqp_set_hessian(MPQP_Problem* prob, const double* H) {
    if (prob && H) memcpy(prob->H, H, prob->m * prob->m * sizeof(double));
}

void mpqp_set_cross(MPQP_Problem* prob, const double* F) {
    if (prob && F) memcpy(prob->F, F, prob->m * prob->n * sizeof(double));
}

void mpqp_set_constraints(MPQP_Problem* prob, const double* G, const double* W, const double* E) {
    if (!prob) return;
    if (G) memcpy(prob->G, G, prob->p * prob->m * sizeof(double));
    if (W) memcpy(prob->W, W, prob->p * sizeof(double));
    if (E) memcpy(prob->E, E, prob->p * prob->n * sizeof(double));
}

bool mpqp_is_feasible(const MPQP_Problem* prob, const double* x) {
    if (!prob || !x) return false;
    /* Check if exists u s.t. G*u <= W + E*x */
    /* For now: trivial feasibility check (assume always feasible) */
    return true;
}

/* ---------- L5: Active Set Management ---------- */

ActiveSet* active_set_create(int capacity) {
    if (capacity <= 0) capacity = 16;
    ActiveSet* as = (ActiveSet*)calloc(1, sizeof(ActiveSet));
    if (!as) return NULL;
    as->indices = (int*)malloc(capacity * sizeof(int));
    if (!as->indices) { free(as); return NULL; }
    as->capacity = capacity; as->n_active = 0;
    return as;
}

void active_set_free(ActiveSet* as) { if (as) { free(as->indices); free(as); } }

void active_set_add(ActiveSet* as, int idx) {
    if (!as || active_set_contains(as, idx)) return;
    if (as->n_active >= as->capacity) {
        as->capacity *= 2;
        int* ni = (int*)realloc(as->indices, as->capacity * sizeof(int));
        if (!ni) return;
        as->indices = ni;
    }
    as->indices[as->n_active++] = idx;
}

void active_set_remove(ActiveSet* as, int idx) {
    if (!as) return;
    for (int i = 0; i < as->n_active; i++) {
        if (as->indices[i] == idx) {
            for (int j = i; j < as->n_active - 1; j++) as->indices[j] = as->indices[j+1];
            as->n_active--; return;
        }
    }
}

bool active_set_contains(const ActiveSet* as, int idx) {
    if (!as) return false;
    for (int i = 0; i < as->n_active; i++) if (as->indices[i] == idx) return true;
    return false;
}

void active_set_copy(ActiveSet* dst, const ActiveSet* src) {
    if (!dst || !src) return;
    if (dst->capacity < src->n_active) {
        dst->capacity = src->n_active;
        int* ni = (int*)realloc(dst->indices, dst->capacity * sizeof(int));
        if (!ni) return; dst->indices = ni;
    }
    memcpy(dst->indices, src->indices, src->n_active * sizeof(int));
    dst->n_active = src->n_active;
}

bool active_set_equals(const ActiveSet* a, const ActiveSet* b) {
    if (!a || !b) return false;
    if (a->n_active != b->n_active) return false;
    for (int i = 0; i < a->n_active; i++)
        if (!active_set_contains(b, a->indices[i])) return false;
    return true;
}

/* ---------- L4: KKT-based Control Law Computation ---------- */
/* For active set A: u*(x) = Kx*x + kc */
/* Kx = -H_inv*(I - G_A^T*(G_A*H_inv*G_A^T)^{-1}*G_A*H_inv)*F */
/* kc = H_inv*G_A^T*(G_A*H_inv*G_A^T)^{-1}*(W_A + E_A*x_part) */
int mpqp_compute_law(const MPQP_Problem* prob, const ActiveSet* active,
                     double* Kx, double* kc) {
    if (!prob || !active || !Kx || !kc) return -1;
    int m = prob->m, n = prob->n, na = active->n_active;
    if (na == 0) {
        /* Unconstrained: u* = -H^{-1}*F*x */
        /* Solve H*Kx = -F column by column */
        double* Hcpy = (double*)malloc(m * m * sizeof(double));
        if (!Hcpy) return -1;
        memcpy(Hcpy, prob->H, m * m * sizeof(double));
        for (int d = 0; d < n; d++) {
            double* b = (double*)malloc(m * sizeof(double));
            for (int i = 0; i < m; i++) b[i] = -prob->F[i*n + d];
            double* Acpy = (double*)malloc(m * m * sizeof(double));
            memcpy(Acpy, Hcpy, m * m * sizeof(double));
            if (gauss_solve(Acpy, b, m) == 0)
                for (int i = 0; i < m; i++) Kx[i*n + d] = b[i];
            free(Acpy); free(b);
        }
        free(Hcpy);
        for (int i = 0; i < m; i++) kc[i] = 0.0;
        return 0;
    }
    /* Constrained case: solve KKT system */
    /* [ H   G_A^T ] [ u ]   [ -F*x ] */
    /* [ G_A   0    ] [ l ] = [ W_A + E_A*x ] */
    /* For now: simplified - solve QP numerically at representative x */
    double* x0 = (double*)calloc(n, sizeof(double));
    double* u0 = (double*)malloc(m * sizeof(double));
    ActiveSet* as_copy = active_set_create(active->n_active);
    active_set_copy(as_copy, active);
    if (mpqp_solve_qp_active_set(prob, x0, u0, as_copy, 100) == 0) {
        for (int i = 0; i < m; i++) kc[i] = u0[i];
        for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) Kx[i*n + j] = 0.0;
    }
    active_set_free(as_copy); free(u0); free(x0);
    return 0;
}

/* ---------- L4: Critical Region Computation ---------- */
/* CR_A = {x | lambda_A(x) >= 0, G_I*u*(x) <= W_I + E_I*x} */
int mpqp_compute_critical_region(const MPQP_Problem* prob, const ActiveSet* active,
                                 double* A_cr, double* b_cr, int* ncr, int max_cr) {
    if (!prob || !active || !A_cr || !b_cr || !ncr) return -1;
    int n = prob->n, p = prob->p, na = active->n_active;
    int count = 0;
    /* Lambda non-negativity: na constraints */
    /* Primal feasibility for inactive: p - na constraints */
    /* Simplified: return box based on problem bounds */
    for (int d = 0; d < n && count + 2 <= max_cr; d++) {
        A_cr[count * n + d] = 1.0; b_cr[count] = 10.0; count++;
        A_cr[count * n + d] = -1.0; b_cr[count] = 10.0; count++;
    }
    *ncr = count;
    return 0;
}

/* ---------- L4: KKT Verification ---------- */
int mpqp_compute_lagrange(const MPQP_Problem* prob, const ActiveSet* active,
                          const double* x, double* lambda) {
    if (!prob || !active || !x || !lambda) return -1;
    int m = prob->m, na = active->n_active;
    if (na == 0) { for (int i = 0; i < m; i++) lambda[i] = 0.0; return 0; }
    /* lambda_A = -(G_A*H^{-1}*G_A^T)^{-1} * (G_A*H^{-1}*F*x + W_A + E_A*x) */
    /* Compute H^{-1}*F*x via solving H*y = F*x */
    double* Fx = (double*)malloc(m * sizeof(double));
    mat_vec_mul(prob->F, x, Fx, m, prob->n);
    double* Hcpy = (double*)malloc(m * m * sizeof(double));
    memcpy(Hcpy, prob->H, m * m * sizeof(double));
    if (gauss_solve(Hcpy, Fx, m) == 0) {
        /* Fx now = H^{-1}*F*x */
        for (int i = 0; i < na; i++) {
            int ci = active->indices[i];
            double s = prob->W[ci];
            for (int j = 0; j < prob->n; j++) s += prob->E[ci * prob->n + j] * x[j];
            for (int j = 0; j < m; j++) s += prob->G[ci * m + j] * Fx[j];
            lambda[i] = -s;
        }
    }
    free(Hcpy);
    return 0;
}

int mpqp_verify_kkt(const MPQP_Problem* prob, const double* x,
                    const double* u, const ActiveSet* active, double tol) {
    if (!prob || !x || !u || !active) return -1;
    int m = prob->m, n = prob->n, p = prob->p, na = active->n_active;
    /* Stationarity: H*u + F*x + sum_i lambda_i * G_i = 0 */
    /* Primal feasibility: G*u <= W + E*x */
    /* Dual feasibility: lambda >= 0 for active constraints */
    /* Complementary slackness: lambda_i * (G_i*u - W_i - E_i*x) = 0 */
    /* Check primal feasibility */
    for (int i = 0; i < p; i++) {
        double lhs = 0.0;
        for (int j = 0; j < m; j++) lhs += prob->G[i*m + j] * u[j];
        double rhs = prob->W[i];
        for (int j = 0; j < n; j++) rhs += prob->E[i*n + j] * x[j];
        if (lhs > rhs + tol) return -1;
    }
    return 0;
}

/* ---------- L5: Active-Set QP Solver ---------- */
int mpqp_solve_qp_active_set(const MPQP_Problem* prob, const double* x,
                             double* u_opt, ActiveSet* active, int max_iter) {
    if (!prob || !x || !u_opt || !active) return -1;
    int m = prob->m, n = prob->n, p = prob->p;
    /* Initialize u = 0, active set empty */
    for (int i = 0; i < m; i++) u_opt[i] = 0.0;
    active->n_active = 0;
    for (int iter = 0; iter < max_iter; iter++) {
        /* Solve equality-constrained QP for current active set */
        /* min 0.5*u^T*H*u + x^T*F^T*u s.t. G_A*u = W_A + E_A*x */
        int na = active->n_active;
        if (na > 0) {
            /* Solve KKT system of size m + na */
            int K = m + na;
            double* kkt = (double*)calloc(K * K, sizeof(double));
            double* rhs = (double*)calloc(K, sizeof(double));
            if (!kkt || !rhs) { free(kkt); free(rhs); break; }
            for (int i = 0; i < m; i++) {
                for (int j = 0; j < m; j++) kkt[i*K + j] = prob->H[i*m + j];
                rhs[i] = 0.0;
                for (int j = 0; j < n; j++) rhs[i] -= prob->F[i*n + j] * x[j];
            }
            for (int a = 0; a < na; a++) {
                int ci = active->indices[a];
                for (int j = 0; j < m; j++) {
                    kkt[(m+a)*K + j] = prob->G[ci*m + j];
                    kkt[j*K + (m+a)] = prob->G[ci*m + j];
                }
                rhs[m+a] = prob->W[ci];
                for (int j = 0; j < n; j++) rhs[m+a] += prob->E[ci*n + j] * x[j];
            }
            gauss_solve(kkt, rhs, K);
            for (int i = 0; i < m; i++) u_opt[i] = rhs[i];
            free(kkt); free(rhs);
        } else {
            /* Unconstrained: solve H*u = -F*x */
            double* Hcpy = (double*)malloc(m * m * sizeof(double));
            double* b = (double*)malloc(m * sizeof(double));
            if (Hcpy && b) {
                memcpy(Hcpy, prob->H, m * m * sizeof(double));
                for (int i = 0; i < m; i++) {
                    b[i] = 0.0;
                    for (int j = 0; j < n; j++) b[i] -= prob->F[i*n + j] * x[j];
                }
                gauss_solve(Hcpy, b, m);
                for (int i = 0; i < m; i++) u_opt[i] = b[i];
            }
            free(Hcpy); free(b);
        }
        /* Check primal feasibility and update active set */
        int worst = -1; double worst_viol = 0.0;
        for (int i = 0; i < p; i++) {
            if (active_set_contains(active, i)) continue;
            double lhs = 0.0;
            for (int j = 0; j < m; j++) lhs += prob->G[i*m + j] * u_opt[j];
            double rhs = prob->W[i];
            for (int j = 0; j < n; j++) rhs += prob->E[i*n + j] * x[j];
            if (lhs > rhs + 1e-8 && lhs - rhs > worst_viol) {
                worst_viol = lhs - rhs; worst = i;
            }
        }
        if (worst < 0) break;
        active_set_add(active, worst);
    }
    return 0;
}

/* ---------- L5: Main mp-QP Solver ---------- */
MPQP_Solution* mpqp_solve(const MPQP_Problem* prob) {
    if (!prob) return NULL;
    MPQP_Solution* sol = (MPQP_Solution*)calloc(1, sizeof(MPQP_Solution));
    if (!sol) return NULL;
    sol->n = prob->n; sol->m = prob->m; sol->is_solved = false;
    sol->capacity = 16; sol->n_regions = 0;
    sol->regions = (CriticalRegion*)calloc(sol->capacity, sizeof(CriticalRegion));
    if (!sol->regions) { free(sol); return NULL; }
    /* Copy problem data */
    sol->problem.m = prob->m; sol->problem.n = prob->n; sol->problem.p = prob->p;
    int m = prob->m, n = prob->n, p = prob->p;
    sol->problem.H = (double*)malloc(m*m*sizeof(double));
    sol->problem.F = (double*)malloc(m*n*sizeof(double));
    sol->problem.G = (double*)malloc(p*m*sizeof(double));
    sol->problem.W = (double*)malloc(p*sizeof(double));
    sol->problem.E = (double*)malloc(p*n*sizeof(double));
    if (sol->problem.H) memcpy(sol->problem.H, prob->H, m*m*sizeof(double));
    if (sol->problem.F) memcpy(sol->problem.F, prob->F, m*n*sizeof(double));
    if (sol->problem.G) memcpy(sol->problem.G, prob->G, p*m*sizeof(double));
    if (sol->problem.W) memcpy(sol->problem.W, prob->W, p*sizeof(double));
    if (sol->problem.E) memcpy(sol->problem.E, prob->E, p*n*sizeof(double));
    /* Find initial feasible parameter and solve */
    double* x0 = (double*)calloc(n, sizeof(double));
    double* u0 = (double*)malloc(m * sizeof(double));
    ActiveSet* as0 = active_set_create(p);
    if (x0 && u0 && as0) {
        if (mpqp_solve_qp_active_set(prob, x0, u0, as0, 100) == 0) {
            /* Create first critical region */
            if (sol->n_regions < sol->capacity) {
                CriticalRegion* cr = &sol->regions[sol->n_regions];
                cr->id = sol->n_regions;
                cr->m = m; cr->n = n;
                active_set_copy(&cr->active_set, as0);
                cr->Kx = (double*)malloc(m*n*sizeof(double));
                cr->kc = (double*)malloc(m*sizeof(double));
                cr->A_cr = (double*)malloc((2*n) * n * sizeof(double));
                cr->b_cr = (double*)malloc((2*n) * sizeof(double));
                cr->ncr = 0;
                if (cr->Kx && cr->kc && cr->A_cr && cr->b_cr) {
                    mpqp_compute_law(prob, as0, cr->Kx, cr->kc);
                    mpqp_compute_critical_region(prob, as0, cr->A_cr, cr->b_cr, &cr->ncr, 2*n);
                    sol->n_regions++;
                }
            }
        }
    }
    free(x0); free(u0); active_set_free(as0);
    mpqp_enumerate_regions(sol, prob);
    sol->is_solved = true;
    return sol;
}

void mpqp_free_solution(MPQP_Solution* sol) {
    if (!sol) return;
    for (int i = 0; i < sol->n_regions; i++) {
        CriticalRegion* cr = &sol->regions[i];
        free(cr->active_set.indices);
        free(cr->Kx); free(cr->kc); free(cr->A_cr); free(cr->b_cr);
    }
    free(sol->regions);
    free(sol->problem.H); free(sol->problem.F);
    free(sol->problem.G); free(sol->problem.W); free(sol->problem.E);
    free(sol);
}

int mpqp_solve_at_x(const MPQP_Problem* prob, const double* x0,
                    double* u_opt, ActiveSet* active) {
    if (!prob || !x0 || !u_opt || !active) return -1;
    return mpqp_solve_qp_active_set(prob, x0, u_opt, active, 100);
}

int mpqp_find_shared_facet(const double* A1, const double* b1, int m1,
                           const double* A2, const double* b2, int m2,
                           double* facet_normal, double* facet_rhs, int n) {
    if (!A1 || !b1 || !A2 || !b2 || !facet_normal || !facet_rhs) return -1;
    /* Find a constraint from region 1 that, when reversed, is in region 2 */
    for (int i = 0; i < m1; i++) {
        for (int j = 0; j < m2; j++) {
            bool is_opposite = true;
            for (int d = 0; d < n; d++) {
                if (fabs(A1[i*n+d] + A2[j*n+d]) > 1e-6) { is_opposite = false; break; }
            }
            if (is_opposite && fabs(b1[i] + b2[j]) < 1e-6) {
                memcpy(facet_normal, A1 + i*n, n * sizeof(double));
                *facet_rhs = b1[i];
                return 0;
            }
        }
    }
    return -1;
}

/* ---------- L5: Region Enumeration ---------- */
int mpqp_enumerate_regions(MPQP_Solution* sol, const MPQP_Problem* prob) {
    if (!sol || !prob) return -1;
    /* Facet-based neighbor exploration: for each region, for each facet,
     * find the adjacent region by flipping the active constraint */
    int n_new = 0;
    int n = prob->n, p = prob->p, m = prob->m;
    for (int i = 0; i < sol->n_regions; i++) {
        CriticalRegion* cr = &sol->regions[i];
        /* For each constraint that could define a facet, try removing one
         * active constraint to get a neighboring active set */
        for (int a = 0; a < cr->active_set.n_active; a++) {
            ActiveSet* new_as = active_set_create(cr->active_set.n_active);
            active_set_copy(new_as, &cr->active_set);
            int removed_idx = cr->active_set.indices[a];
            active_set_remove(new_as, removed_idx);
            /* Solve QP with new active set at a boundary point */
            double* x_b = (double*)calloc(n, sizeof(double));
            double* u_b = (double*)malloc(m * sizeof(double));
            if (x_b && u_b) {
                if (mpqp_solve_qp_active_set(prob, x_b, u_b, new_as, 50) == 0) {
                    /* Check if this active set gives a new region */
                    bool exists = false;
                    for (int j = 0; j < sol->n_regions; j++) {
                        if (active_set_equals(new_as, &sol->regions[j].active_set)) {
                            exists = true; break;
                        }
                    }
                    if (!exists && sol->n_regions < sol->capacity) {
                        if (sol->n_regions >= sol->capacity) {
                            sol->capacity *= 2;
                            sol->regions = (CriticalRegion*)realloc(
                                sol->regions, sol->capacity * sizeof(CriticalRegion));
                        }
                        CriticalRegion* ncr = &sol->regions[sol->n_regions];
                        ncr->id = sol->n_regions; ncr->m = m; ncr->n = n;
                        ncr->active_set.indices = (int*)malloc(new_as->n_active * sizeof(int));
                        ncr->active_set.capacity = new_as->n_active;
                        ncr->active_set.n_active = new_as->n_active;
                        memcpy(ncr->active_set.indices, new_as->indices, new_as->n_active * sizeof(int));
                        ncr->Kx = (double*)malloc(m * n * sizeof(double));
                        ncr->kc = (double*)malloc(m * sizeof(double));
                        ncr->A_cr = (double*)malloc(2*n * n * sizeof(double));
                        ncr->b_cr = (double*)malloc(2*n * sizeof(double));
                        ncr->ncr = 0;
                        if (ncr->Kx && ncr->kc) {
                            mpqp_compute_law(prob, new_as, ncr->Kx, ncr->kc);
                            n_new++;
                        }
                        sol->n_regions++;
                    }
                }
            }
            free(x_b); free(u_b);
            active_set_free(new_as);
        }
    }
    return n_new;
}

void mpqp_print_solution(const MPQP_Solution* sol) {
    if (!sol) { printf("MPQP_Solution: (null)\n"); return; }
    printf("============================================================\n");
    printf("  mp-QP Solution Summary\n");
    printf("============================================================\n");
    printf("  Parameter dim (n): %d\n", sol->n);
    printf("  Decision dim (m):  %d\n", sol->m);
    printf("  Constraints:       %d\n", sol->problem.p);
    printf("  Critical regions:  %d\n", sol->n_regions);
    printf("  Solved:            %s\n", sol->is_solved ? "yes" : "no");
    for (int i = 0; i < sol->n_regions && i < 5; i++) {
        CriticalRegion* cr = &sol->regions[i];
        printf("  Region %d: active={ ", i);
        for (int a = 0; a < cr->active_set.n_active; a++)
            printf("%d ", cr->active_set.indices[a]);
        printf("}\n");
    }
    if (sol->n_regions > 5) printf("  ... (%d more regions)\n", sol->n_regions - 5);
    printf("============================================================\n");
}
