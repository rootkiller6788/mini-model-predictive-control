#include "dmpc_core.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ==============================================================
 * DMPC Core — Matrix operations, agent management, prediction
 *
 * Implements linear algebra primitives and the foundational
 * data structures for Distributed Model Predictive Control.
 *
 * References:
 *   Rawlings, Mayne, Diehl (2017): "MPC: Theory, Computation, Design"
 *   Scattolini (2009): "Architectures for distributed and hierarchical MPC"
 *   Boyd, Parikh, Chu, Peleato, Eckstein (2011): "Distributed Optimization via ADMM"
 * ============================================================== */

/* ── Matrix Lifecycle ──────────────────────────────────── */

DmpcMatrix* dmpc_mat_create(int rows, int cols) {
    if (rows <= 0 || cols <= 0) return NULL;
    DmpcMatrix* m = (DmpcMatrix*)calloc(1, sizeof(DmpcMatrix));
    if (!m) return NULL;
    m->rows = rows; m->cols = cols;
    m->capacity = rows * cols;
    m->data = (double*)calloc((size_t)m->capacity, sizeof(double));
    if (!m->data) { free(m); return NULL; }
    return m;
}

DmpcMatrix* dmpc_mat_create_from(const double* data, int rows, int cols) {
    DmpcMatrix* m = dmpc_mat_create(rows, cols);
    if (m && data) memcpy(m->data, data, (size_t)(rows * cols) * sizeof(double));
    return m;
}

DmpcMatrix* dmpc_mat_clone(const DmpcMatrix* m) {
    if (!m) return NULL;
    return dmpc_mat_create_from(m->data, m->rows, m->cols);
}

void dmpc_mat_free(DmpcMatrix* m) {
    if (!m) return;
    free(m->data);
    free(m);
}

void dmpc_mat_set(DmpcMatrix* m, int i, int j, double val) {
    if (!m || i < 0 || i >= m->rows || j < 0 || j >= m->cols) return;
    m->data[i * m->cols + j] = val;
}

double dmpc_mat_get(const DmpcMatrix* m, int i, int j) {
    if (!m || i < 0 || i >= m->rows || j < 0 || j >= m->cols) return 0.0;
    return m->data[i * m->cols + j];
}

void dmpc_mat_set_all(DmpcMatrix* m, const double* data) {
    if (!m || !data) return;
    memcpy(m->data, data, (size_t)(m->rows * m->cols) * sizeof(double));
}

void dmpc_mat_identity(DmpcMatrix* m) {
    if (!m) return;
    dmpc_mat_zero(m);
    int n = (m->rows < m->cols) ? m->rows : m->cols;
    for (int i = 0; i < n; i++) m->data[i * m->cols + i] = 1.0;
}

void dmpc_mat_zero(DmpcMatrix* m) {
    if (!m) return;
    memset(m->data, 0, (size_t)(m->rows * m->cols) * sizeof(double));
}

void dmpc_mat_copy(DmpcMatrix* dst, const DmpcMatrix* src) {
    if (!dst || !src) return;
    int n = dst->rows * dst->cols, ns = src->rows * src->cols;
    int c = (n < ns) ? n : ns;
    memcpy(dst->data, src->data, (size_t)c * sizeof(double));
}

void dmpc_mat_print(const DmpcMatrix* m, const char* name) {
    if (!m) { printf("%s: NULL\n", name); return; }
    printf("%s [%dx%d]:\n", name, m->rows, m->cols);
    for (int i = 0; i < m->rows; i++) {
        printf("  ");
        for (int j = 0; j < m->cols; j++)
            printf("%10.4f ", m->data[i * m->cols + j]);
        printf("\n");
    }
}

/* ── Matrix Arithmetic ─────────────────────────────────── */

DmpcMatrix* dmpc_mat_add(const DmpcMatrix* a, const DmpcMatrix* b) {
    if (!a || !b || a->rows != b->rows || a->cols != b->cols) return NULL;
    DmpcMatrix* r = dmpc_mat_create(a->rows, a->cols);
    if (!r) return NULL;
    for (int i = 0; i < a->rows * a->cols; i++)
        r->data[i] = a->data[i] + b->data[i];
    return r;
}

DmpcMatrix* dmpc_mat_sub(const DmpcMatrix* a, const DmpcMatrix* b) {
    if (!a || !b || a->rows != b->rows || a->cols != b->cols) return NULL;
    DmpcMatrix* r = dmpc_mat_create(a->rows, a->cols);
    if (!r) return NULL;
    for (int i = 0; i < a->rows * a->cols; i++)
        r->data[i] = a->data[i] - b->data[i];
    return r;
}

DmpcMatrix* dmpc_mat_mul(const DmpcMatrix* a, const DmpcMatrix* b) {
    if (!a || !b || a->cols != b->rows) return NULL;
    DmpcMatrix* r = dmpc_mat_create(a->rows, b->cols);
    if (!r) return NULL;
    for (int i = 0; i < a->rows; i++)
        for (int k = 0; k < a->cols; k++) {
            double aik = a->data[i * a->cols + k];
            if (fabs(aik) < DMPC_EPSILON) continue;
            for (int j = 0; j < b->cols; j++)
                r->data[i * r->cols + j] += aik * b->data[k * b->cols + j];
        }
    return r;
}

DmpcMatrix* dmpc_mat_scalar_mul(const DmpcMatrix* a, double s) {
    if (!a) return NULL;
    DmpcMatrix* r = dmpc_mat_create(a->rows, a->cols);
    if (!r) return NULL;
    for (int i = 0; i < a->rows * a->cols; i++) r->data[i] = a->data[i] * s;
    return r;
}

DmpcMatrix* dmpc_mat_transpose(const DmpcMatrix* a) {
    if (!a) return NULL;
    DmpcMatrix* r = dmpc_mat_create(a->cols, a->rows);
    if (!r) return NULL;
    for (int i = 0; i < a->rows; i++)
        for (int j = 0; j < a->cols; j++)
            r->data[j * r->cols + i] = a->data[i * a->cols + j];
    return r;
}

/* ── Matrix Inversion (Gaussian Elimination with Partial Pivoting) ── */

DmpcMatrix* dmpc_mat_inverse(const DmpcMatrix* a) {
    if (!a || a->rows != a->cols) return NULL;
    int n = a->rows;
    /* Augment [A | I] */
    int n2 = 2 * n;
    double* aug = (double*)calloc((size_t)(n * n2), sizeof(double));
    if (!aug) return NULL;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) aug[i * n2 + j] = a->data[i * n + j];
        aug[i * n2 + n + i] = 1.0;
    }
    /* Forward elimination */
    for (int k = 0; k < n; k++) {
        /* Partial pivot */
        int pivot = k;
        double pv_max = fabs(aug[k * n2 + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(aug[i * n2 + k]);
            if (v > pv_max) { pv_max = v; pivot = i; }
        }
        if (pv_max < DMPC_EPSILON) { free(aug); return NULL; } /* singular */
        if (pivot != k) {
            for (int j = 0; j < n2; j++) {
                double t = aug[k * n2 + j];
                aug[k * n2 + j] = aug[pivot * n2 + j];
                aug[pivot * n2 + j] = t;
            }
        }
        double pv = aug[k * n2 + k];
        for (int j = 0; j < n2; j++) aug[k * n2 + j] /= pv;
        for (int i = 0; i < n; i++) {
            if (i == k) continue;
            double f = aug[i * n2 + k];
            for (int j = 0; j < n2; j++) aug[i * n2 + j] -= f * aug[k * n2 + j];
        }
    }
    DmpcMatrix* inv = dmpc_mat_create(n, n);
    if (!inv) { free(aug); return NULL; }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            inv->data[i * n + j] = aug[i * n2 + n + j];
    free(aug);
    return inv;
}

DmpcMatrix* dmpc_mat_solve(const DmpcMatrix* A, const DmpcMatrix* b) {
    /* Solve A*x = b via A^{-1}*b — for small systems in MPC.
     * For large systems, use specialized solvers in dmpc_optimizer_qp.c. */
    if (!A || !b || A->rows != A->cols || A->rows != b->rows) return NULL;
    DmpcMatrix* Ainv = dmpc_mat_inverse(A);
    if (!Ainv) return NULL;
    DmpcMatrix* x = dmpc_mat_mul(Ainv, b);
    dmpc_mat_free(Ainv);
    return x;
}

/* ── Matrix Norms ──────────────────────────────────────── */

double dmpc_mat_determinant(const DmpcMatrix* a) {
    if (!a || a->rows != a->cols) return 0.0;
    int n = a->rows;
    double* tmp = (double*)malloc((size_t)(n * n) * sizeof(double));
    if (!tmp) return 0.0;
    memcpy(tmp, a->data, (size_t)(n * n) * sizeof(double));
    double det = 1.0;
    for (int k = 0; k < n; k++) {
        int pivot = k;
        double pv_max = fabs(tmp[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(tmp[i * n + k]);
            if (v > pv_max) { pv_max = v; pivot = i; }
        }
        if (pv_max < DMPC_EPSILON) { free(tmp); return 0.0; }
        if (pivot != k) {
            for (int j = 0; j < n; j++) { double t = tmp[k*n+j]; tmp[k*n+j] = tmp[pivot*n+j]; tmp[pivot*n+j] = t; }
            det = -det;
        }
        det *= tmp[k * n + k];
        for (int i = k + 1; i < n; i++) {
            double f = tmp[i * n + k] / tmp[k * n + k];
            for (int j = k; j < n; j++) tmp[i * n + j] -= f * tmp[k * n + j];
        }
    }
    free(tmp);
    return det;
}

double dmpc_mat_trace(const DmpcMatrix* a) {
    if (!a) return 0.0;
    double t = 0.0;
    int n = (a->rows < a->cols) ? a->rows : a->cols;
    for (int i = 0; i < n; i++) t += a->data[i * a->cols + i];
    return t;
}

int dmpc_mat_rank(const DmpcMatrix* a) {
    if (!a) return 0;
    int n = a->rows, m = a->cols, sz = n * m;
    double* tmp = (double*)malloc((size_t)sz * sizeof(double));
    if (!tmp) return 0;
    memcpy(tmp, a->data, (size_t)sz * sizeof(double));
    int rank = 0;
    for (int col = 0; col < m && rank < n; col++) {
        int pivot = -1;
        for (int row = rank; row < n; row++)
            if (fabs(tmp[row * m + col]) > DMPC_EPSILON) { pivot = row; break; }
        if (pivot < 0) continue;
        if (pivot != rank)
            for (int j = 0; j < m; j++) { double t = tmp[rank*m+j]; tmp[rank*m+j] = tmp[pivot*m+j]; tmp[pivot*m+j] = t; }
        double pv = tmp[rank * m + col];
        for (int row = rank + 1; row < n; row++) {
            double f = tmp[row * m + col] / pv;
            if (fabs(f) < DMPC_EPSILON) continue;
            for (int j = col; j < m; j++) tmp[row * m + j] -= f * tmp[rank * m + j];
        }
        rank++;
    }
    free(tmp);
    return rank;
}

double dmpc_mat_norm_frobenius(const DmpcMatrix* a) {
    if (!a) return 0.0;
    double s = 0.0;
    for (int i = 0; i < a->rows * a->cols; i++) s += a->data[i] * a->data[i];
    return sqrt(s);
}

double dmpc_mat_norm_induced_2(const DmpcMatrix* A) {
    /* Power iteration for largest singular value */
    if (!A) return 0.0;
    int n = A->cols, max_iter = 50;
    double* v = (double*)calloc((size_t)n, sizeof(double));
    if (!v) return 0.0;
    for (int i = 0; i < n; i++) v[i] = 1.0 / sqrt((double)n);
    for (int iter = 0; iter < max_iter; iter++) {
        double* Av = (double*)calloc((size_t)A->rows, sizeof(double));
        double* AT_Av = (double*)calloc((size_t)n, sizeof(double));
        if (!Av || !AT_Av) { free(v); free(Av); free(AT_Av); return 0.0; }
        for (int i = 0; i < A->rows; i++)
            for (int j = 0; j < n; j++) Av[i] += A->data[i * A->cols + j] * v[j];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < A->rows; j++)
                AT_Av[i] += A->data[j * A->cols + i] * Av[j];
        double norm = 0.0;
        for (int i = 0; i < n; i++) norm += AT_Av[i] * AT_Av[i];
        norm = sqrt(norm);
        if (norm < DMPC_EPSILON) { free(Av); free(AT_Av); break; }
        for (int i = 0; i < n; i++) v[i] = AT_Av[i] / norm;
        free(Av); free(AT_Av);
    }
    double* Av_f = (double*)calloc((size_t)A->rows, sizeof(double));
    if (Av_f) {
        for (int i = 0; i < A->rows; i++)
            for (int j = 0; j < n; j++) Av_f[i] += A->data[i*A->cols+j] * v[j];
    }
    double sigma = 0.0;
    if (Av_f) { for (int i = 0; i < A->rows; i++) sigma += Av_f[i] * Av_f[i]; }
    free(v); free(Av_f);
    return sqrt(sigma);
}

double dmpc_mat_norm_induced_inf(const DmpcMatrix* A) {
    if (!A) return 0.0;
    double max_sum = 0.0;
    for (int i = 0; i < A->rows; i++) {
        double sum = 0.0;
        for (int j = 0; j < A->cols; j++) sum += fabs(A->data[i * A->cols + j]);
        if (sum > max_sum) max_sum = sum;
    }
    return max_sum;
}

/* ── Block Diagonal & Kronecker Products ───────────────── */

DmpcMatrix* dmpc_mat_block_diag(const DmpcMatrix** blocks, int n_blocks) {
    if (!blocks || n_blocks <= 0) return NULL;
    int total_rows = 0, total_cols = 0;
    for (int k = 0; k < n_blocks; k++) {
        if (!blocks[k]) return NULL;
        total_rows += blocks[k]->rows;
        total_cols += blocks[k]->cols;
    }
    DmpcMatrix* r = dmpc_mat_create(total_rows, total_cols);
    if (!r) return NULL;
    int row_off = 0, col_off = 0;
    for (int k = 0; k < n_blocks; k++) {
        const DmpcMatrix* bk = blocks[k];
        for (int i = 0; i < bk->rows; i++)
            for (int j = 0; j < bk->cols; j++)
                r->data[(row_off + i) * total_cols + (col_off + j)] = bk->data[i * bk->cols + j];
        row_off += bk->rows;
        col_off += bk->cols;
    }
    return r;
}

DmpcMatrix* dmpc_mat_kron(const DmpcMatrix* a, const DmpcMatrix* b) {
    if (!a || !b) return NULL;
    int ra = a->rows, ca = a->cols, rb = b->rows, cb = b->cols;
    DmpcMatrix* r = dmpc_mat_create(ra * rb, ca * cb);
    if (!r) return NULL;
    for (int i = 0; i < ra; i++)
        for (int j = 0; j < ca; j++)
            for (int p = 0; p < rb; p++)
                for (int q = 0; q < cb; q++)
                    r->data[(i * rb + p) * (ca * cb) + (j * cb + q)] =
                        a->data[i * ca + j] * b->data[p * cb + q];
    return r;
}

/* ── Eigenvalue Analysis ───────────────────────────────── */

DmpcEigen* dmpc_eigen_create(int n) {
    DmpcEigen* e = (DmpcEigen*)calloc(1, sizeof(DmpcEigen));
    if (!e) return NULL;
    e->n = n;
    e->values = (DmpcComplex*)calloc((size_t)n, sizeof(DmpcComplex));
    e->vectors = dmpc_mat_create(n, n);
    if (!e->values || !e->vectors) { dmpc_eigen_free(e); return NULL; }
    return e;
}

void dmpc_eigen_free(DmpcEigen* e) {
    if (!e) return;
    free(e->values);
    dmpc_mat_free(e->vectors);
    free(e);
}

/* Characteristic polynomial via Faddeev-Leverrier method */
static void char_poly(const double* A, int n, double* coeff) {
    double* B = (double*)calloc((size_t)(n * n), sizeof(double));
    double* I = (double*)calloc((size_t)(n * n), sizeof(double));
    if (!B || !I) { free(B); free(I); return; }
    for (int i = 0; i < n; i++) I[i * n + i] = 1.0;
    memcpy(B, I, (size_t)(n * n) * sizeof(double));
    coeff[0] = 1.0;
    for (int k = 1; k <= n; k++) {
        double tr = 0.0;
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int j = 0; j < n; j++) s += A[i * n + j] * B[j * n + i];
            tr += s;
        }
        coeff[k] = -tr / k;
        double* Bnew = (double*)calloc((size_t)(n * n), sizeof(double));
        if (!Bnew) { free(B); free(I); return; }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                double s2 = 0.0;
                for (int l = 0; l < n; l++) s2 += A[i * n + l] * B[l * n + j];
                Bnew[i * n + j] = s2 + coeff[k] * I[i * n + j];
            }
        memcpy(B, Bnew, (size_t)(n * n) * sizeof(double));
        free(Bnew);
    }
    free(B); free(I);
}

/* Polynomial root finding via companion matrix + QR */
static void poly_roots(const double* coeff, int n, DmpcComplex* roots) {
    if (n == 0) return;
    if (n == 1) { roots[0].re = -coeff[1]/coeff[0]; roots[0].im = 0.0; return; }
    if (n == 2) {
        double a = coeff[0], b = coeff[1], c_ = coeff[2];
        double disc = b*b - 4.0*a*c_;
        if (disc >= 0) {
            double sd = sqrt(disc);
            roots[0].re = (-b + sd)/(2.0*a); roots[0].im = 0.0;
            roots[1].re = (-b - sd)/(2.0*a); roots[1].im = 0.0;
        } else {
            double sd = sqrt(-disc);
            roots[0].re = -b/(2.0*a); roots[0].im =  sd/(2.0*a);
            roots[1].re = -b/(2.0*a); roots[1].im = -sd/(2.0*a);
        }
        return;
    }
    int sz = n * n;
    double* H = (double*)calloc((size_t)sz, sizeof(double));
    if (!H) return;
    for (int i = 0; i < n-1; i++) H[i*n + i+1] = 1.0;
    for (int j = 0; j < n; j++) H[(n-1)*n + j] = -coeff[n-j] / coeff[0];
    for (int iter = 0; iter < 100; iter++) {
        for (int k = 0; k < n-1; k++) {
            double a2 = H[k*n+k], b2 = H[(k+1)*n+k];
            double r_ = sqrt(a2*a2 + b2*b2);
            if (r_ < DMPC_EPSILON) continue;
            double c_rot = a2/r_, s_rot = -b2/r_;
            for (int j = k; j < n; j++) {
                double t1 = c_rot*H[k*n+j] - s_rot*H[(k+1)*n+j];
                double t2 = s_rot*H[k*n+j] + c_rot*H[(k+1)*n+j];
                H[k*n+j] = t1; H[(k+1)*n+j] = t2;
            }
            for (int i = 0; i <= k+1 && i < n; i++) {
                double t1 =  c_rot*H[i*n+k] - s_rot*H[i*n+k+1];
                double t2 =  s_rot*H[i*n+k] + c_rot*H[i*n+k+1];
                H[i*n+k] = t1; H[i*n+k+1] = t2;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        if (i < n-1 && fabs(H[(i+1)*n+i]) > 1e-8) {
            double a3 = H[i*n+i], b3 = H[i*n+i+1], c3 = H[(i+1)*n+i], d_ = H[(i+1)*n+i+1];
            double tr2 = a3 + d_, det2 = a3*d_ - b3*c3;
            double disc2 = tr2*tr2 - 4.0*det2;
            if (disc2 >= 0) {
                double sd2 = sqrt(disc2);
                roots[i].re = (tr2+sd2)/2.0; roots[i].im = 0.0;
                roots[i+1].re = (tr2-sd2)/2.0; roots[i+1].im = 0.0;
            } else {
                double sd2 = sqrt(-disc2);
                roots[i].re = tr2/2.0; roots[i].im =  sd2/2.0;
                roots[i+1].re = tr2/2.0; roots[i+1].im = -sd2/2.0;
            }
            i++;
        } else {
            roots[i].re = H[i*n+i]; roots[i].im = 0.0;
        }
    }
    free(H);
}

DmpcEigen* dmpc_mat_eigenvalues(const DmpcMatrix* a) {
    if (!a || a->rows != a->cols || a->rows == 0) return NULL;
    int n = a->rows;
    DmpcEigen* e = dmpc_eigen_create(n);
    if (!e) return NULL;
    double* coeff = (double*)calloc((size_t)(n+1), sizeof(double));
    if (!coeff) { dmpc_eigen_free(e); return NULL; }
    char_poly(a->data, n, coeff);
    poly_roots(coeff, n, e->values);
    free(coeff);
    return e;
}

double dmpc_mat_spectral_radius(const DmpcMatrix* a) {
    DmpcEigen* e = dmpc_mat_eigenvalues(a);
    if (!e) return 0.0;
    double rho = 0.0;
    for (int i = 0; i < e->n; i++) {
        double mag = sqrt(e->values[i].re*e->values[i].re + e->values[i].im*e->values[i].im);
        if (mag > rho) rho = mag;
    }
    dmpc_eigen_free(e);
    return rho;
}

bool dmpc_mat_is_schur(const DmpcMatrix* a) {
    DmpcEigen* e = dmpc_mat_eigenvalues(a);
    if (!e) return false;
    for (int i = 0; i < e->n; i++) {
        double mag = sqrt(e->values[i].re*e->values[i].re + e->values[i].im*e->values[i].im);
        if (mag >= 1.0 - DMPC_EPSILON) { dmpc_eigen_free(e); return false; }
    }
    dmpc_eigen_free(e);
    return true;
}

bool dmpc_mat_is_hurwitz(const DmpcMatrix* a) {
    DmpcEigen* e = dmpc_mat_eigenvalues(a);
    if (!e) return false;
    for (int i = 0; i < e->n; i++)
        if (e->values[i].re >= -DMPC_EPSILON) { dmpc_eigen_free(e); return false; }
    dmpc_eigen_free(e);
    return true;
}

/* ── Agent Lifecycle ───────────────────────────────────── */

DmpcAgent* dmpc_agent_create(int id, int n, int m, int p, int horizon) {
    DmpcAgent* agent = (DmpcAgent*)calloc(1, sizeof(DmpcAgent));
    if (!agent) return NULL;
    agent->id = id; agent->n = n; agent->m = m; agent->p = p; agent->N = horizon;
    agent->A = dmpc_mat_create(n, n);
    agent->B = dmpc_mat_create(n, m);
    agent->C = dmpc_mat_create(p, n);
    agent->D = dmpc_mat_create(p, m);
    agent->Q = dmpc_mat_create(n, n);
    agent->R = dmpc_mat_create(m, m);
    agent->P = dmpc_mat_create(n, n);
    agent->x_min = dmpc_mat_create(n, 1);
    agent->x_max = dmpc_mat_create(n, 1);
    agent->u_min = dmpc_mat_create(m, 1);
    agent->u_max = dmpc_mat_create(m, 1);
    agent->x_current = dmpc_mat_create(n, 1);
    agent->x_ref = dmpc_mat_create(n, horizon + 1);
    agent->u_ref = dmpc_mat_create(m, horizon);
    agent->xf_min = dmpc_mat_create(n, 1);
    agent->xf_max = dmpc_mat_create(n, 1);
    agent->z = dmpc_mat_create(m * horizon, 1);
    agent->lambda = dmpc_mat_create(m * horizon, 1);
    agent->num_neighbors = 0;
    if (!agent->A || !agent->B || !agent->Q || !agent->R || !agent->P) {
        dmpc_agent_free(agent); return NULL;
    }
    return agent;
}

void dmpc_agent_free(DmpcAgent* agent) {
    if (!agent) return;
    dmpc_mat_free(agent->A); dmpc_mat_free(agent->B);
    dmpc_mat_free(agent->C); dmpc_mat_free(agent->D);
    dmpc_mat_free(agent->Q); dmpc_mat_free(agent->R);
    dmpc_mat_free(agent->P);
    dmpc_mat_free(agent->x_min); dmpc_mat_free(agent->x_max);
    dmpc_mat_free(agent->u_min); dmpc_mat_free(agent->u_max);
    dmpc_mat_free(agent->x_current);
    dmpc_mat_free(agent->x_ref); dmpc_mat_free(agent->u_ref);
    dmpc_mat_free(agent->xf_min); dmpc_mat_free(agent->xf_max);
    dmpc_mat_free(agent->z); dmpc_mat_free(agent->lambda);
    for (int i = 0; i < agent->num_neighbors; i++)
        dmpc_mat_free(agent->coupling_weights[i]);
    free(agent);
}

void dmpc_agent_set_dynamics(DmpcAgent* agent,
                              const double* A_data, const double* B_data,
                              const double* C_data) {
    if (!agent) return;
    if (A_data) dmpc_mat_set_all(agent->A, A_data);
    if (B_data) dmpc_mat_set_all(agent->B, B_data);
    if (C_data) dmpc_mat_set_all(agent->C, C_data);
}

void dmpc_agent_set_cost(DmpcAgent* agent, const double* Q_data, const double* R_data) {
    if (!agent) return;
    if (Q_data) dmpc_mat_set_all(agent->Q, Q_data);
    if (R_data) dmpc_mat_set_all(agent->R, R_data);
}

void dmpc_agent_set_terminal_cost(DmpcAgent* agent, const double* P_data) {
    if (!agent || !P_data) return;
    dmpc_mat_set_all(agent->P, P_data);
}

void dmpc_agent_set_constraints(DmpcAgent* agent,
                                 const double* x_min, const double* x_max,
                                 const double* u_min, const double* u_max) {
    if (!agent) return;
    if (x_min) dmpc_mat_set_all(agent->x_min, x_min);
    if (x_max) dmpc_mat_set_all(agent->x_max, x_max);
    if (u_min) dmpc_mat_set_all(agent->u_min, u_min);
    if (u_max) dmpc_mat_set_all(agent->u_max, u_max);
}

void dmpc_agent_set_current_state(DmpcAgent* agent, const double* x) {
    if (!agent || !x) return;
    dmpc_mat_set_all(agent->x_current, x);
}

void dmpc_agent_add_neighbor(DmpcAgent* agent, int neighbor_id,
                              const double* W_data, int n_j) {
    if (!agent || agent->num_neighbors >= DMPC_MAX_NEIGHBORS) return;
    int idx = agent->num_neighbors;
    agent->neighbor_ids[idx] = neighbor_id;
    agent->coupling_weights[idx] = dmpc_mat_create(agent->n, n_j);
    if (agent->coupling_weights[idx] && W_data)
        dmpc_mat_set_all(agent->coupling_weights[idx], W_data);
    agent->num_neighbors++;
}

void dmpc_agent_set_reference(DmpcAgent* agent,
                               const double* x_ref, const double* u_ref) {
    if (!agent) return;
    if (x_ref) dmpc_mat_set_all(agent->x_ref, x_ref);
    if (u_ref) dmpc_mat_set_all(agent->u_ref, u_ref);
}

/* ── Agent Rollout (forward simulation over horizon) ───── */

void dmpc_agent_rollout(const DmpcAgent* agent,
                         const DmpcMatrix* U_seq,
                         const DmpcMatrix** neighbor_states,
                         DmpcMatrix* X_pred) {
    if (!agent || !U_seq || !X_pred) return;
    int n = agent->n, m = agent->m, N = agent->N;
    /* Set initial state */
    for (int i = 0; i < n; i++)
        X_pred->data[i] = agent->x_current->data[i];
    /* Forward simulation */
    for (int t = 0; t < N; t++) {
        double* x_t   = X_pred->data + t * n;
        double* x_tp1 = X_pred->data + (t + 1) * n;
        /* x(t+1) = A*x(t) + B*u(t) + sum_j W_ij*x_j(t) */
        for (int i = 0; i < n; i++) x_tp1[i] = 0.0;
        /* A*x(t) */
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                x_tp1[i] += agent->A->data[i * n + j] * x_t[j];
        /* B*u(t) */
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
                x_tp1[i] += agent->B->data[i * m + j] * U_seq->data[t * m + j];
        /* Coupling terms: sum_j W_ij * x_j(t) */
        for (int ng = 0; ng < agent->num_neighbors; ng++) {
            if (!neighbor_states || !neighbor_states[ng]) continue;
            const DmpcMatrix* W = agent->coupling_weights[ng];
            if (!W) continue;
            for (int i = 0; i < n; i++) {
                double coupling = 0.0;
                for (int j = 0; j < W->cols; j++)
                    coupling += W->data[i * W->cols + j] * neighbor_states[ng]->data[t * W->cols + j];
                x_tp1[i] += coupling;
            }
        }
    }
}

/* ── Agent Cost Evaluation ─────────────────────────────── */

double dmpc_agent_cost(const DmpcAgent* agent,
                        const DmpcMatrix* X, const DmpcMatrix* U) {
    if (!agent || !X || !U) return 0.0;
    int n = agent->n, m = agent->m, N = agent->N;
    double cost = 0.0;
    /* Stage costs: x(t)'*Q*x(t) + u(t)'*R*u(t) */
    for (int t = 0; t < N; t++) {
        double* xt = X->data + t * n;
        double* ut = U->data + t * m;
        /* x'*Q*x */
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                cost += xt[i] * agent->Q->data[i * n + j] * xt[j];
        /* u'*R*u */
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++)
                cost += ut[i] * agent->R->data[i * m + j] * ut[j];
    }
    /* Terminal cost: x(N)'*P*x(N) */
    double* xN = X->data + N * n;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            cost += xN[i] * agent->P->data[i * n + j] * xN[j];
    /* Note: tracking terms (x - x_ref) would be added here for tracking MPC */
    return 0.5 * cost;
}

/* ── Agent Single Step ─────────────────────────────────── */

void dmpc_agent_step(DmpcAgent* agent, const DmpcMatrix* u,
                      const DmpcMatrix** neighbor_x, DmpcMatrix* x_next) {
    if (!agent || !u || !x_next) return;
    int n = agent->n, m = agent->m;
    for (int i = 0; i < n; i++) x_next->data[i] = 0.0;
    /* A*x_current */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            x_next->data[i] += agent->A->data[i * n + j] * agent->x_current->data[j];
    /* B*u */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++)
            x_next->data[i] += agent->B->data[i * m + j] * u->data[j];
    /* Neighbor coupling */
    for (int ng = 0; ng < agent->num_neighbors; ng++) {
        if (!neighbor_x || !neighbor_x[ng]) continue;
        const DmpcMatrix* W = agent->coupling_weights[ng];
        if (!W) continue;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < W->cols; j++)
                x_next->data[i] += W->data[i * W->cols + j] * neighbor_x[ng]->data[j];
    }
}

/* ── Utility ───────────────────────────────────────────── */

double dmpc_max(double a, double b) { return (a > b) ? a : b; }
double dmpc_min(double a, double b) { return (a < b) ? a : b; }
bool dmpc_is_zero(double x) { return fabs(x) < DMPC_EPSILON; }
bool dmpc_is_equal(double a, double b) { return fabs(a - b) < DMPC_EPSILON; }

/* ── Graph Operations ──────────────────────────────────── */

DmpcGraph* dmpc_graph_create(int num_agents) {
    if (num_agents <= 0 || num_agents > DMPC_MAX_AGENTS) return NULL;
    DmpcGraph* g = (DmpcGraph*)calloc(1, sizeof(DmpcGraph));
    if (!g) return NULL;
    g->num_agents = num_agents;
    g->laplacian = dmpc_mat_create(num_agents, num_agents);
    if (!g->laplacian) { free(g); return NULL; }
    g->is_connected = false;
    g->algebraic_connectivity = 0.0;
    g->diameter = 0;
    return g;
}

void dmpc_graph_free(DmpcGraph* g) {
    if (!g) return;
    dmpc_mat_free(g->laplacian);
    free(g);
}

void dmpc_graph_add_edge(DmpcGraph* g, int i, int j) {
    if (!g || i < 0 || i >= g->num_agents || j < 0 || j >= g->num_agents) return;
    if (i == j) return;
    if (!g->adjacency[i][j]) {
        g->adjacency[i][j] = 1;
        g->adjacency[j][i] = 1;
        g->degree[i]++; g->degree[j]++;
    }
}

void dmpc_graph_build_laplacian(DmpcGraph* g) {
    if (!g) return;
    int n = g->num_agents;
    dmpc_mat_zero(g->laplacian);
    for (int i = 0; i < n; i++) {
        g->laplacian->data[i * n + i] = (double)g->degree[i];
        for (int j = 0; j < n; j++)
            if (g->adjacency[i][j])
                g->laplacian->data[i * n + j] = -1.0;
    }
}

/* Check graph connectivity via Laplacian rank */
bool dmpc_graph_is_connected(const DmpcGraph* g) {
    if (!g || g->num_agents <= 1) return (g && g->num_agents <= 1);
    int n = g->num_agents;
    /* DFS from node 0 */
    bool visited[DMPC_MAX_AGENTS] = {false};
    int stack[DMPC_MAX_AGENTS], top = 0;
    stack[top++] = 0; visited[0] = true;
    while (top > 0) {
        int u = stack[--top];
        for (int v = 0; v < n; v++) {
            if (g->adjacency[u][v] && !visited[v]) {
                visited[v] = true;
                stack[top++] = v;
            }
        }
    }
    for (int i = 0; i < n; i++) if (!visited[i]) return false;
    return true;
}

/* Estimate λ_2 via power iteration on (d_max*I - L) */
double dmpc_graph_algebraic_connectivity(const DmpcGraph* g) {
    if (!g || g->num_agents <= 1) return 0.0;
    int n = g->num_agents;
    /* Compute largest eigenvalue via power iteration */
    double* v = (double*)calloc((size_t)n, sizeof(double));
    if (!v) return 0.0;
    for (int i = 0; i < n; i++) v[i] = 1.0 / sqrt((double)n);
    double lambda_max = 0.0;
    for (int iter = 0; iter < 50; iter++) {
        double* Lv = (double*)calloc((size_t)n, sizeof(double));
        if (!Lv) break;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                Lv[i] += g->laplacian->data[i * n + j] * v[j];
        double norm = 0.0;
        for (int i = 0; i < n; i++) norm += Lv[i]*Lv[i];
        norm = sqrt(norm);
        if (norm < DMPC_EPSILON) { free(Lv); break; }
        lambda_max = 0.0;
        for (int i = 0; i < n; i++) { v[i] = Lv[i]/norm; lambda_max += v[i]*Lv[i]; }
        free(Lv);
    }
    /* λ_2: estimate via removing mean from v and recomputing */
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += v[i];
    mean /= n;
    for (int i = 0; i < n; i++) v[i] -= mean;
    double* Lv2 = (double*)calloc((size_t)n, sizeof(double));
    if (Lv2) {
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                Lv2[i] += g->laplacian->data[i*n+j] * v[j];
        double num = 0.0, den = 0.0;
        for (int i = 0; i < n; i++) { num += v[i]*Lv2[i]; den += v[i]*v[i]; }
        lambda_max = (den > DMPC_EPSILON) ? num/den : lambda_max;
        free(Lv2);
    }
    free(v);
    return (lambda_max > 0) ? lambda_max : 0.0;
}

/* BFS to compute diameter */
int dmpc_graph_diameter(const DmpcGraph* g) {
    if (!g || g->num_agents <= 1) return 0;
    int n = g->num_agents, dia = 0;
    for (int src = 0; src < n; src++) {
        int dist[DMPC_MAX_AGENTS];
        for (int i = 0; i < n; i++) dist[i] = -1;
        int queue[DMPC_MAX_AGENTS], head = 0, tail = 0;
        queue[tail++] = src; dist[src] = 0;
        while (head < tail) {
            int u = queue[head++];
            for (int v = 0; v < n; v++) {
                if (g->adjacency[u][v] && dist[v] < 0) {
                    dist[v] = dist[u] + 1;
                    if (dist[v] > dia) dia = dist[v];
                    queue[tail++] = v;
                }
            }
        }
    }
    return dia;
}

/* ── Configuration ─────────────────────────────────────── */

DmpcConfig dmpc_config_default(void) {
    DmpcConfig cfg;
    cfg.algorithm = DMPC_ADMM_CONSENSUS;
    cfg.coupling_type = DMPC_COUPLING_STATE;
    cfg.max_iterations = 100;
    cfg.convergence_tol = 1e-4;
    cfg.consensus_rho = 1.0;
    cfg.dual_step_size = 0.01;
    cfg.use_warm_start = true;
    cfg.enforce_terminal_constraint = true;
    cfg.use_soft_constraints = false;
    cfg.slack_penalty = 1e3;
    cfg.sample_time = 0.1;
    cfg.prediction_horizon = 10;
    return cfg;
}

void dmpc_config_print(const DmpcConfig* cfg) {
    if (!cfg) return;
    const char* algo_names[] = {"SEQUENTIAL","JACOBI","ADMM_CONSENSUS",
                                 "DUAL_DECOMPOSITION","ALADIN"};
    printf("DMPC Config:\n");
    printf("  Algorithm:         %s\n", algo_names[cfg->algorithm]);
    printf("  Max iterations:    %d\n", cfg->max_iterations);
    printf("  Convergence tol:   %e\n", cfg->convergence_tol);
    printf("  Prediction horizon: %d\n", cfg->prediction_horizon);
    printf("  Sample time:       %.4f\n", cfg->sample_time);
    printf("  Warm start:        %s\n", cfg->use_warm_start ? "yes" : "no");
}

/*
 * References:
 * Rawlings, Mayne, Diehl (2017): MPC Theory, Computation, Design. Nob Hill.
 * Boyd et al. (2011): Distributed Optimization and Statistical Learning via ADMM.
 * Golub & Van Loan (2013): Matrix Computations, 4th ed. JHU Press.
 * Olfati-Saber, Fax, Murray (2007): Consensus in multi-agent systems. Proc IEEE.
 */
