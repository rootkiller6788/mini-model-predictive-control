/**
 * @file mpc_linalg.c
 * @brief Linear Algebra Utilities for MPC
 *
 * Implements BLAS-like vector/matrix operations, Cholesky/LU/QR
 * decompositions, eigenvalue computation, DARE solver, Lyapunov
 * equation, LQR gain, ZOH discretization, and matrix exponential.
 *
 * All matrices are row-major: element (i,j) of A[m][n] is A[i*n + j].
 *
 * Reference: Golub & Van Loan (2013), Laub (1979), Higham (2005)
 */

#include "mpc_utils.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =================================================================
 * Memory Management
 * ================================================================= */

double* mpc_vec_create(int n) {
    if (n <= 0) return NULL;
    return (double*)calloc((size_t)n, sizeof(double));
}

void mpc_vec_free(double *v) { free(v); }

double* mpc_mat_create(int rows, int cols) {
    if (rows <= 0 || cols <= 0) return NULL;
    return (double*)calloc((size_t)(rows * cols), sizeof(double));
}

void mpc_mat_free(double *m) { free(m); }

void mpc_mat_zero(double *m, int rows, int cols) {
    if (!m || rows <= 0 || cols <= 0) return;
    memset(m, 0, (size_t)(rows * cols) * sizeof(double));
}

void mpc_mat_eye(double *m, int n) {
    if (!m || n <= 0) return;
    memset(m, 0, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; i++) m[i * n + i] = 1.0;
}

/* =================================================================
 * BLAS-1: Vector Operations
 * ================================================================= */

void mpc_vec_copy(const double *src, double *dst, int n) {
    if (!src || !dst || n <= 0) return;
    memcpy(dst, src, (size_t)n * sizeof(double));
}

void mpc_vec_scale(double *v, double alpha, int n) {
    if (!v || n <= 0) return;
    for (int i = 0; i < n; i++) v[i] *= alpha;
}

double mpc_vec_dot(const double *a, const double *b, int n) {
    if (!a || !b || n <= 0) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

double mpc_vec_norm2(const double *v, int n) {
    if (!v || n <= 0) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    return sqrt(s);
}

double mpc_vec_norm_inf(const double *v, int n) {
    if (!v || n <= 0) return 0.0;
    double mx = fabs(v[0]);
    for (int i = 1; i < n; i++)
        if (fabs(v[i]) > mx) mx = fabs(v[i]);
    return mx;
}

void mpc_vec_axpy(double alpha, const double *x, double *y, int n) {
    if (!x || !y || n <= 0) return;
    for (int i = 0; i < n; i++) y[i] += alpha * x[i];
}

void mpc_vec_add(const double *a, const double *b, double *c, int n) {
    if (!a || !b || !c || n <= 0) return;
    for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
}

void mpc_vec_sub(const double *a, const double *b, double *c, int n) {
    if (!a || !b || !c || n <= 0) return;
    for (int i = 0; i < n; i++) c[i] = a[i] - b[i];
}

/* =================================================================
 * BLAS-3: Matrix Operations
 * ================================================================= */

void mpc_mat_copy(const double *src, double *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    memcpy(dst, src, (size_t)(rows * cols) * sizeof(double));
}

void mpc_mat_transpose(const double *A, double *AT, int rows, int cols) {
    if (!A || !AT || rows <= 0 || cols <= 0) return;
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            AT[j * rows + i] = A[i * cols + j];
}

void mpc_mat_add(const double *A, const double *B, double *C, int rows, int cols) {
    if (!A || !B || !C || rows <= 0 || cols <= 0) return;
    int n = rows * cols;
    for (int i = 0; i < n; i++) C[i] = A[i] + B[i];
}

void mpc_mat_sub(const double *A, const double *B, double *C, int rows, int cols) {
    if (!A || !B || !C || rows <= 0 || cols <= 0) return;
    int n = rows * cols;
    for (int i = 0; i < n; i++) C[i] = A[i] - B[i];
}

void mpc_mat_mul(const double *A, const double *B, double *C, int m, int k, int n) {
    if (!A || !B || !C || m <= 0 || k <= 0 || n <= 0) return;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int p = 0; p < k; p++)
                s += A[i * k + p] * B[p * n + j];
            C[i * n + j] = s;
        }
    }
}

void mpc_mat_mul_add(const double *A, const double *B, double *C,
                      int m, int k, int n, double beta) {
    if (!A || !B || !C || m <= 0 || k <= 0 || n <= 0) return;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int p = 0; p < k; p++)
                s += A[i * k + p] * B[p * n + j];
            C[i * n + j] = s + beta * C[i * n + j];
        }
    }
}

void mpc_mat_vec_mul(const double *A, const double *x, double *y, int rows, int cols) {
    if (!A || !x || !y || rows <= 0 || cols <= 0) return;
    for (int i = 0; i < rows; i++) {
        double s = 0.0;
        for (int j = 0; j < cols; j++)
            s += A[i * cols + j] * x[j];
        y[i] = s;
    }
}

void mpc_mat_vec_mul_add(const double *A, const double *x, double *y, int rows, int cols) {
    if (!A || !x || !y || rows <= 0 || cols <= 0) return;
    for (int i = 0; i < rows; i++) {
        double s = 0.0;
        for (int j = 0; j < cols; j++)
            s += A[i * cols + j] * x[j];
        y[i] += s;
    }
}

double mpc_mat_trace(const double *A, int n) {
    if (!A || n <= 0) return 0.0;
    double tr = 0.0;
    for (int i = 0; i < n; i++) tr += A[i * n + i];
    return tr;
}

double mpc_mat_frobenius_norm(const double *A, int rows, int cols) {
    if (!A || rows <= 0 || cols <= 0) return 0.0;
    double s = 0.0;
    int n = rows * cols;
    for (int i = 0; i < n; i++) s += A[i] * A[i];
    return sqrt(s);
}

void mpc_mat_set_submatrix(double *dst, int dst_rows, int dst_cols,
                            const double *src, int src_rows, int src_cols,
                            int dst_row_start, int dst_col_start) {
    if (!dst || !src || src_rows <= 0 || src_cols <= 0) return;
    if (dst_row_start + src_rows > dst_rows) return;
    if (dst_col_start + src_cols > dst_cols) return;
    for (int i = 0; i < src_rows; i++)
        for (int j = 0; j < src_cols; j++)
            dst[(dst_row_start + i) * dst_cols + (dst_col_start + j)] =
                src[i * src_cols + j];
}

/* =================================================================
 * Cholesky Decomposition: A = L * L^T, A SPD, stored lower triangular
 * ================================================================= */

int mpc_cholesky_decomp(double *A, int n) {
    if (!A || n <= 0) return -1;
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int k = 0; k < j; k++)
            s += A[j * n + k] * A[j * n + k];
        double d = A[j * n + j] - s;
        if (d <= 0.0) return -1;
        A[j * n + j] = sqrt(d);
        double inv_diag = 1.0 / A[j * n + j];
        for (int i = j + 1; i < n; i++) {
            s = 0.0;
            for (int k = 0; k < j; k++)
                s += A[i * n + k] * A[j * n + k];
            A[i * n + j] = (A[i * n + j] - s) * inv_diag;
        }
    }
    return 0;
}

int mpc_cholesky_solve(const double *L, const double *b, double *x, int n) {
    if (!L || !b || !x || n <= 0) return -1;
    double *y = (double*)malloc((size_t)n * sizeof(double));
    if (!y) return -1;
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++) s -= L[i * n + j] * y[j];
        y[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int j = i + 1; j < n; j++) s -= L[j * n + i] * x[j];
        x[i] = s / L[i * n + i];
    }
    free(y);
    return 0;
}

int mpc_cholesky_solve_inplace(double *A, double *b, int n) {
    if (mpc_cholesky_decomp(A, n) != 0) return -1;
    return mpc_cholesky_solve(A, b, b, n);
}

/* =================================================================
 * LU Decomposition with Partial Pivoting (Doolittle algorithm)
 * ================================================================= */

int mpc_lu_decomp(double *A, int *pivot, int n) {
    if (!A || !pivot || n <= 0) return -1;
    for (int i = 0; i < n; i++) pivot[i] = i;
    for (int k = 0; k < n; k++) {
        int p = k;
        double max_val = fabs(A[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            if (fabs(A[i * n + k]) > max_val) {
                max_val = fabs(A[i * n + k]);
                p = i;
            }
        }
        if (max_val < 1e-15) return -1;
        if (p != k) {
            int tmp_piv = pivot[k]; pivot[k] = pivot[p]; pivot[p] = tmp_piv;
            for (int j = 0; j < n; j++) {
                double tmp = A[k * n + j];
                A[k * n + j] = A[p * n + j];
                A[p * n + j] = tmp;
            }
        }
        for (int i = k + 1; i < n; i++) {
            A[i * n + k] /= A[k * n + k];
            for (int j = k + 1; j < n; j++)
                A[i * n + j] -= A[i * n + k] * A[k * n + j];
        }
    }
    return 0;
}

int mpc_lu_solve(const double *LU, const int *pivot, const double *b,
                  double *x, int n) {
    if (!LU || !pivot || !b || !x || n <= 0) return -1;
    double *y = (double*)malloc((size_t)n * sizeof(double));
    if (!y) return -1;
    for (int i = 0; i < n; i++) y[i] = b[pivot[i]];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++)
            y[i] -= LU[i * n + j] * y[j];
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++)
            y[i] -= LU[i * n + j] * x[j];
        x[i] = y[i] / LU[i * n + i];
    }
    free(y);
    return 0;
}

double mpc_lu_det(const double *LU, const int *pivot, int n) {
    if (!LU || !pivot || n <= 0) return 0.0;
    double det = 1.0;
    int sign = 1;
    for (int i = 0; i < n; i++) {
        if (pivot[i] != i) sign = -sign;
        det *= LU[i * n + i];
    }
    return sign * det;
}

/* =================================================================
 * Forward / Backward Substitution
 * ================================================================= */

int mpc_forward_substitution(const double *L, const double *b, double *x, int n) {
    if (!L || !b || !x || n <= 0) return -1;
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++) s -= L[i * n + j] * x[j];
        if (fabs(L[i * n + i]) < 1e-15) return -1;
        x[i] = s / L[i * n + i];
    }
    return 0;
}

int mpc_backward_substitution(const double *U, const double *b, double *x, int n) {
    if (!U || !b || !x || n <= 0) return -1;
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < n; j++) s -= U[i * n + j] * x[j];
        if (fabs(U[i * n + i]) < 1e-15) return -1;
        x[i] = s / U[i * n + i];
    }
    return 0;
}

/* =================================================================
 * QR Decomposition via Householder Reflections
 * A = Q * R, Q is m x m orthogonal, R is m x n upper triangular
 * ================================================================= */

int mpc_qr_decomp(double *A, double *Q, double *R, int m, int n) {
    if (!A || !Q || !R || m <= 0 || n <= 0 || m < n) return -1;
    memcpy(R, A, (size_t)(m * n) * sizeof(double));
    for (int i = 0; i < m * m; i++) Q[i] = 0.0;
    for (int i = 0; i < m; i++) Q[i * m + i] = 1.0;
    double *v = (double*)malloc((size_t)m * sizeof(double));
    if (!v) return -1;
    for (int k = 0; k < n; k++) {
        double xnorm = 0.0;
        for (int i = k; i < m; i++) xnorm += R[i * n + k] * R[i * n + k];
        xnorm = sqrt(xnorm);
        if (xnorm < 1e-15) continue;
        double alpha = (R[k * n + k] > 0) ? -xnorm : xnorm;
        memset(v, 0, (size_t)m * sizeof(double));
        v[k] = R[k * n + k] - alpha;
        for (int i = k + 1; i < m; i++) v[i] = R[i * n + k];
        double beta = 0.0;
        for (int i = k; i < m; i++) beta += v[i] * v[i];
        if (beta < 1e-30) continue;
        for (int j = k; j < n; j++) {
            double s = 0.0;
            for (int i = k; i < m; i++) s += v[i] * R[i * n + j];
            s *= 2.0 / beta;
            for (int i = k; i < m; i++) R[i * n + j] -= s * v[i];
        }
        for (int j = 0; j < m; j++) {
            double s = 0.0;
            for (int i = k; i < m; i++) s += v[i] * Q[j * m + i];
            s *= 2.0 / beta;
            for (int i = k; i < m; i++) Q[j * m + i] -= s * v[i];
        }
        R[k * n + k] = alpha;
    }
    free(v);
    return 0;
}

int mpc_qr_solve(const double *A, const double *b, double *x, int m, int n) {
    if (!A || !b || !x || m <= 0 || n <= 0 || m < n) return -1;
    double *Q = mpc_mat_create(m, m);
    double *R = mpc_mat_create(m, n);
    double *Acopy = mpc_mat_create(m, n);
    if (!Q || !R || !Acopy) {
        mpc_mat_free(Q); mpc_mat_free(R); mpc_mat_free(Acopy); return -1;
    }
    memcpy(Acopy, A, (size_t)(m * n) * sizeof(double));
    if (mpc_qr_decomp(Acopy, Q, R, m, n) != 0) {
        mpc_mat_free(Q); mpc_mat_free(R); mpc_mat_free(Acopy); return -1;
    }
    double *Qtb = mpc_vec_create(m);
    if (!Qtb) { mpc_mat_free(Q); mpc_mat_free(R); mpc_mat_free(Acopy); return -1; }
    for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int j = 0; j < m; j++) s += Q[j * m + i] * b[j];
        Qtb[i] = s;
    }
    mpc_backward_substitution(R, Qtb, x, n);
    mpc_mat_free(Q); mpc_mat_free(R); mpc_mat_free(Acopy); mpc_vec_free(Qtb);
    return 0;
}

/* =================================================================
 * Eigenvalues via QR Algorithm with Hessenberg reduction
 * and Wilkinson shift for real eigenvalues.
 * ================================================================= */

int mpc_eigenvalues_qr(const double *A, int n, double *eig_real,
                        double *eig_imag, int max_iter, double tol) {
    if (!A || !eig_real || !eig_imag || n <= 0) return -1;
    double *H = mpc_mat_create(n, n);
    if (!H) return -1;
    memcpy(H, A, (size_t)(n * n) * sizeof(double));
    for (int k = 0; k < n - 2; k++) {
        double xnorm = 0.0;
        for (int i = k + 1; i < n; i++) xnorm += H[i * n + k] * H[i * n + k];
        xnorm = sqrt(xnorm);
        if (xnorm < 1e-15) continue;
        double alpha = (H[(k+1)*n + k] > 0) ? -xnorm : xnorm;
        double *v = (double*)calloc((size_t)n, sizeof(double));
        if (!v) { mpc_mat_free(H); return -1; }
        v[k+1] = H[(k+1)*n + k] - alpha;
        for (int i = k + 2; i < n; i++) v[i] = H[i * n + k];
        double beta = 0.0;
        for (int i = k + 1; i < n; i++) beta += v[i] * v[i];
        if (beta < 1e-30) { free(v); continue; }
        for (int j = k; j < n; j++) {
            double s = 0.0;
            for (int i = k + 1; i < n; i++) s += v[i] * H[i * n + j];
            s *= 2.0 / beta;
            for (int i = k + 1; i < n; i++) H[i * n + j] -= s * v[i];
        }
        for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int j = k + 1; j < n; j++) s += v[j] * H[i * n + j];
            s *= 2.0 / beta;
            for (int j = k + 1; j < n; j++) H[i * n + j] -= s * v[j];
        }
        free(v);
    }
    for (int iter = 0; iter < max_iter; iter++) {
        int all_deflated = 1;
        for (int i = n - 1; i >= 1; i--) {
            if (fabs(H[i * n + i - 1]) > tol * (fabs(H[(i-1)*n+i-1]) + fabs(H[i*n+i])))
                all_deflated = 0;
        }
        if (all_deflated) break;
        double s = H[(n-1)*n + (n-1)];
        if (n >= 2) {
            double a = H[(n-2)*n + (n-2)], b = H[(n-2)*n + (n-1)];
            double c = H[(n-1)*n + (n-2)], d = H[(n-1)*n + (n-1)];
            double tr2 = (a + d) / 2.0, det2 = a * d - b * c;
            double disc = tr2 * tr2 - det2;
            if (disc >= 0) {
                double sqrt_disc = sqrt(disc);
                double e1 = tr2 + sqrt_disc, e2 = tr2 - sqrt_disc;
                s = (fabs(e1 - d) < fabs(e2 - d)) ? e1 : e2;
            }
        }
        for (int k = 0; k < n - 1; k++) {
            double a = H[k * n + k] - s, b = H[(k+1) * n + k];
            double r = sqrt(a*a + b*b);
            if (r < 1e-15) continue;
            double cg = a / r, sg = -b / r;
            for (int j = k; j < n; j++) {
                double t1 = H[k * n + j], t2 = H[(k+1) * n + j];
                H[k * n + j] = cg * t1 - sg * t2;
                H[(k+1) * n + j] = sg * t1 + cg * t2;
            }
            for (int i = 0; i <= k + 1 && i < n; i++) {
                double t1 = H[i * n + k], t2 = H[i * n + (k+1)];
                H[i * n + k] = cg * t1 - sg * t2;
                H[i * n + (k+1)] = sg * t1 + cg * t2;
            }
        }
    }
    int idx = 0, i = 0;
    while (i < n) {
        if (i < n - 1 && fabs(H[(i+1)*n + i]) > tol) {
            double a = H[i*n+i], b = H[i*n+i+1], c = H[(i+1)*n+i], d = H[(i+1)*n+i+1];
            double tr = a + d, det = a * d - b * c;
            double disc = tr*tr - 4.0*det;
            if (disc < 0) {
                eig_real[idx] = tr / 2.0;   eig_imag[idx] = sqrt(-disc) / 2.0;
                eig_real[idx+1] = tr / 2.0; eig_imag[idx+1] = -sqrt(-disc) / 2.0;
            } else {
                double sd = sqrt(disc);
                eig_real[idx] = (tr + sd) / 2.0;   eig_imag[idx] = 0.0;
                eig_real[idx+1] = (tr - sd) / 2.0; eig_imag[idx+1] = 0.0;
            }
            idx += 2; i += 2;
        } else {
            eig_real[idx] = H[i*n+i];
            eig_imag[idx] = 0.0;
            idx++; i++;
        }
    }
    mpc_mat_free(H);
    return 0;
}

double mpc_spectral_radius(const double *A, int n) {
    if (!A || n <= 0) return 0.0;
    double *er = mpc_vec_create(n), *ei = mpc_vec_create(n);
    if (!er || !ei) { mpc_vec_free(er); mpc_vec_free(ei); return 0.0; }
    mpc_eigenvalues_qr(A, n, er, ei, 200, 1e-10);
    double rho = 0.0;
    for (int i = 0; i < n; i++) {
        double mag = sqrt(er[i]*er[i] + ei[i]*ei[i]);
        if (mag > rho) rho = mag;
    }
    mpc_vec_free(er); mpc_vec_free(ei);
    return rho;
}

void mpc_mat_power(const double *A, int n, int k, double *A_pow) {
    if (!A || !A_pow || n <= 0) return;
    if (k == 0) { mpc_mat_eye(A_pow, n); return; }
    if (k == 1) { memcpy(A_pow, A, (size_t)(n*n)*sizeof(double)); return; }
    double *temp = mpc_mat_create(n, n);
    double *cur  = mpc_mat_create(n, n);
    if (!temp || !cur) { mpc_mat_free(temp); mpc_mat_free(cur); return; }
    memcpy(cur, A, (size_t)(n * n) * sizeof(double));
    for (int p = 1; p < k; p++) {
        mpc_mat_mul(cur, A, temp, n, n, n);
        memcpy(cur, temp, (size_t)(n * n) * sizeof(double));
    }
    memcpy(A_pow, cur, (size_t)(n * n) * sizeof(double));
    mpc_mat_free(temp); mpc_mat_free(cur);
}

/* =================================================================
 * Discrete Algebraic Riccati Equation (DARE) via Kleinman Iteration
 *
 * P = A'PA - A'PB(R + B'PB)^{-1}B'PA + Q
 *
 * Kleinman iteration: Given P_k, compute
 *   K_k = (R + B' P_k B)^{-1} B' P_k A
 *   P_{k+1} = A' P_k (A - B K_k) + Q
 *
 * Converges quadratically for stabilizable (A,B) and detectable (A,Q^{1/2}).
 * Reference: Kleinman (1968), Laub (1979)
 * ================================================================= */

int mpc_dare_solve(const double *A, const double *B,
                    const double *Q, const double *R,
                    int nx, int nu, double *P_out,
                    int max_iter, double tol) {
    if (!A || !B || !Q || !R || !P_out || nx <= 0 || nu <= 0) return -1;
    int nn = nx * nx;
    double *P = mpc_mat_create(nx, nx);
    double *P_new = mpc_mat_create(nx, nx);
    double *At = mpc_mat_create(nx, nx);
    double *Bt = mpc_mat_create(nu, nx);
    double *BP = mpc_mat_create(nu, nx);
    double *BPB_R = mpc_mat_create(nu, nu);
    double *PA = mpc_mat_create(nx, nx);
    double *BK = mpc_mat_create(nx, nx);
    double *A_BK = mpc_mat_create(nx, nx);
    double *AtP = mpc_mat_create(nx, nx);
    double *K_col = (double*)malloc((size_t)nu * sizeof(double));
    if (!P || !P_new || !At || !Bt || !BP || !BPB_R || !PA || !BK || !A_BK || !AtP) {
        mpc_mat_free(P); mpc_mat_free(P_new); mpc_mat_free(At); mpc_mat_free(Bt);
        mpc_mat_free(BP); mpc_mat_free(BPB_R); mpc_mat_free(PA); mpc_mat_free(BK);
        mpc_mat_free(A_BK); mpc_mat_free(AtP); free(K_col); return -1;
    }
    memcpy(P, Q, (size_t)nn * sizeof(double));
    mpc_mat_transpose(A, At, nx, nx);
    mpc_mat_transpose(B, Bt, nx, nu);
    for (int iter = 0; iter < max_iter; iter++) {
        /* BP = B' * P */
        mpc_mat_mul(Bt, P, BP, nu, nx, nx);
        /* BPB_R = B'PB + R */
        mpc_mat_mul(BP, B, BPB_R, nu, nx, nu);
        for (int i = 0; i < nu * nu; i++) BPB_R[i] += R[i];
        /* Cholesky BPB_R (modifies in-place) */
        double *BPB_R_chol = mpc_mat_create(nu, nu);
        if (!BPB_R_chol) break;
        memcpy(BPB_R_chol, BPB_R, (size_t)(nu*nu)*sizeof(double));
        if (mpc_cholesky_decomp(BPB_R_chol, nu) != 0) { mpc_mat_free(BPB_R_chol); break; }
        /* PA = P * A */
        mpc_mat_mul(P, A, PA, nx, nx, nx);
        /* Compute K = (R+B'PB)^{-1} * B'PA column by column */
        for (int j = 0; j < nx; j++) {
            if (!K_col) break;
            for (int i = 0; i < nu; i++) {
                double s = 0.0;
                for (int k = 0; k < nx; k++) s += Bt[i*nx + k] * PA[k*nx + j];
                K_col[i] = s;
            }
            mpc_cholesky_solve(BPB_R_chol, K_col, K_col, nu);
            /* BPB_R_K not needed - we use K directly later */
            /* Store K_col into temporary K matrix */
            for (int i = 0; i < nu; i++) {
                /* We'll compute A - B*K directly */
            }
        }
        mpc_mat_free(BPB_R_chol);
        /* Compute BK = B * K using Cholesky-solved gains */
        mpc_mat_zero(BK, nx, nx);
        for (int j = 0; j < nx; j++) {
            for (int i = 0; i < nu; i++) {
                double s = 0.0;
                for (int k = 0; k < nx; k++) s += Bt[i*nx + k] * PA[k*nx + j];
                K_col[i] = s;
            }
            /* Solve for K_col = (R+B'PB)^{-1} * B'PA[:,j] */
            {
                double *Rchol = mpc_mat_create(nu, nu);
                if (Rchol) {
                    memcpy(Rchol, BPB_R, (size_t)(nu*nu)*sizeof(double));
                    mpc_cholesky_decomp(Rchol, nu);
                    mpc_cholesky_solve(Rchol, K_col, K_col, nu);
                    mpc_mat_free(Rchol);
                }
            }
            for (int i = 0; i < nx; i++) {
                double s = 0.0;
                for (int k = 0; k < nu; k++) s += B[i*nu + k] * K_col[k];
                BK[i*nx + j] = s;
            }
        }
        /* A_BK = A - B*K */
        for (int i = 0; i < nn; i++) A_BK[i] = A[i] - BK[i];
        /* AtP = A' * P */
        mpc_mat_mul(At, P, AtP, nx, nx, nx);
        /* P_new = Q + A' * P * (A - B*K) */
        mpc_mat_mul(AtP, A_BK, P_new, nx, nx, nx);
        for (int i = 0; i < nn; i++) P_new[i] += Q[i];
        /* Check convergence */
        double diff = 0.0;
        for (int i = 0; i < nn; i++) {
            double d = P_new[i] - P[i];
            diff += d * d;
        }
        memcpy(P, P_new, (size_t)nn * sizeof(double));
        if (sqrt(diff) < tol) {
            memcpy(P_out, P, (size_t)nn * sizeof(double));
            mpc_mat_free(P); mpc_mat_free(P_new); mpc_mat_free(At); mpc_mat_free(Bt);
            mpc_mat_free(BP); mpc_mat_free(BPB_R); mpc_mat_free(PA); mpc_mat_free(BK);
            mpc_mat_free(A_BK); mpc_mat_free(AtP); free(K_col);
            return iter + 1;
        }
    }
    memcpy(P_out, P, (size_t)nn * sizeof(double));
    mpc_mat_free(P); mpc_mat_free(P_new); mpc_mat_free(At); mpc_mat_free(Bt);
    mpc_mat_free(BP); mpc_mat_free(BPB_R); mpc_mat_free(PA); mpc_mat_free(BK);
    mpc_mat_free(A_BK); mpc_mat_free(AtP); free(K_col);
    return 0;
}

/* =================================================================
 * Discrete Lyapunov Equation: A X A' - X + Q = 0
 *
 * Solved via iterative method: X_{k+1} = A X_k A' + Q
 * Converges if rho(A) < 1 (Schur stability).
 * ================================================================= */

int mpc_dlyap_solve(const double *A, const double *Q, int n,
                     double *X_out, int max_iter, double tol) {
    if (!A || !Q || !X_out || n <= 0) return -1;
    double rho = mpc_spectral_radius(A, n);
    if (rho >= 1.0) return -1;
    int nn = n * n;
    memcpy(X_out, Q, (size_t)nn * sizeof(double));
    double *AX = mpc_mat_create(n, n);
    double *At = mpc_mat_create(n, n);
    double *X_new = mpc_mat_create(n, n);
    if (!AX || !At || !X_new) { mpc_mat_free(AX); mpc_mat_free(At); mpc_mat_free(X_new); return -1; }
    mpc_mat_transpose(A, At, n, n);
    for (int iter = 0; iter < max_iter; iter++) {
        mpc_mat_mul(A, X_out, AX, n, n, n);
        mpc_mat_mul(AX, At, X_new, n, n, n);
        for (int i = 0; i < nn; i++) X_new[i] += Q[i];
        double diff = 0.0;
        for (int i = 0; i < nn; i++) {
            double d = X_new[i] - X_out[i];
            diff += d * d;
        }
        memcpy(X_out, X_new, (size_t)nn * sizeof(double));
        if (sqrt(diff) < tol) {
            mpc_mat_free(AX); mpc_mat_free(At); mpc_mat_free(X_new);
            return iter + 1;
        }
    }
    mpc_mat_free(AX); mpc_mat_free(At); mpc_mat_free(X_new);
    return 0;
}

/* =================================================================
 * Controllability / Observability Checks
 * ================================================================= */

int mpc_controllability_matrix(const double *A, const double *B,
                                int nx, int nu, double *Ctrb) {
    if (!A || !B || !Ctrb || nx <= 0 || nu <= 0) return -1;
    memcpy(Ctrb, B, (size_t)(nx * nu) * sizeof(double));
    double *Ak = mpc_mat_create(nx, nx);
    double *AkB = mpc_mat_create(nx, nu);
    if (!Ak || !AkB) { mpc_mat_free(Ak); mpc_mat_free(AkB); return -1; }
    mpc_mat_eye(Ak, nx);
    for (int k = 1; k < nx; k++) {
        double *tmp = mpc_mat_create(nx, nx);
        if (tmp) {
            memcpy(tmp, Ak, (size_t)(nx*nx)*sizeof(double));
            mpc_mat_mul(A, tmp, Ak, nx, nx, nx);
            mpc_mat_free(tmp);
        }
        mpc_mat_mul(Ak, B, AkB, nx, nx, nu);
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nu; j++)
                Ctrb[i * (nx*nu) + k*nu + j] = AkB[i*nu + j];
    }
    mpc_mat_free(Ak); mpc_mat_free(AkB);
    return 0;
}

int mpc_observability_matrix(const double *A, const double *C,
                              int nx, int ny, double *Obsv) {
    if (!A || !C || !Obsv || nx <= 0 || ny <= 0) return -1;
    memcpy(Obsv, C, (size_t)(ny * nx) * sizeof(double));
    double *Ak = mpc_mat_create(nx, nx);
    double *CAk = mpc_mat_create(ny, nx);
    if (!Ak || !CAk) { mpc_mat_free(Ak); mpc_mat_free(CAk); return -1; }
    mpc_mat_eye(Ak, nx);
    for (int k = 1; k < nx; k++) {
        double *tmp = mpc_mat_create(nx, nx);
        if (tmp) {
            memcpy(tmp, Ak, (size_t)(nx*nx)*sizeof(double));
            mpc_mat_mul(A, tmp, Ak, nx, nx, nx);
            mpc_mat_free(tmp);
        }
        mpc_mat_mul(C, Ak, CAk, ny, nx, nx);
        for (int i = 0; i < ny; i++)
            for (int j = 0; j < nx; j++)
                Obsv[(k*ny + i) * nx + j] = CAk[i*nx + j];
    }
    mpc_mat_free(Ak); mpc_mat_free(CAk);
    return 0;
}

int mpc_matrix_rank(const double *M, int rows, int cols, double tol) {
    if (!M || rows <= 0 || cols <= 0) return -1;
    double *Mcopy = mpc_mat_create(rows, cols);
    if (!Mcopy) return -1;
    memcpy(Mcopy, M, (size_t)(rows * cols) * sizeof(double));
    int rank = 0;
    int minmn = (rows < cols) ? rows : cols;
    int *col_used = (int*)calloc((size_t)cols, sizeof(int));
    if (!col_used) { mpc_mat_free(Mcopy); return -1; }
    for (int r = 0; r < rows && rank < minmn; r++) {
        int pivot_col = -1;
        double pivot_val = tol;
        for (int j = 0; j < cols; j++) {
            if (col_used[j]) continue;
            if (fabs(Mcopy[r * cols + j]) > pivot_val) {
                pivot_val = fabs(Mcopy[r * cols + j]);
                pivot_col = j;
            }
        }
        if (pivot_col < 0) continue;
        col_used[pivot_col] = 1;
        rank++;
        double inv_pivot = 1.0 / Mcopy[r * cols + pivot_col];
        for (int j = 0; j < cols; j++) Mcopy[r * cols + j] *= inv_pivot;
        for (int i = 0; i < rows; i++) {
            if (i == r) continue;
            double factor = Mcopy[i * cols + pivot_col];
            if (fabs(factor) < tol) continue;
            for (int j = 0; j < cols; j++)
                Mcopy[i * cols + j] -= factor * Mcopy[r * cols + j];
        }
    }
    free(col_used);
    mpc_mat_free(Mcopy);
    return rank;
}

int mpc_is_stabilizable(const double *A, const double *B, int nx, int nu) {
    if (!A || !B || nx <= 0 || nu <= 0) return 0;
    double *er = mpc_vec_create(nx), *ei = mpc_vec_create(nx);
    if (!er || !ei) { mpc_vec_free(er); mpc_vec_free(ei); return 0; }
    mpc_eigenvalues_qr(A, nx, er, ei, 200, 1e-10);
    for (int k = 0; k < nx; k++) {
        double mag = sqrt(er[k]*er[k] + ei[k]*ei[k]);
        if (mag < 1.0 - 1e-8) continue;
        double *M = mpc_mat_create(nx, nx + nu);
        if (!M) continue;
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < nx; j++)
                M[i*(nx+nu) + j] = -A[i*nx + j];
            M[i*(nx+nu) + i] += er[k];
            for (int j = 0; j < nu; j++)
                M[i*(nx+nu) + nx + j] = B[i*nu + j];
        }
        int r = mpc_matrix_rank(M, nx, nx + nu, 1e-8);
        mpc_mat_free(M);
        if (r < nx) { mpc_vec_free(er); mpc_vec_free(ei); return 0; }
    }
    mpc_vec_free(er); mpc_vec_free(ei);
    return 1;
}

int mpc_is_detectable(const double *A, const double *C, int nx, int ny) {
    if (!A || !C || nx <= 0 || ny <= 0) return 0;
    double *At = mpc_mat_create(nx, nx);
    double *Ct = mpc_mat_create(nx, ny);
    if (!At || !Ct) { mpc_mat_free(At); mpc_mat_free(Ct); return 0; }
    mpc_mat_transpose(A, At, nx, nx);
    mpc_mat_transpose(C, Ct, ny, nx);
    int result = mpc_is_stabilizable(At, Ct, nx, ny);
    mpc_mat_free(At); mpc_mat_free(Ct);
    return result;
}

/* =================================================================
 * LQR Gain: K = (R + B'PB)^{-1} B' P A
 * ================================================================= */

int mpc_lqr_gain(const double *A, const double *B,
                  const double *Q, const double *R,
                  int nx, int nu, double *K_out,
                  double *P_out, int max_iter, double tol) {
    if (!A || !B || !Q || !R || !K_out || !P_out || nx <= 0 || nu <= 0) return -1;
    double *P = mpc_mat_create(nx, nx);
    if (!P) return -1;
    int ret = mpc_dare_solve(A, B, Q, R, nx, nu, P, max_iter, tol);
    if (ret <= 0) { mpc_mat_free(P); return -1; }
    if (P_out) memcpy(P_out, P, (size_t)(nx*nx)*sizeof(double));
    double *BP = mpc_mat_create(nu, nx);
    double *Bt = mpc_mat_create(nu, nx);
    double *BPB_R = mpc_mat_create(nu, nu);
    double *PA = mpc_mat_create(nx, nx);
    double *BPA = mpc_mat_create(nu, nx);
    if (!BP || !Bt || !BPB_R || !PA || !BPA) {
        mpc_mat_free(P); mpc_mat_free(BP); mpc_mat_free(Bt);
        mpc_mat_free(BPB_R); mpc_mat_free(PA); mpc_mat_free(BPA); return -1;
    }
    mpc_mat_transpose(B, Bt, nx, nu);
    mpc_mat_mul(Bt, P, BP, nu, nx, nx);
    mpc_mat_mul(BP, B, BPB_R, nu, nx, nu);
    for (int i = 0; i < nu*nu; i++) BPB_R[i] += R[i];
    mpc_mat_mul(P, A, PA, nx, nx, nx);
    mpc_mat_mul(Bt, PA, BPA, nu, nx, nx);
    if (mpc_cholesky_decomp(BPB_R, nu) != 0) {
        mpc_mat_free(P); mpc_mat_free(BP); mpc_mat_free(Bt);
        mpc_mat_free(BPB_R); mpc_mat_free(PA); mpc_mat_free(BPA); return -1;
    }
    for (int j = 0; j < nx; j++) {
        double *col = (double*)malloc((size_t)nu * sizeof(double));
        if (!col) continue;
        for (int i = 0; i < nu; i++) col[i] = BPA[i*nx + j];
        mpc_cholesky_solve(BPB_R, col, col, nu);
        for (int i = 0; i < nu; i++) K_out[i*nx + j] = col[i];
        free(col);
    }
    mpc_mat_free(P); mpc_mat_free(BP); mpc_mat_free(Bt);
    mpc_mat_free(BPB_R); mpc_mat_free(PA); mpc_mat_free(BPA);
    return ret;
}

/* =================================================================
 * Continuous-to-Discrete via Zero-Order Hold
 *
 * Given:  dx/dt = Ac x + Bc u,  y = Cc x + Dc u
 * Discrete: x(k+1) = Ad x(k) + Bd u(k), y(k) = Cd x(k) + Dd u(k)
 *
 * Method: Augmented matrix exponential
 *   M = [Ac, Bc; 0, 0] * dt
 *   exp(M) = [Ad, Bd; 0, I]
 *
 * This avoids needing Ac to be invertible (which matrix logarithm
 * approaches require).
 *
 * Reference: Van Loan (1978), Chen (1999)
 * ================================================================= */

int mpc_c2d_zoh(const double *Ac, const double *Bc,
                 const double *Cc, const double *Dc,
                 int nx, int nu, int ny, double dt,
                 double *Ad, double *Bd, double *Cd, double *Dd) {
    if (!Ac || !Bc || !Ad || !Bd || nx <= 0 || nu <= 0 || dt <= 0) return -1;
    int n = nx + nu;
    double *M = mpc_mat_create(n, n);
    if (!M) return -1;
    memset(M, 0, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nx; j++)
            M[i * n + j] = Ac[i * nx + j] * dt;
        for (int j = 0; j < nu; j++)
            M[i * n + nx + j] = Bc[i * nu + j] * dt;
    }
    double *expM = mpc_mat_create(n, n);
    if (!expM) { mpc_mat_free(M); return -1; }
    if (mpc_expm_pade(M, n, expM, 6, 1e-12) != 0) {
        mpc_mat_free(M); mpc_mat_free(expM); return -1;
    }
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nx; j++)
            Ad[i * nx + j] = expM[i * n + j];
        for (int j = 0; j < nu; j++)
            Bd[i * nu + j] = expM[i * n + nx + j];
    }
    if (Cc && Cd)
        memcpy(Cd, Cc, (size_t)(ny * nx) * sizeof(double));
    if (Dc && Dd)
        memcpy(Dd, Dc, (size_t)(ny * nu) * sizeof(double));
    mpc_mat_free(M); mpc_mat_free(expM);
    return 0;
}

/* =================================================================
 * Matrix Exponential via Pade Approximation with Scaling & Squaring
 *
 * Algorithm (Higham, 2005, SIAM J. Matrix Anal. Appl.):
 *   1. Scale: M = A / 2^s so that ||M||_inf < 0.5
 *   2. Pade approximation: exp(M) approx N(M) / D(M)
 *   3. Unscale: exp(A) = (exp(M))^{2^s} via repeated squaring
 *
 * Uses diagonal Pade (6,6) for efficiency and accuracy.
 * ================================================================= */

int mpc_expm_pade(const double *A, int n, double *expA, int pade_order, double tol) {
    if (!A || !expA || n <= 0) return -1;
    (void)tol; (void)pade_order;
    /* Compute infinity norm for scaling */
    double normA = 0.0;
    for (int i = 0; i < n; i++) {
        double row_sum = 0.0;
        for (int j = 0; j < n; j++) row_sum += fabs(A[i * n + j]);
        if (row_sum > normA) normA = row_sum;
    }
    /* Determine scaling exponent s */
    int s = 0;
    double scale = normA;
    while (scale > 0.5) { scale /= 2.0; s++; }
    /* A_scaled = A / 2^s */
    double *As = mpc_mat_create(n, n);
    if (!As) return -1;
    double inv_2s = 1.0;
    for (int k = 0; k < s; k++) inv_2s /= 2.0;
    for (int i = 0; i < n * n; i++) As[i] = A[i] * inv_2s;
    /* Pade(6,6) coefficients */
    /* N(A) = c0*I + c1*A + c2*A^2 + c3*A^3 + c4*A^4 + c5*A^5 + c6*A^6 */
    /* D(A) = d0*I + d1*A + d2*A^2 + d3*A^3 + d4*A^4 + d5*A^5 + d6*A^6 */
    double c[7] = {1.0, 1.0/2.0, 5.0/44.0, 1.0/66.0, 1.0/792.0, 1.0/15840.0, 1.0/665280.0};
    double d[7] = {1.0, -1.0/2.0, 5.0/44.0, -1.0/66.0, 1.0/792.0, -1.0/15840.0, 1.0/665280.0};
    /* Compute N and D via Horner-like accumulation */
    double *N = mpc_mat_create(n, n);
    double *Dmat = mpc_mat_create(n, n);
    double *Ak = mpc_mat_create(n, n);
    double *temp = mpc_mat_create(n, n);
    if (!N || !Dmat || !Ak || !temp) {
        mpc_mat_free(As); mpc_mat_free(N); mpc_mat_free(Dmat);
        mpc_mat_free(Ak); mpc_mat_free(temp); return -1;
    }
    mpc_mat_zero(N, n, n);
    mpc_mat_zero(Dmat, n, n);
    mpc_mat_eye(Ak, n); /* A^0 = I */
    for (int k = 0; k <= 6; k++) {
        for (int i = 0; i < n * n; i++) N[i] += c[k] * Ak[i];
        for (int i = 0; i < n * n; i++) Dmat[i] += d[k] * Ak[i];
        if (k < 6) {
            memcpy(temp, Ak, (size_t)(n * n) * sizeof(double));
            mpc_mat_mul(temp, As, Ak, n, n, n);
        }
    }
    /* exp(As) = Dmat^{-1} * N */
    /* Solve Dmat * expAs = N column by column */
    int *pivot = (int*)malloc((size_t)n * sizeof(int));
    if (!pivot) {
        mpc_mat_free(As); mpc_mat_free(N); mpc_mat_free(Dmat);
        mpc_mat_free(Ak); mpc_mat_free(temp); return -1;
    }
    double *D_lu = mpc_mat_create(n, n);
    if (!D_lu) {
        free(pivot);
        mpc_mat_free(As); mpc_mat_free(N); mpc_mat_free(Dmat);
        mpc_mat_free(Ak); mpc_mat_free(temp); return -1;
    }
    memcpy(D_lu, Dmat, (size_t)(n * n) * sizeof(double));
    if (mpc_lu_decomp(D_lu, pivot, n) != 0) {
        free(pivot); mpc_mat_free(D_lu);
        mpc_mat_free(As); mpc_mat_free(N); mpc_mat_free(Dmat);
        mpc_mat_free(Ak); mpc_mat_free(temp); return -1;
    }
    for (int j = 0; j < n; j++) {
        double *col = (double*)malloc((size_t)n * sizeof(double));
        if (!col) continue;
        for (int i = 0; i < n; i++) col[i] = N[i * n + j];
        mpc_lu_solve(D_lu, pivot, col, col, n);
        for (int i = 0; i < n; i++) expA[i * n + j] = col[i];
        free(col);
    }
    /* Squaring: s times expA = expA * expA */
    for (int sq = 0; sq < s; sq++) {
        memcpy(temp, expA, (size_t)(n * n) * sizeof(double));
        mpc_mat_mul(temp, temp, expA, n, n, n);
    }
    free(pivot); mpc_mat_free(D_lu);
    mpc_mat_free(As); mpc_mat_free(N); mpc_mat_free(Dmat);
    mpc_mat_free(Ak); mpc_mat_free(temp);
    return 0;
}
