/**
 * @file mpc_utils.h
 * @brief Linear Algebra and Numerical Utilities for MPC
 *
 * Provides matrix/vector operations: BLAS-like ops, matrix decompositions,
 * eigenvalue computation via QR algorithm, Riccati equation solver,
 * Lyapunov equation solver, LQR gain computation, discretization.
 *
 * All matrices are stored row-major in flat double arrays (C convention).
 * Index: element (i,j) of m x n matrix is at A[i*n + j].
 *
 * Reference: Golub & Van Loan - Matrix Computations (2013)
 *            Laub (1979) - Schur method for Riccati equation
 */

#ifndef MPC_UTILS_H
#define MPC_UTILS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Memory management ---- */
double* mpc_vec_create(int n);
void    mpc_vec_free(double *v);
double* mpc_mat_create(int rows, int cols);
void    mpc_mat_free(double *m);
void    mpc_mat_zero(double *m, int rows, int cols);
void    mpc_mat_eye(double *m, int n);

/* ---- BLAS-1 vector operations ---- */
void    mpc_vec_copy(const double *src, double *dst, int n);
void    mpc_vec_scale(double *v, double alpha, int n);
double  mpc_vec_dot(const double *a, const double *b, int n);
double  mpc_vec_norm2(const double *v, int n);
double  mpc_vec_norm_inf(const double *v, int n);
void    mpc_vec_axpy(double alpha, const double *x, double *y, int n);
void    mpc_vec_add(const double *a, const double *b, double *c, int n);
void    mpc_vec_sub(const double *a, const double *b, double *c, int n);

/* ---- BLAS-3 matrix operations ---- */
void    mpc_mat_copy(const double *src, double *dst, int rows, int cols);
void    mpc_mat_transpose(const double *A, double *AT, int rows, int cols);
void    mpc_mat_add(const double *A, const double *B, double *C, int rows, int cols);
void    mpc_mat_sub(const double *A, const double *B, double *C, int rows, int cols);
void    mpc_mat_mul(const double *A, const double *B, double *C, int m, int k, int n);
void    mpc_mat_mul_add(const double *A, const double *B, double *C, int m, int k, int n, double beta);
void    mpc_mat_vec_mul(const double *A, const double *x, double *y, int rows, int cols);
void    mpc_mat_vec_mul_add(const double *A, const double *x, double *y, int rows, int cols);
double  mpc_mat_trace(const double *A, int n);
double  mpc_mat_frobenius_norm(const double *A, int rows, int cols);

/* ---- Matrix decompositions ---- */
int     mpc_cholesky_decomp(double *A, int n);
int     mpc_cholesky_solve(const double *L, const double *b, double *x, int n);
int     mpc_cholesky_solve_inplace(double *A, double *b, int n);

/* ---- LU decomposition with partial pivoting ---- */
int     mpc_lu_decomp(double *A, int *pivot, int n);
int     mpc_lu_solve(const double *LU, const int *pivot, const double *b, double *x, int n);
double  mpc_lu_det(const double *LU, const int *pivot, int n);

/* ---- Forward/backward substitution ---- */
int     mpc_forward_substitution(const double *L, const double *b, double *x, int n);
int     mpc_backward_substitution(const double *U, const double *b, double *x, int n);

/* ---- QR decomposition (Householder) ---- */
int     mpc_qr_decomp(double *A, double *Q, double *R, int m, int n);
int     mpc_qr_solve(const double *A, const double *b, double *x, int m, int n);

/* ---- Eigenvalue computation via QR algorithm ---- */
int     mpc_eigenvalues_qr(const double *A, int n, double *eig_real, double *eig_imag, int max_iter, double tol);
double  mpc_spectral_radius(const double *A, int n);

/* ---- Matrix power ---- */
void    mpc_mat_power(const double *A, int n, int k, double *A_pow);

/* ---- Riccati equation (Kleinman iteration) ---- */
int     mpc_dare_solve(const double *A, const double *B, const double *Q, const double *R,
                        int nx, int nu, double *P_out, int max_iter, double tol);

/* ---- Discrete Lyapunov equation ---- */
int     mpc_dlyap_solve(const double *A, const double *Q, int n, double *X_out, int max_iter, double tol);

/* ---- Controllability / Observability ---- */
int     mpc_is_stabilizable(const double *A, const double *B, int nx, int nu);
int     mpc_is_detectable(const double *A, const double *C, int nx, int ny);
int     mpc_controllability_matrix(const double *A, const double *B, int nx, int nu, double *Ctrb);
int     mpc_observability_matrix(const double *A, const double *C, int nx, int ny, double *Obsv);
int     mpc_matrix_rank(const double *M, int rows, int cols, double tol);

/* ---- LQR gain ---- */
int     mpc_lqr_gain(const double *A, const double *B, const double *Q, const double *R,
                      int nx, int nu, double *K_out, double *P_out, int max_iter, double tol);

/* ---- Continuous-to-discrete via ZOH ---- */
int     mpc_c2d_zoh(const double *Ac, const double *Bc, const double *Cc, const double *Dc,
                     int nx, int nu, int ny, double dt,
                     double *Ad, double *Bd, double *Cd, double *Dd);

/* ---- Matrix exponential (Pade approximation) ---- */
int     mpc_expm_pade(const double *A, int n, double *expA, int pade_order, double tol);

/* ---- Soft constraint utilities ---- */
void    mpc_mat_set_submatrix(double *dst, int dst_rows, int dst_cols,
                               const double *src, int src_rows, int src_cols,
                               int dst_row_start, int dst_col_start);

#ifdef __cplusplus
}
#endif
#endif
