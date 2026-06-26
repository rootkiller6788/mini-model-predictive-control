/**
 * @file rti_condensing.h
 * @brief Condensing algorithm for RTI: eliminate state variables from QP.
 *
 * L5 Algorithms: State elimination via forward recursion.
 * L3 Math Structures: Block-sparse structure exploitation.
 * L4 Theorems: Equivalence of condensed and full-space QP solutions.
 *
 * The full QP has variables dz = [dx_0, du_0, dx_1, du_1, ..., dx_N].
 * By solving the linearized continuity constraints:
 *     dx_{k+1} = A_k * dx_k + B_k * du_k + r_k
 * recursively, we express all dx_k in terms of du only:
 *     dx = S * du + e
 *
 * This condensing is key to RTI performance: the condensed QP has
 * only N*nu variables instead of (N+1)*nx + N*nu.
 */
#ifndef RTI_CONDENSING_H
#define RTI_CONDENSING_H
#include "rti_types.h"

/**
 * @brief Compute the sensitivity matrix S and open-loop prediction e.
 *
 * Given linearized dynamics data along the trajectory:
 *   A_k = d(phi_k)/dx_k  (nx x nx),  B_k = d(phi_k)/du_k  (nx x nu)
 *   r_k = x_{k+1} - phi(t_k, x_k, u_k)  (continuity residual)
 *
 * Forward recursion for k = 0..N-1:
 *   S_{k+1} = A_k * S_k + B_k * [0...I...0]  (B_k padded to N*nu columns)
 *   e_{k+1} = A_k * e_k + r_k
 * with S_0 = 0, e_0 = 0 (x_0 is fixed parameter, not a variable).
 *
 * @param A       array of A_k matrices (N * nx * nx doubles)
 * @param B       array of B_k matrices (N * nx * nu doubles)
 * @param r       array of continuity residuals (N * nx doubles)
 * @param N       horizon
 * @param nx      state dimension
 * @param nu      control dimension
 * @param S_out   output: sensitivity matrix ((N+1)*nx x N*nu, row-major)
 * @param e_out   output: open-loop prediction ((N+1)*nx)
 */
void rti_condensing_compute_Se(const double *A, const double *B,
                                const double *r, int N, int nx, int nu,
                                double *S_out, double *e_out);

/**
 * @brief Condense the Hessian from full-space to control-space.
 *
 * Full QP Hessian H_full = diag(Q, R, Q, R, ..., P).
 * Condensed: Hc = S' * H_full * S = sum_k S_k' * Q * S_k + sum_k R_kk
 *
 * @param S       sensitivity matrix ((N+1)*nx x N*nu)
 * @param Q_diag  diagonal of Q (nx)
 * @param R_diag  diagonal of R (nu)
 * @param P_diag  diagonal of terminal cost (nx)
 * @param N, nx, nu  dimensions
 * @param Hc_out  output: condensed Hessian (N*nu x N*nu, row-major)
 */
void rti_condense_hessian(const double *S, const double *Q_diag,
                           const double *R_diag, const double *P_diag,
                           int N, int nx, int nu, double *Hc_out);

/**
 * @brief Condense the gradient to control-space.
 *
 * Full gradient g_full = [Q*(x0-xref0), R*(u0-uref0), ...].
 * Condensed: gc = g_u + S' * g_x
 *
 * @param S         sensitivity matrix
 * @param g_x       state gradient part ( (N+1)*nx )
 * @param g_u       control gradient part ( N*nu )
 * @param N, nx, nu dimensions
 * @param gc_out    output: condensed gradient (N*nu)
 */
void rti_condense_gradient(const double *S, const double *g_x,
                            const double *g_u, int N, int nx, int nu,
                            double *gc_out);

/**
 * @brief Condense inequality constraints to control-space.
 *
 * Full ineq: C_x * dx + C_u * du + d >= 0.
 * Substituting dx = S*du + e gives:
 *   (C_x * S + C_u) * du + (C_x * e + d) >= 0
 * So: Cc = C_x * S + C_u,  dc_lb = C_x * e + d_lb,  dc_ub = C_x * e + d_ub.
 *
 * @param S         sensitivity matrix
 * @param C_x       inequality Jacobian w.r.t. x  (nin x (N+1)*nx)
 * @param C_u       inequality Jacobian w.r.t. u  (nin x N*nu)
 * @param d_lb,d_ub inequality bounds (nin)
 * @param e         open-loop state prediction ((N+1)*nx)
 * @param N,nx,nu   dimensions
 * @param nin       number of inequalities
 * @param Cc_out    output: condensed inequality Jac (nin x N*nu)
 * @param dc_lb_out,dc_ub_out  output: condensed bounds (nin)
 */
void rti_condense_constraints(const double *S, const double *C_x,
                               const double *C_u, const double *d_lb,
                               const double *d_ub, const double *e,
                               int N, int nx, int nu, int nin,
                               double *Cc_out, double *dc_lb_out,
                               double *dc_ub_out);

/**
 * @brief Recover state step from control step after condensed solve.
 *
 * dx = S * du + e
 *
 * @param S       sensitivity matrix
 * @param du      control step (N*nu)
 * @param e       open-loop prediction
 * @param dx_out  output: state step ((N+1)*nx)
 * @param N,nx,nu dimensions
 */
void rti_recover_dx(const double *S, const double *du, const double *e,
                     int N, int nx, int nu, double *dx_out);



/* ---- Structured condensing (L5: sparsity exploitation) ---- */
void rti_condensing_forward_sweep(const double *A, const double *B,
                                   const double *du, int N, int nx, int nu,
                                   double *dx_out);
void rti_condensing_backward_sweep(const double *A, const double *B,
                                    const double *v, int N, int nx, int nu,
                                    double *w_out);
double rti_condensing_consistency_check(const double *S, const double *e,
                                         const double *A, const double *B,
                                         int N, int nx, int nu);
#endif
