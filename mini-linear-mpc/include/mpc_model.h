/**
 * @file mpc_model.h
 * @brief Linear Model Predictive Control — Core Model Definitions
 *
 * Defines the linear time-invariant (LTI) state-space model and the
 * prediction matrices required for MPC formulation.
 *
 * Reference: Rawlings, Mayne, Diehl — "Model Predictive Control" (2017)
 *            Chapters 1-2: Introduction and Linear MPC Fundamentals
 *
 * Mathematical Background:
 *   x(k+1) = A x(k) + B u(k)           (state equation)
 *   y(k)   = C x(k) + D u(k)           (output equation)
 *
 *   Prediction over horizon N:
 *   X = Mx * x(k) + Mu * U              (stacked form)
 *   where X = [x(k+1); ...; x(k+N)]
 *         U = [u(k); ...; u(k+N-1)]
 *         Mx = [A; A^2; ...; A^N]
 *         Mu = lower-block-triangular Toeplitz
 */

#ifndef MPC_MODEL_H
#define MPC_MODEL_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*--------------------------------------------------------------------------
 * L1 Definitions: State-space model struct
 *--------------------------------------------------------------------------*/

/**
 * @brief Linear discrete-time state-space system
 *
 * System dynamics:
 *   x(t+1) = A x(t) + B u(t)
 *   y(t)   = C x(t) + D u(t)
 *
 * Dimensions:
 *   nx = number of states
 *   nu = number of control inputs
 *   ny = number of outputs
 */
typedef struct {
    double *A;      /**< State transition matrix, size nx×nx, row-major */
    double *B;      /**< Input matrix, size nx×nu, row-major */
    double *C;      /**< Output matrix, size ny×nx, row-major */
    double *D;      /**< Feedthrough matrix, size ny×nu, row-major */
    int     nx;     /**< Number of states */
    int     nu;     /**< Number of control inputs */
    int     ny;     /**< Number of outputs */
    double  dt;     /**< Sampling time (0 = discrete-time inherently) */
} mpc_ss_model_t;

/*--------------------------------------------------------------------------
 * L1 Definitions: MPC configuration (tuning parameters)
 *--------------------------------------------------------------------------*/

/**
 * @brief MPC tuning configuration
 *
 * Defines the prediction horizon, control horizon, and weighting matrices
 * for the quadratic cost function:
 *   J = Σ_{i=0}^{N-1} [x'(i) Q x(i) + u'(i) R u(i)] + x'(N) P x(N)
 */
typedef struct {
    int     N;          /**< Prediction horizon (number of steps) */
    int     M;          /**< Control horizon (≤ N, M=N if unconstrained in horizon) */
    double *Q;          /**< State weight matrix, size nx×nx, positive semi-definite */
    double *R;          /**< Input weight matrix, size nu×nu, positive definite */
    double *P;          /**< Terminal cost matrix, size nx×nx (from DARE/Lyapunov) */
    double *x_ref;      /**< Reference state trajectory, size nx×(N+1) or nx */
    double *u_ref;      /**< Reference input trajectory, size nu×N or nu */
    int     use_terminal_cost;       /**< 1 = use terminal cost, 0 = not */
    int     use_terminal_constraint; /**< 1 = use terminal constraint set */
} mpc_tuning_t;

/*--------------------------------------------------------------------------
 * L3 Mathematical Structures: Stacked prediction matrices
 *--------------------------------------------------------------------------*/

/**
 * @brief Prediction matrix pair (condensed formulation)
 *
 * The stacked prediction form eliminates state variables:
 *   X = Phi * x(k) + Gamma * U
 *
 * where:
 *   Phi   = [A; A^2; ...; A^N]           size (N*nx) × nx
 *   Gamma = block-Toeplitz(A^i B)         size (N*nx) × (N*nu)
 *
 * Substituting into cost gives QP:
 *   min_U  1/2 U' H U + (x0' F' + g') U
 *   s.t.   G U ≤ w + E x0
 */
typedef struct {
    double *Phi;        /**< Free-response matrix, size (N*nx) × nx */
    double *Gamma;      /**< Forced-response matrix, size (N*nx) × (N*nu) */
    double *Phi_y;      /**< Free-response for outputs, size (N*ny) × nx */
    double *Gamma_y;    /**< Forced-response for outputs, size (N*ny) × (N*nu) */
    int     N;          /**< Prediction horizon */
    int     nx;         /**< Number of states */
    int     nu;         /**< Number of inputs */
    int     ny;         /**< Number of outputs */
} mpc_prediction_t;

/*--------------------------------------------------------------------------
 * L1 Definitions: MPC result structure
 *--------------------------------------------------------------------------*/

/**
 * @brief MPC optimization result
 */
typedef struct {
    double *u_opt;      /**< Optimal control sequence, size nu×N */
    double *x_pred;     /**< Predicted state trajectory, size nx×(N+1) */
    double *y_pred;     /**< Predicted output trajectory, size ny×N */
    double  cost;       /**< Optimal cost value J* */
    int     iterations; /**< Number of QP iterations */
    int     feasible;   /**< 1 if problem feasible, 0 otherwise */
    int     status;     /**< Solver status code (0 = success) */
} mpc_result_t;

/*==========================================================================
 * Core API Functions
 *==========================================================================*/

mpc_ss_model_t* mpc_model_create(int nx, int nu, int ny);
void mpc_model_free(mpc_ss_model_t *model);
mpc_ss_model_t* mpc_model_copy(const mpc_ss_model_t *src);

int mpc_model_discretize_zoh(const double *Ac, const double *Bc,
                              const double *Cc, const double *Dc,
                              int nx, int nu, int ny, double dt,
                              mpc_ss_model_t *model);

int mpc_model_is_stable(const mpc_ss_model_t *model);
int mpc_model_is_stabilizable(const mpc_ss_model_t *model);
int mpc_model_is_detectable(const mpc_ss_model_t *model);

mpc_tuning_t* mpc_tuning_create(int N, int M, int nx, int nu);
void mpc_tuning_free(mpc_tuning_t *tuning);
void mpc_tuning_set_weights_diag(mpc_tuning_t *tuning,
                                  double q_scale, double r_scale);

int mpc_tuning_compute_terminal_cost(const mpc_ss_model_t *model,
                                      const double *Q, const double *R,
                                      double *P_out, int max_iter, double tol);

int mpc_prediction_build(const mpc_ss_model_t *model, int N,
                          mpc_prediction_t *pred);
int mpc_prediction_build_output(const mpc_ss_model_t *model, int N,
                                 mpc_prediction_t *pred);
mpc_prediction_t* mpc_prediction_create(int N, int nx, int nu, int ny);
void mpc_prediction_free(mpc_prediction_t *pred);

mpc_result_t* mpc_result_create(int N, int nx, int nu, int ny);
void mpc_result_free(mpc_result_t *result);

int mpc_simulate_open_loop(const mpc_ss_model_t *model,
                            const double *x0, const double *u_seq,
                            int steps, double *x_out, double *y_out);
int mpc_simulate_closed_loop(const mpc_ss_model_t *model,
                              const mpc_tuning_t *tuning,
                              const mpc_prediction_t *pred,
                              const double *x0, int sim_steps,
                              mpc_result_t *result,
                              int (*qp_solver)(const double *H, const double *f,
                                               const double *Aineq, const double *bineq,
                                               int nvar, int nineq,
                                               double *u_out, int *iter, int *feasible));

void mpc_closed_loop_matrix(const mpc_ss_model_t *model,
                             const double *K, double *A_cl);
double mpc_spectral_radius(const double *A, int n);

#ifdef __cplusplus
}
#endif

#endif /* MPC_MODEL_H */
