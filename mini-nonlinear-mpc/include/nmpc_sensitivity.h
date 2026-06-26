#ifndef NMPC_SENSITIVITY_H
#define NMPC_SENSITIVITY_H

#include "nmpc_core.h"

/*
 * nmpc_sensitivity.h -- Real-Time Iteration and Sensitivity Updates
 *
 * Real-Time Iteration (RTI) scheme (Diehl et al., 2002, 2005):
 *   - Perform exactly ONE SQP iteration per sampling instant
 *   - Use sensitivity propagation to update solution for new x0
 *   - Achieves computation times in the millisecond range
 *
 * Initial Value Embedding (Diehl, 2001):
 *   The NLP parameter is the initial state x0. The sensitivity
 *   of the solution w.r.t. x0 is computed from the KKT matrix.
 *
 * Advanced Step NMPC (Zavala & Biegler, 2009):
 *   - Prepare the NLP in background using predicted state
 *   - Apply fast sensitivity update when measurement arrives
 */

/* --- Sensitivity Matrix Structures --- */
typedef struct {
    double* dWdX0;   /* primal sensitivity [nw * nx] */
    double* dLdX0;   /* dual sensitivity [nc * nx] */
    int nw;          /* number of primal variables */
    int nc;          /* number of constraints */
    int nx;          /* number of initial states */
} NMPCSensitivityMatrix;

/* --- KKT System --- */
typedef struct {
    double* H;       /* Hessian of Lagrangian [nw*nw] */
    double* J;       /* Constraint Jacobian [nc*nw] */
    double* g;       /* Gradient of objective [nw] */
    double* c;       /* Constraint values [nc] */
    double* w;       /* Primal variables [nw] */
    double* lambda;  /* Lagrange multipliers [nc] */
    double* M;       /* KKT matrix [(nw+nc)*(nw+nc)] */
    double* rhs;     /* KKT right-hand side */
    int nw; int nc;
    double regularization;
} NMPCKKTSystem;

/* --- Sensitivity Computation --- */
NMPCSensitivityMatrix* nmpc_sensitivity_create(int nw, int nc, int nx);
void nmpc_sensitivity_free(NMPCSensitivityMatrix* sens);

/*
 * Compute sensitivity of optimal solution to initial state:
 *   [H  J'][dw/dx0] = [0]
 *   [J  0 ][dl/dx0]   [C]
 * where C contains partial derivatives w.r.t. x0.
 * Ref: Fiacco (1983), Bueskens & Maurer (2001)
 */
int nmpc_compute_sensitivity(const NMPCKKTSystem* kkt,
    const double* C, NMPCSensitivityMatrix* sens);

/*
 * Construct the KKT system for the NMPC OCP at current iterate.
 */
void nmpc_build_kkt_system(const NMPCProblem* prob, const double* X,
    const double* U, const double* lambda, NMPCKKTSystem* kkt);

/*
 * Update primal-dual solution using sensitivity:
 *   w_new = w_old + (dw/dx0) * (x0_new - x0_old)
 *   lambda_new = lambda_old + (dl/dx0) * (x0_new - x0_old)
 */
void nmpc_sensitivity_update(NMPCSolution* sol,
    const NMPCSensitivityMatrix* sens,
    const double* x0_old, const double* x0_new);

/* --- Real-Time Iteration (RTI) --- */
typedef struct {
    NMPCProblem* problem;
    NMPCSolution* solution;
    NMPCSensitivityMatrix* sensitivity;
    NMPCKKTSystem* kkt;
    double* x0_predicted;    /* predicted x0 for preparation phase */
    double* x0_previous;     /* previous x0 */
    bool prepared;           /* whether preparation phase completed */
    int preparation_iterations;
} NMPCRTISolver;

NMPCRTISolver* nmpc_rti_create(NMPCProblem* prob);
void nmpc_rti_free(NMPCRTISolver* rti);

/* --- RTI Phases --- */

/*
 * Preparation Phase (background):
 *   - Predict x0 using system model
 *   - Perform SQP iteration(s) on predicted problem
 *   - Factorize KKT matrix
 *   - Compute sensitivities
 */
int nmpc_rti_preparation(NMPCRTISolver* rti, const double* x0_predicted);

/*
 * Feedback Phase (when measurement arrives):
 *   - Compute x0_new - x0_predicted
 *   - Apply sensitivity update
 *   - Apply first control input
 */
int nmpc_rti_feedback(NMPCRTISolver* rti, const double* x0_measured,
    double* u0);

/*
 * Combined RTI step (preparation + feedback in sequence).
 * In practice, preparation runs in background while
 * feedback uses most recent preparation result.
 */
int nmpc_rti_step(NMPCRTISolver* rti, const double* x0_measured,
    const double* x0_predicted, double* u0);

/* --- Advanced Step NMPC --- */
typedef struct {
    NMPCRTISolver rti;
    double* x0_background;
    double* U_bg;
    double* X_bg;
    double* lambda_bg;
    bool background_ready;
    int background_iter;
} NMPCAdvancedStep;

NMPCAdvancedStep* nmpc_advanced_step_create(NMPCProblem* prob);
void nmpc_advanced_step_free(NMPCAdvancedStep* as);

/*
 * Run background optimization with predicted state.
 * Returns immediately, does not block.
 */
int nmpc_advanced_step_background(NMPCAdvancedStep* as,
    const double* x0_predicted);

/*
 * Apply background solution with sensitivity update.
 */
int nmpc_advanced_step_feedback(NMPCAdvancedStep* as,
    const double* x0_measured, double* u0);

/* --- Neighboring Feedback Control --- */
void nmpc_neighboring_feedback(const NMPCProblem* prob,
    const NMPCSolution* sol_nominal,
    const double* x0_nominal, const double* x0_actual,
    double* u0_actual);

/*
 * Linear feedback: u0 = u0_nominal + K*(x0_actual - x0_nominal)
 * where K is extracted from the KKT sensitivity matrix.
 */

/* --- Adjoint-based Gradient Computation --- */
void nmpc_adjoint_gradient(const NMPCProblem* prob,
    const double* X, const double* U,
    double* grad_J, int nv);

/*
 * Compute reduced gradient using adjoint (co-state) method:
 *   1. Forward simulate: x_{k+1} = f(x_k, u_k), x_0 given
 *   2. Backward propagate: lambda_N = dV_f/dx(x_N)
 *      lambda_k = dl/dx(x_k,u_k) + (df/dx(x_k,u_k))'*lambda_{k+1}
 *   3. Gradient: dJ/du_k = dl/du(x_k,u_k) + (df/du(x_k,u_k))'*lambda_{k+1}
 */

/* --- Structured KKT Factorization --- */
void nmpc_factor_kkt_structured(const NMPCKKTSystem* kkt);

/*
 * Exploit banded structure of the NMPC KKT matrix:
 *   [H0    J1'           ][dw0  ]   [r0]
 *   [J1    H1    J2'     ][dw1  ] = [r1]
 *   [      J2    H2  J3' ][dw2  ]   [r2]
 *   [            ...      ][...  ]   [...]
 *
 * Solve via block-elimination (Riccati recursion).
 */

/* --- Riccati Backward Recursion for KKT Solve --- */
void nmpc_riccati_backward(const double* A_seq, const double* B_seq,
    const double* Q_seq, const double* R_seq, const double* S_seq,
    double* P_seq, double* K_seq, double* k_seq,
    double* Qf, int nx, int nu, int N);

void nmpc_riccati_forward(const double* A_seq, const double* B_seq,
    const double* K_seq, const double* k_seq,
    const double* x0, double* X, double* U,
    int nx, int nu, int N);

#endif /* NMPC_SENSITIVITY_H */
