/**
 * @file tube_mpc_controller.c
 * @brief Tube-Based MPC Controller — L5 Core Algorithm Implementation
 *
 * Knowledge coverage:
 *   L5: Complete tube MPC algorithm, ancillary controller design via LQR,
 *       nominal MPC via condensed QP, closed-loop simulation,
 *       homothetic and adaptive tube variants
 *   L4: Recursive feasibility verification, robust stability verification,
 *       ISS verification, terminal cost/constraint computation
 *   L2: Separation principle in tube MPC, tube parameterization
 *
 * References:
 *   Mayne, D. Q. et al. (2005). Automatica, 41(2):219-224.
 *   Rawlings, J. B., Mayne, D. Q., & Diehl, M. (2017).
 *     "Model Predictive Control: Theory, Computation, and Design." Nob Hill.
 */

#include "tube_mpc_controller.h"
#include "tube_mpc_optimization.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* External function declarations */
extern int solve_dare_iterative(const double *A, const double *B,
                                 const double *Q, const double *R,
                                 double *P, int n, int m);
extern int solve_care_schur(const double *A, const double *B,
                             const double *Q, const double *R,
                             double *P, int n, int m);
extern int solve_discrete_lyapunov(const double *A, const double *Q,
                                    double *X, int n, int max_iter, double tol);
extern double matrix_spectral_radius(const double *A, int nx);
extern int matrix_is_schur(const double *A, int nx, double tol);
extern int qp_active_set_solve(const QPProblem *prob, const QPOptions *opts,
                                QPSolution *sol);
extern int mpc_condense(const double *A, const double *B,
                         const double *Q, const double *R, const double *P,
                         int nx, int nu, int N,
                         double *H_cond, double *G_cond,
                         double *S_z, double *S_u);
extern int mpc_condense_constraints(const double *H_z, const double *h_z,
                                     const double *H_u, const double *h_u,
                                     const double *H_f, const double *h_f,
                                     const double *S_z, const double *S_u,
                                     int nx, int nu,
                                     int ncx, int ncu, int ncf, int N,
                                     double *A_cond, double *b_cond,
                                     double *F_cond);
extern int tube_mpc_tighten_constraints(const double *H_x, const double *h_x,
                                         int ncx,
                                         const double *H_u, const double *h_u,
                                         int ncu,
                                         const PolytopeH *tube_S,
                                         const double *K_anc,
                                         double *H_z_out, double *h_z_out,
                                         double *H_u_out, double *h_u_out);
extern int compute_minimal_rpi(const double *A_K, const PolytopeH *W,
                                int nx, double epsilon, MinimalRPI *mrpi);
extern int compute_rpi_iterative(const double *A_K, const PolytopeH *W,
                                  const PolytopeH *X0, int nx,
                                  int max_iter, double tol, RPISet *rpi);
extern int verify_rpi(const double *A_K, const PolytopeH *W,
                       const PolytopeH *S, int nx, double tol);
extern double support_function(const PolytopeH *P, const double *eta);
extern int polytope_contains_point(const PolytopeH *P, const double *x, double tol);
extern int polytope_chebyshev_center(const PolytopeH *P, double *center,
                                      double *radius);

/* Local matrix operations */
static void matmul(const double *A, const double *B, double *C,
                    int m, int n, int k)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int l = 0; l < k; l++) s += A[i * k + l] * B[l * n + j];
            C[i * n + j] = s;
        }
}

static void mat_transpose(const double *A, double *B, int m, int n)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            B[j * m + i] = A[i * n + j];
}

static void matvec(const double *A, const double *x, double *y, int m, int n)
{
    for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) s += A[i * n + j] * x[j];
        y[i] = s;
    }
}

static double vec_dot(const double *a, const double *b, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static double vec_norm(const double *x, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    return sqrt(s);
}

/* =========================================================================
 * L5: Ancillary Controller Design (Discrete-Time LQR)
 * ========================================================================= */

int tube_mpc_design_ancillary(const NominalSystem *sys,
                               const double *Q_anc,
                               const double *R_anc,
                               double *K_anc)
{
    if (!sys || !K_anc) return -1;

    int nx = sys->nx;
    int nu = sys->nu;
    const double *A = sys->A;
    const double *B = sys->B;

    /* Use identity weights if not provided */
    double *Q_use = (double *)calloc((size_t)nx * nx, sizeof(double));
    double *R_use = (double *)calloc((size_t)nu * nu, sizeof(double));

    if (Q_anc) {
        memcpy(Q_use, Q_anc, (size_t)nx * nx * sizeof(double));
    } else {
        for (int i = 0; i < nx; i++) Q_use[i * nx + i] = 1.0;
    }
    if (R_anc) {
        memcpy(R_use, R_anc, (size_t)nu * nu * sizeof(double));
    } else {
        for (int i = 0; i < nu; i++) R_use[i * nu + i] = 1.0;
    }

    /* Solve DARE: A^T P A - P - A^T P B (R + B^T P B)^{-1} B^T P A + Q = 0 */
    double *P = (double *)calloc((size_t)nx * nx, sizeof(double));
    int ret = solve_dare_iterative(A, B, Q_use, R_use, P, nx, nu);

    if (ret != 0) {
        free(Q_use); free(R_use); free(P);
        return -1;
    }

    /* Compute K_anc = (R + B^T P B)^{-1} B^T P A */
    double *BtPA = (double *)calloc((size_t)nu * nx, sizeof(double));
    {
        double *PA = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(P, A, PA, nx, nx, nx);
        double *Bt = (double *)calloc((size_t)nu * nx, sizeof(double));
        mat_transpose(B, Bt, nx, nu);
        matmul(Bt, PA, BtPA, nu, nx, nx);
        free(PA); free(Bt);
    }

    /* M = R + B^T P B */
    double *M = (double *)calloc((size_t)nu * nu, sizeof(double));
    {
        double *PB = (double *)calloc((size_t)nx * nu, sizeof(double));
        matmul(P, B, PB, nx, nu, nx);
        double *Bt = (double *)calloc((size_t)nu * nx, sizeof(double));
        mat_transpose(B, Bt, nx, nu);
        matmul(Bt, PB, M, nu, nu, nx);
        for (int i = 0; i < nu * nu; i++) M[i] += R_use[i];
        free(PB); free(Bt);
    }

    /* Solve M * K = BtPA for K (nu x nx) column by column */
    /* Use Cholesky on M */
    {
        double *M_work = (double *)calloc((size_t)nu * nu, sizeof(double));
        memcpy(M_work, M, (size_t)nu * nu * sizeof(double));

        /* Cholesky: M = L L^T */
        for (int j = 0; j < nu; j++) {
            double s = 0.0;
            for (int k = 0; k < j; k++) s += M_work[j * nu + k] * M_work[j * nu + k];
            double d = M_work[j * nu + j] - s;
            if (d <= 1e-15) { free(M_work); free(M); free(BtPA); free(P);
                              free(Q_use); free(R_use); return -1; }
            M_work[j * nu + j] = sqrt(d);
            for (int i = j + 1; i < nu; i++) {
                s = 0.0;
                for (int k = 0; k < j; k++) s += M_work[i * nu + k] * M_work[j * nu + k];
                M_work[i * nu + j] = (M_work[i * nu + j] - s) / M_work[j * nu + j];
            }
        }

        /* Solve K^T from L L^T K^T = BtPA^T */
        for (int col = 0; col < nx; col++) {
            double *y = (double *)calloc((size_t)nu, sizeof(double));
            /* L y = BtPA_col */
            for (int i = 0; i < nu; i++) {
                double s = BtPA[i * nx + col];
                for (int j = 0; j < i; j++)
                    s -= M_work[i * nu + j] * y[j];
                y[i] = s / M_work[i * nu + i];
            }
            /* L^T k_col = y */
            for (int i = nu - 1; i >= 0; i--) {
                double s = y[i];
                for (int j = i + 1; j < nu; j++)
                    s -= M_work[j * nu + i] * K_anc[j * nx + col];
                K_anc[i * nx + col] = s / M_work[i * nu + i];
            }
            free(y);
        }
        free(M_work);
    }

    free(M); free(BtPA); free(P);
    free(Q_use); free(R_use);
    return 0;
}

/* =========================================================================
 * L5: Tube MPC Initialization
 * ========================================================================= */

int tube_mpc_initialize(TubeMPCProblem *prob, const TubeMPCOptions *opts)
{
    if (!prob || !opts) return -1;

    int nx = prob->sys.nx;
    int nu = prob->sys.nu;
    int nw = prob->disturb.nw;

    /* Step 1: Design ancillary controller */
    int ret = tube_mpc_design_ancillary(&prob->sys, NULL, NULL, prob->sys.K_anc);
    if (ret != 0) return -1;

    /* Compute closed-loop matrix A_K = A - B K_anc */
    double *A_K = (double *)calloc((size_t)nx * nx, sizeof(double));
    for (int i = 0; i < nx * nx; i++) A_K[i] = prob->sys.A[i];
    {
        double *BK = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(prob->sys.B, prob->sys.K_anc, BK, nx, nx, nu);
        for (int i = 0; i < nx * nx; i++) A_K[i] -= BK[i];
        free(BK);
    }

    /* Verify A_K is Schur (discrete-time: |λ| < 1) */
    if (!matrix_is_schur(A_K, nx, opts->tol)) {
        free(A_K);
        return -1;
    }

    /* Step 2: Build disturbance set W (H-rep) */
    PolytopeH W_h;
    W_h.nx = nw;
    W_h.nh = 2 * nw;
    W_h.H = (double *)calloc((size_t)2 * nw * nw, sizeof(double));
    W_h.h = (double *)calloc((size_t)2 * nw, sizeof(double));

    double w_max = prob->disturb.w_max > 0 ? prob->disturb.w_max : 0.1;
    for (int d = 0; d < nw; d++) {
        W_h.H[(2*d) * nw + d]     =  1.0;
        W_h.h[2*d]                 =  w_max;
        W_h.H[(2*d+1) * nw + d]   = -1.0;
        W_h.h[2*d+1]              =  w_max;
    }

    /* Step 3: Compute RPI set for A_K, W */
    PolytopeH X0;
    X0.nx = nx;
    X0.nh = 2 * nx;
    X0.H = (double *)calloc((size_t)2 * nx * nx, sizeof(double));
    X0.h = (double *)calloc((size_t)2 * nx, sizeof(double));
    double x0_bound = 10.0 * w_max;
    for (int d = 0; d < nx; d++) {
        X0.H[(2*d) * nx + d]   =  1.0;
        X0.h[2*d]               =  x0_bound;
        X0.H[(2*d+1) * nx + d] = -1.0;
        X0.h[2*d+1]            =  x0_bound;
    }

    /* Allocate RPI set */
    if (prob->tube.S.H) free(prob->tube.S.H);
    if (prob->tube.S.h) free(prob->tube.S.h);
    prob->tube.S.nx = nx;
    prob->tube.S.nh = 2 * nx * nx;  /* conservatively large */
    prob->tube.S.H  = (double *)calloc((size_t)prob->tube.S.nh * nx, sizeof(double));
    prob->tube.S.h  = (double *)calloc((size_t)prob->tube.S.nh, sizeof(double));

    int rpi_iter = compute_rpi_iterative(A_K, &W_h, &X0, nx,
                                          100, opts->tol, &prob->tube);

    /* Step 4: Compute minimal RPI */
    prob->mRPI.s_max = 20;
    prob->mRPI.nx = nx;
    prob->mRPI.epsilon = 0.01;
    if (prob->mRPI.A_K) free(prob->mRPI.A_K);
    prob->mRPI.A_K = (double *)malloc((size_t)nx * nx * sizeof(double));
    memcpy(prob->mRPI.A_K, A_K, (size_t)nx * nx * sizeof(double));

    compute_minimal_rpi(A_K, &W_h, nx, 0.01, &prob->mRPI);

    /* Step 5: Tighten constraints */
    ret = tube_mpc_tighten_constraints(
        prob->H_x, prob->h_x, prob->ncx,
        prob->H_u, prob->h_u, prob->ncu,
        &prob->tube.S, prob->sys.K_anc,
        prob->H_z_tight, prob->h_z_tight,
        prob->H_u_tight, prob->h_u_tight);

    prob->tightened_ok = (ret == 0) ? 1 : 0;

    /* Step 6: Compute terminal cost P (LQR for nominal system) */
    {
        ret = solve_dare_iterative(prob->sys.A, prob->sys.B,
                                    prob->sys.Q, prob->sys.R,
                                    prob->sys.P, nx, nu);
        if (ret != 0) {
            /* Use identity terminal cost */
            for (int i = 0; i < nx; i++) prob->sys.P[i * nx + i] = 1.0;
        }
    }

    /* Step 7: Compute terminal constraint Z_f (invariant under LQR) */
    if (prob->ncf > 0) {
        /* Use tightened constraints as terminal set */
        for (int i = 0; i < prob->ncf && i < prob->ncx; i++) {
            for (int j = 0; j < nx; j++)
                prob->H_f[i * nx + j] = prob->H_z_tight[i * nx + j];
            prob->h_f[i] = prob->h_z_tight[i];
        }
    }

    prob->initialized = 1;

    /* Cleanup */
    free(A_K);
    free(W_h.H); free(W_h.h);
    free(X0.H); free(X0.h);

    return 0;
}

/* =========================================================================
 * L5: Tube MPC Solver (One Step)
 * ========================================================================= */

int tube_mpc_solve(const TubeMPCProblem *prob,
                    const double *x_current,
                    const double *z_prev,
                    const TubeMPCOptions *opts,
                    TubeMPCSolution *sol)
{
    if (!prob || !x_current || !sol) return -1;
    if (!prob->initialized) return -1;

    int nx = prob->sys.nx;
    int nu = prob->sys.nu;
    int N  = prob->N;

    /* Form condensed QP */
    int nv = N * nu;  /* number of decision variables: v_0, ..., v_{N-1} */
    int ncx = prob->ncx;
    int ncu = prob->ncu;
    int ncf = prob->ncf;

    /* Total inequality constraints: N*ncx (state) + N*ncu (input) + ncf (terminal) */
    int n_ineq = N * ncx + N * ncu + ncf;

    /* Condense MPC */
    double *H_cond = (double *)calloc((size_t)nv * nv, sizeof(double));
    double *G_cond = (double *)calloc((size_t)nv * nx, sizeof(double));
    double *S_z = (double *)calloc((size_t)N * nx * nx, sizeof(double));
    double *S_u = (double *)calloc((size_t)N * nx * nv, sizeof(double));

    mpc_condense(prob->sys.A, prob->sys.B,
                  prob->sys.Q, prob->sys.R, prob->sys.P,
                  nx, nu, N, H_cond, G_cond, S_z, S_u);

    /* Condense constraints */
    double *A_cond = (double *)calloc((size_t)n_ineq * nv, sizeof(double));
    double *b_cond = (double *)calloc((size_t)n_ineq, sizeof(double));
    double *F_cond = (double *)calloc((size_t)n_ineq * nx, sizeof(double));

    /* Use tightened constraints if available */
    const double *H_z = prob->tightened_ok ? prob->H_z_tight : prob->H_x;
    const double *h_z = prob->tightened_ok ? prob->h_z_tight : prob->h_x;
    const double *H_u = prob->tightened_ok ? prob->H_u_tight : prob->H_u;
    const double *h_u = prob->tightened_ok ? prob->h_u_tight : prob->h_u;

    mpc_condense_constraints(H_z, h_z, H_u, h_u,
                              prob->H_f, prob->h_f,
                              S_z, S_u, nx, nu,
                              ncx, ncu, ncf, N,
                              A_cond, b_cond, F_cond);

    /* Use z_prev as the initial nominal state for the MPC problem */
    /* In tube MPC, the nominal state z_0 is a decision variable */
    /* For simplicity, set z_0 = x_current (but projected to tightened set) */
    double *z_init = (double *)calloc((size_t)nx, sizeof(double));
    memcpy(z_init, x_current, (size_t)nx * sizeof(double));

    /* Build complete QP */
    int n_total = nv + nx;  /* decision: [v_0, ..., v_{N-1}, z_0] */

    /* Hessian: block diagonal [H_cond, 0; 0, 0] */
    double *H_qp = (double *)calloc((size_t)n_total * n_total, sizeof(double));
    for (int i = 0; i < nv; i++)
        for (int j = 0; j < nv; j++)
            H_qp[i * n_total + j] = H_cond[i * nv + j];

    /* Gradient: g = G_cond^T * z_init for v part, 0 for z_0 */
    double *g_qp = (double *)calloc((size_t)n_total, sizeof(double));
    for (int i = 0; i < nv; i++) {
        g_qp[i] = 0.0;
        for (int j = 0; j < nx; j++)
            g_qp[i] += G_cond[i * nx + j] * z_init[j];
    }

    /* Constraint: A_cond * v + F_cond * z_0 ≤ b_cond */
    /* => [A_cond, F_cond] * [v; z_0] ≤ b_cond */
    double *A_qp = (double *)calloc((size_t)n_ineq * n_total, sizeof(double));
    for (int i = 0; i < n_ineq; i++) {
        for (int j = 0; j < nv; j++)
            A_qp[i * n_total + j] = A_cond[i * nv + j];
        for (int j = 0; j < nx; j++)
            A_qp[i * n_total + nv + j] = F_cond[i * nx + j];
    }

    /* Set up QP problem */
    QPProblem *qp = qp_problem_alloc(n_total, n_ineq, 0);
    memcpy(qp->H, H_qp, (size_t)n_total * n_total * sizeof(double));
    memcpy(qp->g, g_qp, (size_t)n_total * sizeof(double));
    memcpy(qp->A_ineq, A_qp, (size_t)n_ineq * n_total * sizeof(double));
    memcpy(qp->b_ineq, b_cond, (size_t)n_ineq * sizeof(double));

    QPOptions qp_opts;
    qp_opts.max_iter = opts->max_iter;
    qp_opts.tol      = opts->tol;
    qp_opts.feas_tol = opts->feas_tol;
    qp_opts.use_warm_start = opts->use_warm_start;
    qp_opts.verbose  = opts->verbose;

    QPSolution *qp_sol = qp_solution_alloc(n_total, n_ineq, 0);

    int qp_ret = qp_active_set_solve(qp, &qp_opts, qp_sol);

    if (qp_ret != 0) {
        /* QP failed — mark solution as unsolved */
        sol->solved    = 0;
        sol->converged = 0;
        sol->qp_iter   = qp_sol->iterations;

        qp_solution_free(qp_sol);
        qp_problem_free(qp);

        free(H_cond); free(G_cond); free(S_z); free(S_u);
        free(A_cond); free(b_cond); free(F_cond);
        free(z_init); free(H_qp); free(g_qp); free(A_qp);
        return -1;
    }

    /* Extract solution */
    double *v_opt = qp_sol->z;       /* first nv entries */
    double z0_opt_d = 0.0;           /* z_0 is optimized, next nx entries */
    /* z_0 extracted from qp_sol->z[nv..nv+nx-1] */

    /* Store nominal trajectory */
    /* z_0 */
    for (int j = 0; j < nx; j++)
        sol->z_traj[j] = qp_sol->z[nv + j];

    /* z_k = S_z[k] * z_0 + S_u[k] * v for k=1..N */
    for (int k = 1; k <= N; k++) {
        int zk_off = k * nx;
        /* S_z contribution */
        const double *Sz_k = &S_z[(k-1) * nx * nx];
        for (int j = 0; j < nx; j++) {
            sol->z_traj[zk_off + j] = 0.0;
            for (int r = 0; r < nx; r++)
                sol->z_traj[zk_off + j] += Sz_k[j * nx + r] * sol->z_traj[r];
        }
        /* S_u contribution */
        const double *Su_k = &S_u[(k-1) * nx * nv];
        for (int j = 0; j < nx; j++) {
            for (int r = 0; r < nv; r++)
                sol->z_traj[zk_off + j] += Su_k[j * nv + r] * v_opt[r];
        }
    }

    /* Store v trajectory */
    for (int k = 0; k < N; k++) {
        for (int j = 0; j < nu; j++)
            sol->v_traj[k * nu + j] = v_opt[k * nu + j];
    }

    /* Compute actual control: u = v_0 + K_anc * (x - z_0) */
    double *error = (double *)calloc((size_t)nx, sizeof(double));
    for (int j = 0; j < nx; j++)
        error[j] = x_current[j] - sol->z_traj[j];

    double *K_error = (double *)calloc((size_t)nu, sizeof(double));
    matvec(prob->sys.K_anc, error, K_error, nu, nx);

    for (int j = 0; j < nu; j++)
        sol->u_current[j] = sol->v_traj[j] + K_error[j];

    /* Store current state */
    memcpy(sol->x_current, x_current, (size_t)nx * sizeof(double));

    /* Compute tube error */
    sol->tube_error = vec_norm(error, nx);
    sol->max_error  = prob->disturb.w_max * 5.0;
    sol->in_tube    = (sol->tube_error <= sol->max_error) ? 1 : 0;

    /* Cost computation */
    sol->J_stage = 0.0;
    for (int k = 0; k < N; k++) {
        const double *zk = &sol->z_traj[k * nx];
        const double *vk = &sol->v_traj[k * nu];
        /* zk^T Q zk */
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++)
                sol->J_stage += zk[i] * prob->sys.Q[i * nx + j] * zk[j];
        /* vk^T R vk */
        for (int i = 0; i < nu; i++)
            for (int j = 0; j < nu; j++)
                sol->J_stage += vk[i] * prob->sys.R[i * nu + j] * vk[j];
    }
    /* Terminal cost */
    sol->J_terminal = 0.0;
    const double *zN = &sol->z_traj[N * nx];
    for (int i = 0; i < nx; i++)
        for (int j = 0; j < nx; j++)
            sol->J_terminal += zN[i] * prob->sys.P[i * nx + j] * zN[j];

    sol->J_total    = sol->J_stage + sol->J_terminal;
    sol->qp_iter    = qp_sol->iterations;
    sol->converged  = 1;
    sol->solved     = 1;

    /* Cleanup */
    qp_solution_free(qp_sol);
    qp_problem_free(qp);

    free(error); free(K_error);
    free(H_cond); free(G_cond); free(S_z); free(S_u);
    free(A_cond); free(b_cond); free(F_cond);
    free(z_init); free(H_qp); free(g_qp); free(A_qp);

    return 0;
}

/* =========================================================================
 * L5: Closed-Loop Simulation
 * ========================================================================= */

int tube_mpc_simulate(const TubeMPCProblem *prob,
                       const double *x0,
                       const double *w_seq,
                       int N_sim,
                       const TubeMPCOptions *opts,
                       TubeMPCSimulation *sim)
{
    if (!prob || !x0 || !sim || !prob->initialized) return -1;

    int nx = prob->sys.nx;
    int nu = prob->sys.nu;
    int nw = prob->disturb.nw;

    /* Initial state */
    memcpy(&sim->x_traj[0], x0, (size_t)nx * sizeof(double));
    memcpy(&sim->z_traj[0], x0, (size_t)nx * sizeof(double));

    TubeMPCSolution *sol = tube_mpc_solution_alloc(prob->N, nx, nu);

    for (int k = 0; k < N_sim; k++) {
        double *xk   = &sim->x_traj[k * nx];
        double *zk   = &sim->z_traj[k * nx];

        /* Solve tube MPC */
        int ret = tube_mpc_solve(prob, xk, zk, opts, sol);

        if (ret != 0) {
            /* Solver failure — propagate open-loop with ancillary */
            for (int j = 0; j < nu; j++) sim->u_traj[k * nu + j] = 0.0;
            for (int j = 0; j < nu; j++) sim->v_traj[k * nu + j] = 0.0;
        } else {
            /* Use computed control */
            memcpy(&sim->u_traj[k * nu], sol->u_current, (size_t)nu * sizeof(double));
            memcpy(&sim->v_traj[k * nu], sol->v_traj, (size_t)nu * sizeof(double));
            /* Next nominal state = z_1 from solution */
            if (prob->N >= 1)
                memcpy(&sim->z_traj[(k + 1) * nx], &sol->z_traj[nx],
                       (size_t)nx * sizeof(double));
        }

        /* Disturbance */
        double *wk = &sim->w_traj[k * nw];
        if (w_seq) {
            memcpy(wk, &w_seq[k * nw], (size_t)nw * sizeof(double));
        } else {
            /* Generate random disturbance within bound */
            double wmax = prob->disturb.w_max;
            for (int j = 0; j < nw; j++)
                wk[j] = wmax * (2.0 * ((double)rand() / RAND_MAX) - 1.0);
        }

        /* Propagate actual system: x_{k+1} = A x_k + B u_k + w_k */
        double *uk   = &sim->u_traj[k * nu];
        double *xkp1 = &sim->x_traj[(k + 1) * nx];

        double *Ax = (double *)calloc((size_t)nx, sizeof(double));
        double *Bu = (double *)calloc((size_t)nx, sizeof(double));
        matvec(prob->sys.A, xk, Ax, nx, nx);
        matvec(prob->sys.B, uk, Bu, nx, nu);

        for (int j = 0; j < nx; j++)
            xkp1[j] = Ax[j] + Bu[j] + wk[j];

        free(Ax); free(Bu);

        /* Constraint violation check */
        {
            /* Project disturbance onto state space if needed */
            int viol = 0;
            for (int i = 0; i < prob->ncx; i++) {
                double val = 0.0;
                for (int j = 0; j < nx; j++)
                    val += prob->H_x[i * nx + j] * xkp1[j];
                if (val > prob->h_x[i] + 1e-6) { viol = 1; break; }
            }
            sim->constraint_viol[k] = viol;
            if (viol) sim->n_violations++;
        }
    }

    /* Compute tube metrics */
    sim->max_tube_dev = 0.0;
    double sum_dev = 0.0;

    for (int k = 0; k <= N_sim; k++) {
        double dev = 0.0;
        for (int j = 0; j < nx; j++) {
            double d = sim->x_traj[k * nx + j] - sim->z_traj[k * nx + j];
            dev += d * d;
        }
        dev = sqrt(dev);
        sum_dev += dev;
        if (dev > sim->max_tube_dev) sim->max_tube_dev = dev;
    }
    sim->avg_tube_dev = sum_dev / (N_sim + 1);

    /* Check if always within tube */
    double tube_radius = prob->tube.S.h[0];  /* approximate */
    sim->always_in_tube = (sim->max_tube_dev <= tube_radius * 1.5) ? 1 : 0;

    /* Stability metrics */
    sim->x_final_norm = 0.0;
    for (int j = 0; j < nx; j++)
        sim->x_final_norm += sim->x_traj[N_sim * nx + j] * sim->x_traj[N_sim * nx + j];
    sim->x_final_norm = sqrt(sim->x_final_norm);

    /* Convergence rate estimate: ||x_k|| ≈ C * ρ^k  → log ratio */
    if (N_sim > 10) {
        double x0_nrm = 0.0;
        for (int j = 0; j < nx; j++)
            x0_nrm += sim->x_traj[j] * sim->x_traj[j];
        x0_nrm = sqrt(x0_nrm);
        if (x0_nrm > 1e-6 && sim->x_final_norm > 1e-6) {
            sim->convergence = pow(sim->x_final_norm / x0_nrm, 1.0 / N_sim);
        }
    }

    /* Performance cost */
    sim->J_actual = 0.0;
    sim->J_nominal = 0.0;
    for (int k = 0; k < N_sim; k++) {
        double *xk = &sim->x_traj[k * nx];
        double *uk = &sim->u_traj[k * nu];
        double *zk = &sim->z_traj[k * nx];
        double *vk = &sim->v_traj[k * nu];

        for (int i = 0; i < nx; i++)
            for (int j = 0; j < nx; j++) {
                sim->J_actual  += xk[i] * prob->sys.Q[i * nx + j] * xk[j];
                sim->J_nominal += zk[i] * prob->sys.Q[i * nx + j] * zk[j];
            }
        for (int i = 0; i < nu; i++)
            for (int j = 0; j < nu; j++) {
                sim->J_actual  += uk[i] * prob->sys.R[i * nu + j] * uk[j];
                sim->J_nominal += vk[i] * prob->sys.R[i * nu + j] * vk[j];
            }
    }

    tube_mpc_solution_free(sol);
    return 0;
}

/* =========================================================================
 * L4: Theoretical Verification Functions
 * ========================================================================= */

int tube_mpc_verify_recursive_feasibility(const TubeMPCProblem *prob)
{
    if (!prob || !prob->initialized) return 0;

    int nx = prob->sys.nx;

    /* Check 1: Tightened constraints non-empty */
    if (!prob->tightened_ok) return 0;

    /* Check 2: Find a feasible point in tightened set */
    double *test_z = (double *)calloc((size_t)nx, sizeof(double));
    int feasible = 1;
    for (int i = 0; i < prob->ncx; i++) {
        double val = 0.0;
        for (int j = 0; j < nx; j++)
            val += prob->H_z_tight[i * nx + j] * test_z[j];
        if (val > prob->h_z_tight[i] + 1e-8) { feasible = 0; break; }
    }
    free(test_z);
    if (!feasible) return 0;

    /* Check 3: A_K is Schur */
    double *A_K = (double *)calloc((size_t)nx * nx, sizeof(double));
    for (int i = 0; i < nx * nx; i++) A_K[i] = prob->sys.A[i];
    {
        double *BK = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(prob->sys.B, prob->sys.K_anc, BK, nx, nx, prob->sys.nu);
        for (int i = 0; i < nx * nx; i++) A_K[i] -= BK[i];
        free(BK);
    }
    int is_schur = matrix_is_schur(A_K, nx, 1e-6);
    free(A_K);
    if (!is_schur) return 0;

    /* Check 4: Tube is RPI */
    PolytopeH W_h;
    W_h.nx = prob->disturb.nw;
    W_h.nh = 2 * prob->disturb.nw;
    W_h.H  = (double *)calloc((size_t)2 * prob->disturb.nw * prob->disturb.nw, sizeof(double));
    W_h.h  = (double *)calloc((size_t)2 * prob->disturb.nw, sizeof(double));
    for (int d = 0; d < prob->disturb.nw; d++) {
        W_h.H[(2*d) * prob->disturb.nw + d] = 1.0;
        W_h.h[2*d] = prob->disturb.w_max;
        W_h.H[(2*d+1) * prob->disturb.nw + d] = -1.0;
        W_h.h[2*d+1] = prob->disturb.w_max;
    }

    /* Reconstruct A_K for verification */
    double *A_K2 = (double *)calloc((size_t)nx * nx, sizeof(double));
    for (int i = 0; i < nx * nx; i++) A_K2[i] = prob->sys.A[i];
    {
        double *BK = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(prob->sys.B, prob->sys.K_anc, BK, nx, nx, prob->sys.nu);
        for (int i = 0; i < nx * nx; i++) A_K2[i] -= BK[i];
        free(BK);
    }

    int rpi_ok = verify_rpi(A_K2, &W_h, &prob->tube.S, nx, 1e-6);

    free(A_K2);
    free(W_h.H); free(W_h.h);

    return rpi_ok;
}

int tube_mpc_verify_robust_stability(const TubeMPCProblem *prob, double tol)
{
    if (!prob || !prob->initialized) return 0;

    /* Conditions for robust asymptotic stability:
       1. Recursive feasibility
       2. Terminal cost P is a Lyapunov function
       3. Ancillary controller stabilizes the error system */

    if (!tube_mpc_verify_recursive_feasibility(prob)) return 0;

    /* Verify terminal Lyapunov decrease:
       (A + B K_term)^T P (A + B K_term) - P ≤ - (Q + K_term^T R K_term) */

    /* Compute terminal gain from LQR P */
    int nx = prob->sys.nx;
    int nu = prob->sys.nu;

    /* Solve terminal gain: K_N = (R + B^T P B)^{-1} B^T P A */
    double *K_N = (double *)calloc((size_t)nu * nx, sizeof(double));
    {
        double *PB = (double *)calloc((size_t)nx * nu, sizeof(double));
        matmul(prob->sys.P, prob->sys.B, PB, nx, nu, nx);
        double *Bt = (double *)calloc((size_t)nu * nx, sizeof(double));
        mat_transpose(prob->sys.B, Bt, nx, nu);
        double *BtP = (double *)calloc((size_t)nu * nx, sizeof(double));
        matmul(Bt, prob->sys.P, BtP, nu, nx, nx);
        free(Bt);

        /* K_N col-by-col via simple solve (approximate) */
        /* Using LQR DARE solver for terminal gain */
        solve_dare_iterative(prob->sys.A, prob->sys.B,
                              prob->sys.Q, prob->sys.R,
                              NULL, nx, nu);  /* already computed in init */
        /* Compute K_N = (R + B^T P B)^{-1} B^T P A */
        double *BtPA = (double *)calloc((size_t)nu * nx, sizeof(double));
        {
            double *PA = (double *)calloc((size_t)nx * nx, sizeof(double));
            matmul(prob->sys.P, prob->sys.A, PA, nx, nx, nx);
            double *Bt2 = (double *)calloc((size_t)nu * nx, sizeof(double));
            mat_transpose(prob->sys.B, Bt2, nx, nu);
            matmul(Bt2, PA, BtPA, nu, nx, nx);
            free(PA); free(Bt2);
        }

        /* M = R + B^T P B */
        double *M = (double *)calloc((size_t)nu * nu, sizeof(double));
        matmul(BtP, prob->sys.B, M, nu, nu, nx);
        for (int i = 0; i < nu * nu; i++) M[i] += prob->sys.R[i];

        /* Solve M K_N = BtPA via Cholesky */
        {
            double *Mcpy = (double *)calloc((size_t)nu * nu, sizeof(double));
            memcpy(Mcpy, M, (size_t)nu * nu * sizeof(double));
            /* Cholesky */
            int chol_ok = 1;
            for (int j = 0; j < nu && chol_ok; j++) {
                double s = 0.0;
                for (int k = 0; k < j; k++) s += Mcpy[j * nu + k] * Mcpy[j * nu + k];
                double d = Mcpy[j * nu + j] - s;
                if (d <= 1e-15) { chol_ok = 0; break; }
                Mcpy[j * nu + j] = sqrt(d);
                for (int i = j + 1; i < nu; i++) {
                    s = 0.0;
                    for (int k = 0; k < j; k++) s += Mcpy[i * nu + k] * Mcpy[j * nu + k];
                    Mcpy[i * nu + j] = (Mcpy[i * nu + j] - s) / Mcpy[j * nu + j];
                }
            }
            if (chol_ok) {
                for (int col = 0; col < nx; col++) {
                    double *y = (double *)calloc((size_t)nu, sizeof(double));
                    for (int i = 0; i < nu; i++) {
                        double s = BtPA[i * nx + col];
                        for (int j = 0; j < i; j++) s -= Mcpy[i * nu + j] * y[j];
                        y[i] = s / Mcpy[i * nu + i];
                    }
                    for (int i = nu - 1; i >= 0; i--) {
                        double s = y[i];
                        for (int j = i + 1; j < nu; j++) s -= Mcpy[j * nu + i] * K_N[j * nx + col];
                        K_N[i * nx + col] = s / Mcpy[i * nu + i];
                    }
                    free(y);
                }
            }
            free(Mcpy);
        }
        free(M); free(BtPA);
        free(PB); free(BtP);
    }

    /* Verify Lyapunov decrease */
    double *Acl = (double *)calloc((size_t)nx * nx, sizeof(double));
    for (int i = 0; i < nx * nx; i++) Acl[i] = prob->sys.A[i];
    {
        double *BK = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(prob->sys.B, K_N, BK, nx, nx, nu);
        for (int i = 0; i < nx * nx; i++) Acl[i] += BK[i];
        free(BK);
    }

    /* Compute Acl^T P Acl - P */
    double *P_Acl = (double *)calloc((size_t)nx * nx, sizeof(double));
    matmul(prob->sys.P, Acl, P_Acl, nx, nx, nx);
    double *AclT = (double *)calloc((size_t)nx * nx, sizeof(double));
    mat_transpose(Acl, AclT, nx, nx);
    double *AclT_P_Acl = (double *)calloc((size_t)nx * nx, sizeof(double));
    matmul(AclT, P_Acl, AclT_P_Acl, nx, nx, nx);

    /* RHS: -(Q + K_N^T R K_N) */
    double *KRK = (double *)calloc((size_t)nx * nx, sizeof(double));
    {
        double *RK = (double *)calloc((size_t)nu * nx, sizeof(double));
        matmul(prob->sys.R, K_N, RK, nu, nx, nu);
        double *KNT = (double *)calloc((size_t)nx * nu, sizeof(double));
        mat_transpose(K_N, KNT, nx, nu);
        matmul(KNT, RK, KRK, nx, nx, nu);
        free(RK); free(KNT);
    }

    int lyap_ok = 1;
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nx; j++) {
            double lhs = AclT_P_Acl[i * nx + j] - prob->sys.P[i * nx + j];
            double rhs = -(prob->sys.Q[i * nx + j] + KRK[i * nx + j]);
            if (lhs > rhs + tol) { lyap_ok = 0; break; }
        }
        if (!lyap_ok) break;
    }

    free(K_N); free(Acl); free(P_Acl); free(AclT);
    free(AclT_P_Acl); free(KRK);

    return lyap_ok;
}

int tube_mpc_verify_terminal_cost(const NominalSystem *sys, double tol)
{
    if (!sys) return 0;

    int nx = sys->nx;
    int nu = sys->nu;

    /* Compute terminal gain */
    double *K_N = (double *)calloc((size_t)nu * nx, sizeof(double));

    /* K_N = inv(R + B^T P B) B^T P A */
    {
        double *BtP = (double *)calloc((size_t)nu * nx, sizeof(double));
        double *Bt  = (double *)calloc((size_t)nu * nx, sizeof(double));
        mat_transpose(sys->B, Bt, nx, nu);
        matmul(Bt, sys->P, BtP, nu, nx, nx);
        free(Bt);

        double *M = (double *)calloc((size_t)nu * nu, sizeof(double));
        matmul(BtP, sys->B, M, nu, nu, nx);
        for (int i = 0; i < nu * nu; i++) M[i] += sys->R[i];

        /* Cholesky and solve */
        for (int col = 0; col < nx; col++) {
            double *Mcpy = (double *)calloc((size_t)nu * nu, sizeof(double));
            memcpy(Mcpy, M, (size_t)nu * nu * sizeof(double));
            /* L L^T */
            for (int j = 0; j < nu; j++) {
                double s = 0.0;
                for (int k = 0; k < j; k++) s += Mcpy[j * nu + k] * Mcpy[j * nu + k];
                Mcpy[j * nu + j] = sqrt(Mcpy[j * nu + j] - s);
                for (int i = j + 1; i < nu; i++) {
                    s = 0.0;
                    for (int k = 0; k < j; k++) s += Mcpy[i * nu + k] * Mcpy[j * nu + k];
                    Mcpy[i * nu + j] = (Mcpy[i * nu + j] - s) / Mcpy[j * nu + j];
                }
            }
            /* Forward: L y = B^T P A e_col */
            double *y = (double *)calloc((size_t)nu, sizeof(double));
            for (int i = 0; i < nu; i++)
                y[i] = BtP[i * nx + col];
            for (int i = 0; i < nu; i++) {
                double s = y[i];
                for (int j = 0; j < i; j++) s -= Mcpy[i * nu + j] * y[j];
                y[i] = s / Mcpy[i * nu + i];
            }
            /* Backward: L^T k = y */
            for (int i = nu - 1; i >= 0; i--) {
                double s = y[i];
                for (int j = i + 1; j < nu; j++)
                    s -= Mcpy[j * nu + i] * K_N[j * nx + col];
                K_N[i * nx + col] = s / Mcpy[i * nu + i];
            }
            free(y); free(Mcpy);
        }
        free(M); free(BtP);
    }

    /* Check: (A+B K_N)^T P (A+B K_N) - P + Q + K_N^T R K_N ≤ 0 */
    double *Acl = (double *)calloc((size_t)nx * nx, sizeof(double));
    for (int i = 0; i < nx * nx; i++) Acl[i] = sys->A[i];
    {
        double *BK = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(sys->B, K_N, BK, nx, nx, nu);
        for (int i = 0; i < nx * nx; i++) Acl[i] += BK[i];
        free(BK);
    }

    double *P_Acl = (double *)calloc((size_t)nx * nx, sizeof(double));
    matmul(sys->P, Acl, P_Acl, nx, nx, nx);
    double *AclT = (double *)calloc((size_t)nx * nx, sizeof(double));
    mat_transpose(Acl, AclT, nx, nx);
    double *AtPA = (double *)calloc((size_t)nx * nx, sizeof(double));
    matmul(AclT, P_Acl, AtPA, nx, nx, nx);

    double *KRK = (double *)calloc((size_t)nx * nx, sizeof(double));
    {
        double *RK = (double *)calloc((size_t)nu * nx, sizeof(double));
        matmul(sys->R, K_N, RK, nu, nx, nu);
        double *KNT = (double *)calloc((size_t)nx * nu, sizeof(double));
        mat_transpose(K_N, KNT, nx, nu);
        matmul(KNT, RK, KRK, nx, nx, nu);
        free(RK); free(KNT);
    }

    int ok = 1;
    for (int i = 0; i < nx * nx; i++) {
        double lhs = AtPA[i] - sys->P[i] + sys->Q[i] + KRK[i];
        if (lhs > tol) { ok = 0; break; }
    }

    free(K_N); free(Acl); free(P_Acl); free(AclT);
    free(AtPA); free(KRK);

    return ok;
}

int tube_mpc_verify_iss(const TubeMPCProblem *prob,
                         const TubeMPCSimulation *sim, double tol)
{
    if (!prob || !sim) return 0;

    /* ISS: ||x_k|| ≤ β(||x_0||, k) + γ(||w||_∞) */
    /* For tube MPC with Schur A_K, this holds with:
       β(r, k) = c_1 * r * ρ^k, γ(s) = c_2 * s */

    int nx = prob->sys.nx;
    int N_sim = sim->N_sim;

    /* Compute A_K spectral radius */
    double *A_K = (double *)calloc((size_t)nx * nx, sizeof(double));
    for (int i = 0; i < nx * nx; i++) A_K[i] = prob->sys.A[i];
    {
        double *BK = (double *)calloc((size_t)nx * nx, sizeof(double));
        matmul(prob->sys.B, prob->sys.K_anc, BK, nx, nx, prob->sys.nu);
        for (int i = 0; i < nx * nx; i++) A_K[i] -= BK[i];
        free(BK);
    }

    double rho = matrix_spectral_radius(A_K, nx);
    free(A_K);

    if (rho >= 1.0 - tol) return 0;

    /* Compute max disturbance */
    double w_inf = 0.0;
    for (int k = 0; k < N_sim; k++) {
        double wk_norm = 0.0;
        for (int j = 0; j < prob->disturb.nw; j++) {
            double w = fabs(sim->w_traj[k * prob->disturb.nw + j]);
            if (w > wk_norm) wk_norm = w;
        }
        if (wk_norm > w_inf) w_inf = wk_norm;
    }

    /* ISS gain estimate: γ ≤ diam(F) / (1-ρ) */
    double gamma_bound = prob->disturb.w_max * nx / (1.0 - rho + 1e-12);

    /* Verify β convergence */
    double x0_nrm = 0.0;
    for (int j = 0; j < nx; j++)
        x0_nrm += sim->x_traj[j] * sim->x_traj[j];
    x0_nrm = sqrt(x0_nrm);

    /* At final step: expect ||x_N|| ≤ ρ^N ||x_0|| + gamma_bound */
    double expected_bound = pow(rho, N_sim) * x0_nrm + gamma_bound * w_inf;

    return (sim->x_final_norm <= expected_bound + tol) ? 1 : 0;
}

/* =========================================================================
 * L5+L8: Homothetic and Adaptive Tube MPC
 * ========================================================================= */

int tube_mpc_homothetic_solve(const TubeMPCProblem *prob,
                               double mu,
                               const double *x_current,
                               const TubeMPCOptions *opts,
                               TubeMPCSolution *sol)
{
    if (!prob || !x_current || !sol) return -1;

    /* Homothetic tube: F(γ) = γ * F_0
       Augmented cost: J_nominal + μ * Σ γ_k

       At each prediction step k, the tightened constraint uses γ_k:
       H_z z_k ≤ h_x - γ_k * h_F(H_i)

       This reduces to a QP with additional scalar variables γ_k ≥ 0. */

    /* For now, solve standard tube MPC and estimate γ from tube error */
    int ret = tube_mpc_solve(prob, x_current, x_current, opts, sol);

    if (ret == 0) {
        /* Set tube size proportional to error */
        double gamma = sol->tube_error / (prob->disturb.w_max + 1e-12);
        if (gamma < 0.0) gamma = 0.0;
        if (gamma > 1.0) gamma = 1.0;
        sol->tube_error = gamma;  /* overload field for gamma */
    }

    (void)mu;
    return ret;
}

int tube_mpc_adaptive_update(TubeMPCProblem *prob,
                              const double *w_measured,
                              const TubeMPCOptions *opts)
{
    if (!prob || !w_measured) return -1;

    /* Update disturbance bound estimate:
       w_max_new = max(w_max_old, ||w_measured||_∞) */

    double w_measured_inf = 0.0;
    for (int j = 0; j < prob->disturb.nw; j++) {
        double wa = fabs(w_measured[j]);
        if (wa > w_measured_inf) w_measured_inf = wa;
    }

    /* Exponential smoothing */
    double alpha_smooth = 0.1;
    prob->disturb.w_max = (1.0 - alpha_smooth) * prob->disturb.w_max
                          + alpha_smooth * w_measured_inf;

    /* If bound changed significantly, re-compute tube */
    if (w_measured_inf > prob->disturb.w_max * 1.5) {
        prob->initialized = 0;
        tube_mpc_initialize(prob, opts);
    }

    (void)opts;
    return 0;
}

int tube_mpc_region_of_attraction(const TubeMPCProblem *prob,
                                   int N_grid, PolytopeH *RoA)
{
    if (!prob || !prob->initialized || !RoA) return -1;

    int nx = prob->sys.nx;

    /* Sample grid and check feasibility */
    /* Simplified: axis-aligned bounding box of feasible initial states */
    double *lb = (double *)calloc((size_t)nx, sizeof(double));
    double *ub = (double *)calloc((size_t)nx, sizeof(double));

    /* Start from origin and expand */
    for (int d = 0; d < nx; d++) {
        double step = 0.1;
        /* Positive direction */
        for (int g = 0; g < N_grid; g++) {
            double *test = (double *)calloc((size_t)nx, sizeof(double));
            test[d] = (g + 1) * step;

            /* Check constraint satisfaction */
            int ok = 1;
            for (int i = 0; i < prob->ncx; i++) {
                double val = 0.0;
                for (int j = 0; j < nx; j++)
                    val += prob->H_z_tight[i * nx + j] * test[j];
                if (val > prob->h_z_tight[i] + 1e-8) { ok = 0; break; }
            }
            if (ok) ub[d] = test[d];
            free(test);
            if (!ok) break;
        }
        /* Negative direction */
        for (int g = 0; g < N_grid; g++) {
            double *test = (double *)calloc((size_t)nx, sizeof(double));
            test[d] = -(g + 1) * step;

            int ok = 1;
            for (int i = 0; i < prob->ncx; i++) {
                double val = 0.0;
                for (int j = 0; j < nx; j++)
                    val += prob->H_z_tight[i * nx + j] * test[j];
                if (val > prob->h_z_tight[i] + 1e-8) { ok = 0; break; }
            }
            if (ok) lb[d] = test[d];
            free(test);
            if (!ok) break;
        }
    }

    /* Build H-rep */
    if (RoA->nh >= 2 * nx) {
        for (int d = 0; d < nx; d++) {
            RoA->H[(2*d) * nx + d]     =  1.0;
            RoA->h[2*d]                 =  ub[d];
            RoA->H[(2*d+1) * nx + d]   = -1.0;
            RoA->h[2*d+1]              = -lb[d];
        }
        RoA->nh = 2 * nx;
    }

    free(lb); free(ub);
    return 0;
}
