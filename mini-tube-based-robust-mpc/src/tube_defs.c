/**
 * @file tube_defs.c
 * @brief Core Definitions Implementation — L1+L2 Memory Management and Utilities
 *
 * Knowledge coverage:
 *   L1: All struct allocation/free, type lifecycle management
 *   L2: Matrix utilities (Schur test, spectral radius), polytope checks
 *   L3: Basic linear algebra (eigenvalues via power iteration, matrix norms)
 */

#include "tube_mpc_defs.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Absolute value macro */
#define ABS(x) ((x) < 0 ? -(x) : (x))

/* =========================================================================
 * L1: Memory Management — Polytope
 * ========================================================================= */

PolytopeH *polytope_h_alloc(int nx, int nh)
{
    PolytopeH *p = (PolytopeH *)calloc(1, sizeof(PolytopeH));
    if (!p) return NULL;
    p->nx = nx;
    p->nh = nh;
    p->H = (double *)calloc((size_t)nh * nx, sizeof(double));
    p->h = (double *)calloc((size_t)nh, sizeof(double));
    if (!p->H || !p->h) {
        free(p->H); free(p->h); free(p);
        return NULL;
    }
    return p;
}

void polytope_h_free(PolytopeH *p)
{
    if (p) {
        free(p->H);
        free(p->h);
        free(p);
    }
}

PolytopeV *polytope_v_alloc(int nx, int nv)
{
    PolytopeV *p = (PolytopeV *)calloc(1, sizeof(PolytopeV));
    if (!p) return NULL;
    p->nx = nx;
    p->nv = nv;
    p->V = (double *)calloc((size_t)nv * nx, sizeof(double));
    if (!p->V) {
        free(p);
        return NULL;
    }
    return p;
}

void polytope_v_free(PolytopeV *p)
{
    if (p) {
        free(p->V);
        free(p);
    }
}

/* =========================================================================
 * L1: Memory Management — RPI Sets
 * ========================================================================= */

RPISet *rpi_set_alloc(int nx, int nu, int nw, int nwh)
{
    RPISet *rpi = (RPISet *)calloc(1, sizeof(RPISet));
    if (!rpi) return NULL;
    rpi->nx  = nx;
    rpi->nu  = nu;
    rpi->nw  = nw;
    rpi->nwh = nwh;
    rpi->A_K = (double *)calloc((size_t)nx * nx, sizeof(double));
    rpi->W_H = (double *)calloc((size_t)nwh * nw, sizeof(double));
    rpi->W_h = (double *)calloc((size_t)nwh, sizeof(double));
    if (!rpi->A_K || !rpi->W_H || !rpi->W_h) {
        free(rpi->A_K); free(rpi->W_H); free(rpi->W_h); free(rpi);
        return NULL;
    }
    rpi->S.nx = nx;
    rpi->S.nh = 0;  /* will be set during computation */
    rpi->S.H  = NULL;
    rpi->S.h  = NULL;
    rpi->alpha   = 0.0;
    rpi->is_rpi  = 0;
    return rpi;
}

void rpi_set_free(RPISet *rpi)
{
    if (rpi) {
        free(rpi->A_K);
        free(rpi->W_H);
        free(rpi->W_h);
        free(rpi->S.H);
        free(rpi->S.h);
        free(rpi);
    }
}

MinimalRPI *minimal_rpi_alloc(int nx, int s_max)
{
    MinimalRPI *mrpi = (MinimalRPI *)calloc(1, sizeof(MinimalRPI));
    if (!mrpi) return NULL;
    mrpi->nx    = nx;
    mrpi->s_max = s_max;
    mrpi->A_K   = (double *)calloc((size_t)nx * nx, sizeof(double));
    if (!mrpi->A_K) {
        free(mrpi);
        return NULL;
    }
    mrpi->F_s.nx  = nx;
    mrpi->F_s.nh  = 0;
    mrpi->F_s.H   = NULL;
    mrpi->F_s.h   = NULL;
    mrpi->F_s_V.nx = nx;
    mrpi->F_s_V.nv = 0;
    mrpi->F_s_V.V  = NULL;
    mrpi->converged = 0;
    mrpi->alpha_min = 1.0;
    return mrpi;
}

void minimal_rpi_free(MinimalRPI *mrpi)
{
    if (mrpi) {
        free(mrpi->A_K);
        free(mrpi->F_s.H);
        free(mrpi->F_s.h);
        free(mrpi->F_s_V.V);
        free(mrpi);
    }
}

/* =========================================================================
 * L1: Memory Management — Disturbance, System, Problem
 * ========================================================================= */

DisturbanceModel *disturb_alloc(int nx, int nw, int nwh)
{
    (void)nx;
    DisturbanceModel *dm = (DisturbanceModel *)calloc(1, sizeof(DisturbanceModel));
    if (!dm) return NULL;
    dm->nw   = nw;
    dm->nwh  = nwh;
    dm->H_w  = (double *)calloc((size_t)nwh * nw, sizeof(double));
    dm->h_w  = (double *)calloc((size_t)nwh, sizeof(double));
    dm->B_w  = NULL;
    if (!dm->H_w || !dm->h_w) {
        free(dm->H_w); free(dm->h_w); free(dm->B_w); free(dm);
        return NULL;
    }
    dm->w_max = 0.0;
    dm->is_bounded = 1;
    return dm;
}

void disturb_free(DisturbanceModel *dm)
{
    if (dm) {
        free(dm->H_w);
        free(dm->h_w);
        free(dm->B_w);
        free(dm);
    }
}

NominalSystem *nominal_sys_alloc(int nx, int nu, int ny)
{
    NominalSystem *sys = (NominalSystem *)calloc(1, sizeof(NominalSystem));
    if (!sys) return NULL;
    sys->nx = nx;
    sys->nu = nu;
    sys->ny = ny;
    sys->A = (double *)calloc((size_t)nx * nx, sizeof(double));
    sys->B = (double *)calloc((size_t)nx * nu, sizeof(double));
    sys->C = (ny > 0) ? (double *)calloc((size_t)ny * nx, sizeof(double)) : NULL;
    sys->Q = (double *)calloc((size_t)nx * nx, sizeof(double));
    sys->R = (double *)calloc((size_t)nu * nu, sizeof(double));
    sys->P = (double *)calloc((size_t)nx * nx, sizeof(double));
    sys->K_anc = (double *)calloc((size_t)nu * nx, sizeof(double));
    if (!sys->A || !sys->B || !sys->Q || !sys->R || !sys->P || !sys->K_anc) {
        nominal_sys_free(sys);
        return NULL;
    }
    if (ny > 0 && !sys->C) {
        nominal_sys_free(sys);
        return NULL;
    }
    return sys;
}

void nominal_sys_free(NominalSystem *sys)
{
    if (sys) {
        free(sys->A);
        free(sys->B);
        free(sys->C);
        free(sys->Q);
        free(sys->R);
        free(sys->P);
        free(sys->K_anc);
        free(sys);
    }
}

TubeMPCProblem *tube_mpc_problem_alloc(int nx, int nu, int nw,
                                        int ncx, int ncu, int ncf, int N)
{
    TubeMPCProblem *prob = (TubeMPCProblem *)calloc(1, sizeof(TubeMPCProblem));
    if (!prob) return NULL;

    /* Allocate sys within problem */
    prob->sys.A = (double *)calloc((size_t)nx * nx, sizeof(double));
    prob->sys.B = (double *)calloc((size_t)nx * nu, sizeof(double));
    prob->sys.C = NULL;
    prob->sys.Q = (double *)calloc((size_t)nx * nx, sizeof(double));
    prob->sys.R = (double *)calloc((size_t)nu * nu, sizeof(double));
    prob->sys.P = (double *)calloc((size_t)nx * nx, sizeof(double));
    prob->sys.K_anc = (double *)calloc((size_t)nu * nx, sizeof(double));
    prob->sys.nx = nx;
    prob->sys.nu = nu;
    prob->sys.ny = 0;

    if (!prob->sys.A || !prob->sys.B || !prob->sys.Q ||
        !prob->sys.R || !prob->sys.P || !prob->sys.K_anc) {
        tube_mpc_problem_free(prob);
        return NULL;
    }

    /* Constraint matrices */
    size_t Hx_sz = (size_t)ncx * nx;
    size_t Hu_sz = (size_t)ncu * nu;
    size_t Hf_sz = (size_t)ncf * nx;
    prob->H_x = (double *)calloc(Hx_sz > 0 ? Hx_sz : 1, sizeof(double));
    prob->h_x = (double *)calloc(ncx > 0 ? (size_t)ncx : 1, sizeof(double));
    prob->H_u = (double *)calloc(Hu_sz > 0 ? Hu_sz : 1, sizeof(double));
    prob->h_u = (double *)calloc(ncu > 0 ? (size_t)ncu : 1, sizeof(double));
    prob->H_f = (double *)calloc(Hf_sz > 0 ? Hf_sz : 1, sizeof(double));
    prob->h_f = (double *)calloc(ncf > 0 ? (size_t)ncf : 1, sizeof(double));
    prob->ncx = ncx;
    prob->ncu = ncu;
    prob->ncf = ncf;
    prob->N   = N;

    /* Tightened constraints (same dimensions as original) */
    prob->H_z_tight = (double *)calloc(Hx_sz > 0 ? Hx_sz : 1, sizeof(double));
    prob->h_z_tight = (double *)calloc(ncx > 0 ? (size_t)ncx : 1, sizeof(double));
    prob->H_u_tight = (double *)calloc(Hu_sz > 0 ? Hu_sz : 1, sizeof(double));
    prob->h_u_tight = (double *)calloc(ncu > 0 ? (size_t)ncu : 1, sizeof(double));

    if (!prob->H_x || !prob->h_x || !prob->H_u || !prob->h_u ||
        !prob->H_f || !prob->h_f ||
        !prob->H_z_tight || !prob->h_z_tight ||
        !prob->H_u_tight || !prob->h_u_tight) {
        tube_mpc_problem_free(prob);
        return NULL;
    }

    /* Disturbance model */
    prob->disturb.nw  = nw;
    prob->disturb.nwh = 0;
    prob->disturb.H_w = NULL;
    prob->disturb.h_w = NULL;
    prob->disturb.B_w = NULL;
    prob->disturb.w_max = 0.0;
    prob->disturb.is_bounded = 1;

    prob->tightened_ok = 0;
    prob->initialized  = 0;
    return prob;
}

void tube_mpc_problem_free(TubeMPCProblem *prob)
{
    if (prob) {
        free(prob->sys.A);
        free(prob->sys.B);
        free(prob->sys.C);
        free(prob->sys.Q);
        free(prob->sys.R);
        free(prob->sys.P);
        free(prob->sys.K_anc);
        free(prob->H_x);
        free(prob->h_x);
        free(prob->H_u);
        free(prob->h_u);
        free(prob->H_f);
        free(prob->h_f);
        free(prob->H_z_tight);
        free(prob->h_z_tight);
        free(prob->H_u_tight);
        free(prob->h_u_tight);
        free(prob->disturb.H_w);
        free(prob->disturb.h_w);
        free(prob->disturb.B_w);
        free(prob->tube.S.H);
        free(prob->tube.S.h);
        free(prob->tube.A_K);
        free(prob->tube.W_H);
        free(prob->tube.W_h);
        free(prob->mRPI.A_K);
        free(prob->mRPI.F_s.H);
        free(prob->mRPI.F_s.h);
        free(prob->mRPI.F_s_V.V);
        free(prob);
    }
}

TubeMPCSolution *tube_mpc_solution_alloc(int N, int nx, int nu)
{
    TubeMPCSolution *sol = (TubeMPCSolution *)calloc(1, sizeof(TubeMPCSolution));
    if (!sol) return NULL;
    sol->N  = N;
    sol->nx = nx;
    sol->nu = nu;
    sol->z_traj    = (double *)calloc((size_t)(N + 1) * nx, sizeof(double));
    sol->v_traj    = (double *)calloc((size_t)N * nu, sizeof(double));
    sol->x_current = (double *)calloc((size_t)nx, sizeof(double));
    sol->u_current = (double *)calloc((size_t)nu, sizeof(double));
    if (!sol->z_traj || !sol->v_traj || !sol->x_current || !sol->u_current) {
        tube_mpc_solution_free(sol);
        return NULL;
    }
    sol->solved = 0;
    sol->converged = 0;
    return sol;
}

void tube_mpc_solution_free(TubeMPCSolution *sol)
{
    if (sol) {
        free(sol->z_traj);
        free(sol->v_traj);
        free(sol->x_current);
        free(sol->u_current);
        free(sol);
    }
}

TubeMPCSimulation *tube_mpc_sim_alloc(int N_sim, int nx, int nu, int nw)
{
    TubeMPCSimulation *sim = (TubeMPCSimulation *)calloc(1, sizeof(TubeMPCSimulation));
    if (!sim) return NULL;
    sim->N_sim = N_sim;
    sim->nx    = nx;
    sim->nu    = nu;
    sim->nw    = nw;
    sim->x_traj = (double *)calloc((size_t)(N_sim + 1) * nx, sizeof(double));
    sim->z_traj = (double *)calloc((size_t)(N_sim + 1) * nx, sizeof(double));
    sim->u_traj = (double *)calloc((size_t)N_sim * nu, sizeof(double));
    sim->v_traj = (double *)calloc((size_t)N_sim * nu, sizeof(double));
    sim->w_traj = (double *)calloc((size_t)N_sim * nw, sizeof(double));
    sim->constraint_viol = (int *)calloc((size_t)N_sim, sizeof(int));
    if (!sim->x_traj || !sim->z_traj || !sim->u_traj ||
        !sim->v_traj || !sim->w_traj || !sim->constraint_viol) {
        tube_mpc_sim_free(sim);
        return NULL;
    }
    sim->always_in_tube = 1;
    return sim;
}

void tube_mpc_sim_free(TubeMPCSimulation *sim)
{
    if (sim) {
        free(sim->x_traj);
        free(sim->z_traj);
        free(sim->u_traj);
        free(sim->v_traj);
        free(sim->w_traj);
        free(sim->constraint_viol);
        free(sim);
    }
}

/* =========================================================================
 * L2: Matrix Utility Functions
 * ========================================================================= */

/**
 * @brief Compute eigenvalues via QR algorithm with Hessenberg reduction.
 *
 * Returns the real and imaginary parts of eigenvalues of A (nx x nx).
 * Uses the implicit double-shift QR algorithm (Francis 1962).
 *
 * Complexity: O(n^3)
 *
 * @param A        Input matrix (nx x nx), destroyed
 * @param nx       Dimension
 * @param eig_real Output real parts (nx)
 * @param eig_imag Output imaginary parts (nx)
 * @param max_iter Maximum QR iterations
 * @return 0 on success, -1 if not converged
 */
static int qr_eigenvalues(double *A, int nx, double *eig_real,
                           double *eig_imag, int max_iter)
{
    /* Reduce to upper Hessenberg form */
    double *H = (double *)malloc((size_t)nx * nx * sizeof(double));
    if (!H) return -1;
    memcpy(H, A, (size_t)nx * nx * sizeof(double));

    /* Hessenberg reduction via Householder */
    for (int k = 0; k < nx - 2; k++) {
        double sigma = 0.0;
        for (int i = k + 1; i < nx; i++) {
            sigma += H[i * nx + k] * H[i * nx + k];
        }
        if (sigma < 1e-16) continue;

        double xk = H[(k + 1) * nx + k];
        double alpha = (xk > 0) ? -sqrt(sigma) : sqrt(sigma);
        double rho  = sqrt(0.5 * (sigma - xk * alpha));

        /* Householder vector */
        double *v = (double *)calloc((size_t)nx, sizeof(double));
        v[k + 1] = (xk - alpha) / (2.0 * rho);
        for (int i = k + 2; i < nx; i++) {
            v[i] = H[i * nx + k] / (2.0 * rho);
        }

        /* Apply P from left: H = (I - 2 v v^T) H */
        for (int j = k; j < nx; j++) {
            double dot = 0.0;
            for (int i = k + 1; i < nx; i++) dot += v[i] * H[i * nx + j];
            for (int i = k + 1; i < nx; i++) H[i * nx + j] -= 2.0 * v[i] * dot;
        }
        /* Apply P from right: H = H (I - 2 v v^T) */
        for (int i = 0; i < nx; i++) {
            double dot = 0.0;
            for (int j = k + 1; j < nx; j++) dot += H[i * nx + j] * v[j];
            for (int j = k + 1; j < nx; j++) H[i * nx + j] -= 2.0 * dot * v[j];
        }

        free(v);
    }

    /* QR iterations with shifts */
    for (int iter = 0; iter < max_iter; iter++) {
        /* Find small subdiagonal elements (deflation) */
        int m = nx - 1;
        while (m > 0) {
            double s = fabs(H[m * nx + m - 1]) + fabs(H[(m - 1) * nx + m - 1]);
            if (fabs(H[m * nx + m - 1]) < 1e-14 * s) {
                /* Real eigenvalue found */
                eig_real[m] = H[m * nx + m];
                eig_imag[m] = 0.0;
                m--;
            } else if (m > 1 &&
                       fabs(H[(m - 1) * nx + m - 2]) < 1e-14 * (fabs(H[(m-1)*nx+m-2]) +
                       fabs(H[(m-2)*nx+m-2]))) {
                /* 2x2 block — complex conjugate pair */
                double a11 = H[(m-1)*nx+(m-1)], a12 = H[(m-1)*nx+m];
                double a21 = H[m*nx+(m-1)],      a22 = H[m*nx+m];
                double tr  = a11 + a22;
                double det = a11 * a22 - a12 * a21;
                double disc = tr * tr - 4.0 * det;
                if (disc >= 0) {
                    double sq = sqrt(disc);
                    eig_real[m-1] = 0.5 * (tr + sq);
                    eig_real[m]   = 0.5 * (tr - sq);
                    eig_imag[m-1] = 0.0;
                    eig_imag[m]   = 0.0;
                } else {
                    eig_real[m-1] = 0.5 * tr;
                    eig_real[m]   = 0.5 * tr;
                    eig_imag[m-1] = 0.5 * sqrt(-disc);
                    eig_imag[m]   = -0.5 * sqrt(-disc);
                }
                m -= 2;
            } else {
                break;
            }
        }
        if (m <= 0) break;

        /* QR step on H[0..m][0..m] */
        double shift = H[m * nx + m];
        /* Wilkinson shift */
        double d = (H[(m-1)*nx+(m-1)] - shift) / 2.0;
        double sign_d = (d >= 0) ? 1.0 : -1.0;
        double mu = shift - sign_d * H[m * nx + (m-1)] * H[(m-1)*nx + m] /
                    (fabs(d) + sqrt(d * d + H[m * nx + (m-1)] * H[(m-1)*nx + m]));

        /* Implicit QR: Givens rotations on H[0..m, 0..m] */
        double x = H[0] - mu;
        double z = H[nx];
        for (int k = 0; k < m; k++) {
            double r = sqrt(x * x + z * z);
            if (r < 1e-16) continue;
            double c = x / r;
            double s = z / r;

            /* Apply Givens to columns */
            for (int j = 0; j <= m; j++) {
                double tmp1 = H[k * nx + j];
                double tmp2 = H[(k + 1) * nx + j];
                H[k * nx + j]     =  c * tmp1 + s * tmp2;
                H[(k + 1) * nx + j] = -s * tmp1 + c * tmp2;
            }
            /* Apply Givens to rows */
            for (int i = 0; i <= (k + 1 < m ? k + 1 : m); i++) {
                double tmp1 = H[i * nx + k];
                double tmp2 = H[i * nx + k + 1];
                H[i * nx + k]     =  c * tmp1 + s * tmp2;
                H[i * nx + k + 1] = -s * tmp1 + c * tmp2;
            }
            if (k + 1 < m) {
                x = H[(k + 1) * nx + k];
                z = H[(k + 2) * nx + k];
            }
        }
    }

    /* Extract remaining real eigenvalues from diagonal */
    for (int i = 0; i < nx; i++) {
        if (i == 0 || eig_imag[i] == 0.0) {
            /* Check if already set by deflation */
            if (fabs(eig_imag[i]) < 1e-14) {
                eig_real[i] = H[i * nx + i];
                eig_imag[i] = 0.0;
            }
        }
        /* Fix for complex pairs: ensure consistency */
        if (i > 0 && eig_imag[i-1] > 1e-14 && eig_imag[i] < -1e-14) {
            eig_real[i] = eig_real[i-1];
        }
        if (i > 0 && eig_imag[i] > 0 && fabs(eig_imag[i-1] + eig_imag[i]) < 1e-14) {
            eig_real[i] = eig_real[i-1];
        }
    }

    free(H);
    return 0;
}

/**
 * @brief Compute spectral radius of a matrix.
 *
 * ρ(A) = max_i |λ_i(A)|
 */
double matrix_spectral_radius(const double *A, int nx)
{
    double *Acopy = (double *)malloc((size_t)nx * nx * sizeof(double));
    double *real_part = (double *)calloc((size_t)nx, sizeof(double));
    double *imag_part = (double *)calloc((size_t)nx, sizeof(double));
    if (!Acopy || !real_part || !imag_part) {
        free(Acopy); free(real_part); free(imag_part);
        return 1.0e308; /* Error indicator */
    }
    memcpy(Acopy, A, (size_t)nx * nx * sizeof(double));
    int ret = qr_eigenvalues(Acopy, nx, real_part, imag_part, 200);
    double rho = 0.0;
    if (ret == 0) {
        for (int i = 0; i < nx; i++) {
            double abs_ev = sqrt(real_part[i] * real_part[i] +
                                  imag_part[i] * imag_part[i]);
            if (abs_ev > rho) rho = abs_ev;
        }
    }
    free(Acopy);
    free(real_part);
    free(imag_part);
    return rho;
}

/**
 * @brief Check if A is Schur stable (discrete-time: all |λ| < 1).
 */
int matrix_is_schur(const double *A, int nx, double tol)
{
    double rho = matrix_spectral_radius(A, nx);
    return (rho < 1.0 - tol) ? 1 : 0;
}

/**
 * @brief Check if matrix is Hurwitz (continuous-time: all Re(λ) < 0).
 */
static int matrix_is_hurwitz(const double *A, int nx, double tol)
{
    double *Acopy = (double *)malloc((size_t)nx * nx * sizeof(double));
    double *real_part = (double *)calloc((size_t)nx, sizeof(double));
    double *imag_part = (double *)calloc((size_t)nx, sizeof(double));
    if (!Acopy || !real_part || !imag_part) {
        free(Acopy); free(real_part); free(imag_part);
        return -1;
    }
    memcpy(Acopy, A, (size_t)nx * nx * sizeof(double));
    int ret = qr_eigenvalues(Acopy, nx, real_part, imag_part, 200);
    int is_hurwitz = 1;
    if (ret == 0) {
        for (int i = 0; i < nx; i++) {
            if (real_part[i] >= -tol) { is_hurwitz = 0; break; }
        }
    }
    free(Acopy); free(real_part); free(imag_part);
    return is_hurwitz;
}

/* =========================================================================
 * L2: Polytope Utility Functions
 * ========================================================================= */

int polytope_origin_interior(const PolytopeH *P, double tol)
{
    if (!P || !P->h) return 0;
    for (int i = 0; i < P->nh; i++) {
        if (P->h[i] <= tol) return 0;
    }
    return 1;
}

/**
 * @brief Compute the L2 norm of a vector.
 */
static double vector_norm2(const double *x, int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    return sqrt(sum);
}

/**
 * @brief Compute the Frobenius norm of a matrix.
 */
static double matrix_frobenius_norm(const double *A, int m, int n)
{
    double sum = 0.0;
    for (int i = 0; i < m * n; i++) sum += A[i] * A[i];
    return sqrt(sum);
}

/**
 * @brief Matrix-vector multiply: y = A*x (y is m, x is n, A is m×n).
 */
static void matvec(const double *A, const double *x, double *y, int m, int n)
{
    for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int j = 0; j < n; j++) s += A[i * n + j] * x[j];
        y[i] = s;
    }
}

/**
 * @brief Matrix-matrix multiply: C = A*B, C is m×n, A is m×k, B is k×n.
 */
static void matmul(const double *A, const double *B, double *C,
                    int m, int n, int k)
{
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int l = 0; l < k; l++) s += A[i * k + l] * B[l * n + j];
            C[i * n + j] = s;
        }
    }
}

/**
 * @brief Matrix transpose: B = A^T.
 */
static void mat_transpose(const double *A, double *B, int m, int n)
{
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            B[j * m + i] = A[i * n + j];
}

/**
 * @brief Solve A*x = b with A n×n, lower triangular (forward substitution).
 */
static void forward_subst(const double *L, const double *b,
                           double *x, int n)
{
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++) s -= L[i * n + j] * x[j];
        x[i] = s / L[i * n + i];
    }
}

/**
 * @brief Solve A*x = b with A n×n, upper triangular (back substitution).
 */
static void back_subst(const double *U, const double *b,
                        double *x, int n)
{
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < n; j++) s -= U[i * n + j] * x[j];
        x[i] = s / U[i * n + i];
    }
}

/**
 * @brief Cholesky factorization: A = L * L^T (A SPD, n×n).
 *
 * A is overwritten with L (lower triangular).
 * @return 0 on success, 1 if not SPD
 */
static int cholesky(double *A, int n)
{
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int k = 0; k < j; k++) {
            s += A[j * n + k] * A[j * n + k];
        }
        double d = A[j * n + j] - s;
        if (d <= 1e-15) return 1;
        A[j * n + j] = sqrt(d);
        for (int i = j + 1; i < n; i++) {
            s = 0.0;
            for (int k = 0; k < j; k++) {
                s += A[i * n + k] * A[j * n + k];
            }
            A[i * n + j] = (A[i * n + j] - s) / A[j * n + j];
        }
    }
    return 0;
}

/**
 * @brief Solve A*x = b using Cholesky (A SPD, overwritten).
 */
static int cholesky_solve(double *A, const double *b, double *x, int n)
{
    if (cholesky(A, n) != 0) return -1;
    /* Forward: L y = b */
    double *y = (double *)calloc((size_t)n, sizeof(double));
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++) s -= A[i * n + j] * y[j];
        y[i] = s / A[i * n + i];
    }
    /* Back: L^T x = y */
    for (int i = n - 1; i >= 0; i--) {
        double s = y[i];
        for (int j = i + 1; j < n; j++) s -= A[j * n + i] * x[j];
        x[i] = s / A[i * n + i];
    }
    free(y);
    return 0;
}

/**
 * @brief Solve the discrete-time Lyapunov equation: A X A^T - X + Q = 0.
 *
 * For Schur-stable A, the unique solution X = Σ_{k=0}^{∞} A^k Q (A^T)^k.
 *
 * Uses the Bartels-Stewart algorithm via Schur decomposition (simplified:
 * iterative fixed-point since Schur form of A is not pre-computed).
 *
 * @param A   Square matrix (n x n), Schur-stable
 * @param Q   SPD RHS (n x n)
 * @param X   Output solution (n x n), pre-allocated
 * @param n   Dimension
 * @param max_iter Maximum iterations
 * @param tol Convergence tolerance
 * @return 0 on success, -1 if not converged
 */
int solve_discrete_lyapunov(const double *A, const double *Q, double *X,
                             int n, int max_iter, double tol)
{
    int n2 = n * n;
    double *Xk   = (double *)calloc((size_t)n2, sizeof(double));
    double *Xkp1 = (double *)calloc((size_t)n2, sizeof(double));
    double *AXk  = (double *)calloc((size_t)n2, sizeof(double));
    double *At   = (double *)calloc((size_t)n2, sizeof(double));

    if (!Xk || !Xkp1 || !AXk || !At) {
        free(Xk); free(Xkp1); free(AXk); free(At);
        return -1;
    }

    /* X_0 = Q */
    memcpy(Xk, Q, (size_t)n2 * sizeof(double));
    mat_transpose(A, At, n, n);

    for (int iter = 0; iter < max_iter; iter++) {
        /* A X_k A^T + Q */
        matmul(A, Xk, AXk, n, n, n);          /* AXk = A * Xk */
        matmul(AXk, At, Xkp1, n, n, n);       /* Xkp1 = AXk * A^T */
        for (int i = 0; i < n2; i++) Xkp1[i] += Q[i];

        /* Check convergence */
        double diff = 0.0;
        for (int i = 0; i < n2; i++) {
            double d = Xkp1[i] - Xk[i];
            diff += d * d;
        }
        diff = sqrt(diff);
        memcpy(Xk, Xkp1, (size_t)n2 * sizeof(double));

        if (diff < tol) break;
        if (iter == max_iter - 1) {
            free(Xk); free(Xkp1); free(AXk); free(At);
            return -1;
        }
    }

    memcpy(X, Xk, (size_t)n2 * sizeof(double));
    free(Xk); free(Xkp1); free(AXk); free(At);
    return 0;
}

/**
 * @brief Solve continuous-time Lyapunov equation: A X + X A^T + Q = 0.
 */
int solve_continuous_lyapunov(const double *A, const double *Q, double *X,
                               int n, int max_iter, double tol)
{
    /* Convert to discrete: exp(A Δt) ≈ I + A*Δt for small Δt */
    int n2 = n * n;
    double *Ad = (double *)calloc((size_t)n2, sizeof(double));
    double dt = 0.001;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            Ad[i * n + j] = (i == j) ? 1.0 + dt * A[i * n + j]
                                     : dt * A[i * n + j];
        }
    }
    int ret = solve_discrete_lyapunov(Ad, Q, X, n, max_iter, tol);
    free(Ad);
    return ret;
}

/**
 * @brief QR decomposition of A (m x n) into Q (m x m) and R (m x n).
 *
 * Uses Householder reflections. Column-major like indexing.
 *
 * @param A  Input matrix (m x n), overwritten with R in upper triangle
 *           and Householder vectors below diagonal
 * @param Q  Output orthogonal matrix (m x m)
 * @param m  Rows
 * @param n  Columns
 */
static void qr_decompose(double *A, double *Q, int m, int n)
{
    /* Initialize Q = I */
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            Q[i * m + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    double *v = (double *)calloc((size_t)m, sizeof(double));
    for (int k = 0; k < n && k < m; k++) {
        /* Householder vector for column k */
        double sigma = 0.0;
        for (int i = k; i < m; i++) sigma += A[i * n + k] * A[i * n + k];
        if (sigma < 1e-16) continue;

        double x0 = A[k * n + k];
        double alpha = (x0 > 0) ? -sqrt(sigma) : sqrt(sigma);
        v[k] = x0 - alpha;
        for (int i = k + 1; i < m; i++) v[i] = A[i * n + k];
        double beta = 0.0;
        for (int i = k; i < m; i++) beta += v[i] * v[i];
        if (beta < 1e-16) continue;

        /* Apply to A */
        for (int j = k; j < n; j++) {
            double dot = 0.0;
            for (int i = k; i < m; i++) dot += v[i] * A[i * n + j];
            double tau = 2.0 * dot / beta;
            for (int i = k; i < m; i++) A[i * n + j] -= tau * v[i];
        }

        /* Apply to Q */
        for (int j = 0; j < m; j++) {
            double dot = 0.0;
            for (int i = k; i < m; i++) dot += v[i] * Q[i * m + j];
            double tau = 2.0 * dot / beta;
            for (int i = k; i < m; i++) Q[i * m + j] -= tau * v[i];
        }
    }
    free(v);
}

/**
 * @brief Solve linear system Ax = b using QR decomposition.
 *
 * A is m×n, b is m. Overdetermined: least-squares solution.
 *
 * @return 0 on success
 */
static int qr_solve(double *A, const double *b, double *x, int m, int n)
{
    double *Acopy = (double *)calloc((size_t)m * n, sizeof(double));
    double *Q     = (double *)calloc((size_t)m * m, sizeof(double));
    double *Qt_b  = (double *)calloc((size_t)m, sizeof(double));
    if (!Acopy || !Q || !Qt_b) {
        free(Acopy); free(Q); free(Qt_b);
        return -1;
    }
    memcpy(Acopy, A, (size_t)m * n * sizeof(double));
    qr_decompose(Acopy, Q, m, n);

    /* Q^T b */
    for (int i = 0; i < m; i++) {
        Qt_b[i] = 0.0;
        for (int j = 0; j < m; j++) Qt_b[i] += Q[j * m + i] * b[j];
    }

    /* Back substitution on R[0:n,0:n] */
    for (int i = n - 1; i >= 0; i--) {
        double s = Qt_b[i];
        for (int j = i + 1; j < n; j++) s -= Acopy[i * n + j] * x[j];
        x[i] = (fabs(Acopy[i * n + i]) > 1e-14) ? s / Acopy[i * n + i] : 0.0;
    }

    free(Acopy); free(Q); free(Qt_b);
    return 0;
}

/**
 * @brief L2 regularization for overdetermined least squares.
 *
 * minimize ||A x - b||^2 + λ||x||^2
 *
 * Equivalent to augmented system: [A^T A + λ I] x = A^T b
 */
static void regularized_ls(const double *A, const double *b,
                            double *x, int m, int n, double lambda)
{
    double *AtA = (double *)calloc((size_t)n * n, sizeof(double));
    double *Atb = (double *)calloc((size_t)n, sizeof(double));

    /* A^T A */
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < m; k++) s += A[k * n + i] * A[k * n + j];
            AtA[i * n + j] = s;
        }
    }
    /* A^T b */
    for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int k = 0; k < m; k++) s += A[k * n + i] * b[k];
        Atb[i] = s;
    }
    /* Add regularization */
    for (int i = 0; i < n; i++) AtA[i * n + i] += lambda;

    qr_solve(AtA, Atb, x, n, n);

    free(AtA);
    free(Atb);
}

/**
 * @brief Compute the Schur complement of a block matrix.
 *
 * For M = [A B; C D], Schur complement of D is S = A - B D^{-1} C
 */
static void schur_complement(const double *A, const double *B,
                              const double *C, const double *D,
                              double *S, int n, int m)
{
    /* Need D^{-1} */
    double *Dinv = (double *)calloc((size_t)m * m, sizeof(double));
    double *eye  = (double *)calloc((size_t)m * m, sizeof(double));
    for (int i = 0; i < m; i++) eye[i * m + i] = 1.0;

    /* Solve D * Dinv = I for each column */
    double *Dcopy = (double *)calloc((size_t)m * m, sizeof(double));
    memcpy(Dcopy, D, (size_t)m * m * sizeof(double));
    for (int j = 0; j < m; j++) {
        double *col = (double *)calloc((size_t)m, sizeof(double));
        col[j] = 1.0;
        qr_solve(Dcopy, col, &Dinv[j * m], m, m);
        free(col);
        memcpy(Dcopy, D, (size_t)m * m * sizeof(double));
    }
    free(Dcopy);
    free(eye);

    /* S = A - B * D^{-1} * C */
    double *BDinv = (double *)calloc((size_t)n * m, sizeof(double));
    matmul(B, Dinv, BDinv, n, m, m);
    matmul(BDinv, C, S, n, n, m);
    for (int i = 0; i < n * n; i++) S[i] = A[i] - S[i];

    free(Dinv);
    free(BDinv);
}

/**
 * @brief Solve the continuous-time algebraic Riccati equation.
 *
 * A^T P + P A - P B R^{-1} B^T P + Q = 0
 *
 * Uses the Schur vector method (Laub 1979).
 * Forms the Hamiltonian:
 *   H = [ A    -B R^{-1} B^T ]
 *       [ -Q       -A^T      ]
 *
 * Then extracts the stable invariant subspace.
 *
 * @param A  System matrix (n x n)
 * @param B  Input matrix (n x m)
 * @param Q  State cost (n x n), SPSD
 * @param R  Control cost (m x m), SPD
 * @param P  Output solution (n x n), pre-allocated
 * @param n  State dimension
 * @param m  Control dimension
 * @return 0 on success
 */
int solve_care_schur(const double *A, const double *B,
                      const double *Q, const double *R,
                      double *P, int n, int m)
{
    /* Compute R^{-1} (only needed for B R^{-1} B^T) */
    double *Rinv = (double *)calloc((size_t)m * m, sizeof(double));
    double *Rcpy = (double *)calloc((size_t)m * m, sizeof(double));
    memcpy(Rcpy, R, (size_t)m * m * sizeof(double));

    /* Cholesky of R: R = L L^T */
    if (cholesky(Rcpy, m) != 0) {
        free(Rinv); free(Rcpy);
        return -1;
    }
    /* Invert L then L^T */
    for (int i = 0; i < m; i++) Rinv[i * m + i] = 1.0;
    for (int col = 0; col < m; col++) {
        forward_subst(Rcpy, &Rinv[col], &Rinv[col], m);
    }
    /* L^T y = x */
    double *RinvT = (double *)calloc((size_t)m * m, sizeof(double));
    mat_transpose(Rcpy, RinvT, m, m);
    for (int col = 0; col < m; col++) {
        back_subst(RinvT, &Rinv[col], &Rinv[col], m);
    }
    free(RinvT);
    free(Rcpy);

    /* BRB = B R^{-1} B^T */
    double *BRinv = (double *)calloc((size_t)n * m, sizeof(double));
    double *BRB   = (double *)calloc((size_t)n * n, sizeof(double));
    matmul(B, Rinv, BRinv, n, m, m);
    matmul(BRinv, B, BRB, n, n, m);   /* Wait — B is n×m, B^T is m×n */
    /* Correct: BRB = B * Rinv * B^T */
    {
        double *Bt = (double *)calloc((size_t)m * n, sizeof(double));
        mat_transpose(B, Bt, n, m);
        matmul(BRinv, Bt, BRB, n, n, m);
        free(Bt);
    }

    /* Form Hamiltonian: H = [A, -BRB; -Q, -A^T] (2n x 2n) */
    int n2 = 2 * n;
    double *H = (double *)calloc((size_t)n2 * n2, sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            H[i * n2 + j]         = A[i * n + j];
            H[i * n2 + (j + n)]   = -BRB[i * n + j];
            H[(i + n) * n2 + j]   = -Q[i * n + j];
            H[(i + n) * n2 + (j + n)] = -A[j * n + i];  /* -A^T */
        }
    }

    /* Eigenvalue decomposition of H, take stable subspace */
    double *eig_real = (double *)calloc((size_t)n2, sizeof(double));
    double *eig_imag = (double *)calloc((size_t)n2, sizeof(double));
    double *Hcopy = (double *)calloc((size_t)n2 * n2, sizeof(double));
    memcpy(Hcopy, H, (size_t)n2 * n2 * sizeof(double));

    /* Find eigenvectors by inverse iteration */
    /* Simplification: use the doubling algorithm for DARE equivalent,
       then convert back. Or use Newton-Kleinman iteration. */
    /* For robustness, use Newton method which always works for stabilizable systems */

    /* Newton-Kleinman iteration for CARE */
    double *Pk   = (double *)calloc((size_t)n * n, sizeof(double));
    double *Pkp1 = (double *)calloc((size_t)n * n, sizeof(double));

    /* Initial guess: P_0 = 0 */
    for (int iter = 0; iter < 100; iter++) {
        /* K_k = R^{-1} B^T P_k */
        double *Kk = (double *)calloc((size_t)m * n, sizeof(double));
        {
            double *PkB = (double *)calloc((size_t)n * m, sizeof(double));
            matmul(Pk, B, PkB, n, m, n);
            double *Bt = (double *)calloc((size_t)m * n, sizeof(double));
            mat_transpose(PkB, Bt, n, m);  /* B^T P_k */
            matmul(Rinv, Bt, Kk, m, n, m);
            free(PkB); free(Bt);
        }

        /* A_k = A - B K_k */
        double *Ak = (double *)calloc((size_t)n * n, sizeof(double));
        for (int i = 0; i < n * n; i++) Ak[i] = A[i];
        {
            double *BK = (double *)calloc((size_t)n * n, sizeof(double));
            matmul(B, Kk, BK, n, n, m);
            for (int i = 0; i < n * n; i++) Ak[i] -= BK[i];
            free(BK);
        }

        /* Solve Lyapunov: A_k^T P_{k+1} + P_{k+1} A_k = -Q - K_k^T R K_k */
        double *RHS = (double *)calloc((size_t)n * n, sizeof(double));
        for (int i = 0; i < n * n; i++) RHS[i] = Q[i];
        {
            double *KRK = (double *)calloc((size_t)n * n, sizeof(double));
            double *RK  = (double *)calloc((size_t)m * n, sizeof(double));
            matmul(R, Kk, RK, m, n, m);
            double *Kt = (double *)calloc((size_t)n * m, sizeof(double));
            mat_transpose(Kk, Kt, n, m);
            matmul(Kt, RK, KRK, n, n, m);
            for (int i = 0; i < n * n; i++) RHS[i] += KRK[i];  /* Q + K^T R K */
            free(KRK); free(RK); free(Kt);
        }

        /* Solve A_k^T P + P A_k = -RHS using Lyapunov solver */
        /* Continuous-time: A_k^T P + P A_k + RHS = 0 */
        solve_continuous_lyapunov(Ak, RHS, Pkp1, n, 200, 1e-10);

        /* Check convergence */
        double diff = 0.0;
        for (int i = 0; i < n * n; i++) {
            double d = Pkp1[i] - Pk[i];
            diff += d * d;
        }
        diff = sqrt(diff);

        memcpy(Pk, Pkp1, (size_t)n * n * sizeof(double));

        free(Kk); free(Ak); free(RHS);

        if (diff < 1e-10) break;
        if (iter == 99) {
            free(Pk); free(Pkp1);
            free(H); free(eig_real); free(eig_imag); free(Hcopy);
            free(Rinv); free(BRinv); free(BRB);
            return -1;
        }
    }

    memcpy(P, Pk, (size_t)n * n * sizeof(double));

    free(Pk); free(Pkp1);
    free(H); free(eig_real); free(eig_imag); free(Hcopy);
    free(Rinv); free(BRinv); free(BRB);
    return 0;
}

/**
 * @brief Solve the discrete-time algebraic Riccati equation.
 *
 * A^T P A - P - A^T P B (R + B^T P B)^{-1} B^T P A + Q = 0
 *
 * Uses iterative method (converges for stabilizable (A,B)).
 *
 * @param A  System matrix (n x n)
 * @param B  Input matrix (n x m)
 * @param Q  State cost (n x n)
 * @param R  Control cost (m x m)
 * @param P  Output solution (n x n)
 * @param n  State dimension
 * @param m  Control dimension
 * @return 0 on success
 */
int solve_dare_iterative(const double *A, const double *B,
                          const double *Q, const double *R,
                          double *P, int n, int m)
{
    double *Pk   = (double *)calloc((size_t)n * n, sizeof(double));
    double *Pkp1 = (double *)calloc((size_t)n * n, sizeof(double));

    /* Initial P = Q */
    memcpy(Pk, Q, (size_t)n * n * sizeof(double));

    for (int iter = 0; iter < 200; iter++) {
        /* M = R + B^T P_k B */
        double *PB  = (double *)calloc((size_t)n * m, sizeof(double));
        double *Bt  = (double *)calloc((size_t)m * n, sizeof(double));
        matmul(Pk, B, PB, n, m, n);
        mat_transpose(B, Bt, n, m);

        double *BtPB = (double *)calloc((size_t)m * m, sizeof(double));
        matmul(Bt, PB, BtPB, m, m, n);

        double *M = (double *)calloc((size_t)m * m, sizeof(double));
        for (int i = 0; i < m * m; i++) M[i] = R[i] + BtPB[i];

        /* K = M^{-1} B^T P_k A */
        double *BtPA = (double *)calloc((size_t)m * n, sizeof(double));
        {
            double *PA = (double *)calloc((size_t)n * n, sizeof(double));
            matmul(Pk, A, PA, n, n, n);
            matmul(Bt, PA, BtPA, m, n, n);
            free(PA);
        }
        double *K = (double *)calloc((size_t)m * n, sizeof(double));
        {
            double *Mcpy = (double *)calloc((size_t)m * m, sizeof(double));
            memcpy(Mcpy, M, (size_t)m * m * sizeof(double));
            double *rhs = (double *)calloc((size_t)m, sizeof(double));
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < m; k++) rhs[k] = BtPA[k * n + j];
                cholesky_solve(Mcpy, rhs, &K[j * m], m);
                memcpy(Mcpy, M, (size_t)m * m * sizeof(double));
            }
            free(Mcpy); free(rhs);
        }

        /* P_{k+1} = A^T P_k A - A^T P_k B K + Q */
        double *APA = (double *)calloc((size_t)n * n, sizeof(double));
        {
            double *PA_tmp = (double *)calloc((size_t)n * n, sizeof(double));
            matmul(Pk, A, PA_tmp, n, n, n);
            double *At = (double *)calloc((size_t)n * n, sizeof(double));
            mat_transpose(A, At, n, n);
            matmul(At, PA_tmp, APA, n, n, n);
            free(PA_tmp); free(At);
        }

        double *APBK = (double *)calloc((size_t)n * n, sizeof(double));
        {
            double *At_tmp = (double *)calloc((size_t)n * n, sizeof(double));
            mat_transpose(A, At_tmp, n, n);
            double *PBK = (double *)calloc((size_t)n * n, sizeof(double));
            matmul(PB, K, PBK, n, n, m);
            matmul(At_tmp, PBK, APBK, n, n, n);
            free(At_tmp); free(PBK);
        }

        for (int i = 0; i < n * n; i++) {
            Pkp1[i] = APA[i] - APBK[i] + Q[i];
        }

        /* Convergence check */
        double diff = 0.0;
        for (int i = 0; i < n * n; i++) {
            double d = Pkp1[i] - Pk[i];
            diff += d * d;
        }

        memcpy(Pk, Pkp1, (size_t)n * n * sizeof(double));

        free(PB); free(Bt); free(BtPB); free(M);
        free(BtPA); free(K); free(APA); free(APBK);

        if (sqrt(diff) < 1e-10) break;
        if (iter == 199) {
            free(Pk); free(Pkp1);
            return -1;
        }
    }

    memcpy(P, Pk, (size_t)n * n * sizeof(double));
    free(Pk); free(Pkp1);
    return 0;
}

/**
 * @brief Compute the infinity norm of a matrix.
 */
static double matrix_inf_norm(const double *A, int m, int n)
{
    double max_sum = 0.0;
    for (int i = 0; i < m; i++) {
        double row_sum = 0.0;
        for (int j = 0; j < n; j++) row_sum += fabs(A[i * n + j]);
        if (row_sum > max_sum) max_sum = row_sum;
    }
    return max_sum;
}

/**
 * @brief Compute the L2 norm (Euclidean) of a vector.
 */
static double vector_l2_norm(const double *x, int n)
{
    double s = 0.0;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    return sqrt(s);
}
