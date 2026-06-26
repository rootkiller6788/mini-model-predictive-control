/**
 * @file stochastic_model.h
 * @brief Stochastic system model definitions (L1 & L3)
 *
 * Defines linear and nonlinear stochastic system models
 * with various noise structures.
 *
 * References:
 *   Astrom: "Introduction to Stochastic Control Theory" (1970)
 *   Kumar & Varaiya: "Stochastic Systems" (1986)
 */

#ifndef STOCHASTIC_MODEL_H
#define STOCHASTIC_MODEL_H

#include <stddef.h>
#include <stdint.h>

/* ─── L1: Noise Model Definitions ──────────────────────────────────── */

/** Noise distribution type */
typedef enum {
    NOISE_GAUSSIAN = 0,
    NOISE_UNIFORM = 1,
    NOISE_LAPLACE = 2,
    NOISE_STUDENT_T = 3,
    NOISE_EMPIRICAL = 4,
    NOISE_MOMENT_AMBIGUITY = 5
} noise_distribution_t;

/** Noise model descriptor (L1) */
typedef struct {
    noise_distribution_t dist;   /* Distribution family */
    double *mean;                /* Mean μ ∈ R^nx */
    double *covariance;          /* Covariance Σ ∈ R^(nx × nx), row-major */
    double *support_lb;          /* Support lower bound (for bounded noise) */
    double *support_ub;          /* Support upper bound */
    size_t dim;                  /* Dimension = nx */
    int is_stationary;           /* 1 if time-invariant, 0 if time-varying */
    /* For empirical distributions */
    double *samples;             /* Sample matrix (n_samples × dim), row-major */
    size_t n_samples;
    /* For moment ambiguity: bounds on mean/cov */
    double mean_bound_radius;    /* ||μ - μ̂|| ≤ ρ */
    double cov_bound_radius;     /* ||Σ - Σ̂||_F ≤ δ */
} noise_model_t;

/* ─── L1: Linear Stochastic System ──────────────────────────────────── */

/** Linear time-invariant system with additive noise (L1, L3)
 *  x_{k+1} = A x_k + B u_k + G w_k
 *  y_k     = C x_k + v_k
 *
 *  This is the workhorse model for stochastic MPC.
 *  Reference: Rawlings et al. (2017), §2.2
 */
typedef struct {
    double *A;          /* State matrix (nx × nx), row-major */
    double *B;          /* Input matrix (nx × nu), row-major */
    double *G;          /* Noise input matrix (nx × nw), row-major */
    double *C;          /* Output matrix (ny × nx), row-major */
    size_t nx;          /* State dimension */
    size_t nu;          /* Input dimension */
    size_t nw;          /* Process noise dimension */
    size_t ny;          /* Output dimension */
    noise_model_t w;    /* Process noise model */
    noise_model_t v;    /* Measurement noise model */
    double *x0_mean;    /* Initial state mean */
    double *x0_cov;     /* Initial state covariance */
    int time_varying;   /* 0 = LTI, 1 = LTV */
} stochastic_linear_system_t;

/* ─── L1: Multiplicative Noise System ───────────────────────────────── */

/** System with multiplicative (state-dependent) noise:
 *  x_{k+1} = (A + Σ_j w_k^j A_j) x_k + (B + Σ_j w_k^j B_j) u_k + G w_k^0
 *
 *  Used in: portfolio optimization, networked control with dropouts.
 *  Reference: Boyd et al. (1994), "Linear Matrix Inequalities", §6.4
 */
typedef struct {
    stochastic_linear_system_t nominal;
    double **A_noise;       /* Array of noise state matrices [J × (nx×nx)] */
    double **B_noise;       /* Array of noise input matrices [J × (nx×nu)] */
    size_t n_noise_modes;   /* Number of multiplicative noise terms J */
    double *noise_variance; /* Variance of each w^j term [J] */
} multiplicative_noise_system_t;

/* ─── L1: Jump Markov Linear System ─────────────────────────────────── */

/** Jump Markov Linear System (JMLS):
 *  x_{k+1} = A(θ_k) x_k + B(θ_k) u_k + w_k
 *  where θ_k ∈ {1,...,M} is a Markov chain with transition matrix Π.
 *
 *  Used in: fault-tolerant control, multi-regime systems.
 *  Reference: Costa, Fragoso, Marques (2005)
 */
typedef struct {
    stochastic_linear_system_t *modes;  /* M system modes */
    double *Pi;                         /* Transition matrix Π (M×M), row-stochastic */
    size_t n_modes;                     /* Number of Markov states M */
    double *stationary_dist;            /* Stationary distribution π_s (length M) */
    int mode_observable;                /* 1 if mode is measured, 0 if hidden */
} jump_markov_system_t;

/* ─── L3: Covariance Propagation ───────────────────────────────────── */

/**
 * Propagate state mean and covariance one step forward.
 *
 * Mean:     μ_{k+1} = A μ_k + B u_k + G μ_w
 * Cov:      Σ_{k+1} = A Σ_k A' + G Σ_w G'
 *
 * Complexity: O(nx³) for matrix multiplications.
 * Theorem (Separation): Under Gaussian noise, mean and covariance
 * propagate independently of the control for LTI systems (Aström, 1970).
 *
 * @param A, G     System matrices
 * @param B         Input matrix (or NULL if no control input)
 * @param mu_k      Current state mean (length nx)
 * @param Sigma_k   Current state covariance (length nx*nx, row-major)
 * @param u_k       Control input (length nu, or NULL)
 * @param mu_w      Process noise mean (length nw)
 * @param Sigma_w   Process noise covariance (nw*nw)
 * @param mu_next   Output: next state mean
 * @param Sigma_next Output: next state covariance
 * @param nx, nu, nw Dimensions
 */
void stochastic_model_predict(
    const double *A, const double *B, const double *G,
    const double *mu_k, const double *Sigma_k,
    const double *u_k,
    const double *mu_w, const double *Sigma_w,
    double *mu_next, double *Sigma_next,
    size_t nx, size_t nu, size_t nw);

/**
 * Compute the steady-state covariance (Lyapunov equation):
 *   Σ_∞ = A Σ_∞ A' + G Σ_w G'
 *
 * Solved via the doubling algorithm (Smith method).
 * Reference: Davison & Man (1968), IEEE TAC.
 *
 * @param A           State matrix (nx × nx)
 * @param G_Sigma_Gt  G Σ_w G' matrix (nx × nx)
 * @param Sigma_ss    Output steady-state covariance
 * @param nx          Dimension
 * @param max_iter    Max iterations
 * @param tol         Convergence tolerance
 * @return Iterations used, -1 if no convergence
 */
int stochastic_model_steady_state_cov(
    const double *A, const double *G_Sigma_Gt,
    double *Sigma_ss, size_t nx, size_t max_iter, double tol);

/**
 * Compute the cross-covariance for a multi-step prediction.
 * For horizon N, computes Σ_{i,j} = cov(x_i, x_j) for all i,j.
 * Needed for joint chance constraints.
 *
 * @param A           State matrix
 * @param Sigma_w     Noise covariance
 * @param N           Horizon
 * @param Sigma_ij    Output: stacked block matrix [N*nx × N*nx]
 * @param nx          State dimension
 */
void stochastic_model_block_covariance(
    const double *A, const double *Sigma_w,
    size_t N, double *Sigma_ij, size_t nx);

/**
 * Sample from the noise distribution at a given index.
 *
 * For Gaussian: Box-Muller transform.
 * For uniform: linear scaling.
 * For empirical: random index draw.
 *
 * @param noise       Noise model descriptor
 * @param sample_out  Output sample (length noise->dim)
 * @param seed        Seed for reproducible sampling (0 = use time-based seed)
 */
void noise_model_sample(const noise_model_t *noise,
                        double *sample_out, uint64_t seed);

/**
 * Compute the quantile function (inverse CDF) for a given distribution.
 *
 * Gaussian:  Φ⁻¹(p)
 * Laplace:   -b·sign(p-0.5)·ln(1-2|p-0.5|)
 * Uniform:   a + p·(b-a)
 *
 * @param dist   Distribution type
 * @param p      Probability level (0 < p < 1)
 * @param params Distribution parameters (vary by type)
 *               Gaussian: [μ, σ]
 *               Laplace: [μ, b]
 *               Uniform: [a, b]
 * @return Quantile value q such that P(X ≤ q) = p
 */
double noise_model_quantile(noise_distribution_t dist, double p,
                            const double *params);

/**
 * Free all memory in a noise model.
 */
void noise_model_free(noise_model_t *noise);

/**
 * Free all memory in a linear stochastic system.
 */
void stochastic_linear_system_free(stochastic_linear_system_t *sys);

/**
 * Free a multiplicative noise system.
 */
void multiplicative_noise_system_free(multiplicative_noise_system_t *sys);

/**
 * Free a jump Markov system.
 */
void jump_markov_system_free(jump_markov_system_t *jmls);

#endif /* STOCHASTIC_MODEL_H */
