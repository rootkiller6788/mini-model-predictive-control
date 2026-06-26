/**
 * @file chance_constraints.h
 * @brief Chance (probabilistic) constraint definitions and reformulation
 *
 * A chance constraint has the form:
 *   P[ g(x, u, w) ≤ 0 ] ≥ 1 - ε
 *
 * where ε ∈ (0, 1) is the maximum allowable violation probability.
 *
 * Fundamental distinctions (L1-L2):
 *   - Individual: one constraint per inequality
 *   - Joint: all constraints simultaneously satisfied with prob 1-ε
 *
 * Key references:
 *   - Calafiore & Campi (2006): "The scenario approach"
 *   - Prékopa (1995): "Stochastic Programming", Ch. 5
 *   - Nemirovski & Shapiro (2006): "Convex Approximations of Chance Constraints"
 */

#ifndef CHANCE_CONSTRAINTS_H
#define CHANCE_CONSTRAINTS_H

#include <stddef.h>

/* ─── L1: Constraint Type Definitions ───────────────────────────────── */

/** Constraint type enumeration */
typedef enum {
    CC_BOX = 0,           /**< Box: l ≤ x ≤ u */
    CC_LINEAR = 1,        /**< Linear: a'x + b'u ≤ c */
    CC_QUADRATIC = 2,     /**< Quadratic: x'Px ≤ r (ellipsoidal) */
    CC_POLYHEDRAL = 3,    /**< Polyhedral: Fx + Gu ≤ h */
    CC_SECOND_ORDER = 4   /**< Second-order cone: ||Ax + b||₂ ≤ c'x + d */
} constraint_type_t;

/** Probabilistic specification (L1) */
typedef enum {
    CHANCE_INDIVIDUAL = 0,    /**< Individual: P(g_i ≤ 0) ≥ 1-ε_i */
    CHANCE_JOINT = 1,         /**< Joint: P(∧ g_i ≤ 0) ≥ 1-ε */
    CHANCE_BONFERRONI = 2     /**< Bonferroni approx: ε_i = ε/N for joint */
} chance_type_t;

/** A single linear chance constraint: P(a'x + b'u ≤ c) ≥ 1-ε */
typedef struct {
    double *a;             /**< State coefficients (nx) */
    double *b;             /**< Input coefficients (nu) */
    double c;              /**< RHS constant */
    double epsilon;        /**< Violation probability tolerance ε */
    chance_type_t ctype;   /**< Individual or part-of-joint */
} linear_chance_constraint_t;

/** Polyhedral chance constraint: P(F x + G u ≤ h) ≥ 1-ε */
typedef struct {
    double *F;             /**< State constraint matrix (m × nx), row-major */
    double *G;             /**< Input constraint matrix (m × nu) */
    double *h;             /**< RHS vector (m) */
    double *epsilon_vec;   /**< Per-row ε_i (length m), or single ε if joint */
    size_t m;              /**< Number of linear constraints */
    size_t nx;             /**< State dimension */
    size_t nu;             /**< Input dimension */
    chance_type_t ctype;   /**< Joint or individual */
    double joint_epsilon;  /**< Joint violation probability */
} polyhedral_chance_constraint_t;

/** Ellipsoidal chance constraint: P(x'Q x ≤ r) ≥ 1-ε
 *
 *  Reformulated using the fact that if x ~ N(μ,Σ), then
 *  (x-μ)'Σ⁻¹(x-μ) ~ χ²(n). Can be tightened via:
 *    μ'Qμ + 2·√(μ'QΣQμ)·Φ⁻¹(1-ε) + ... (nonlinear)
 *
 *  For simplicity, use outer bound:
 *    ‖Q^(1/2) μ‖² + 2σ·Φ⁻¹(1-ε) ≤ r
 */
typedef struct {
    double *Q;             /**< Quadratic form matrix (nx × nx, row-major) */
    double r;              /**< RHS radius */
    double epsilon;        /**< Violation probability */
} ellipsoidal_chance_constraint_t;

/* ─── L1: Constraint Set ─────────────────────────────────────────────── */

/** Complete set of stochastic constraints for a horizon-N problem */
typedef struct {
    linear_chance_constraint_t *lin_constraints;    /**< Array of linear */
    size_t n_lin;
    polyhedral_chance_constraint_t *poly_constraints;
    size_t n_poly;
    ellipsoidal_chance_constraint_t *ellip_constraints;
    size_t n_ellip;

    /* Input hard constraints (deterministic) */
    double *u_min;         /**< Input lower bound (nu) */
    double *u_max;         /**< Input upper bound (nu) */

    /* State chance constraints (per step) */
    double *x_min;         /**< State lower bound (nx) */
    double *x_max;         /**< State upper bound (nx) */
    double eps_state;      /**< Violation probability for state bounds */
    chance_type_t state_ctype; /**< Individual or joint for state bounds */

    size_t nx, nu;         /**< Dimensions */
    size_t horizon;        /**< Prediction horizon (for per-step constraints) */
} chance_constraint_set_t;

/* ─── L5: Reformulation (Stochastic → Deterministic) ───────────────── */

/**
 * Reformulate a linear chance constraint into a tightened
 * deterministic constraint for the Gaussian case.
 *
 * Original:  P(a'x ≤ c) ≥ 1-ε
 * Reformulation: a'μ ≤ c - a'Σa · Φ⁻¹(1-ε)
 *
 * This is the analytic deterministic equivalent (L4 theorem):
 * under Gaussian x ~ N(μ,Σ), the chance constraint is exactly
 * equivalent to the tightened linear constraint above.
 *
 * Reference: Prékopa (1995), Theorem 5.1
 *
 * @param a          Constraint vector (nx)
 * @param mu         State mean (nx)
 * @param Sigma      State covariance (nx × nx, row-major)
 * @param c_orig     Original RHS
 * @param epsilon    Violation probability
 * @param c_tight    Output: tightened RHS (>0 means feasible)
 * @param nx         State dimension
 * @return 1 if tightened constraint is feasible, 0 if infeasible
 */
int cc_reformulate_gaussian_linear(
    const double *a, const double *mu, const double *Sigma,
    double c_orig, double epsilon,
    double *c_tight, size_t nx);

/**
 * Reformulate using Chebyshev/Cantelli bound (distribution-free).
 *
 * Chebyshev:  P(|X-μ| ≥ kσ) ≤ 1/k²  →  k = 1/√ε
 * Cantelli:   P(X-μ ≥ kσ) ≤ 1/(1+k²)  →  k = √((1-ε)/ε)  [one-sided]
 *
 * These provide conservative (distribution-agnostic) tightening.
 * Complexity: O(nx²) for variance computation.
 *
 * @param a          Constraint vector
 * @param mu         Mean
 * @param Sigma      Covariance
 * @param c_orig     Original RHS
 * @param epsilon    Violation probability
 * @param c_tight    Output tightened RHS
 * @param nx         Dimension
 * @param use_cantelli  1 for Cantelli (one-sided), 0 for Chebyshev
 * @return 1 if feasible
 */
int cc_reformulate_chebyshev_linear(
    const double *a, const double *mu, const double *Sigma,
    double c_orig, double epsilon,
    double *c_tight, size_t nx, int use_cantelli);

/**
 * Scenario-based constraint verification (Calafiore-Campi, 2006).
 *
 * Given N_s i.i.d. samples of the uncertainty, verify that
 * the candidate solution satisfies the constraint for at least
 * N_s - ⌊ε(N_s)⌋ samples. The sample complexity bound for
 * d decision variables and confidence β is:
 *
 *   N_s ≥ (2/ε)·(d + ln(1/β) + √(2d·ln(1/β)))
 *
 * This function checks the sample-deletion threshold.
 *
 * @param n_violations  Number of violated samples
 * @param n_samples     Total samples N_s
 * @param d             Decision dimension
 * @param epsilon       Desired violation probability
 * @param beta          Confidence level (e.g., 0.01)
 * @return 1 if scenario solution is certified, 0 otherwise
 */
int cc_scenario_feasibility_threshold(
    size_t n_violations, size_t n_samples,
    size_t d, double epsilon, double beta);

/**
 * Compute Bonferroni-corrected per-constraint violation probability.
 *
 * For joint chance constraint with m constraints and joint violation ε:
 *   ε_i = ε / m  (Bonferroni inequality)
 *
 * This guarantees: P(∨_i {g_i violated}) ≤ Σ_i ε_i ≤ ε.
 *
 * @param joint_epsilon  Joint violation tolerance
 * @param m              Number of constraints
 * @param eps_per_con    Output: per-constraint ε_i (length m)
 * @return 0 on success
 */
int cc_bonferroni_split(double joint_epsilon, size_t m, double *eps_per_con);

/**
 * Compute the tightened constraint matrix for the full horizon.
 *
 * For each step k, computes the covariance Σ_k via propagation,
 * then applies the appropriate tightening method to all constraints.
 *
 * @param cs         Constraint set
 * @param A          State matrix
 * @param Sigma_w    Noise covariance
 * @param strategy   Tightening strategy
 * @param F_tight    Output: tightened constraint matrix (total_con × total_var)
 * @param h_tight    Output: tightened RHS
 * @param nx, nu, N  Dimensions
 * @return 0 on success
 */
int cc_compute_horizon_tightening(
    const chance_constraint_set_t *cs,
    const double *A, const double *Sigma_w,
    int strategy,
    double *F_tight, double *h_tight,
    size_t nx, size_t nu, size_t N);

/**
 * Verify a posteriori that the computed solution satisfies
 * all chance constraints at the given confidence level.
 *
 * Uses a statistical test with N_test samples:
 * constraint holds if ≤ ⌊ε·N_test⌋ violations observed.
 *
 * @param sol_decision    Candidate decision vector
 * @param N_test          Number of test samples
 * @param epsilon         Violation tolerance
 * @param check_fn        User-provided constraint evaluation
 * @param check_data      User data passed to check_fn
 * @return 1 if verified, 0 if failed
 */
typedef int (*constraint_check_fn)(const double *decision,
                                   const double *sample,
                                   void *user_data);
int cc_aposteriori_verify(
    const double *sol_decision,
    size_t N_test, double epsilon,
    constraint_check_fn check_fn, void *check_data);

/**
 * Initialize a constraint set for a given horizon.
 */
int chance_constraint_set_init(chance_constraint_set_t *cs,
                                size_t nx, size_t nu, size_t horizon);

/**
 * Free all memory in a constraint set.
 */
void chance_constraint_set_free(chance_constraint_set_t *cs);

#endif /* CHANCE_CONSTRAINTS_H */
