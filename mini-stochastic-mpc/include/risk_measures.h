/**
 * @file risk_measures.h
 * @brief Financial and engineering risk measures for stochastic MPC
 *
 * Risk measures quantify the "tail risk" of cost distributions,
 * enabling risk-averse stochastic control.
 *
 * Hierarchy of risk measures (L1-L2):
 *   1. Expectation E[X] — risk-neutral
 *   2. Variance Var(X) = E[(X - E[X])²]
 *   3. Value-at-Risk VaR_α(X) = inf{t : P(X ≤ t) ≥ α}
 *   4. Conditional VaR CVaR_α(X) = E[X | X ≥ VaR_α(X)]
 *   5. Entropic risk ρ(X) = (1/θ)·log E[exp(θ·X)]
 *
 * Axiomatic properties (Artzner et al., 1999):
 *   - Monotonicity: X ≤ Y a.s. ⇒ ρ(X) ≤ ρ(Y)
 *   - Translation invariance: ρ(X + c) = ρ(X) + c
 *   - Positive homogeneity: ρ(λX) = λρ(X) for λ ≥ 0
 *   - Subadditivity: ρ(X + Y) ≤ ρ(X) + ρ(Y)  [coherent]
 *
 * CVaR is coherent; VaR is not (fails subadditivity).
 *
 * References:
 *   - Artzner, Delbaen, Eber, Heath (1999): "Coherent Measures of Risk"
 *   - Rockafellar & Uryasev (2000, 2002): CVaR optimization
 *   - Föllmer & Schied (2016): "Stochastic Finance", Ch. 4
 */

#ifndef RISK_MEASURES_H
#define RISK_MEASURES_H

#include <stddef.h>

/* ─── L1: Risk Measure Types ─────────────────────────────────────────── */

/** Risk measure type */
typedef enum {
    RISK_EXPECTATION = 0,       /**< E[X] */
    RISK_VARIANCE = 1,          /**< Var(X) */
    RISK_STANDARD_DEVIATION = 2,/**< √Var(X) */
    RISK_VAR = 3,               /**< Value-at-Risk at level α */
    RISK_CVAR = 4,              /**< Conditional VaR at level α */
    RISK_ENTROPIC = 5,          /**< Entropic risk measure */
    RISK_SEMIVARIANCE = 6,      /**< E[max(0, X - τ)²] */
    RISK_WORST_CASE = 7,        /**< sup X (minimax, robust) */
    RISK_MEAN_ABSOLUTE_DEV = 8  /**< E[|X - E[X]|] */
} risk_measure_type_t;

/** Risk measure configuration (L1) */
typedef struct {
    risk_measure_type_t type;
    double alpha;              /**< Confidence level for VaR/CVaR (e.g., 0.95) */
    double theta;              /**< Risk sensitivity for entropic (θ > 0) */
    double threshold;          /**< τ: threshold for semivariance */
    int coherent;              /**< 1 if measure satisfies coherence axioms */
} risk_measure_config_t;

/** Multi-risk composite: ρ_total = Σ w_i · ρ_i(X)
 *
 *  Allows combining expectation (performance) with CVaR (safety)
 *  in a single objective.
 */
typedef struct {
    risk_measure_config_t *measures;  /**< Component risk measures */
    double *weights;                  /**< Weights w_i */
    size_t n_measures;                /**< Number of components */
} composite_risk_t;

/* ─── L5: Risk Computation ───────────────────────────────────────────── */

/**
 * Compute Value-at-Risk at level α from a sorted sample set.
 *
 * VaR_α = X_{(⌈α·n⌉)}  (the α-quantile of the empirical distribution)
 *
 * Complexity: O(n log n) for sorting (done once), O(1) for lookup.
 *
 * @param samples    Sorted array of cost samples (ascending)
 * @param n          Number of samples
 * @param alpha      Confidence level (0 < α < 1)
 * @return VaR_α value
 */
double risk_compute_var(const double *samples, size_t n, double alpha);

/**
 * Compute Conditional Value-at-Risk from a sorted sample set.
 *
 * CVaR_α = mean of samples above VaR_α:
 *        = (1/(n - k + 1)) · Σ_{i=k}^{n} X_{(i)}
 *   where k = ⌈α·n⌉
 *
 * This is the empirical CVaR. For continuous distributions,
 * CVaR_α = E[X | X ≥ VaR_α].
 *
 * CVaR is coherent and convex, making it suitable for optimization.
 *
 * Complexity: O(n).
 */
double risk_compute_cvar(const double *samples, size_t n, double alpha);

/**
 * Compute entropic risk measure:
 *
 * ρ_θ(X) = (1/θ) · log( (1/n) · Σ_i exp(θ · X_i) )
 *
 * As θ → 0, ρ_θ → E[X] (risk-neutral).
 * As θ → ∞, ρ_θ → max(X_i) (worst-case).
 *
 * For numerical stability, use the log-sum-exp trick:
 *   log(Σ exp(θ·X_i)) = θ·M + log(Σ exp(θ·(X_i - M)))
 * where M = max_i X_i.
 */
double risk_compute_entropic(const double *samples, size_t n, double theta);

/**
 * Compute semivariance above threshold τ:
 *
 * SV_τ = (1/n) · Σ_i max(0, X_i - τ)²
 *
 * Semivariance only penalizes outcomes worse than τ,
 * unlike variance which symmetrically penalizes both tails.
 *
 * Used in: Markowitz portfolio theory extension.
 */
double risk_compute_semivariance(const double *samples, size_t n,
                                 double threshold);

/**
 * Compute the sample mean.
 * Complexity: O(n).
 */
double risk_compute_expectation(const double *samples, size_t n);

/**
 * Compute sample variance.
 * Complexity: O(n). Uses Welford's algorithm for numerical stability.
 */
double risk_compute_variance(const double *samples, size_t n);

/* ─── L5: CVaR-based Optimization ───────────────────────────────────── */

/**
 * CVaR minimization via the Rockafellar-Uryasev (2000) formulation.
 *
 * For a set of scenarios, minimizing CVaR_α of a loss function f(z)
 * is equivalent to:
 *
 *   min_{z, t}  t + (1/(1-α)) · (1/N) · Σ_i max(0, f_i(z) - t)
 *
 * where t is an auxiliary variable that converges to VaR_α at optimality.
 *
 * This LP-representable formulation makes CVaR amenable to
 * efficient optimization in stochastic programming.
 *
 * @param losses     Loss values f_i for each scenario (length n_scenarios)
 * @param n          Number of scenarios
 * @param alpha      Confidence level
 * @param cvar_out   Output: CVaR_α value
 * @param var_out    Output: VaR_α (optimal t)
 * @return 0 on success
 */
int risk_cvar_optimization_form(const double *losses, size_t n,
                                double alpha,
                                double *cvar_out, double *var_out);

/**
 * Compute the efficient frontier: for a range of risk aversion
 * levels λ, compute the mean-risk optimal trade-off:
 *
 *   f(λ) = min { E[cost] + λ · risk_measure(cost) }
 *
 * This traces the Pareto-optimal mean-risk curve.
 *
 * @param samples    Cost samples (length n)
 * @param n          Number of samples
 * @param risk_type  Risk measure to use
 * @param lambda     Risk aversion values (length n_lambdas)
 * @param n_lambdas  Number of λ points
 * @param frontier_out Output: (E[cost], risk_pair) for each λ
 * @return 0 on success
 */
int risk_efficient_frontier(const double *samples, size_t n,
                            risk_measure_type_t risk_type,
                            const double *lambdas, size_t n_lambdas,
                            double *frontier_out);

/**
 * Compute the stochastic dominance order between two distributions.
 *
 * First-order stochastic dominance (FSD):
 *   X ≽₁ Y iff F_X(t) ≤ F_Y(t) for all t
 *   (equivalently: P(X > t) ≥ P(Y > t) for all t)
 *
 * Returns:
 *   +1 if samples_a FSD-dominates samples_b
 *   -1 if samples_b FSD-dominates samples_a
 *    0 if neither dominates
 */
int risk_stochastic_dominance(const double *samples_a, size_t n_a,
                              const double *samples_b, size_t n_b);

/**
 * Sort an array of doubles in ascending order (for quantile computation).
 * Uses quicksort with median-of-three pivot.
 * Complexity: O(n log n) average.
 */
void risk_sort_samples(double *samples, size_t n);

/**
 * Compute summary statistics: min, max, mean, variance, skewness, kurtosis.
 *
 * @param samples    Data array
 * @param n          Number of samples
 * @param stats      Output: [min, max, mean, var, skewness, kurtosis] (length 6)
 */
void risk_summary_statistics(const double *samples, size_t n, double *stats);

#endif /* RISK_MEASURES_H */
