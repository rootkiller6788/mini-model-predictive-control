/**
 * @file cost_function.h
 * @brief Stochastic cost function definitions and evaluation
 *
 * Defines cost structures used in stochastic MPC:
 *   J = V_μ(E[x], E[J_stage]) + V_risk(risk_measure(J_stage))
 *
 * where V_μ weights expected performance and V_risk penalizes
 * dispersion (variance, CVaR, etc.)
 *
 * Key concepts (L2):
 *   - Certainty equivalence: use expected values, ignore dispersion
 *   - Risk-neutral: minimize expectation
 *   - Risk-averse: minimize expectation + λ·risk_measure
 *
 * References:
 *   - Shapiro, Dentcheva, Ruszczyński (2014): "Stochastic Programming"
 *   - Rockafellar & Uryasev (2000): "Optimization of CVaR"
 *   - Bertsimas & Brown (2009): "Constructing uncertainty sets for robust optimization"
 */

#ifndef COST_FUNCTION_H
#define COST_FUNCTION_H

#include <stddef.h>

/* ─── L1: Stage Cost Definition ─────────────────────────────────────── */

/** Quadratic stage cost: ℓ(x, u) = x'Qx + u'Ru + 2x'Nu */
typedef struct {
    double *Q;             /**< State penalty (nx × nx, symmetric PSD) */
    double *R;             /**< Input penalty (nu × nu, symmetric PD) */
    double *N;             /**< Cross-term (nx × nu), often zero */
    double *x_ref;         /**< Reference/target state (nx), NULL = origin */
    double *u_ref;         /**< Reference/target input (nu), NULL = origin */
    double offset;         /**< Constant cost offset */
    size_t nx, nu;         /**< Dimensions */
    int tracking;          /**< 1 if tracking (nonzero ref), 0 if regulation */
} quadratic_stage_cost_t;

/** Linear stage cost: ℓ(x, u) = q'x + r'u (e.g., economic MPC) */
typedef struct {
    double *q;             /**< State linear cost (nx) */
    double *r;             /**< Input linear cost (nu) */
    size_t nx, nu;
} linear_stage_cost_t;

/** General stage cost: ℓ_k(x, u, w) with callback evaluation */
typedef double (*general_stage_cost_fn)(size_t k,
    const double *x, const double *u,
    const double *w, void *user_data);

/* ─── L1: Multi-stage Stochastic Cost ────────────────────────────────── */

/** Terminal cost: V_f(x) = x'Px + p'x
 *
 *  P is typically the solution to the Discrete Algebraic Riccati
 *  Equation (DARE), ensuring closed-loop stability (L4).
 *  Reference: Mayne et al. (2000), Automatica.
 */
typedef struct {
    double *P;             /**< Terminal penalty (nx × nx) */
    double *p;             /**< Terminal linear term (nx) */
    size_t nx;
    int dare_computed;     /**< 1 if P was auto-generated from DARE */
} terminal_cost_t;

/** Risk-aware multi-stage cost (L1-L2) */
typedef struct {
    /* Expected value component: E[ Σ_{k=0}^{N-1} ℓ_k(x_k, u_k) + V_f(x_N) ] */
    quadratic_stage_cost_t *quad_stage;    /**< Quadratic stage cost (NULL if linear) */
    linear_stage_cost_t *lin_stage;        /**< Linear stage cost (NULL if quadratic) */
    terminal_cost_t terminal;              /**< Terminal cost */

    /* Risk penalty component */
    double risk_weight;                    /**< λ: risk aversion coefficient */
    double *risk_threshold;               /**< Threshold for CVaR/semi-variance */

    /* Reference trajectory (for tracking) */
    double *x_traj;        /**< Reference state trajectory [horizon * nx] */
    double *u_traj;        /**< Reference input trajectory [horizon * nu] */

    /* Horizon */
    size_t horizon;
    size_t nx, nu;

    /* Discount factor γ ∈ (0,1] applied per stage */
    double discount;
} stochastic_cost_t;

/* ─── L2: Expected Value Computation ─────────────────────────────────── */

/**
 * Compute the expected quadratic stage cost:
 *
 * E[ x'Qx ] = μ'Qμ + tr(Q Σ)
 *
 * This follows from the identity E[x'Qx] = E[x]'Q E[x] + tr(Q·Var(x)).
 * The trace term tr(Q Σ) is the "cost of uncertainty" — additional
 * cost incurred due to variance even under optimal control.
 *
 * Complexity: O(n²) for trace computation.
 *
 * @param mu     State mean
 * @param Sigma  State covariance (nx × nx)
 * @param Q      Cost matrix
 * @param nx     State dimension
 * @return Expected quadratic cost
 */
double cost_expected_quadratic(const double *mu, const double *Sigma,
                               const double *Q, size_t nx);

/**
 * Compute the stage cost expectation for tracking formulation:
 *
 * E[(x - x_ref)'Q(x - x_ref)] = (μ - x_ref)'Q(μ - x_ref) + tr(Q Σ)
 */
double cost_expected_tracking(const double *mu, const double *Sigma,
                              const double *x_ref, const double *Q,
                              size_t nx);

/**
 * Compute the expected total cost over the prediction horizon
 * given a state mean and covariance trajectory.
 *
 * J_exp = Σ_{k=0}^{N-1} γᵏ·(μ_k'Qμ_k + tr(QΣ_k) + u_k'Ru_k)
 *       + γᴺ·(μ_N'Pμ_N + tr(PΣ_N))
 *
 * @param cost       Cost definition
 * @param mu_traj    State mean trajectory [(N+1)*nx]
 * @param Sigma_traj State covariance trajectory [(N+1)*nx*nx]
 * @param u_seq      Input sequence [N*nu]
 * @return Expected total cost
 */
double cost_expected_total(const stochastic_cost_t *cost,
                           const double *mu_traj,
                           const double *Sigma_traj,
                           const double *u_seq);

/**
 * Compute certainty-equivalent cost (ignore covariance):
 * J_ce = Σ γᵏ·μ_k'Qμ_k + u_k'Ru_k  [no trace term]
 *
 * This underestimates true cost. The gap J_exp - J_ce
 * measures the "price of uncertainty" (L4 concept).
 *
 * @return Certainty-equivalent cost
 */
double cost_certainty_equivalent(const stochastic_cost_t *cost,
                                 const double *mu_traj,
                                 const double *u_seq);

/**
 * Compute the price of uncertainty:
 *   PoU = J_exp - J_ce = Σ γᵏ·tr(Q Σ_k)
 *
 * This is a fundamental metric in stochastic control that quantifies
 * the performance degradation due to stochastic uncertainty.
 *
 * Reference: Åström (1970), §7.3.
 *
 * @param cost       Cost definition
 * @param Sigma_traj Covariance trajectory
 * @return Price of uncertainty (non-negative for PSD Q)
 */
double cost_price_of_uncertainty(const stochastic_cost_t *cost,
                                 const double *Sigma_traj);

/**
 * Initialize quadratic stage cost to zero (regulate-to-origin).
 */
void quadratic_stage_cost_init(quadratic_stage_cost_t *qsc,
                               size_t nx, size_t nu);

/**
 * Initialize stochastic cost.
 */
void stochastic_cost_init(stochastic_cost_t *cost,
                          size_t nx, size_t nu, size_t horizon);

/**
 * Free all memory in a stochastic cost.
 */
void stochastic_cost_free(stochastic_cost_t *cost);

/**
 * Free a quadratic stage cost.
 */
void quadratic_stage_cost_free(quadratic_stage_cost_t *qsc);

/**
 * Free a terminal cost.
 */
void terminal_cost_free(terminal_cost_t *tc);

#endif /* COST_FUNCTION_H */
