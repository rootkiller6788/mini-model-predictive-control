/**
 * @file scenario_tree.h
 * @brief Scenario tree generation, representation, and reduction
 *
 * A scenario tree represents the evolution of uncertainty over
 * the prediction horizon as a tree-structured collection of
 * realizations. Used in multi-stage stochastic MPC.
 *
 * Node types:
 *   - Root (k=0): known current state
 *   - Decision nodes: where control decisions are made
 *   - Leaf nodes (k=N): terminal states, no children
 *
 * References:
 *   - Dupačová, Gröwe-Kuska, Römisch (2003): "Scenario reduction"
 *   - Pflug & Pichler (2014): "Multistage Stochastic Optimization", Ch. 3
 *   - Heitsch & Römisch (2003): "Scenario tree generation"
 *
 * Course: Oxford B4 Predictive Ctrl — Scenario-based methods
 */

#ifndef SCENARIO_TREE_H
#define SCENARIO_TREE_H

#include <stddef.h>
#include <stdint.h>

/* ─── L1: Tree Node Definition ──────────────────────────────────────── */

/** Scenario tree node (L1, L3) */
typedef struct scenario_node_t {
    size_t id;                   /**< Unique node identifier */
    size_t stage;                /**< Time stage k ∈ {0,...,N} */
    double *value;               /**< Uncertainty realization w_k (length nw) */
    double *state_cumulative;    /**< Cumulative state under this path */
    double probability;          /**< Conditional probability of this node */
    double path_probability;     /**< Probability of path from root to this node */
    struct scenario_node_t *parent;       /**< Parent node (NULL for root) */
    struct scenario_node_t **children;    /**< Child nodes array */
    size_t n_children;           /**< Number of child nodes */
    size_t n_children_alloc;     /**< Allocated capacity for children */
    /* For scenario reduction */
    double kd_distance;          /**< Kantorovich distance contribution */
    int marked_for_removal;      /**< Flag for reduction algorithm */
} scenario_node_t;

/** Complete scenario tree (L3: graph structure) */
typedef struct {
    scenario_node_t *root;             /**< Root node (k=0) */
    scenario_node_t **all_nodes;       /**< Flat node array for traversal */
    size_t n_nodes;                    /**< Total number of nodes */
    size_t *stage_sizes;               /**< Number of nodes per stage [N+1] */
    size_t *stage_offsets;             /**< Cumulative offsets into all_nodes */
    size_t n_stages;                   /**< Number of stages = N + 1 */
    size_t nw;                         /**< Uncertainty dimension */
    /* Branching structure */
    size_t *branching_factors;        /**< Branching factor per stage [N] */
    double total_probability;          /**< Should be ~1.0 */
} scenario_tree_t;

/** Scenario path: one full path from root to a leaf */
typedef struct {
    scenario_node_t **nodes;   /**< Nodes along the path [N+1] */
    double probability;        /**< Path probability */
    size_t length;             /**< Number of stages */
} scenario_path_t;

/* ─── L2: Tree Building Strategies ──────────────────────────────────── */

/** Scenario generation method */
typedef enum {
    SCENARIO_GEN_MONTE_CARLO = 0,    /**< Random sampling */
    SCENARIO_GEN_LATIN_HYPERCUBE = 1,/**< Stratified sampling (LHS) */
    SCENARIO_GEN_QUASI_MC = 2,       /**< Sobol/Halton low-discrepancy */
    SCENARIO_GEN_MOMENT_MATCH = 3,   /**< Match moments to distribution */
    SCENARIO_GEN_GAUSS_HERMITE = 4,  /**< Gaussian quadrature on tree */
    SCENARIO_GEN_CLUSTERING = 5      /**< k-means clustering of samples */
} scenario_gen_method_t;

/** Scenario reduction method */
typedef enum {
    SCENARIO_REDUCE_FAST_FORWARD = 0,    /**< Fast forward selection */
    SCENARIO_REDUCE_BACKWARD = 1,         /**< Backward reduction */
    SCENARIO_REDUCE_KMEANS = 2,           /**< k-means centroid extraction */
    SCENARIO_REDUCE_KANTOROVICH = 3       /**< Kantorovich distance min */
} scenario_reduce_method_t;

/* ─── L5: Tree Operations ────────────────────────────────────────────── */

/**
 * Build a full scenario tree by Monte Carlo sampling.
 *
 * At each stage k:
 *   1. Take all nodes at stage k
 *   2. For each node, sample b_k independent noise realizations
 *   3. Create child nodes with conditional probabilities 1/b_k
 *
 * Total nodes = 1 + b_0 + b_0·b_1 + ... + Π_i b_i
 *
 * @param tree         Output tree (allocated by caller, initialized)
 * @param n_stages     Number of stages = N+1
 * @param nw           Uncertainty dimension
 * @param branching    Branching factors per stage [n_stages-1]
 * @param sample_fn    Sampling function: fills sample with one realization
 * @param sample_data  Context for sample_fn
 * @return 0 on success, -1 on allocation error
 */
typedef void (*scenario_sample_fn)(double *sample, void *data, uint64_t tid);
int scenario_tree_build_monte_carlo(
    scenario_tree_t *tree, size_t n_stages, size_t nw,
    const size_t *branching,
    scenario_sample_fn sample_fn, void *sample_data);

/**
 * Build a Latin Hypercube Sampling (LHS) tree.
 *
 * LHS divides each dimension's CDF into equal-probability intervals
 * and samples exactly once per interval, reducing variance vs
 * pure Monte Carlo.
 *
 * Reference: McKay, Beckman, Conover (1979), Technometrics.
 */
int scenario_tree_build_lhs(
    scenario_tree_t *tree, size_t n_stages, size_t nw,
    const size_t *branching,
    scenario_sample_fn sample_fn, void *sample_data);

/**
 * Extract all root-to-leaf paths from the tree.
 *
 * @param tree     Scenario tree
 * @param paths    Output: array of path pointers (allocated internally)
 * @param n_paths  Output: number of paths
 * @return 0 on success
 */
int scenario_tree_extract_paths(const scenario_tree_t *tree,
                                scenario_path_t ***paths, size_t *n_paths);

/**
 * Reduce scenario tree using fast-forward selection.
 *
 * Algorithm (Heitsch & Römisch, 2003):
 *   1. Compute Kantorovich distance between all pairs
 *   2. Find closest pair, merge by deleting one and adjusting
 *      probability of the survivor
 *   3. Repeat until target cardinality reached
 *
 * Complexity: O(n_nodes²) per iteration.
 *
 * @param tree          Input/output tree
 * @param target_nodes  Desired number of nodes
 * @param method        Reduction method
 * @return 0 on success
 */
int scenario_tree_reduce(scenario_tree_t *tree, size_t target_nodes,
                         scenario_reduce_method_t method);

/**
 * Compute the value of a decision under the scenario tree
 * using nested (stochastic dynamic programming) recursion.
 *
 * V_k(x) = min_u { c_k(x,u) + E_w[ V_{k+1}(f_k(x,u,w)) ] }
 *
 * This is the fundamental Bellman recursion on the scenario tree.
 * Complexity: O(n_nodes · n_actions).
 *
 * @param tree       Scenario tree
 * @param stage_cost Cost at stage k: c(k, x, u, w)
 * @param dynamics   Transition: f(k, x, u, w) → x_next
 * @param V          Output: value function at each node
 * @param policy     Output: optimal decision at each node
 * @return 0 on success
 */
typedef double (*stage_cost_fn)(size_t k, const double *x, const double *u,
                                const double *w, void *data);
typedef void (*dynamics_fn)(size_t k, const double *x, const double *u,
                            const double *w, double *x_next, void *data);
int scenario_tree_sdp(const scenario_tree_t *tree,
                      stage_cost_fn stage_cost, dynamics_fn dynamics,
                      void *cost_data, void *dyn_data,
                      double *V, double *policy);

/**
 * Compute the Kantorovich distance between two scenario nodes
 * (used for reduction and cluster analysis).
 *
 * d_K(i,j) = |p_i - p_j| · ||ξ_i - ξ_j||
 *
 * where p is probability and ξ is the uncertainty value.
 */
double scenario_kantorovich_distance(const scenario_node_t *a,
                                     const scenario_node_t *b);

/**
 * Initialize an empty scenario tree.
 */
void scenario_tree_init(scenario_tree_t *tree);

/**
 * Free all memory in a scenario tree.
 */
void scenario_tree_free(scenario_tree_t *tree);

/**
 * Print tree statistics to stdout.
 */
void scenario_tree_print_stats(const scenario_tree_t *tree);

/**
 * Free a path array.
 */
void scenario_paths_free(scenario_path_t **paths, size_t n_paths);

#endif /* SCENARIO_TREE_H */
