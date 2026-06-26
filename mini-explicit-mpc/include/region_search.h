#ifndef REGION_SEARCH_H
#define REGION_SEARCH_H

#include <stdbool.h>
#include <stddef.h>
#include "explicit_mpc.h"

/* ============================================================================
 * Point Location for Piecewise Affine Control Laws
 *
 * The online computation in explicit MPC reduces to answering:
 * "Which critical region contains the current state x?"
 *
 * This is the point location problem in an arrangement of polyhedra.
 * The subproblem complexity is O(d^2 * log N) with optimal data structures
 * (e.g., binary space partition trees), where d = state dimension and
 * N = number of regions.
 *
 * References:
 *   - Tøndel, Johansen, Bemporad (2003): "Evaluation of piecewise affine
 *     control via binary search tree", Automatica 39(5): 945-950
 *   - Jones, Grieder, Rakovic (2006): "A logarithmic-time solution to
 *     the point location problem for parametric model predictive control"
 *   - Christophersen et al. (2007): "Efficient evaluation of piecewise
 *     control laws defined over a large number of polyhedral regions"
 * ============================================================================ */

/* ---------------------------------------------------------------------------
 * L1: Core Definitions
 * ------------------------------------------------------------------------- */

/** Binary search tree node for region-based point location.
 *  Each internal node stores a hyperplane a'*x = b.
 *  Left child: a'*x ≤ b, Right child: a'*x > b.
 *  Leaf node: region_id (≥0). */
typedef struct BST_Node {
    double* a;              /* Hyperplane normal, size n */
    double b;               /* Hyperplane RHS */
    int n;                  /* Dimension */
    struct BST_Node* left;  /* Left subtree: a'*x ≤ b */
    struct BST_Node* right; /* Right subtree: a'*x > b */
    int region_id;          /* -1 for internal node, ≥0 for leaf */
} BST_Node;

/** Bounding-box-accelerated search structure.
 *  Pre-filters regions by axis-aligned bounding box intersection. */
typedef struct {
    double* bb_min;         /* Region bounding box minima, size (N*n) */
    double* bb_max;         /* Region bounding box maxima, size (N*n) */
    int n_regions;          /* Number of regions */
    int n_dim;              /* State dimension */
    EMPC_Region** region_ptrs; /* Pointers to EMPC regions */
} BoundingBoxIndex;

/** KD-tree node for region center-based nearest-neighbor search */
typedef struct KD_Node {
    double* center;         /* Region center (Chebyshev center or centroid) */
    int region_id;          /* Associated region ID */
    int split_dim;          /* Dimension used for split */
    double split_val;       /* Split value */
    struct KD_Node* left;   /* Left subtree */
    struct KD_Node* right;  /* Right subtree */
} KD_Node;

/** Region adjacency graph for region-hopping search */
typedef struct {
    int n_regions;          /* Number of regions */
    int n_dim;              /* State dimension */
    int** adjacency;        /* Adjacency matrix, size n_regions*n_regions */
    double** shared_facets; /* Shared facet data */
    int* shared_norms;      /* Number of shared facets per pair */
} RegionAdjacencyGraph;

/** Direct/sequential search state */
typedef struct {
    int last_region;        /* Previously active region (warm start) */
    int n_checks;           /* Total regions checked (performance metric) */
    int n_misses;           /* Cache misses */
    int n_hits;             /* Cache hits */
} SearchStats;

/* ---------------------------------------------------------------------------
 * L5: Algorithms — Point Location Methods
 * ------------------------------------------------------------------------- */

/** Direct sequential search: iterate through all regions and check containment.
 *  Complexity: O(N*m*n) where N=regions, m=avg constraints, n=dimension.
 *  Simple but reliable for small N. Uses warm start if stats != NULL. */
int region_search_direct(const ExplicitMPC* empc, const double* x,
                         SearchStats* stats);

/** Bounding-box accelerated search: first check BB intersection,
 *  then do full containment check only on promising candidates.
 *  Complexity: O(N*n + K*m*n) where K << N is candidates passing BB filter. */
int region_search_bbox(const ExplicitMPC* empc, const double* x,
                       BoundingBoxIndex* bb_idx);

/** Build a bounding box index from EMPC regions */
BoundingBoxIndex* region_bbox_build(const ExplicitMPC* empc);
void region_bbox_free(BoundingBoxIndex* idx);

/** Binary search tree point location.
 *  Build a BST from regions, then query in O(log N * n) time.
 *  Uses hyperplane partitioning strategies (see Tøndel et al., 2003).
 *  Returns region_id or -1 if not found. */
BST_Node* region_bst_build(const ExplicitMPC* empc);
void region_bst_free(BST_Node* root);
int region_bst_query(const BST_Node* root, const double* x);

/** KD-tree accelerated search: find nearest region center, then verify.
 *  Useful when regions are approximately convex and well-separated. */
KD_Node* region_kdtree_build(const ExplicitMPC* empc);
void region_kdtree_free(KD_Node* root);
int region_kdtree_query(const KD_Node* root, const double* x, int n,
                        const ExplicitMPC* empc);

/** Region-hopping / adjacency-based search:
 *  From the previous active region, check neighbors first before
 *  falling back to global search. Exploits temporal locality in MPC. */
RegionAdjacencyGraph* region_adjacency_build(const ExplicitMPC* empc);
void region_adjacency_free(RegionAdjacencyGraph* g);
int region_hopping_search(const ExplicitMPC* empc, const double* x,
                          SearchStats* stats, RegionAdjacencyGraph* graph);

/** Combined/hybrid search using warm-start + adjacency + fallback to direct */
int region_search_hybrid(const ExplicitMPC* empc, const double* x,
                         SearchStats* stats, RegionAdjacencyGraph* graph);

/* ---------------------------------------------------------------------------
 * L8: Advanced Topics — Search Performance
 * ------------------------------------------------------------------------- */

/** Compute theoretical lower bound on search complexity.
 *  For N regions in dimension d, optimal point location is Ω(log N)
 *  with O(N^{floor(d/2)}) preprocessing (Chazelle, 1993). */
double region_search_complexity_bound(int n_regions, int n_dim);

/** Evaluate search statistics (hit rate, average checks, etc.) */
void region_search_stats_print(const SearchStats* stats);

/** Benchmark all search methods on a set of query points */
void region_search_benchmark(const ExplicitMPC* empc, const double* queries,
                             int n_queries);

#endif /* REGION_SEARCH_H */
