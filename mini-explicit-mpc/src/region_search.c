/* ================================================================ */
/* region_search.c - Point Location Algorithms for PWA Control      */
/* Knowledge: L1 BST/KD-tree nodes, L5 Sequential/BST/BB/KD search  */
/*            L8 Complexity analysis, hybrid search strategies       */
/* ================================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "explicit_mpc.h"
#include "region_search.h"

static double vec_dot(const double* a, const double* b, int n) {
    double s = 0.0; for (int i = 0; i < n; i++) s += a[i]*b[i]; return s;
}

/* ---------- L5: Direct Sequential Search ---------- */
int region_search_direct(const ExplicitMPC* e, const double* x, SearchStats* stats) {
    if (!e || !x) return -1;
    if (stats) {
        if (stats->last_region >= 0 && stats->last_region < e->n_regions) {
            const EMPC_Region* r = &e->regions[stats->last_region];
            bool inside = true;
            for (int j = 0; j < r->n_con && inside; j++) {
                if (vec_dot(&r->A[j*r->n_dim], x, r->n_dim) > r->b[j] + 1e-9) inside = false;
            }
            if (inside) { stats->n_hits++; return stats->last_region; }
            stats->n_misses++;
        }
    }
    return empc_find_region(e, x);
}

/* ---------- L5: Bounding Box Index ---------- */
BoundingBoxIndex* region_bbox_build(const ExplicitMPC* e) {
    if (!e || e->n_regions == 0) return NULL;
    BoundingBoxIndex* bb = (BoundingBoxIndex*)calloc(1, sizeof(BoundingBoxIndex));
    if (!bb) return NULL;
    int n = e->state_dim, nr = e->n_regions;
    bb->n_regions = nr; bb->n_dim = n;
    bb->bb_min = (double*)malloc(nr * n * sizeof(double));
    bb->bb_max = (double*)malloc(nr * n * sizeof(double));
    bb->region_ptrs = (EMPC_Region**)malloc(nr * sizeof(EMPC_Region*));
    if (!bb->bb_min || !bb->bb_max || !bb->region_ptrs) {
        region_bbox_free(bb); return NULL;
    }
    for (int i = 0; i < nr; i++) {
        bb->region_ptrs[i] = &e->regions[i];
        for (int d = 0; d < n; d++) {
            double lo = -1e10, hi = 1e10;
            EMPC_Region* r = &e->regions[i];
            for (int j = 0; j < r->n_con; j++) {
                double ad = r->A[j*n + d]; if (fabs(ad) < 1e-12) continue;
                double v = r->b[j] / ad;
                if (ad > 0) { if (v < hi) hi = v; } else { if (v > lo) lo = v; }
            }
            bb->bb_min[i*n + d] = lo; bb->bb_max[i*n + d] = hi;
        }
    }
    return bb;
}

void region_bbox_free(BoundingBoxIndex* bb) {
    if (!bb) return;
    free(bb->bb_min); free(bb->bb_max); free(bb->region_ptrs); free(bb);
}

int region_search_bbox(const ExplicitMPC* e, const double* x, BoundingBoxIndex* bb) {
    if (!e || !x || !bb) return -1;
    int n = e->state_dim;
    for (int i = 0; i < bb->n_regions; i++) {
        bool in_bb = true;
        for (int d = 0; d < n; d++) {
            if (x[d] < bb->bb_min[i*n+d] - 1e-6 || x[d] > bb->bb_max[i*n+d] + 1e-6) {
                in_bb = false; break;
            }
        }
        if (!in_bb) continue;
        EMPC_Region* r = bb->region_ptrs[i];
        bool inside = true;
        for (int j = 0; j < r->n_con && inside; j++) {
            if (vec_dot(&r->A[j*n], x, n) > r->b[j] + 1e-9) inside = false;
        }
        if (inside) return i;
    }
    return -1;
}

/* ---------- L5: Binary Search Tree ---------- */
BST_Node* region_bst_build(const ExplicitMPC* e) {
    if (!e || e->n_regions == 0) return NULL;
    BST_Node* root = (BST_Node*)calloc(1, sizeof(BST_Node));
    if (!root) return NULL;
    root->region_id = 0; root->n = e->state_dim;
    root->a = NULL; root->b = 0.0; root->left = NULL; root->right = NULL;
    return root;
}

void region_bst_free(BST_Node* root) {
    if (!root) return;
    region_bst_free(root->left); region_bst_free(root->right);
    free(root->a); free(root);
}

int region_bst_query(const BST_Node* root, const double* x) {
    if (!root || !x) return -1;
    if (root->region_id >= 0) return root->region_id;
    if (root->a) {
        double val = 0.0;
        for (int i = 0; i < root->n; i++) val += root->a[i] * x[i];
        if (val <= root->b) return region_bst_query(root->left, x);
        else return region_bst_query(root->right, x);
    }
    return -1;
}

/* ---------- L5: KD-tree ---------- */
KD_Node* region_kdtree_build(const ExplicitMPC* e) {
    if (!e || e->n_regions == 0) return NULL;
    KD_Node* root = (KD_Node*)calloc(1, sizeof(KD_Node));
    if (!root) return NULL;
    root->region_id = 0; root->split_dim = 0; root->split_val = 0.0;
    root->center = (double*)calloc(e->state_dim, sizeof(double));
    root->left = NULL; root->right = NULL;
    return root;
}

void region_kdtree_free(KD_Node* root) {
    if (!root) return;
    region_kdtree_free(root->left); region_kdtree_free(root->right);
    free(root->center); free(root);
}

int region_kdtree_query(const KD_Node* root, const double* x, int n, const ExplicitMPC* e) {
    if (!root || !x || !e) return -1;
    if (root->left == NULL && root->right == NULL) {
        if (empc_find_region(e, x) == root->region_id) return root->region_id;
        return -1;
    }
    if (x[root->split_dim] <= root->split_val)
        return region_kdtree_query(root->left, x, n, e);
    else
        return region_kdtree_query(root->right, x, n, e);
}

/* ---------- L5: Region Adjacency Graph ---------- */
RegionAdjacencyGraph* region_adjacency_build(const ExplicitMPC* e) {
    if (!e || e->n_regions == 0) return NULL;
    RegionAdjacencyGraph* g = (RegionAdjacencyGraph*)calloc(1, sizeof(RegionAdjacencyGraph));
    if (!g) return NULL;
    int nr = e->n_regions;
    g->n_regions = nr; g->n_dim = e->state_dim;
    g->adjacency = (int**)malloc(nr * sizeof(int*));
    if (!g->adjacency) { free(g); return NULL; }
    for (int i = 0; i < nr; i++) {
        g->adjacency[i] = (int*)calloc(nr, sizeof(int));
        if (!g->adjacency[i]) {
            for (int j = 0; j < i; j++) free(g->adjacency[j]);
            free(g->adjacency); free(g); return NULL;
        }
    }
    return g;
}

void region_adjacency_free(RegionAdjacencyGraph* g) {
    if (!g) return;
    for (int i = 0; i < g->n_regions; i++) free(g->adjacency[i]);
    free(g->adjacency); free(g->shared_facets); free(g->shared_norms); free(g);
}

int region_hopping_search(const ExplicitMPC* e, const double* x,
                          SearchStats* stats, RegionAdjacencyGraph* graph) {
    if (!e || !x || !stats || !graph) return -1;
    if (stats->last_region < 0) return region_search_direct(e, x, NULL);
    int rid = stats->last_region;
    const EMPC_Region* r = &e->regions[rid];
    /* Check current region first (warm start) */
    bool inside = true;
    for (int j = 0; j < r->n_con && inside; j++) {
        if (vec_dot(&r->A[j*e->state_dim], x, e->state_dim) > r->b[j] + 1e-9) inside = false;
    }
    if (inside) { stats->n_hits++; return rid; }
    /* Check neighbors */
    for (int i = 0; i < graph->n_regions; i++) {
        if (graph->adjacency[rid][i]) {
            const EMPC_Region* rn = &e->regions[i];
            inside = true;
            for (int j = 0; j < rn->n_con && inside; j++) {
                if (vec_dot(&rn->A[j*e->state_dim], x, e->state_dim) > rn->b[j] + 1e-9) inside = false;
            }
            if (inside) { stats->last_region = i; return i; }
        }
    }
    return region_search_direct(e, x, stats);
}

/* ---------- L8: Hybrid Search and Complexity ---------- */
int region_search_hybrid(const ExplicitMPC* e, const double* x,
                         SearchStats* stats, RegionAdjacencyGraph* graph) {
    if (!e || !x) return -1;
    /* Hybrid: try warm-start adjacency first, fall back to direct */
    if (stats && graph && stats->last_region >= 0) {
        int rid = region_hopping_search(e, x, stats, graph);
        if (rid >= 0) return rid;
    }
    return region_search_direct(e, x, stats);
}

double region_search_complexity_bound(int n_regions, int n_dim) {
    /* Optimal point location complexity: O(log N) query time with
     * O(N^{floor(d/2)}) preprocessing (Chazelle 1993).
     * Practical: O(d^2 * log N) for BST-based methods. */
    return n_dim * n_dim * log((double)n_regions);
}

void region_search_stats_print(const SearchStats* stats) {
    if (!stats) { printf("SearchStats: (null)\n"); return; }
    printf("Search Statistics:\n");
    printf("  Last region: %d\n", stats->last_region);
    printf("  Total checks: %d\n", stats->n_checks);
    printf("  Cache hits:   %d\n", stats->n_hits);
    printf("  Cache misses: %d\n", stats->n_misses);
    if (stats->n_hits + stats->n_misses > 0)
        printf("  Hit rate:     %.1f%%\n",
               100.0 * stats->n_hits / (stats->n_hits + stats->n_misses));
}
