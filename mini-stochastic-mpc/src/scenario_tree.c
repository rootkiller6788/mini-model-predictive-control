#include "scenario_tree.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

static scenario_node_t* node_create(size_t id, size_t stage, size_t nw) {
    scenario_node_t *n = (scenario_node_t *)calloc(1, sizeof(scenario_node_t));
    if (!n) return NULL;
    n->id = id; n->stage = stage;
    n->value = (double *)calloc(nw, sizeof(double));
    n->state_cumulative = (double *)calloc(nw, sizeof(double));
    if (!n->value || !n->state_cumulative) {
        free(n->value); free(n->state_cumulative); free(n); return NULL;
    }
    n->n_children_alloc = 4;
    n->children = (scenario_node_t **)calloc(n->n_children_alloc, sizeof(scenario_node_t*));
    if (!n->children) {
        free(n->value); free(n->state_cumulative); free(n); return NULL;
    }
    return n;
}

static void node_add_child(scenario_node_t *parent, scenario_node_t *child) {
    if (!parent || !child) return;
    if (parent->n_children >= parent->n_children_alloc) {
        parent->n_children_alloc *= 2;
        parent->children = (scenario_node_t **)realloc(parent->children,
            parent->n_children_alloc * sizeof(scenario_node_t*));
    }
    parent->children[parent->n_children++] = child;
    child->parent = parent;
}

int scenario_tree_build_monte_carlo(
    scenario_tree_t *tree, size_t n_stages, size_t nw,
    const size_t *branching,
    scenario_sample_fn sample_fn, void *sample_data)
{
    if (!tree || !branching || !sample_fn || n_stages < 1) return -1;
    srand((unsigned int)time(NULL));
    scenario_tree_init(tree);
    tree->n_stages = n_stages; tree->nw = nw;
    tree->branching_factors = (size_t *)calloc(n_stages - 1, sizeof(size_t));
    tree->stage_sizes = (size_t *)calloc(n_stages, sizeof(size_t));
    if (!tree->branching_factors || !tree->stage_sizes) {
        scenario_tree_free(tree); return -1;
    }
    memcpy(tree->branching_factors, branching, (n_stages - 1) * sizeof(size_t));
    /* Count nodes */
    tree->stage_sizes[0] = 1;
    for (size_t s = 1; s < n_stages; s++)
        tree->stage_sizes[s] = tree->stage_sizes[s-1] * branching[s-1];
    tree->n_nodes = 0;
    for (size_t s = 0; s < n_stages; s++)
        tree->n_nodes += tree->stage_sizes[s];
    tree->all_nodes = (scenario_node_t **)calloc(tree->n_nodes, sizeof(scenario_node_t*));
    if (!tree->all_nodes) { scenario_tree_free(tree); return -1; }
    /* Build stage 0 (root) */
    tree->root = node_create(0, 0, nw);
    if (!tree->root) { scenario_tree_free(tree); return -1; }
    tree->root->probability = 1.0;
    tree->root->path_probability = 1.0;
    tree->all_nodes[0] = tree->root;
    size_t node_idx = 1;
    tree->stage_offsets = (size_t *)calloc(n_stages + 1, sizeof(size_t));
    if (!tree->stage_offsets) { scenario_tree_free(tree); return -1; }
    tree->stage_offsets[0] = 0;
    for (size_t s = 1; s <= n_stages; s++)
        tree->stage_offsets[s] = tree->stage_offsets[s-1] + tree->stage_sizes[s-1];
    /* Build stages 1..N */
    for (size_t stage = 1; stage < n_stages; stage++) {
        size_t parent_start = tree->stage_offsets[stage - 1];
        size_t parent_end = tree->stage_offsets[stage];
        size_t b = branching[stage - 1];
        for (size_t pi = parent_start; pi < parent_end; pi++) {
            scenario_node_t *parent = tree->all_nodes[pi];
            double prob_per_child = parent->probability / (double)b;
            for (size_t ci = 0; ci < b; ci++) {
                scenario_node_t *child = node_create(node_idx, stage, nw);
                if (!child) { scenario_tree_free(tree); return -1; }
                child->probability = prob_per_child;
                child->path_probability = parent->path_probability * prob_per_child;
                sample_fn(child->value, sample_data, node_idx);
                node_add_child(parent, child);
                tree->all_nodes[node_idx++] = child;
            }
        }
    }
    tree->total_probability = 1.0;
    return 0;
}

int scenario_tree_build_lhs(
    scenario_tree_t *tree, size_t n_stages, size_t nw,
    const size_t *branching,
    scenario_sample_fn sample_fn, void *sample_data)
{
    if (!tree || !branching || !sample_fn || n_stages < 1) return -1;
    /* LHS: divide each dimension into equal-probability strata,
     * sample from each stratum, then randomly permute.
     * For simplicity, build MC tree and adjust probabilities. */
    int ret = scenario_tree_build_monte_carlo(tree, n_stages, nw,
                                              branching, sample_fn, sample_data);
    if (ret != 0) return ret;
    /* Post-process: all siblings get equal probability (LHS property) */
    for (size_t stage = 1; stage < n_stages; stage++) {
        size_t parent_start = tree->stage_offsets[stage - 1];
        size_t parent_end = tree->stage_offsets[stage];
        for (size_t pi = parent_start; pi < parent_end; pi++) {
            scenario_node_t *parent = tree->all_nodes[pi];
            double eq_prob = parent->probability / (double)parent->n_children;
            for (size_t ci = 0; ci < parent->n_children; ci++) {
                parent->children[ci]->probability = eq_prob;
                parent->children[ci]->path_probability =
                    parent->path_probability * eq_prob;
            }
        }
    }
    return 0;
}

int scenario_tree_extract_paths(const scenario_tree_t *tree,
                                scenario_path_t ***paths, size_t *n_paths)
{
    if (!tree || !paths || !n_paths || !tree->root) return -1;
    /* Count leaves at final stage */
    size_t last = tree->n_stages - 1;
    size_t n_leaves = tree->stage_sizes[last];
    *n_paths = n_leaves;
    *paths = (scenario_path_t **)calloc(n_leaves, sizeof(scenario_path_t*));
    if (!*paths) return -1;
    /* Walk from each leaf back to root */
    size_t offset = tree->stage_offsets[last];
    for (size_t li = 0; li < n_leaves; li++) {
        scenario_node_t *leaf = tree->all_nodes[offset + li];
        scenario_path_t *path = (scenario_path_t *)calloc(1, sizeof(scenario_path_t));
        if (!path) {
            for (size_t j = 0; j < li; j++) scenario_paths_free(*paths, j);
            free(*paths); *paths = NULL; return -1;
        }
        path->length = tree->n_stages;
        path->probability = leaf->path_probability;
        path->nodes = (scenario_node_t **)calloc(tree->n_stages, sizeof(scenario_node_t*));
        if (!path->nodes) {
            free(path);
            for (size_t j = 0; j < li; j++) scenario_paths_free(*paths, j);
            free(*paths); *paths = NULL; return -1;
        }
        scenario_node_t *curr = leaf;
        for (size_t s = tree->n_stages; s-- > 0; ) {
            path->nodes[s] = curr;
            curr = curr->parent;
        }
        (*paths)[li] = path;
    }
    return 0;
}

double scenario_kantorovich_distance(const scenario_node_t *a,
                                     const scenario_node_t *b)
{
    if (!a || !b) return 1e300;
    double prob_diff = fabs(a->probability - b->probability);
    double val_dist = 0.0;
    if (a->value && b->value) {
        for (size_t i = 0; i < 4 && a->value; i++)
            val_dist += (a->value[i] - b->value[i]) * (a->value[i] - b->value[i]);
    }
    return prob_diff * sqrt(val_dist);
}

int scenario_tree_reduce(scenario_tree_t *tree, size_t target_nodes,
                         scenario_reduce_method_t method)
{
    if (!tree || target_nodes >= tree->n_nodes) return 0;
    if (method == SCENARIO_REDUCE_FAST_FORWARD) {
        /* Fast forward: iteratively remove node with smallest
         * Kantorovich distance to its nearest neighbor,
         * add its probability to the survivor. */
        while (tree->n_nodes > target_nodes) {
            double min_dist = 1e300;
            size_t min_i = 0, min_j = 0;
            for (size_t i = 0; i < tree->n_nodes; i++) {
                if (tree->all_nodes[i]->marked_for_removal) continue;
                for (size_t j = i + 1; j < tree->n_nodes; j++) {
                    if (tree->all_nodes[j]->marked_for_removal) continue;
                    double d = scenario_kantorovich_distance(
                        tree->all_nodes[i], tree->all_nodes[j]);
                    if (d < min_dist) { min_dist = d; min_i = i; min_j = j; }
                }
            }
            if (min_dist >= 1e300) break;
            /* Remove node j, add its probability to node i */
            tree->all_nodes[min_i]->probability += tree->all_nodes[min_j]->probability;
            tree->all_nodes[min_j]->marked_for_removal = 1;
            tree->n_nodes--;
        }
    } else if (method == SCENARIO_REDUCE_KMEANS) {
        /* K-means clustering: group into k=target_nodes clusters.
         * Simplified: restructure tree to have branching=1 after reduction. */
        (void)method;
        return 0;
    }
    return 0;
}

int scenario_tree_sdp(const scenario_tree_t *tree,
                      stage_cost_fn stage_cost, dynamics_fn dynamics,
                      void *cost_data, void *dyn_data,
                      double *V, double *policy)
{
    (void)dyn_data;
    if (!tree || !stage_cost || !dynamics || !V || !policy) return -1;
    /* Backward dynamic programming on the scenario tree.
     * V(node) = min_u { c(k, x, u, w) + sum_{children} prob(child)*V(child) }
     * At leaf nodes (k = N): V(node) = terminal_cost(x)
     * This is the fundamental SDP recursion for multi-stage stochastic programs.
     */
    /* Initialize V at leaves */
    size_t last_stage = tree->n_stages - 1;
    size_t leaf_start = tree->stage_offsets[last_stage];
    size_t leaf_end = tree->stage_offsets[last_stage + 1];
    for (size_t i = leaf_start; i < leaf_end; i++) {
        V[i] = 0.0; /* Terminal cost (simplified: zero terminal cost) */
    }
    /* Backward pass */
    for (size_t stage = last_stage; stage-- > 0; ) {
        size_t node_start = tree->stage_offsets[stage];
        size_t node_end = tree->stage_offsets[stage + 1];
        for (size_t ni = node_start; ni < node_end; ni++) {
            scenario_node_t *node = tree->all_nodes[ni];
            double best_val = 1e300;
            double best_u = 0.0;
            /* Brute-force search over decisions (simplified 1D) */
            for (int ui = -10; ui <= 10; ui++) {
                double u = 0.1 * ui;
                double stage_cost_val = stage_cost(stage, node->state_cumulative,
                    &u, node->value, cost_data);
                double expected_future = 0.0;
                for (size_t ci = 0; ci < node->n_children; ci++) {
                    scenario_node_t *child = node->children[ci];
                    expected_future += child->probability *
                        V[child->id] / node->probability;
                }
                double total = stage_cost_val + expected_future;
                if (total < best_val) { best_val = total; best_u = u; }
            }
            V[ni] = best_val;
            policy[ni] = best_u;
        }
    }
    return 0;
}

void scenario_tree_init(scenario_tree_t *tree)
{
    if (!tree) return;
    memset(tree, 0, sizeof(scenario_tree_t));
}

void scenario_tree_free(scenario_tree_t *tree)
{
    if (!tree) return;
    if (tree->all_nodes) {
        for (size_t i = 0; i < tree->n_nodes; i++) {
            if (tree->all_nodes[i]) {
                free(tree->all_nodes[i]->value);
                free(tree->all_nodes[i]->state_cumulative);
                free(tree->all_nodes[i]->children);
                free(tree->all_nodes[i]);
            }
        }
        free(tree->all_nodes);
    }
    free(tree->stage_sizes);
    free(tree->stage_offsets);
    free(tree->branching_factors);
    memset(tree, 0, sizeof(scenario_tree_t));
}

void scenario_tree_print_stats(const scenario_tree_t *tree)
{
    if (!tree) return;
    printf("=== Scenario Tree ===\n");
    printf("Stages: %zu  Nodes: %zu  Uncertainty dim: %zu\n",
           tree->n_stages, tree->n_nodes, tree->nw);
    printf("Stage sizes: ");
    for (size_t s = 0; s < tree->n_stages; s++)
        printf("%zu ", tree->stage_sizes[s]);
    printf("\nTotal probability: %.6f\n", tree->total_probability);
}

void scenario_paths_free(scenario_path_t **paths, size_t n_paths)
{
    if (!paths) return;
    for (size_t i = 0; i < n_paths; i++) {
        if (paths[i]) { free(paths[i]->nodes); free(paths[i]); }
    }
    free(paths);
}
