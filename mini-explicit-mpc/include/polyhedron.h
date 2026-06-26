#ifndef POLYHEDRON_H
#define POLYHEDRON_H

#include <stdbool.h>
#include <stddef.h>

/* ============================================================================
 * Polyhedron Representation and Operations — L3 Mathematical Structures
 *
 * Supports both Halfspace (H) and Vertex (V) representations of convex
 * polyhedra, which form the fundamental geometric objects in explicit MPC.
 *
 * H-representation: P = {x ∈ R^n | H*x ≤ K}
 * V-representation: P = conv{v_1, ..., v_p} + cone{r_1, ..., r_q}
 *
 * References:
 *   - Ziegler, "Lectures on Polytopes" (1995)
 *   - Fukuda, "Polyhedral Computation" (ETH Lecture Notes, 2016)
 *   - Grünbaum, "Convex Polytopes" (2nd ed., 2003)
 * ============================================================================ */

/* ---------------------------------------------------------------------------
 * L1: Core type definitions
 * ------------------------------------------------------------------------- */

/** Halfspace: a'*x ≤ b */
typedef struct {
    double* a;        /* Normal vector, size n */
    double b;         /* Right-hand side scalar */
    int n;            /* Dimension */
} Halfspace;

/** H-representation of a polyhedron */
typedef struct {
    double* H;        /* Constraint matrix, size (m*n), row-major */
    double* K;        /* Right-hand side vector, size m */
    int m;            /* Number of halfspace constraints */
    int n;            /* Ambient dimension */
} Polyhedron_H;

/** V-representation of a polytope (bounded polyhedron) */
typedef struct {
    double* V;        /* Vertex matrix, size (nv*n), row-major */
    double* R;        /* Ray matrix, size (nr*n), row-major */
    int nv;           /* Number of vertices */
    int nr;           /* Number of extreme rays */
    int n;            /* Ambient dimension */
} Polyhedron_V;

/** A convex polyhedron with dual H/V representation capability */
typedef struct {
    Polyhedron_H hrep;
    Polyhedron_V vrep;
    bool has_hrep;
    bool has_vrep;
    int n;            /* Dimension */
} Polyhedron;

/** Result of a linear program */
typedef struct {
    double* x_opt;    /* Optimal point, size n */
    double f_opt;     /* Optimal objective value */
    int status;       /* 0=optimal, 1=unbounded, -1=infeasible */
    int iterations;   /* Simplex iterations used */
} LP_Result;

/** Face of a polyhedron: defined by an active set of constraints */
typedef struct {
    int* active_indices;   /* Indices of tight constraints */
    int n_active;          /* Number of active constraints */
    int dimension;         /* Affine dimension of the face */
    double* interior_point;/* A point in the relative interior */
} Polyhedron_Face;

/* ---------------------------------------------------------------------------
 * L2: Core Concepts API — Polyhedron Operations
 * ------------------------------------------------------------------------- */

/** Create an empty H-representation polyhedron in dimension n */
Polyhedron* poly_create(int n);
void poly_free(Polyhedron* P);

/** Set H-representation. Takes ownership of H and K arrays. */
void poly_set_hrep(Polyhedron* P, double* H, double* K, int m);

/** Set V-representation. Takes ownership of V array. */
void poly_set_vrep(Polyhedron* P, double* V, int nv, double* R, int nr);

/** Add a single halfspace constraint a'*x ≤ b */
void poly_add_halfspace(Polyhedron* P, const double* a, double b);

/* ---------------------------------------------------------------------------
 * L3: Mathematical Structure Operations
 * ------------------------------------------------------------------------- */

/** Test if point x is inside the polyhedron: H*x ≤ K (within tolerance) */
bool poly_contains_point(const Polyhedron* P, const double* x, double tol);

/** Compute Chebyshev center: maximize r s.t. H_i'*x + r*||H_i|| ≤ K_i.
 *  Returns the radius r of the largest inscribed ball. */
double poly_chebyshev_center(const Polyhedron* P, double* center);

/** Check if polyhedron is empty (infeasible) */
bool poly_is_empty(const Polyhedron* P);

/** Check if polyhedron is bounded (a polytope) */
bool poly_is_bounded(const Polyhedron* P);

/** Compute the intersection of two polyhedra: P_out = P1 ∩ P2 */
Polyhedron* poly_intersection(const Polyhedron* P1, const Polyhedron* P2);

/** Compute the bounding box: x_min[i] ≤ x_i ≤ x_max[i] */
void poly_bounding_box(const Polyhedron* P, double* x_min, double* x_max);

/** Compute approximate volume of a bounded polyhedron by Monte Carlo.
 *  For exact computation on H-polytopes, use Lasserre's method. */
double poly_volume_monte_carlo(const Polyhedron* P, int samples);

/** Compute the Euclidean distance from point x to the polyhedron.
 *  Returns 0 if x is inside. Otherwise solves a QP. */
double poly_distance(const Polyhedron* P, const double* x);

/** Remove redundant constraints from H-representation.
 *  Returns number of constraints removed. */
int poly_remove_redundancies(Polyhedron* P);

/** Project the polyhedron onto a subset of coordinates */
Polyhedron* poly_project(const Polyhedron* P, const int* dims, int ndims);

/** Compute the Minkowski sum: P1 ⊕ P2 */
Polyhedron* poly_minkowski_sum(const Polyhedron* P1, const Polyhedron* P2);

/** Compute the Pontryagin difference (erosion): P1 ⊖ P2 */
Polyhedron* poly_pontryagin_diff(const Polyhedron* P1, const Polyhedron* P2);

/* ---------------------------------------------------------------------------
 * L5: Algorithm Methods
 * ------------------------------------------------------------------------- */

/** Solve a linear program: min c'*x subject to H*x ≤ K.
 *  Uses the Simplex method (revised simplex implementation). */
LP_Result* poly_solve_lp(const Polyhedron* P, const double* c);
void poly_lp_result_free(LP_Result* res);

/** Solve a quadratic program: min 0.5*x'*G*x + c'*x subject to H*x ≤ K.
 *  Assumes G > 0 (strictly convex). Uses active-set method. */
LP_Result* poly_solve_qp(const Polyhedron* P, const double* G,
                         const double* c, int max_iter);

/** For each constraint, test if it is redundant (removal doesn't change P) */
bool poly_is_constraint_redundant(const Polyhedron* P, int idx);

/** Find all facets (dimension n-1 faces) of the polyhedron */
int poly_enumerate_facets(const Polyhedron* P, Polyhedron_Face** facets);

/** Check if two polyhedra are equal: P1 ⊆ P2 and P2 ⊆ P1 */
bool poly_equals(const Polyhedron* P1, const Polyhedron* P2, double tol);

/** Check if polyhedron P1 is a subset of polyhedron P2 */
bool poly_is_subset(const Polyhedron* P1, const Polyhedron* P2, double tol);

/** Compute the affine hull dimension of the polyhedron */
int poly_affine_dimension(const Polyhedron* P);

/** Print polyhedron representation to stdout */
void poly_print(const Polyhedron* P);

#endif /* POLYHEDRON_H */
