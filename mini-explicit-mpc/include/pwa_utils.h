#ifndef PWA_UTILS_H
#define PWA_UTILS_H

#include <stdbool.h>
#include <stddef.h>
#include "explicit_mpc.h"
#include "polyhedron.h"

/* ============================================================================
 * Piecewise Affine Utilities — Value Function, Stability, Verification
 *
 * Complementary tools for analyzing explicit MPC solutions.
 *
 * References:
 *   - Bemporad, Morari (1999): "Control of systems integrating logic,
 *     dynamics, and constraints", Automatica 35(3): 407-427
 *   - Johansen, Grancharova (2003): "Approximate explicit constrained
 *     linear model predictive control via orthogonal search tree"
 *   - Borrelli et al. (2017): "Predictive Control for Linear and Hybrid
 *     Systems", Cambridge University Press
 * ============================================================================ */

/* ---------------------------------------------------------------------------
 * L1: Core Definitions
 * ------------------------------------------------------------------------- */

/** Piecewise affine (PWA) function f: R^n → R^m */
typedef struct {
    int n_regions;              /* Number of linear pieces */
    int n_dim;                  /* Domain dimension */
    int m_dim;                  /* Codomain dimension */
    EMPC_Region** regions;      /* Array of region pointers defining the partition */
} PWA_Function;

/** Piecewise quadratic (PWQ) value function V: R^n → R */
typedef struct {
    int n_regions;
    int n_dim;
    double** P;                 /* Quadratic term matrices, size n_regions*(n_dim*n_dim) */
    double** q;                 /* Linear term vectors, size n_regions*n_dim */
    double* r;                  /* Constant terms, size n_regions */
    double** A;                 /* Region constraint matrices */
    double** b;                 /* Region RHS vectors */
    int* n_con;                 /* Number of constraints per region */
} PWQ_Function;

/** Lyapunov certification result */
typedef struct {
    bool is_stable;             /* True if asymptotically stable */
    double decay_rate;          /* Estimated contraction rate */
    double lyapunov_value;      /* Value of Lyapunov function */
    int n_violations;           /* Number of constraint violations */
    double max_violation;       /* Maximum violation magnitude */
} StabilityCert;

/* ---------------------------------------------------------------------------
 * L4: Fundamental Laws — Value Function Properties
 * ------------------------------------------------------------------------- */

/** Evaluate value function J*(x) at state x.
 *  For region i with law u = K_i*x + c_i and cost matrices P_i, q_i, r_i:
 *  J*(x) = x'*P_i*x + q_i'*x + r_i
 *
 *  Theorem (Bemporad et al., 2002): The value function of an mp-QP is
 *  convex, continuous, and piecewise quadratic. */
double pwa_value_function(const ExplicitMPC* empc, const double* x);

/** Check convexity of the value function across region boundaries.
 *  For adjacent regions R_i, R_j sharing facet F_ij = {x | n'*x = d}:
 *  the subgradient condition requires n'*(∇J_i - ∇J_j) consistent. */
bool pwa_check_convexity(const ExplicitMPC* empc, double tol);

/** Check continuity of the PWA control law across region boundaries.
 *  For x on facet F_ij: u_i*(x) should equal u_j*(x).
 *  Theorem (Tøndel et al., 2003): The optimizer u*(x) of a strictly
 *  convex mp-QP is continuous across all region boundaries. */
bool pwa_check_control_continuity(const ExplicitMPC* empc, double tol);

/** Compute the Lipschitz constant of the PWA control law.
 *  L = max_i ||K_i|| (since u = K_i*x + c_i, the Lipschitz constant
 *  is the maximum operator norm of the gain matrices). */
double pwa_lipschitz_constant(const ExplicitMPC* empc);

/* ---------------------------------------------------------------------------
 * L4: Stability Analysis
 * ------------------------------------------------------------------------- */

/** Verify Lyapunov stability of the closed-loop system.
 *  Uses value function J*(x) as a Lyapunov candidate.
 *  Checks: J*(x(k+1)) - J*(x(k)) < 0 for sampled trajectories.
 *
 *  Theorem (Mayne et al., 2000): If the terminal cost P solves the
 *  algebraic Riccati equation and terminal constraints are positively
 *  invariant, then J*(x) is a Lyapunov function for the closed-loop. */
StabilityCert pwa_certify_stability(const ExplicitMPC* empc,
                                    const LTI_System* sys,
                                    int n_samples);

/** Find a positively invariant set for the closed-loop system.
 *  A set S is positively invariant if x ∈ S ⇒ Ax + Bu*(x) ∈ S.
 *  Returns the number of vertices in the invariant set (0 if none found). */
int pwa_find_invariant_set(const ExplicitMPC* empc, const LTI_System* sys,
                           double** vertices, int max_vertices);

/** Compute the domain of attraction (maximal stabilizable set).
 *  Returns number of steps to compute (0 if unbounded domain). */
int pwa_domain_of_attraction(const ExplicitMPC* empc, const LTI_System* sys,
                             Polyhedron** domain);

/* ---------------------------------------------------------------------------
 * L5: Algorithms — PWA Operations
 * ------------------------------------------------------------------------- */

/** Create a PWA function from explicit MPC solution */
PWA_Function* pwa_function_create(const ExplicitMPC* empc);
void pwa_function_free(PWA_Function* pwa);
int pwa_function_evaluate(const PWA_Function* pwa, const double* x, double* u);

/** Create a PWQ value function from explicit MPC solution */
PWQ_Function* pwq_function_create(const ExplicitMPC* empc);
void pwq_function_free(PWQ_Function* pwq);
double pwq_function_evaluate(const PWQ_Function* pwq, const double* x);

/** Sample the PWA control law on a grid for visualization */
void pwa_sample_grid(const ExplicitMPC* empc, const double* x_min,
                     const double* x_max, int* grid_size,
                     double** samples, double** controls, int* n_valid);

/** Compare two explicit MPC solutions for equivalence */
bool pwa_compare_solutions(const ExplicitMPC* e1, const ExplicitMPC* e2,
                           double tol);

/** Compute the number of regions in the partition */
int pwa_count_regions(const ExplicitMPC* empc);

/** Estimate the online computation time based on region count and dimension.
 *  Formula from Tøndel et al. (2003): t ≈ α*n_dim^2*log(N) */
double pwa_estimate_online_time(int n_regions, int n_dim, double alpha);

#endif /* PWA_UTILS_H */
