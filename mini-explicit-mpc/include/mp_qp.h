#ifndef MP_QP_H
#define MP_QP_H

#include <stdbool.h>
#include <stddef.h>

/* ============================================================================
 * Multi-parametric Quadratic Programming (mp-QP)
 *
 * Problem formulation:
 *   J*(x) = min_u  0.5*u'*H*u + x'*F'*u
 *            s.t.  G*u ≤ W + E*x
 *
 * where x ∈ R^n is the parameter vector and u ∈ R^m is the decision variable.
 * The solution J*(x) is a piecewise quadratic convex function, and the
 * optimizer u*(x) is a piecewise affine (PWA) function of x.
 *
 * Core Theorem (KKT Optimality): For a given x, u* is optimal iff there
 * exist Lagrange multipliers λ such that:
 *   H*u* + F*x + G_A'*λ_A = 0    (stationarity)
 *   G_A*u* = W_A + E_A*x         (active constraints tight)
 *   G_I*u* < W_I + E_I*x         (inactive constraints strict)
 *   λ_A ≥ 0                      (dual feasibility)
 *
 * where A = active set, I = inactive set.
 *
 * References:
 *   - Bemporad et al. (2002), Automatica 38(1): 3-20
 *   - Tøndel et al. (2003), Automatica 39(3): 489-497
 *   - Borrelli, Bemporad, Morari, "Predictive Control" (2017), Ch. 7
 * ============================================================================ */

/* ---------------------------------------------------------------------------
 * L1: Core Definitions
 * ------------------------------------------------------------------------- */

/** mp-QP problem data */
typedef struct {
    double* H;          /* Hessian matrix, m*m, symmetric positive definite */
    double* F;          /* Cross-term matrix, m*n */
    double* G;          /* Constraint LHS matrix, p*m */
    double* W;          /* Constraint RHS vector, p */
    double* E;          /* Parameter constraint matrix, p*n */
    int m;              /* Decision variable dimension */
    int n;              /* Parameter dimension */
    int p;              /* Number of constraints */
} MPQP_Problem;

/** Active set: indices of constraints that are binding at the optimum */
typedef struct {
    int* indices;       /* Constraint indices in the active set */
    int n_active;       /* Number of active constraints */
    int capacity;       /* Allocated capacity */
} ActiveSet;

/** Critical region: a polyhedral set in parameter space where
 *  the same active set is optimal. Form: CR = {x | A_cr*x ≤ b_cr} */
typedef struct {
    int id;
    ActiveSet active_set;
    double* A_cr;       /* Critical region constraints, (ncr*n), row-major */
    double* b_cr;       /* Critical region RHS, ncr */
    int ncr;            /* Number of critical region constraints */
    double* Kx;         /* State feedback gain for this region, m*n */
    double* kc;         /* Affine term for this region, m */
    int m;              /* Input dimension */
    int n;              /* State/parameter dimension */
} CriticalRegion;

/** mp-QP solution: collection of critical regions */
typedef struct {
    CriticalRegion* regions;
    int n_regions;
    int capacity;
    int n;              /* Parameter dimension */
    int m;              /* Decision variable dimension */
    MPQP_Problem problem;
    bool is_solved;
} MPQP_Solution;

/* ---------------------------------------------------------------------------
 * L4: Fundamental Laws — KKT-based Solution
 * ------------------------------------------------------------------------- */

/**
 * Solve the mp-QP problem using the geometric active-set enumeration algorithm.
 *
 * Theorem (Tøndel et al., 2003):
 * Let the mp-QP be strictly convex (H > 0). Then:
 * 1. The feasible parameter set K* is a polyhedron.
 * 2. The value function J*(x) is convex and piecewise quadratic.
 * 3. The optimizer u*(x) is continuous and piecewise affine.
 * 4. Each critical region is a polyhedron.
 *
 * Algorithm: Start with a feasible parameter, determine its optimal active set,
 * compute the critical region where this active set remains optimal, then
 * explore neighboring regions by facet enumeration.
 */
MPQP_Solution* mpqp_solve(const MPQP_Problem* prob);

/** Solve mp-QP for a specific parameter x0: returns optimal u* and active set */
int mpqp_solve_at_x(const MPQP_Problem* prob, const double* x0,
                    double* u_opt, ActiveSet* active);

void mpqp_free_solution(MPQP_Solution* sol);

/* ---------------------------------------------------------------------------
 * L3: Mathematical Structures — KKT System
 * ------------------------------------------------------------------------- */

/** For a given active set A, compute the explicit control law:
 *  u*(x) = -(H^{-1} - H^{-1}*G_A'*(G_A*H^{-1}*G_A')^{-1}*G_A*H^{-1})*F*x
 *          + H^{-1}*G_A'*(G_A*H^{-1}*G_A')^{-1}*W_A
 *  plus the affine offset from E*x.
 *
 *  Returns 0 on success, -1 if G_A*H^{-1}*G_A' is singular. */
int mpqp_compute_law(const MPQP_Problem* prob, const ActiveSet* active,
                     double* Kx, double* kc);

/** Compute the critical region for a given active set:
 *  CR = {x | λ_A(x) ≥ 0, G_I*u*(x) ≤ W_I + E_I*x}
 *  where λ_A(x) = -(G_A*H^{-1}*G_A')^{-1}*(G_A*H^{-1}*F*x + W_A + E_A*x)
 *  and u*(x) is the unconstrained minimizer adjusted for active constraints. */
int mpqp_compute_critical_region(const MPQP_Problem* prob,
                                 const ActiveSet* active,
                                 double* A_cr, double* b_cr, int* ncr,
                                 int max_cr_con);

/** Compute the Lagrange multipliers for a given parameter x
 *  λ_A(x) = -(G_A*H^{-1}*G_A')^{-1}*(G_A*H^{-1}*F*x + W_A + E_A*x) */
int mpqp_compute_lagrange(const MPQP_Problem* prob, const ActiveSet* active,
                          const double* x, double* lambda);

/** Verify KKT conditions at (x, u*) for given active set.
 *  Returns 0 if KKT satisfied within tolerance. */
int mpqp_verify_kkt(const MPQP_Problem* prob, const double* x,
                    const double* u, const ActiveSet* active, double tol);

/* ---------------------------------------------------------------------------
 * L5: Algorithms — mp-QP Solver Components
 * ------------------------------------------------------------------------- */

/** Initialize an empty mp-QP problem */
MPQP_Problem* mpqp_create(int m, int n, int p);
void mpqp_free(MPQP_Problem* prob);
void mpqp_set_hessian(MPQP_Problem* prob, const double* H);
void mpqp_set_cross(MPQP_Problem* prob, const double* F);
void mpqp_set_constraints(MPQP_Problem* prob, const double* G,
                          const double* W, const double* E);
bool mpqp_is_feasible(const MPQP_Problem* prob, const double* x);

/** Active set management */
ActiveSet* active_set_create(int capacity);
void active_set_free(ActiveSet* as);
void active_set_add(ActiveSet* as, int idx);
void active_set_remove(ActiveSet* as, int idx);
bool active_set_contains(const ActiveSet* as, int idx);
void active_set_copy(ActiveSet* dst, const ActiveSet* src);
bool active_set_equals(const ActiveSet* a, const ActiveSet* b);

/** Solve QP at a specific x using active-set method (for initial region) */
int mpqp_solve_qp_active_set(const MPQP_Problem* prob, const double* x,
                             double* u_opt, ActiveSet* active, int max_iter);

/** Find facet of a critical region shared with a neighbor */
int mpqp_find_shared_facet(const double* A1, const double* b1, int m1,
                           const double* A2, const double* b2, int m2,
                           double* facet_normal, double* facet_rhs, int n);

/** Enumerate all critical regions using facet-based neighbor exploration */
int mpqp_enumerate_regions(MPQP_Solution* sol, const MPQP_Problem* prob);

/** Print mp-QP solution summary */
void mpqp_print_solution(const MPQP_Solution* sol);

#endif /* MP_QP_H */
