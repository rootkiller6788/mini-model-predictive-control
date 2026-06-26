#ifndef EXPLICIT_MPC_H
#define EXPLICIT_MPC_H

#include <stdbool.h>
#include <stddef.h>

/* ============================================================================
 * Explicit Model Predictive Control — Core Types and API
 *
 * Explicit MPC (Bemporad et al., 2002) pre-computes the optimal control law
 * offline as a piecewise affine (PWA) function of the state. Online control
 * reduces to identifying which polyhedral region contains the current state
 * and evaluating the corresponding affine control law.
 *
 * References:
 *   - Bemporad, Morari, Dua, Pistikopoulos (2002):
 *     "The explicit linear quadratic regulator for constrained systems"
 *   - Tøndel, Johansen, Bemporad (2003):
 *     "An algorithm for multi-parametric quadratic programming and
 *      explicit MPC solutions"
 *   - Baotic (2002): "An efficient algorithm for multi-parametric
 *     quadratic programming" (MPT Toolbox)
 * ============================================================================ */

/* ---------------------------------------------------------------------------
 * L1: Core Definitions
 * ------------------------------------------------------------------------- */

/** Affine function: u = K*x + c, where u ∈ R^m, x ∈ R^n */
typedef struct {
    double* K;        /* Gain matrix, size m*n, row-major */
    double* c;        /* Affine offset, size m */
    int m;            /* Input dimension */
    int n;            /* State dimension */
} AffineLaw;

/** Polyhedral region in H-representation: {x | A*x ≤ b} */
typedef struct EMPC_Region {
    int id;                       /* Region identifier */
    double* A;                    /* Constraint matrix, size (n_con*n_dim), row-major */
    double* b;                    /* Constraint RHS, size n_con */
    int n_con;                    /* Number of halfspace constraints */
    int n_dim;                    /* State dimension */
    AffineLaw control_law;        /* u = K*x + c for this region */
    double optimal_cost_offset;   /* Offset for value function */
    double* cost_quadratic;       /* P matrix for quadratic cost term, size n_dim*n_dim */
    double* cost_linear;          /* q vector for linear cost term, size n_dim */
    bool is_explored;             /* Region enumeration flag */
    int* neighbors;               /* Adjacent region IDs */
    double* shared_facets;        /* Shared facet normals, size n_neighbors*n_dim */
    int n_neighbors;              /* Number of adjacent regions */
} EMPC_Region;

/** Explicit MPC solution: collection of polyhedral regions with affine laws */
typedef struct {
    EMPC_Region* regions;         /* Array of critical regions */
    int n_regions;                /* Number of regions in partition */
    int capacity;                 /* Allocated region capacity */
    int state_dim;                /* State dimension n */
    int input_dim;                /* Input dimension m */
    int horizon;                  /* Prediction horizon N */
    double* Q;                    /* State cost weight, n*n */
    double* R;                    /* Input cost weight, m*m */
    double* P;                    /* Terminal cost weight, n*n */
    double* x_min;                /* State lower bounds, size n */
    double* x_max;                /* State upper bounds, size n */
    double* u_min;                /* Input lower bounds, size m */
    double* u_max;                /* Input upper bounds, size m */
    double feasible_volume;       /* Volume of feasible polyhedron */
    double chebyshev_radius;      /* Radius of largest inscribed ball */
} ExplicitMPC;

/** Linear time-invariant system: x(k+1) = A*x(k) + B*u(k) */
typedef struct {
    double* A;                    /* State transition matrix, n*n */
    double* B;                    /* Input matrix, n*m */
    int n;                        /* State dimension */
    int m;                        /* Input dimension */
    double Ts;                    /* Sampling time */
} LTI_System;

/** Closed-loop simulation state */
typedef struct {
    double* x;                    /* Current state, size n */
    double* u;                    /* Current input, size m */
    double* x_ref;                /* Reference state, size n */
    double* u_ref;                /* Reference input, size m */
    int active_region;            /* Currently active region ID */
    int iteration;                /* Simulation step */
    double cost;                  /* Accumulated cost */
    double* x_trajectory;         /* State history, size n*(max_steps+1) */
    double* u_trajectory;         /* Input history, size m*max_steps */
    int* region_trajectory;       /* Region ID history */
    int max_steps;                /* Max simulation steps */
    int traj_count;               /* Number of recorded steps */
} EMPC_SimState;

/* ---------------------------------------------------------------------------
 * L5: Algorithm / Method API
 * ------------------------------------------------------------------------- */

/** Core explicit MPC construction */
ExplicitMPC* empc_create(int state_dim, int input_dim, int horizon);
void empc_free(ExplicitMPC* empc);
void empc_set_weights(ExplicitMPC* empc, const double* Q,
                      const double* R, const double* P);
void empc_set_state_bounds(ExplicitMPC* empc,
                           const double* x_min, const double* x_max);
void empc_set_input_bounds(ExplicitMPC* empc,
                           const double* u_min, const double* u_max);
int empc_add_region(ExplicitMPC* empc, const double* A, const double* b,
                    int n_con, const double* K, const double* c);

/** Point location: find which region contains state x.
 *  Returns region ID (≥0) or -1 if infeasible. Complexity: O(n_regions*n_con). */
int empc_find_region(const ExplicitMPC* empc, const double* x);

/** Evaluate the PWA control law at state x.
 *  Returns 0 on success, -1 if state is infeasible. */
int empc_evaluate(const ExplicitMPC* empc, const double* x, double* u);

/** Compute volume and Chebyshev radius of feasible set */
void empc_compute_feasibility_metrics(ExplicitMPC* empc);

/** System dynamics API */
LTI_System* lti_create(int n, int m, double Ts);
void lti_free(LTI_System* sys);
void lti_set_dynamics(LTI_System* sys, const double* A, const double* B);

/** Simulation API */
EMPC_SimState* empc_sim_create(int n, int m, int max_steps);
void empc_sim_free(EMPC_SimState* sim);
void empc_sim_init(EMPC_SimState* sim, const double* x0);
int empc_sim_step(EMPC_SimState* sim, const ExplicitMPC* empc,
                  const LTI_System* sys);
void empc_sim_run(EMPC_SimState* sim, const ExplicitMPC* empc,
                  const LTI_System* sys, int steps);
bool empc_check_constraint_violation(const EMPC_SimState* sim,
                                     const ExplicitMPC* empc);
double empc_total_cost(const EMPC_SimState* sim);

/** Solution diagnostics */
bool empc_verify_partition(const ExplicitMPC* empc);
bool empc_check_continuity(const ExplicitMPC* empc, double tol);
bool empc_check_optimality(const ExplicitMPC* empc, const LTI_System* sys,
                           const double* x, double tol);
double empc_value_function(const ExplicitMPC* empc, const double* x);
void empc_print_solution(const ExplicitMPC* empc);
void empc_print_simulation(const EMPC_SimState* sim);

#endif /* EXPLICIT_MPC_H */
