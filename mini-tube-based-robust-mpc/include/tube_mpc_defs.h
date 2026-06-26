/**
 * @file tube_mpc_defs.h
 * @brief Tube-Based Robust MPC — L1 Core Definitions
 *
 * Knowledge coverage:
 *   L1: Tube definition, RPI set, minimal RPI, disturbance model,
 *       tightened constraints, nominal/actual system separation
 *   L2: Robust MPC paradigm, constraint tightening principle,
 *       ancillary feedback, tube cross-section, recursive feasibility
 *   L3: Polytope representation (H+V), Minkowski sum, Pontryagin diff
 *
 * References:
 *   Mayne, D. Q., Seron, M. M., & Raković, S. V. (2005).
 *   "Robust model predictive control of constrained linear systems
 *   with bounded disturbances." Automatica, 41(2):219-224.
 *
 *   Mayne, D. Q., Rawlings, J. B., Rao, C. V., & Scokaert, P. O. M. (2000).
 *   "Constrained model predictive control: Stability and optimality."
 *   Automatica, 36(6):789-814.
 *
 *   Raković, S. V., Kerrigan, E. C., Kouramas, K. I., & Mayne, D. Q. (2005).
 *   "Invariant approximations of the minimal robust positively invariant set."
 *   IEEE Trans. Automatic Control, 50(3):406-410.
 *
 * Nine-school course alignment:
 *   MIT 6.832 Underactuated Robotics — Lec 20 Robust MPC
 *   Stanford AA203 Optimal Control — Lec 14 Robust MPC
 *   Berkeley EE222 Nonlinear Systems — Ch 8 Robustness
 *   CMU 18-879 Model Predictive Control — Lec 10 Tube MPC
 *   Princeton MAE 566 Robust Control — Lec 7 Tube MPC
 *   Caltech CDS212 Robust Control — Lec 8 Model Predictive
 *   Cambridge 4F3 Predictive Control — Lec 11 Tube MPC
 *   Oxford B4 Predictive Control — Lec 12 Robustness
 *   ETH 227-0216 Model Predictive Control — Lec 9 Tube MPC
 */

#ifndef TUBE_MPC_DEFS_H
#define TUBE_MPC_DEFS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * L1: Core Type Definitions — Tube-Based Robust MPC
 * ========================================================================= */

/**
 * @brief Polytope representation: H-representation.
 *
 * A convex polytope defined by linear inequalities:
 *   X = { x | H * x <= h }
 *
 * where H is (nh x nx), h is (nh x 1).
 *
 * This is the canonical constraint representation in MPC.
 */
typedef struct {
    int      nx;       /**< State/space dimension */
    int      nh;       /**< Number of halfspace constraints */
    double  *H;        /**< Constraint matrix (nh x nx), row-major */
    double  *h;        /**< Constraint bounds (nh) */
} PolytopeH;

/**
 * @brief Polytope representation: V-representation.
 *
 * A convex polytope defined by convex hull of vertices:
 *   X = conv{ v_1, v_2, ..., v_nv }
 *
 * Useful for Minkowski sum computation.
 */
typedef struct {
    int      nx;       /**< State/space dimension */
    int      nv;       /**< Number of vertices */
    double  *V;        /**< Vertices (nv x nx), row-major */
} PolytopeV;

/**
 * @brief Robust positively invariant (RPI) set.
 *
 * A set S is RPI for system x^+ = f(x,w) if:
 *   x in S => f(x,w) in S  for all w in W
 *
 * In linear context with ancillary controller u = -K*x:
 *   x^+ = A_K * x + w, where A_K = A - B*K
 *   S is RPI iff A_K * S ⊕ W ⊆ S
 *
 * This is the fundamental object in tube-based MPC — it defines
 * the "tube cross-section" that contains all possible deviations
 * of the actual state from the nominal state.
 */
typedef struct {
    int       nx;      /**< State dimension */
    int       nu;      /**< Control dimension */
    int       nw;      /**< Disturbance dimension */
    double   *A_K;     /**< Closed-loop matrix (nx x nx) */
    double   *W_H;     /**< Disturbance set (nwh x nw), H-rep */
    double   *W_h;     /**< Disturbance bounds (nwh) */
    int       nwh;     /**< Number of disturbance halfspaces */
    PolytopeH S;       /**< RPI set in H-representation */
    double    alpha;   /**< Contractivity factor: A_K*S ⊆ alpha*S */
    int       is_rpi;  /**< Flag: 1 if verified RPI, 0 otherwise */
} RPISet;

/**
 * @brief Minimal RPI (mRPI) set.
 *
 * F_inf = ⊕_{i=0}^{∞} A_K^i W
 *
 * The mRPI set is the limit set of all trajectories starting in any
 * RPI set. It is the smallest closed RPI set (w.r.t. origin).
 *
 * In practice, mRPI is approximated by a finite sum:
 *   F_s = ⊕_{i=0}^{s-1} A_K^i W
 *
 * with bound on the tail: A_K^s * X_trans ⊆ epsilon * B_inf
 */
typedef struct {
    int       nx;          /**< State dimension */
    int       s_max;       /**< Number of terms in finite sum */
    double    epsilon;     /**< Approximation tolerance */
    double   *A_K;         /**< Closed-loop matrix (nx x nx) */
    PolytopeH F_s;         /**< Outer ε-approximation of mRPI */
    PolytopeV F_s_V;       /**< Vertex representation of approximation */
    int       converged;   /**< Flag: approximation converged */
    double    alpha_min;   /**< Minimum contractivity factor */
} MinimalRPI;

/**
 * @brief Disturbance model for tube-based MPC.
 *
 * x^+ = A x + B u + w
 *
 * where w ∈ W, with W compact, convex, containing the origin.
 *
 * Supports both:
 *   - Bounded additive disturbance: w ∈ W = {w | H_w w ≤ h_w}
 *   - Structured uncertainty: w = B_w * d, d ∈ D
 */
typedef struct {
    int      nw;       /**< Disturbance dimension */
    int      nwh;      /**< Number of halfspaces defining W */
    double  *H_w;      /**< Disturbance set matrix (nwh x nw) */
    double  *h_w;      /**< Disturbance set bounds (nwh) */
    double  *B_w;      /**< Disturbance input matrix (nx x nw), NULL if identity */
    double   w_max;    /**< Infinity-norm bound on disturbance */
    int      is_bounded; /**< 1 if bounded, 0 if unbounded */
} DisturbanceModel;

/**
 * @brief Nominal (uncertainty-free) system.
 *
 * The nominal system ignores disturbances:
 *   z^+ = A z + B v
 *
 * where z is the nominal state and v is the nominal control.
 */
typedef struct {
    int      nx;       /**< State dimension */
    int      nu;       /**< Control dimension */
    double  *A;        /**< System matrix (nx x nx), row-major */
    double  *B;        /**< Input matrix (nx x nu), row-major */
    double  *C;        /**< Output matrix (ny x nx), NULL if identity */
    int      ny;       /**< Output dimension */
    double  *Q;        /**< State cost matrix (nx x nx), SPSD */
    double  *R;        /**< Control cost matrix (nu x nu), SPD */
    double  *P;        /**< Terminal cost matrix (nx x nx) */
    double  *K_anc;    /**< Ancillary feedback gain (nu x nx) */
} NominalSystem;

/**
 * @brief Tube-based MPC problem definition.
 *
 * The complete specification of a tube-based robust MPC problem:
 *
 * Nominal system:    z^+ = A z + B v
 * Actual system:     x^+ = A x + B u + w
 * Tube control law:  u = v + K_anc * (x - z)
 * Constraint:        z ∈ Z_tight = Z ⊖ F_inf
 * Disturbance:       w ∈ W
 * Cost:              J = Σ_{k=0}^{N-1} [z_k^T Q z_k + v_k^T R v_k] + z_N^T P z_N
 */
typedef struct {
    /* System */
    NominalSystem    sys;          /**< Nominal system description */
    DisturbanceModel disturb;      /**< Disturbance model */

    /* Horizon */
    int              N;            /**< Prediction horizon */

    /* State constraints: x ∈ X = {x | H_x x ≤ h_x} */
    double          *H_x;          /**< State constraint matrix */
    double          *h_x;          /**< State constraint bounds */
    int              ncx;          /**< Number of state constraints */

    /* Input constraints: u ∈ U = {u | H_u u ≤ h_u} */
    double          *H_u;          /**< Input constraint matrix */
    double          *h_u;          /**< Input constraint bounds */
    int              ncu;          /**< Number of input constraints */

    /* Terminal constraint: z_N ∈ Z_f = {z | H_f z ≤ h_f} */
    double          *H_f;          /**< Terminal constraint matrix */
    double          *h_f;          /**< Terminal constraint bounds */
    int              ncf;          /**< Number of terminal constraints */

    /* Tightened constraints (computed): Z_tight = Z ⊖ F */
    double          *H_z_tight;    /**< Tightened H_x */
    double          *h_z_tight;    /**< Tightened h_x */
    double          *H_u_tight;    /**< Tightened H_u */
    double          *h_u_tight;    /**< Tightened h_u */

    /* Tube parameters */
    RPISet           tube;         /**< Tube cross-section (RPI set) */
    MinimalRPI       mRPI;         /**< Minimal RPI approximation */

    /* Flags */
    int              tightened_ok; /**< 1 if tightening successful */
    int              initialized;  /**< 1 if problem fully initialized */
} TubeMPCProblem;

/**
 * @brief Tube-based MPC solution at one time step.
 *
 * Stores the computed nominal trajectory and tube-based control law.
 */
typedef struct {
    int      N;            /**< Horizon length */
    int      nx;           /**< State dimension */
    int      nu;           /**< Control dimension */

    /* Nominal trajectory */
    double  *z_traj;       /**< Nominal states (N+1 x nx), row-major */
    double  *v_traj;       /**< Nominal controls (N x nu), row-major */

    /* Actual state and control */
    double  *x_current;    /**< Current actual state (nx) */
    double  *u_current;    /**< Current control to apply (nu) */

    /* Cost breakdown */
    double   J_stage;      /**< Stage cost sum */
    double   J_terminal;   /**< Terminal cost */
    double   J_total;      /**< Total cost */

    /* Tube information */
    double   tube_error;   /**< ||x - z_0|| in tube metric */
    double   max_error;    /**< Maximum allowed tube radius */
    int      in_tube;      /**< 1 if actual state within tube */

    /* Solver statistics */
    int      qp_iter;      /**< Number of QP iterations */
    double   solve_time;   /**< Solution time estimate */

    /* Flags */
    int      converged;    /**< 1 if QP converged */
    int      solved;       /**< 1 if control computed */
} TubeMPCSolution;

/**
 * @brief Simulation result for closed-loop tube MPC.
 *
 * Records the full trajectory of both nominal and actual systems.
 */
typedef struct {
    int      N_sim;        /**< Number of simulation steps */
    int      nx;           /**< State dimension */
    int      nu;           /**< Control dimension */
    int      nw;           /**< Disturbance dimension */

    /* Trajectories */
    double  *x_traj;       /**< Actual states (N_sim+1 x nx) */
    double  *z_traj;       /**< Nominal states (N_sim+1 x nx) */
    double  *u_traj;       /**< Applied controls (N_sim x nu) */
    double  *v_traj;       /**< Nominal controls (N_sim x nu) */
    double  *w_traj;       /**< Disturbances (N_sim x nw) */

    /* Performance */
    double   J_actual;     /**< Actual accumulated cost */
    double   J_nominal;    /**< Nominal accumulated cost */

    /* Violation tracking */
    int     *constraint_viol;  /**< Per-step violation flag */
    int      n_violations;     /**< Total constraint violations */

    /* Tube metrics */
    double   max_tube_dev; /**< Maximum deviation from tube center */
    double   avg_tube_dev; /**< Average deviation from tube center */
    int      always_in_tube;/**< 1 if trajectory always within tube */

    /* Stability metrics */
    double   x_final_norm; /**< ||x_N_sim|| */
    double   convergence;  /**< Convergence rate estimate */
} TubeMPCSimulation;

/**
 * @brief Solver options for the tube MPC QP.
 */
typedef struct {
    int      max_iter;     /**< Maximum QP iterations */
    double   tol;          /**< Optimality tolerance */
    double   feas_tol;     /**< Feasibility tolerance */
    int      use_warm_start;/**< 1 to warm-start from previous solution */
    int      verbose;      /**< Verbosity level (0=silent, 1=summary, 2=debug) */
} TubeMPCOptions;

/* =========================================================================
 * API: Memory Management
 * ========================================================================= */

PolytopeH   *polytope_h_alloc(int nx, int nh);
void         polytope_h_free(PolytopeH *p);

PolytopeV   *polytope_v_alloc(int nx, int nv);
void         polytope_v_free(PolytopeV *p);

RPISet      *rpi_set_alloc(int nx, int nu, int nw, int nwh);
void         rpi_set_free(RPISet *rpi);

MinimalRPI  *minimal_rpi_alloc(int nx, int s_max);
void         minimal_rpi_free(MinimalRPI *mrpi);

DisturbanceModel *disturb_alloc(int nx, int nw, int nwh);
void              disturb_free(DisturbanceModel *dm);

NominalSystem *nominal_sys_alloc(int nx, int nu, int ny);
void           nominal_sys_free(NominalSystem *sys);

TubeMPCProblem *tube_mpc_problem_alloc(int nx, int nu, int nw,
                                        int ncx, int ncu, int ncf, int N);
void            tube_mpc_problem_free(TubeMPCProblem *prob);

TubeMPCSolution *tube_mpc_solution_alloc(int N, int nx, int nu);
void             tube_mpc_solution_free(TubeMPCSolution *sol);

TubeMPCSimulation *tube_mpc_sim_alloc(int N_sim, int nx, int nu, int nw);
void               tube_mpc_sim_free(TubeMPCSimulation *sim);

/* =========================================================================
 * API: Utility
 * ========================================================================= */

/**
 * @brief Check if matrix A is Schur stable (all eigenvalues |λ| < 1).
 *
 * A Schur-stable closed-loop matrix ensures the RPI set is bounded.
 *
 * @param A  Square matrix (nx x nx), row-major
 * @param nx Dimension
 * @param tol Tolerance
 * @return 1 if Schur, 0 otherwise
 */
int matrix_is_schur(const double *A, int nx, double tol);

/**
 * @brief Compute the spectral radius of a matrix.
 *
 * ρ(A) = max_i |λ_i(A)|
 *
 * @param A  Square matrix (nx x nx), row-major
 * @param nx Dimension
 * @return Spectral radius
 */
double matrix_spectral_radius(const double *A, int nx);

/**
 * @brief Check if a set representation contains the origin in its interior.
 *
 * For H-representation: origin is interior iff h > 0 (strictly).
 *
 * @param P  Polytope in H-rep
 * @param tol Tolerance
 * @return 1 if origin in interior, 0 otherwise
 */
int polytope_origin_interior(const PolytopeH *P, double tol);

#ifdef __cplusplus
}
#endif

#endif /* TUBE_MPC_DEFS_H */
