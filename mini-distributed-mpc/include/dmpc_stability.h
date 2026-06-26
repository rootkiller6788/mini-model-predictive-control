#ifndef DMPC_STABILITY_H
#define DMPC_STABILITY_H
#include "dmpc_core.h"

/* ==============================================================
 * DMPC Stability & Recursive Feasibility Analysis
 *
 * Key theoretical guarantees for MPC and their distributed extensions:
 *
 * 1. Recursive Feasibility
 *    If the MPC problem is feasible at time k, it remains feasible
 *    at k+1. Guaranteed by terminal constraint set X_f that is
 *    controlled invariant.
 *    Reference: Mayne, Rawlings, Rao, Scokaert (2000),
 *    "Constrained model predictive control: Stability and optimality",
 *    Automatica.
 *
 * 2. Terminal Cost & Constraint
 *    P solves the Discrete Algebraic Riccati Equation (DARE):
 *      P = A'PA - A'PB(R + B'PB)^{-1}B'PA + Q
 *    The terminal set X_f is the maximal invariant set for
 *    x^+ = A_K*x with K = -(R+B'PB)^{-1}B'PA.
 *    Reference: Chen & Allgöwer (1998),
 *    "A quasi-infinite horizon nonlinear model predictive control
 *    scheme with guaranteed stability", Automatica.
 *
 * 3. Lyapunov Stability
 *    V(k) = J*(x(k)) is a Lyapunov function for the closed-loop:
 *      V(k+1) - V(k) <= -l(x(k), u*(k)) < 0 for x != 0
 *    This guarantees asymptotic stability of the origin.
 *
 * 4. Distributed Stability
 *    For DMPC, stability requires:
 *    (a) Each local MPC is stabilizing (PCLF condition)
 *    (b) Interconnection satisfies small-gain condition
 *    (c) Iteration truncation does not destabilize
 *    Reference: Liu, Shi, Chen (2019),
 *    "Distributed MPC of constrained nonlinear systems",
 *    Int. J. Robust Nonlinear Control.
 *
 * 5. Invariant Set Computation
 *    Maximal positively invariant (MPI) set for x^+ = f(x):
 *      O_0 = X, O_{k+1} = {x in O_k | f(x) in O_k}
 *    Converges in finite steps for linear systems.
 *
 * 6. Small-Gain Theorem
 *    For interconnected systems, if the loop gain < 1
 *    (in appropriate norm), then stability is guaranteed.
 *    Reference: Jiang, Teel, Praly (1994),
 *    "Small-gain theorem for ISS systems", MCSS.
 *
 * Companion source: dmpc_stability_analysis.c
 * ============================================================== */

/* ── Riccati Equation Solvers ──────────────────────────── */

/**
 * Solve the Discrete Algebraic Riccati Equation (DARE):
 *   P = A'*P*A - A'*P*B*(R + B'*P*B)^{-1}*B'*P*A + Q
 *
 * Using the structure-preserving doubling algorithm.
 * Complexity: O(n^3) per iteration, typically < 100 iterations.
 *
 * Reference: Chu, Liu, Mehrmann (2004),
 * "A numerical method for computing the stabilizing solution
 * of the discrete-time algebraic Riccati equation",
 * IEEE TAC.
 */
DmpcMatrix* dmpc_solve_dare(const DmpcMatrix* A, const DmpcMatrix* B,
                              const DmpcMatrix* Q, const DmpcMatrix* R);

/**
 * Compute the LQR gain:
 *   K = -(R + B'*P*B)^{-1} * B'*P*A
 */
DmpcMatrix* dmpc_lqr_gain(const DmpcMatrix* A, const DmpcMatrix* B,
                            const DmpcMatrix* Q, const DmpcMatrix* R);

/** Compute the closed-loop system matrix: A_K = A + B*K */
DmpcMatrix* dmpc_closed_loop_A(const DmpcMatrix* A, const DmpcMatrix* B,
                                 const DmpcMatrix* K);

/* ── Invariant Set Computation ─────────────────────────── */

/**
 * Compute the maximal positively invariant (MPI) set for
 * x^+ = A_K * x  subject to constraints:
 *   x_min <= x <= x_max,  u_min <= K*x <= u_max
 *
 * Returns a polyhedron represented as H*x <= h.
 * Algorithm: iteratively tighten constraints until convergence.
 *
 * Reference: Gilbert & Tan (1991),
 * "Linear systems with state and control constraints:
 * The theory and application of maximal output admissible sets",
 * IEEE TAC.
 */
typedef struct {
    DmpcMatrix* H;       /* m x n polyhedron matrix */
    DmpcMatrix* h;       /* m x 1 polyhedron bounds */
    int         n_constraints;
    int         iterations;
    bool        converged;
} DmpcInvariantSet;

DmpcInvariantSet* dmpc_compute_mpi_set(const DmpcMatrix* A_K,
                                         const DmpcMatrix* K,
                                         const DmpcMatrix* x_min,
                                         const DmpcMatrix* x_max,
                                         const DmpcMatrix* u_min,
                                         const DmpcMatrix* u_max,
                                         int max_iter);
void              dmpc_invariant_set_free(DmpcInvariantSet* mpi);

/** Check if state x is inside the invariant set H*x <= h */
bool dmpc_point_in_set(const DmpcInvariantSet* s, const DmpcMatrix* x);

/** Compute minimum distance from x to the invariant set boundary */
double dmpc_distance_to_boundary(const DmpcInvariantSet* s,
                                  const DmpcMatrix* x);

/* ── Lyapunov Analysis ─────────────────────────────────── */

/**
 * Compute the MPC value function decrease ratio:
 *   ΔV = V(x^+) - V(x)
 * If ΔV < 0 for all x != 0 in X_f, the origin is asymptotically stable.
 *
 * Returns the worst-case decrease ratio λ_max(-Q)/λ_max(P).
 */
double dmpc_lyapunov_decrease_bound(const DmpcMatrix* A, const DmpcMatrix* B,
                                      const DmpcMatrix* Q, const DmpcMatrix* R,
                                      const DmpcMatrix* P);

/**
 * Check if the terminal cost P satisfies the Lyapunov decrease condition:
 *   P - (A+B*K)'*P*(A+B*K) >= Q + K'*R*K
 */
bool dmpc_check_terminal_cost_condition(const DmpcMatrix* A,
                                          const DmpcMatrix* B,
                                          const DmpcMatrix* K,
                                          const DmpcMatrix* P,
                                          const DmpcMatrix* Q,
                                          const DmpcMatrix* R);

/**
 * Compute the region of attraction (ROA) estimate:
 *   Ω = {x | x'*P*x <= γ}
 * where γ is the largest value such that Ω ⊆ X_f.
 *
 * For the DARE solution P, this is an ellipsoidal inner approximation
 * of the maximal stabilizable set.
 */
double dmpc_estimate_roa_radius(const DmpcMatrix* P,
                                 const DmpcInvariantSet* mpi);

/* ── Small-Gain Condition for Interconnected Systems ───── */

/**
 * Check the small-gain condition for two interconnected MPC agents.
 *
 * Agent i's dynamics: x_i^+ = A_i x_i + B_i u_i + W_ij x_j
 * If ||W_ij|| * ||W_ji|| < 1 (in induced 2-norm), the
 * interconnection is stable under decoupled LQR control.
 *
 * This is the EIPS (Established Input-to-State Practical Stability)
 * condition for distributed MPC.
 */
bool dmpc_check_small_gain_pair(const DmpcMatrix* W_ij,
                                  const DmpcMatrix* W_ji);

/**
 * Check the generalized small-gain condition for the full
 * interconnection graph:
 *   ρ(Γ) < 1  where Γ_ij = ||W_ij|| (with Γ_ii = 0)
 * and ρ is the spectral radius.
 */
bool dmpc_check_small_gain_graph(const DmpcMatrix** W_blocks,
                                   int n_agents, const int* block_dims);

/* ── Feasibility Analysis ──────────────────────────────── */

/**
 * Check recursive feasibility of the MPC problem.
 *
 * Given current state x, optimal sequence U* = [u*(0),...,u*(N-1)],
 * and terminal controller K, the shifted sequence:
 *   U_shift = [u*(1),...,u*(N-1), K*x*(N)]
 * must be feasible (satisfy constraints).
 *
 * Returns true if shifted sequence is feasible.
 */
bool dmpc_check_recursive_feasibility(const DmpcAgent* agent,
                                        const DmpcMatrix* U_opt,
                                        const DmpcMatrix* K,
                                        const DmpcInvariantSet* mpi);

/**
 * Compute the feasibility margin: maximum constraint violation
 * along the predicted trajectory. Negative = feasible.
 */
double dmpc_feasibility_margin(const DmpcAgent* agent,
                                 const DmpcMatrix* X_pred,
                                 const DmpcMatrix* U_pred);

/**
 * Compute terminal set tightening needed to ensure recursive
 * feasibility under bounded disturbances.
 */
void dmpc_compute_tightened_terminal_set(const DmpcAgent* agent,
                                           double disturbance_bound,
                                           DmpcMatrix* xf_min_tight,
                                           DmpcMatrix* xf_max_tight);

/* ── Stability of Iterative DMPC ───────────────────────── */

/**
 * Analyze stability under truncated iterations.
 *
 * If the DMPC algorithm runs only k_max iterations per timestep,
 * the resulting suboptimality may still preserve stability if
 * the initial warm-start is sufficiently good.
 *
 * This function computes the bound on suboptimality that still
 * guarantees descent of the Lyapunov function.
 *
 * Reference: Pannocchia, Rawlings, Wright (2011),
 * "Conditions under which suboptimal MPC is inherently robust",
 * Systems & Control Letters.
 */
double dmpc_suboptimality_stability_margin(
                     const DmpcMatrix* A, const DmpcMatrix* B,
                     const DmpcMatrix* Q, const DmpcMatrix* R,
                     const DmpcMatrix* P, int horizon);

/**
 * Tube-based DMPC: compute the cross-section of the robust
 * positively invariant (RPI) tube that bounds the deviation
 * between actual and nominal trajectories.
 *
 * The tube radius r satisfies: r >= (I - A_K)^{-1} * w_max
 * where w_max is the maximum one-step deviation.
 */
DmpcMatrix* dmpc_compute_tube_radius(const DmpcMatrix* A_K,
                                       const DmpcMatrix* w_bound,
                                       double rho);

/** Check if the tube constraint is satisfied */
bool dmpc_check_tube_constraint(const DmpcMatrix* x_nominal,
                                  const DmpcMatrix* x_actual,
                                  const DmpcMatrix* tube_radius);

#endif /* DMPC_STABILITY_H */
