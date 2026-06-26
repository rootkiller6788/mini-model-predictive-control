/**
 * @file tube_mpc_sets.h
 * @brief Set-Theoretic Operations for Tube MPC — L3 Mathematical Structures
 *
 * Knowledge coverage:
 *   L3: Minkowski sum, Pontryagin difference, support function, polytope
 *       conversion (H↔V), projection, affine transformation of polytopes
 *   L4: RPI set computation, contractivity verification, mRPI approximation
 *   L5: Constraint tightening algorithms, support function methods
 *
 * References:
 *   Blanchini, F. & Miani, S. (2008). "Set-Theoretic Methods in Control."
 *   Birkhäuser. Chapters 3-5.
 *
 *   Kolmanovsky, I. & Gilbert, E. G. (1998). "Theory and computation of
 *   disturbance invariant sets for discrete-time linear systems."
 *   Mathematical Problems in Engineering, 4(4):317-367.
 *
 *   Raković, S. V. et al. (2005). "Invariant approximations of the minimal
 *   robust positively invariant set." IEEE TAC, 50(3):406-410.
 *
 * Nine-school course alignment:
 *   MIT 6.832 — Set-theoretic methods
 *   Stanford AA203 — Constraint tightening
 *   Berkeley EE222 — Invariant sets
 *   CMU 18-879 — Polytope operations for MPC
 *   Princeton MAE 566 — Set invariance
 *   Caltech CDS212 — Reachable set computation
 *   Cambridge 4F3 — Constraint handling
 *   Oxford B4 — Robust constraints
 *   ETH 227-0216 — Polyhedral computations
 */

#ifndef TUBE_MPC_SETS_H
#define TUBE_MPC_SETS_H

#include "tube_mpc_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * L3: Polytope Operations
 * ========================================================================= */

/**
 * @brief Compute the support function of a polytope.
 *
 * h_P(η) = max_{x ∈ P} η^T x
 *
 * For H-polytope P = {x | H x ≤ h}, solved via LP:
 *   maximize η^T x  subject to  H x ≤ h
 *
 * @param P    Polytope in H-rep
 * @param eta  Direction vector (nx)
 * @return Support function value h_P(η)
 */
double support_function(const PolytopeH *P, const double *eta);

/**
 * @brief Compute the support function for a V-polytope.
 *
 * h_P(η) = max_{i=1..nv} η^T v_i
 *
 * @param P    Polytope in V-rep
 * @param eta  Direction vector (nx)
 * @return Support function value
 */
double support_function_v(const PolytopeV *P, const double *eta);

/**
 * @brief Minkowski sum of two H-polytopes (outer approximation).
 *
 * P ⊕ Q = {p + q | p ∈ P, q ∈ Q}
 *
 * For H-polytopes, exact Minkowski sum is generally NP-hard for V-rep
 * output. This implementation computes an outer H-approximation:
 *   h_{P⊕Q}(η) = h_P(η) + h_Q(η)
 *
 * Computed via sum of support functions over a set of direction vectors.
 *
 * @param P         First polytope (H-rep)
 * @param Q         Second polytope (H-rep)
 * @param ndirs     Number of direction vectors for approximation
 * @param result    Output polytope (H-rep, allocated by caller)
 * @return 0 on success, -1 on failure
 */
int minkowski_sum_h(const PolytopeH *P, const PolytopeH *Q,
                     int ndirs, PolytopeH *result);

/**
 * @brief Minkowski sum of two V-polytopes.
 *
 * P ⊕ Q = conv{ v_i + w_j | v_i ∈ vert(P), w_j ∈ vert(Q) }
 *
 * This is exact: the vertices of P⊕Q are all pairwise sums,
 * then the convex hull is taken (redundant interior points removed).
 *
 * @param P         First polytope (V-rep)
 * @param Q         Second polytope (V-rep)
 * @param result    Output polytope (V-rep, allocated by caller)
 * @return 0 on success, -1 on failure
 */
int minkowski_sum_v(const PolytopeV *P, const PolytopeV *Q,
                     PolytopeV *result);

/**
 * @brief Pontryagin difference (erosion) of two H-polytopes.
 *
 * P ⊖ Q = {x | x + q ∈ P for all q ∈ Q}
 *
 * For H-polytope P = {x | H_i^T x ≤ h_i}, the Pontryagin difference is:
 *   P ⊖ Q = {x | H_i^T x ≤ h_i - h_Q(H_i)  for all i}
 *
 * where h_Q(η) is the support function of Q in direction η.
 * This is exact for H-polytope output.
 *
 * @param P         Original polytope (H-rep)
 * @param Q         Set to subtract (H-rep or V-rep)
 * @param use_vrep  If 1, treat Q as V-polytope for support function
 * @param result    Output polytope (H-rep, allocated by caller)
 * @return 0 on success, 1 if result is empty, -1 on error
 */
int pontryagin_difference(const PolytopeH *P, const PolytopeH *Q,
                           int use_vrep, PolytopeH *result);

/**
 * @brief Pontryagin difference using V-rep for Q.
 *
 * h_Q(η) = max_{v ∈ vert(Q)} η^T v
 *
 * @param P         Original polytope (H-rep)
 * @param Q         Set to subtract (V-rep)
 * @param result    Output polytope (H-rep)
 * @return 0 on success, 1 if empty, -1 on error
 */
int pontryagin_diff_v(const PolytopeH *P, const PolytopeV *Q,
                       PolytopeH *result);

/**
 * @brief Convert H-representation polytope to V-representation.
 *
 * Vertex enumeration via double-description method (Fukuda 1996).
 * Complexity: O(nv * nh * nx), where nv = O(nh^{⌊nx/2⌋}).
 *
 * @param P_h     Input polytope (H-rep)
 * @param P_v     Output polytope (V-rep, allocated by caller)
 * @return 0 on success, -1 on failure/unbounded
 */
int polytope_h_to_v(const PolytopeH *P_h, PolytopeV *P_v);

/**
 * @brief Convert V-representation polytope to H-representation.
 *
 * Convex hull computation via gift-wrapping or quickhull algorithm.
 * For low dimensions (nx ≤ 8), uses direct facet enumeration.
 *
 * @param P_v     Input polytope (V-rep)
 * @param P_h     Output polytope (H-rep, allocated by caller)
 * @return 0 on success, -1 on failure
 */
int polytope_v_to_h(const PolytopeV *P_v, PolytopeH *P_h);

/**
 * @brief Support function of Minkowski sum via support function addition.
 *
 * h_{P⊕Q}(η) = h_P(η) + h_Q(η)
 *
 * This follows from the definition of Minkowski sum:
 *   max_{p∈P, q∈Q} η^T(p+q) = max_{p∈P} η^T p + max_{q∈Q} η^T q
 *
 * @param P   First set (as support function)
 * @param Q   Second set (as support function)
 * @param eta Direction
 * @param nx  Dimension
 * @return Support function of Minkowski sum
 */
double support_minkowski_sum(const double *P_verts, int nv_P,
                              const double *Q_verts, int nv_Q,
                              const double *eta, int nx);

/**
 * @brief Project a polytope onto a subspace.
 *
 * Given P ⊂ R^{nx}, project onto first k coordinates:
 *   π_k(P) = {(x_1,...,x_k) | ∃ x_{k+1},...,x_{nx} s.t. x ∈ P}
 *
 * Uses Fourier-Motzkin elimination for H-polytopes.
 *
 * @param P      Input polytope (H-rep)
 * @param k      Dimension of projected subspace (k ≤ nx)
 * @param result Output polytope (H-rep, allocated)
 * @return 0 on success, -1 on error
 */
int polytope_project(const PolytopeH *P, int k, PolytopeH *result);

/**
 * @brief Check if point x is contained in polytope P.
 *
 * For H-rep: H*x ≤ h (all inequalities satisfied within tolerance)
 * For V-rep: x = Σ λ_i v_i, Σ λ_i = 1, λ_i ≥ 0 (via LP)
 *
 * @param P      Polytope (H-rep or V-rep)
 * @param x      Point to test (nx)
 * @param tol    Feasibility tolerance
 * @return 1 if x ∈ P, 0 otherwise
 */
int polytope_contains_point(const PolytopeH *P, const double *x, double tol);

/**
 * @brief Compute the Chebyshev center of a polytope.
 *
 * Maximizes the radius of the largest ball inscribed in P = {x | H x ≤ h}.
 * Solved via LP: maximize r subject to H_i^T x_c + r||H_i|| ≤ h_i
 *
 * @param P       Polytope (H-rep)
 * @param center  Output center point (nx)
 * @param radius  Output Chebyshev radius
 * @return 0 on success, 1 if empty polytope, -1 on error
 */
int polytope_chebyshev_center(const PolytopeH *P, double *center, double *radius);

/**
 * @brief Scale a polytope by scalar alpha about the origin.
 *
 * αP = {α x | x ∈ P}
 *
 * For H-rep: H x ≤ h → H x ≤ α·h (if α ≥ 0).
 *
 * @param P      Input polytope (H-rep)
 * @param alpha  Scaling factor
 * @param result Output scaled polytope
 * @return 0 on success
 */
int polytope_scale(const PolytopeH *P, double alpha, PolytopeH *result);

/**
 * @brief Affine transformation of a polytope.
 *
 * T(P) = {A x + b | x ∈ P}
 *
 * @param P      Input polytope
 * @param A      Transformation matrix
 * @param b      Translation vector
 * @param result Output polytope
 * @return 0 on success
 */
int polytope_affine(const PolytopeH *P, const double *A,
                     const double *b, PolytopeH *result);

/**
 * @brief Compute the outer ε-approximation of A_K W (one-step reachable set).
 *
 * Given polytope W, compute:
 *   A_K W = {A_K w | w in W}
 *
 * For H-rep W = {w | H_w w ≤ h_w}, the image is:
 *   A_K W = {x | H_w A_K^{-1} x ≤ h_w}  (if A_K invertible)
 *
 * @param A_K      Closed-loop matrix (nx x nx)
 * @param W_h      Disturbance set (H-rep)
 * @param nx       State dimension
 * @param result   Output set (H-rep)
 * @return 0 on success
 */
int reachable_set_one_step(const double *A_K, const PolytopeH *W_h,
                            int nx, PolytopeH *result);

/* =========================================================================
 * L4: RPI Set Computation and Verification
 * ========================================================================= */

/**
 * @brief Compute the minimal RPI (mRPI) set via finite sum and truncation.
 *
 * Algorithm (Raković et al., 2005):
 *   F_s = ⊕_{i=0}^{s-1} A_K^i W
 *
 * Termination: A_K^s W ⊆ ε·F_s  (contractivity condition)
 *
 * The ε-outer approximation is:
 *   F(α,s) = (1-α)^{-1} F_s, where α = ρ(A_K) < 1
 *
 * @param A_K      Schur-stable closed-loop matrix (nx x nx)
 * @param W        Disturbance set (H-rep)
 * @param nx       State dimension
 * @param epsilon  Approximation tolerance
 * @param mrpi     Output mRPI approximation (pre-allocated)
 * @return 0 on success, -1 if A_K not Schur
 */
int compute_minimal_rpi(const double *A_K, const PolytopeH *W,
                         int nx, double epsilon, MinimalRPI *mrpi);

/**
 * @brief Verify if a candidate set S is robust positively invariant.
 *
 * Checks: A_K S ⊕ W ⊆ S
 *
 * Equivalent to verifying for each halfspace {x | H_i^T x ≤ h_i} of S:
 *   max_{x∈S} H_i^T A_K x + max_{w∈W} H_i^T w ≤ h_i
 *
 * i.e., h_S(H_i^T A_K) + h_W(H_i) ≤ h_i
 *
 * @param A_K    Closed-loop matrix (nx x nx)
 * @param W      Disturbance set (H-rep)
 * @param S      Candidate RPI set (H-rep)
 * @param nx     State dimension
 * @param tol    Verification tolerance
 * @return 1 if RPI verified, 0 otherwise
 */
int verify_rpi(const double *A_K, const PolytopeH *W,
                const PolytopeH *S, int nx, double tol);

/**
 * @brief Compute an outer RPI set via the finite-horizon method.
 *
 * Starting from a candidate set X0, iterate:
 *   X_{k+1} = conv( X_k ∪ (A_K X_k ⊕ W) )
 *
 * until X_{k+1} ⊆ X_k (within tolerance).
 *
 * @param A_K    Closed-loop matrix
 * @param W      Disturbance set
 * @param X0     Initial bounding set
 * @param nx     State dimension
 * @param max_iter Maximum iterations
 * @param tol    Convergence tolerance
 * @param rpi    Output RPI set (allocated by caller)
 * @return Number of iterations, -1 if not converged
 */
int compute_rpi_iterative(const double *A_K, const PolytopeH *W,
                           const PolytopeH *X0, int nx,
                           int max_iter, double tol, RPISet *rpi);

/**
 * @brief Compute invariant set via ultimate boundedness.
 *
 * For Schur-stable A_K, the set:
 *   S(ε) = {x | V(x) ≤ c}  where V(x) = x^T P x
 *
 * is RPI if c is chosen appropriately. P solves the Lyapunov equation:
 *   A_K^T P A_K - P = -Q
 *
 * @param A_K    Closed-loop matrix
 * @param W      Disturbance set
 * @param Q      Lyapunov equation RHS (SPD)
 * @param nx     State dimension
 * @param rpi    Output RPI set (ellipsoid inner, polytope outer)
 * @return 0 on success
 */
int compute_rpi_lyapunov(const double *A_K, const PolytopeH *W,
                          const double *Q, int nx, RPISet *rpi);

/* =========================================================================
 * L5: Constraint Tightening for Tube MPC
 * ========================================================================= */

/**
 * @brief Tighten state constraints using the RPI tube.
 *
 * Z_tight = X ⊖ F  (Pontryagin difference)
 *
 * where X = {x | H_x x ≤ h_x} is the original state constraint,
 * and F = {f | H_f f ≤ h_f} is the tube cross-section (RPI set).
 *
 * The tightened constraint ensures:
 *   z ∈ Z_tight  ⇒  z ⊕ F ⊆ X
 *
 * i.e., all actual states x = z + f (f ∈ F) satisfy the constraint.
 *
 * @param H_x       Original constraint matrix (ncx x nx)
 * @param h_x       Original constraint bounds (ncx)
 * @param ncx       Number of state constraints
 * @param H_u       Original input constraint matrix (ncu x nu)
 * @param h_u       Original input constraint bounds (ncu)
 * @param ncu       Number of input constraints
 * @param tube_S    Tube cross-section (RPI set, H-rep)
 * @param K_anc     Ancillary controller gain (nu x nx)
 * @param H_z_out   Tightened state constraint output
 * @param h_z_out   Tightened state bound output
 * @param H_u_out   Tightened input constraint output
 * @param h_u_out   Tightened input bound output
 * @return 0 on success, 1 if tightened set is empty, -1 on error
 */
int tube_mpc_tighten_constraints(const double *H_x, const double *h_x,
                                  int ncx,
                                  const double *H_u, const double *h_u,
                                  int ncu,
                                  const PolytopeH *tube_S,
                                  const double *K_anc,
                                  double *H_z_out, double *h_z_out,
                                  double *H_u_out, double *h_u_out);

/**
 * @brief Tighten a single constraint using support function.
 *
 * For h_i^T x ≤ h_i:
 *   tightened: h_i^T z ≤ h_i - h_F(h_i)
 *
 * where h_F(η) = max_{f ∈ F} η^T f is the support function.
 *
 * @param constraint_normal  Normal vector h_i (nx)
 * @param constraint_bound   Bound h_i
 * @param F_verts            Vertices of F (nv_F x nx)
 * @param nv_F               Number of vertices of F
 * @param nx                 Dimension
 * @return Tightened bound, or -inf if constraint becomes vacuous
 */
double tighten_single_constraint(const double *constraint_normal,
                                  double constraint_bound,
                                  const double *F_verts,
                                  int nv_F, int nx);

#ifdef __cplusplus
}
#endif

#endif /* TUBE_MPC_SETS_H */
