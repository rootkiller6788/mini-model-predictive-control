#ifndef DMPC_CORE_H
#define DMPC_CORE_H
#include <stdbool.h>
#include <stddef.h>

/* ==============================================================
 * Distributed Model Predictive Control — Core Definitions
 *
 * Based on:
 *   Rawlings, Mayne, Diehl (2017): "Model Predictive Control:
 *     Theory, Computation, and Design", 2nd ed. Nob Hill.
 *   Scattolini (2009): "Architectures for distributed and
 *     hierarchical Model Predictive Control – A review", JPC.
 *   Maestre, Negenborn (2014): "Distributed Model Predictive
 *     Control Made Easy", Springer.
 *   Boyd et al. (2011): "Distributed Optimization and Statistical
 *     Learning via ADMM", Foundations & Trends in ML.
 *
 * Each agent i solves a local MPC problem:
 *   min_{x_i,u_i} sum_{t=0}^{N-1} [x_i(t)'Q_i x_i(t) + u_i(t)'R_i u_i(t)]
 *                 + x_i(N)'P_i x_i(N)
 *   s.t.  x_i(0) = x_i^current
 *         x_i(t+1) = A_i x_i(t) + B_i u_i(t) + sum_{j in N_i} W_ij x_j(t)
 *         x_i(t) in X_i,  u_i(t) in U_i
 *         coupling constraints with neighbors
 *
 * Companion source: dmpc_core.c
 * ============================================================== */

/* Constants */
#define DMPC_EPSILON       1e-12
#define DMPC_PI            3.14159265358979323846
#define DMPC_MAX_AGENTS    64
#define DMPC_MAX_NEIGHBORS 16
#define DMPC_MAX_HORIZON   32
#define DMPC_MAX_STATE     8
#define DMPC_MAX_INPUT     16
#define DMPC_MAX_ITER      500
#define DMPC_ADMM_RHO      1.0
#define DMPC_IDENTITY_THRESH 1e-8

/* ── Linear Algebra Primitives ─────────────────────────── */

/** Dense matrix, row-major storage */
typedef struct {
    double* data;
    int     rows, cols;
    int     capacity;
} DmpcMatrix;

/** Complex number for eigenvalue analysis */
typedef struct {
    double re, im;
} DmpcComplex;

/** Eigenvalue decomposition result */
typedef struct {
    DmpcComplex* values;
    DmpcMatrix*  vectors;
    int          n;
} DmpcEigen;

/* ── DMPC Agent Definition ─────────────────────────────── */

/**
 * Subsystem dynamics:
 *   x_i(t+1) = A_i * x_i(t) + B_i * u_i(t) + sum_j W_ij * x_j(t)
 *
 * Note: W_ij expresses how agent j's state affects agent i.
 * If no coupling, W_ij = 0.
 */
typedef struct {
    /* System matrices */
    DmpcMatrix* A;     /* n_i x n_i  state transition */
    DmpcMatrix* B;     /* n_i x m_i  input-to-state */
    DmpcMatrix* C;     /* p_i x n_i  state-to-output (optional, for output coupling) */
    DmpcMatrix* D;     /* p_i x m_i  feedthrough (optional) */

    /* State dimension n_i, input dimension m_i, output dimension p_i */
    int n;  /* local state dimension */
    int m;  /* local input dimension */
    int p;  /* local output dimension */

    /* Agent identifier */
    int id;

    /* Cost matrices */
    DmpcMatrix* Q;     /* n x n  state cost (positive semi-definite) */
    DmpcMatrix* R;     /* m x m  input cost (positive definite) */
    DmpcMatrix* P;     /* n x n  terminal cost (solution of DARE) */

    /* Constraints */
    DmpcMatrix* x_min; /* n x 1  state lower bounds */
    DmpcMatrix* x_max; /* n x 1  state upper bounds */
    DmpcMatrix* u_min; /* m x 1  input lower bounds */
    DmpcMatrix* u_max; /* m x 1  input upper bounds */

    /* Prediction horizon */
    int N;

    /* Current state */
    DmpcMatrix* x_current; /* n x 1 */

    /* Reference trajectory (for tracking) */
    DmpcMatrix* x_ref;  /* n x (N+1) state reference */
    DmpcMatrix* u_ref;  /* m x N     input reference */

    /* Terminal constraint set (X_f) */
    DmpcMatrix* xf_min;
    DmpcMatrix* xf_max;

    /* Coupling: W_ij for each neighbor j.
     * coupling_weights[k] corresponds to neighbor_ids[k] */
    int         num_neighbors;
    int         neighbor_ids[DMPC_MAX_NEIGHBORS];
    DmpcMatrix* coupling_weights[DMPC_MAX_NEIGHBORS]; /* W_ij, n x n_j */

    /* Consensus variables (used in ADMM-based DMPC) */
    DmpcMatrix* z;      /* local copy of consensus variable */
    DmpcMatrix* lambda; /* Lagrange multiplier for consensus */

} DmpcAgent;

/* ── DMPC Prediction Structure ─────────────────────────── */

/**
 * For each agent, the predicted trajectory over horizon N:
 *   X_i = [x_i(0)', x_i(1)', ..., x_i(N)']'   —  n*(N+1) x 1
 *   U_i = [u_i(0)', u_i(1)', ..., u_i(N-1)']'  —  m*N x 1
 */
typedef struct {
    DmpcMatrix* X;     /* n*(N+1) x 1  predicted state trajectory */
    DmpcMatrix* U;     /* m*N x 1      predicted input trajectory */
    DmpcMatrix* slack; /* slack variables for soft constraints */
    int         horizon;
    double      cost;  /* predicted cost value */
    double      primal_residual;   /* for ADMM convergence check */
    double      dual_residual;
} DmpcPrediction;

/* ── Communication Graph ───────────────────────────────── */

/** Represents the undirected coupling graph among agents.
 *  Edge (i,j) exists if agent i's dynamics depend on agent j's state
 *  or vice versa. */
typedef struct {
    int         num_agents;
    int         adjacency[DMPC_MAX_AGENTS][DMPC_MAX_AGENTS];
    int         degree[DMPC_MAX_AGENTS];
    DmpcMatrix* laplacian;  /* num_agents x num_agents */
    bool        is_connected;
    double      algebraic_connectivity; /* λ_2(L) */
    int         diameter;   /* graph diameter */
} DmpcGraph;

/* ── DMPC Solver Configuration ─────────────────────────── */

typedef enum {
    DMPC_SEQUENTIAL,       /* Gauss-Seidel: agents solve in sequence */
    DMPC_JACOBI,           /* Jacobi: parallel solves, then exchange */
    DMPC_ADMM_CONSENSUS,   /* ADMM-based consensus DMPC */
    DMPC_DUAL_DECOMPOSITION, /* Dual decomposition + subgradient */
    DMPC_ALADIN            /* Augmented Lagrangian + inexact Newton */
} DmpcAlgorithm;

typedef enum {
    DMPC_COUPLING_STATE,   /* coupling through states:   W_ij x_j */
    DMPC_COUPLING_INPUT,   /* coupling through inputs:    shared u */
    DMPC_COUPLING_OUTPUT,  /* coupling through outputs:   shared y */
    DMPC_COUPLING_COST     /* coupling through cost:      shared objective */
} DmpcCouplingType;

typedef struct {
    DmpcAlgorithm    algorithm;
    DmpcCouplingType coupling_type;
    int              max_iterations;     /* per-timestep coordination iterations */
    double           convergence_tol;    /* stopping tolerance for ADMM/dual */
    double           consensus_rho;      /* ADMM penalty parameter */
    double           dual_step_size;     /* step size for dual decomposition */
    bool             use_warm_start;     /* warm-start from previous solution */
    bool             enforce_terminal_constraint;
    bool             use_soft_constraints; /* slack variables for feasibility */
    double           slack_penalty;
    double           sample_time;        /* discrete-time sampling period */
    int              prediction_horizon;
} DmpcConfig;

/* ── Core API ──────────────────────────────────────────── */

/* Matrix operations */
DmpcMatrix* dmpc_mat_create(int rows, int cols);
DmpcMatrix* dmpc_mat_create_from(const double* data, int rows, int cols);
DmpcMatrix* dmpc_mat_clone(const DmpcMatrix* m);
void        dmpc_mat_free(DmpcMatrix* m);
void        dmpc_mat_set(DmpcMatrix* m, int i, int j, double val);
double      dmpc_mat_get(const DmpcMatrix* m, int i, int j);
void        dmpc_mat_set_all(DmpcMatrix* m, const double* data);
void        dmpc_mat_identity(DmpcMatrix* m);
void        dmpc_mat_zero(DmpcMatrix* m);
void        dmpc_mat_copy(DmpcMatrix* dst, const DmpcMatrix* src);
void        dmpc_mat_print(const DmpcMatrix* m, const char* name);
DmpcMatrix* dmpc_mat_add(const DmpcMatrix* a, const DmpcMatrix* b);
DmpcMatrix* dmpc_mat_sub(const DmpcMatrix* a, const DmpcMatrix* b);
DmpcMatrix* dmpc_mat_mul(const DmpcMatrix* a, const DmpcMatrix* b);
DmpcMatrix* dmpc_mat_scalar_mul(const DmpcMatrix* a, double s);
DmpcMatrix* dmpc_mat_transpose(const DmpcMatrix* a);
DmpcMatrix* dmpc_mat_inverse(const DmpcMatrix* a);
DmpcMatrix* dmpc_mat_solve(const DmpcMatrix* A, const DmpcMatrix* b);
double      dmpc_mat_determinant(const DmpcMatrix* a);
double      dmpc_mat_trace(const DmpcMatrix* a);
int         dmpc_mat_rank(const DmpcMatrix* a);
double      dmpc_mat_norm_frobenius(const DmpcMatrix* a);
double      dmpc_mat_norm_induced_2(const DmpcMatrix* a);
double      dmpc_mat_norm_induced_inf(const DmpcMatrix* a);

/* Block diagonal and Kronecker operations */
DmpcMatrix* dmpc_mat_block_diag(const DmpcMatrix** blocks, int n_blocks);
DmpcMatrix* dmpc_mat_kron(const DmpcMatrix* a, const DmpcMatrix* b);

/* Eigenvalue analysis */
DmpcEigen* dmpc_eigen_create(int n);
void       dmpc_eigen_free(DmpcEigen* e);
DmpcEigen* dmpc_mat_eigenvalues(const DmpcMatrix* a);
double     dmpc_mat_spectral_radius(const DmpcMatrix* a);
bool       dmpc_mat_is_schur(const DmpcMatrix* a);
bool       dmpc_mat_is_hurwitz(const DmpcMatrix* a);

/* Agent creation and lifecycle */
DmpcAgent* dmpc_agent_create(int id, int n, int m, int p, int horizon);
void       dmpc_agent_free(DmpcAgent* agent);
void       dmpc_agent_set_dynamics(DmpcAgent* agent,
                                    const double* A_data,
                                    const double* B_data,
                                    const double* C_data);
void       dmpc_agent_set_cost(DmpcAgent* agent,
                                const double* Q_data,
                                const double* R_data);
void       dmpc_agent_set_terminal_cost(DmpcAgent* agent,
                                         const double* P_data);
void       dmpc_agent_set_constraints(DmpcAgent* agent,
                                       const double* x_min, const double* x_max,
                                       const double* u_min, const double* u_max);
void       dmpc_agent_set_current_state(DmpcAgent* agent, const double* x);
void       dmpc_agent_add_neighbor(DmpcAgent* agent, int neighbor_id,
                                    const double* W_data, int n_j);
void       dmpc_agent_set_reference(DmpcAgent* agent,
                                     const double* x_ref, const double* u_ref);

/* Agent prediction (rollout without optimization) */
void       dmpc_agent_rollout(const DmpcAgent* agent,
                               const DmpcMatrix* U_seq,
                               const DmpcMatrix** neighbor_states,
                               DmpcMatrix* X_pred);
double     dmpc_agent_cost(const DmpcAgent* agent,
                            const DmpcMatrix* X, const DmpcMatrix* U);

/* Local dynamics step */
void       dmpc_agent_step(DmpcAgent* agent, const DmpcMatrix* u,
                            const DmpcMatrix** neighbor_x, DmpcMatrix* x_next);

/* Utility functions */
double     dmpc_max(double a, double b);
double     dmpc_min(double a, double b);
bool       dmpc_is_zero(double x);
bool       dmpc_is_equal(double a, double b);

/* Graph operations */
DmpcGraph* dmpc_graph_create(int num_agents);
void       dmpc_graph_free(DmpcGraph* g);
void       dmpc_graph_add_edge(DmpcGraph* g, int i, int j);
void       dmpc_graph_build_laplacian(DmpcGraph* g);
bool       dmpc_graph_is_connected(const DmpcGraph* g);
double     dmpc_graph_algebraic_connectivity(const DmpcGraph* g);
int        dmpc_graph_diameter(const DmpcGraph* g);

/* Configuration */
DmpcConfig dmpc_config_default(void);
void       dmpc_config_print(const DmpcConfig* cfg);

#endif /* DMPC_CORE_H */
