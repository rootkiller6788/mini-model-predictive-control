/**
 * @file    empc_core.h
 * @brief   Core Economic Model Predictive Control definitions and data structures
 *
 * Economic MPC (EMPC) differs from tracking MPC in that the stage cost
 * is an economic objective (e.g., profit, yield, energy consumption)
 * rather than a tracking penalty. This changes fundamental properties:
 * stability requires dissipativity, and the optimal steady-state is
 * not necessarily the origin.
 *
 * References:
 *   - Rawlings, Mayne, Diehl (2017). Model Predictive Control. Nob Hill.
 *   - Angeli, Amrit, Rawlings (2012). "On Average Performance and Stability
 *     of Economic Model Predictive Control." IEEE TAC 57(7):1615-1626.
 *   - Grune, Stieler (2014). "Asymptotic Stability and Transient Optimality
 *     of Economic MPC without Terminal Conditions." Automatica 50(8):2067-2075.
 *   - Ellis, Durand, Christofides (2014). Economic Model Predictive Control.
 *     Journal of Process Control 24(8):1156-1178.
 *
 * Course mappings:
 *   - MIT 6.241J / 16.323: Dynamic Systems and Optimal Control
 *   - Stanford AA203: Optimal and Learning-Based Control
 *   - Berkeley EE C220: Introduction to Control and Optimization
 *   - CMU 24-677: Nonlinear Control
 *   - Princeton MAE 546: Optimal Control and Estimation
 *   - Caltech CDS 110: Introduction to Control
 *   - Cambridge 4F3: Predictive Control
 *   - Oxford B4: Model Predictive Control
 *   - ETH 227-0220: Model Predictive Control
 */

#ifndef EMPC_CORE_H
#define EMPC_CORE_H

#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

#define EMPC_MAX_STATE_DIM       20
#define EMPC_MAX_INPUT_DIM       10
#define EMPC_MAX_OUTPUT_DIM      10
#define EMPC_MAX_HORIZON         200
#define EMPC_MAX_CONSTRAINTS     100
#define EMPC_MAX_ITERATIONS      5000
#define EMPC_EPSILON             1e-8
#define EMPC_VERY_SMALL          1e-12

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    int     dim;
    double  data[EMPC_MAX_STATE_DIM];
} EMPCState;

typedef struct {
    int     dim;
    double  data[EMPC_MAX_INPUT_DIM];
} EMPCInput;

typedef struct {
    int     dim;
    double  data[EMPC_MAX_OUTPUT_DIM];
} EMPCOutput;

typedef struct {
    EMPCState   x;
    EMPCInput   u;
    EMPCOutput  y;
    double      economic_cost;
} EMPCSteadyState;

typedef double (*EMPCStageCostFunc)(const double *x, const double *u, void *params);
typedef double (*EMPCTerminalCostFunc)(const double *x, void *params);
typedef int (*EMPCDynamicsFunc)(const double *x, const double *u, double *x_next, void *params);
typedef int (*EMPCOutputFunc)(const double *x, const double *u, double *y, void *params);
typedef int (*EMPCConstraintFunc)(const double *x, const double *u, double *g_out, int *n_g, void *params);

typedef struct {
    int     nx, nu, ny, N;
    EMPCDynamicsFunc      dynamics;
    void                 *dynamics_params;
    EMPCOutputFunc        output_func;
    void                 *output_params;
    EMPCStageCostFunc     stage_cost;
    void                 *stage_cost_params;
    EMPCTerminalCostFunc  terminal_cost;
    void                 *terminal_cost_params;
    EMPCConstraintFunc    constraints;
    void                 *constraint_params;
    double   u_min[EMPC_MAX_INPUT_DIM];
    double   u_max[EMPC_MAX_INPUT_DIM];
    double   x_min[EMPC_MAX_STATE_DIM];
    double   x_max[EMPC_MAX_STATE_DIM];
    double   dt;
    double   tol_opt;
    double   tol_feas;
    int      max_iter;
    int      use_terminal_cost;
    int      use_terminal_constraint;
    int      discrete_time;
} EMPCProblem;

typedef enum {
    EMPC_SOLVER_SQP           = 0,
    EMPC_SOLVER_IP            = 1,
    EMPC_SOLVER_GRADIENT      = 2,
    EMPC_SOLVER_FIRST_ORDER   = 3,
    EMPC_SOLVER_DIRECT_GRAD   = 4,
    EMPC_SOLVER_ACTIVE_SET    = 5
} EMPCSolverType;

typedef enum {
    EMPC_MODE_STANDARD        = 0,
    EMPC_MODE_TRACKING        = 1,
    EMPC_MODE_DISSIPATIVE     = 2,
    EMPC_MODE_SELF_TUNABLE    = 3,
    EMPC_MODE_DISTRIBUTED     = 4
} EMPCMode;

typedef enum {
    EMPC_CONV_STEADY_STATE    = 0,
    EMPC_CONV_PERIODIC        = 1,
    EMPC_CONV_DIVERGED        = 2,
    EMPC_CONV_NOT_YET         = 3,
    EMPC_CONV_CYCLIC          = 4
} EMPCConvergenceStatus;

typedef struct {
    EMPCSolverType   solver_type;
    int              N, nx, nu;
    double          *z;
    double          *lambda;
    double          *mu;
    double           obj_value;
    double           obj_gradient[EMPC_MAX_HORIZON * (EMPC_MAX_STATE_DIM + EMPC_MAX_INPUT_DIM)];
    double           primal_residual;
    double           dual_residual;
    double           feasibility_gap;
    int              iteration;
    double           step_size;
    int              converged;
    double          *warm_start_z;
    double          *warm_start_lambda;
    double           merit_old;
    double           merit_new;
    double          *hessian_approx;
    double          *search_direction;
    double          *work_vector1;
    double          *work_vector2;
} EMPCSolverState;

typedef struct {
    int     max_sim_steps;
    double  sim_time;
    int     log_trajectory;
    int     verbose;
    double  early_termination_tol;
} EMPCSimConfig;

typedef struct {
    int         num_steps;
    int         allocated_steps;
    double     *time;
    double     *state_trajectory;
    double     *input_trajectory;
    double     *cost_trajectory;
    double     *economic_performance;
    EMPCConvergenceStatus conv_status;
    double      final_steady_state_cost;
} EMPCTrajectory;

/* Core API */
void empc_problem_init(EMPCProblem *prob);
int empc_problem_set_dims(EMPCProblem *prob, int nx, int nu, int ny, int N);
int empc_problem_set_dynamics(EMPCProblem *prob, EMPCDynamicsFunc f, void *params);
int empc_problem_set_stage_cost(EMPCProblem *prob, EMPCStageCostFunc l, void *params);
int empc_problem_set_terminal_cost(EMPCProblem *prob, EMPCTerminalCostFunc Vf, void *params);
int empc_problem_set_output(EMPCProblem *prob, EMPCOutputFunc h, void *params);
int empc_problem_set_state_bounds(EMPCProblem *prob, const double *x_min, const double *x_max);
int empc_problem_set_input_bounds(EMPCProblem *prob, const double *u_min, const double *u_max);
int empc_problem_set_constraints(EMPCProblem *prob, EMPCConstraintFunc g, void *params);
int empc_problem_set_sample_time(EMPCProblem *prob, double dt);
int empc_problem_validate(const EMPCProblem *prob);
void empc_problem_print(const EMPCProblem *prob);

int empc_solver_init(EMPCSolverState *solver, const EMPCProblem *prob, EMPCSolverType type);
int empc_solve(EMPCSolverState *solver, const EMPCProblem *prob, const EMPCState *x0, EMPCInput *u_opt, double *opt_cost);
void empc_solver_free(EMPCSolverState *solver);

int empc_trajectory_init(EMPCTrajectory *traj, int max_steps);
int empc_run_closed_loop(const EMPCProblem *prob, EMPCSolverState *solver, EMPCState *x0, EMPCSimConfig *config, EMPCTrajectory *traj);
double empc_asymptotic_average(const EMPCTrajectory *traj, int burn_in);
double empc_compute_step_cost(const EMPCProblem *prob, const EMPCState *x, const EMPCInput *u);
void empc_trajectory_free(EMPCTrajectory *traj);

/* Vector operations */
void empc_state_copy(EMPCState *dst, const EMPCState *src);
void empc_state_scale(EMPCState *v, double alpha);
void empc_state_add(EMPCState *dst, const EMPCState *a, const EMPCState *b);
void empc_state_sub(EMPCState *dst, const EMPCState *a, const EMPCState *b);
double empc_state_norm(const EMPCState *v);
double empc_state_dot(const EMPCState *a, const EMPCState *b);

void empc_input_copy(EMPCInput *dst, const EMPCInput *src);
void empc_input_scale(EMPCInput *v, double alpha);
void empc_input_add(EMPCInput *dst, const EMPCInput *a, const EMPCInput *b);
void empc_input_sub(EMPCInput *dst, const EMPCInput *a, const EMPCInput *b);
double empc_input_norm(const EMPCInput *v);
double empc_input_dot(const EMPCInput *a, const EMPCInput *b);
void empc_input_clamp(EMPCInput *u, const EMPCInput *lb, const EMPCInput *ub);

/* Matrix operations */
void empc_mat_vec_mul(const double *A, const double *x, double *y, int m, int n);
void empc_mat_mul(const double *A, const double *B, double *C, int m, int p, int n);
int empc_linear_solve(const double *A, const double *b, double *x, int n);
int empc_cholesky(const double *A, double *L, int n);
void empc_cholesky_solve(const double *L, const double *b, double *x, int n);
int empc_lyapunov_solve(const double *A, const double *Q, double *P, int n);
int empc_eig2(const double *A, double *lr1, double *li1, double *lr2, double *li2);
double empc_quad_form(const double *Q, const double *x, int n);

double empc_clamp(double x, double lo, double hi);
int empc_is_spd(const double *A, int n);
double empc_max_eigenvalue(const double *A, int n, int max_iter);
void empc_mat_print(const char *label, const double *A, int m, int n);

#endif /* EMPC_CORE_H */
