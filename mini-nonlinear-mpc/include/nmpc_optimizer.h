#ifndef NMPC_OPTIMIZER_H
#define NMPC_OPTIMIZER_H

#include "nmpc_core.h"
#include "nmpc_dynamics.h"

/*
 * nmpc_optimizer.h -- SQP and Interior-Point Solvers for NMPC
 *
 * Sequential Quadratic Programming (SQP):
 *   min_{Delta w}  0.5 * Delta w' * H_k * Delta w + grad J_k' * Delta w
 *   s.t.           c_k + grad c_k' * Delta w = 0    (linearized dynamics)
 *                  g_k + grad g_k' * Delta w <= 0   (linearized constraints)
 *
 * Ref: Nocedal & Wright -- Numerical Optimization (2006)
 *      Diehl et al. -- Real-Time Iteration Scheme (2002)
 */

/* --- QP Solver Types --- */
typedef enum {
    QP_SOLVER_ACTIVE_SET = 0,
    QP_SOLVER_INTERIOR_POINT = 1,
    QP_SOLVER_PROJECTED_GRADIENT = 2,
    QP_SOLVER_ADMM = 3
} QPSolverType;

/* --- QP Subproblem --- */
typedef struct {
    int nv;           /* number of variables */
    int neq;          /* number of equality constraints */
    int nineq;        /* number of inequality constraints */
    double* H;        /* Hessian [nv*nv] */
    double* g;        /* gradient [nv] */
    double* A;        /* equality Jacobian [neq*nv] */
    double* b;        /* equality RHS [neq] */
    double* C;        /* inequality Jacobian [nineq*nv] */
    double* d_lb;     /* inequality lower bound [nineq] */
    double* d_ub;     /* inequality upper bound [nineq] */
    double* x_lb;     /* variable lower bound [nv] */
    double* x_ub;     /* variable upper bound [nv] */
} QPProblem;

typedef struct {
    double* x;         /* primal solution [nv] */
    double* lambda_eq; /* equality multipliers [neq] */
    double* lambda_ineq; /* inequality multipliers [nineq] */
    double obj_value;
    int iterations;
    bool converged;
    int exit_flag;
} QPSolution;

/* --- SQP Configuration --- */
typedef struct {
    QPSolverType qp_solver;
    int max_iterations;
    int max_qp_iterations;
    double tol_opt;
    double tol_feas;
    double tol_comp;
    double sigma;           /* merit function penalty parameter */
    double rho;             /* step size reduction factor */
    double tau;             /* line search sufficient decrease */
    double epsilon;         /* Hessian regularization */
    bool use_gauss_newton;  /* Gauss-Newton vs exact Hessian */
    bool watchdog;          /* watchdog line search */
    int watchdog_iters;
} SQPConfig;

/* --- SQP Workspace --- */
typedef struct {
    SQPConfig config;
    QPProblem qp;
    QPSolution qp_sol;
    double* w;           /* current primal iterate [nv] */
    double* w_prev;      /* previous primal iterate [nv] */
    double* p;           /* search direction [nv] */
    double* grad;        /* objective gradient [nv] */
    double* lag_grad;    /* Lagrangian gradient [nv] */
    double* constr_val;  /* constraint values [neq+nineq] */
    double* merit_grad;  /* merit function gradient [nv] */
    double obj_value;
    double constr_violation;
    double merit_value;
    int iterations;
    bool converged;
    int exit_flag;
} SQPSolver;

/* --- QP Solver API --- */
QPProblem* qp_problem_create(int nv, int neq, int nineq);
void qp_problem_free(QPProblem* qp);
QPSolution* qp_solution_create(int nv, int neq, int nineq);
void qp_solution_free(QPSolution* sol);

int qp_solve_active_set(const QPProblem* qp, QPSolution* sol,
    int max_iter, double tol_opt, double tol_feas);
int qp_solve_interior_point(const QPProblem* qp, QPSolution* sol,
    int max_iter, double tol_opt, double tol_feas, double tol_comp);
int qp_solve_projected_gradient(const QPProblem* qp, QPSolution* sol,
    int max_iter, double tol_opt, double tol_feas);
int qp_solve(const QPProblem* qp, QPSolution* sol,
    QPSolverType method, int max_iter, double tol_opt,
    double tol_feas, double tol_comp);

/* --- SQP Solver API --- */
SQPSolver* sqp_solver_create(void);
void sqp_solver_free(SQPSolver* solver);

void sqp_set_config(SQPSolver* solver, const SQPConfig* config);
int sqp_solve(SQPSolver* solver,
    double (*objective)(const double* w, void* user_data),
    void (*objective_gradient)(const double* w, double* grad, void* user_data),
    void (*constraints)(const double* w, double* c, void* user_data),
    void (*constraint_jacobian)(const double* w, double* J, void* user_data),
    void (*hessian_lagrangian)(const double* w, const double* lambda,
        double* H, void* user_data),
    int nv, int nc,
    const double* x_lb, const double* x_ub,
    const double* c_lb, const double* c_ub,
    double* w0, void* user_data);

double sqp_merit_function(const SQPSolver* solver);

/* --- Line Search --- */
typedef enum {
    LINE_SEARCH_ARMIJO = 0,
    LINE_SEARCH_WOLFE = 1,
    LINE_SEARCH_STRONG_WOLFE = 2,
    LINE_SEARCH_BACKTRACKING = 3
} LineSearchType;

double nmpc_line_search(void (*func)(const double*, double*, void*),
    double (*merit)(const double*, void*),
    const double* x, const double* p, int n, void* user_data,
    LineSearchType method, double alpha_max, double c1, double c2,
    double rho, int max_iter);

/* --- NMPC-specific SQP Interface --- */
int nmpc_sqp_solve(NMPCProblem* prob, NMPCSolution* sol,
    const double* x0, const double* U_init);

void nmpc_build_qp_from_ocp(const NMPCProblem* prob,
    const double* X, const double* U, const double* lambda,
    QPProblem* qp);

/* --- Barrier / Interior-Point for NMPC --- */
typedef struct {
    double mu;            /* barrier parameter */
    double mu_min;        /* minimum barrier parameter */
    double mu_decay;      /* barrier parameter decay factor */
    double mu_linear;     /* linear update factor */
    double tol_feas;
    double tol_opt;
    int max_outer_iter;
    int max_inner_iter;
} BarrierConfig;

int nmpc_barrier_solve(NMPCProblem* prob, NMPCSolution* sol,
    const double* x0, const double* U_init,
    const BarrierConfig* barrier_config);

/* --- Sensitivity-based Update --- */
void nmpc_update_solution_by_sensitivity(NMPCProblem* prob, NMPCSolution* sol,
    const double* x0_new, const double* x0_old);

/* --- Condensing (eliminate states from QP) --- */
void nmpc_condense_qp(const NMPCProblem* prob,
    const double* A_seq, const double* B_seq,
    const double* Q_seq, const double* R_seq,
    double* H_condensed, double* g_condensed);

#endif /* NMPC_OPTIMIZER_H */
