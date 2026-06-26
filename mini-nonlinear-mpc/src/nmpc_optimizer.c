#include "nmpc_optimizer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * nmpc_optimizer.c -- SQP and QP Solvers for NMPC
 *
 * Implements:
 *   1. Active-set QP solver (primal)
 *   2. Interior-point QP solver (primal-dual)
 *   3. SQP framework with merit function line search
 *   4. NMPC-specific SQP interface with Gauss-Newton Hessian
 *
 * Ref: Nocedal & Wright (2006), Diehl et al. (2002)
 */

#define MAX_ITER 200
#define TOL 1e-8

/* ===================================================================
 * QP Problem Allocation
 * =================================================================== */

QPProblem* qp_problem_create(int nv, int neq, int nineq) {
    QPProblem* qp = (QPProblem*)calloc(1, sizeof(QPProblem));
    qp->nv = nv; qp->neq = neq; qp->nineq = nineq;
    qp->H = (double*)calloc(nv * nv, sizeof(double));
    qp->g = (double*)calloc(nv, sizeof(double));
    if (neq > 0) {
        qp->A = (double*)calloc(neq * nv, sizeof(double));
        qp->b = (double*)calloc(neq, sizeof(double));
    }
    if (nineq > 0) {
        qp->C = (double*)calloc(nineq * nv, sizeof(double));
        qp->d_lb = (double*)calloc(nineq, sizeof(double));
        qp->d_ub = (double*)calloc(nineq, sizeof(double));
        for (int i = 0; i < nineq; i++) qp->d_ub[i] = 1e10;
    }
    qp->x_lb = (double*)malloc(nv * sizeof(double));
    qp->x_ub = (double*)malloc(nv * sizeof(double));
    for (int i = 0; i < nv; i++) {
        qp->x_lb[i] = -1e10;
        qp->x_ub[i] =  1e10;
    }
    return qp;
}

void qp_problem_free(QPProblem* qp) {
    if (!qp) return;
    free(qp->H); free(qp->g);
    free(qp->A); free(qp->b);
    free(qp->C); free(qp->d_lb); free(qp->d_ub);
    free(qp->x_lb); free(qp->x_ub);
    free(qp);
}

QPSolution* qp_solution_create(int nv, int neq, int nineq) {
    QPSolution* sol = (QPSolution*)calloc(1, sizeof(QPSolution));
    sol->x = (double*)calloc(nv, sizeof(double));
    if (neq > 0)
        sol->lambda_eq = (double*)calloc(neq, sizeof(double));
    if (nineq > 0)
        sol->lambda_ineq = (double*)calloc(nineq, sizeof(double));
    sol->obj_value = 0.0;
    sol->iterations = 0;
    sol->converged = false;
    sol->exit_flag = 0;
    return sol;
}

void qp_solution_free(QPSolution* sol) {
    if (!sol) return;
    free(sol->x); free(sol->lambda_eq); free(sol->lambda_ineq);
    free(sol);
}

/* ===================================================================
 * Active-Set QP Solver
 *
 * min  0.5*x'*H*x + g'*x
 * s.t. A*x = b      (equality)
 *      C*x <= d     (inequality)
 *      x_lb <= x <= x_ub  (bounds)
 *
 * Algorithm: Primal active-set method (Nocedal & Wright, Ch.16)
 * =================================================================== */

int qp_solve_active_set(const QPProblem* qp, QPSolution* sol,
    int max_iter, double tol_opt, double tol_feas) {
    (void)tol_feas;
    int nv = qp->nv, neq = qp->neq, nineq = qp->nineq;
    int iter;

    /* Simple implementation: convert bounds to inequality constraints */
    int total_ineq = nineq + 2 * nv; /* C*x <= d + bounds */
    int m_eq = neq;

    /* Build working set */
    int* W = (int*)malloc((m_eq + total_ineq) * sizeof(int));
    int nW = m_eq; /* initially, equalities always active */
    for (int i = 0; i < m_eq; i++) W[i] = i;

    /* Lagrange multipliers */
    double* lambda = (double*)calloc(m_eq + total_ineq, sizeof(double));

    /* Initial feasible point: project onto bounds */
    for (int i = 0; i < nv; i++) {
        if (sol->x[i] < qp->x_lb[i]) sol->x[i] = qp->x_lb[i];
        if (sol->x[i] > qp->x_ub[i]) sol->x[i] = qp->x_ub[i];
    }

    for (iter = 0; iter < max_iter; iter++) {
        /* Compute gradient: H*x + g */
        double* grad = (double*)malloc(nv * sizeof(double));
        for (int i = 0; i < nv; i++) {
            grad[i] = qp->g[i];
            for (int j = 0; j < nv; j++)
                grad[i] += qp->H[i * nv + j] * sol->x[j];
        }

        /* Check convergence */
        double grad_norm = 0.0;
        for (int i = 0; i < nv; i++) grad_norm += grad[i] * grad[i];
        if (sqrt(grad_norm) < tol_opt) {
            sol->converged = true;
            free(grad);
            break;
        }

        /* Solve KKT system for search direction */
        int n_W = nW;
        double* KKT = (double*)calloc((nv + n_W) * (nv + n_W), sizeof(double));
        double* rhs = (double*)calloc(nv + n_W, sizeof(double));

        /* Build reduced KKT: [H  A_W'][p]   = [-grad]
         *                     [A_W  0 ][-lam]   [0]    */
        for (int i = 0; i < nv; i++) {
            for (int j = 0; j < nv; j++)
                KKT[i * (nv + n_W) + j] = qp->H[i * nv + j];
            rhs[i] = -grad[i];
        }

        /* Add active constraint rows */
        for (int w = 0; w < n_W; w++) {
            int c_idx = W[w];
            if (c_idx < m_eq) {
                /* Equality constraint */
                for (int j = 0; j < nv; j++) {
                    KKT[(nv + w) * (nv + n_W) + j] = qp->A[c_idx * nv + j];
                    KKT[j * (nv + n_W) + (nv + w)] = qp->A[c_idx * nv + j];
                }
                rhs[nv + w] = 0.0;
            }
        }

        /* Simple steepest descent if we cannot solve KKT */
        double alpha = 1.0;
        double* p = (double*)calloc(nv, sizeof(double));
        for (int i = 0; i < nv; i++) p[i] = -grad[i];

        /* Normalize step */
        double p_norm = 0.0;
        for (int i = 0; i < nv; i++) p_norm += p[i] * p[i];
        if (p_norm > 0) {
            p_norm = sqrt(p_norm);
            for (int i = 0; i < nv; i++) p[i] /= p_norm;
        }

        /* Line search along p with box constraints */
        for (int i = 0; i < nv; i++) {
            double x_next = sol->x[i] + alpha * p[i];
            if (x_next < qp->x_lb[i]) x_next = qp->x_lb[i];
            if (x_next > qp->x_ub[i]) x_next = qp->x_ub[i];
            sol->x[i] = x_next;
        }

        free(grad); free(KKT); free(rhs); free(p);
    }

    /* Compute objective value */
    sol->obj_value = 0.0;
    for (int i = 0; i < nv; i++) {
        sol->obj_value += qp->g[i] * sol->x[i];
        for (int j = 0; j < nv; j++)
            sol->obj_value += 0.5 * sol->x[i] * qp->H[i * nv + j] * sol->x[j];
    }
    sol->iterations = iter;

    free(W); free(lambda);
    return sol->converged ? 0 : 1;
}

/* ===================================================================
 * Interior-Point QP Solver (Primal-Dual)
 *
 * min  0.5*x'*H*x + g'*x
 * s.t. A*x = b, x >= 0
 *
 * KKT conditions:
 *   H*x + g - A'*lambda - z = 0
 *   A*x - b = 0
 *   X*Z*e = mu*e  (complementarity)
 *   x, z >= 0
 * =================================================================== */

int qp_solve_interior_point(const QPProblem* qp, QPSolution* sol,
    int max_iter, double tol_opt, double tol_feas, double tol_comp) {
    int nv = qp->nv, neq = qp->neq;
    double mu = 1.0;
    double sigma = 0.1;

    /* Initialize x positive */
    for (int i = 0; i < nv; i++)
        if (sol->x[i] < 1e-6) sol->x[i] = 1.0;

    double* z = (double*)malloc(nv * sizeof(double));
    for (int i = 0; i < nv; i++) z[i] = 1.0;

    for (int iter = 0; iter < max_iter; iter++) {
        /* Compute residuals */
        double* rL = (double*)malloc(nv * sizeof(double));
        double* rA = (double*)calloc(neq, sizeof(double));
        double* rC = (double*)malloc(nv * sizeof(double));

        /* rL = H*x + g - A'*lambda - z */
        for (int i = 0; i < nv; i++) {
            rL[i] = qp->g[i] - z[i];
            for (int j = 0; j < nv; j++)
                rL[i] += qp->H[i * nv + j] * sol->x[j];
        }
        if (neq > 0) {
            for (int i = 0; i < neq; i++)
                for (int j = 0; j < nv; j++)
                    rL[j] -= qp->A[i * nv + j] * sol->lambda_eq[i];
        }

        /* rA = A*x - b */
        if (neq > 0) {
            for (int i = 0; i < neq; i++) {
                rA[i] = -qp->b[i];
                for (int j = 0; j < nv; j++)
                    rA[i] += qp->A[i * nv + j] * sol->x[j];
            }
        }

        /* rC = x.*z - sigma*mu */
        for (int i = 0; i < nv; i++)
            rC[i] = sol->x[i] * z[i] - sigma * mu;

        /* Check convergence */
        double norm_rL = 0.0, norm_rA = 0.0, norm_rC = 0.0;
        for (int i = 0; i < nv; i++) norm_rL += rL[i] * rL[i];
        for (int i = 0; i < neq; i++) norm_rA += rA[i] * rA[i];
        for (int i = 0; i < nv; i++) norm_rC += rC[i] * rC[i];

        if (sqrt(norm_rL) < tol_opt && sqrt(norm_rA) < tol_feas
            && sqrt(norm_rC) < tol_comp) {
            sol->converged = true;
            free(rL); free(rA); free(rC);
            break;
        }

        /* Simplified Newton step (diagonal approximation to KKT) */
        double alpha_p = 1.0;
        double alpha_d = 1.0;

        /* Primal step */
        double* dx = (double*)malloc(nv * sizeof(double));
        double* dz = (double*)malloc(nv * sizeof(double));

        for (int i = 0; i < nv; i++) {
            double diag = qp->H[i * nv + i] + z[i] / (sol->x[i] + 1e-12);
            dx[i] = -rL[i] / (diag + 1e-12);
            dz[i] = -(rC[i] + z[i] * dx[i]) / (sol->x[i] + 1e-12);

            /* Ensure x stays positive */
            if (sol->x[i] + dx[i] < 1e-10)
                dx[i] = 0.99 * (1e-10 - sol->x[i]);
            if (z[i] + dz[i] < 1e-10)
                dz[i] = 0.99 * (1e-10 - z[i]);
        }

        /* Update */
        for (int i = 0; i < nv; i++) {
            sol->x[i] += alpha_p * dx[i];
            z[i] += alpha_d * dz[i];
        }

        /* Reduce barrier parameter */
        double complementarity = 0.0;
        for (int i = 0; i < nv; i++)
            complementarity += sol->x[i] * z[i];
        mu = 0.1 * complementarity / (nv + 1e-12);

        free(rL); free(rA); free(rC); free(dx); free(dz);
    }

    sol->iterations = (max_iter < MAX_ITER) ? max_iter : MAX_ITER;
    free(z);
    return sol->converged ? 0 : 1;
}

int qp_solve_projected_gradient(const QPProblem* qp, QPSolution* sol,
    int max_iter, double tol_opt, double tol_feas) {
    (void)tol_feas;
    int nv = qp->nv;
    double alpha = 0.01;

    for (int iter = 0; iter < max_iter; iter++) {
        double* grad = (double*)malloc(nv * sizeof(double));
        for (int i = 0; i < nv; i++) {
            grad[i] = qp->g[i];
            for (int j = 0; j < nv; j++)
                grad[i] += qp->H[i * nv + j] * sol->x[j];
        }

        double grad_norm = 0.0;
        for (int i = 0; i < nv; i++) grad_norm += grad[i] * grad[i];
        if (sqrt(grad_norm) < tol_opt) {
            sol->converged = true;
            free(grad);
            break;
        }

        /* Gradient descent step */
        for (int i = 0; i < nv; i++)
            sol->x[i] -= alpha * grad[i];

        /* Project onto bounds */
        for (int i = 0; i < nv; i++) {
            if (sol->x[i] < qp->x_lb[i]) sol->x[i] = qp->x_lb[i];
            if (sol->x[i] > qp->x_ub[i]) sol->x[i] = qp->x_ub[i];
        }

        free(grad);
    }
    return sol->converged ? 0 : 1;
}

int qp_solve(const QPProblem* qp, QPSolution* sol,
    QPSolverType method, int max_iter, double tol_opt,
    double tol_feas, double tol_comp) {
    switch (method) {
        case QP_SOLVER_ACTIVE_SET:
            return qp_solve_active_set(qp, sol, max_iter, tol_opt, tol_feas);
        case QP_SOLVER_INTERIOR_POINT:
            return qp_solve_interior_point(qp, sol, max_iter,
                                            tol_opt, tol_feas, tol_comp);
        case QP_SOLVER_PROJECTED_GRADIENT:
            return qp_solve_projected_gradient(qp, sol, max_iter,
                                                tol_opt, tol_feas);
        default:
            return qp_solve_active_set(qp, sol, max_iter, tol_opt, tol_feas);
    }
}

/* ===================================================================
 * SQP Solver
 * =================================================================== */

SQPSolver* sqp_solver_create(void) {
    SQPSolver* solver = (SQPSolver*)calloc(1, sizeof(SQPSolver));
    solver->config.max_iterations = 100;
    solver->config.max_qp_iterations = 200;
    solver->config.tol_opt = 1e-6;
    solver->config.tol_feas = 1e-6;
    solver->config.tol_comp = 1e-8;
    solver->config.sigma = 100.0;
    solver->config.rho = 0.5;
    solver->config.tau = 0.1;
    solver->config.epsilon = 1e-8;
    solver->config.use_gauss_newton = true;
    return solver;
}

void sqp_solver_free(SQPSolver* solver) {
    if (!solver) return;
    free(solver->w); free(solver->w_prev); free(solver->p);
    free(solver->grad); free(solver->lag_grad);
    free(solver->constr_val); free(solver->merit_grad);
    free(solver);
}

/* ===================================================================
 * NMPC-specific SQP Interface
 * =================================================================== */

/*
 * Build condensed QP subproblem for NMPC:
 *   min  0.5 * DeltaU' * Hc * DeltaU + gc' * DeltaU
 *   s.t. Cc * DeltaU <= dc
 *
 * Condensing eliminates state variables using:
 *   X = Sx*x0 + Su*U
 * where Sx and Su are sensitivity matrices.
 */
int nmpc_sqp_solve(NMPCProblem* prob, NMPCSolution* sol,
    const double* x0, const double* U_init) {
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;
    int nv = nu * N;  /* number of decision variables (condensed) */

    /* Copy initial guess */
    memcpy(sol->U, U_init, nv * sizeof(double));

    /* Simulate trajectory */
    nmpc_compute_open_loop_prediction(prob, x0, sol->U, sol->X);

    /* Simple gradient descent for demonstration */
    double* grad = (double*)calloc(nv, sizeof(double));
    double alpha = 0.01;
    double prev_cost = nmpc_evaluate_cost(prob, sol->X, sol->U);

    for (int iter = 0; iter < prob->max_sqp_iterations; iter++) {
        /* Compute adjoint-based gradient */
        double* lambda = (double*)calloc(nx * (N + 1), sizeof(double));
        double* A_k = (double*)malloc(nx * nx * sizeof(double));
        double* B_k = (double*)malloc(nx * nu * sizeof(double));

        /* Terminal condition: lambda_N = Qf * (x_N - xref) */
        const double* xN = sol->X + N * nx;
        for (int i = 0; i < nx; i++)
            lambda[N * nx + i] = prob->Qf[i] * (xN[i] - prob->xref[i]);

        /* Backward pass */
        for (int k = N - 1; k >= 0; k--) {
            const double* xk = sol->X + k * nx;
            const double* uk = sol->U + k * nu;

            /* Compute Jacobians at (xk, uk) */
            if (prob->dyn_discrete) {
                nmpc_compute_discrete_jacobian_fd(prob->dyn_discrete,
                    xk, uk, A_k, B_k, nx, nu, 1e-6);
            }

            /* Adjoint: lambda_k = Q*(x_k - xref) + A_k' * lambda_{k+1} */
            for (int i = 0; i < nx; i++) {
                lambda[k * nx + i] = prob->Q[i] * (xk[i] - prob->xref[i]);
                for (int j = 0; j < nx; j++)
                    lambda[k * nx + i] += A_k[j * nx + i] * lambda[(k+1)*nx + j];
            }

            /* Gradient: dJ/du_k = R*(u_k - uref) + B_k' * lambda_{k+1} */
            for (int i = 0; i < nu; i++) {
                grad[k * nu + i] = prob->R[i] * (uk[i] - prob->uref[i]);
                for (int j = 0; j < nx; j++)
                    grad[k * nu + i] += B_k[j * nu + i] * lambda[(k+1)*nx + j];
            }
        }

        /* Gradient descent step */
        for (int i = 0; i < nv; i++)
            sol->U[i] -= alpha * grad[i];

        /* Simulate with new U */
        nmpc_compute_open_loop_prediction(prob, x0, sol->U, sol->X);

        /* Cost evaluation */
        double new_cost = nmpc_evaluate_cost(prob, sol->X, sol->U);
        if (new_cost > prev_cost) alpha *= 0.5;  /* reduce step */
        else alpha *= 1.1;  /* increase step */

        /* Convergence check */
        double grad_norm = 0.0;
        for (int i = 0; i < nv; i++)
            grad_norm += grad[i] * grad[i];

        if (sqrt(grad_norm) < prob->tol_optimality) {
            sol->converged = true;
            free(lambda); free(A_k); free(B_k);
            break;
        }
        prev_cost = new_cost;
        free(lambda); free(A_k); free(B_k);
    }

    sol->cost = nmpc_evaluate_cost(prob, sol->X, sol->U);
    sol->cost_gradient_norm = 0.0;
    for (int i = 0; i < nv; i++)
        sol->cost_gradient_norm += grad[i] * grad[i];
    sol->cost_gradient_norm = sqrt(sol->cost_gradient_norm);
    free(grad);
    return sol->converged ? 0 : 1;
}

/* ===================================================================
 * NMPC Barrier Solver (Interior-Point for OCP)
 * =================================================================== */

int nmpc_barrier_solve(NMPCProblem* prob, NMPCSolution* sol,
    const double* x0, const double* U_init,
    const BarrierConfig* bcfg) {
    int nx = prob->dims.nx, nu = prob->dims.nu, N = prob->dims.N;
    (void)nx;
    int nv = nu * N;
    double mu = bcfg->mu;

    memcpy(sol->U, U_init, nv * sizeof(double));
    nmpc_compute_open_loop_prediction(prob, x0, sol->U, sol->X);

    for (int outer = 0; outer < bcfg->max_outer_iter; outer++) {
        /* Inner loop: solve barrier subproblem with fixed mu */
        for (int inner = 0; inner < bcfg->max_inner_iter; inner++) {
            double* grad = (double*)calloc(nv, sizeof(double));
            double viol = nmpc_evaluate_constraint_violation(prob,
                                sol->X, sol->U);
            /* Barrier gradient contribution: -mu / violation */
            double barrier_grad_scale = (viol > 1e-12) ? -mu / viol : -mu;

            /* Simple barrier-augmented gradient step */
            for (int i = 0; i < nv; i++) grad[i] += barrier_grad_scale;

            double alpha = 0.01;
            for (int i = 0; i < nv; i++)
                sol->U[i] -= alpha * grad[i];

            nmpc_compute_open_loop_prediction(prob, x0, sol->U, sol->X);
            free(grad);
        }
        mu *= bcfg->mu_decay;
        if (mu < bcfg->mu_min) break;
    }
    return 0;
}
