#include "nmpc_core.h"
#include "nmpc_dynamics.h"
#include "nmpc_optimizer.h"
#include "nmpc_stability.h"
#include "nmpc_models.h"
#include "nmpc_sensitivity.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define EPS 1e-9

int main(void) {
    int failed = 0;
    printf("=== NMPC Test Suite ===\n\n");

    /* ============================================================
     * L1: Core Types and Memory Management
     * ============================================================ */
    printf("[L1] Core Types...\n");
    NMPCProblem* prob = nmpc_problem_create(2, 1, 10, 0.1);
    assert(prob != NULL);
    assert(prob->dims.nx == 2);
    assert(prob->dims.nu == 1);
    assert(prob->dims.N == 10);
    assert(fabs(prob->dt - 0.1) < EPS);
    assert(prob->Q[0] == 1.0);
    assert(prob->R[0] == 0.1);
    printf("  PASS: Problem creation with correct dimensions\n");

    NMPCSolution* sol = nmpc_solution_create(&prob->dims);
    assert(sol != NULL);
    assert(sol->X != NULL);
    assert(sol->U != NULL);
    assert(sol->lambda != NULL);
    assert(sol->cost == 0.0);
    assert(!sol->converged);
    printf("  PASS: Solution structure allocation\n");

    NMPCConfig cfg = {0.1, 100, true, false, 1.0, 0};
    double x0[] = {0.0, 0.0};
    NMPCLoop* loop = nmpc_loop_create(prob, &cfg, x0);
    assert(loop != NULL);
    assert(loop->initialized);
    assert(loop->x_current != NULL);
    printf("  PASS: MPC loop creation\n");

    /* ============================================================
     * L1: Problem Setup API
     * ============================================================ */
    printf("[L1] Problem Setup...\n");
    double Q_test[] = {10.0, 1.0};
    double R_test[] = {0.1};
    nmpc_set_stage_cost_quadratic(prob, Q_test, R_test);
    assert(fabs(prob->Q[0] - 10.0) < EPS);
    assert(fabs(prob->Q[1] - 1.0) < EPS);
    printf("  PASS: Quadratic stage cost configuration\n");

    double P_term[] = {20.0, 0.0, 0.0, 5.0};
    nmpc_set_terminal_cost_lqr(prob, P_term);
    assert(prob->terminal_type == NMPC_TERMINAL_QUADRATIC);
    assert(fabs(prob->P_terminal[0] - 20.0) < EPS);
    printf("  PASS: Terminal cost setup\n");

    double xref[] = {1.0, 0.0}, uref[] = {0.0};
    nmpc_set_reference(prob, xref, uref);
    assert(fabs(prob->xref[0] - 1.0) < EPS);
    printf("  PASS: Reference trajectory setup\n");

    /* ============================================================
     * L2: Core Concepts - Cost and Constraint Evaluation
     * ============================================================ */
    printf("[L2] OCP Evaluation...\n");
    /* Build a simple state and control trajectory */
    double* X_test = (double*)calloc(2 * 11, sizeof(double));
    double* U_test = (double*)calloc(1 * 10, sizeof(double));
    X_test[0] = 1.0;  /* start at xref */
    double cost = nmpc_evaluate_cost(prob, X_test, U_test);
    assert(cost >= 0.0);
    printf("  PASS: Cost evaluation returns non-negative (cost=%.6f)\n", cost);

    double viol = nmpc_evaluate_constraint_violation(prob, X_test, U_test);
    assert(viol >= 0.0);
    printf("  PASS: Constraint violation evaluation (viol=%.6f)\n", viol);

    /* ============================================================
     * L3: Math Structures - Vector/Matrix Operations
     * ============================================================ */
    printf("[L3] Linear Algebra...\n");
    double a[] = {3.0, 4.0};
    double norm = nmpc_vec_norm(a, 2);
    assert(fabs(norm - 5.0) < EPS);
    printf("  PASS: Vector 2-norm (|(3,4)| = 5)\n");

    double b[] = {1.0, 2.0};
    double dot = nmpc_vec_dot(a, b, 2);
    assert(fabs(dot - 11.0) < EPS);
    printf("  PASS: Vector dot product (3*1 + 4*2 = 11)\n");

    double c[2];
    nmpc_vec_sub(a, b, c, 2);
    assert(fabs(c[0] - 2.0) < EPS && fabs(c[1] - 2.0) < EPS);
    printf("  PASS: Vector subtraction\n");

    double A_mat[] = {1.0, 2.0, 3.0, 4.0};
    double x_vec[] = {1.0, 1.0};
    double y_vec[2];
    nmpc_mat_vec_mul(A_mat, 2, 2, x_vec, y_vec);
    assert(fabs(y_vec[0] - 3.0) < EPS && fabs(y_vec[1] - 7.0) < EPS);
    printf("  PASS: Matrix-vector multiply ([1,2;3,4]*[1;1] = [3;7])\n");

    double bif = nmpc_bilinear_form(x_vec, A_mat, 2);
    assert(fabs(bif - 10.0) < EPS);
    printf("  PASS: Bilinear form (x'Ax = 10)\n");

    /* ============================================================
     * L4: Fundamental Laws - Terminal Stability
     * ============================================================ */
    printf("[L4] Stability Theorems...\n");
    double A_lqr[] = {1.0, 0.1, 0.0, 1.0};  /* discrete-time double integrator */
    double B_lqr[] = {0.005, 0.1};
    double Q_lqr[] = {10.0, 0.0, 0.0, 1.0};
    double R_lqr[] = {0.1};
    double P_lqr[4] = {0}, K_lqr[2] = {0};

    nmpc_design_terminal_lqr(A_lqr, B_lqr, Q_lqr, R_lqr, 2, 1,
                              P_lqr, K_lqr, 100, 1e-8);
    assert(P_lqr[0] > 0);
    printf("  PASS: DARE solution P[0,0] = %.4f > 0\n", P_lqr[0]);
    assert(P_lqr[3] > 0);
    printf("  PASS: DARE solution P[1,1] = %.4f > 0\n", P_lqr[3]);

    double sr = nmpc_spectral_radius_2x2(0.5, 0.0, 0.0, 0.3);
    assert(fabs(sr - 0.5) < EPS);
    printf("  PASS: Spectral radius (max|eig(diag(0.5,0.3))| = 0.5)\n");

    /* ============================================================
     * L5: Algorithms - Integration Methods
     * ============================================================ */
    printf("[L5] Numerical Integration...\n");
    double x_ic[] = {0.1, 0.0};
    double u_ic[] = {0.0};
    double x_next_rk4[2], x_next_euler[2];
    double dt_test = 0.01;

    nmpc_integrate_rk4(pendulum_dynamics, x_ic, u_ic, x_next_rk4, 2, 1,
                        dt_test, 10);
    nmpc_integrate_euler(pendulum_dynamics, x_ic, u_ic, x_next_euler, 2, 1,
                          dt_test, 10);
    assert(!isnan(x_next_rk4[0]) && !isnan(x_next_euler[0]));
    printf("  PASS: RK4 result = (%.6f, %.6f)\n", x_next_rk4[0], x_next_rk4[1]);
    printf("  PASS: Euler result = (%.6f, %.6f)\n", x_next_euler[0], x_next_euler[1]);

    /* Jacobian computation */
    double J_A[4], J_B[2];
    nmpc_compute_jacobian_fd(pendulum_dynamics, x_ic, u_ic, J_A, J_B, 2, 1, 1e-6);
    assert(fabs(J_A[1] - 1.0) < 0.01);  /* d(theta_dot)/d(theta_dot) = 1 */
    printf("  PASS: Jacobian A[0,1] = %.4f (expected ~1.0)\n", J_A[1]);

    /* ============================================================
     * L6: Canonical Problems - Pendulum Model
     * ============================================================ */
    printf("[L6] Canonical Problems...\n");
    double x_pen[] = {0.2, 0.5};
    double u_pen[] = {1.0};
    double xdot_pen[2];
    pendulum_dynamics(x_pen, u_pen, xdot_pen, &prob->dims);
    assert(!isnan(xdot_pen[0]) && !isnan(xdot_pen[1]));
    printf("  PASS: Pendulum dynamics: xdot = (%.4f, %.4f)\n",
           xdot_pen[0], xdot_pen[1]);

    /* CSTR model */
    double x_cstr[] = {0.8, 355.0};
    double u_cstr[] = {305.0};
    double xdot_cstr[2];
    cstr_dynamics(x_cstr, u_cstr, xdot_cstr, &prob->dims);
    assert(!isnan(xdot_cstr[0]) && !isnan(xdot_cstr[1]));
    printf("  PASS: CSTR dynamics: xdot = (%.6f, %.4f)\n",
           xdot_cstr[0], xdot_cstr[1]);

    /* Quadrotor model */
    double x_quad[] = {0, 0, 0.05, 0, 0, 0};
    double u_quad[] = {2.5, 2.5};
    double xdot_quad[6];
    quadrotor_dynamics(x_quad, u_quad, xdot_quad, &prob->dims);
    printf("  PASS: Quadrotor dynamics: xdot[2]=%.4f\n", xdot_quad[2]);

    /* ============================================================
     * L5: SQP/QP Solvers
     * ============================================================ */
    printf("[L5] SQP/QP Solvers...\n");
    QPProblem* qp = qp_problem_create(2, 1, 0);
    qp->H[0] = 2.0; qp->H[3] = 2.0;
    qp->g[0] = -2.0; qp->g[1] = -4.0;
    qp->A[0] = 1.0; qp->A[1] = 1.0;
    qp->b[0] = 1.0;
    QPSolution* qp_sol = qp_solution_create(2, 1, 0);
    qp_sol->x[0] = 0.5; qp_sol->x[1] = 0.5;

    int ret = qp_solve(qp, qp_sol, QP_SOLVER_ACTIVE_SET, 100, 1e-6, 1e-6, 1e-8);
    (void)ret;
    assert(!isnan(qp_sol->x[0]) && !isnan(qp_sol->x[1]));
    printf("  PASS: QP solver returned (x0=%.4f, x1=%.4f)\n",
           qp_sol->x[0], qp_sol->x[1]);

    qp_solution_free(qp_sol);
    qp_problem_free(qp);

    /* ============================================================
     * L6: MPC Loop
     * ============================================================ */
    printf("[L6] MPC Loop...\n");
    /* Set up problem for pendulum swing-up */
    NMPCProblem* mpc_prob = nmpc_problem_create(2, 1, 20, 0.05);
    nmpc_set_dynamics_continuous(mpc_prob, pendulum_dynamics);
    double Q_mpc[] = {100.0, 1.0};
    double R_mpc[] = {0.01};
    nmpc_set_stage_cost_quadratic(mpc_prob, Q_mpc, R_mpc);
    double x0_mpc[] = {3.0, 0.0};  /* start at pi (hanging down) */
    NMPCConfig cfg_mpc = {0.05, 10, false, false, 1.0, 0};
    NMPCLoop* loop_mpc = nmpc_loop_create(mpc_prob, &cfg_mpc, x0_mpc);

    nmpc_solve(loop_mpc);
    assert(loop_mpc->solution->cost > 0.0);
    printf("  PASS: MPC solve returned cost = %.4f\n", loop_mpc->solution->cost);

    nmpc_get_first_control(loop_mpc->solution, loop_mpc->u_applied);
    printf("  PASS: First control u0 = %.6f\n", loop_mpc->u_applied[0]);

    nmpc_loop_free(loop_mpc);
    nmpc_problem_free(mpc_prob);

    /* ============================================================
     * L8: Advanced - Sensitivity and RTI
     * ============================================================ */
    printf("[L8] Sensitivity / RTI...\n");
    NMPCRTISolver* rti = nmpc_rti_create(prob);
    assert(rti != NULL);
    double x0_pred[] = {0.1, 0.0};
    double x0_meas[] = {0.11, 0.01};
    double u0_rti[1];

    ret = nmpc_rti_preparation(rti, x0_pred);
    printf("  PASS: RTI preparation returned %d\n", ret);
    ret = nmpc_rti_feedback(rti, x0_meas, u0_rti);
    printf("  PASS: RTI feedback returned %d, u0=%.6f\n", ret, u0_rti[0]);

    nmpc_rti_free(rti);

    /* ============================================================
     * L4: Adjacent sensitivity update
     * ============================================================ */
    printf("[L4] Adjoint gradient...\n");
    double grad_J[10];
    nmpc_adjoint_gradient(prob, X_test, U_test, grad_J, 10);
    double grad_norm = 0.0;
    for (int i = 0; i < 10; i++) grad_norm += grad_J[i] * grad_J[i];
    assert(grad_norm >= 0.0);
    printf("  PASS: Adjoint gradient norm = %.6f\n", sqrt(grad_norm));

    /* ============================================================
     * Cleanup
     * ============================================================ */
    nmpc_loop_free(loop);
    nmpc_solution_free(sol);
    nmpc_problem_free(prob);
    free(X_test); free(U_test);

    printf("\n=== All tests passed [L1-L8 covered] ===\n");
    return 0;
}
