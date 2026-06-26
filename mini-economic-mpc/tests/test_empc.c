#include "empc_core.h"
#include "empc_dynamics.h"
#include "empc_stage_cost.h"
#include "empc_dissipativity.h"
#include "empc_solver.h"
#include "empc_stability.h"
#include "empc_performance.h"
#include "empc_terminal.h"
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>

static int test_count = 0, pass_count = 0;
#define TEST(name) do { test_count++; printf("  TEST %s... ", name); } while(0)
#define PASS() do { pass_count++; printf("PASS\n"); } while(0)
#define FAIL(msg) do { printf("FAIL: %s\n", msg); } while(0)

int main(void) {
 printf("=== Economic MPC Test Suite ===\n\n");

 /* L1: Problem setup */
 TEST("problem_init");
 { EMPCProblem prob; empc_problem_init(&prob);
   assert(prob.dt == 0.1); assert(prob.discrete_time == 1);
   assert(empc_problem_validate(&prob) != 0); /* not fully configured yet */
   PASS(); }

 TEST("problem_set_dims");
 { EMPCProblem prob; empc_problem_init(&prob);
   assert(empc_problem_set_dims(&prob, 2, 1, 1, 10) == 0);
   assert(prob.nx == 2); assert(prob.nu == 1); assert(prob.N == 10);
   assert(empc_problem_set_dims(&prob, 100, 1, 0, 10) == -2); /* too large */
   PASS(); }

 /* L3: State vector operations */
 TEST("state_vector_ops");
 { EMPCState a, b, c; a.dim = 3; b.dim = 3;
   a.data[0]=1; a.data[1]=2; a.data[2]=3;
   b.data[0]=4; b.data[1]=5; b.data[2]=6;
   empc_state_add(&c, &a, &b);
   assert(fabs(c.data[0]-5.0)<1e-6);
   empc_state_sub(&c, &b, &a);
   assert(fabs(c.data[0]-3.0)<1e-6 && fabs(c.data[1]-3.0)<1e-6);
   double n = empc_state_norm(&a);
   assert(fabs(n - sqrt(14.0)) < 1e-6);
   PASS(); }

 /* L3: Input vector operations */
 TEST("input_vector_ops");
 { EMPCInput u, lb, ub; u.dim = 2; lb.dim = 2; ub.dim = 2;
   u.data[0]=5; u.data[1]=-2; lb.data[0]=0; lb.data[1]=-1; ub.data[0]=10; ub.data[1]=1;
   empc_input_clamp(&u, &lb, &ub);
   assert(u.data[0] == 5.0 && u.data[1] == -1.0);
   PASS(); }

 /* L3: Matrix operations */
 TEST("matrix_mul");
 { double A[4]={1,2,3,4}, B[4]={5,6,7,8}, C[4];
   empc_mat_mul(A, B, C, 2, 2, 2);
   assert(fabs(C[0]-19.0)<1e-6 && fabs(C[1]-22.0)<1e-6);
   PASS(); }

 TEST("linear_solve");
 { double A[4]={2,1,1,3}, b[2]={5,6}, x[2];
   assert(empc_linear_solve(A, b, x, 2) == 0);
   assert(fabs(x[0]-1.8)<1e-2 && fabs(x[1]-1.4)<1e-2);
   PASS(); }

 TEST("cholesky");
 { double A[4]={4,1,1,3}, L[4];
   assert(empc_cholesky(A, L, 2) == 0);
   assert(fabs(L[0]-2.0)<1e-6);
   /* L = [[2,0],[0.5, sqrt(2.75)]] => L[3] = sqrt(2.75) ~ 1.658 */
   assert(L[3] > 1.0 && L[3] < 2.0);
   PASS(); }

 /* L1: LTI dynamics */
 TEST("lti_dynamics");
 { EMPCLTISystem sys; double A[4]={0.9,0.1,0.0,0.8}, B[2]={0.1,0.2};
   assert(empc_lti_init(&sys, 2, 1, A, B) == 0);
   double x[2]={1,0}, u[1]={0.5}, xn[2];
   assert(empc_lti_dynamics(x, u, xn, &sys) == 0);
   assert(fabs(xn[0]-0.95)<1e-6 && fabs(xn[1]-0.1)<1e-6);
   PASS(); }

 /* L5: Steady-state computation */
 TEST("steady_state");
 { EMPCLTISystem sys; double A[4]={1,0,0,1}, B[2]={0.1,0.2};
   empc_lti_init(&sys, 2, 1, A, B);
   EMPCLinearCost lc; double cx[2]={1,0}; empc_linear_cost_init(&lc,2,1,cx,NULL,0);
   EMPCProblem prob; empc_problem_init(&prob);
   empc_problem_set_dims(&prob, 2, 1, 1, 10);
   prob.dynamics = empc_lti_dynamics; prob.dynamics_params = &sys;
   prob.stage_cost = empc_linear_stage_cost; prob.stage_cost_params = &lc;
   prob.u_min[0]=-1; prob.u_max[0]=1;
   EMPCSteadyState ss; EMPCState xg; EMPCInput ug;
   xg.dim=2; xg.data[0]=0; xg.data[1]=0; ug.dim=1; ug.data[0]=0;
   int ret = empc_compute_optimal_steady_state(&prob, &ss, &xg, &ug);
   assert(ret == 0);
   assert(empc_is_steady_state(&prob, &ss.x, &ss.u, 1e-4));
   PASS(); }

 /* L4: Dissipativity */
 TEST("dissipativity");
 { EMPCStorageFunction lam; double S[4]={1,0,0,1}, xs[2]={0,0};
   empc_storage_init_quadratic(&lam, 2, S, xs);
   double x[2]={0.5,0.3};
   double val = empc_storage_eval(&lam, x);
   assert(fabs(val - 0.34) < 1e-6);
   PASS(); }

 /* L4: Lyapunov function */
 TEST("lyapunov");
 { EMPCLyapunovFunction ly; double xs[2]={0,0};
   empc_lyapunov_init(&ly, 2, xs, 0);
   double x[2]={0.5, 0.3};
   double V = empc_lyapunov_eval(&ly, x);
   assert(fabs(V - 0.34) < 1e-6);
   PASS(); }

 /* L5: Gradient descent solver */
 TEST("gradient_solver");
 { EMPCProblem prob; EMPCLTISystem sys; EMPCLinearCost lc;
   double A[4]={0.9,0,0,0.9}, B[2]={1,0};
   empc_lti_init(&sys, 2, 1, A, B);
   double cx[2]={2.0, 1.0}; empc_linear_cost_init(&lc, 2, 1, cx, NULL, 0);
   empc_problem_init(&prob);
   empc_problem_set_dims(&prob, 2, 1, 1, 5);
   prob.dynamics = empc_lti_dynamics; prob.dynamics_params = &sys;
   prob.stage_cost = empc_linear_stage_cost; prob.stage_cost_params = &lc;
   prob.u_min[0]=-2; prob.u_max[0]=2;
   EMPCSolverState sv; empc_solver_init(&sv, &prob, EMPC_SOLVER_DIRECT_GRAD);
   EMPCState x0; x0.dim=2; x0.data[0]=0.5; x0.data[1]=0.5;
   EMPCInput u_opt; double cost;
   assert(empc_solve(&sv, &prob, &x0, &u_opt, &cost) == 0);
   assert(sv.converged == 1);
   empc_solver_free(&sv);
   PASS(); }

 /* L6: CSTR dynamics */
 TEST("cstr_dynamics");
 { EMPCCSTRParams cstr; empc_cstr_init(&cstr, 1.0, 300.0, 8750.0, 7.0, 1.5, 350.0);
   double x[2]={0.5, 400.0}, u[1]={370.0}, dx[2];
   assert(empc_cstr_ode(x, u, dx, &cstr) == 0);
   assert(fabs(dx[0]) < 1e10); /* finite */
   assert(fabs(dx[1]) < 1e10);
   PASS(); }

 /* L7: Performance analysis */
 TEST("performance_report");
 { EMPCProblem prob; EMPCLTISystem sys; EMPCLinearCost lc;
   double A[4]={0.9,0,0,0.9}, B[2]={1,0};
   empc_lti_init(&sys, 2, 1, A, B);
   double cx[2]={1,0}; empc_linear_cost_init(&lc, 2, 1, cx, NULL, 0);
   empc_problem_init(&prob);
   empc_problem_set_dims(&prob, 2, 1, 1, 5);
   prob.dynamics = empc_lti_dynamics; prob.dynamics_params = &sys;
   prob.stage_cost = empc_linear_stage_cost; prob.stage_cost_params = &lc;
   prob.u_min[0]=-2; prob.u_max[0]=2;
   EMPCSteadyState ss; memset(&ss,0,sizeof(ss)); ss.x.dim=2; ss.economic_cost=0.0;
   EMPCState x0; x0.dim=2; x0.data[0]=0.5; x0.data[1]=0.5;
   EMPCPerformanceReport rpt = empc_performance_analyze(&prob, &x0, &ss, 10);
   assert(rpt.num_steps_analyzed == 10);
   PASS(); }

 printf("\n=== Results: %d/%d tests passed ===\n", pass_count, test_count);
 return (pass_count == test_count) ? 0 : 1;
}
