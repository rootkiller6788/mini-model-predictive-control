/**
 * @file rti_types.h
 * @brief Core type definitions for Real-Time Iteration (RTI) in NMPC
 *
 * Reference: Diehl et al. (2002, 2005) Real-Time Optimization and NMPC.
 *
 * L1 Definitions: RTI config, shooting node, trajectory, QP data, KKT system.
 * L2 Core Concepts: Warm-start, shift strategy, preparation/feedback phases.
 * L3 Math Structures: QP matrices, condensed representation, sensitivity.
 */
#ifndef RTI_TYPES_H
#define RTI_TYPES_H
#include <stddef.h>
#define RTI_MAX_HORIZON 100
#define RTI_MAX_NX 20
#define RTI_MAX_NU 10
#define RTI_MAX_NG 20
#define RTI_MAX_QP_ITER 50

/* ---- L1: RTI Configuration ---- */
typedef struct {
    int N, nx, nu, ng, ngN;
    double Ts, Q_diag_val, R_diag_val, QN_diag_val;
    int max_qp_iter, condense;
    double qp_tol, sens_tol, alpha;
    int shift_mode;
} rti_config_t;

/* ---- L1+L3: Multiple Shooting Node ---- */
typedef struct {
    double x[RTI_MAX_NX], u[RTI_MAX_NU];
    double f[RTI_MAX_NX], lam[RTI_MAX_NX];
    double g[RTI_MAX_NG], mu[RTI_MAX_NG];
} rti_node_t;

/* ---- L1: Trajectory ---- */
typedef struct {
    rti_node_t node[RTI_MAX_HORIZON+1];
    int N, nx, nu, ng;
} rti_trajectory_t;

/* ---- L1+L3: QP Subproblem ---- */
typedef struct {
    double *H, *g, *A, *b, *C, *d_lb, *d_ub;
    double *dz, *lam_eq, *lam_in;
    int nz, neq, nin, max_iter;
    double tol;
} rti_qp_t;

/* ---- L3+L5: Condensed QP ---- */
typedef struct {
    double *Hc, *gc, *Cc, *dc_lb, *dc_ub;
    double *S, *e;
    int nv, nc, N, nx, nu, ng, ngN;
} rti_condensed_qp_t;

/* ---- L2: RTI Solver State ---- */
typedef enum { RTI_PHASE_IDLE=0, RTI_PHASE_PREPARATION, RTI_PHASE_FEEDBACK, RTI_PHASE_DONE } rti_phase_t;

typedef struct {
    rti_config_t config;
    rti_trajectory_t traj, traj_prev;
    rti_qp_t qp;
    rti_condensed_qp_t cqp;
    rti_phase_t phase;
    double x0[RTI_MAX_NX], u0[RTI_MAX_NU];
    int k;
    double cpu_prep, cpu_feed, total_cost;
    int qp_iter;
} rti_solver_t;

/* ---- L3: KKT System ---- */
typedef struct {
    double *KKT, *rhs, *sol, *work;
    int *ipiv, n;
} rti_kkt_system_t;

/* ---- L4: QP Sensitivity ---- */
typedef struct {
    double *M, *rhs_g, *rhs_b;
    int *ipiv, n, factorized;
} rti_sensitivity_t;

/* API */
rti_solver_t* rti_solver_alloc(int N, int nx, int nu, int ng, int ngN);
void rti_solver_free(rti_solver_t *solver);
void rti_qp_free(rti_qp_t *qp);
void rti_condensed_qp_free(rti_condensed_qp_t *cqp);
void rti_kkt_free(rti_kkt_system_t *kkt);
void rti_sensitivity_free(rti_sensitivity_t *sens);
void rti_config_set_default(rti_config_t *cfg, int N, int nx, int nu, int ng);

#endif
