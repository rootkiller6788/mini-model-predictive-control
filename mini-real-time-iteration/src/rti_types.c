
/**
 * @file rti_types.c
 * @brief Implementation of RTI type allocation/deallocation and utilities.
 * L1 Definitions: Struct lifecycles, default configuration, initialization.
 */
#include "rti_types.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* ---- Default configuration (L1) ---- */
void rti_config_set_default(rti_config_t *cfg, int N, int nx, int nu, int ng) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(rti_config_t));
    cfg->N  = N;
    cfg->nx = nx;
    cfg->nu = nu;
    cfg->ng = ng;
    cfg->ngN = ng;
    cfg->Ts = 0.1;
    cfg->Q_diag_val = 1.0;
    cfg->R_diag_val = 0.1;
    cfg->QN_diag_val = 10.0;
    cfg->max_qp_iter = RTI_MAX_QP_ITER;
    cfg->condense = 1;
    cfg->qp_tol = 1e-8;
    cfg->sens_tol = 1e-12;
    cfg->alpha = 1.0;
    cfg->shift_mode = 0;
}

/* ---- rti_solver_alloc (L1) ---- */
rti_solver_t* rti_solver_alloc(int N, int nx, int nu, int ng, int ngN) {
    if (N <= 0 || N > RTI_MAX_HORIZON || nx <= 0 || nx > RTI_MAX_NX ||
        nu <= 0 || nu > RTI_MAX_NU || ng < 0 || ng > RTI_MAX_NG) {
        return NULL;
    }
    rti_solver_t *s = (rti_solver_t*)calloc(1, sizeof(rti_solver_t));
    if (!s) return NULL;
    rti_config_set_default(&s->config, N, nx, nu, ng);
    s->config.ngN = (ngN >= 0) ? ngN : ng;
    s->traj.N  = N; s->traj.nx = nx; s->traj.nu = nu; s->traj.ng = ng;
    s->traj_prev.N = N; s->traj_prev.nx = nx; s->traj_prev.nu = nu; s->traj_prev.ng = ng;

    /* Allocate QP structures */
    int nz  = (N+1)*nx + N*nu;
    int neq = N*nx;
    int nin = (N+1)*ng + s->config.ngN;
    s->qp.H      = (double*)calloc((size_t)nz * nz, sizeof(double));
    s->qp.g      = (double*)calloc(nz, sizeof(double));
    s->qp.A      = (double*)calloc((size_t)neq * nz, sizeof(double));
    s->qp.b      = (double*)calloc(neq, sizeof(double));
    s->qp.C      = (double*)calloc((size_t)nin * nz, sizeof(double));
    s->qp.d_lb   = (double*)calloc(nin, sizeof(double));
    s->qp.d_ub   = (double*)calloc(nin, sizeof(double));
    s->qp.dz     = (double*)calloc(nz, sizeof(double));
    s->qp.lam_eq = (double*)calloc(neq, sizeof(double));
    s->qp.lam_in = (double*)calloc(nin, sizeof(double));
    s->qp.nz = nz; s->qp.neq = neq; s->qp.nin = nin;
    s->qp.max_iter = s->config.max_qp_iter;
    s->qp.tol = s->config.qp_tol;

    /* Allocate condensed QP */
    int nv = N*nu;
    int nc = nin;
    s->cqp.Hc    = (double*)calloc((size_t)nv * nv, sizeof(double));
    s->cqp.gc    = (double*)calloc(nv, sizeof(double));
    s->cqp.Cc    = (double*)calloc((size_t)nc * nv, sizeof(double));
    s->cqp.dc_lb = (double*)calloc(nc, sizeof(double));
    s->cqp.dc_ub = (double*)calloc(nc, sizeof(double));
    s->cqp.S     = (double*)calloc((size_t)(N+1)*nx * nv, sizeof(double));
    s->cqp.e     = (double*)calloc((size_t)(N+1)*nx, sizeof(double));
    s->cqp.nv = nv; s->cqp.nc = nc;
    s->cqp.N = N; s->cqp.nx = nx; s->cqp.nu = nu; s->cqp.ng = ng; s->cqp.ngN = s->config.ngN;

    if (!s->qp.H || !s->qp.g || !s->qp.A || !s->qp.b || !s->qp.C ||
        !s->qp.d_lb || !s->qp.d_ub || !s->qp.dz || !s->qp.lam_eq ||
        !s->qp.lam_in || !s->cqp.Hc || !s->cqp.gc || !s->cqp.Cc ||
        !s->cqp.dc_lb || !s->cqp.dc_ub || !s->cqp.S || !s->cqp.e) {
        rti_solver_free(s);
        return NULL;
    }
    s->phase = RTI_PHASE_IDLE;
    s->k = 0;
    return s;
}

/* ---- rti_solver_free (L1) ---- */
void rti_solver_free(rti_solver_t *solver) {
    if (!solver) return;
    rti_qp_free(&solver->qp);
    rti_condensed_qp_free(&solver->cqp);
    free(solver);
}

/* ---- rti_qp_free (L1) ---- */
void rti_qp_free(rti_qp_t *qp) {
    if (!qp) return;
    free(qp->H);    free(qp->g);
    free(qp->A);    free(qp->b);
    free(qp->C);    free(qp->d_lb);
    free(qp->d_ub); free(qp->dz);
    free(qp->lam_eq); free(qp->lam_in);
    memset(qp, 0, sizeof(rti_qp_t));
}

/* ---- rti_condensed_qp_free (L1) ---- */
void rti_condensed_qp_free(rti_condensed_qp_t *cqp) {
    if (!cqp) return;
    free(cqp->Hc); free(cqp->gc);
    free(cqp->Cc); free(cqp->dc_lb);
    free(cqp->dc_ub); free(cqp->S);
    free(cqp->e);
    memset(cqp, 0, sizeof(rti_condensed_qp_t));
}

/* ---- rti_kkt_free (L1) ---- */
void rti_kkt_free(rti_kkt_system_t *kkt) {
    if (!kkt) return;
    free(kkt->KKT); free(kkt->rhs);
    free(kkt->sol); free(kkt->work);
    free(kkt->ipiv);
    memset(kkt, 0, sizeof(rti_kkt_system_t));
}

/* ---- rti_sensitivity_free (L1) ---- */
void rti_sensitivity_free(rti_sensitivity_t *sens) {
    if (!sens) return;
    free(sens->M); free(sens->rhs_g);
    free(sens->rhs_b); free(sens->ipiv);
    memset(sens, 0, sizeof(rti_sensitivity_t));
}
