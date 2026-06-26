#include "cost_function.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

double cost_expected_quadratic(const double *mu, const double *Sigma,
                               const double *Q, size_t nx)
{
    if (!mu || !Sigma || !Q || nx == 0) return 0.0;
    /* E[x'Qx] = mu'Q mu + tr(Q Sigma) */
    double quad_term = 0.0;
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++)
            quad_term += mu[i] * Q[i * nx + j] * mu[j];
    double trace_term = 0.0;
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++)
            trace_term += Q[i * nx + j] * Sigma[j * nx + i];
    return quad_term + trace_term;
}

double cost_expected_tracking(const double *mu, const double *Sigma,
                              const double *x_ref, const double *Q,
                              size_t nx)
{
    if (!mu || !Sigma || !Q || nx == 0) return 0.0;
    /* E[(x - x_ref)'Q(x - x_ref)] = (mu - x_ref)'Q(mu - x_ref) + tr(Q Sigma) */
    double *diff = (double *)calloc(nx, sizeof(double));
    if (!diff) return 0.0;
    for (size_t i = 0; i < nx; i++)
        diff[i] = mu[i] - (x_ref ? x_ref[i] : 0.0);
    double quad_term = 0.0;
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++)
            quad_term += diff[i] * Q[i * nx + j] * diff[j];
    double trace_term = 0.0;
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++)
            trace_term += Q[i * nx + j] * Sigma[j * nx + i];
    free(diff);
    return quad_term + trace_term;
}

double cost_expected_total(const stochastic_cost_t *cost,
                           const double *mu_traj,
                           const double *Sigma_traj,
                           const double *u_seq)
{
    if (!cost || !mu_traj || !Sigma_traj || !u_seq) return 0.0;
    size_t nx = cost->nx, nu = cost->nu, N = cost->horizon;
    double total = 0.0;
    double gamma = cost->discount > 0.0 ? cost->discount : 1.0;
    double discount_pow = 1.0;
    if (cost->quad_stage) {
        double *Q = cost->quad_stage->Q;
        double *R = cost->quad_stage->R;
        for (size_t k = 0; k < N; k++) {
            const double *mu_k = &mu_traj[k * nx];
            const double *Sigma_k = &Sigma_traj[k * nx * nx];
            const double *u_k = &u_seq[k * nu];
            double stage_cost = cost_expected_quadratic(mu_k, Sigma_k, Q, nx);
            for (size_t i = 0; i < nu; i++)
                for (size_t j = 0; j < nu; j++)
                    stage_cost += R[i * nu + j] * u_k[i] * u_k[j];
            total += discount_pow * stage_cost;
            discount_pow *= gamma;
        }
    }
    /* Terminal cost */
    if (cost->terminal.P) {
        const double *mu_N = &mu_traj[N * nx];
        const double *Sigma_N = &Sigma_traj[N * nx * nx];
        total += discount_pow * cost_expected_quadratic(
            mu_N, Sigma_N, cost->terminal.P, nx);
    }
    return total;
}

double cost_certainty_equivalent(const stochastic_cost_t *cost,
                                 const double *mu_traj,
                                 const double *u_seq)
{
    if (!cost || !mu_traj || !u_seq) return 0.0;
    size_t nx = cost->nx, nu = cost->nu, N = cost->horizon;
    double total = 0.0;
    double gamma = cost->discount > 0.0 ? cost->discount : 1.0;
    double discount_pow = 1.0;
    if (cost->quad_stage) {
        double *Q = cost->quad_stage->Q;
        double *R = cost->quad_stage->R;
        for (size_t k = 0; k < N; k++) {
            const double *mu_k = &mu_traj[k * nx];
            const double *u_k = &u_seq[k * nu];
            double stage_cost = 0.0;
            for (size_t i = 0; i < nx; i++)
                for (size_t j = 0; j < nx; j++)
                    stage_cost += mu_k[i] * Q[i * nx + j] * mu_k[j];
            for (size_t i = 0; i < nu; i++)
                for (size_t j = 0; j < nu; j++)
                    stage_cost += R[i * nu + j] * u_k[i] * u_k[j];
            total += discount_pow * stage_cost;
            discount_pow *= gamma;
        }
    }
    if (cost->terminal.P) {
        const double *mu_N = &mu_traj[N * nx];
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++)
                total += discount_pow * mu_N[i] * cost->terminal.P[i*nx+j] * mu_N[j];
    }
    return total;
}

double cost_price_of_uncertainty(const stochastic_cost_t *cost,
                                 const double *Sigma_traj)
{
    if (!cost || !Sigma_traj) return 0.0;
    size_t nx = cost->nx, N = cost->horizon;
    double pou = 0.0;
    double gamma = cost->discount > 0.0 ? cost->discount : 1.0;
    double discount_pow = 1.0;
    /* PoU = sum_{k=0}^N gamma^k * tr(Q Sigma_k)
     * with Q being the stage cost (terminal P for k=N) */
    if (cost->quad_stage) {
        double *Q = cost->quad_stage->Q;
        for (size_t k = 0; k < N; k++) {
            const double *Sigma_k = &Sigma_traj[k * nx * nx];
            double tr = 0.0;
            for (size_t i = 0; i < nx; i++)
                for (size_t j = 0; j < nx; j++)
                    tr += Q[i * nx + j] * Sigma_k[j * nx + i];
            pou += discount_pow * tr;
            discount_pow *= gamma;
        }
    }
    if (cost->terminal.P) {
        const double *Sigma_N = &Sigma_traj[N * nx * nx];
        double tr = 0.0;
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++)
                tr += cost->terminal.P[i * nx + j] * Sigma_N[j * nx + i];
        pou += discount_pow * tr;
    }
    return pou;
}

void quadratic_stage_cost_init(quadratic_stage_cost_t *qsc,
                               size_t nx, size_t nu)
{
    if (!qsc || nx == 0 || nu == 0) return;
    memset(qsc, 0, sizeof(quadratic_stage_cost_t));
    qsc->nx = nx; qsc->nu = nu;
    qsc->Q = (double *)calloc(nx * nx, sizeof(double));
    qsc->R = (double *)calloc(nu * nu, sizeof(double));
    /* Q = I, R = I as defaults */
    for (size_t i = 0; i < nx; i++) qsc->Q[i * nx + i] = 1.0;
    for (size_t i = 0; i < nu; i++) qsc->R[i * nu + i] = 1.0;
}

void stochastic_cost_init(stochastic_cost_t *cost,
                          size_t nx, size_t nu, size_t horizon)
{
    if (!cost) return;
    memset(cost, 0, sizeof(stochastic_cost_t));
    cost->nx = nx; cost->nu = nu; cost->horizon = horizon;
    cost->discount = 1.0;
}

void stochastic_cost_free(stochastic_cost_t *cost)
{
    if (!cost) return;
    if (cost->quad_stage) {
        quadratic_stage_cost_free(cost->quad_stage);
        free(cost->quad_stage);
        cost->quad_stage = NULL;
    }
    if (cost->lin_stage) {
        free(cost->lin_stage->q); free(cost->lin_stage->r);
        free(cost->lin_stage); cost->lin_stage = NULL;
    }
    terminal_cost_free(&cost->terminal);
    free(cost->x_traj); cost->x_traj = NULL;
    free(cost->u_traj); cost->u_traj = NULL;
    free(cost->risk_threshold); cost->risk_threshold = NULL;
}

void quadratic_stage_cost_free(quadratic_stage_cost_t *qsc)
{
    if (!qsc) return;
    free(qsc->Q); qsc->Q = NULL;
    free(qsc->R); qsc->R = NULL;
    free(qsc->N); qsc->N = NULL;
    free(qsc->x_ref); qsc->x_ref = NULL;
    free(qsc->u_ref); qsc->u_ref = NULL;
}

void terminal_cost_free(terminal_cost_t *tc)
{
    if (!tc) return;
    free(tc->P); tc->P = NULL;
    free(tc->p); tc->p = NULL;
}
