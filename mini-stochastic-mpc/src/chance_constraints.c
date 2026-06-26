#include "chance_constraints.h"
#include "stochastic_model.h"
#include "stochastic_mpc.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int cc_reformulate_gaussian_linear(
    const double *a, const double *mu, const double *Sigma,
    double c_orig, double epsilon, double *c_tight, size_t nx)
{
    if (!a || !mu || !Sigma || !c_tight || nx == 0) return -1;
    double sigma2 = 0.0;
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++)
            sigma2 += a[i] * Sigma[i * nx + j] * a[j];
    double sigma = sqrt(fmax(0.0, sigma2));
    if (epsilon <= 0.0) epsilon = 1e-10;
    if (epsilon >= 1.0) epsilon = 0.9999;
    double p = 1.0 - epsilon;
    double t;
    if (p > 0.5) {
        t = sqrt(-2.0 * log(1.0 - p));
        double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
        double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
        double num = c0 + c1 * t + c2 * t * t;
        double den = 1.0 + d1 * t + d2 * t * t + d3 * t * t * t;
        t = t - num / den;
    } else if (p < 0.5) {
        p = 1.0 - p;
        t = sqrt(-2.0 * log(1.0 - p));
        double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
        double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
        double num = c0 + c1 * t + c2 * t * t;
        double den = 1.0 + d1 * t + d2 * t * t + d3 * t * t * t;
        t = -(t - num / den);
    } else { t = 0.0; }
    double a_dot_mu = 0.0;
    for (size_t i = 0; i < nx; i++) a_dot_mu += a[i] * mu[i];
    *c_tight = c_orig - a_dot_mu - t * sigma;
    return (*c_tight > 0.0) ? 1 : 0;
}

int cc_reformulate_chebyshev_linear(
    const double *a, const double *mu, const double *Sigma,
    double c_orig, double epsilon, double *c_tight, size_t nx,
    int use_cantelli)
{
    if (!a || !mu || !Sigma || !c_tight || nx == 0) return -1;
    double sigma2 = 0.0;
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++)
            sigma2 += a[i] * Sigma[i * nx + j] * a[j];
    double sigma = sqrt(fmax(0.0, sigma2));
    if (epsilon <= 0.0) epsilon = 1e-10;
    double k;
    if (use_cantelli) {
        if (epsilon >= 1.0) return 1;
        k = sqrt(1.0 / epsilon - 1.0);
    } else {
        k = 1.0 / sqrt(epsilon);
    }
    double a_dot_mu = 0.0;
    for (size_t i = 0; i < nx; i++) a_dot_mu += a[i] * mu[i];
    *c_tight = c_orig - a_dot_mu - k * sigma;
    return (*c_tight > 0.0) ? 1 : 0;
}

int cc_scenario_feasibility_threshold(
    size_t n_violations, size_t n_samples,
    size_t d, double epsilon, double beta)
{
    if (n_samples == 0) return 0;
    double required_n = (2.0 / epsilon) * (d + log(1.0 / beta) +
        sqrt(2.0 * d * log(1.0 / beta)));
    if ((double)n_samples < required_n) return 0;
    size_t max_allowed = (size_t)floor(epsilon * n_samples);
    return (n_violations <= max_allowed) ? 1 : 0;
}

int cc_bonferroni_split(double joint_epsilon, size_t m, double *eps_per_con)
{
    if (!eps_per_con || m == 0 || joint_epsilon <= 0.0 || joint_epsilon >= 1.0)
        return -1;
    double eps_i = joint_epsilon / (double)m;
    for (size_t i = 0; i < m; i++) eps_per_con[i] = eps_i;
    return 0;
}

int cc_compute_horizon_tightening(
    const chance_constraint_set_t *cs,
    const double *A, const double *Sigma_w,
    int strategy,
    double *F_tight, double *h_tight,
    size_t nx, size_t nu, size_t N)
{
    if (!cs || !A || !Sigma_w || !F_tight || !h_tight || nx == 0 || N == 0)
        return -1;
    size_t n2 = nx * nx;
    double *Sigma_k = (double *)calloc((N + 1) * n2, sizeof(double));
    if (!Sigma_k) return -1;
    for (size_t k = 0; k < N; k++) {
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++) {
                double s = 0.0;
                for (size_t p = 0; p < nx; p++)
                    for (size_t q = 0; q < nx; q++)
                        s += A[i * nx + p] * Sigma_k[k * n2 + p * nx + q] * A[j * nx + q];
                Sigma_k[(k+1) * n2 + i * nx + j] = s + Sigma_w[i * nx + j];
            }
    }
    size_t n_con_per_step = 2 * nx + 2 * nu;
    for (size_t k = 0; k < N; k++) {
        double sigma_avg = 0.0;
        for (size_t i = 0; i < nx; i++)
            sigma_avg += Sigma_k[(k+1)*n2 + i*nx + i];
        sigma_avg = sqrt(fmax(0.0, sigma_avg / nx));
        double eps = cs->eps_state;
        double tau = 0.0;
        if (strategy == TIGHTENING_GAUSSIAN) {
            double p = 1.0 - eps;
            if (p <= 0.0) p = 1e-10;
            if (p >= 1.0) p = 0.9999;
            double t = sqrt(-2.0 * log(1.0 - p));
            double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
            double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
            double num = c0 + c1 * t + c2 * t * t;
            double den = 1.0 + d1 * t + d2 * t * t + d3 * t * t * t;
            if (p > 0.5) t = t - num / den;
            else t = -(t - num / den);
            tau = t * sigma_avg;
        } else if (strategy == TIGHTENING_CHEBYSHEV) {
            tau = sigma_avg / sqrt(fmax(1e-10, eps));
        }
        for (size_t i = 0; i < nx; i++) {
            double xmax = cs->x_max ? cs->x_max[i] : 1e10;
            double xmin = cs->x_min ? cs->x_min[i] : -1e10;
            h_tight[k * n_con_per_step + i] = xmax - tau;
            h_tight[k * n_con_per_step + nx + i] = -(xmin + tau);
        }
        for (size_t i = 0; i < nu; i++) {
            h_tight[k * n_con_per_step + 2*nx + i] =
                cs->u_max ? cs->u_max[i] : 1e10;
            h_tight[k * n_con_per_step + 2*nx + nu + i] =
                cs->u_min ? -cs->u_min[i] : 1e10;
        }
    }
    free(Sigma_k);
    return 0;
}

int cc_aposteriori_verify(
    const double *sol_decision, size_t N_test, double epsilon,
    constraint_check_fn check_fn, void *check_data)
{
    if (!sol_decision || !check_fn || N_test == 0 || epsilon <= 0.0) return -1;
    size_t violations = 0;
    double *sample = (double *)calloc(1, sizeof(double));
    for (size_t i = 0; i < N_test; i++) {
        if (!check_fn(sol_decision, sample, check_data)) violations++;
    }
    free(sample);
    size_t max_violations = (size_t)floor(epsilon * N_test);
    return (violations <= max_violations) ? 1 : 0;
}

int chance_constraint_set_init(chance_constraint_set_t *cs,
                                size_t nx, size_t nu, size_t horizon)
{
    if (!cs || nx == 0 || nu == 0) return -1;
    memset(cs, 0, sizeof(chance_constraint_set_t));
    cs->nx = nx; cs->nu = nu; cs->horizon = horizon;
    cs->eps_state = 0.05;
    cs->state_ctype = CHANCE_INDIVIDUAL;
    cs->u_min = (double *)calloc(nu, sizeof(double));
    cs->u_max = (double *)calloc(nu, sizeof(double));
    cs->x_min = (double *)calloc(nx, sizeof(double));
    cs->x_max = (double *)calloc(nx, sizeof(double));
    if (!cs->u_min || !cs->u_max || !cs->x_min || !cs->x_max) {
        chance_constraint_set_free(cs); return -1;
    }
    for (size_t i = 0; i < nu; i++) {
        cs->u_min[i] = -1e10; cs->u_max[i] = 1e10;
    }
    for (size_t i = 0; i < nx; i++) {
        cs->x_min[i] = -1e10; cs->x_max[i] = 1e10;
    }
    return 0;
}

void chance_constraint_set_free(chance_constraint_set_t *cs)
{
    if (!cs) return;
    if (cs->lin_constraints) {
        for (size_t i = 0; i < cs->n_lin; i++) {
            free(cs->lin_constraints[i].a);
            free(cs->lin_constraints[i].b);
        }
        free(cs->lin_constraints);
    }
    if (cs->poly_constraints) {
        for (size_t i = 0; i < cs->n_poly; i++) {
            free(cs->poly_constraints[i].F);
            free(cs->poly_constraints[i].G);
            free(cs->poly_constraints[i].h);
            free(cs->poly_constraints[i].epsilon_vec);
        }
        free(cs->poly_constraints);
    }
    if (cs->ellip_constraints) {
        for (size_t i = 0; i < cs->n_ellip; i++)
            free(cs->ellip_constraints[i].Q);
        free(cs->ellip_constraints);
    }
    free(cs->u_min); free(cs->u_max);
    free(cs->x_min); free(cs->x_max);
    memset(cs, 0, sizeof(chance_constraint_set_t));
}
