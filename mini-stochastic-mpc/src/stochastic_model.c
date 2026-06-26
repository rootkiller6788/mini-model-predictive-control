#include "stochastic_model.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double uniform_random(void) {
    return (double)rand() / (double)RAND_MAX;
}

static double gaussian_random_box_muller(void) {
    double u1 = uniform_random();
    double u2 = uniform_random();
    if (u1 < 1e-15) u1 = 1e-15;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

void stochastic_model_predict(
    const double *A, const double *B, const double *G,
    const double *mu_k, const double *Sigma_k,
    const double *u_k,
    const double *mu_w, const double *Sigma_w,
    double *mu_next, double *Sigma_next,
    size_t nx, size_t nu, size_t nw)
{
    for (size_t i = 0; i < nx; i++) {
        mu_next[i] = 0.0;
        for (size_t j = 0; j < nx; j++)
            mu_next[i] += A[i * nx + j] * mu_k[j];
        if (B && u_k)
            for (size_t j = 0; j < nu; j++)
                mu_next[i] += B[i * nu + j] * u_k[j];
        if (G && mu_w)
            for (size_t j = 0; j < nw; j++)
                mu_next[i] += G[i * nw + j] * mu_w[j];
    }
    double *tmp1 = (double *)calloc(nx * nx, sizeof(double));
    double *tmp2 = (double *)calloc(nx * nx, sizeof(double));
    if (!tmp1 || !tmp2) {
        free(tmp1); free(tmp2);
        for (size_t i = 0; i < nx * nx; i++) Sigma_next[i] = Sigma_k[i];
        return;
    }
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++) {
            tmp1[i * nx + j] = 0.0;
            for (size_t k = 0; k < nx; k++)
                tmp1[i * nx + j] += A[i * nx + k] * Sigma_k[k * nx + j];
        }
    for (size_t i = 0; i < nx; i++)
        for (size_t j = 0; j < nx; j++) {
            Sigma_next[i * nx + j] = 0.0;
            for (size_t k = 0; k < nx; k++)
                Sigma_next[i * nx + j] += tmp1[i * nx + k] * A[j * nx + k];
        }
    if (G && Sigma_w) {
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++) {
                tmp2[i * nx + j] = 0.0;
                for (size_t p = 0; p < nw; p++)
                    for (size_t q = 0; q < nw; q++)
                        tmp2[i * nx + j] += G[i * nw + p] * Sigma_w[p * nw + q] * G[j * nw + q];
                Sigma_next[i * nx + j] += tmp2[i * nx + j];
            }
    }
    free(tmp1); free(tmp2);
}

int stochastic_model_steady_state_cov(
    const double *A, const double *G_Sigma_Gt,
    double *Sigma_ss, size_t nx, size_t max_iter, double tol)
{
    if (!A || !G_Sigma_Gt || !Sigma_ss || nx == 0) return -1;
    size_t n2 = nx * nx;
    double *S_k = (double *)calloc(n2, sizeof(double));
    double *A_k = (double *)calloc(n2, sizeof(double));
    double *tmp = (double *)calloc(n2, sizeof(double));
    if (!S_k || !A_k || !tmp) { free(S_k); free(A_k); free(tmp); return -1; }
    memcpy(S_k, G_Sigma_Gt, n2 * sizeof(double));
    memcpy(A_k, A, n2 * sizeof(double));
    memcpy(Sigma_ss, S_k, n2 * sizeof(double));
    size_t iter;
    for (iter = 0; iter < max_iter; iter++) {
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++) {
                tmp[i * nx + j] = 0.0;
                for (size_t p = 0; p < nx; p++)
                    for (size_t q = 0; q < nx; q++)
                        tmp[i * nx + j] += A_k[i * nx + p] * S_k[p * nx + q] * A_k[j * nx + q];
            }
        double diff = 0.0;
        for (size_t i = 0; i < n2; i++) {
            double new_val = S_k[i] + tmp[i];
            diff += (new_val - Sigma_ss[i]) * (new_val - Sigma_ss[i]);
            Sigma_ss[i] = new_val;
        }
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++) {
                tmp[i * nx + j] = 0.0;
                for (size_t k = 0; k < nx; k++)
                    tmp[i * nx + j] += A_k[i * nx + k] * A_k[k * nx + j];
            }
        if (sqrt(diff) < tol) { iter++; break; }
        memcpy(S_k, Sigma_ss, n2 * sizeof(double));
        memcpy(A_k, tmp, n2 * sizeof(double));
    }
    free(S_k); free(A_k); free(tmp);
    return (iter < max_iter) ? (int)iter : -1;
}

void stochastic_model_block_covariance(
    const double *A, const double *Sigma_w,
    size_t N, double *Sigma_ij, size_t nx)
{
    size_t n2 = nx * nx;
    double *Sigma_marg = (double *)calloc((N + 1) * n2, sizeof(double));
    if (!Sigma_marg) return;
    for (size_t k = 0; k < N; k++) {
        for (size_t i = 0; i < nx; i++)
            for (size_t j = 0; j < nx; j++) {
                double s = 0.0;
                for (size_t p = 0; p < nx; p++)
                    for (size_t q = 0; q < nx; q++)
                        s += A[i * nx + p] * Sigma_marg[k * n2 + p * nx + q] * A[j * nx + q];
                Sigma_marg[(k+1) * n2 + i * nx + j] = s + Sigma_w[i * nx + j];
            }
    }
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < N; j++) {
            double *block_ij = &Sigma_ij[(i * N + j) * n2];
            size_t k_min = (i < j) ? i : j;
            memcpy(block_ij, &Sigma_marg[(k_min + 1) * n2], n2 * sizeof(double));
            if (i > j) {
                for (size_t d = 0; d < (i - j); d++) {
                    double *tmp_b = (double *)calloc(n2, sizeof(double));
                    if (!tmp_b) break;
                    for (size_t r = 0; r < nx; r++)
                        for (size_t c = 0; c < nx; c++) {
                            double s = 0.0;
                            for (size_t k = 0; k < nx; k++)
                                s += A[r * nx + k] * block_ij[k * nx + c];
                            tmp_b[r * nx + c] = s;
                        }
                    memcpy(block_ij, tmp_b, n2 * sizeof(double));
                    free(tmp_b);
                }
            } else if (j > i) {
                for (size_t d = 0; d < (j - i); d++) {
                    double *tmp_b = (double *)calloc(n2, sizeof(double));
                    if (!tmp_b) break;
                    for (size_t r = 0; r < nx; r++)
                        for (size_t c = 0; c < nx; c++) {
                            double s = 0.0;
                            for (size_t k = 0; k < nx; k++)
                                s += block_ij[r * nx + k] * A[c * nx + k];
                            tmp_b[r * nx + c] = s;
                        }
                    memcpy(block_ij, tmp_b, n2 * sizeof(double));
                    free(tmp_b);
                }
            }
        }
    }
    free(Sigma_marg);
}

void noise_model_sample(const noise_model_t *noise, double *sample_out, uint64_t seed)
{
    if (!noise || !sample_out) return;
    if (seed != 0) srand((unsigned int)seed);
    else srand((unsigned int)time(NULL));
    size_t dim = noise->dim;
    switch (noise->dist) {
    case NOISE_GAUSSIAN: {
        double *z = (double *)calloc(dim, sizeof(double));
        if (!z) return;
        for (size_t i = 0; i < dim; i++) z[i] = gaussian_random_box_muller();
        double *L = (double *)calloc(dim * dim, sizeof(double));
        if (!L) { free(z); return; }
        if (noise->covariance) {
            memcpy(L, noise->covariance, dim * dim * sizeof(double));
            for (size_t j = 0; j < dim; j++) {
                double sum = 0.0;
                for (size_t k = 0; k < j; k++)
                    sum += L[j * dim + k] * L[j * dim + k];
                double diag = L[j * dim + j] - sum;
                L[j * dim + j] = (diag > 0.0) ? sqrt(diag) : 0.0;
                if (L[j * dim + j] > 0.0) {
                    for (size_t i = j + 1; i < dim; i++) {
                        sum = 0.0;
                        for (size_t k = 0; k < j; k++)
                            sum += L[i * dim + k] * L[j * dim + k];
                        L[i * dim + j] = (L[i * dim + j] - sum) / L[j * dim + j];
                    }
                }
            }
            for (size_t i = 0; i < dim; i++) {
                sample_out[i] = noise->mean ? noise->mean[i] : 0.0;
                for (size_t j = 0; j <= i; j++)
                    sample_out[i] += L[i * dim + j] * z[j];
            }
        } else {
            for (size_t i = 0; i < dim; i++)
                sample_out[i] = (noise->mean ? noise->mean[i] : 0.0) + z[i];
        }
        free(z); free(L);
        break;
    }
    case NOISE_UNIFORM:
        for (size_t i = 0; i < dim; i++) {
            double lo = noise->support_lb ? noise->support_lb[i] : -1.0;
            double hi = noise->support_ub ? noise->support_ub[i] : 1.0;
            sample_out[i] = lo + uniform_random() * (hi - lo);
        }
        break;
    case NOISE_LAPLACE:
        for (size_t i = 0; i < dim; i++) {
            double u = uniform_random() - 0.5;
            double mu = noise->mean ? noise->mean[i] : 0.0;
            double b = noise->covariance ? sqrt(noise->covariance[i * dim + i] / 2.0) : 1.0;
            sample_out[i] = mu - b * ((u > 0) ? 1.0 : -1.0) * log(1.0 - 2.0 * fabs(u));
        }
        break;
    case NOISE_EMPIRICAL:
        if (noise->samples && noise->n_samples > 0) {
            size_t idx = (size_t)(uniform_random() * noise->n_samples);
            if (idx >= noise->n_samples) idx = noise->n_samples - 1;
            for (size_t i = 0; i < dim; i++)
                sample_out[i] = noise->samples[idx * dim + i];
        }
        break;
    default:
        for (size_t i = 0; i < dim; i++) sample_out[i] = 0.0;
        break;
    }
}

double noise_model_quantile(noise_distribution_t dist, double p, const double *params)
{
    if (p <= 0.0) return -1e300;
    if (p >= 1.0) return 1e300;
    switch (dist) {
    case NOISE_GAUSSIAN: {
        double mu = params ? params[0] : 0.0;
        double sigma = (params && params[1] > 0.0) ? params[1] : 1.0;
        double pt = (p > 0.5) ? p : 1.0 - p;
        double t = sqrt(-2.0 * log(1.0 - pt));
        double c0 = 2.515517, c1 = 0.802853, c2 = 0.010328;
        double d1 = 1.432788, d2 = 0.189269, d3 = 0.001308;
        double num = c0 + c1 * t + c2 * t * t;
        double den = 1.0 + d1 * t + d2 * t * t + d3 * t * t * t;
        t = t - num / den;
        return mu + sigma * ((p > 0.5) ? t : -t);
    }
    case NOISE_UNIFORM: {
        double a = params ? params[0] : 0.0;
        double b = params ? params[1] : 1.0;
        return a + p * (b - a);
    }
    case NOISE_LAPLACE: {
        double mu = params ? params[0] : 0.0;
        double b = (params && params[1] > 0.0) ? params[1] : 1.0;
        return (p <= 0.5) ? mu + b * log(2.0 * p)
                          : mu - b * log(2.0 * (1.0 - p));
    }
    case NOISE_STUDENT_T: {
        double mu = params ? params[0] : 0.0;
        double scale = (params && params[1] > 0.0) ? params[1] : 1.0;
        double nu = (params && params[2] > 0.0) ? params[2] : 4.0;
        double z = noise_model_quantile(NOISE_GAUSSIAN, p, NULL);
        double correction = (z * z * z + z) / (4.0 * nu);
        return mu + scale * (z + correction);
    }
    default:
        return 0.0;
    }
}

void noise_model_free(noise_model_t *noise)
{
    if (!noise) return;
    free(noise->mean); noise->mean = NULL;
    free(noise->covariance); noise->covariance = NULL;
    free(noise->support_lb); noise->support_lb = NULL;
    free(noise->support_ub); noise->support_ub = NULL;
    free(noise->samples); noise->samples = NULL;
}

void stochastic_linear_system_free(stochastic_linear_system_t *sys)
{
    if (!sys) return;
    free(sys->A); sys->A = NULL;
    free(sys->B); sys->B = NULL;
    free(sys->G); sys->G = NULL;
    free(sys->C); sys->C = NULL;
    noise_model_free(&sys->w);
    noise_model_free(&sys->v);
    free(sys->x0_mean); sys->x0_mean = NULL;
    free(sys->x0_cov); sys->x0_cov = NULL;
}

void multiplicative_noise_system_free(multiplicative_noise_system_t *sys)
{
    if (!sys) return;
    stochastic_linear_system_free(&sys->nominal);
    if (sys->A_noise) {
        for (size_t j = 0; j < sys->n_noise_modes; j++) free(sys->A_noise[j]);
        free(sys->A_noise);
    }
    if (sys->B_noise) {
        for (size_t j = 0; j < sys->n_noise_modes; j++) free(sys->B_noise[j]);
        free(sys->B_noise);
    }
    free(sys->noise_variance);
    memset(sys, 0, sizeof(multiplicative_noise_system_t));
}

void jump_markov_system_free(jump_markov_system_t *jmls)
{
    if (!jmls) return;
    if (jmls->modes)
        for (size_t m = 0; m < jmls->n_modes; m++)
            stochastic_linear_system_free(&jmls->modes[m]);
    free(jmls->modes); free(jmls->Pi); free(jmls->stationary_dist);
    memset(jmls, 0, sizeof(jump_markov_system_t));
}
