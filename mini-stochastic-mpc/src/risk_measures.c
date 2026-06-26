#include "risk_measures.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <float.h>

static int compare_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

void risk_sort_samples(double *samples, size_t n)
{
    if (!samples || n <= 1) return;
    qsort(samples, n, sizeof(double), compare_double);
}

double risk_compute_expectation(const double *samples, size_t n)
{
    if (!samples || n == 0) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) sum += samples[i];
    return sum / (double)n;
}

double risk_compute_variance(const double *samples, size_t n)
{
    if (!samples || n <= 1) return 0.0;
    double mean = 0.0, M2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double delta = samples[i] - mean;
        mean += delta / (double)(i + 1);
        double delta2 = samples[i] - mean;
        M2 += delta * delta2;
    }
    return M2 / (double)(n - 1);
}

double risk_compute_var(const double *samples, size_t n, double alpha)
{
    if (!samples || n == 0 || alpha <= 0.0 || alpha >= 1.0) return 0.0;
    size_t idx = (size_t)ceil(alpha * n);
    if (idx < 1) idx = 1;
    if (idx > n) idx = n;
    double *sorted = (double *)malloc(n * sizeof(double));
    if (!sorted) return 0.0;
    memcpy(sorted, samples, n * sizeof(double));
    risk_sort_samples(sorted, n);
    double var = sorted[idx - 1];
    free(sorted);
    return var;
}

double risk_compute_cvar(const double *samples, size_t n, double alpha)
{
    if (!samples || n == 0 || alpha <= 0.0 || alpha >= 1.0) return 0.0;
    double *sorted = (double *)malloc(n * sizeof(double));
    if (!sorted) return 0.0;
    memcpy(sorted, samples, n * sizeof(double));
    risk_sort_samples(sorted, n);
    size_t idx = (size_t)ceil(alpha * n);
    if (idx < 1) idx = 1;
    if (idx > n) idx = n;
    double sum = 0.0;
    size_t count = 0;
    for (size_t i = idx - 1; i < n; i++) { sum += sorted[i]; count++; }
    double cvar = (count > 0) ? sum / (double)count : 0.0;
    free(sorted);
    return cvar;
}

double risk_compute_entropic(const double *samples, size_t n, double theta)
{
    if (!samples || n == 0 || theta <= 0.0) return 0.0;
    double max_val = -DBL_MAX;
    for (size_t i = 0; i < n; i++)
        if (samples[i] > max_val) max_val = samples[i];
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += exp(theta * (samples[i] - max_val));
    return max_val + log(sum / (double)n) / theta;
}

double risk_compute_semivariance(const double *samples, size_t n, double threshold)
{
    if (!samples || n == 0) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double excess = samples[i] - threshold;
        if (excess > 0.0) sum += excess * excess;
    }
    return sum / (double)n;
}

int risk_cvar_optimization_form(const double *losses, size_t n, double alpha,
                                double *cvar_out, double *var_out)
{
    if (!losses || n == 0 || !cvar_out || !var_out || alpha <= 0.0 || alpha >= 1.0)
        return -1;
    double *sorted = (double *)malloc(n * sizeof(double));
    if (!sorted) return -1;
    memcpy(sorted, losses, n * sizeof(double));
    risk_sort_samples(sorted, n);
    size_t idx = (size_t)ceil(alpha * n);
    if (idx < 1) idx = 1;
    if (idx > n) idx = n;
    double t_opt = sorted[idx - 1];
    double sum_excess = 0.0;
    for (size_t i = 0; i < n; i++) {
        double excess = losses[i] - t_opt;
        if (excess > 0.0) sum_excess += excess;
    }
    *var_out = t_opt;
    *cvar_out = t_opt + sum_excess / ((1.0 - alpha) * (double)n);
    free(sorted);
    return 0;
}

int risk_efficient_frontier(const double *samples, size_t n,
                            risk_measure_type_t risk_type,
                            const double *lambdas, size_t n_lambdas,
                            double *frontier_out)
{
    if (!samples || !lambdas || !frontier_out || n == 0) return -1;
    double mu = risk_compute_expectation(samples, n);
    for (size_t li = 0; li < n_lambdas; li++) {
        double lambda = lambdas[li], risk_val = 0.0;
        switch (risk_type) {
        case RISK_VARIANCE:   risk_val = risk_compute_variance(samples, n); break;
        case RISK_CVAR:       risk_val = risk_compute_cvar(samples, n, 0.95); break;
        case RISK_VAR:        risk_val = risk_compute_var(samples, n, 0.95); break;
        case RISK_ENTROPIC:   risk_val = risk_compute_entropic(samples, n, 1.0); break;
        case RISK_SEMIVARIANCE: risk_val = risk_compute_semivariance(samples, n, mu); break;
        default:              risk_val = risk_compute_variance(samples, n); break;
        }
        frontier_out[2 * li] = mu;
        frontier_out[2 * li + 1] = mu + lambda * risk_val;
    }
    return 0;
}

int risk_stochastic_dominance(const double *samples_a, size_t n_a,
                              const double *samples_b, size_t n_b)
{
    if (!samples_a || !samples_b || n_a == 0 || n_b == 0) return 0;
    double *sorted_a = (double *)malloc(n_a * sizeof(double));
    double *sorted_b = (double *)malloc(n_b * sizeof(double));
    if (!sorted_a || !sorted_b) { free(sorted_a); free(sorted_b); return 0; }
    memcpy(sorted_a, samples_a, n_a * sizeof(double));
    memcpy(sorted_b, samples_b, n_b * sizeof(double));
    risk_sort_samples(sorted_a, n_a);
    risk_sort_samples(sorted_b, n_b);
    int a_dominates = 1, b_dominates = 1;
    size_t ia = 0, ib = 0;
    while (ia < n_a || ib < n_b) {
        double t_a = (ia < n_a) ? sorted_a[ia] : DBL_MAX;
        double t_b = (ib < n_b) ? sorted_b[ib] : DBL_MAX;
        double t = (t_a < t_b) ? t_a : t_b;
        while (ia < n_a && sorted_a[ia] <= t) ia++;
        while (ib < n_b && sorted_b[ib] <= t) ib++;
        double Fa = (double)ia / (double)n_a;
        double Fb = (double)ib / (double)n_b;
        if (Fa > Fb + 1e-10) a_dominates = 0;
        if (Fb > Fa + 1e-10) b_dominates = 0;
    }
    free(sorted_a); free(sorted_b);
    if (a_dominates && !b_dominates) return 1;
    if (b_dominates && !a_dominates) return -1;
    return 0;
}

void risk_summary_statistics(const double *samples, size_t n, double *stats)
{
    if (!samples || !stats || n == 0) return;
    double min_val = DBL_MAX, max_val = -DBL_MAX, sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double x = samples[i];
        if (x < min_val) min_val = x;
        if (x > max_val) max_val = x;
        sum += x;
    }
    double mean = sum / (double)n;
    double sum2 = 0.0, sum3 = 0.0, sum4 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = samples[i] - mean, d2 = d * d;
        sum2 += d2; sum3 += d2 * d; sum4 += d2 * d2;
    }
    double var = sum2 / (double)(n - 1);
    double std = sqrt(var);
    double skew = (std > 1e-15) ? (sum3 / (double)n) / (std * std * std) : 0.0;
    double kurt = (var > 1e-15) ? (sum4 / (double)n) / (var * var) - 3.0 : 0.0;
    stats[0] = min_val; stats[1] = max_val; stats[2] = mean;
    stats[3] = var; stats[4] = skew; stats[5] = kurt;
}
