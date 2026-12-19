#include "ag/selection/DistributionSelector.hpp"

#include "ag/diagnostics/Residuals.hpp"
#include "ag/stats/Descriptive.hpp"
#include "ag/stats/SpecialFunctions.hpp"

#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace ag::selection {

double estimateStudentTDF(const std::vector<double>& std_residuals) {
    if (std_residuals.empty()) {
        throw std::invalid_argument("Cannot estimate degrees of freedom from empty residuals");
    }

    // Near-Gaussian residuals give no support for heavy tails: the Student-t
    // log-likelihood surface is essentially flat in df, so any interior point
    // is arbitrary. Report a high df (Normal-like) rather than a meaningless
    // value. Excess kurtosis <= 0 means no heavier-than-Gaussian tails.
    constexpr double HIGH_DF = 100.0;
    if (std_residuals.size() >= 4 && ag::stats::kurtosis(std_residuals) <= 0.0) {
        return HIGH_DF;
    }

    // Objective: maximize Student-t log-likelihood w.r.t. df
    auto objective = [&](double df) -> double {
        if (df <= 2.0 || df > 100.0)
            return 1e10;  // Invalid df

        double ll = 0.0;

        // Log-likelihood for unit-variance Student-t (matches Likelihood.cpp parameterization):
        // ε_t / sqrt(h_t) ~ t(0, (df-2)/df, df), so log p(z) uses (df-2) in the denominator.
        for (double z : std_residuals) {
            ll += std::lgamma((df + 1.0) / 2.0) - std::lgamma(df / 2.0) -
                  0.5 * std::log((df - 2.0) * std::numbers::pi) -
                  ((df + 1.0) / 2.0) * std::log(1.0 + z * z / (df - 2.0));
        }

        return -ll;  // Negate for minimization
    };

    // Track the best (argmin) df actually evaluated rather than returning the
    // bracket midpoint, which is a worse df when the optimum sits at a bracket
    // boundary and is arbitrary on a flat surface.
    double best_df = 5.0;
    double best_obj = objective(best_df);
    auto consider = [&](double df) {
        double o = objective(df);
        if (o < best_obj) {
            best_obj = o;
            best_df = df;
        }
    };

    // Grid search over common df values (incl. the high-df boundary).
    for (double df : {3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, HIGH_DF}) {
        consider(df);
    }

    // Fine-tune with a golden section search around the best grid point.
    double a = std::max(3.0, best_df - 5.0);
    double b = std::min(HIGH_DF, best_df + 5.0);
    const double phi = (1.0 + std::sqrt(5.0)) / 2.0;
    const double resphi = 2.0 - phi;
    const double tol = 1e-5;

    double x1 = a + resphi * (b - a);
    double x2 = b - resphi * (b - a);
    double f1 = objective(x1);
    double f2 = objective(x2);
    consider(x1);
    consider(x2);

    while (std::abs(b - a) > tol) {
        if (f1 < f2) {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = a + resphi * (b - a);
            f1 = objective(x1);
            consider(x1);
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = b - resphi * (b - a);
            f2 = objective(x2);
            consider(x2);
        }
    }

    return best_df;
}

DistributionTestResult
compareDistributions(const ag::models::ArimaGarchSpec& spec,
                     const ag::models::composite::ArimaGarchParameters& params, const double* data,
                     std::size_t size) {
    if (data == nullptr) {
        throw std::invalid_argument("Data pointer cannot be null");
    }
    if (size == 0) {
        throw std::invalid_argument("Data size must be positive");
    }

    // Step 1: Compute standardized residuals
    auto residuals = ag::diagnostics::computeResiduals(spec, params, data, size);

    // Step 2: Estimate Student-t df
    double df = estimateStudentTDF(residuals.std_eps_t);

    // Step 3: Compute log-likelihoods. Both sums and both BICs run over the
    // standardized residuals: m = size - d of them, since the first d
    // observations only prime the differencing (issue #181).
    if (residuals.std_eps_t.empty()) {
        throw std::invalid_argument("Data size must exceed the differencing order");
    }
    const double n = static_cast<double>(residuals.std_eps_t.size());

    // Gaussian log-likelihood
    double normal_ll = -0.5 * n * std::log(2.0 * std::numbers::pi);
    for (double z : residuals.std_eps_t) {
        normal_ll -= 0.5 * z * z;
    }

    // Student-t log-likelihood using unit-variance parameterization (df-2 in denominator)
    double student_t_ll = 0.0;
    for (double z : residuals.std_eps_t) {
        student_t_ll += std::lgamma((df + 1.0) / 2.0) - std::lgamma(df / 2.0) -
                        0.5 * std::log((df - 2.0) * std::numbers::pi) -
                        ((df + 1.0) / 2.0) * std::log(1.0 + z * z / (df - 2.0));
    }

    // Step 4: Likelihood ratio test
    // H0: Gaussian (restricted), H1: Student-t (unrestricted)
    // LR = 2 * (LL_t - LL_n) ~ chi^2(1) under H0.
    // The Student-t fit uses an estimated df that does not exactly nest the
    // Gaussian at finite df, so student_t_ll < normal_ll (a negative LR) is
    // possible. A negative LR means "no evidence for the richer model"; clamp
    // it to 0 so the chi-square tail reports p = 1 rather than leaking a
    // spurious low p-value, and so the reported statistic is never negative.
    double lr_stat = 2.0 * (student_t_ll - normal_ll);
    if (lr_stat < 0.0) {
        lr_stat = 0.0;
    }
    double lr_p_value = ag::stats::chi_square_ccdf(lr_stat, 1.0);

    // Step 5: Information criteria
    int k_normal = spec.totalParamCount();
    int k_student_t = k_normal + 1;  // Extra df parameter

    double normal_aic = -2.0 * normal_ll + 2.0 * k_normal;
    double student_t_aic = -2.0 * student_t_ll + 2.0 * k_student_t;

    double normal_bic = -2.0 * normal_ll + k_normal * std::log(n);
    double student_t_bic = -2.0 * student_t_ll + k_student_t * std::log(n);

    // Step 6: Compute kurtosis
    double kurt = ag::stats::kurtosis(residuals.std_eps_t);

    // Step 7: Make recommendation. Only ever prefer Student-t when it actually
    // fits at least as well as Normal (student_t_ll >= normal_ll); a worse fit
    // must never be selected regardless of the IC/kurtosis heuristic.
    bool prefer_student_t = (student_t_ll >= normal_ll) &&
                            ((lr_p_value < 0.05) || ((student_t_bic < normal_bic) && (kurt > 1.0)));

    return DistributionTestResult{.prefer_student_t = prefer_student_t,
                                  .normal_ll = normal_ll,
                                  .student_t_ll = student_t_ll,
                                  .df = df,
                                  .lr_statistic = lr_stat,
                                  .lr_p_value = lr_p_value,
                                  .aic_improvement = normal_aic - student_t_aic,
                                  .bic_improvement = normal_bic - student_t_bic,
                                  .kurtosis = kurt};
}

}  // namespace ag::selection
