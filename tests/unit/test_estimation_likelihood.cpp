#include "ag/estimation/Likelihood.hpp"
#include "ag/estimation/Optimizer.hpp"

#include <cmath>
#include <random>
#include <vector>

#include "test_framework.hpp"

using ag::estimation::ArimaGarchLikelihood;
using ag::models::ArimaGarchSpec;
using ag::models::arima::ArimaParameters;
using ag::models::garch::GarchParameters;

// ============================================================================
// ArimaGarchLikelihood Construction Tests
// ============================================================================

// Test construction with valid spec
TEST(likelihood_construction) {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    REQUIRE(likelihood.getSpec().arimaSpec.p == 1);
    REQUIRE(likelihood.getSpec().arimaSpec.d == 0);
    REQUIRE(likelihood.getSpec().arimaSpec.q == 1);
    REQUIRE(likelihood.getSpec().garchSpec.p == 1);
    REQUIRE(likelihood.getSpec().garchSpec.q == 1);
}

// ============================================================================
// Likelihood Computation Tests - White Noise with Constant Variance
// ============================================================================

// Test ARIMA(0,0,0)-GARCH(1,1) with small coefficients (nearly constant variance)
TEST(likelihood_white_noise_constant_variance) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    // Simple white noise data with zero mean
    std::vector<double> data = {0.5, -0.3, 0.2, -0.1, 0.4, -0.6, 0.1, 0.3, -0.2, 0.5};

    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.095;          // Nearly constant variance h_t ≈ 0.1
    garch_params.alpha_coef[0] = 0.001;  // Very small ARCH coefficient
    garch_params.beta_coef[0] = 0.001;   // Very small GARCH coefficient

    double nll = likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params,
                                                         garch_params);

    // Verify NLL is finite (can be positive or negative)
    REQUIRE(std::isfinite(nll));
}

// ============================================================================
// Likelihood Computation Tests - ARIMA with Constant Variance
// ============================================================================

// Test ARIMA(1,0,0)-GARCH(1,1) - AR(1) with nearly constant variance
TEST(likelihood_ar1_constant_variance) {
    ArimaGarchSpec spec(1, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    // Generate AR(1) data: y_t = 0.5 + 0.7*y_{t-1} + ε_t
    std::vector<double> data = {1.0, 1.2, 1.35, 1.445, 1.5115, 1.55805, 1.590635};

    ArimaParameters arima_params(1, 0);
    arima_params.intercept = 0.5;
    arima_params.ar_coef[0] = 0.7;

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.048;  // Nearly constant variance
    garch_params.alpha_coef[0] = 0.001;
    garch_params.beta_coef[0] = 0.001;

    double nll = likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params,
                                                         garch_params);

    // NLL should be finite (can be positive or negative)
    REQUIRE(std::isfinite(nll));
}

// ============================================================================
// Likelihood Computation Tests - GARCH Effects
// ============================================================================

// Test ARIMA(0,0,0)-GARCH(1,1) - White noise with time-varying variance
TEST(likelihood_white_noise_garch11) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    // White noise data with zero mean
    std::vector<double> data = {0.5, -0.8, 0.3, -0.4, 0.6, -0.5, 0.2, 0.7, -0.3, 0.4};

    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.01;
    garch_params.alpha_coef[0] = 0.1;  // ARCH(1) coefficient
    garch_params.beta_coef[0] = 0.85;  // GARCH(1) coefficient

    double nll = likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params,
                                                         garch_params);

    // NLL should be finite (can be positive or negative)
    REQUIRE(std::isfinite(nll));
}

// ============================================================================
// Likelihood Comparison Tests - Parameter Sensitivity
// ============================================================================

// Test that NLL decreases when variance matches data better
TEST(likelihood_variance_sensitivity) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    // Data with moderate variance
    std::vector<double> data = {0.3, -0.2, 0.4, -0.3, 0.5, -0.4, 0.2, 0.3, -0.1, 0.4};

    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;

    // Compute sample variance (assuming zero mean)
    double variance = 0.0;
    for (double x : data) {
        variance += x * x;
    }
    variance /= data.size();

    // Test with variance much smaller than true (high persistence)
    GarchParameters params_low(1, 1);
    params_low.omega = variance * 0.002;  // Very small omega
    params_low.alpha_coef[0] = 0.05;
    params_low.beta_coef[0] = 0.93;  // High persistence
    double nll_low =
        likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params, params_low);

    // Test with variance close to true (low persistence)
    GarchParameters params_good(1, 1);
    params_good.omega = variance * 0.9;  // Close to sample variance
    params_good.alpha_coef[0] = 0.05;
    params_good.beta_coef[0] = 0.05;  // Low persistence
    double nll_good = likelihood.computeNegativeLogLikelihood(data.data(), data.size(),
                                                              arima_params, params_good);

    // Test with variance much larger than true (high persistence)
    GarchParameters params_high(1, 1);
    params_high.omega = variance * 0.1;  // Large omega
    params_high.alpha_coef[0] = 0.05;
    params_high.beta_coef[0] = 0.93;  // High persistence
    double nll_high = likelihood.computeNegativeLogLikelihood(data.data(), data.size(),
                                                              arima_params, params_high);

    // NLL should be smallest for variance close to true
    REQUIRE(nll_good < nll_low);
    REQUIRE(nll_good < nll_high);
}

// Test that NLL decreases near true ARIMA parameters
TEST(likelihood_arima_parameter_sensitivity) {
    ArimaGarchSpec spec(1, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    // Generate synthetic AR(1) data: y_t = 1.0 + 0.6*y_{t-1} + ε_t
    std::mt19937 rng(12345);
    std::normal_distribution<double> dist(0.0, 0.3);

    std::vector<double> data;
    data.reserve(100);
    double y = 0.0;
    for (int i = 0; i < 100; ++i) {
        y = 1.0 + 0.6 * y + dist(rng);
        data.push_back(y);
    }

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.09;
    garch_params.alpha_coef[0] = 0.005;
    garch_params.beta_coef[0] = 0.005;

    // Test with true parameters
    ArimaParameters params_true(1, 0);
    params_true.intercept = 1.0;
    params_true.ar_coef[0] = 0.6;
    double nll_true = likelihood.computeNegativeLogLikelihood(data.data(), data.size(), params_true,
                                                              garch_params);

    // Test with incorrect parameters
    ArimaParameters params_wrong1(1, 0);
    params_wrong1.intercept = 0.5;
    params_wrong1.ar_coef[0] = 0.6;
    double nll_wrong1 = likelihood.computeNegativeLogLikelihood(data.data(), data.size(),
                                                                params_wrong1, garch_params);

    ArimaParameters params_wrong2(1, 0);
    params_wrong2.intercept = 1.0;
    params_wrong2.ar_coef[0] = 0.3;
    double nll_wrong2 = likelihood.computeNegativeLogLikelihood(data.data(), data.size(),
                                                                params_wrong2, garch_params);

    // NLL should be smaller for true parameters
    REQUIRE(nll_true < nll_wrong1);
    REQUIRE(nll_true < nll_wrong2);
}

// Test that NLL decreases near true GARCH parameters
TEST(likelihood_garch_parameter_sensitivity) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    // Generate synthetic GARCH(1,1) data
    std::mt19937 rng(54321);
    std::normal_distribution<double> std_normal(0.0, 1.0);

    double omega_true = 0.02;
    double alpha_true = 0.15;
    double beta_true = 0.8;

    std::vector<double> data;
    data.reserve(200);
    double h = omega_true / (1.0 - alpha_true - beta_true);  // Unconditional variance
    for (int i = 0; i < 200; ++i) {
        double z = std_normal(rng);
        double eps = std::sqrt(h) * z;
        data.push_back(eps);
        h = omega_true + alpha_true * eps * eps + beta_true * h;
    }

    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;

    // Test with true parameters
    GarchParameters params_true(1, 1);
    params_true.omega = omega_true;
    params_true.alpha_coef[0] = alpha_true;
    params_true.beta_coef[0] = beta_true;
    double nll_true = likelihood.computeNegativeLogLikelihood(data.data(), data.size(),
                                                              arima_params, params_true);

    // Test with incorrect parameters
    GarchParameters params_wrong1(1, 1);
    params_wrong1.omega = omega_true * 2.0;
    params_wrong1.alpha_coef[0] = alpha_true;
    params_wrong1.beta_coef[0] = beta_true * 0.5;
    double nll_wrong1 = likelihood.computeNegativeLogLikelihood(data.data(), data.size(),
                                                                arima_params, params_wrong1);

    GarchParameters params_wrong2(1, 1);
    params_wrong2.omega = omega_true;
    params_wrong2.alpha_coef[0] = alpha_true * 0.5;
    params_wrong2.beta_coef[0] = beta_true;
    double nll_wrong2 = likelihood.computeNegativeLogLikelihood(data.data(), data.size(),
                                                                arima_params, params_wrong2);

    // NLL should be smaller for true parameters
    REQUIRE(nll_true < nll_wrong1);
    REQUIRE(nll_true < nll_wrong2);
}

// ============================================================================
// Error Handling Tests
// ============================================================================

// Test null data pointer
TEST(likelihood_null_data) {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    ArimaParameters arima_params(1, 1);
    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.1;

    bool caught = false;
    try {
        likelihood.computeNegativeLogLikelihood(nullptr, 10, arima_params, garch_params);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    REQUIRE(caught);
}

// Test zero data size
TEST(likelihood_zero_size) {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    std::vector<double> data = {1.0};
    ArimaParameters arima_params(1, 1);
    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.1;

    bool caught = false;
    try {
        likelihood.computeNegativeLogLikelihood(data.data(), 0, arima_params, garch_params);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    REQUIRE(caught);
}

// Test invalid GARCH parameters (negative omega)
TEST(likelihood_invalid_garch_params) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);

    std::vector<double> data = {0.5, -0.3, 0.2};
    ArimaParameters arima_params(0, 0);
    GarchParameters garch_params(1, 1);
    garch_params.omega = -0.1;  // Invalid: omega must be > 0
    garch_params.alpha_coef[0] = 0.1;
    garch_params.beta_coef[0] = 0.8;

    bool caught = false;
    try {
        likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params,
                                                garch_params);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    REQUIRE(caught);
}

// ============================================================================
// Student-t Distribution Tests
// ============================================================================

// Test construction with Student-t distribution
TEST(likelihood_construction_studentt) {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ag::estimation::ArimaGarchLikelihood likelihood(
        spec, ag::estimation::InnovationDistribution::StudentT);

    REQUIRE(likelihood.getSpec().arimaSpec.p == 1);
    REQUIRE(likelihood.getSpec().arimaSpec.d == 0);
    REQUIRE(likelihood.getSpec().arimaSpec.q == 1);
    REQUIRE(likelihood.getSpec().garchSpec.p == 1);
    REQUIRE(likelihood.getSpec().garchSpec.q == 1);
    REQUIRE(likelihood.getDistribution() == ag::estimation::InnovationDistribution::StudentT);
}

// Test Student-t likelihood computation with valid df
TEST(likelihood_studentt_basic) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ag::estimation::ArimaGarchLikelihood likelihood(
        spec, ag::estimation::InnovationDistribution::StudentT);

    // White noise data with zero mean
    std::vector<double> data = {0.5, -0.8, 0.3, -0.4, 0.6, -0.5, 0.2, 0.7, -0.3, 0.4};

    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.01;
    garch_params.alpha_coef[0] = 0.1;
    garch_params.beta_coef[0] = 0.85;

    double df = 5.0;  // Degrees of freedom
    double nll = likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params,
                                                         garch_params, df);

    // NLL should be finite
    REQUIRE(std::isfinite(nll));
}

// Test invalid df (df <= 2)
TEST(likelihood_studentt_invalid_df) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ag::estimation::ArimaGarchLikelihood likelihood(
        spec, ag::estimation::InnovationDistribution::StudentT);

    std::vector<double> data = {0.5, -0.3, 0.2};
    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.1;
    garch_params.alpha_coef[0] = 0.1;
    garch_params.beta_coef[0] = 0.8;

    bool caught = false;
    try {
        double df = 2.0;  // Invalid: df must be > 2
        likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params,
                                                garch_params, df);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    REQUIRE(caught);

    // Also test df = 1.0
    caught = false;
    try {
        double df = 1.0;  // Invalid: df must be > 2
        likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params,
                                                garch_params, df);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    REQUIRE(caught);
}

// Test Student-t with ARIMA(1,0,0)-GARCH(1,1)
TEST(likelihood_studentt_ar1_garch11) {
    ArimaGarchSpec spec(1, 0, 0, 1, 1);
    ag::estimation::ArimaGarchLikelihood likelihood(
        spec, ag::estimation::InnovationDistribution::StudentT);

    // Generate AR(1) data: y_t = 0.5 + 0.7*y_{t-1} + ε_t
    std::vector<double> data = {1.0, 1.2, 1.35, 1.445, 1.5115, 1.55805, 1.590635};

    ArimaParameters arima_params(1, 0);
    arima_params.intercept = 0.5;
    arima_params.ar_coef[0] = 0.7;

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.048;
    garch_params.alpha_coef[0] = 0.001;
    garch_params.beta_coef[0] = 0.001;

    double df = 4.0;
    double nll = likelihood.computeNegativeLogLikelihood(data.data(), data.size(), arima_params,
                                                         garch_params, df);

    // NLL should be finite
    REQUIRE(std::isfinite(nll));
}

// Test that Student-t likelihood differs from Normal likelihood
TEST(likelihood_studentt_vs_normal) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);

    // Create Normal likelihood
    ag::estimation::ArimaGarchLikelihood likelihood_normal(
        spec, ag::estimation::InnovationDistribution::Normal);

    // Create Student-t likelihood
    ag::estimation::ArimaGarchLikelihood likelihood_studentt(
        spec, ag::estimation::InnovationDistribution::StudentT);

    // Data with outliers (Student-t should handle better)
    std::vector<double> data = {0.1, -0.2, 0.15, -0.1, 3.0, -0.1, 0.2, -2.5, 0.1, 0.05};

    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.1;
    garch_params.alpha_coef[0] = 0.1;
    garch_params.beta_coef[0] = 0.8;

    double nll_normal = likelihood_normal.computeNegativeLogLikelihood(data.data(), data.size(),
                                                                       arima_params, garch_params);

    double df = 5.0;
    double nll_studentt = likelihood_studentt.computeNegativeLogLikelihood(
        data.data(), data.size(), arima_params, garch_params, df);

    // Both should be finite
    REQUIRE(std::isfinite(nll_normal));
    REQUIRE(std::isfinite(nll_studentt));

    // They should produce different likelihood values
    REQUIRE(nll_normal != nll_studentt);
}

// Test Student-t with varying df (as df increases, should approach Normal)
TEST(likelihood_studentt_df_sensitivity) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ag::estimation::ArimaGarchLikelihood likelihood_studentt(
        spec, ag::estimation::InnovationDistribution::StudentT);

    std::vector<double> data = {0.2, -0.3, 0.1, -0.15, 0.25, -0.2, 0.1, 0.3, -0.1, 0.2};

    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;

    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.09;
    garch_params.alpha_coef[0] = 0.05;
    garch_params.beta_coef[0] = 0.05;

    // Test with low df (heavy tails)
    double df_low = 3.0;
    double nll_studentt_low = likelihood_studentt.computeNegativeLogLikelihood(
        data.data(), data.size(), arima_params, garch_params, df_low);

    // Test with medium df
    double df_med = 10.0;
    double nll_studentt_med = likelihood_studentt.computeNegativeLogLikelihood(
        data.data(), data.size(), arima_params, garch_params, df_med);

    // Test with high df (approaching Normal)
    double df_high = 100.0;
    double nll_studentt_high = likelihood_studentt.computeNegativeLogLikelihood(
        data.data(), data.size(), arima_params, garch_params, df_high);

    // All should be finite
    REQUIRE(std::isfinite(nll_studentt_low));
    REQUIRE(std::isfinite(nll_studentt_med));
    REQUIRE(std::isfinite(nll_studentt_high));

    // Verify that different df values give different results
    REQUIRE(nll_studentt_low != nll_studentt_med);
    REQUIRE(nll_studentt_med != nll_studentt_high);
}

// ============================================================================
// The documented definition (#164): the complete Normal log-likelihood,
// including -0.5*log(2*pi) per observation, checked against values computed
// independently from the formula in Likelihood.hpp and docs/model_selection.md.
// ============================================================================

namespace {

const std::vector<double> kDefinitionData = {0.5, -0.3, 0.2, -0.1, 0.4, -0.6, 0.1, 0.3, -0.2, 0.5};

// GARCH(1,1) recursion as documented: h_0 the unconditional variance (or the
// sample variance when it does not exist), pre-sample squared residual 0.
std::vector<double> referenceGarch11(const std::vector<double>& eps, double omega, double alpha,
                                     double beta) {
    double h_prev = omega / (1.0 - alpha - beta);
    if (!(alpha + beta < 1.0 - 1e-10)) {
        double mean = 0.0;
        for (double e : eps) {
            mean += e;
        }
        mean /= static_cast<double>(eps.size());
        double ss = 0.0;
        for (double e : eps) {
            ss += (e - mean) * (e - mean);
        }
        h_prev = ss / static_cast<double>(eps.size() - 1);
    }
    double eps2_prev = 0.0;
    std::vector<double> h;
    for (double e : eps) {
        const double h_t = omega + alpha * eps2_prev + beta * h_prev;
        h.push_back(h_t);
        h_prev = h_t;
        eps2_prev = e * e;
    }
    return h;
}

double referenceNormalNll(const std::vector<double>& eps, const std::vector<double>& h) {
    const double log_2pi = std::log(2.0 * 3.14159265358979323846);
    double nll = 0.0;
    for (std::size_t t = 0; t < eps.size(); ++t) {
        nll += 0.5 * (log_2pi + std::log(h[t]) + eps[t] * eps[t] / h[t]);
    }
    return nll;
}

bool relativelyEqual(double a, double b, double rel) {
    return std::abs(a - b) <= rel * std::abs(b);
}

}  // namespace

TEST(likelihood_normal_includes_log_2pi_garch11) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);
    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;
    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.05;
    garch_params.alpha_coef[0] = 0.1;
    garch_params.beta_coef[0] = 0.8;

    const double nll = likelihood.computeNegativeLogLikelihood(
        kDefinitionData.data(), kDefinitionData.size(), arima_params, garch_params);

    const auto h = referenceGarch11(kDefinitionData, 0.05, 0.1, 0.8);
    REQUIRE(relativelyEqual(nll, referenceNormalNll(kDefinitionData, h), 1e-12));
    // The same value computed by hand outside this code base (Python, from the
    // documented formula).
    REQUIRE(relativelyEqual(nll, 6.02078856084431, 1e-12));
}

TEST(likelihood_normal_sums_over_differenced_observations) {
    // ARIMA(1,1,0)-GARCH(1,1): the 10 observations are differenced once, and
    // the 9 differences, not the 10 levels, enter the sum.
    ArimaGarchSpec spec(1, 1, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);
    ArimaParameters arima_params(1, 0);
    arima_params.intercept = 0.01;
    arima_params.ar_coef[0] = 0.3;
    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.05;
    garch_params.alpha_coef[0] = 0.1;
    garch_params.beta_coef[0] = 0.8;

    const double nll = likelihood.computeNegativeLogLikelihood(
        kDefinitionData.data(), kDefinitionData.size(), arima_params, garch_params);

    std::vector<double> eps;
    double w_prev = 0.0;  // pre-sample value of the differenced series
    for (std::size_t i = 1; i < kDefinitionData.size(); ++i) {
        const double w = kDefinitionData[i] - kDefinitionData[i - 1];
        eps.push_back(w - (0.01 + 0.3 * w_prev));
        w_prev = w;
    }
    REQUIRE(eps.size() == 9);
    const auto h = referenceGarch11(eps, 0.05, 0.1, 0.8);
    REQUIRE(relativelyEqual(nll, referenceNormalNll(eps, h), 1e-12));
    REQUIRE(relativelyEqual(nll, 10.388929670093328, 1e-12));
}

TEST(likelihood_normal_without_garch_uses_mean_squared_residual) {
    ArimaGarchSpec spec(0, 0, 0, 0, 0);
    ArimaGarchLikelihood likelihood(spec);
    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.05;
    GarchParameters garch_params(0, 0);

    const double nll = likelihood.computeNegativeLogLikelihood(
        kDefinitionData.data(), kDefinitionData.size(), arima_params, garch_params);

    std::vector<double> eps;
    double ss = 0.0;
    for (double x : kDefinitionData) {
        eps.push_back(x - 0.05);
        ss += (x - 0.05) * (x - 0.05);
    }
    const std::vector<double> h(eps.size(), ss / static_cast<double>(eps.size()));
    REQUIRE(relativelyEqual(nll, referenceNormalNll(eps, h), 1e-12));
    REQUIRE(relativelyEqual(nll, 3.7721375166598525, 1e-12));
}

TEST(likelihood_normal_nonstationary_starts_from_sample_variance) {
    // alpha + beta >= 1: the unconditional variance does not exist, and the
    // recursion starts from the sample variance of the residuals.
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);
    ArimaParameters arima_params(0, 0);
    arima_params.intercept = 0.0;
    GarchParameters garch_params(1, 1);
    garch_params.omega = 0.05;
    garch_params.alpha_coef[0] = 0.2;
    garch_params.beta_coef[0] = 0.8;

    const double nll = likelihood.computeNegativeLogLikelihood(
        kDefinitionData.data(), kDefinitionData.size(), arima_params, garch_params);

    const auto h = referenceGarch11(kDefinitionData, 0.05, 0.2, 0.8);
    REQUIRE(relativelyEqual(nll, referenceNormalNll(kDefinitionData, h), 1e-12));
}

TEST(likelihood_constant_does_not_move_the_optimum) {
    // The log(2*pi) term adds the same amount at every parameter value, so
    // minimizing the complete NLL and the NLL without it reaches the same
    // estimates on a fixed series.
    std::mt19937 gen(7);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::vector<double> data(300);
    double h = 0.2;
    double e_prev = 0.0;
    for (auto& x : data) {
        h = 0.02 + 0.1 * e_prev * e_prev + 0.8 * h;
        x = std::sqrt(3.0 * h) * u(gen);
        e_prev = x;
    }

    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchLikelihood likelihood(spec);
    const double constant =
        static_cast<double>(data.size()) * 0.5 * std::log(2.0 * 3.14159265358979323846);

    auto objective = [&](const std::vector<double>& x, bool with_constant) {
        ArimaParameters arima_params(0, 0);
        GarchParameters garch_params(1, 1);
        garch_params.omega = x[0];
        garch_params.alpha_coef[0] = x[1];
        garch_params.beta_coef[0] = x[2];
        if (!(x[0] > 0.0 && x[1] >= 0.0 && x[2] >= 0.0 && x[1] + x[2] < 1.0)) {
            return 1e10;
        }
        const double nll = likelihood.computeNegativeLogLikelihood(data.data(), data.size(),
                                                                   arima_params, garch_params);
        return with_constant ? nll : nll - constant;
    };

    ag::estimation::NelderMeadOptimizer optimizer(1e-10, 1e-10, 5000);
    const std::vector<double> start = {0.05, 0.05, 0.5};
    auto complete =
        optimizer.minimize([&](const std::vector<double>& x) { return objective(x, true); }, start);
    auto kernel = optimizer.minimize(
        [&](const std::vector<double>& x) { return objective(x, false); }, start);
    REQUIRE(complete.converged);
    REQUIRE(kernel.converged);
    for (std::size_t i = 0; i < start.size(); ++i) {
        REQUIRE(relativelyEqual(complete.parameters[i], kernel.parameters[i], 1e-9));
    }
    REQUIRE(relativelyEqual(complete.objective_value, kernel.objective_value + constant, 1e-12));
}

int main() {
    report_test_results("Likelihood Tests");
    return get_test_result();
}
