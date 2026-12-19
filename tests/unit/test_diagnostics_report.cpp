#include "ag/diagnostics/DiagnosticReport.hpp"
#include "ag/diagnostics/Residuals.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"
#include "ag/simulation/ArimaGarchSimulator.hpp"
#include "ag/stats/LjungBox.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "test_framework.hpp"

using ag::diagnostics::computeDiagnostics;
using ag::models::ArimaGarchSpec;
using ag::models::composite::ArimaGarchParameters;
using ag::simulation::ArimaGarchSimulator;

// ============================================================================
// Basic Diagnostic Report Tests
// ============================================================================

// Test that diagnostic report is generated successfully for white noise
TEST(diagnostic_report_white_noise) {
    // ARIMA(0,0,0)-GARCH(1,1) - white noise mean with simple GARCH
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    // Generate white noise data
    std::mt19937 gen(42);
    std::normal_distribution<double> dist(0.0, 1.0);

    std::vector<double> data(500);
    for (auto& val : data) {
        val = dist(gen);
    }

    // Compute diagnostics
    auto report = computeDiagnostics(spec, params, data, 10, false);

    // Verify that all fields are present and valid
    REQUIRE(report.ljung_box_residuals.lags == 10);
    REQUIRE(report.ljung_box_residuals.dof > 0);
    REQUIRE(std::isfinite(report.ljung_box_residuals.statistic));
    REQUIRE(std::isfinite(report.ljung_box_residuals.p_value));
    REQUIRE(report.ljung_box_residuals.p_value >= 0.0);
    REQUIRE(report.ljung_box_residuals.p_value <= 1.0);

    REQUIRE(report.ljung_box_squared.lags == 10);
    REQUIRE(report.ljung_box_squared.dof > 0);
    REQUIRE(std::isfinite(report.ljung_box_squared.statistic));
    REQUIRE(std::isfinite(report.ljung_box_squared.p_value));
    REQUIRE(report.ljung_box_squared.p_value >= 0.0);
    REQUIRE(report.ljung_box_squared.p_value <= 1.0);

    REQUIRE(std::isfinite(report.jarque_bera.statistic));
    REQUIRE(std::isfinite(report.jarque_bera.p_value));
    REQUIRE(report.jarque_bera.p_value >= 0.0);
    REQUIRE(report.jarque_bera.p_value <= 1.0);

    // ADF should not be included by default
    REQUIRE(!report.adf.has_value());
}

// Test that white noise passes Ljung-Box test more often than not
TEST(diagnostic_report_white_noise_passes_ljung_box) {
    // Run multiple trials with white noise
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.05;  // Small ARCH effect
    params.garch_params.beta_coef[0] = 0.90;   // High persistence

    int num_trials = 10;
    int num_passes = 0;
    double alpha = 0.05;  // Significance level

    for (int trial = 0; trial < num_trials; ++trial) {
        std::mt19937 gen(100 + trial);  // Different seed for each trial
        std::normal_distribution<double> dist(0.0, 1.0);

        std::vector<double> data(300);
        for (auto& val : data) {
            val = dist(gen);
        }

        auto report = computeDiagnostics(spec, params, data, 10, false);

        // Check if Ljung-Box test on residuals passes (p-value > alpha)
        if (report.ljung_box_residuals.p_value > alpha) {
            num_passes++;
        }
    }

    // White noise should pass more often than not (at least 50% of the time)
    // With alpha = 0.05, we expect about 95% to pass, but allow for some variation
    REQUIRE(num_passes >= num_trials / 2);
}

// Test with simulated ARIMA-GARCH data
TEST(diagnostic_report_simulated_arima_garch) {
    // Create a well-behaved ARIMA(1,0,1)-GARCH(1,1) model
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.05;
    params.arima_params.ar_coef[0] = 0.6;
    params.arima_params.ma_coef[0] = 0.3;
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;

    // Simulate data from this model
    ArimaGarchSimulator simulator(spec, params);
    auto sim_result = simulator.simulate(1000, 42);

    // Compute diagnostics using the same (correct) parameters
    auto report = computeDiagnostics(spec, params, sim_result.returns, 10, false);

    // For a correctly specified model, we expect:
    // - Ljung-Box tests should generally have high p-values (no autocorrelation)
    // - Jarque-Bera may or may not pass (depends on innovation distribution)

    // Verify all fields are valid
    REQUIRE(std::isfinite(report.ljung_box_residuals.statistic));
    REQUIRE(std::isfinite(report.ljung_box_residuals.p_value));
    REQUIRE(report.ljung_box_residuals.p_value >= 0.0);
    REQUIRE(report.ljung_box_residuals.p_value <= 1.0);

    REQUIRE(std::isfinite(report.ljung_box_squared.statistic));
    REQUIRE(std::isfinite(report.ljung_box_squared.p_value));
    REQUIRE(report.ljung_box_squared.p_value >= 0.0);
    REQUIRE(report.ljung_box_squared.p_value <= 1.0);

    REQUIRE(std::isfinite(report.jarque_bera.statistic));
    REQUIRE(std::isfinite(report.jarque_bera.p_value));

    // For correctly specified model, Ljung-Box p-value on residuals should typically be > 0.01
    // This is a lenient check to allow for some random variation
    REQUIRE(report.ljung_box_residuals.p_value > 0.01);

    // Note: Ljung-Box squared can occasionally fail even for correctly specified models
    // due to random variation, so we just verify it's a valid value
    REQUIRE(std::isfinite(report.ljung_box_squared.p_value));
}

// Test with ADF test included
TEST(diagnostic_report_with_adf) {
    ArimaGarchSpec spec(1, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.02;
    params.arima_params.ar_coef[0] = 0.7;
    params.garch_params.omega = 0.02;
    params.garch_params.alpha_coef[0] = 0.15;
    params.garch_params.beta_coef[0] = 0.80;

    // Simulate data
    ArimaGarchSimulator simulator(spec, params);
    auto sim_result = simulator.simulate(500, 123);

    // Compute diagnostics WITH ADF test
    auto report = computeDiagnostics(spec, params, sim_result.returns, 10, true);

    // Verify ADF test is included
    REQUIRE(report.adf.has_value());

    // Verify ADF result is valid
    REQUIRE(std::isfinite(report.adf->statistic));
    REQUIRE(std::isfinite(report.adf->p_value));
    REQUIRE(report.adf->p_value >= 0.0);
    REQUIRE(report.adf->p_value <= 1.0);
    // Note: ADF lags can be 0 with automatic selection
    REQUIRE(report.adf->lags >= 0);
}

// Test custom number of lags
TEST(diagnostic_report_custom_lags) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    std::mt19937 gen(42);
    std::normal_distribution<double> dist(0.0, 1.0);

    std::vector<double> data(500);
    for (auto& val : data) {
        val = dist(gen);
    }

    // Test with 20 lags
    auto report = computeDiagnostics(spec, params, data, 20, false);

    REQUIRE(report.ljung_box_residuals.lags == 20);
    REQUIRE(report.ljung_box_squared.lags == 20);
}

// ============================================================================
// Error Handling Tests
// ============================================================================

// Test with empty data
TEST(diagnostic_report_empty_data) {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.1;
    params.arima_params.ar_coef[0] = 0.5;
    params.arima_params.ma_coef[0] = 0.3;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    std::vector<double> empty_data;

    bool caught_exception = false;
    try {
        (void)computeDiagnostics(spec, params, empty_data);
    } catch (const std::invalid_argument&) {
        caught_exception = true;
    }

    REQUIRE(caught_exception);
}

// Test with invalid number of lags (zero)
TEST(diagnostic_report_zero_lags) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    std::vector<double> data(100, 1.0);

    bool caught_exception = false;
    try {
        (void)computeDiagnostics(spec, params, data, 0, false);
    } catch (const std::invalid_argument&) {
        caught_exception = true;
    }

    REQUIRE(caught_exception);
}

// Test with too many lags
TEST(diagnostic_report_too_many_lags) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    std::vector<double> data(50, 1.0);

    bool caught_exception = false;
    try {
        (void)computeDiagnostics(spec, params, data, 100, false);  // More lags than data
    } catch (const std::invalid_argument&) {
        caught_exception = true;
    }

    REQUIRE(caught_exception);
}

// Test with insufficient lags (lags <= number of parameters)
TEST(diagnostic_report_insufficient_lags) {
    // ARIMA(2,0,2)-GARCH(1,1). Each Ljung-Box test subtracts the orders of
    // the equation it checks (issue #170): the residual test p + q = 4, the
    // squared-residual test P + Q = 2. Lags must exceed both.
    ArimaGarchSpec spec(2, 0, 2, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.arima_params.ar_coef[0] = 0.3;
    params.arima_params.ar_coef[1] = 0.2;
    params.arima_params.ma_coef[0] = 0.1;
    params.arima_params.ma_coef[1] = 0.1;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    std::vector<double> data(100, 1.0);

    bool caught_exception = false;
    try {
        // 4 lags equals p + q, so the residual test would have DOF 0.
        (void)computeDiagnostics(spec, params, data, 4, false);
    } catch (const std::invalid_argument&) {
        caught_exception = true;
    }

    REQUIRE(caught_exception);
}

// ============================================================================
// Bootstrap and Student-t Innovation Tests
// ============================================================================

// Test diagnostic report with forced bootstrap methods
TEST(diagnostic_report_forced_bootstrap) {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.05;
    params.arima_params.ar_coef[0] = 0.6;
    params.arima_params.ma_coef[0] = 0.3;
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;

    // Simulate data from this model
    ArimaGarchSimulator simulator(spec, params);
    auto sim_result = simulator.simulate(300, 42);

    // Compute diagnostics WITH forced bootstrap (Normal distribution)
    auto report = computeDiagnostics(spec, params, sim_result.returns, 10, true, "Normal", 0.0,
                                     true, 200, 12345);

    // Verify bootstrap methods were used
    REQUIRE(report.ljung_box_method == "bootstrap");
    REQUIRE(report.adf_method == "bootstrap");

    // Verify all fields are valid
    REQUIRE(std::isfinite(report.ljung_box_residuals.statistic));
    REQUIRE(std::isfinite(report.ljung_box_residuals.p_value));
    REQUIRE(report.ljung_box_residuals.p_value >= 0.0);
    REQUIRE(report.ljung_box_residuals.p_value <= 1.0);

    REQUIRE(report.adf.has_value());
    REQUIRE(std::isfinite(report.adf->statistic));
    REQUIRE(std::isfinite(report.adf->p_value));
}

// Test diagnostic report with Student-t innovations (auto-bootstrap)
TEST(diagnostic_report_student_t_auto_bootstrap) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    std::mt19937 gen(42);
    std::normal_distribution<double> dist(0.0, 1.0);

    std::vector<double> data(200);
    for (auto& val : data) {
        val = dist(gen);
    }

    // Compute diagnostics WITH Student-t specification (df = 5)
    auto report =
        computeDiagnostics(spec, params, data, 10, true, "Student-t", 5.0, false, 200, 999);

    // Verify bootstrap methods were automatically used (df < 30)
    REQUIRE(report.ljung_box_method == "bootstrap");
    REQUIRE(report.adf_method == "bootstrap");

    // Verify innovation distribution info is stored
    REQUIRE(report.innovation_distribution.has_value());
    REQUIRE(report.innovation_distribution.value() == "Student-t");
    REQUIRE(report.student_t_df.has_value());
    REQUIRE(std::abs(report.student_t_df.value() - 5.0) < 1e-10);

    // Verify all test results are valid
    REQUIRE(std::isfinite(report.ljung_box_residuals.statistic));
    REQUIRE(std::isfinite(report.ljung_box_residuals.p_value));
    REQUIRE(report.ljung_box_residuals.p_value >= 0.0);
    REQUIRE(report.ljung_box_residuals.p_value <= 1.0);

    REQUIRE(report.adf.has_value());
    REQUIRE(std::isfinite(report.adf->statistic));
}

// Test diagnostic report with high df Student-t (no auto-bootstrap)
TEST(diagnostic_report_student_t_high_df) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    std::mt19937 gen(42);
    std::normal_distribution<double> dist(0.0, 1.0);

    std::vector<double> data(200);
    for (auto& val : data) {
        val = dist(gen);
    }

    // Compute diagnostics WITH Student-t but high df (df = 50 > 30)
    auto report = computeDiagnostics(spec, params, data, 10, false, "Student-t", 50.0);

    // Verify asymptotic methods were used (df >= 30, not forced)
    REQUIRE(report.ljung_box_method == "asymptotic");
    REQUIRE(report.adf_method == "asymptotic");

    // Innovation distribution info should still be stored
    REQUIRE(report.innovation_distribution.has_value());
    REQUIRE(report.student_t_df.has_value());
    REQUIRE(std::abs(report.student_t_df.value() - 50.0) < 1e-10);
}

// Test diagnostic report with invalid Student-t df
TEST(diagnostic_report_invalid_student_t_df) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.0;
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;

    std::vector<double> data(100, 1.0);

    bool caught_exception = false;
    try {
        // Student-t with df <= 2 should throw
        (void)computeDiagnostics(spec, params, data, 10, false, "Student-t", 2.0);
    } catch (const std::invalid_argument&) {
        caught_exception = true;
    }

    REQUIRE(caught_exception);
}

// Test that bootstrap and asymptotic give similar results for Normal
TEST(diagnostic_report_bootstrap_vs_asymptotic_normal) {
    ArimaGarchSpec spec(1, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);

    params.arima_params.intercept = 0.02;
    params.arima_params.ar_coef[0] = 0.5;
    params.garch_params.omega = 0.02;
    params.garch_params.alpha_coef[0] = 0.15;
    params.garch_params.beta_coef[0] = 0.80;

    // Simulate data with Normal innovations
    ArimaGarchSimulator simulator(spec, params);
    auto sim_result = simulator.simulate(400, 777);

    // Compute with asymptotic methods
    auto report_asymp = computeDiagnostics(spec, params, sim_result.returns, 12, false);

    // Compute with bootstrap methods (use larger n_bootstrap for stability)
    auto report_boot = computeDiagnostics(spec, params, sim_result.returns, 12, false, "Normal",
                                          0.0, true, 500, 888);

    // For Normal innovations, bootstrap and asymptotic should give similar p-values
    // (not exactly the same, but in same ballpark)
    // We just verify both are valid and both give reasonable results
    REQUIRE(report_asymp.ljung_box_method == "asymptotic");
    REQUIRE(report_boot.ljung_box_method == "bootstrap");

    REQUIRE(std::isfinite(report_asymp.ljung_box_residuals.p_value));
    REQUIRE(std::isfinite(report_boot.ljung_box_residuals.p_value));

    // Both should indicate no significant autocorrelation for well-specified model
    // (though not guaranteed due to randomness)
    REQUIRE(report_asymp.ljung_box_residuals.p_value >= 0.0);
    REQUIRE(report_boot.ljung_box_residuals.p_value >= 0.0);

    // Test statistics should be the same (they use same observed data)
    REQUIRE(std::abs(report_asymp.ljung_box_residuals.statistic -
                     report_boot.ljung_box_residuals.statistic) < 1e-10);
}

// ============================================================================
// Main test runner
// ============================================================================

// On a correctly specified GARCH(1,1), filtered at its true parameters, the
// Ljung-Box test on squared standardized residuals does not reject at 5%;
// the same test on the raw squared residuals rejects overwhelmingly, which is
// what the diagnostics used to report (issue #170).
TEST(diagnostic_report_squared_test_uses_standardized_residuals) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.garch_params.omega = 0.05;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;
    const auto data = ArimaGarchSimulator(spec, params).simulate(2000, 170).returns;

    const auto report = computeDiagnostics(spec, params, data, 10, false);
    REQUIRE(report.ljung_box_squared.p_value > 0.05);
    REQUIRE(report.ljung_box_residuals.p_value > 0.05);

    // Each test subtracts the orders of the equation it checks.
    REQUIRE(report.ljung_box_residuals.dof == 10);  // lags - (p + q), p = q = 0
    REQUIRE(report.ljung_box_squared.dof == 8);     // lags - (P + Q), P = Q = 1

    // The same statistic on the raw squared residuals rejects.
    const auto residuals =
        ag::diagnostics::computeResiduals(spec, params, data.data(), data.size());
    std::vector<double> raw_squared;
    for (double e : residuals.eps_t) {
        raw_squared.push_back(e * e);
    }
    const auto raw = ag::stats::ljung_box_test(raw_squared, 10, 8);
    REQUIRE(raw.p_value < 0.05);
    REQUIRE(raw.statistic > 10.0 * report.ljung_box_squared.statistic);
}

int main() {
    report_test_results("Diagnostics: DiagnosticReport");
    return get_test_result();
}
