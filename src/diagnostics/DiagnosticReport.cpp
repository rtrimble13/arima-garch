#include "ag/diagnostics/DiagnosticReport.hpp"

#include "ag/stats/Bootstrap.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace ag::diagnostics {

namespace {

/**
 * @brief Case-insensitive string comparison helper.
 */
bool iequals(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) {
        return false;
    }
    return std::equal(a.begin(), a.end(), b.begin(), [](char a_char, char b_char) {
        return std::tolower(static_cast<unsigned char>(a_char)) ==
               std::tolower(static_cast<unsigned char>(b_char));
    });
}

}  // namespace

DiagnosticReport computeDiagnostics(const ag::models::ArimaGarchSpec& spec,
                                    const ag::models::composite::ArimaGarchParameters& params,
                                    const std::vector<double>& data, std::size_t ljung_box_lags,
                                    bool include_adf, const std::string& innovation_dist,
                                    double student_t_df, bool force_bootstrap,
                                    std::size_t n_bootstrap, unsigned int bootstrap_seed) {
    // Validate input
    if (data.empty()) {
        throw std::invalid_argument("Cannot compute diagnostics for empty data");
    }

    if (ljung_box_lags == 0) {
        throw std::invalid_argument("Number of lags for Ljung-Box test must be positive");
    }

    if (ljung_box_lags >= data.size()) {
        throw std::invalid_argument(
            "Number of lags for Ljung-Box test must be less than data size");
    }

    // Validate innovation distribution parameters (case-insensitive)
    bool use_student_t = iequals(innovation_dist, "Student-t") ||
                         iequals(innovation_dist, "student-t") ||
                         iequals(innovation_dist, "StudentT");
    if (use_student_t && student_t_df <= 2.0) {
        throw std::invalid_argument(
            "Student-t degrees of freedom must be > 2.0 for finite variance");
    }

    // Step 1: Compute residuals from the fitted model
    ResidualSeries residuals = computeResiduals(spec, params, data);

    // Ensure we have enough data for the tests
    if (residuals.std_eps_t.size() < 4) {
        throw std::invalid_argument("Insufficient data for diagnostic tests (need at least 4)");
    }

    // Step 2: Both Ljung-Box tests run on the standardized residuals
    // z_t = eps_t / sqrt(h_t) (issue #170). After a GARCH fit the raw
    // residuals are heteroskedastic by construction, so a test on eps_t^2
    // detects the volatility clustering the model has already captured and
    // rejects a correctly specified model. The squared-residual test is the
    // Li-Mak (1994) test on z_t^2. For an ARIMA-only model h_t is constant,
    // so z_t is eps_t rescaled and both statistics equal those on eps_t.
    std::vector<double> squared_std_residuals(residuals.std_eps_t.size());
    std::transform(residuals.std_eps_t.begin(), residuals.std_eps_t.end(),
                   squared_std_residuals.begin(), [](double z) { return z * z; });

    // Step 3: Degrees of freedom. Each test subtracts the parameters of the
    // equation it checks, not every parameter of the model:
    // - z_t: m - (p + q), the ARMA orders (Box-Pierce 1970, Ljung-Box 1978);
    // - z_t^2: m - (P + Q), the GARCH orders (Li and Mak 1994, as applied in
    //   e.g. R's rugarch). For an ARIMA-only model that is m, as in the
    //   McLeod-Li (1983) test on squared ARMA residuals.
    const std::size_t arma_params =
        static_cast<std::size_t>(spec.arimaSpec.p) + static_cast<std::size_t>(spec.arimaSpec.q);
    const std::size_t garch_params =
        static_cast<std::size_t>(spec.garchSpec.p) + static_cast<std::size_t>(spec.garchSpec.q);
    const std::size_t max_adjustment = std::max(arma_params, garch_params);
    if (ljung_box_lags <= max_adjustment) {
        throw std::invalid_argument(
            "Number of lags for Ljung-Box test must be greater than the ARMA order p + q (" +
            std::to_string(arma_params) + ") and the GARCH order P + Q (" +
            std::to_string(garch_params) + "). Increase lags or use a simpler model.");
    }
    const std::size_t dof_residuals = ljung_box_lags - arma_params;
    const std::size_t dof_squared = ljung_box_lags - garch_params;

    // Step 4: Determine whether to use bootstrap methods
    // Bootstrap is used if:
    // 1. Explicitly forced via force_bootstrap, OR
    // 2. Student-t distribution with df < 30 (heavy tails)
    bool use_bootstrap = force_bootstrap || (use_student_t && student_t_df < 30.0);
    std::string ljung_box_method = use_bootstrap ? "bootstrap" : "asymptotic";
    std::string adf_method = use_bootstrap ? "bootstrap" : "asymptotic";

    // Step 5: Perform Ljung-Box test on residuals
    stats::LjungBoxResult lb_residuals;
    if (use_bootstrap) {
        lb_residuals = stats::ljung_box_test_bootstrap(residuals.std_eps_t, ljung_box_lags,
                                                       dof_residuals, n_bootstrap, bootstrap_seed);
    } else {
        lb_residuals = stats::ljung_box_test(residuals.std_eps_t, ljung_box_lags, dof_residuals);
    }

    // Step 6: Perform Ljung-Box test on squared residuals
    stats::LjungBoxResult lb_squared;
    if (use_bootstrap) {
        lb_squared = stats::ljung_box_test_bootstrap(squared_std_residuals, ljung_box_lags,
                                                     dof_squared, n_bootstrap, bootstrap_seed + 1);
    } else {
        lb_squared = stats::ljung_box_test(squared_std_residuals, ljung_box_lags, dof_squared);
    }

    // Step 7: Perform Jarque-Bera test on standardized residuals
    stats::JarqueBeraResult jb = stats::jarque_bera_test(residuals.std_eps_t);

    // Step 8: Optionally perform ADF test on residuals
    std::optional<stats::ADFResult> adf_result;
    if (include_adf) {
        if (use_bootstrap) {
            // Use bootstrap ADF with automatic lag selection (lags=0)
            adf_result =
                stats::adf_test_bootstrap(residuals.eps_t, 0, stats::ADFRegressionForm::Constant,
                                          n_bootstrap, bootstrap_seed + 2);
        } else {
            // Use asymptotic ADF with automatic lag selection
            adf_result = stats::adf_test(residuals.eps_t, 0, stats::ADFRegressionForm::Constant);
        }
    }

    // Step 9: Construct and return the diagnostic report
    DiagnosticReport report{
        .ljung_box_residuals = lb_residuals,
        .ljung_box_squared = lb_squared,
        .jarque_bera = jb,
        .adf = adf_result,
        .ljung_box_method = ljung_box_method,
        .adf_method = adf_method,
    };

    // Set innovation distribution info if provided
    if (!innovation_dist.empty() && innovation_dist != "Normal") {
        report.innovation_distribution = innovation_dist;
        if (use_student_t) {
            report.student_t_df = student_t_df;
        }
    }

    return report;
}

}  // namespace ag::diagnostics
