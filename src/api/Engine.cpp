#include "ag/api/Engine.hpp"

#include "ag/diagnostics/DiagnosticReport.hpp"
#include "ag/estimation/FitDriver.hpp"
#include "ag/estimation/InnovationSpec.hpp"
#include "ag/estimation/Likelihood.hpp"
#include "ag/selection/DistributionSelector.hpp"
#include "ag/selection/InformationCriteria.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace ag::api {

namespace {

// Non-finite observations are invalid input. Reject them here, before the
// estimator, so they are reported as bad data rather than as a fit that did
// not converge.
std::optional<EngineError> findNonFinite(const std::vector<double>& data) {
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (!std::isfinite(data[i])) {
            return EngineError{"Invalid data: non-finite value (NaN or Inf) at index " +
                                   std::to_string(i),
                               EngineErrorKind::InvalidInput};
        }
    }
    return std::nullopt;
}

// A seed of 0 would seed the restart generator from std::random_device, and
// the fit would not be reproducible. Fits are deterministic, so it is refused.
std::optional<EngineError> checkSeed(unsigned int seed) {
    if (seed == 0) {
        return EngineError{"Invalid seed: 0 is not allowed (it would make the fit "
                           "nondeterministic); use a positive seed",
                           EngineErrorKind::InvalidArgument};
    }
    return std::nullopt;
}

}  // namespace

Engine::Engine() {}

expected<FitResult, EngineError> Engine::fit(const std::vector<double>& data,
                                             const models::ArimaGarchSpec& spec,
                                             bool compute_diagnostics, bool use_student_t,
                                             double student_t_df, unsigned int seed) {
    // Validate input
    if (data.size() < 10) {
        return unexpected<EngineError>(
            {"Insufficient data: need at least 10 observations, got " + std::to_string(data.size()),
             EngineErrorKind::InvalidInput});
    }

    if (data.size() <= spec.totalParamCount()) {
        return unexpected<EngineError>(
            {"Insufficient data: need more observations than parameters. Got " +
                 std::to_string(data.size()) + " observations but need " +
                 std::to_string(spec.totalParamCount()) + " parameters",
             EngineErrorKind::InvalidInput});
    }

    if (auto error = findNonFinite(data)) {
        return unexpected<EngineError>(*error);
    }

    if (auto error = checkSeed(seed)) {
        return unexpected<EngineError>(*error);
    }

    if (use_student_t) {
        auto error = validateStudentTDF(student_t_df);
        if (!error.empty()) {
            return unexpected<EngineError>({error, EngineErrorKind::InvalidArgument});
        }
    }

    try {
        estimation::FitOptions options;
        options.innovation = use_student_t ? estimation::InnovationSpec::studentT(student_t_df)
                                           : estimation::InnovationSpec::normal();
        options.optimizer.seed = seed;

        auto fit_outcome = estimation::runFit(data.data(), data.size(), spec, options);
        if (!fit_outcome) {
            return unexpected<EngineError>(
                {"Optimization failed: null or empty data passed to fit pipeline",
                 EngineErrorKind::InvalidInput});
        }
        if (!fit_outcome->converged) {
            return unexpected<EngineError>(
                {"Optimization failed to converge: " + fit_outcome->message,
                 EngineErrorKind::EstimationFailed});
        }

        // Build the fitted model from the converged parameters.
        models::composite::ArimaGarchParameters model_params = fit_outcome->parameters;
        auto fitted_model =
            std::make_shared<models::composite::ArimaGarchModel>(spec, model_params);
        fitted_model->setInnovation(options.innovation);

        for (const auto& value : data) {
            fitted_model->update(value);
        }

        report::FitSummary summary(spec);
        summary.parameters = model_params;
        summary.converged = fit_outcome->converged;
        summary.iterations = fit_outcome->iterations;
        summary.message = fit_outcome->message;
        summary.sample_size = data.size();
        summary.neg_log_likelihood = fit_outcome->neg_log_likelihood;
        summary.innovation_distribution = use_student_t ? "Student-t" : "Normal";
        summary.student_t_df = use_student_t ? student_t_df : 0.0;

        // Compute information criteria
        // IMPORTANT: computeAIC/computeBIC expect log-likelihood (positive),
        // but optimization returns negative log-likelihood (NLL), so we negate it
        // Note: df parameter is user-provided, not estimated, so we don't count it in k
        std::size_t k = spec.totalParamCount();
        std::size_t n = data.size();
        double log_lik = -fit_outcome->neg_log_likelihood;  // Convert NLL to log-likelihood
        summary.aic = selection::computeAIC(log_lik, k);
        summary.bic = selection::computeBIC(log_lik, k, n);

        // Step 9: Compute diagnostics if requested
        summary.diagnostics_requested = compute_diagnostics;
        if (compute_diagnostics) {
            std::size_t ljung_box_lags = std::min(static_cast<std::size_t>(10), n / 5);
            ljung_box_lags = std::max(ljung_box_lags, k + 1);
            ljung_box_lags = std::min(ljung_box_lags, n - 1);

            try {
                std::string innovation_dist = use_student_t ? "Student-t" : "Normal";
                auto diagnostics =
                    diagnostics::computeDiagnostics(spec, model_params, data, ljung_box_lags,
                                                    true,             // include_adf
                                                    innovation_dist,  // innovation distribution
                                                    student_t_df);    // df (ignored if Normal)
                summary.diagnostics = diagnostics;
            } catch (const std::exception& e) {
                // If diagnostics fail, we still return the fit but without diagnostics
                // This is not a critical failure
            }

            // Add distribution comparison
            try {
                auto dist_comparison =
                    selection::compareDistributions(spec, model_params, data.data(), data.size());

                // Compute AIC and BIC for both Normal and Student-t innovation distributions
                // Note: These are based on standardized residual log-likelihoods
                summary.distribution_comparison = report::DistributionComparison{
                    .normal_log_likelihood = dist_comparison.normal_ll,
                    .student_t_log_likelihood = dist_comparison.student_t_ll,
                    .student_t_df = dist_comparison.df,
                    .lr_statistic = dist_comparison.lr_statistic,
                    .lr_p_value = dist_comparison.lr_p_value,
                    .prefer_student_t = dist_comparison.prefer_student_t,
                    .normal_aic = -2.0 * dist_comparison.normal_ll + 2.0 * k,
                    .student_t_aic =
                        -2.0 * dist_comparison.student_t_ll + 2.0 * (k + 1),  // +1 for df param
                    .normal_bic = -2.0 * dist_comparison.normal_ll + k * std::log(n),
                    .student_t_bic = -2.0 * dist_comparison.student_t_ll +
                                     (k + 1) * std::log(n)  // +1 for df param
                };
            } catch (const std::exception& e) {
                // If distribution comparison fails, we still return the fit but without it
                // This is not a critical failure
            }
        }

        return FitResult(fitted_model, summary);

    } catch (const std::exception& e) {
        return unexpected<EngineError>(
            {"Fit failed: " + std::string(e.what()), EngineErrorKind::EstimationFailed});
    }
}

expected<SelectionResult, EngineError> Engine::auto_select(
    const std::vector<double>& data, const std::vector<models::ArimaGarchSpec>& candidates,
    selection::SelectionCriterion criterion, bool build_ranking, unsigned int seed) {
    // Validate input
    if (data.size() < 10) {
        return unexpected<EngineError>(
            {"Insufficient data: need at least 10 observations, got " + std::to_string(data.size()),
             EngineErrorKind::InvalidInput});
    }

    if (candidates.empty()) {
        return unexpected<EngineError>(
            {"No candidate models provided", EngineErrorKind::InvalidArgument});
    }

    if (auto error = findNonFinite(data)) {
        return unexpected<EngineError>(*error);
    }

    if (auto error = checkSeed(seed)) {
        return unexpected<EngineError>(*error);
    }

    try {
        // Step 1: Run model selection
        selection::ModelSelector selector(criterion);
        selector.setSeed(seed);
        auto selection_result =
            selector.select(data.data(), data.size(), candidates, false, build_ranking);

        if (!selection_result) {
            return unexpected<EngineError>({"Model selection failed: all candidates failed to fit",
                                            EngineErrorKind::EstimationFailed});
        }

        // Step 2: Fit the best model with diagnostics
        auto fit_result = fit(data, selection_result->best_spec, true, false, 2.0, seed);

        if (!fit_result) {
            return unexpected<EngineError>(
                {"Failed to fit selected model: " + fit_result.error().message,
                 fit_result.error().kind});
        }

        // Step 3: Create SelectionResult and transfer ranking
        SelectionResult result(selection_result->best_spec, fit_result.value().model,
                               fit_result.value().summary, selection_result->candidates_evaluated,
                               selection_result->candidates_failed);
        result.ranking = std::move(selection_result->ranking);

        return result;

    } catch (const std::exception& e) {
        return unexpected<EngineError>(
            {"Auto-selection failed: " + std::string(e.what()), EngineErrorKind::EstimationFailed});
    }
}

expected<FilterResult, EngineError> Engine::filter(const models::composite::ArimaGarchModel& model,
                                                   const std::vector<double>& data,
                                                   const FilterOptions& options) {
    if (data.empty()) {
        return unexpected<EngineError>(
            {"Invalid data: no observations to filter", EngineErrorKind::InvalidInput});
    }
    if (auto error = findNonFinite(data)) {
        return unexpected<EngineError>(*error);
    }

    // An ARIMA-only model filters with its constant variance h_t = omega, the
    // residual variance its fit estimated (issue #180). It has no variance
    // recursion, so there are no pre-sample values to state.
    const auto& spec = model.getSpec();
    if (spec.garchSpec.isNull() &&
        (options.initial_variance.has_value() || options.initial_squared_residual.has_value())) {
        return unexpected<EngineError>(
            {"An ARIMA-only model has no variance recursion: an initial variance or initial "
             "squared residual applies only to a model with a GARCH component",
             EngineErrorKind::InvalidArgument});
    }

    const bool student_t = options.innovation.isStudentT();
    if (student_t) {
        auto error = validateStudentTDF(options.innovation.df);
        if (!error.empty()) {
            return unexpected<EngineError>({error, EngineErrorKind::InvalidArgument});
        }
    }
    if (options.initial_variance.has_value() &&
        !(std::isfinite(*options.initial_variance) && *options.initial_variance > 0.0)) {
        return unexpected<EngineError>(
            {"Invalid initial variance: must be positive and finite, got " +
                 std::to_string(*options.initial_variance),
             EngineErrorKind::InvalidArgument});
    }
    if (options.initial_squared_residual.has_value() &&
        !(std::isfinite(*options.initial_squared_residual) &&
          *options.initial_squared_residual >= 0.0)) {
        return unexpected<EngineError>(
            {"Invalid initial squared residual: must be non-negative and finite, got " +
                 std::to_string(*options.initial_squared_residual),
             EngineErrorKind::InvalidArgument});
    }

    try {
        auto filtered = std::make_shared<models::composite::ArimaGarchModel>(model);

        // State the initial conditions, if asked: replace the pre-sample
        // variances and squared residuals the recursion starts from.
        if (options.initial_variance.has_value() || options.initial_squared_residual.has_value()) {
            const auto& saved = filtered->getGarchState();
            std::vector<double> variance_history = saved.getVarianceHistory();
            std::vector<double> squared_residual_history = saved.getSquaredResidualHistory();
            double initial_variance = saved.getInitialVariance();
            if (options.initial_variance.has_value()) {
                std::fill(variance_history.begin(), variance_history.end(),
                          *options.initial_variance);
                initial_variance = *options.initial_variance;
            }
            if (options.initial_squared_residual.has_value()) {
                std::fill(squared_residual_history.begin(), squared_residual_history.end(),
                          *options.initial_squared_residual);
            }
            models::garch::GarchState state(spec.garchSpec.p, spec.garchSpec.q);
            state.restore(variance_history, squared_residual_history, initial_variance);
            filtered->restoreState(filtered->getArimaState(), state);
        }

        const estimation::NormalNllTerm normal_term;
        const std::optional<estimation::StudentTNllTerm> student_t_term =
            student_t ? std::optional<estimation::StudentTNllTerm>(options.innovation.df)
                      : std::nullopt;

        FilterResult result;
        double nll = 0.0;
        for (std::size_t i = 0; i < data.size(); ++i) {
            const auto out = filtered->update(data[i]);
            if (!out.has_innovation) {
                continue;  // a d > 0 model's differencer is priming
            }
            const double nll_term =
                student_t ? (*student_t_term)(out.eps_t, out.h_t) : normal_term(out.eps_t, out.h_t);
            nll += nll_term;
            result.observations.push_back(i);
            result.residuals.push_back(out.eps_t);
            result.variances.push_back(out.h_t);
            result.standardized_residuals.push_back(out.eps_t / std::sqrt(out.h_t));
            result.log_likelihoods.push_back(-nll_term);
        }
        result.log_likelihood = -nll;
        result.model = filtered;
        return result;
    } catch (const std::exception& e) {
        return unexpected<EngineError>({"Filter failed: " + std::string(e.what())});
    }
}

expected<forecasting::ForecastResult, EngineError>
Engine::forecast(const models::composite::ArimaGarchModel& model, int horizon) {
    // Validate input
    if (horizon <= 0) {
        return unexpected<EngineError>(
            {"Invalid horizon: must be positive, got " + std::to_string(horizon),
             EngineErrorKind::InvalidArgument});
    }

    try {
        forecasting::Forecaster forecaster(model);
        auto forecast_result = forecaster.forecast(horizon);
        return forecast_result;
    } catch (const std::exception& e) {
        return unexpected<EngineError>({"Forecast failed: " + std::string(e.what())});
    }
}

expected<simulation::SimulationResult, EngineError>
Engine::simulate(const models::ArimaGarchSpec& spec,
                 const models::composite::ArimaGarchParameters& params, int length,
                 unsigned int seed, bool use_student_t, double student_t_df) {
    // Validate input
    if (length <= 0) {
        return unexpected<EngineError>(
            {"Invalid length: must be positive, got " + std::to_string(length),
             EngineErrorKind::InvalidArgument});
    }

    if (use_student_t) {
        auto error = validateStudentTDF(student_t_df);
        if (!error.empty()) {
            return unexpected<EngineError>({error, EngineErrorKind::InvalidArgument});
        }
    }

    try {
        simulation::ArimaGarchSimulator simulator(spec, params);
        simulation::InnovationDistribution dist = use_student_t
                                                      ? simulation::InnovationDistribution::StudentT
                                                      : simulation::InnovationDistribution::Normal;
        auto sim_result = simulator.simulate(length, seed, dist, student_t_df);
        return sim_result;
    } catch (const std::exception& e) {
        return unexpected<EngineError>({"Simulation failed: " + std::string(e.what())});
    }
}

}  // namespace ag::api
