#pragma once

#include "ag/diagnostics/DiagnosticReport.hpp"
#include "ag/estimation/Optimizer.hpp"
#include "ag/forecasting/Forecaster.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"
#include "ag/report/FitSummary.hpp"
#include "ag/selection/ModelSelector.hpp"
#include "ag/simulation/ArimaGarchSimulator.hpp"
#include "ag/util/Expected.hpp"

#include <memory>
#include <vector>

namespace ag::api {

/**
 * @brief What kind of failure an EngineError reports.
 *
 * Callers such as the `ag` CLI map the kind to a stable exit status, so a
 * failure is classified where it is detected rather than guessed from the
 * message text.
 */
enum class EngineErrorKind {
    InvalidArgument,   ///< An argument is out of range (horizon, length, df, ...)
    InvalidInput,      ///< The data cannot be modelled (too short, non-finite values)
    EstimationFailed,  ///< The estimator ran and did not produce a fit
    Internal           ///< Any other failure
};

/**
 * @brief Error type for Engine operations.
 */
struct EngineError {
    std::string message;
    EngineErrorKind kind = EngineErrorKind::Internal;
};

/**
 * @brief Result of fitting an ARIMA-GARCH model.
 *
 * Contains the fitted model and a comprehensive summary of the fit including
 * parameters, convergence information, information criteria, and diagnostics.
 */
struct FitResult {
    std::shared_ptr<models::composite::ArimaGarchModel> model;
    report::FitSummary summary;

    FitResult(std::shared_ptr<models::composite::ArimaGarchModel> m, const report::FitSummary& s)
        : model(std::move(m)), summary(s) {}
};

/**
 * @brief Result of automatic model selection.
 *
 * Contains the selected model specification, fitted model, and selection statistics.
 */
struct SelectionResult {
    models::ArimaGarchSpec selected_spec;
    std::shared_ptr<models::composite::ArimaGarchModel> model;
    report::FitSummary summary;
    std::size_t candidates_evaluated;
    std::size_t candidates_failed;
    std::vector<selection::CandidateRanking> ranking;

    SelectionResult(const models::ArimaGarchSpec& spec,
                    std::shared_ptr<models::composite::ArimaGarchModel> m,
                    const report::FitSummary& s, std::size_t evaluated, std::size_t failed)
        : selected_spec(spec), model(std::move(m)), summary(s), candidates_evaluated(evaluated),
          candidates_failed(failed) {}
};

/**
 * @brief Engine facade for ARIMA-GARCH modeling operations.
 *
 * Engine provides a high-level, stable API for all major operations:
 * - fit(): Fit a model to time series data
 * - auto_select(): Automatically select the best model from candidates
 * - forecast(): Generate forecasts from a fitted model
 * - simulate(): Generate synthetic time series from a specification
 *
 * This is the primary entrypoint for CLI and high-level application code.
 * The Engine handles all details of parameter initialization, optimization,
 * model building, and diagnostic computation.
 *
 * Usage pattern:
 * ```cpp
 * Engine engine;
 *
 * // Fit a specific model
 * auto fit_result = engine.fit(data, spec);
 * if (!fit_result) {
 *     std::cerr << "Fit failed: " << fit_result.error().message << "\n";
 *     return 1;
 * }
 *
 * // Generate forecasts
 * auto forecast_result = engine.forecast(*fit_result.value().model, 10);
 * ```
 */
class Engine {
public:
    /**
     * @brief Construct an Engine with default settings.
     */
    Engine();

    /**
     * @brief Fit an ARIMA-GARCH model to time series data.
     *
     * This method performs the complete model fitting workflow:
     * 1. Initialize parameters from the data
     * 2. Build likelihood function for the specification
     * 3. Run optimization (Nelder-Mead with random restarts)
     * 4. Build the fitted model with optimized parameters
     * 5. Compute diagnostic tests on residuals
     * 6. Generate a comprehensive FitSummary
     *
     * The optimization uses:
     * - Nelder-Mead algorithm (derivative-free)
     * - Random restarts for improved global convergence
     * - Automatic constraint checking (positivity, stationarity)
     * - Robust error handling
     *
     * @param data Time series data (must have at least 10 observations)
     * @param spec ARIMA-GARCH model specification
     * @param compute_diagnostics Whether to compute diagnostic tests (default: true)
     * @param use_student_t Whether to use Student-t distribution for innovations (default: false)
     * @param student_t_df Degrees of freedom for Student-t distribution (default: 2.0, must be > 2)
     * @param seed Seed of the optimizer's restart generator (default:
     *        estimation::kDefaultFitSeed). The same data, specification, options
     *        and seed give the same parameters, to the last bit. 0 is refused
     *        (InvalidArgument): it would seed from std::random_device.
     * @return FitResult on success, EngineError on failure
     * @throws None - all errors returned via expected
     */
    [[nodiscard]] expected<FitResult, EngineError>
    fit(const std::vector<double>& data, const models::ArimaGarchSpec& spec,
        bool compute_diagnostics = true, bool use_student_t = false, double student_t_df = 2.0,
        unsigned int seed = estimation::kDefaultFitSeed);

    /**
     * @brief Automatically select and fit the best model from candidates.
     *
     * This method performs model selection followed by fitting:
     * 1. Evaluate all candidate specifications
     * 2. Select the best model according to the selection criterion
     * 3. Fit the best model with diagnostic computation
     * 4. Return the fitted model and selection statistics
     *
     * The selection process is robust to individual fit failures and will
     * continue evaluating remaining candidates.
     *
     * @param data Time series data (must have at least 10 observations)
     * @param candidates Vector of candidate ARIMA-GARCH specifications
     * @param criterion Selection criterion (default: BIC)
     * @param build_ranking If true, include ranking of all models in result
     * @param seed Seed of the optimizer's restart generator, used for every
     *        candidate's fit and for the final fit (default:
     *        estimation::kDefaultFitSeed; 0 is refused, as in fit())
     * @return SelectionResult on success, EngineError if all candidates fail
     * @throws None - all errors returned via expected
     */
    [[nodiscard]] expected<SelectionResult, EngineError>
    auto_select(const std::vector<double>& data,
                const std::vector<models::ArimaGarchSpec>& candidates,
                selection::SelectionCriterion criterion = selection::SelectionCriterion::BIC,
                bool build_ranking = false, unsigned int seed = estimation::kDefaultFitSeed);

    /**
     * @brief Generate forecasts from a fitted model.
     *
     * Produces h-step ahead forecasts for both conditional mean and variance
     * using the model's current state (most recent observations).
     *
     * @param model Fitted ARIMA-GARCH model (must be initialized with data)
     * @param horizon Number of steps ahead to forecast (must be > 0)
     * @return ForecastResult on success, EngineError on failure
     * @throws None - all errors returned via expected
     */
    [[nodiscard]] expected<forecasting::ForecastResult, EngineError>
    forecast(const models::composite::ArimaGarchModel& model, int horizon);

    /**
     * @brief Simulate synthetic time series from an ARIMA-GARCH model.
     *
     * Generates synthetic data using the specified model parameters and
     * random innovations drawn from a standard normal distribution or Student-t distribution.
     *
     * @param spec ARIMA-GARCH model specification
     * @param params Model parameters (coefficients)
     * @param length Number of observations to simulate (must be > 0)
     * @param seed Random seed for reproducibility
     * @param use_student_t Whether to use Student-t distribution for innovations (default: false)
     * @param student_t_df Degrees of freedom for Student-t distribution (default: 2.0, must be > 2)
     * @return SimulationResult on success, EngineError on failure
     * @throws None - all errors returned via expected
     */
    [[nodiscard]] expected<simulation::SimulationResult, EngineError>
    simulate(const models::ArimaGarchSpec& spec,
             const models::composite::ArimaGarchParameters& params, int length, unsigned int seed,
             bool use_student_t = false, double student_t_df = 2.0);

private:
    /**
     * @brief Validate Student-t degrees of freedom parameter.
     * @param df Degrees of freedom to validate
     * @return Error message if invalid, empty string if valid
     */
    static std::string validateStudentTDF(double df) {
        if (df <= 2.0) {
            return "Invalid degrees of freedom for Student-t: must be > 2.0, got " +
                   std::to_string(df);
        }
        return "";
    }
};

}  // namespace ag::api
