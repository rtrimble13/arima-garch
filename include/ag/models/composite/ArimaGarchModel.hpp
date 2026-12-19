#pragma once

#include "ag/estimation/InnovationSpec.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/arima/ArimaModel.hpp"
#include "ag/models/arima/ArimaState.hpp"
#include "ag/models/garch/GarchModel.hpp"
#include "ag/models/garch/GarchState.hpp"
#include "ag/util/Differencing.hpp"

#include <cstddef>

namespace ag::models::composite {

/**
 * @brief Combined parameters for an ARIMA-GARCH model.
 *
 * Contains both ARIMA parameters (for conditional mean) and GARCH parameters
 * (for conditional variance).
 */
struct ArimaGarchParameters {
    arima::ArimaParameters arima_params;  // ARIMA parameters (intercept, AR, MA)
    garch::GarchParameters garch_params;  // GARCH parameters (omega, alpha, beta)

    /**
     * @brief Construct ARIMA-GARCH parameters with given specification.
     * @param spec ARIMA-GARCH specification
     */
    explicit ArimaGarchParameters(const ag::models::ArimaGarchSpec& spec)
        : arima_params(spec.arimaSpec.p, spec.arimaSpec.q),
          garch_params(spec.garchSpec.p, spec.garchSpec.q) {}
};

/**
 * @brief Output from a single ARIMA-GARCH model update.
 *
 * Contains the conditional mean (mu_t) and conditional variance (h_t)
 * produced by the model for a single observation.
 */
struct ArimaGarchOutput {
    double mu_t;  // Conditional mean at time t
    double h_t;   // Conditional variance at time t
    // Innovation ε_t on the differenced scale, exactly as the recursion used
    // it (y_t - mu_t can differ from it in the last bit). Meaningful only when
    // has_innovation is true.
    double eps_t = 0.0;
    // False for predict(), and for update() while a d > 0 model's
    // differencer is still priming (no innovation exists yet).
    bool has_innovation = false;
};

/**
 * @brief ARIMA-GARCH model that encapsulates fitted parameters and state.
 *
 * ArimaGarchModel combines an ARIMA model for the conditional mean with a
 * GARCH model for the conditional variance. It maintains the state for both
 * components and provides an update() method for sequential processing of
 * time series observations.
 *
 * The model follows this two-step process:
 * 1. ARIMA component computes conditional mean μ_t and residual ε_t
 * 2. GARCH component computes conditional variance h_t from residuals
 *
 * The update() method processes a single new observation, updates both states,
 * and returns μ_t and h_t for that observation.
 *
 * Differencing (d > 0): update() consumes raw level observations and
 * differences them internally (Δ^d) before running the ARMA/GARCH recursion,
 * which therefore operates on the stationary differenced series exactly as the
 * fit does. The first d observations only prime the differencing pipeline (no
 * innovation is produced). The conditional mean returned by update() is
 * re-integrated to the original level scale, and the Forecaster integrates
 * forecasts back to levels using the model's differencing anchors (see
 * getDifferencer()).
 */
class ArimaGarchModel {
public:
    /**
     * @brief Construct an ARIMA-GARCH model with given specification and parameters.
     * @param spec ARIMA-GARCH specification
     * @param params ARIMA-GARCH parameters (fitted coefficients)
     */
    ArimaGarchModel(const ag::models::ArimaGarchSpec& spec, const ArimaGarchParameters& params);

    /**
     * @brief Update the model with a new observation.
     *
     * This method processes a single new observation y_t through the ARIMA-GARCH
     * model:
     * 1. Computes the conditional mean μ_t using the ARIMA component
     * 2. Computes the residual ε_t = y_t - μ_t
     * 3. Computes the conditional variance h_t using the GARCH component
     * 4. Updates both ARIMA and GARCH states for the next observation
     *
     * The method is designed for sequential processing without reallocation,
     * making it efficient for online/streaming applications.
     *
     * @param y_t The new observation at time t
     * @return ArimaGarchOutput containing μ_t and h_t
     */
    ArimaGarchOutput update(double y_t);

    /**
     * @brief Predict conditional mean and variance without updating state.
     *
     * Computes the one-step-ahead predictions using only information available
     * up to time t-1, without updating the internal state.
     *
     * Note on scale: the returned mean is on the differenced (stationary) scale
     * the recursion operates on. For a level-scale mean (and diagnostic
     * residuals), use update(), which differences/integrates internally; for
     * level forecasts use the Forecaster, which integrates predict-style
     * forecasts back to levels.
     *
     * @return ArimaGarchOutput containing the differenced-scale μ_t and h_t
     */
    [[nodiscard]] ArimaGarchOutput predict() const;

    /**
     * @brief Restore the internal ARIMA and GARCH states.
     *
     * Replaces the fresh zero-history states created by the constructor with
     * previously saved states (e.g. when deserializing a fitted model), so
     * that subsequent forecasts continue from the model's terminal state
     * rather than from zero history. The supplied states must have been built
     * for the same orders as this model's specification.
     *
     * @param arima_state The restored ARIMA state
     * @param garch_state The restored GARCH state
     */
    void restoreState(const arima::ArimaState& arima_state, const garch::GarchState& garch_state) {
        mean_state_ = arima_state;
        var_state_ = garch_state;
    }

    /**
     * @brief Restore the differencing anchors (for d > 0 models).
     *
     * Used when deserializing a fitted model so that forecasts integrate from
     * the saved terminal levels rather than from zero initial conditions. The
     * supplied differencer must have the same order as this model's spec.
     *
     * @param differencer The restored streaming differencer
     */
    void restoreDifferencer(const ag::util::StreamingDifferencer& differencer) {
        differencer_ = differencer;
    }

    /**
     * @brief Get the ARIMA-GARCH specification for this model.
     * @return The ARIMA-GARCH specification
     */
    [[nodiscard]] const ag::models::ArimaGarchSpec& getSpec() const noexcept { return spec_; }

    /**
     * @brief Get the ARIMA parameters.
     * @return Reference to ARIMA parameters
     */
    [[nodiscard]] const arima::ArimaParameters& getArimaParams() const noexcept {
        return params_.arima_params;
    }

    /**
     * @brief Get the GARCH parameters.
     * @return Reference to GARCH parameters
     */
    [[nodiscard]] const garch::GarchParameters& getGarchParams() const noexcept {
        return params_.garch_params;
    }

    /**
     * @brief Get the current ARIMA state.
     * @return Reference to ARIMA state
     */
    [[nodiscard]] const arima::ArimaState& getArimaState() const noexcept { return mean_state_; }

    /**
     * @brief Get the current GARCH state.
     * @return Reference to GARCH state
     */
    [[nodiscard]] const garch::GarchState& getGarchState() const noexcept { return var_state_; }

    /**
     * @brief Get the differencing state (anchors) for d > 0 models.
     *
     * The Forecaster copies this to integrate differenced-scale forecasts back
     * to the original level scale. For d == 0 it is an identity differencer.
     * @return Reference to the streaming differencer
     */
    [[nodiscard]] const ag::util::StreamingDifferencer& getDifferencer() const noexcept {
        return differencer_;
    }

    /**
     * @brief The innovation distribution of the model (issue #169).
     *
     * Normal unless set. A fit sets it to the distribution it was estimated
     * under, the model file records it, and the commands that read a model
     * (simulate, forecast, filter, diagnostics) use it.
     */
    [[nodiscard]] const ag::estimation::InnovationSpec& getInnovation() const noexcept {
        return innovation_;
    }

    /**
     * @brief Set the innovation distribution.
     * @throws std::invalid_argument for a Student-t with df <= 2
     */
    void setInnovation(const ag::estimation::InnovationSpec& innovation) {
        innovation_ = innovation.isStudentT()
                          ? ag::estimation::InnovationSpec::studentT(innovation.df)
                          : ag::estimation::InnovationSpec::normal();
    }

private:
    ag::models::ArimaGarchSpec spec_;             // Model specification
    ArimaGarchParameters params_;                 // Model parameters (fitted coefficients)
    arima::ArimaModel arima_model_;               // ARIMA model instance
    garch::GarchModel garch_model_;               // GARCH model instance
    arima::ArimaState mean_state_;                // State for ARIMA recursion (differenced scale)
    garch::GarchState var_state_;                 // State for GARCH recursion
    ag::util::StreamingDifferencer differencer_;  // Δ^d / integration anchors
    ag::estimation::InnovationSpec innovation_ = ag::estimation::InnovationSpec::normal();

    /**
     * @brief Compute conditional mean for the current observation.
     *
     * Uses the ARIMA model to compute the expected value based on historical
     * observations and residuals.
     *
     * @return The conditional mean μ_t
     */
    [[nodiscard]] double computeConditionalMean() const;

    /**
     * @brief Compute conditional variance for the current observation.
     *
     * Uses the GARCH model to compute the conditional variance based on historical
     * variances and squared residuals. For ARIMA-only models (null GARCH spec),
     * returns the initial variance.
     *
     * @return The conditional variance h_t
     */
    [[nodiscard]] double computeConditionalVariance() const;
};

}  // namespace ag::models::composite
