#include "ag/estimation/FitDriver.hpp"

#include "ag/estimation/Likelihood.hpp"
#include "ag/estimation/ParameterInitialization.hpp"
#include "ag/estimation/ParameterVector.hpp"
#include "ag/models/arima/ArimaModel.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ag::estimation {

namespace {

bool allFinite(const std::vector<double>& values) {
    for (double v : values) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

// An ARIMA-only model (GARCH(0,0)) has the constant variance h_t = omega. The
// likelihood profiles it out as sum(eps^2) / m over the ARIMA residuals
// (GarchModel::computeConditionalVariances), so the fit never optimizes it.
// Store that estimate in omega so the fitted model forecasts, simulates and
// filters with the variance its fit used (issue #180).
void setArimaOnlyVariance(const double* data, std::size_t n, const ag::models::ArimaGarchSpec& spec,
                          FitOutcome& outcome) {
    if (!spec.garchSpec.isNull()) {
        return;
    }
    const ag::models::arima::ArimaModel arima(spec.arimaSpec);
    const auto residuals = arima.computeResiduals(data, n, outcome.parameters.arima_params);
    if (residuals.empty()) {
        throw std::invalid_argument("No residuals to estimate the ARIMA-only variance from");
    }
    double sum_sq = 0.0;
    for (double e : residuals) {
        sum_sq += e * e;
    }
    const double variance = sum_sq / static_cast<double>(residuals.size());
    if (!std::isfinite(variance) || variance <= 0.0) {
        throw std::invalid_argument("The ARIMA-only residual variance is not positive and finite");
    }
    outcome.parameters.garch_params.omega = variance;
}

}  // namespace

std::optional<FitOutcome> runFit(const double* data, std::size_t n,
                                 const ag::models::ArimaGarchSpec& spec,
                                 const FitOptions& options) {
    if (data == nullptr || n == 0) {
        return std::nullopt;
    }

    // Validate input finiteness once, up front. This must happen outside the
    // optimizer objective: the objective maps thrown exceptions to
    // CONSTRAINT_PENALTY, so non-finite data evaluated there would produce a
    // flat penalty surface that Nelder-Mead can report as "converged" on
    // garbage parameters. Failing here yields an actionable non-converged
    // outcome instead.
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) {
            FitOutcome failure(spec);
            failure.converged = false;
            failure.message =
                "Input data contains non-finite values (NaN or Inf) at index " + std::to_string(i);
            return failure;
        }
    }

    // Initialize parameters from data. If this throws we return a non-
    // converged outcome with the error message so the caller has actionable
    // diagnostics (e.g. "Insufficient data after differencing").
    ag::models::arima::ArimaParameters arima_init(spec.arimaSpec.p, spec.arimaSpec.q);
    ag::models::garch::GarchParameters garch_init(spec.garchSpec.p, spec.garchSpec.q);
    try {
        auto initialized = initializeArimaGarchParameters(data, n, spec);
        arima_init = std::move(initialized.first);
        garch_init = std::move(initialized.second);
    } catch (const std::exception& e) {
        FitOutcome failure(spec);
        failure.converged = false;
        failure.message = std::string("Parameter initialization failed: ") + e.what();
        return failure;
    } catch (...) {
        FitOutcome failure(spec);
        failure.converged = false;
        failure.message = "Parameter initialization failed: unknown error";
        return failure;
    }

    const InnovationDistribution dist = options.innovation.type;
    const double df = options.innovation.df;
    ArimaGarchLikelihood likelihood(spec, dist);

    std::vector<double> initial_params = param_vector::pack(spec, arima_init, garch_init);
    if (initial_params.empty()) {
        // Degenerate spec with no free parameters. Nothing to optimize.
        FitOutcome outcome(spec);
        outcome.parameters.arima_params = arima_init;
        outcome.parameters.garch_params = garch_init;
        try {
            outcome.neg_log_likelihood =
                likelihood.computeNegativeLogLikelihood(data, n, arima_init, garch_init, df);
            if (!std::isfinite(outcome.neg_log_likelihood)) {
                throw std::runtime_error("the likelihood is not finite");
            }
            setArimaOnlyVariance(data, n, spec, outcome);
        } catch (const std::exception& e) {
            outcome.converged = false;
            outcome.message = std::string("Likelihood evaluation failed: ") + e.what();
            return outcome;
        } catch (...) {
            outcome.converged = false;
            outcome.message = "Likelihood evaluation failed: unknown error";
            return outcome;
        }
        outcome.converged = true;
        outcome.iterations = 0;
        outcome.message = "No free parameters; returning initial values";
        return outcome;
    }

    // Single canonical objective. Returns CONSTRAINT_PENALTY for
    // infeasible parameter vectors and for exceptions raised by the
    // likelihood (e.g. non-positive variance at a degenerate point).
    auto objective = [&](const std::vector<double>& params) -> double {
        ag::models::arima::ArimaParameters arima_p(spec.arimaSpec.p, spec.arimaSpec.q);
        ag::models::garch::GarchParameters garch_p(spec.garchSpec.p, spec.garchSpec.q);
        try {
            param_vector::unpack(params, spec, arima_p, garch_p);
        } catch (...) {
            return CONSTRAINT_PENALTY;
        }

        // Enforce AR stationarity (mirrors the GARCH constraint below): steer
        // the optimizer away from the explosive AR region, where the mean
        // recursion diverges. A zero-order AR part is trivially stationary, so
        // this is a no-op for those specs. MA invertibility is intentionally
        // not enforced (a non-invertible MA has an observationally-equivalent
        // invertible representation); it remains report-only.
        if (!arima_p.isStationary()) {
            return CONSTRAINT_PENALTY;
        }

        if (!spec.garchSpec.isNull()) {
            if (!garch_p.isPositive() || !garch_p.isStationary()) {
                return CONSTRAINT_PENALTY;
            }
        }

        try {
            return likelihood.computeNegativeLogLikelihood(data, n, arima_p, garch_p, df);
        } catch (...) {
            return CONSTRAINT_PENALTY;
        }
    };

    // A start at the penalty or at a non-finite value is a failure, not a fit
    // (issue #179). The penalty surface is flat, so Nelder-Mead would report
    // "converged" there after 0 iterations; with data of extreme magnitude
    // (e.g. near 1e308) even the initial parameters are not finite.
    {
        const double start_value = objective(initial_params);
        if (!std::isfinite(start_value) || start_value >= CONSTRAINT_PENALTY ||
            !allFinite(initial_params)) {
            FitOutcome failure(spec);
            failure.converged = false;
            failure.message =
                "The likelihood is not finite at the starting parameters (check the data's "
                "scale and that it is not degenerate); nothing was fitted";
            return failure;
        }
    }

    const OptimizerConfig& cfg = options.optimizer;
    NelderMeadOptimizer optimizer(cfg.ftol, cfg.xtol, cfg.max_iterations);

    OptimizationResultWithRestarts result;
    try {
        result = optimizeWithRestarts(optimizer, objective, initial_params, cfg.restarts,
                                      cfg.perturbation_scale, cfg.seed);
    } catch (const std::exception& e) {
        FitOutcome failure(spec);
        failure.converged = false;
        failure.message = std::string("Optimizer failed: ") + e.what();
        return failure;
    } catch (...) {
        FitOutcome failure(spec);
        failure.converged = false;
        failure.message = "Optimizer failed: unknown error";
        return failure;
    }

    FitOutcome outcome(spec);
    try {
        param_vector::unpack(result.parameters, spec, outcome.parameters.arima_params,
                             outcome.parameters.garch_params);
    } catch (const std::exception& e) {
        FitOutcome failure(spec);
        failure.converged = false;
        failure.message = std::string("Parameter unpack failed: ") + e.what();
        return failure;
    } catch (...) {
        FitOutcome failure(spec);
        failure.converged = false;
        failure.message = "Parameter unpack failed: unknown error";
        return failure;
    }

    // The unpacker leaves arima params at their constructed defaults when
    // the spec is zero-order; carry over the initialized intercept (zero)
    // and any state we'd expect for the report. For non-zero specs the
    // unpacker has already filled them.
    outcome.neg_log_likelihood = result.objective_value;
    outcome.converged = result.converged;
    outcome.iterations = result.iterations;
    outcome.message = result.message;

    // An end at the penalty, or at non-finite parameters, is a failure
    // whatever the optimizer's own convergence test said (issue #179).
    if (!std::isfinite(result.objective_value) || result.objective_value >= CONSTRAINT_PENALTY ||
        !allFinite(result.parameters)) {
        outcome.converged = false;
        outcome.message = "The optimizer ended at an infeasible or non-finite point (objective " +
                          std::to_string(result.objective_value) + "); no valid fit was found";
        return outcome;
    }

    try {
        setArimaOnlyVariance(data, n, spec, outcome);
    } catch (const std::exception& e) {
        FitOutcome failure(spec);
        failure.converged = false;
        failure.message = std::string("ARIMA-only variance estimation failed: ") + e.what();
        return failure;
    }

    return outcome;
}

}  // namespace ag::estimation
