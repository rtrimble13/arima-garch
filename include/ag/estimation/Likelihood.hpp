#pragma once

#include "ag/estimation/InnovationSpec.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/arima/ArimaModel.hpp"
#include "ag/models/garch/GarchModel.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace ag::estimation {

/**
 * @brief One observation's term of the Normal negative log-likelihood:
 *        0.5 * (log(2π) + log(h) + ε² / h).
 *
 * Shared by ArimaGarchLikelihood and Engine::filter so both evaluate exactly
 * the same definition.
 */
class NormalNllTerm {
public:
    NormalNllTerm() : half_log_2pi_(0.5 * std::log(2.0 * std::numbers::pi)) {}

    [[nodiscard]] double operator()(double eps, double h) const noexcept {
        return half_log_2pi_ + 0.5 * (std::log(h) + (eps * eps) / h);
    }

private:
    double half_log_2pi_;
};

/**
 * @brief One observation's term of the unit-variance Student-t negative
 *        log-likelihood with df > 2 degrees of freedom:
 *        -log Γ((df+1)/2) + log Γ(df/2) + 0.5 log(π (df-2)) + 0.5 log(h)
 *        + ((df+1)/2) log(1 + ε² / ((df-2) h)).
 *
 * The df-only constants are computed once, at construction.
 */
class StudentTNllTerm {
public:
    explicit StudentTNllTerm(double df)
        : df_minus_2_(df - 2.0), half_df_plus_1_((df + 1.0) / 2.0),
          df_constant_(-std::lgamma(half_df_plus_1_) + std::lgamma(df / 2.0) +
                       0.5 * std::log(std::numbers::pi * df_minus_2_)) {}

    [[nodiscard]] double operator()(double eps, double h) const noexcept {
        const double standardized_sq = (eps * eps) / (df_minus_2_ * h);
        return df_constant_ + 0.5 * std::log(h) + half_df_plus_1_ * std::log1p(standardized_sq);
    }

private:
    double df_minus_2_;
    double half_df_plus_1_;
    double df_constant_;
};

// InnovationDistribution is defined in InnovationSpec.hpp; included here
// so existing call sites that reach for it through Likelihood.hpp still
// compile.

/**
 * @brief Likelihood computation for ARIMA-GARCH models with Normal or Student-t innovations.
 *
 * ArimaGarchLikelihood computes the negative log-likelihood (NLL) for a combined
 * ARIMA-GARCH model assuming normally distributed or Student-t distributed innovations.
 * This is the objective function typically minimized during maximum likelihood estimation.
 *
 * The likelihood combines two components:
 * 1. ARIMA model: Computes residuals (innovations) ε_t from the conditional mean
 * 2. GARCH model: Computes conditional variances h_t from the residuals
 *
 * The value is the complete log-likelihood: no constant is omitted, so another
 * tool can compute the same number (docs/model_selection.md, "The
 * log-likelihood").
 *
 * Which observations enter the sum. Given n observations y_1..y_n and an
 * ARIMA(p,d,q) mean, the series is differenced d times, leaving m = n - d
 * values w_1..w_m (w = y when d = 0). Every one of the m values enters the
 * sum: there is no burn-in and no conditioning on initial observations.
 *
 * Residuals. ε_t = w_t - μ_t with
 *   μ_t = c + Σ_{i=1..p} φ_i w_{t-i} + Σ_{j=1..q} θ_j ε_{t-j},
 * where pre-sample values w_{t-i} and ε_{t-j} (t-i < 1, t-j < 1) are 0.
 *
 * Conditional variances. With a GARCH(p,q) component,
 *   h_t = ω + Σ_{i=1..q} α_i ε²_{t-i} + Σ_{j=1..p} β_j h_{t-j},
 * started from h_0 = ω / (1 - Σα - Σβ), the unconditional variance, for every
 * pre-sample h_{t-j}, and from ε²_{t-i} = 0 for every pre-sample squared
 * residual. When the unconditional variance does not exist (Σα + Σβ ≥ 1 -
 * 1e-10), h_0 is the sample variance of the residuals, Σ(ε_t - ε̄)² / (m - 1).
 * Each h_t is floored at 1e-10. Without a GARCH component (GARCH(0,0)), h_t is
 * the constant Σ ε_t² / m.
 *
 * For Normal innovations, the negative log-likelihood is:
 *   NLL = Σ_{t=1..m} 0.5 * (log(2π) + log(h_t) + ε_t² / h_t)
 *
 * For Student-t innovations with df > 2 degrees of freedom, scaled to unit
 * variance, the negative log-likelihood is:
 *   NLL = Σ_{t=1..m} -log(Γ((df+1)/2)) + log(Γ(df/2)) + 0.5*log(π*(df-2)*h_t)
 *            + 0.5*(df+1)*log(1 + ε_t²/((df-2)*h_t))
 *
 * The log-likelihood is -NLL.
 */
class ArimaGarchLikelihood {
public:
    /**
     * @brief Construct a likelihood evaluator for a given ARIMA-GARCH specification.
     * @param spec The ARIMA-GARCH model specification
     * @param dist Innovation distribution type (default: Normal)
     */
    explicit ArimaGarchLikelihood(const ag::models::ArimaGarchSpec& spec,
                                  InnovationDistribution dist = InnovationDistribution::Normal);

    /**
     * @brief Compute negative log-likelihood for Normal or Student-t innovations.
     *
     * This method performs the complete likelihood computation:
     * 1. Computes ARIMA residuals from the time series data
     * 2. Computes GARCH conditional variances from the residuals
     * 3. Evaluates the NLL based on the distribution type:
     *    - Normal: Σ 0.5 * (log(2π) + log(h_t) + ε_t² / h_t)
     *    - Student-t: Uses Student-t log-likelihood with specified df
     *    (the full definition is in the class documentation above)
     *
     * The computation is deterministic and efficient, suitable for use in
     * iterative optimization algorithms.
     *
     * @param data Pointer to time series data
     * @param size Number of observations in the time series
     * @param arima_params ARIMA model parameters (intercept, AR, MA coefficients)
     * @param garch_params GARCH model parameters (omega, ARCH, GARCH coefficients)
     * @param df Degrees of freedom for Student-t distribution (required if dist=StudentT, must be >
     * 2)
     * @return Negative log-likelihood value (smaller is better fit)
     * @throws std::invalid_argument if inputs are invalid, parameters violate constraints,
     *         or df is invalid for Student-t distribution
     */
    [[nodiscard]] double
    computeNegativeLogLikelihood(const double* data, std::size_t size,
                                 const ag::models::arima::ArimaParameters& arima_params,
                                 const ag::models::garch::GarchParameters& garch_params,
                                 double df = 0.0) const;

    /**
     * @brief Get the ARIMA-GARCH specification for this likelihood evaluator.
     * @return The ARIMA-GARCH specification
     */
    [[nodiscard]] const ag::models::ArimaGarchSpec& getSpec() const noexcept { return spec_; }

    /**
     * @brief Get the innovation distribution type for this likelihood evaluator.
     * @return The innovation distribution type
     */
    [[nodiscard]] InnovationDistribution getDistribution() const noexcept { return dist_; }

private:
    ag::models::ArimaGarchSpec spec_;      // Model specification
    InnovationDistribution dist_;          // Innovation distribution type
    ag::models::arima::ArimaModel arima_;  // ARIMA model for residuals
    ag::models::garch::GarchModel garch_;  // GARCH model for variances
};

}  // namespace ag::estimation
