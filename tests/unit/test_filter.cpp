// Engine::filter, behind `ag filter` (issue #167): new observations applied
// to a model at fixed parameters, from its saved state or a stated initial
// state, with the log-likelihood under the documented definition (#164).

#include "ag/api/Engine.hpp"
#include "ag/estimation/Likelihood.hpp"
#include "ag/forecasting/Forecaster.hpp"
#include "ag/io/Json.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"
#include "ag/simulation/ArimaGarchSimulator.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>

#include "test_framework.hpp"

using ag::api::Engine;
using ag::api::FilterOptions;
using ag::models::ArimaGarchSpec;
using ag::models::composite::ArimaGarchModel;
using ag::models::composite::ArimaGarchParameters;

namespace {

constexpr double kOmega = 0.02;
constexpr double kAlpha = 0.09;
constexpr double kBeta = 0.87;
constexpr double kMean = 0.001;

std::vector<double> series(std::size_t n, unsigned int seed) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = kMean;
    params.garch_params.omega = kOmega;
    params.garch_params.alpha_coef[0] = kAlpha;
    params.garch_params.beta_coef[0] = kBeta;
    ag::simulation::ArimaGarchSimulator simulator(spec, params);
    return simulator.simulate(static_cast<int>(n), seed).returns;
}

// A fresh GARCH(1,1) model with a constant mean, as a minimal hand-written
// model file describes it (no saved state).
ArimaGarchModel garch11() {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = kMean;
    params.garch_params.omega = kOmega;
    params.garch_params.alpha_coef[0] = kAlpha;
    params.garch_params.beta_coef[0] = kBeta;
    return ArimaGarchModel(spec, params);
}

bool sameBits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

bool relClose(double a, double b, double rel) {
    return std::abs(a - b) <= rel * std::abs(b);
}

// The GARCH(1,1) recursion, written out here independently of the library:
// h_t = ω + α ε²_{t-1} + β h_{t-1}, from h_0 and ε²_0.
struct Reference {
    std::vector<double> eps, h, z, ll;
    double total = 0.0;
};

Reference referenceGarch11(const std::vector<double>& y, double h0, double eps2_0) {
    const double pi = 3.14159265358979323846;
    Reference r;
    double h_prev = h0;
    double eps2_prev = eps2_0;
    for (double v : y) {
        const double eps = v - kMean;
        const double h = kOmega + kAlpha * eps2_prev + kBeta * h_prev;
        const double ll = -0.5 * (std::log(2.0 * pi) + std::log(h) + eps * eps / h);
        r.eps.push_back(eps);
        r.h.push_back(h);
        r.z.push_back(eps / std::sqrt(h));
        r.ll.push_back(ll);
        r.total += ll;
        h_prev = h;
        eps2_prev = eps * eps;
    }
    return r;
}

}  // namespace

TEST(filter_garch11_matches_independent_recursion) {
    const auto y = series(500, 11);
    Engine engine;
    auto result = engine.filter(garch11(), y);
    REQUIRE(result.has_value());

    // A fresh model starts from h_0 = ω / (1 - α - β) and ε²_0 = 0.
    const auto ref = referenceGarch11(y, kOmega / (1.0 - kAlpha - kBeta), 0.0);
    REQUIRE(result->variances.size() == y.size());
    for (std::size_t t = 0; t < y.size(); ++t) {
        REQUIRE(result->observations[t] == t);
        REQUIRE(relClose(result->variances[t], ref.h[t], 1e-12));
        REQUIRE(relClose(result->residuals[t], ref.eps[t], 1e-12));
        REQUIRE(relClose(result->standardized_residuals[t], ref.z[t], 1e-12));
        REQUIRE(relClose(result->log_likelihoods[t], ref.ll[t], 1e-12));
    }
    REQUIRE(relClose(result->log_likelihood, ref.total, 1e-12));
}

TEST(filter_from_a_stated_initial_state) {
    // arch-style backcast: the caller states h_0 and ε²_0.
    const auto y = series(300, 12);
    FilterOptions options;
    options.initial_variance = 0.7;
    options.initial_squared_residual = 0.3;
    Engine engine;
    auto result = engine.filter(garch11(), y, options);
    REQUIRE(result.has_value());

    const auto ref = referenceGarch11(y, 0.7, 0.3);
    // The first variance comes from the stated state, h_1 = ω + α·0.3 + β·0.7.
    // Compared to rounding, not to the bit: a compiler may fuse a multiply and
    // an add (an FMA) in the library and not in this expression, which moves
    // the last bit (seen with the toolchain of ubuntu-26.04).
    REQUIRE(relClose(result->variances[0], kOmega + kAlpha * 0.3 + kBeta * 0.7, 1e-15));
    for (std::size_t t = 0; t < y.size(); ++t) {
        REQUIRE(relClose(result->variances[t], ref.h[t], 1e-12));
    }
    REQUIRE(relClose(result->log_likelihood, ref.total, 1e-12));
}

TEST(filter_in_one_call_or_two_gives_the_same_result) {
    const auto y = series(400, 13);
    const std::vector<double> first(y.begin(), y.begin() + 250);
    const std::vector<double> second(y.begin() + 250, y.end());
    Engine engine;

    auto whole = engine.filter(garch11(), y);
    REQUIRE(whole.has_value());

    // The second call continues from the first call's updated model, saved
    // to a file and read back, as `ag filter -o` then `ag filter -m` do.
    auto part1 = engine.filter(garch11(), first);
    REQUIRE(part1.has_value());
    const auto path = std::filesystem::temp_directory_path() / "ag_test_filter_continue.json";
    REQUIRE(ag::io::JsonWriter::saveModel(path, *part1->model).has_value());
    auto reloaded = ag::io::JsonReader::loadModel(path);
    std::filesystem::remove(path);
    REQUIRE(reloaded.has_value());
    auto part2 = engine.filter(*reloaded, second);
    REQUIRE(part2.has_value());

    REQUIRE(part1->variances.size() + part2->variances.size() == whole->variances.size());
    for (std::size_t t = 0; t < y.size(); ++t) {
        const auto& part = t < first.size() ? *part1 : *part2;
        const std::size_t i = t < first.size() ? t : t - first.size();
        REQUIRE(sameBits(part.variances[i], whole->variances[t]));
        REQUIRE(sameBits(part.residuals[i], whole->residuals[t]));
        REQUIRE(sameBits(part.log_likelihoods[i], whole->log_likelihoods[t]));
    }
    // The totals are sums of the same terms in two groups: equal up to the
    // rounding of the split.
    REQUIRE(relClose(part1->log_likelihood + part2->log_likelihood, whole->log_likelihood, 1e-12));
}

TEST(filter_log_likelihood_is_the_fit_definition) {
    // From a fresh model, the filter's log-likelihood is the one a fit
    // evaluates at the same parameters (ArimaGarchLikelihood).
    const auto y = series(400, 14);
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.002;
    params.arima_params.ar_coef[0] = 0.3;
    params.arima_params.ma_coef[0] = -0.1;
    params.garch_params.omega = kOmega;
    params.garch_params.alpha_coef[0] = kAlpha;
    params.garch_params.beta_coef[0] = kBeta;

    Engine engine;
    for (bool student_t : {false, true}) {
        FilterOptions options;
        if (student_t) {
            options.innovation = ag::estimation::InnovationSpec::studentT(6.0);
        }
        auto result = engine.filter(ArimaGarchModel(spec, params), y, options);
        REQUIRE(result.has_value());

        ag::estimation::ArimaGarchLikelihood likelihood(
            spec, student_t ? ag::estimation::InnovationDistribution::StudentT
                            : ag::estimation::InnovationDistribution::Normal);
        const double nll = likelihood.computeNegativeLogLikelihood(
            y.data(), y.size(), params.arima_params, params.garch_params, student_t ? 6.0 : 0.0);
        REQUIRE(relClose(result->log_likelihood, -nll, 1e-12));
    }
}

TEST(filter_at_fitted_parameters_reproduces_the_fit_log_likelihood) {
    const auto y = series(400, 15);
    const ArimaGarchSpec spec(0, 0, 0, 1, 1);
    Engine engine;
    auto fit = engine.fit(y, spec, false);
    REQUIRE(fit.has_value());

    auto result = engine.filter(ArimaGarchModel(spec, fit->summary.parameters), y);
    REQUIRE(result.has_value());
    REQUIRE(relClose(result->log_likelihood, -fit->summary.neg_log_likelihood, 1e-12));
}

TEST(filter_updated_model_forecasts_from_the_last_observation) {
    const auto y = series(200, 16);
    Engine engine;
    auto result = engine.filter(garch11(), y);
    REQUIRE(result.has_value());

    ag::forecasting::Forecaster forecaster(*result->model);
    const auto forecast = forecaster.forecast(1);
    const double eps_T = result->residuals.back();
    const double h_T = result->variances.back();
    REQUIRE(relClose(forecast.variance_forecasts[0], kOmega + kAlpha * eps_T * eps_T + kBeta * h_T,
                     1e-12));
}

TEST(filter_skips_observations_that_prime_differencing) {
    // A fresh d = 1 model has no level to difference the first observation
    // against: it produces no row, and the rows are numbered by observation.
    ArimaGarchSpec spec(0, 1, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.garch_params.omega = kOmega;
    params.garch_params.alpha_coef[0] = kAlpha;
    params.garch_params.beta_coef[0] = kBeta;
    const std::vector<double> levels = {100.0, 100.5, 99.8, 100.9, 101.2};
    Engine engine;
    auto result = engine.filter(ArimaGarchModel(spec, params), levels);
    REQUIRE(result.has_value());
    REQUIRE(result->observations.size() == levels.size() - 1);
    REQUIRE(result->observations.front() == 1);
    REQUIRE(sameBits(result->residuals[0], 100.5 - 100.0));
}

TEST(filter_refusals) {
    Engine engine;
    const auto y = series(50, 17);
    using Kind = ag::api::EngineErrorKind;

    auto empty = engine.filter(garch11(), {});
    REQUIRE(!empty && empty.error().kind == Kind::InvalidInput);

    auto non_finite = y;
    non_finite[3] = std::numeric_limits<double>::quiet_NaN();
    auto nan_result = engine.filter(garch11(), non_finite);
    REQUIRE(!nan_result && nan_result.error().kind == Kind::InvalidInput);

    FilterOptions low_df;
    low_df.innovation = {ag::estimation::InnovationDistribution::StudentT, 2.0};
    auto df_result = engine.filter(garch11(), y, low_df);
    REQUIRE(!df_result && df_result.error().kind == Kind::InvalidArgument);

    FilterOptions bad_variance;
    bad_variance.initial_variance = 0.0;
    auto var_result = engine.filter(garch11(), y, bad_variance);
    REQUIRE(!var_result && var_result.error().kind == Kind::InvalidArgument);

    FilterOptions bad_sq;
    bad_sq.initial_squared_residual = -1.0;
    auto sq_result = engine.filter(garch11(), y, bad_sq);
    REQUIRE(!sq_result && sq_result.error().kind == Kind::InvalidArgument);

    ArimaGarchSpec arima_only(1, 0, 0, 0, 0);
    ArimaGarchParameters arima_params(arima_only);
    arima_params.arima_params.ar_coef[0] = 0.2;
    arima_params.garch_params.omega = 0.5;
    FilterOptions arima_only_initial;
    arima_only_initial.initial_variance = 1.0;
    auto null_garch =
        engine.filter(ArimaGarchModel(arima_only, arima_params), y, arima_only_initial);
    REQUIRE(!null_garch && null_garch.error().kind == Kind::InvalidArgument);
}

// An ARIMA-only model filters with its constant variance omega (issue #180).
TEST(filter_arima_only_uses_its_variance) {
    ArimaGarchSpec arima_only(1, 0, 0, 0, 0);
    ArimaGarchParameters params(arima_only);
    params.arima_params.ar_coef[0] = 0.2;
    params.garch_params.omega = 0.5;
    const std::vector<double> y = {0.1, -0.3, 0.2, 0.05, -0.15};

    ag::api::Engine engine;
    auto result = engine.filter(ArimaGarchModel(arima_only, params), y);
    REQUIRE(result.has_value());
    REQUIRE(result->variances.size() == y.size());
    for (double h : result->variances) {
        REQUIRE(h == 0.5);
    }
}

int main() {
    report_test_results("Filter");
    return get_test_result();
}
