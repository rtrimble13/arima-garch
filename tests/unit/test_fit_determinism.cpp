// Fits are deterministic (issue #163): the same data, specification, options
// and seed give the same parameters to the last bit; the default seed is
// fixed; a seed of 0 is refused; the seed is recorded in the model file.

#include "ag/api/Engine.hpp"
#include "ag/estimation/Optimizer.hpp"
#include "ag/io/Json.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/selection/CandidateGrid.hpp"
#include "ag/simulation/ArimaGarchSimulator.hpp"

#include <cstring>
#include <filesystem>
#include <vector>

#include "test_framework.hpp"

using ag::api::Engine;
using ag::models::ArimaGarchSpec;
using ag::models::composite::ArimaGarchParameters;

namespace {

std::vector<double> simulatedSeries() {
    ArimaGarchSpec spec(1, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.02;
    params.arima_params.ar_coef[0] = 0.4;
    params.garch_params.omega = 0.02;
    params.garch_params.alpha_coef[0] = 0.08;
    params.garch_params.beta_coef[0] = 0.88;
    ag::simulation::ArimaGarchSimulator simulator(spec, params);
    return simulator.simulate(400, 2024).returns;
}

// Bitwise equality: == would also accept +0.0 against -0.0.
bool sameBits(double a, double b) {
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

bool sameBits(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!sameBits(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

bool sameParameters(const ArimaGarchParameters& a, const ArimaGarchParameters& b) {
    return sameBits(a.arima_params.intercept, b.arima_params.intercept) &&
           sameBits(a.arima_params.ar_coef, b.arima_params.ar_coef) &&
           sameBits(a.arima_params.ma_coef, b.arima_params.ma_coef) &&
           sameBits(a.garch_params.omega, b.garch_params.omega) &&
           sameBits(a.garch_params.alpha_coef, b.garch_params.alpha_coef) &&
           sameBits(a.garch_params.beta_coef, b.garch_params.beta_coef);
}

}  // namespace

TEST(default_seed_is_fixed) {
    REQUIRE(ag::estimation::kDefaultFitSeed == 42u);
    REQUIRE(ag::estimation::OptimizerConfig{}.seed == ag::estimation::kDefaultFitSeed);
}

TEST(fit_twice_gives_identical_parameters) {
    const auto data = simulatedSeries();
    const ArimaGarchSpec spec(1, 0, 1, 1, 1);
    Engine engine;
    auto first = engine.fit(data, spec, false);
    auto second = engine.fit(data, spec, false);
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    REQUIRE(sameParameters(first->summary.parameters, second->summary.parameters));
    REQUIRE(sameBits(first->summary.neg_log_likelihood, second->summary.neg_log_likelihood));
    REQUIRE(first->summary.iterations == second->summary.iterations);
}

TEST(fit_twice_saves_identical_parameters_and_state) {
    const auto data = simulatedSeries();
    const ArimaGarchSpec spec(1, 0, 1, 1, 1);
    Engine engine;
    auto first = engine.fit(data, spec, false);
    auto second = engine.fit(data, spec, false);
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    const auto j1 = ag::io::JsonWriter::toJson(*first->model);
    const auto j2 = ag::io::JsonWriter::toJson(*second->model);
    REQUIRE(j1.at("parameters").dump() == j2.at("parameters").dump());
    REQUIRE(j1.at("state").dump() == j2.at("state").dump());
}

TEST(student_t_fit_twice_gives_identical_parameters) {
    const auto data = simulatedSeries();
    const ArimaGarchSpec spec(0, 0, 0, 1, 1);
    Engine engine;
    auto first = engine.fit(data, spec, false, true, 6.0);
    auto second = engine.fit(data, spec, false, true, 6.0);
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    REQUIRE(sameParameters(first->summary.parameters, second->summary.parameters));
}

TEST(explicit_default_seed_matches_default) {
    const auto data = simulatedSeries();
    const ArimaGarchSpec spec(1, 0, 1, 1, 1);
    Engine engine;
    auto implicit_seed = engine.fit(data, spec, false);
    auto explicit_seed = engine.fit(data, spec, false, false, 2.0, ag::estimation::kDefaultFitSeed);
    REQUIRE(implicit_seed.has_value());
    REQUIRE(explicit_seed.has_value());
    REQUIRE(sameParameters(implicit_seed->summary.parameters, explicit_seed->summary.parameters));
}

TEST(another_seed_is_accepted_and_reproducible) {
    const auto data = simulatedSeries();
    const ArimaGarchSpec spec(1, 0, 1, 1, 1);
    Engine engine;
    auto first = engine.fit(data, spec, false, false, 2.0, 7u);
    auto second = engine.fit(data, spec, false, false, 2.0, 7u);
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    REQUIRE(sameParameters(first->summary.parameters, second->summary.parameters));
}

TEST(seed_zero_is_refused) {
    const auto data = simulatedSeries();
    const ArimaGarchSpec spec(1, 0, 1, 1, 1);
    Engine engine;
    auto fit_result = engine.fit(data, spec, false, false, 2.0, 0u);
    REQUIRE(!fit_result.has_value());
    REQUIRE(fit_result.error().kind == ag::api::EngineErrorKind::InvalidArgument);

    const auto candidates =
        ag::selection::CandidateGrid(ag::selection::CandidateGridConfig(1, 0, 0, 1, 1)).generate();
    auto select_result =
        engine.auto_select(data, candidates, ag::selection::SelectionCriterion::BIC, false, 0u);
    REQUIRE(!select_result.has_value());
    REQUIRE(select_result.error().kind == ag::api::EngineErrorKind::InvalidArgument);
}

TEST(auto_select_twice_gives_identical_parameters) {
    const auto data = simulatedSeries();
    const auto candidates =
        ag::selection::CandidateGrid(ag::selection::CandidateGridConfig(1, 0, 1, 1, 1)).generate();
    Engine engine;
    auto first = engine.auto_select(data, candidates);
    auto second = engine.auto_select(data, candidates);
    REQUIRE(first.has_value());
    REQUIRE(second.has_value());
    REQUIRE(first->selected_spec.arimaSpec.p == second->selected_spec.arimaSpec.p);
    REQUIRE(first->selected_spec.arimaSpec.q == second->selected_spec.arimaSpec.q);
    REQUIRE(sameParameters(first->summary.parameters, second->summary.parameters));
}

TEST(seed_is_recorded_in_the_model_file) {
    const auto data = simulatedSeries();
    const ArimaGarchSpec spec(0, 0, 0, 1, 1);
    Engine engine;
    auto fit_result = engine.fit(data, spec, false, false, 2.0, 7u);
    REQUIRE(fit_result.has_value());

    const auto path = std::filesystem::temp_directory_path() / "ag_test_seed_recorded.json";
    ag::io::ModelMetadata metadata;
    metadata.seed = 7u;
    REQUIRE(ag::io::JsonWriter::saveModel(path, *fit_result->model, metadata).has_value());

    auto json = ag::io::JsonReader::readFromFile(path);
    std::filesystem::remove(path);
    REQUIRE(json.has_value());
    auto loaded = ag::io::JsonReader::metadataFromJson(json->at("metadata"));
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->seed.has_value());
    REQUIRE(*loaded->seed == 7u);
}

TEST(metadata_without_seed_still_loads) {
    nlohmann::json j{
        {"timestamp", "2026-01-01T00:00:00Z"}, {"version", "1.3.0"}, {"model_type", "ArimaGarch"}};
    auto loaded = ag::io::JsonReader::metadataFromJson(j);
    REQUIRE(loaded.has_value());
    REQUIRE(!loaded->seed.has_value());
}

int main() {
    report_test_results("Fit determinism");
    return get_test_result();
}
