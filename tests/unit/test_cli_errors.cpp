// Exit-code mapping of the `ag` CLI (issue #162). The shell test
// tests/cli/test_cli_exit_codes.sh runs the executable for codes 0 and 2-5;
// an unexpected error (code 1) cannot be provoked from the command line, so
// its mapping is checked here, with the rest of the table.

#include "ag/api/Engine.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

#include "CliErrors.hpp"
#include "test_framework.hpp"

using namespace ag::cli;

TEST(exit_codes_are_stable) {
    REQUIRE(kExitOk == 0);
    REQUIRE(kExitError == 1);
    REQUIRE(kExitUsage == 2);
    REQUIRE(kExitInput == 3);
    REQUIRE(kExitEstimation == 4);
    REQUIRE(kExitOutput == 5);
}

TEST(success_returns_the_handlers_code) {
    REQUIRE(executeWithErrorHandling([] { return kExitOk; }) == 0);
}

TEST(each_cli_error_maps_to_its_code) {
    REQUIRE(executeWithErrorHandling([]() -> int { throw UsageError("u"); }) == 2);
    REQUIRE(executeWithErrorHandling([]() -> int { throw InputError("i"); }) == 3);
    REQUIRE(executeWithErrorHandling([]() -> int { throw EstimationError("e"); }) == 4);
    REQUIRE(executeWithErrorHandling([]() -> int { throw OutputError("o"); }) == 5);
}

TEST(unexpected_exception_maps_to_1) {
    REQUIRE(executeWithErrorHandling([]() -> int { throw std::runtime_error("boom"); }) == 1);
    REQUIRE(executeWithErrorHandling([]() -> int { throw 42; }) == 1);
}

TEST(engine_error_kinds_map_to_codes) {
    using ag::api::EngineError;
    using ag::api::EngineErrorKind;
    REQUIRE(engineFailure(EngineError{"a", EngineErrorKind::InvalidArgument}).code() == 2);
    REQUIRE(engineFailure(EngineError{"b", EngineErrorKind::InvalidInput}).code() == 3);
    REQUIRE(engineFailure(EngineError{"c", EngineErrorKind::EstimationFailed}).code() == 4);
    REQUIRE(engineFailure(EngineError{"d", EngineErrorKind::Internal}).code() == 1);
    // An error built without a kind is an unexpected one.
    REQUIRE(engineFailure(EngineError{"e"}).code() == 1);
}

TEST(engine_fit_classifies_its_failures) {
    ag::api::Engine engine;
    const ag::models::ArimaGarchSpec spec(0, 0, 0, 1, 1);

    const std::vector<double> too_short = {0.1, 0.2, 0.3};
    auto short_result = engine.fit(too_short, spec, false);
    REQUIRE(!short_result);
    REQUIRE(short_result.error().kind == ag::api::EngineErrorKind::InvalidInput);

    std::vector<double> non_finite(40, 0.01);
    non_finite[17] = std::numeric_limits<double>::infinity();
    auto nf_result = engine.fit(non_finite, spec, false);
    REQUIRE(!nf_result);
    REQUIRE(nf_result.error().kind == ag::api::EngineErrorKind::InvalidInput);

    std::vector<double> ok(40, 0.01);
    auto df_result = engine.fit(ok, spec, false, true, 1.5);
    REQUIRE(!df_result);
    REQUIRE(df_result.error().kind == ag::api::EngineErrorKind::InvalidArgument);
}

int main() {
    report_test_results("CLI errors");
    return get_test_result();
}
