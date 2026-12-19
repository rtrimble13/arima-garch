#include "ag/api/Engine.hpp"
#include "ag/io/NumberFormat.hpp"

#include <cmath>
#include <fstream>
#include <string>

#include "Handlers.hpp"
#include <fmt/core.h>

namespace ag::cli {

int handleForecast(const std::string& modelFile, int horizon, const std::string& outputFile) {
    return executeWithErrorHandling([&]() {
        fmt::print("Loading model from {}...\n", modelFile);
        auto model = readModelOrFail(modelFile);
        // The mean and variance forecasts do not depend on the innovation
        // distribution; say which one the model has, for whoever turns the
        // variances into intervals (issue #169).
        fmt::print("Innovations: {}\n", describeInnovation(model.getInnovation()));

        fmt::print("Generating {}-step ahead forecasts...\n", horizon);

        ag::api::Engine engine;
        auto forecast_result = engine.forecast(model, horizon);
        if (!forecast_result) {
            throw engineFailure(forecast_result.error());
        }

        fmt::print("✅ Forecasts generated\n\n");
        fmt::print("Step  Mean Forecast  Std Dev\n");
        fmt::print("----  -------------  -------\n");

        for (int i = 0; i < horizon; ++i) {
            fmt::print("{:4d}  {:13.6f}  {:7.6f}\n", i + 1,
                       forecast_result.value().mean_forecasts[i],
                       std::sqrt(forecast_result.value().variance_forecasts[i]));
        }

        if (!outputFile.empty()) {
            writeTextFile(outputFile, [&](std::ofstream& file) {
                file << "step,mean,variance,std_dev\n";
                for (int i = 0; i < horizon; ++i) {
                    const double mean = forecast_result.value().mean_forecasts[i];
                    const double variance = forecast_result.value().variance_forecasts[i];
                    file << (i + 1) << "," << ag::io::formatRoundTrip(mean) << ","
                         << ag::io::formatRoundTrip(variance) << ","
                         << ag::io::formatRoundTrip(std::sqrt(variance)) << "\n";
                }
            });
            fmt::print("\nForecasts saved to {}\n", outputFile);
        }

        return kExitOk;
    });
}

}  // namespace ag::cli
