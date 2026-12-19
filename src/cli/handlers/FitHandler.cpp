#include "ag/api/Engine.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/report/FitSummary.hpp"

#include <string>
#include <tuple>

#include "Handlers.hpp"
#include <fmt/core.h>

namespace ag::cli {

int handleFit(const std::string& dataFile, const std::string& arimaOrder,
              const std::string& garchOrder, const std::string& outputFile, bool no_header,
              bool use_student_t, double student_t_df, unsigned int seed, bool timestamp,
              const std::string& column, bool no_diagnostics) {
    return executeWithErrorHandling([&]() {
        if (arimaOrder.empty() && garchOrder.empty()) {
            throw UsageError("Must specify at least --arima or --garch parameters");
        }

        int p = 0, d = 0, q = 0;
        int P = 0, Q = 0;

        if (!arimaOrder.empty()) {
            std::tie(p, d, q) = arimaOrderOrFail(arimaOrder);
        }
        if (!garchOrder.empty()) {
            std::tie(P, Q) = garchOrderOrFail(garchOrder);
        }

        const ag::models::ArimaGarchSpec spec = specOrFail(p, d, q, P, Q);

        fmt::print("Loading data from {}...\n", dataFile);
        auto data = readDataOrFail(dataFile, !no_header, column);
        fmt::print("Loaded {} observations\n", data.size());

        const std::string dist_str = use_student_t
                                         ? fmt::format(" with Student-t(df={:.1f})", student_t_df)
                                         : " with Gaussian innovations";
        if (arimaOrder.empty()) {
            fmt::print(
                "Fitting GARCH({},{}) model (ARIMA component uses defaults: ARIMA(0,0,0)){}...\n",
                P, Q, dist_str);
        } else if (garchOrder.empty()) {
            fmt::print("Fitting ARIMA({},{},{}) model (no GARCH component){}...\n", p, d, q,
                       dist_str);
        } else {
            fmt::print("Fitting ARIMA({},{},{})-GARCH({},{}) model{}...\n", p, d, q, P, Q,
                       dist_str);
        }

        ag::api::Engine engine;
        auto fit_result =
            engine.fit(data, spec, !no_diagnostics, use_student_t, student_t_df, seed);
        if (!fit_result) {
            throw engineFailure(fit_result.error());
        }

        fmt::print("✅ Model fitted successfully\n");
        fmt::print("Converged: {}\n", fit_result.value().summary.converged);
        fmt::print("Iterations: {}\n", fit_result.value().summary.iterations);
        fmt::print("Seed: {}\n", seed);
        fmt::print("AIC: {:.4f}\n", fit_result.value().summary.aic);
        fmt::print("BIC: {:.4f}\n", fit_result.value().summary.bic);

        if (!outputFile.empty()) {
            ag::io::ModelMetadata metadata;
            metadata.seed = seed;
            if (timestamp) {
                metadata.stampCurrentTime();
            }
            saveModelOrFail(outputFile, *fit_result.value().model, metadata);
            fmt::print("Model saved to {}\n", outputFile);
        }

        fmt::print("\n{}\n", ag::report::generateTextReport(fit_result.value().summary));
        return kExitOk;
    });
}

}  // namespace ag::cli
