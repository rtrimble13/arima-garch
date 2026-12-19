#include "ag/api/Engine.hpp"
#include "ag/io/NumberFormat.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"

#include <fstream>
#include <string>

#include "Handlers.hpp"
#include <fmt/core.h>

namespace ag::cli {

int handleSimulate(const std::string& arimaOrder, const std::string& garchOrder, int length,
                   unsigned int seed, const std::string& outputFile, bool use_student_t,
                   double student_t_df) {
    return executeWithErrorHandling([&]() {
        auto [p, d, q] = arimaOrderOrFail(arimaOrder);
        auto [P, Q] = garchOrderOrFail(garchOrder);
        const ag::models::ArimaGarchSpec spec = specOrFail(p, d, q, P, Q);

        ag::models::composite::ArimaGarchParameters params(spec);
        params.arima_params.intercept = 0.0;
        if (p > 0)
            params.arima_params.ar_coef[0] = 0.5;
        if (q > 0)
            params.arima_params.ma_coef[0] = 0.3;
        // An ARIMA-only model's omega is its constant variance; simulate
        // ARIMA-only paths with unit-variance innovations.
        params.garch_params.omega = spec.garchSpec.isNull() ? 1.0 : 0.01;
        if (P > 0)
            params.garch_params.alpha_coef[0] = 0.1;
        if (Q > 0)
            params.garch_params.beta_coef[0] = 0.85;

        const std::string dist_str = use_student_t
                                         ? fmt::format(" with Student-t(df={:.1f})", student_t_df)
                                         : " with Gaussian innovations";
        fmt::print("Simulating {} observations from ARIMA({},{},{})-GARCH({},{}) model{}...\n",
                   length, p, d, q, P, Q, dist_str);

        ag::api::Engine engine;
        auto sim_result = engine.simulate(spec, params, length, seed, use_student_t, student_t_df);
        if (!sim_result) {
            throw engineFailure(sim_result.error());
        }

        fmt::print("✅ Simulation completed\n");

        if (!outputFile.empty()) {
            writeTextFile(outputFile, [&](std::ofstream& file) {
                file << "observation,return,volatility\n";
                for (size_t i = 0; i < sim_result.value().returns.size(); ++i) {
                    file << (i + 1) << "," << ag::io::formatRoundTrip(sim_result.value().returns[i])
                         << "," << ag::io::formatRoundTrip(sim_result.value().volatilities[i])
                         << "\n";
                }
            });
            fmt::print("Simulation saved to {}\n", outputFile);
        }

        return kExitOk;
    });
}

}  // namespace ag::cli
