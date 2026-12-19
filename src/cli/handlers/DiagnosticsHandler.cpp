#include "ag/diagnostics/DiagnosticReport.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <string>

#include "Handlers.hpp"
#include <fmt/core.h>
#include <nlohmann/json.hpp>

namespace ag::cli {

int handleDiagnostics(const std::string& modelFile, const std::string& dataFile,
                      const std::string& outputFile, bool no_header, const std::string& column) {
    return executeWithErrorHandling([&]() {
        fmt::print("Loading model from {}...\n", modelFile);
        const auto model = readModelOrFail(modelFile);

        fmt::print("Loading data from {}...\n", dataFile);
        auto data = readDataOrFail(dataFile, !no_header, column);
        fmt::print("Loaded {} observations\n", data.size());

        const std::size_t ljung_box_lags = std::min(static_cast<std::size_t>(10), data.size() / 5);
        if (ljung_box_lags == 0) {
            throw InputError(fmt::format(
                "Too few observations for diagnostics: need at least 5, got {}", data.size()));
        }

        fmt::print("Running diagnostic tests...\n");

        ag::models::composite::ArimaGarchParameters params(model.getSpec());
        params.arima_params = model.getArimaParams();
        params.garch_params = model.getGarchParams();

        // Test under the model's own innovation distribution (issue #169), as
        // ag fit's report does: bootstrapped p-values for a Student-t, df < 30.
        const auto& innovation = model.getInnovation();
        fmt::print("Innovations: {}\n", describeInnovation(innovation));
        auto diagnostics = ag::diagnostics::computeDiagnostics(
            model.getSpec(), params, data, ljung_box_lags, true,
            innovation.isStudentT() ? "Student-t" : "Normal", innovation.df);

        fmt::print("✅ Diagnostics completed\n\n");
        fmt::print("=== Diagnostic Tests ===\n\n");

        fmt::print("Ljung-Box Test (standardized residuals z_t, DOF = lags - (p + q)):\n");
        fmt::print("  Statistic: {:.4f}\n", diagnostics.ljung_box_residuals.statistic);
        fmt::print("  P-value: {:.4f}\n", diagnostics.ljung_box_residuals.p_value);
        fmt::print("  DOF: {}\n", diagnostics.ljung_box_residuals.dof);
        fmt::print("  Lags: {}\n\n", diagnostics.ljung_box_residuals.lags);

        fmt::print(
            "Ljung-Box Test (squared standardized residuals z_t^2, DOF = lags - (P + Q)):\n");
        fmt::print("  Statistic: {:.4f}\n", diagnostics.ljung_box_squared.statistic);
        fmt::print("  P-value: {:.4f}\n", diagnostics.ljung_box_squared.p_value);
        fmt::print("  DOF: {}\n", diagnostics.ljung_box_squared.dof);
        fmt::print("  Lags: {}\n\n", diagnostics.ljung_box_squared.lags);

        fmt::print("Jarque-Bera Test:\n");
        fmt::print("  Statistic: {:.4f}\n", diagnostics.jarque_bera.statistic);
        fmt::print("  P-value: {:.4f}\n\n", diagnostics.jarque_bera.p_value);

        if (diagnostics.adf.has_value()) {
            fmt::print("Augmented Dickey-Fuller Test:\n");
            fmt::print("  Statistic: {:.4f}\n", diagnostics.adf->statistic);
            fmt::print("  P-value: {:.4f}\n", diagnostics.adf->p_value);
            fmt::print("  Lags: {}\n", diagnostics.adf->lags);
            fmt::print("  Critical values:\n");
            fmt::print("    1%:  {:.4f}\n", diagnostics.adf->critical_value_1pct);
            fmt::print("    5%:  {:.4f}\n", diagnostics.adf->critical_value_5pct);
            fmt::print("    10%: {:.4f}\n\n", diagnostics.adf->critical_value_10pct);
        }

        if (!outputFile.empty()) {
            nlohmann::json j;
            j["ljung_box_residuals"]["statistic"] = diagnostics.ljung_box_residuals.statistic;
            j["ljung_box_residuals"]["p_value"] = diagnostics.ljung_box_residuals.p_value;
            j["ljung_box_residuals"]["dof"] = diagnostics.ljung_box_residuals.dof;
            j["ljung_box_residuals"]["lags"] = diagnostics.ljung_box_residuals.lags;

            j["ljung_box_squared"]["statistic"] = diagnostics.ljung_box_squared.statistic;
            j["ljung_box_squared"]["p_value"] = diagnostics.ljung_box_squared.p_value;
            j["ljung_box_squared"]["dof"] = diagnostics.ljung_box_squared.dof;
            j["ljung_box_squared"]["lags"] = diagnostics.ljung_box_squared.lags;

            j["jarque_bera"]["statistic"] = diagnostics.jarque_bera.statistic;
            j["jarque_bera"]["p_value"] = diagnostics.jarque_bera.p_value;

            if (diagnostics.adf.has_value()) {
                j["adf"]["statistic"] = diagnostics.adf->statistic;
                j["adf"]["p_value"] = diagnostics.adf->p_value;
                j["adf"]["lags"] = diagnostics.adf->lags;
                j["adf"]["critical_value_1pct"] = diagnostics.adf->critical_value_1pct;
                j["adf"]["critical_value_5pct"] = diagnostics.adf->critical_value_5pct;
                j["adf"]["critical_value_10pct"] = diagnostics.adf->critical_value_10pct;
            }

            writeTextFile(outputFile, [&](std::ofstream& file) { file << j.dump(2); });
            fmt::print("Diagnostics saved to {}\n", outputFile);
        }

        return kExitOk;
    });
}

}  // namespace ag::cli
