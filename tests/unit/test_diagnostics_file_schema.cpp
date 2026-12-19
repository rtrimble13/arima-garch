// The diagnostics file `ag diagnostics -o` writes has exactly the keys that
// docs/file_formats.md ("Diagnostics JSON Schema") documents (issue #182).
// The test reads the documented example from the docs and a file written by
// the CLI handler, and compares their key structure, so the two cannot drift.

#include "ag/io/Json.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"
#include "ag/simulation/ArimaGarchSimulator.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Handlers.hpp"
#include "test_framework.hpp"
#include <nlohmann/json.hpp>

using ag::models::ArimaGarchSpec;
using ag::models::composite::ArimaGarchModel;
using ag::models::composite::ArimaGarchParameters;

namespace {

std::string readText(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open " + path.string());
    }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// The first ```json block after the "### Diagnostics JSON Schema" heading.
nlohmann::json documentedSchema() {
    const std::string docs =
        readText(std::filesystem::path(AG_SOURCE_DIR) / "docs/file_formats.md");
    const auto heading = docs.find("### Diagnostics JSON Schema");
    REQUIRE(heading != std::string::npos);
    const std::string fence = "```json\n";
    const auto open = docs.find(fence, heading);
    REQUIRE(open != std::string::npos);
    const auto begin = open + fence.size();
    const auto close = docs.find("```", begin);
    REQUIRE(close != std::string::npos);
    return nlohmann::json::parse(docs.substr(begin, close - begin));
}

// Every key path in a JSON object, e.g. "adf", "adf.lags".
void collectKeys(const nlohmann::json& j, const std::string& prefix, std::set<std::string>& keys) {
    if (!j.is_object()) {
        return;
    }
    for (const auto& [key, value] : j.items()) {
        const std::string path = prefix.empty() ? key : prefix + "." + key;
        keys.insert(path);
        collectKeys(value, path, keys);
    }
}

std::set<std::string> keysOf(const nlohmann::json& j) {
    std::set<std::string> keys;
    collectKeys(j, "", keys);
    return keys;
}

std::string describe(const std::set<std::string>& keys) {
    std::ostringstream out;
    for (const auto& key : keys) {
        out << key << ' ';
    }
    return out.str();
}

std::filesystem::path tempPath(const std::string& name) {
    return std::filesystem::temp_directory_path() / name;
}

}  // namespace

TEST(diagnostics_file_keys_match_documented_schema) {
    const ArimaGarchSpec spec(1, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.0;
    params.arima_params.ar_coef = {0.3};
    params.garch_params.omega = 0.1;
    params.garch_params.alpha_coef = {0.1};
    params.garch_params.beta_coef = {0.8};

    const auto model_path = tempPath("ag_test_diag_schema_model.json");
    const auto data_path = tempPath("ag_test_diag_schema_data.csv");
    const auto out_path = tempPath("ag_test_diag_schema_out.json");

    REQUIRE(ag::io::JsonWriter::saveModel(model_path, ArimaGarchModel(spec, params)).has_value());
    {
        ag::simulation::ArimaGarchSimulator sim(spec, params);
        const auto returns = sim.simulate(300, 5).returns;
        std::ofstream data(data_path);
        data << "value\n";
        for (double y : returns) {
            data << y << '\n';
        }
    }

    REQUIRE(ag::cli::handleDiagnostics(model_path.string(), data_path.string(), out_path.string(),
                                       false) == 0);
    const auto written = nlohmann::json::parse(readText(out_path));
    std::filesystem::remove(model_path);
    std::filesystem::remove(data_path);
    std::filesystem::remove(out_path);

    const auto documented = keysOf(documentedSchema());
    const auto actual = keysOf(written);
    if (documented != actual) {
        throw std::runtime_error("documented keys: " + describe(documented) +
                                 "| written keys: " + describe(actual));
    }
}

int main() {
    report_test_results("Diagnostics file schema");
    return get_test_result();
}
