// Every number written to a file is written at full precision (issue #166):
// what `ag` writes reads back as the same double, bit for bit. The CLI
// handlers are called directly (they are built as the ag_cli library) and
// their files compared with the values computed in memory. CsvWriter's
// default is tested in test_io_csv.cpp. This file includes both CsvWriter.hpp
// and Json.hpp, which share one ag::io::Success (issue #183).

#include "ag/api/Engine.hpp"
#include "ag/io/CsvWriter.hpp"
#include "ag/io/Json.hpp"
#include "ag/io/NumberFormat.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"
#include "ag/simulation/ArimaGarchSimulator.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "Handlers.hpp"
#include "test_framework.hpp"

using ag::models::ArimaGarchSpec;
using ag::models::composite::ArimaGarchModel;
using ag::models::composite::ArimaGarchParameters;

namespace {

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

// Read a CSV file with a header row into rows of doubles.
std::vector<std::vector<double>> readNumericCsv(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);  // header
    std::vector<std::vector<double>> rows;
    while (std::getline(in, line)) {
        std::vector<double> row;
        std::stringstream ss(line);
        std::string cell;
        while (std::getline(ss, cell, ',')) {
            char* end = nullptr;
            row.push_back(std::strtod(cell.c_str(), &end));
            if (end == cell.c_str() || *end != '\0') {
                throw std::runtime_error("not a number: '" + cell + "'");
            }
        }
        rows.push_back(row);
    }
    return rows;
}

// A model whose parameters and state are not short decimals, so six
// significant digits would lose most of their bits.
ArimaGarchModel awkwardModel() {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 1.0 / 3000.0;
    params.arima_params.ar_coef[0] = 2.0 / 7.0;
    params.arima_params.ma_coef[0] = -1.0 / 9.0;
    params.garch_params.omega = 1.0 / 70000.0;
    params.garch_params.alpha_coef[0] = 0.1 / 1.1;
    params.garch_params.beta_coef[0] = 0.8 + 1.0 / 300.0;
    ArimaGarchModel model(spec, params);
    for (double y : {0.0123456789, -0.0234567891, 0.00345678912, 0.0456789123, -0.00567891234,
                     0.0167891234, -0.0378912345}) {
        model.update(y);
    }
    return model;
}

std::filesystem::path tempPath(const std::string& name) {
    return std::filesystem::temp_directory_path() / name;
}

}  // namespace

TEST(format_round_trip_is_exact) {
    const std::vector<double> values = {0.1,
                                        1.0 / 3.0,
                                        0.1 + 0.2,
                                        -2.0 / 7.0,
                                        1e-300,
                                        5e-324,
                                        std::numeric_limits<double>::max(),
                                        std::numeric_limits<double>::min(),
                                        123456789.123456789,
                                        -0.0,
                                        0.0};
    for (double v : values) {
        const std::string text = ag::io::formatRoundTrip(v);
        REQUIRE(sameBits(std::strtod(text.c_str(), nullptr), v));
    }
}

TEST(forecast_file_reads_back_bit_identical) {
    const auto model_path = tempPath("ag_test_precision_model.json");
    const auto out_path = tempPath("ag_test_precision_forecast.csv");
    REQUIRE(ag::io::JsonWriter::saveModel(model_path, awkwardModel()).has_value());

    const int horizon = 25;
    REQUIRE(ag::cli::handleForecast(model_path.string(), horizon, out_path.string()) == 0);

    auto model = ag::io::JsonReader::loadModel(model_path);
    REQUIRE(model.has_value());
    ag::api::Engine engine;
    auto expected = engine.forecast(*model, horizon);
    REQUIRE(expected.has_value());

    const auto rows = readNumericCsv(out_path);
    std::filesystem::remove(model_path);
    std::filesystem::remove(out_path);
    REQUIRE(rows.size() == static_cast<std::size_t>(horizon));
    for (int i = 0; i < horizon; ++i) {
        REQUIRE(rows[i].size() == 4);
        REQUIRE(rows[i][0] == i + 1);
        REQUIRE(sameBits(rows[i][1], expected->mean_forecasts[i]));
        REQUIRE(sameBits(rows[i][2], expected->variance_forecasts[i]));
        REQUIRE(sameBits(rows[i][3], std::sqrt(expected->variance_forecasts[i])));
    }
}

TEST(sim_file_reads_back_bit_identical) {
    const auto out_path = tempPath("ag_test_precision_sim.csv");
    const int length = 200;
    const unsigned int seed = 17;
    REQUIRE(ag::cli::handleSimulate("1,0,1", "1,1", length, seed, out_path.string(), false, 0.0) ==
            0);

    // The parameters `ag sim` uses (SimulateHandler.cpp).
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.0;
    params.arima_params.ar_coef[0] = 0.5;
    params.arima_params.ma_coef[0] = 0.3;
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;
    ag::api::Engine engine;
    auto expected = engine.simulate(spec, params, length, seed);
    REQUIRE(expected.has_value());

    const auto rows = readNumericCsv(out_path);
    std::filesystem::remove(out_path);
    REQUIRE(rows.size() == static_cast<std::size_t>(length));
    for (int i = 0; i < length; ++i) {
        REQUIRE(sameBits(rows[i][1], expected->returns[i]));
        REQUIRE(sameBits(rows[i][2], expected->volatilities[i]));
    }
}

TEST(simulate_file_reads_back_bit_identical) {
    const auto model_path = tempPath("ag_test_precision_simmodel.json");
    const auto out_path = tempPath("ag_test_precision_simulate.csv");
    REQUIRE(ag::io::JsonWriter::saveModel(model_path, awkwardModel()).has_value());

    const int paths = 3;
    const int length = 50;
    const unsigned int seed = 99;
    REQUIRE(ag::cli::handleSimulateFromModel(model_path.string(), paths, length, seed,
                                             out_path.string(), false) == 0);

    auto model = ag::io::JsonReader::loadModel(model_path);
    REQUIRE(model.has_value());
    ArimaGarchParameters params(model->getSpec());
    params.arima_params = model->getArimaParams();
    params.garch_params = model->getGarchParams();
    ag::simulation::ArimaGarchSimulator simulator(model->getSpec(), params);

    const auto rows = readNumericCsv(out_path);
    std::filesystem::remove(model_path);
    std::filesystem::remove(out_path);
    REQUIRE(rows.size() == static_cast<std::size_t>(paths * length));
    for (int path = 0; path < paths; ++path) {
        // The per-path seed `ag simulate` derives (SimulateFromModelHandler.cpp).
        const unsigned int path_seed = seed ^ (std::hash<int>{}(path) + 0x9e3779b9);
        const auto expected = simulator.simulate(length, path_seed);
        for (int i = 0; i < length; ++i) {
            const auto& row = rows[static_cast<std::size_t>(path * length + i)];
            REQUIRE(sameBits(row[2], expected.returns[i]));
            REQUIRE(sameBits(row[3], expected.volatilities[i]));
        }
    }
}

TEST(model_file_round_trips_every_double) {
    const auto path = tempPath("ag_test_precision_roundtrip.json");
    const auto original = awkwardModel();
    REQUIRE(ag::io::JsonWriter::saveModel(path, original).has_value());
    auto loaded = ag::io::JsonReader::loadModel(path);
    std::filesystem::remove(path);
    REQUIRE(loaded.has_value());

    REQUIRE(sameBits(loaded->getArimaParams().intercept, original.getArimaParams().intercept));
    REQUIRE(sameBits(loaded->getArimaParams().ar_coef, original.getArimaParams().ar_coef));
    REQUIRE(sameBits(loaded->getArimaParams().ma_coef, original.getArimaParams().ma_coef));
    REQUIRE(sameBits(loaded->getGarchParams().omega, original.getGarchParams().omega));
    REQUIRE(sameBits(loaded->getGarchParams().alpha_coef, original.getGarchParams().alpha_coef));
    REQUIRE(sameBits(loaded->getGarchParams().beta_coef, original.getGarchParams().beta_coef));

    const auto& as = original.getArimaState();
    const auto& as2 = loaded->getArimaState();
    REQUIRE(sameBits(as2.getObservationHistory(), as.getObservationHistory()));
    REQUIRE(sameBits(as2.getResidualHistory(), as.getResidualHistory()));
    const auto& gs = original.getGarchState();
    const auto& gs2 = loaded->getGarchState();
    REQUIRE(sameBits(gs2.getVarianceHistory(), gs.getVarianceHistory()));
    REQUIRE(sameBits(gs2.getSquaredResidualHistory(), gs.getSquaredResidualHistory()));
    REQUIRE(sameBits(gs2.getInitialVariance(), gs.getInitialVariance()));
}

TEST(model_file_round_trips_extreme_doubles) {
    // nlohmann::json writes the shortest representation that round-trips;
    // check it on values at the edges of the double range.
    const std::vector<double> values = {
        5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.1 + 0.2, 1.0 / 3.0, -0.0};
    nlohmann::json j = values;
    const auto parsed = nlohmann::json::parse(j.dump()).get<std::vector<double>>();
    REQUIRE(sameBits(parsed, values));
}

TEST(csv_and_json_writers_share_one_success_type) {
    // Both writers report success with the same ag::io::Success (issue #183).
    static_assert(std::is_same_v<decltype(ag::io::CsvWriter::write(
                                     std::filesystem::path{}, ag::data::TimeSeries{}))::value_type,
                                 ag::io::Success>);
    static_assert(std::is_same_v<decltype(ag::io::JsonWriter::writeToFile(
                                     std::filesystem::path{}, nlohmann::json{}))::value_type,
                                 ag::io::Success>);

    const ag::data::TimeSeries ts{1.0 / 3.0, -2.0 / 7.0};
    const auto csvPath = tempPath("ag_test_shared_success.csv");
    const auto jsonPath = tempPath("ag_test_shared_success.json");
    const auto csvWritten = ag::io::CsvWriter::write(csvPath, ts);
    const auto jsonWritten = ag::io::JsonWriter::writeToFile(jsonPath, nlohmann::json{{"a", 1}});
    REQUIRE(csvWritten.has_value());
    REQUIRE(jsonWritten.has_value());
    std::filesystem::remove(csvPath);
    std::filesystem::remove(jsonPath);
}

// A Student-t model saved and reloaded is simulated with Student-t
// innovations, not silently as Normal (issue #169).
TEST(simulate_from_saved_student_t_model_uses_student_t) {
    const auto model_path = tempPath("ag_test_student_t_simmodel.json");
    const auto out_path = tempPath("ag_test_student_t_simulate.csv");
    auto saved = awkwardModel();
    saved.setInnovation(ag::estimation::InnovationSpec::studentT(5.0));
    REQUIRE(ag::io::JsonWriter::saveModel(model_path, saved).has_value());

    auto model = ag::io::JsonReader::loadModel(model_path);
    REQUIRE(model.has_value());
    REQUIRE(model->getInnovation().isStudentT());
    REQUIRE(model->getInnovation().df == 5.0);

    const int length = 40;
    const unsigned int seed = 7;
    REQUIRE(ag::cli::handleSimulateFromModel(model_path.string(), 1, length, seed,
                                             out_path.string(), false) == 0);
    const auto rows = readNumericCsv(out_path);
    std::filesystem::remove(model_path);
    std::filesystem::remove(out_path);

    ArimaGarchParameters params(model->getSpec());
    params.arima_params = model->getArimaParams();
    params.garch_params = model->getGarchParams();
    ag::simulation::ArimaGarchSimulator simulator(model->getSpec(), params);
    const unsigned int path_seed = seed ^ (std::hash<int>{}(0) + 0x9e3779b9);
    const auto student_t = simulator.simulate(
        length, path_seed, ag::simulation::InnovationDistribution::StudentT, 5.0);
    const auto normal = simulator.simulate(length, path_seed);

    REQUIRE(rows.size() == static_cast<std::size_t>(length));
    bool differs_from_normal = false;
    for (int i = 0; i < length; ++i) {
        REQUIRE(sameBits(rows[i][2], student_t.returns[i]));
        differs_from_normal = differs_from_normal || !sameBits(rows[i][2], normal.returns[i]);
    }
    REQUIRE(differs_from_normal);
}

int main() {
    report_test_results("Output precision");
    return get_test_result();
}
