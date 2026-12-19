#include "ag/api/Engine.hpp"
#include "ag/forecasting/Forecaster.hpp"
#include "ag/io/Json.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"
#include "ag/simulation/ArimaGarchSimulator.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "test_framework.hpp"

using ag::io::JsonReader;
using ag::io::JsonWriter;
using ag::models::ArimaGarchSpec;
using ag::models::ArimaSpec;
using ag::models::GarchSpec;
using ag::models::arima::ArimaParameters;
using ag::models::composite::ArimaGarchModel;
using ag::models::composite::ArimaGarchParameters;
using ag::models::garch::GarchParameters;

// Helper function to check if two doubles are approximately equal
bool approx_equal(double a, double b, double tolerance = 1e-9) {
    return std::abs(a - b) <= tolerance;
}

// Test serialization and deserialization of ArimaSpec
TEST(json_arima_spec_roundtrip) {
    ArimaSpec spec(2, 1, 3);

    // Serialize
    auto json = JsonWriter::toJson(spec);

    // Deserialize
    auto result = JsonReader::arimaSpecFromJson(json);
    REQUIRE(result.has_value());

    const auto& loaded_spec = *result;
    REQUIRE(loaded_spec.p == spec.p);
    REQUIRE(loaded_spec.d == spec.d);
    REQUIRE(loaded_spec.q == spec.q);
}

// Test serialization and deserialization of GarchSpec
TEST(json_garch_spec_roundtrip) {
    GarchSpec spec(1, 1);

    // Serialize
    auto json = JsonWriter::toJson(spec);

    // Deserialize
    auto result = JsonReader::garchSpecFromJson(json);
    REQUIRE(result.has_value());

    const auto& loaded_spec = *result;
    REQUIRE(loaded_spec.p == spec.p);
    REQUIRE(loaded_spec.q == spec.q);
}

// Test serialization and deserialization of ArimaGarchSpec
TEST(json_arima_garch_spec_roundtrip) {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);

    // Serialize
    auto json = JsonWriter::toJson(spec);

    // Deserialize
    auto result = JsonReader::arimaGarchSpecFromJson(json);
    REQUIRE(result.has_value());

    const auto& loaded_spec = *result;
    REQUIRE(loaded_spec.arimaSpec.p == spec.arimaSpec.p);
    REQUIRE(loaded_spec.arimaSpec.d == spec.arimaSpec.d);
    REQUIRE(loaded_spec.arimaSpec.q == spec.arimaSpec.q);
    REQUIRE(loaded_spec.garchSpec.p == spec.garchSpec.p);
    REQUIRE(loaded_spec.garchSpec.q == spec.garchSpec.q);
}

// Test serialization and deserialization of ArimaParameters
TEST(json_arima_parameters_roundtrip) {
    ArimaSpec spec(2, 0, 1);
    ArimaParameters params(spec.p, spec.q);
    params.intercept = 0.5;
    params.ar_coef = {0.6, 0.3};
    params.ma_coef = {0.4};

    // Serialize
    auto json = JsonWriter::toJson(params);

    // Deserialize
    auto result = JsonReader::arimaParametersFromJson(json, spec);
    REQUIRE(result.has_value());

    const auto& loaded_params = *result;
    REQUIRE(approx_equal(loaded_params.intercept, params.intercept));
    REQUIRE(loaded_params.ar_coef.size() == params.ar_coef.size());
    REQUIRE(loaded_params.ma_coef.size() == params.ma_coef.size());
    for (size_t i = 0; i < params.ar_coef.size(); ++i) {
        REQUIRE(approx_equal(loaded_params.ar_coef[i], params.ar_coef[i]));
    }
    for (size_t i = 0; i < params.ma_coef.size(); ++i) {
        REQUIRE(approx_equal(loaded_params.ma_coef[i], params.ma_coef[i]));
    }
}

// Test serialization and deserialization of GarchParameters
TEST(json_garch_parameters_roundtrip) {
    GarchSpec spec(1, 1);
    GarchParameters params(spec.p, spec.q);
    params.omega = 0.01;
    params.alpha_coef = {0.1};
    params.beta_coef = {0.85};

    // Serialize
    auto json = JsonWriter::toJson(params);

    // Deserialize
    auto result = JsonReader::garchParametersFromJson(json, spec);
    REQUIRE(result.has_value());

    const auto& loaded_params = *result;
    REQUIRE(approx_equal(loaded_params.omega, params.omega));
    REQUIRE(loaded_params.alpha_coef.size() == params.alpha_coef.size());
    REQUIRE(loaded_params.beta_coef.size() == params.beta_coef.size());
    for (size_t i = 0; i < params.alpha_coef.size(); ++i) {
        REQUIRE(approx_equal(loaded_params.alpha_coef[i], params.alpha_coef[i]));
    }
    for (size_t i = 0; i < params.beta_coef.size(); ++i) {
        REQUIRE(approx_equal(loaded_params.beta_coef[i], params.beta_coef[i]));
    }
}

// Test serialization and deserialization of ArimaGarchParameters
TEST(json_arima_garch_parameters_roundtrip) {
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.05;
    params.arima_params.ar_coef[0] = 0.6;
    params.arima_params.ma_coef[0] = 0.3;
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;

    // Serialize
    auto json = JsonWriter::toJson(params);

    // Deserialize
    auto result = JsonReader::arimaGarchParametersFromJson(json, spec);
    REQUIRE(result.has_value());

    const auto& loaded_params = *result;
    REQUIRE(approx_equal(loaded_params.arima_params.intercept, params.arima_params.intercept));
    REQUIRE(approx_equal(loaded_params.arima_params.ar_coef[0], params.arima_params.ar_coef[0]));
    REQUIRE(approx_equal(loaded_params.arima_params.ma_coef[0], params.arima_params.ma_coef[0]));
    REQUIRE(approx_equal(loaded_params.garch_params.omega, params.garch_params.omega));
    REQUIRE(
        approx_equal(loaded_params.garch_params.alpha_coef[0], params.garch_params.alpha_coef[0]));
    REQUIRE(
        approx_equal(loaded_params.garch_params.beta_coef[0], params.garch_params.beta_coef[0]));
}

// Test file writing and reading
TEST(json_file_write_read_roundtrip) {
    auto test_file = std::filesystem::temp_directory_path() / "test_model.json";

    // Create a simple JSON object
    nlohmann::json test_json = {{"key", "value"}, {"number", 42}, {"array", {1, 2, 3}}};

    // Write to file
    auto write_result = JsonWriter::writeToFile(test_file, test_json);
    REQUIRE(write_result.has_value());

    // Read from file
    auto read_result = JsonReader::readFromFile(test_file);
    REQUIRE(read_result.has_value());

    const auto& loaded_json = *read_result;
    REQUIRE(loaded_json["key"] == "value");
    REQUIRE(loaded_json["number"] == 42);
    REQUIRE(loaded_json["array"].size() == 3);

    // Cleanup
    std::filesystem::remove(test_file);
}

// Test model save and load with parameters preserved
TEST(json_model_save_load_parameters) {
    std::filesystem::path model_file = "/tmp/test_arima_garch_model.json";

    // Create a model with specific parameters
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.05;
    params.arima_params.ar_coef[0] = 0.6;
    params.arima_params.ma_coef[0] = 0.3;
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;

    ArimaGarchModel model(spec, params);

    // Save model
    auto save_result = JsonWriter::saveModel(model_file, model);
    REQUIRE(save_result.has_value());

    // Load model
    auto load_result = JsonReader::loadModel(model_file);
    REQUIRE(load_result.has_value());

    const auto& loaded_model = *load_result;

    // Verify spec
    REQUIRE(loaded_model.getSpec().arimaSpec.p == spec.arimaSpec.p);
    REQUIRE(loaded_model.getSpec().arimaSpec.d == spec.arimaSpec.d);
    REQUIRE(loaded_model.getSpec().arimaSpec.q == spec.arimaSpec.q);
    REQUIRE(loaded_model.getSpec().garchSpec.p == spec.garchSpec.p);
    REQUIRE(loaded_model.getSpec().garchSpec.q == spec.garchSpec.q);

    // Verify ARIMA parameters
    REQUIRE(approx_equal(loaded_model.getArimaParams().intercept, params.arima_params.intercept));
    REQUIRE(approx_equal(loaded_model.getArimaParams().ar_coef[0], params.arima_params.ar_coef[0]));
    REQUIRE(approx_equal(loaded_model.getArimaParams().ma_coef[0], params.arima_params.ma_coef[0]));

    // Verify GARCH parameters
    REQUIRE(approx_equal(loaded_model.getGarchParams().omega, params.garch_params.omega));
    REQUIRE(approx_equal(loaded_model.getGarchParams().alpha_coef[0],
                         params.garch_params.alpha_coef[0]));
    REQUIRE(
        approx_equal(loaded_model.getGarchParams().beta_coef[0], params.garch_params.beta_coef[0]));

    // Cleanup
    std::filesystem::remove(model_file);
}

// Test that a saved model resumes from its terminal state: feeding the same
// *new* observations to the in-process model and to the reloaded model yields
// identical outputs. (Previously loadModel discarded state, so a reloaded
// model restarted from zero history; this test now pins state continuity.)
TEST(json_model_identical_forecasts) {
    auto model_file = std::filesystem::temp_directory_path() / "test_model_forecast.json";

    // Create a model
    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.05;
    params.arima_params.ar_coef[0] = 0.6;
    params.arima_params.ma_coef[0] = 0.3;
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;

    ArimaGarchModel original_model(spec, params);

    // Warm up the model with some history before saving.
    std::vector<double> warmup_data = {1.0, 1.5, 1.2, 1.8, 1.3};
    for (double y : warmup_data) {
        original_model.update(y);
    }

    // Save model after processing
    auto save_result = JsonWriter::saveModel(model_file, original_model);
    REQUIRE(save_result.has_value());

    // Load model
    auto load_result = JsonReader::loadModel(model_file);
    REQUIRE(load_result.has_value());

    auto loaded_model = *load_result;

    // Continue both models with the same *new* observations. Because the
    // loaded model resumed from the saved terminal state, the per-step outputs
    // must match exactly.
    std::vector<double> continuation_data = {1.1, 0.7, 1.6, 1.0};
    for (double y : continuation_data) {
        auto original_output = original_model.update(y);
        auto loaded_output = loaded_model.update(y);
        REQUIRE(approx_equal(loaded_output.mu_t, original_output.mu_t));
        REQUIRE(approx_equal(loaded_output.h_t, original_output.h_t));
    }

    // Cleanup
    std::filesystem::remove(model_file);
}

// Saving a model after processing data and loading it must restore the exact
// terminal state (histories), so a load -> forecast matches an in-process
// forecast without re-feeding the data. Regression test for loadModel
// previously discarding state.
TEST(json_model_state_roundtrip_and_forecast) {
    auto model_file = std::filesystem::temp_directory_path() / "test_model_state_roundtrip.json";

    ArimaGarchSpec spec(1, 0, 1, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.05;
    params.arima_params.ar_coef[0] = 0.6;
    params.arima_params.ma_coef[0] = 0.3;
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;

    ArimaGarchModel original_model(spec, params);
    std::vector<double> data = {1.0, 1.5, 1.2, 1.8, 1.3, 0.9, 1.1, 1.4};
    for (double y : data) {
        original_model.update(y);
    }

    auto save_result = JsonWriter::saveModel(model_file, original_model);
    REQUIRE(save_result.has_value());

    auto load_result = JsonReader::loadModel(model_file);
    REQUIRE(load_result.has_value());
    const auto& loaded_model = *load_result;

    // Restored histories must equal the saved ones.
    const auto& orig_arima = original_model.getArimaState();
    const auto& load_arima = loaded_model.getArimaState();
    REQUIRE(load_arima.getObservationHistory().size() == orig_arima.getObservationHistory().size());
    for (size_t i = 0; i < orig_arima.getObservationHistory().size(); ++i) {
        REQUIRE(approx_equal(load_arima.getObservationHistory()[i],
                             orig_arima.getObservationHistory()[i]));
    }
    for (size_t i = 0; i < orig_arima.getResidualHistory().size(); ++i) {
        REQUIRE(
            approx_equal(load_arima.getResidualHistory()[i], orig_arima.getResidualHistory()[i]));
    }

    const auto& orig_garch = original_model.getGarchState();
    const auto& load_garch = loaded_model.getGarchState();
    REQUIRE(approx_equal(load_garch.getInitialVariance(), orig_garch.getInitialVariance()));
    for (size_t i = 0; i < orig_garch.getVarianceHistory().size(); ++i) {
        REQUIRE(
            approx_equal(load_garch.getVarianceHistory()[i], orig_garch.getVarianceHistory()[i]));
    }
    for (size_t i = 0; i < orig_garch.getSquaredResidualHistory().size(); ++i) {
        REQUIRE(approx_equal(load_garch.getSquaredResidualHistory()[i],
                             orig_garch.getSquaredResidualHistory()[i]));
    }

    // Forecasts from the loaded model must match the in-process model exactly.
    ag::forecasting::Forecaster original_forecaster(original_model);
    ag::forecasting::Forecaster loaded_forecaster(loaded_model);
    auto original_fc = original_forecaster.forecast(5);
    auto loaded_fc = loaded_forecaster.forecast(5);

    REQUIRE(loaded_fc.mean_forecasts.size() == original_fc.mean_forecasts.size());
    for (size_t h = 0; h < original_fc.mean_forecasts.size(); ++h) {
        REQUIRE(approx_equal(loaded_fc.mean_forecasts[h], original_fc.mean_forecasts[h]));
        REQUIRE(approx_equal(loaded_fc.variance_forecasts[h], original_fc.variance_forecasts[h]));
    }

    std::filesystem::remove(model_file);
}

// For an integrated (d > 0) model the differencing anchors must survive the
// JSON round-trip, so a reloaded model forecasts on the level scale identically
// to the in-process model rather than integrating from zero.
TEST(json_model_d1_state_roundtrip_and_forecast) {
    auto model_file = std::filesystem::temp_directory_path() / "test_model_d1_roundtrip.json";

    ArimaGarchSpec spec(1, 1, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.1;
    params.arima_params.ar_coef[0] = 0.4;
    params.garch_params.omega = 0.02;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;

    ArimaGarchModel original_model(spec, params);
    std::vector<double> levels = {10.0, 11.0, 13.0, 16.0, 20.0, 25.0, 31.0};
    for (double y : levels) {
        original_model.update(y);
    }

    auto save_result = JsonWriter::saveModel(model_file, original_model);
    REQUIRE(save_result.has_value());
    auto load_result = JsonReader::loadModel(model_file);
    REQUIRE(load_result.has_value());
    const auto& loaded_model = *load_result;

    ag::forecasting::Forecaster original_forecaster(original_model);
    ag::forecasting::Forecaster loaded_forecaster(loaded_model);
    auto original_fc = original_forecaster.forecast(4);
    auto loaded_fc = loaded_forecaster.forecast(4);

    for (size_t h = 0; h < original_fc.mean_forecasts.size(); ++h) {
        REQUIRE(approx_equal(loaded_fc.mean_forecasts[h], original_fc.mean_forecasts[h]));
    }
    // Sanity: forecasts are on the level scale (near the last level ~31), not
    // integrated from zero.
    REQUIRE(loaded_fc.mean_forecasts[0] > 25.0);

    std::filesystem::remove(model_file);
}

// Test error handling for invalid JSON
TEST(json_invalid_spec_handling) {
    nlohmann::json invalid_json = {{"p", -1}, {"d", 0}, {"q", 1}};

    auto result = JsonReader::arimaSpecFromJson(invalid_json);
    REQUIRE(!result.has_value());  // Should fail due to negative p
}

// Test error handling for missing fields
TEST(json_missing_field_handling) {
    nlohmann::json incomplete_json = {{"p", 1}};  // Missing d and q

    auto result = JsonReader::arimaSpecFromJson(incomplete_json);
    REQUIRE(!result.has_value());  // Should fail due to missing fields
}

// ============================================================================
// No wall-clock time in the model file by default (#165)
// ============================================================================

namespace {

ArimaGarchModel timestampTestModel() {
    ArimaGarchSpec spec(1, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = 0.01;
    params.arima_params.ar_coef[0] = 0.2;
    params.garch_params.omega = 0.02;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;
    ArimaGarchModel model(spec, params);
    for (double y : {0.3, -0.1, 0.25, -0.4, 0.05}) {
        model.update(y);
    }
    return model;
}

std::string readFileBytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

TEST(json_model_saved_twice_is_byte_identical) {
    const auto dir = std::filesystem::temp_directory_path();
    const auto first = dir / "ag_test_bytes_1.json";
    const auto second = dir / "ag_test_bytes_2.json";
    const auto model = timestampTestModel();

    REQUIRE(JsonWriter::saveModel(first, model).has_value());
    // Cross a one-second boundary, the resolution of the old timestamp.
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    REQUIRE(JsonWriter::saveModel(second, model).has_value());

    const auto a = readFileBytes(first);
    const auto b = readFileBytes(second);
    std::filesystem::remove(first);
    std::filesystem::remove(second);
    REQUIRE(!a.empty());
    REQUIRE(a == b);
}

TEST(json_model_has_no_timestamp_by_default) {
    const auto j = JsonWriter::toJson(timestampTestModel());
    REQUIRE(j.contains("metadata"));
    REQUIRE(!j.at("metadata").contains("timestamp"));
    REQUIRE(j.at("metadata").contains("version"));
    REQUIRE(!ag::io::ModelMetadata().timestamp.has_value());
}

TEST(json_model_timestamp_is_opt_in) {
    ag::io::ModelMetadata metadata;
    metadata.stampCurrentTime();
    REQUIRE(metadata.timestamp.has_value());
    const auto& ts = *metadata.timestamp;
    // YYYY-MM-DDTHH:MM:SSZ
    REQUIRE(ts.size() == 20);
    REQUIRE(ts[4] == '-' && ts[7] == '-' && ts[10] == 'T' && ts[13] == ':' && ts[16] == ':');
    REQUIRE(ts[19] == 'Z');
    const auto j = JsonWriter::toJson(timestampTestModel(), metadata);
    REQUIRE(j.at("metadata").at("timestamp").get<std::string>() == ts);
}

TEST(json_model_reader_accepts_files_with_and_without_timestamp) {
    const auto path = std::filesystem::temp_directory_path() / "ag_test_v130_timestamp.json";
    const auto model = timestampTestModel();

    // A file as v1.3.0 wrote it carries a timestamp.
    auto with_ts = JsonWriter::toJson(model);
    with_ts["metadata"]["timestamp"] = "2026-06-17T12:00:00Z";
    REQUIRE(JsonWriter::writeToFile(path, with_ts).has_value());
    auto loaded = JsonReader::loadModel(path);
    REQUIRE(loaded.has_value());
    auto meta_with = JsonReader::metadataFromJson(with_ts.at("metadata"));
    REQUIRE(meta_with.has_value());
    REQUIRE(meta_with->timestamp == std::optional<std::string>("2026-06-17T12:00:00Z"));

    const auto without_ts = JsonWriter::toJson(model);
    REQUIRE(JsonWriter::writeToFile(path, without_ts).has_value());
    auto loaded_without = JsonReader::loadModel(path);
    REQUIRE(loaded_without.has_value());
    auto meta_without = JsonReader::metadataFromJson(without_ts.at("metadata"));
    REQUIRE(meta_without.has_value());
    REQUIRE(!meta_without->timestamp.has_value());

    std::filesystem::remove(path);
}

// A non-finite parameter is never written to a model file: nlohmann would
// write it as null. Saving refuses it and leaves no file (issue #179).
TEST(save_model_refuses_non_finite_parameter) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.arima_params.intercept = std::numeric_limits<double>::quiet_NaN();
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;
    ArimaGarchModel model(spec, params);

    const auto path = std::filesystem::temp_directory_path() / "ag_test_non_finite_model.json";
    std::filesystem::remove(path);
    auto result = JsonWriter::saveModel(path, model);
    REQUIRE(!result.has_value());
    REQUIRE(result.error().message.find("parameters.arima.intercept") != std::string::npos);
    REQUIRE(!std::filesystem::exists(path));

    auto with_metadata = JsonWriter::saveModel(path, model, ag::io::ModelMetadata());
    REQUIRE(!with_metadata.has_value());
    REQUIRE(!std::filesystem::exists(path));
}

// The model file records the innovation distribution; a file without it
// (v1.3.0 or earlier) loads as Normal (issue #169).
TEST(model_file_records_innovation_distribution) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.garch_params.omega = 0.01;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.8;
    ArimaGarchModel model(spec, params);
    REQUIRE(!model.getInnovation().isStudentT());

    model.setInnovation(ag::estimation::InnovationSpec::studentT(7.5));
    const auto j = JsonWriter::toJson(model);
    REQUIRE(j.at("innovation").at("distribution") == "Student-t");
    REQUIRE(j.at("innovation").at("df").get<double>() == 7.5);

    const auto path = std::filesystem::temp_directory_path() / "ag_test_innovation_model.json";
    REQUIRE(JsonWriter::saveModel(path, model).has_value());
    auto loaded = JsonReader::loadModel(path);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->getInnovation().isStudentT());
    REQUIRE(loaded->getInnovation().df == 7.5);

    // Without the field: Normal.
    auto old = j;
    old.erase("innovation");
    REQUIRE(!JsonReader::recordsInnovation(old));
    REQUIRE(JsonWriter::writeToFile(path, old).has_value());
    auto loaded_old = JsonReader::loadModel(path);
    REQUIRE(loaded_old.has_value());
    REQUIRE(!loaded_old->getInnovation().isStudentT());
    std::filesystem::remove(path);

    // An unknown distribution or a df of 2 or less is refused.
    REQUIRE(!JsonReader::innovationFromJson(nlohmann::json{{"distribution", "Cauchy"}}));
    REQUIRE(!JsonReader::innovationFromJson(
        nlohmann::json{{"distribution", "Student-t"}, {"df", 2.0}}));
}

// A fit records the distribution it was estimated under.
TEST(fit_records_its_innovation_distribution) {
    ArimaGarchSpec spec(0, 0, 0, 1, 1);
    ArimaGarchParameters params(spec);
    params.garch_params.omega = 0.05;
    params.garch_params.alpha_coef[0] = 0.1;
    params.garch_params.beta_coef[0] = 0.85;
    const auto data = ag::simulation::ArimaGarchSimulator(spec, params).simulate(300, 3).returns;
    ag::api::Engine engine;
    auto t_fit = engine.fit(data, spec, false, true, 6.0);
    REQUIRE(t_fit.has_value());
    REQUIRE(t_fit->model->getInnovation().isStudentT());
    REQUIRE(t_fit->model->getInnovation().df == 6.0);
    auto n_fit = engine.fit(data, spec, false);
    REQUIRE(n_fit.has_value());
    REQUIRE(!n_fit->model->getInnovation().isStudentT());
}

int main() {
    report_test_results("JSON I/O");
    return get_test_result();
}
