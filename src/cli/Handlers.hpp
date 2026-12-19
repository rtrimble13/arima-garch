#pragma once

// Subcommand handler declarations for the `ag` CLI. Each function returns
// a process exit code from CliErrors.hpp (0 = success).

#include "ag/cli/CliUtils.hpp"
#include "ag/io/Json.hpp"
#include "ag/models/ArimaGarchSpec.hpp"
#include "ag/models/composite/ArimaGarchModel.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "CliErrors.hpp"
#include <fmt/core.h>

namespace ag::cli {

/// Read the data file, or fail with an input or usage error.
inline std::vector<double> readDataOrFail(const std::string& dataFile, bool has_header,
                                          const std::string& column) {
    try {
        return loadData(dataFile, has_header, column);
    } catch (const std::invalid_argument& e) {
        throw UsageError(e.what());
    } catch (const std::exception& e) {
        throw InputError(e.what());
    }
}

/// Read a model file, or fail with exit code 3.
///
/// A file that records no innovation distribution (v1.3.0 or earlier, or
/// written by hand) loads as Normal. When @p announceDefaultInnovation is set,
/// the command says so on stderr (issue #169); a caller that states the
/// distribution itself (ag filter --normal / --t-dist) passes false.
inline ag::models::composite::ArimaGarchModel
readModelOrFail(const std::string& modelFile, bool announceDefaultInnovation = true) {
    auto result = ag::io::JsonReader::loadModel(modelFile);
    if (!result) {
        throw InputError("Failed to load model from " + modelFile + ": " + result.error().message);
    }
    if (announceDefaultInnovation) {
        const auto json = ag::io::JsonReader::readFromFile(modelFile);
        if (json && !ag::io::JsonReader::recordsInnovation(*json)) {
            fmt::print(stderr,
                       "Note: {} records no innovation distribution (written by v1.3.0 or "
                       "earlier, or by hand); its innovations are taken as Normal\n",
                       modelFile);
        }
    }
    return std::move(*result);
}

/// "Normal" or "Student-t(df=DF)", for messages.
inline std::string describeInnovation(const ag::estimation::InnovationSpec& innovation) {
    return innovation.isStudentT() ? fmt::format("Student-t(df={})", innovation.df)
                                   : std::string("Normal");
}

/// Parse an ARIMA order argument, or fail with exit code 2.
inline std::tuple<int, int, int> arimaOrderOrFail(const std::string& order) {
    try {
        return parseArimaOrder(order);
    } catch (const std::exception& e) {
        throw UsageError(e.what());
    }
}

/// Parse a GARCH order argument, or fail with exit code 2.
inline std::tuple<int, int> garchOrderOrFail(const std::string& order) {
    try {
        return parseGarchOrder(order);
    } catch (const std::exception& e) {
        throw UsageError(e.what());
    }
}

/// Build a model specification from orders given on the command line, or
/// fail with exit code 2 (for example, a negative order).
inline ag::models::ArimaGarchSpec specOrFail(int p, int d, int q, int P, int Q) {
    try {
        return ag::models::ArimaGarchSpec(p, d, q, P, Q);
    } catch (const std::exception& e) {
        throw UsageError(std::string("Invalid model specification: ") + e.what());
    }
}

/// Save a model file with the given metadata, or fail with exit code 5.
inline void saveModelOrFail(const std::string& outputFile,
                            const ag::models::composite::ArimaGarchModel& model,
                            const ag::io::ModelMetadata& metadata) {
    auto result = ag::io::JsonWriter::saveModel(outputFile, model, metadata);
    if (!result) {
        throw OutputError("Failed to save model to " + outputFile + ": " + result.error().message);
    }
}

int handleFit(const std::string& dataFile, const std::string& arimaOrder,
              const std::string& garchOrder, const std::string& outputFile, bool no_header,
              bool use_student_t, double student_t_df, unsigned int seed, bool timestamp,
              const std::string& column = {}, bool no_diagnostics = false);

int handleSelect(const std::string& dataFile, int maxP, int maxD, int maxQ, int maxGarchP,
                 int maxGarchQ, const std::string& criterion, const std::string& outputFile,
                 int topK, bool no_header, unsigned int seed, bool timestamp,
                 const std::string& column = {});

int handleForecast(const std::string& modelFile, int horizon, const std::string& outputFile);

int handleSimulate(const std::string& arimaOrder, const std::string& garchOrder, int length,
                   unsigned int seed, const std::string& outputFile, bool use_student_t,
                   double student_t_df);

int handleSimulateFromModel(const std::string& modelFile, int numPaths, int length,
                            unsigned int seed, const std::string& outputFile, bool computeStats);

/// Arguments of `ag filter`.
struct FilterRequest {
    std::string model_file;
    std::string data_file;
    std::string output_model_file;  ///< -o: the updated model ("" = not written)
    std::string series_file;        ///< --out-series ("" = not written)
    std::string summary_file;       ///< --out-summary ("" = not written)
    bool no_header = false;
    bool use_normal = false;
    bool use_student_t = false;
    double student_t_df = 0.0;
    std::optional<double> initial_variance;
    std::optional<double> initial_squared_residual;
    bool timestamp = false;
    std::string column;  ///< --column ("" = infer)
};

int handleFilter(const FilterRequest& request);

int handleDiagnostics(const std::string& modelFile, const std::string& dataFile,
                      const std::string& outputFile, bool no_header,
                      const std::string& column = {});

}  // namespace ag::cli
