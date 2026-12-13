#include "ag/api/Engine.hpp"
#include "ag/estimation/InnovationSpec.hpp"
#include "ag/io/Json.hpp"
#include "ag/io/NumberFormat.hpp"

#include <cstddef>
#include <fstream>
#include <optional>
#include <string>

#include "Handlers.hpp"
#include <fmt/core.h>
#include <nlohmann/json.hpp>

namespace ag::cli {

namespace {

// The seed recorded in the input model file, if any, so the updated model
// keeps the provenance of the fit that produced its parameters.
std::optional<unsigned int> seedOf(const std::string& modelFile) {
    auto json = ag::io::JsonReader::readFromFile(modelFile);
    if (!json || !json->contains("metadata")) {
        return std::nullopt;
    }
    auto metadata = ag::io::JsonReader::metadataFromJson(json->at("metadata"));
    if (!metadata) {
        return std::nullopt;
    }
    return metadata->seed;
}

}  // namespace

int handleFilter(const FilterRequest& request) {
    return executeWithErrorHandling([&]() {
        // A model file does not record its innovation distribution, so the
        // caller must state it; it is never assumed.
        if (!request.use_normal && !request.use_student_t) {
            throw UsageError("State the innovation distribution for the log-likelihood with "
                             "--normal or --t-dist DF: the model file does not record it");
        }

        fmt::print("Loading model from {}...\n", request.model_file);
        const auto model = readModelOrFail(request.model_file);
        const auto& spec = model.getSpec();

        fmt::print("Loading data from {}...\n", request.data_file);
        const auto data = readDataOrFail(request.data_file, !request.no_header, request.column);
        fmt::print("Loaded {} observations\n", data.size());

        ag::api::FilterOptions options;
        options.innovation =
            request.use_student_t
                ? ag::estimation::InnovationSpec{ag::estimation::InnovationDistribution::StudentT,
                                                 request.student_t_df}
                : ag::estimation::InnovationSpec::normal();
        options.initial_variance = request.initial_variance;
        options.initial_squared_residual = request.initial_squared_residual;

        const std::string dist_str = request.use_student_t
                                         ? fmt::format("Student-t(df={})", request.student_t_df)
                                         : std::string("Normal");
        fmt::print("Filtering through ARIMA({},{},{})-GARCH({},{}) at fixed parameters, {} "
                   "innovations...\n",
                   spec.arimaSpec.p, spec.arimaSpec.d, spec.arimaSpec.q, spec.garchSpec.p,
                   spec.garchSpec.q, dist_str);

        ag::api::Engine engine;
        auto filter_result = engine.filter(model, data, options);
        if (!filter_result) {
            throw engineFailure(filter_result.error());
        }
        const auto& result = filter_result.value();

        fmt::print("✅ Filter completed\n");
        fmt::print("Observations filtered: {}\n", result.observations.size());
        if (result.observations.size() < data.size()) {
            fmt::print("Observations consumed priming the differencing: {}\n",
                       data.size() - result.observations.size());
        }
        fmt::print("Log-likelihood: {}\n", ag::io::formatRoundTrip(result.log_likelihood));

        if (!request.series_file.empty()) {
            writeTextFile(request.series_file, [&](std::ofstream& file) {
                file << "observation,residual,variance,std_residual,loglik\n";
                for (std::size_t i = 0; i < result.observations.size(); ++i) {
                    file << (result.observations[i] + 1) << ","
                         << ag::io::formatRoundTrip(result.residuals[i]) << ","
                         << ag::io::formatRoundTrip(result.variances[i]) << ","
                         << ag::io::formatRoundTrip(result.standardized_residuals[i]) << ","
                         << ag::io::formatRoundTrip(result.log_likelihoods[i]) << "\n";
                }
            });
            fmt::print("Filtered series saved to {}\n", request.series_file);
        }

        if (!request.summary_file.empty()) {
            nlohmann::json summary;
            summary["observations"] = data.size();
            summary["observations_filtered"] = result.observations.size();
            summary["log_likelihood"] = result.log_likelihood;
            summary["distribution"] = request.use_student_t ? "Student-t" : "Normal";
            summary["df"] = request.use_student_t ? nlohmann::json(request.student_t_df)
                                                  : nlohmann::json(nullptr);
            writeTextFile(request.summary_file,
                          [&](std::ofstream& file) { file << summary.dump(2) << "\n"; });
            fmt::print("Summary saved to {}\n", request.summary_file);
        }

        if (!request.output_model_file.empty()) {
            ag::io::ModelMetadata metadata;
            metadata.seed = seedOf(request.model_file);
            if (request.timestamp) {
                metadata.stampCurrentTime();
            }
            saveModelOrFail(request.output_model_file, *result.model, metadata);
            fmt::print("Updated model saved to {}\n", request.output_model_file);
        }

        return kExitOk;
    });
}

}  // namespace ag::cli
