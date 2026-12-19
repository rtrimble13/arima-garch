/**
 * @file cli/main.cpp
 * @brief Command-line interface for ARIMA-GARCH modeling.
 *
 * Argument parsing and subcommand dispatch. The actual command
 * implementations live under src/cli/handlers/.
 */

#include "ag/Version.hpp"
#include "ag/estimation/Optimizer.hpp"

#include <cmath>
#include <limits>
#include <string>

#include "Handlers.hpp"
#include <CLI/CLI.hpp>

namespace {

// A count (horizon, length, paths) must be at least 1.
const CLI::Range kPositiveCount(1, std::numeric_limits<int>::max());

// A fit's seed. 0 would seed the optimizer's restart generator from
// std::random_device, so it is refused: fits are deterministic. A value that
// is not a number is left to CLI11's conversion, which reports it.
const CLI::Validator kFitSeed(
    [](std::string& value) -> std::string {
        if (value.find_first_not_of('0') == std::string::npos && !value.empty()) {
            return "a seed of 0 is refused: it would make the fit nondeterministic; "
                   "give a positive seed";
        }
        return {};
    },
    "SEED>0", "FitSeed");

// Student-t degrees of freedom: the unit-variance Student-t needs df > 2, so
// a smaller value is refused here, as the engine would refuse it.
const CLI::Validator kStudentTDf(
    [](std::string& value) -> std::string {
        try {
            std::size_t used = 0;
            const double df = std::stod(value, &used);
            if (used == value.size() && std::isfinite(df) && df > 2.0) {
                return {};
            }
        } catch (const std::exception&) {}
        return "Student-t degrees of freedom must be a number greater than 2, got " + value;
    },
    "DF>2", "StudentTDf");

const std::string kStudentTHelp =
    "Use Student-t innovations with these degrees of freedom (> 2). Without this flag, "
    "innovations are Normal.";

const std::string kTimestampHelp =
    "Record the time the model file was written (metadata.timestamp). Off by default, so the "
    "same fit always gives the same file.";

const std::string kSeedHelp = "Seed of the optimizer's random restarts, a positive integer "
                              "(default: 42). Recorded in the model file.";

void addColumnOption(CLI::App* command, std::string& column) {
    const CLI::Validator nonempty(
        [](std::string& value) -> std::string {
            return value.empty() ? "give a column name or a 1-based index" : "";
        },
        "NAME|INDEX", "Column");
    command
        ->add_option(
            "--column", column,
            "Value column by header name or 1-based index (use name: or index: to disambiguate)")
        ->type_name("NAME|INDEX")
        ->check(nonempty);
}

}  // namespace

int main(int argc, char* argv[]) {
    CLI::App app{"ARIMA-GARCH Time Series Modeling CLI", "ag"};
    app.require_subcommand(0, 1);
    app.set_version_flag("--version,-v", ag::kVersion);

    // Each subcommand's callback stores its handler's exit code here. CLI11's
    // callbacks return void, so a handler's return value would otherwise be
    // lost and every failure would exit 0.
    int exit_code = ag::cli::kExitOk;

    // ----- fit -----
    auto* fit = app.add_subcommand("fit", "Fit ARIMA-GARCH model to time series data");
    std::string fit_data_file;
    std::string fit_column;
    std::string fit_arima_order;
    std::string fit_garch_order;
    std::string fit_output_file;
    bool fit_no_header = false;
    double fit_student_t_df = 0.0;
    unsigned int fit_seed = ag::estimation::kDefaultFitSeed;
    bool fit_timestamp = false;
    bool fit_no_diagnostics = false;

    fit->add_option("-d,--data", fit_data_file, "Input data file (CSV format)")->required();
    fit->add_option("-a,--arima", fit_arima_order, "ARIMA order as p,d,q (e.g., 1,1,1)");
    fit->add_option("-g,--garch", fit_garch_order, "GARCH order as p,q (e.g., 1,1)");
    fit->add_option("-o,--output,--out", fit_output_file, "Output model file (JSON format)");
    addColumnOption(fit, fit_column);
    fit->add_flag("--no-header", fit_no_header,
                  "CSV file has no header row (default: expect header)");
    fit->add_option("--t-dist", fit_student_t_df, kStudentTHelp)->check(kStudentTDf);
    fit->add_option("--seed", fit_seed, kSeedHelp)->check(kFitSeed);
    fit->add_flag("--timestamp", fit_timestamp, kTimestampHelp);
    fit->add_flag("--no-diagnostics", fit_no_diagnostics,
                  "Skip the residual diagnostics and the distribution comparison (the fitted "
                  "parameters are the same; saves the bootstrap's cost under Student-t)");
    fit->callback([&]() {
        const bool use_student_t = fit->count("--t-dist") > 0;
        const double df = use_student_t ? fit_student_t_df : 2.0;
        exit_code = ag::cli::handleFit(fit_data_file, fit_arima_order, fit_garch_order,
                                       fit_output_file, fit_no_header, use_student_t, df, fit_seed,
                                       fit_timestamp, fit_column, fit_no_diagnostics);
    });

    // ----- select -----
    auto* select = app.add_subcommand("select", "Automatic model selection from candidate grid");
    std::string select_data_file;
    std::string select_column;
    int select_max_p = 2;
    int select_max_d = 1;
    int select_max_q = 2;
    int select_max_garch_p = 1;
    int select_max_garch_q = 1;
    std::string select_criterion = "BIC";
    std::string select_output_file;
    int select_top_k = 0;
    bool select_no_header = false;
    unsigned int select_seed = ag::estimation::kDefaultFitSeed;
    bool select_timestamp = false;

    select->add_option("-d,--data", select_data_file, "Input data file (CSV format)")->required();
    select->add_option("--max-p", select_max_p, "Maximum ARIMA AR order (default: 2)");
    select->add_option("--max-d", select_max_d, "Maximum ARIMA differencing order (default: 1)");
    select->add_option("--max-q", select_max_q, "Maximum ARIMA MA order (default: 2)");
    select->add_option("--max-garch-p", select_max_garch_p, "Maximum GARCH p order (default: 1)");
    select->add_option("--max-garch-q", select_max_garch_q, "Maximum GARCH q order (default: 1)");
    select->add_option("-c,--criterion", select_criterion,
                       "Selection criterion: BIC, AIC, AICc, or CV (default: BIC)");
    select->add_option("-o,--output,--out", select_output_file, "Output model file (JSON format)");
    select->add_option("--top-k", select_top_k,
                       "Display top K models in ranking table (default: 0, disabled)");
    addColumnOption(select, select_column);
    select->add_flag("--no-header", select_no_header,
                     "CSV file has no header row (default: expect header)");
    select->add_option("--seed", select_seed, kSeedHelp)->check(kFitSeed);
    select->add_flag("--timestamp", select_timestamp, kTimestampHelp);
    select->callback([&]() {
        exit_code = ag::cli::handleSelect(
            select_data_file, select_max_p, select_max_d, select_max_q, select_max_garch_p,
            select_max_garch_q, select_criterion, select_output_file, select_top_k,
            select_no_header, select_seed, select_timestamp, select_column);
    });

    // ----- forecast -----
    auto* forecast = app.add_subcommand("forecast", "Generate forecasts from fitted model");
    std::string forecast_model_file;
    int forecast_horizon = 10;
    std::string forecast_output_file;

    forecast->add_option("-m,--model", forecast_model_file, "Input model file (JSON format)")
        ->required();
    forecast
        ->add_option("-n,--horizon", forecast_horizon,
                     "Forecast horizon (number of steps ahead, default: 10)")
        ->check(kPositiveCount);
    forecast->add_option("-o,--output,--out", forecast_output_file,
                         "Output forecast file (CSV format)");
    forecast->callback([&]() {
        exit_code =
            ag::cli::handleForecast(forecast_model_file, forecast_horizon, forecast_output_file);
    });

    // ----- sim (synthetic from spec) -----
    auto* simulate = app.add_subcommand("sim", "Simulate synthetic time series data");
    std::string sim_arima_order;
    std::string sim_garch_order;
    int sim_length = 1000;
    unsigned int sim_seed = 42;
    std::string sim_output_file;
    double sim_student_t_df = 0.0;

    simulate->add_option("-a,--arima", sim_arima_order, "ARIMA order as p,d,q (e.g., 1,1,1)")
        ->required();
    simulate->add_option("-g,--garch", sim_garch_order, "GARCH order as p,q (e.g., 1,1)")
        ->required();
    simulate
        ->add_option("-n,--length", sim_length,
                     "Number of observations to simulate (default: 1000)")
        ->check(kPositiveCount);
    simulate->add_option("-s,--seed", sim_seed, "Random seed (default: 42)");
    simulate->add_option("-o,--output,--out", sim_output_file, "Output data file (CSV format)")
        ->required();
    simulate->add_option("--t-dist", sim_student_t_df, kStudentTHelp)->check(kStudentTDf);
    simulate->callback([&]() {
        const bool use_student_t = simulate->count("--t-dist") > 0;
        const double df = use_student_t ? sim_student_t_df : 2.0;
        exit_code = ag::cli::handleSimulate(sim_arima_order, sim_garch_order, sim_length, sim_seed,
                                            sim_output_file, use_student_t, df);
    });

    // ----- simulate (multi-path from saved model) -----
    auto* simulate_model =
        app.add_subcommand("simulate", "Simulate multiple paths from a saved model");
    std::string simmodel_model_file;
    int simmodel_num_paths = 1;
    int simmodel_length = 1000;
    unsigned int simmodel_seed = 42;
    std::string simmodel_output_file;
    bool simmodel_compute_stats = false;

    simulate_model->add_option("-m,--model", simmodel_model_file, "Input model file (JSON format)")
        ->required();
    simulate_model
        ->add_option("-p,--paths", simmodel_num_paths, "Number of simulation paths (default: 1)")
        ->check(kPositiveCount);
    simulate_model
        ->add_option("-n,--length", simmodel_length,
                     "Number of observations per path (default: 1000)")
        ->check(kPositiveCount);
    simulate_model->add_option("-s,--seed", simmodel_seed, "Random seed (default: 42)");
    simulate_model
        ->add_option("-o,--output,--out", simmodel_output_file,
                     "Output CSV file (e.g., sim_returns.csv)")
        ->required();
    simulate_model->add_flag("--stats", simmodel_compute_stats,
                             "Compute and display summary statistics");
    simulate_model->callback([&]() {
        exit_code = ag::cli::handleSimulateFromModel(simmodel_model_file, simmodel_num_paths,
                                                     simmodel_length, simmodel_seed,
                                                     simmodel_output_file, simmodel_compute_stats);
    });

    // ----- filter (fixed parameters) -----
    auto* filter =
        app.add_subcommand("filter", "Apply new observations to a saved model at fixed parameters");
    ag::cli::FilterRequest filter_request;
    double filter_initial_variance = 0.0;
    double filter_initial_sq_residual = 0.0;

    filter->add_option("-m,--model", filter_request.model_file, "Input model file (JSON format)")
        ->required();
    filter->add_option("-d,--data", filter_request.data_file, "Observations to apply (CSV format)")
        ->required();
    filter->add_option("-o,--output,--out", filter_request.output_model_file,
                       "Write the updated model (state after the last observation) to this file");
    filter->add_option("--out-series", filter_request.series_file,
                       "Write one row per observation: residual, conditional variance, "
                       "standardized residual, log-likelihood term (CSV)");
    filter->add_option("--out-summary", filter_request.summary_file,
                       "Write the log-likelihood and observation counts (JSON)");
    auto* filter_normal =
        filter->add_flag("--normal", filter_request.use_normal,
                         "Evaluate the log-likelihood under Normal innovations instead of "
                         "the model's own distribution");
    auto* filter_t =
        filter
            ->add_option("--t-dist", filter_request.student_t_df,
                         "Evaluate the log-likelihood under Student-t innovations with these "
                         "degrees of freedom (> 2) instead of the model's own distribution")
            ->check(kStudentTDf);
    filter_normal->excludes(filter_t);
    filter
        ->add_option("--initial-variance", filter_initial_variance,
                     "Start the recursion from this pre-sample conditional variance instead of "
                     "the model's saved state")
        ->check(CLI::PositiveNumber);
    filter
        ->add_option("--initial-sq-residual", filter_initial_sq_residual,
                     "Start the recursion from this pre-sample squared residual instead of the "
                     "model's saved state")
        ->check(CLI::NonNegativeNumber);
    addColumnOption(filter, filter_request.column);
    filter->add_flag("--no-header", filter_request.no_header,
                     "CSV file has no header row (default: expect header)");
    filter->add_flag("--timestamp", filter_request.timestamp, kTimestampHelp);
    filter->callback([&]() {
        filter_request.use_student_t = filter->count("--t-dist") > 0;
        if (filter->count("--initial-variance") > 0) {
            filter_request.initial_variance = filter_initial_variance;
        }
        if (filter->count("--initial-sq-residual") > 0) {
            filter_request.initial_squared_residual = filter_initial_sq_residual;
        }
        exit_code = ag::cli::handleFilter(filter_request);
    });

    // ----- diagnostics -----
    auto* diagnostics = app.add_subcommand("diagnostics", "Run diagnostic tests on fitted model");
    std::string diag_model_file;
    std::string diag_data_file;
    std::string diag_column;
    std::string diag_output_file;
    bool diag_no_header = false;

    diagnostics->add_option("-m,--model", diag_model_file, "Input model file (JSON format)")
        ->required();
    diagnostics->add_option("-d,--data", diag_data_file, "Input data file (CSV format)")
        ->required();
    diagnostics->add_option("-o,--output,--out", diag_output_file,
                            "Output diagnostics file (JSON format)");
    addColumnOption(diagnostics, diag_column);
    diagnostics->add_flag("--no-header", diag_no_header,
                          "CSV file has no header row (default: expect header)");
    diagnostics->callback([&]() {
        exit_code = ag::cli::handleDiagnostics(diag_model_file, diag_data_file, diag_output_file,
                                               diag_no_header, diag_column);
    });

    try {
        app.parse(argc, argv);
    } catch (const CLI::ParseError& e) {
        // --help and --version arrive here too, with CLI11's exit code 0;
        // app.exit prints them to stdout and real parse errors to stderr.
        const int cli11_code = app.exit(e);
        return cli11_code == 0 ? ag::cli::kExitOk : ag::cli::kExitUsage;
    }
    return exit_code;
}
