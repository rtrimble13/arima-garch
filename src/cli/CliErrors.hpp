#pragma once

// Exit codes and error reporting for the `ag` CLI.
//
// Every subcommand handler returns one of the exit codes below, and main()
// makes it the process's exit status. Errors are written to stderr; stdout
// carries only the report a command was asked for. The codes are part of the
// CLI's interface and are documented in docs/cli.md: do not renumber them.

#include "ag/api/Engine.hpp"

#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/core.h>

namespace ag::cli {

/// Stable process exit codes (docs/cli.md, "Exit codes").
enum ExitCode : int {
    kExitOk = 0,          ///< The command did what it was asked
    kExitError = 1,       ///< Unexpected error
    kExitUsage = 2,       ///< Bad or missing arguments
    kExitInput = 3,       ///< An input (data file, model file) is unreadable or invalid
    kExitEstimation = 4,  ///< Estimation failed (did not converge, optimizer error)
    kExitOutput = 5       ///< An output file could not be opened, written or closed
};

/**
 * @brief An error a handler raises to stop with a specific exit code.
 */
class CliError : public std::runtime_error {
public:
    CliError(int code, const std::string& message) : std::runtime_error(message), code_(code) {}
    [[nodiscard]] int code() const noexcept { return code_; }

private:
    int code_;
};

struct UsageError : CliError {
    explicit UsageError(const std::string& message) : CliError(kExitUsage, message) {}
};

struct InputError : CliError {
    explicit InputError(const std::string& message) : CliError(kExitInput, message) {}
};

struct EstimationError : CliError {
    explicit EstimationError(const std::string& message) : CliError(kExitEstimation, message) {}
};

struct OutputError : CliError {
    explicit OutputError(const std::string& message) : CliError(kExitOutput, message) {}
};

/**
 * @brief Write a message to stderr, after flushing stdout so a terminal shows
 *        the two streams in the order they were written.
 */
inline void printError(const std::string& message) {
    std::fflush(stdout);
    fmt::print(stderr, "Error: {}\n", message);
    std::fflush(stderr);
}

/**
 * @brief Write a warning to stderr (never to stdout).
 */
inline void printWarning(const std::string& message) {
    std::fflush(stdout);
    fmt::print(stderr, "Warning: {}\n", message);
    std::fflush(stderr);
}

/**
 * @brief Map an Engine error to the CLI error with the matching exit code.
 */
inline CliError engineFailure(const ag::api::EngineError& error) {
    switch (error.kind) {
    case ag::api::EngineErrorKind::InvalidArgument:
        return UsageError(error.message);
    case ag::api::EngineErrorKind::InvalidInput:
        return InputError(error.message);
    case ag::api::EngineErrorKind::EstimationFailed:
        return EstimationError(error.message);
    case ag::api::EngineErrorKind::Internal:
        break;
    }
    return CliError(kExitError, error.message);
}

/**
 * @brief Run a handler body, mapping what it throws to an exit code with the
 *        message on stderr. Shared by every CLI handler so error reporting
 *        stays uniform.
 */
template <typename Func>
int executeWithErrorHandling(Func&& func) {
    try {
        return func();
    } catch (const CliError& e) {
        printError(e.what());
        return e.code();
    } catch (const std::exception& e) {
        printError(e.what());
        return kExitError;
    } catch (...) {
        printError("unknown exception");
        return kExitError;
    }
}

/**
 * @brief Write a text file through @p write, failing with exit code 5 if the
 *        file cannot be opened, written or closed cleanly.
 */
template <typename WriteFn>
void writeTextFile(const std::string& path, WriteFn&& write) {
    std::ofstream file(path);
    if (!file.is_open()) {
        throw OutputError("Failed to open output file " + path);
    }
    std::forward<WriteFn>(write)(file);
    file.close();
    if (file.fail()) {
        throw OutputError("Failed to write output file " + path);
    }
}

}  // namespace ag::cli
