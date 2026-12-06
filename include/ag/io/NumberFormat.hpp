#pragma once

#include <string>

#include <fmt/format.h>

namespace ag::io {

/**
 * @brief Format a double so that it reads back as exactly the same double.
 *
 * Produces the shortest decimal string that round-trips (fmt's default
 * formatting, e.g. "0.1", "1e-05", "0.30000000000000004"), independent of the
 * locale. Every number `ag` writes to a file goes through this function, so a
 * comparison of `ag`'s output at 1e-10 relative is a comparison of the
 * computation, not of the printing. Formatted tables are for the terminal only.
 */
[[nodiscard]] inline std::string formatRoundTrip(double value) {
    return fmt::format("{}", value);
}

}  // namespace ag::io
