#pragma once

namespace ag::io {

/**
 * @brief Empty type to represent successful operations that don't return a value.
 *
 * Shared by every writer in ag::io (CsvWriter, JsonWriter), so that a
 * translation unit can include all of their headers (issue #183).
 */
struct Success {};

}  // namespace ag::io
