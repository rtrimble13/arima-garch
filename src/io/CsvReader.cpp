#include "ag/io/CsvReader.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace ag::io {

namespace {

// Helper function to trim whitespace from both ends of a string
std::string trim(const std::string& str) {
    const auto start = str.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return "";
    }
    const auto end = str.find_last_not_of(" \t\r\n");
    return str.substr(start, end - start + 1);
}

// Helper function to split a line by delimiter with minimal RFC-4180 quoting.
// A double-quoted field may contain the delimiter literally, and an escaped
// quote ("") inside a quoted field denotes a single quote. Surrounding quotes
// are stripped; fields are then trimmed (so quoted whitespace padding around a
// numeric value is removed, matching the reader's numeric intent).
std::vector<std::string> split_line(const std::string& line, char delimiter) {
    std::vector<std::string> result;
    std::string field;
    bool in_quotes = false;

    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    field.push_back('"');  // escaped quote ("")
                    ++i;
                } else {
                    in_quotes = false;  // closing quote
                }
            } else {
                field.push_back(c);
            }
        } else if (c == '"') {
            in_quotes = true;
        } else if (c == delimiter) {
            result.push_back(trim(field));
            field.clear();
        } else {
            field.push_back(c);
        }
    }

    // Final field (also yields the trailing empty field when the line ends with
    // a delimiter).
    result.push_back(trim(field));

    return result;
}

// Helper function to check if a string represents an empty/null value
bool is_empty_or_null(const std::string& str) {
    if (str.empty()) {
        return true;
    }
    // Check for common null representations (case-insensitive)
    std::string lower = str;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    return lower == "na" || lower == "null" || lower == "nan" || lower == "none";
}

// Helper function to parse a string to double
// Returns empty optional for empty/null values, error for invalid numeric strings
expected<std::optional<double>, CsvReadError> parse_double_optional(const std::string& str) {
    // Check for empty/null values first
    if (is_empty_or_null(str)) {
        return std::optional<double>{};
    }

    try {
        std::size_t pos;
        double value = std::stod(str, &pos);

        // Check if entire string was consumed
        if (pos != str.length()) {
            return unexpected(
                CsvReadError{"Invalid number format: '" + str + "' (extra characters)"});
        }

        return std::optional<double>{value};
    } catch (const std::invalid_argument&) {
        return unexpected(CsvReadError{"Invalid number format: '" + str + "'"});
    } catch (const std::out_of_range&) {
        return unexpected(CsvReadError{"Number out of range: '" + str + "'"});
    }
}

// Helper function to generate column label for error messages
std::string get_column_label(std::size_t col_index, bool has_header,
                             const std::vector<std::string>& header_row) {
    if (has_header && !header_row.empty() && col_index < header_row.size()) {
        return "'" + header_row[col_index] + "'";
    }
    return "column" + std::to_string(col_index + 1);
}

using CsvRows = std::vector<std::vector<std::string>>;

bool has_numeric_value(const CsvRows& rows, std::size_t column) {
    return std::any_of(rows.begin(), rows.end(), [column](const auto& row) {
        if (column >= row.size()) {
            return false;
        }
        const auto value = parse_double_optional(row[column]);
        return value && value->has_value();
    });
}

bool is_observation_sequence(const CsvRows& rows, std::size_t column) {
    for (std::size_t idx = 0; idx < rows.size(); ++idx) {
        if (column >= rows[idx].size()) {
            return false;
        }
        const auto value = parse_double_optional(rows[idx][column]);
        if (!value || !value->has_value() || **value != static_cast<double>(idx + 1)) {
            return false;
        }
    }
    return true;
}

std::string available_columns(const std::vector<std::string>& header, std::size_t count) {
    std::ostringstream labels;
    for (std::size_t col = 0; col < count; ++col) {
        if (col != 0) {
            labels << ", ";
        }
        labels << get_column_label(col, col < header.size() && !header[col].empty(), header);
    }
    return labels.str();
}

expected<std::size_t, CsvReadError> infer_value_column(
    const CsvRows& rows, const std::vector<std::string>& header, std::size_t count) {
    const std::string selection_help = " Available columns: " + available_columns(header, std::max(count, header.size())) +
                                       ". Specify a value column explicitly.";
    if (header.size() == 3 && header[0] == "observation" && header[1] == "return" &&
        header[2] == "volatility") {
        if (is_observation_sequence(rows, 1)) {
            return unexpected(CsvReadError{"The return column looks like an observation counter." +
                                           selection_help});
        }
        return std::size_t{1};
    }

    std::optional<std::size_t> candidate;
    for (std::size_t col = 0; col < count; ++col) {
        if ((col < header.size() && header[col] == "observation") ||
            !has_numeric_value(rows, col) || is_observation_sequence(rows, col)) {
            continue;
        }
        if (candidate) {
            return unexpected(CsvReadError{"Multiple possible value columns." + selection_help});
        }
        candidate = col;
    }
    if (!candidate) {
        return unexpected(CsvReadError{"No unambiguous numeric value column." + selection_help});
    }
    return *candidate;
}

}  // namespace

expected<data::TimeSeries, CsvReadError> CsvReader::read(const std::filesystem::path& filepath,
                                                         const CsvReaderOptions& options) {
    // Check if file exists
    if (!std::filesystem::exists(filepath)) {
        return unexpected(CsvReadError{"File not found: " + filepath.string()});
    }

    // Open file
    std::ifstream file(filepath);
    if (!file.is_open()) {
        return unexpected(CsvReadError{"Failed to open file: " + filepath.string()});
    }

    // Read entire file content
    std::stringstream buffer;
    buffer << file.rdbuf();
    file.close();

    // Parse content
    return read_from_string(buffer.str(), options);
}

expected<data::TimeSeries, CsvReadError>
CsvReader::read_from_string(std::string_view csv_content, const CsvReaderOptions& options) {
    std::vector<std::string> header_row;
    std::vector<std::vector<std::string>> all_rows;
    // Physical (1-based) line number of each stored data row, so error messages
    // point at the real line even when blank lines are skipped or interspersed.
    std::vector<std::size_t> row_line_numbers;
    std::string content_str{csv_content};
    std::istringstream stream{content_str};
    std::string line;
    std::size_t line_number = 0;
    bool header_captured = false;

    // First pass: read all rows
    while (std::getline(stream, line)) {
        line_number++;

        // Trim whitespace
        line = trim(line);

        // Skip empty lines
        if (line.empty()) {
            continue;
        }

        // Split line by delimiter
        std::vector<std::string> columns = split_line(line, options.delimiter);

        if (columns.empty()) {
            continue;
        }

        // Store the header on the first non-empty line (not necessarily the
        // first physical line — a leading blank line must not be treated as
        // the header).
        if (options.has_header && !header_captured) {
            header_row = columns;
            header_captured = true;
            continue;
        }

        all_rows.push_back(columns);
        row_line_numbers.push_back(line_number);
    }

    // Check if we have any data rows
    if (all_rows.empty()) {
        return unexpected(CsvReadError{"No valid data found in CSV"});
    }

    constexpr auto automatic = std::numeric_limits<std::size_t>::max();
    std::size_t detected_value_column = options.value_column;
    if (options.value_column_index_token && detected_value_column != automatic) {
        const auto& token = *options.value_column_index_token;
        const auto named = std::find(header_row.begin(), header_row.end(), token);
        if (named != header_row.end() &&
            (static_cast<std::size_t>(named - header_row.begin()) != detected_value_column ||
             std::find(std::next(named), header_row.end(), token) != header_row.end())) {
            return unexpected(CsvReadError{
                "Column '" + token + "' names a header and a position. Use --column name:" +
                token + " for a unique header or --column index:" + token + " for the position."});
        }
    }
    if (options.value_column_name || detected_value_column == automatic) {
        std::size_t max_columns = 0;
        for (const auto& row : all_rows) {
            max_columns = std::max(max_columns, row.size());
        }
        if (options.value_column_name) {
            if (!options.has_header || options.value_column_name->empty() ||
                detected_value_column != automatic) {
                return unexpected(CsvReadError{
                    "Select a nonempty value column name with a header and without an index."});
            }
            const auto& name = *options.value_column_name;
            if (std::count(header_row.begin(), header_row.end(), name) != 1) {
                return unexpected(CsvReadError{"No unique column named '" + name +
                                               "'. Available columns: " +
                                               available_columns(header_row, std::max(max_columns, header_row.size()))});
            }
            detected_value_column =
                std::find(header_row.begin(), header_row.end(), name) - header_row.begin();
        } else if (options.require_unambiguous_column) {
            auto selected = infer_value_column(all_rows, header_row, max_columns);
            if (!selected) {
                return unexpected(selected.error());
            }
            detected_value_column = *selected;
        } else {
            for (std::size_t col = 0; col < max_columns; ++col) {
                if (has_numeric_value(all_rows, col)) {
                    detected_value_column = col;
                    break;
                }
            }
            if (detected_value_column == automatic) {
                return unexpected(
                    CsvReadError{"Could not auto-detect numeric column - no valid numeric data found"});
            }
        }
    }

    // Parse all values from the detected column
    std::vector<std::optional<double>> values;
    values.reserve(all_rows.size());

    for (std::size_t i = 0; i < all_rows.size(); ++i) {
        const auto& row = all_rows[i];

        // Check if value column index is valid for this row
        if (detected_value_column >= row.size()) {
            std::string col_label =
                get_column_label(detected_value_column, options.has_header, header_row);
            return unexpected(CsvReadError{
                "Value column " + col_label + " (index " + std::to_string(detected_value_column) +
                ") out of range on line " + std::to_string(row_line_numbers[i]) + " (found " +
                std::to_string(row.size()) + " columns)"});
        }

        // Parse value (may be empty/null)
        auto value_result = parse_double_optional(row[detected_value_column]);
        if (!value_result) {
            std::string col_label =
                get_column_label(detected_value_column, options.has_header, header_row);
            return unexpected(CsvReadError{"Failed to parse value in " + col_label + " on line " +
                                           std::to_string(row_line_numbers[i]) + ": " +
                                           value_result.error().message});
        }

        values.push_back(*value_result);
    }

    // Trim leading empty/null values
    std::size_t first_valid = 0;
    while (first_valid < values.size() && !values[first_valid].has_value()) {
        first_valid++;
    }

    // Trim trailing empty/null values
    std::size_t last_valid = values.size();
    while (last_valid > first_valid && !values[last_valid - 1].has_value()) {
        last_valid--;
    }

    // Check if there are any valid values after trimming
    if (first_valid >= last_valid) {
        return unexpected(
            CsvReadError{"No valid numeric data found in CSV after trimming empty values"});
    }

    // Extract the valid values (between first_valid and last_valid)
    std::vector<double> final_values;
    final_values.reserve(last_valid - first_valid);

    for (std::size_t i = first_valid; i < last_valid; ++i) {
        if (values[i].has_value()) {
            final_values.push_back(*values[i]);
        } else {
            // Found an empty/null value in the middle of the data
            std::string col_label =
                get_column_label(detected_value_column, options.has_header, header_row);
            return unexpected(CsvReadError{
                "Empty or null value found in " + col_label + " on line " +
                std::to_string(row_line_numbers[i]) +
                ". Only leading and trailing empty values are automatically trimmed."});
        }
    }

    return data::TimeSeries(std::move(final_values));
}

}  // namespace ag::io
