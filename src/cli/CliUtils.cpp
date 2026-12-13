#include "ag/cli/CliUtils.hpp"

#include "ag/io/CsvReader.hpp"

#include <algorithm>
#include <charconv>
#include <sstream>
#include <stdexcept>

namespace ag::cli {

std::tuple<int, int, int> parseArimaOrder(const std::string& order) {
    std::istringstream iss(order);
    int p, d, q;
    char comma1, comma2;
    if (!(iss >> p >> comma1 >> d >> comma2 >> q) || comma1 != ',' || comma2 != ',') {
        throw std::invalid_argument("Invalid ARIMA order format. Use p,d,q (e.g., 1,1,1)");
    }
    return {p, d, q};
}

std::tuple<int, int> parseGarchOrder(const std::string& order) {
    std::istringstream iss(order);
    int p, q;
    char comma;
    if (!(iss >> p >> comma >> q) || comma != ',') {
        throw std::invalid_argument("Invalid GARCH order format. Use p,q (e.g., 1,1)");
    }
    return {p, q};
}

std::vector<double> loadData(const std::string& filepath, bool has_header,
                             const std::string& column) {
    ag::io::CsvReaderOptions options;
    options.has_header = has_header;
    options.require_unambiguous_column = true;
    if (!column.empty()) {
        const char* begin = column.data();
        const char* end = begin + column.size();
        const char* digits = (*begin == '-' || *begin == '+') ? begin + 1 : begin;
        const bool is_index = digits != end && std::all_of(digits, end, [](char c) {
            return c >= '0' && c <= '9';
        });
        if (is_index) {
            std::size_t index = 0;
            const auto [ptr, error] = std::from_chars(begin, end, index);
            if (error != std::errc{} || ptr != end || index == 0) {
                throw std::invalid_argument("--column index must be a positive 1-based integer");
            }
            options.value_column = index - 1;
        } else {
            if (!has_header || column.find_first_not_of(" \t\r\n") == std::string::npos) {
                throw std::invalid_argument("--column requires a header name or a 1-based index");
            }
            options.value_column_name = column;
        }
    }

    auto result = ag::io::CsvReader::read(filepath, options);
    if (!result) {
        throw std::runtime_error("Failed to read data from file: " + filepath + ": " +
                                 result.error().message);
    }

    // Convert TimeSeries to vector
    std::vector<double> data;
    const auto& ts = *result;
    data.reserve(ts.size());
    for (std::size_t i = 0; i < ts.size(); ++i) {
        data.push_back(ts[i]);
    }
    return data;
}

}  // namespace ag::cli
