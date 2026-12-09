#include "geometry/reference_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace
{
std::string trim(std::string value)
{
    const auto notSpace = [](unsigned char ch) { return !std::isspace(ch); };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), notSpace));
    value.erase(std::find_if(value.rbegin(), value.rend(), notSpace).base(),
                value.end());
    return value;
}

bool parseNumber(const std::string& text, double& value)
{
    std::istringstream input(text);
    input >> value;
    return input && input.peek() == std::char_traits<char>::eof() &&
           std::isfinite(value);
}

bool parseObjectValue(const std::string& object, const std::string& key,
                      double& value)
{
    const std::regex field(
        "\"" + key + "\"\\s*:\\s*(-?(?:[0-9]+\\.?[0-9]*|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?)");
    std::smatch match;
    return std::regex_search(object, match, field) &&
           parseNumber(match[1].str(), value);
}

std::vector<SparseReference> parseJson(const std::string& text)
{
    std::vector<SparseReference> references;
    const std::regex objectPattern(R"(\{[^{}]*\})");
    for (std::sregex_iterator it(text.begin(), text.end(), objectPattern), end;
         it != end; ++it)
    {
        const std::string object = it->str();
        double u = 0.0, v = 0.0, depth = 0.0, weight = 1.0;
        if (!parseObjectValue(object, "u", u) &&
            !parseObjectValue(object, "x", u))
            continue;
        if (!parseObjectValue(object, "v", v) &&
            !parseObjectValue(object, "y", v))
            continue;
        if (!parseObjectValue(object, "depth_m", depth) &&
            !parseObjectValue(object, "depth_meters", depth) &&
            !parseObjectValue(object, "measurement_m", depth))
            continue;
        parseObjectValue(object, "weight", weight);
        const std::regex groundField(R"("is_ground"\s*:\s*true)");
        const bool isGround = std::regex_search(object, groundField);
        const std::regex testRole(
            R"REGEX("role"\s*:\s*"(?:test|holdout)")REGEX");
        if (std::regex_search(object, testRole))
            continue;
        if (u < 0.0 || v < 0.0 || u > 100000.0 || v > 100000.0 ||
            (!isGround && depth <= 0.0) || weight <= 0.0)
            throw std::runtime_error("Invalid metric reference in JSON.");
        references.push_back({
            static_cast<int>(std::lround(u)), static_cast<int>(std::lround(v)),
            0.0f, static_cast<float>(depth), static_cast<float>(weight), isGround});
    }
    if (references.empty())
        throw std::runtime_error("JSON contains no usable metric references.");
    return references;
}

std::vector<SparseReference> parseCsv(std::istream& input)
{
    std::string headerLine;
    if (!std::getline(input, headerLine))
        throw std::runtime_error("Metric reference CSV is empty.");
    std::vector<std::string> headers;
    std::stringstream header(headerLine);
    for (std::string item; std::getline(header, item, ',');)
    {
        item = trim(item);
        std::transform(item.begin(), item.end(), item.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        headers.push_back(item);
    }
    const auto column = [&](const std::string& key, const std::string& alternative = "")
    {
        auto it = std::find(headers.begin(), headers.end(), key);
        if (it == headers.end() && !alternative.empty())
            it = std::find(headers.begin(), headers.end(), alternative);
        return it == headers.end() ? -1 : static_cast<int>(it - headers.begin());
    };
    const int uColumn = column("u", "x");
    const int vColumn = column("v", "y");
    int depthColumn = column("depth_m", "depth_meters");
    if (depthColumn < 0)
        depthColumn = column("measurement_m");
    const int weightColumn = column("weight");
    const int groundColumn = column("is_ground");
    const int roleColumn = column("role");
    if (uColumn < 0 || vColumn < 0 || depthColumn < 0)
        throw std::runtime_error(
            "Metric reference CSV requires u,v,depth_m columns.");

    std::vector<SparseReference> references;
    for (std::string line; std::getline(input, line);)
    {
        if (trim(line).empty())
            continue;
        std::vector<std::string> cells;
        std::stringstream row(line);
        for (std::string cell; std::getline(row, cell, ',');)
            cells.push_back(trim(cell));
        if (roleColumn >= 0 &&
            static_cast<int>(cells.size()) > roleColumn)
        {
            std::string role = cells[roleColumn];
            std::transform(role.begin(), role.end(), role.begin(),
                           [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            if (role == "test" || role == "holdout")
                continue;
        }
        const int required = std::max(uColumn, std::max(vColumn, depthColumn));
        if (static_cast<int>(cells.size()) <= required)
            throw std::runtime_error("Metric reference CSV row has missing columns.");
        double u = 0.0, v = 0.0, depth = 0.0, weight = 1.0;
        if (!parseNumber(cells[uColumn], u) ||
            !parseNumber(cells[vColumn], v) ||
            !parseNumber(cells[depthColumn], depth) ||
            (weightColumn >= 0 &&
             (static_cast<int>(cells.size()) <= weightColumn ||
              !parseNumber(cells[weightColumn], weight))))
            throw std::runtime_error("Metric reference CSV contains invalid numbers.");
        const bool isGround = groundColumn >= 0 &&
            static_cast<int>(cells.size()) > groundColumn &&
            (cells[groundColumn] == "1" || cells[groundColumn] == "true");
        if (u < 0.0 || v < 0.0 || u > 100000.0 || v > 100000.0 ||
            (!isGround && depth <= 0.0) || weight <= 0.0)
            throw std::runtime_error("Metric reference CSV contains invalid values.");
        references.push_back({
            static_cast<int>(std::lround(u)), static_cast<int>(std::lround(v)),
            0.0f, static_cast<float>(depth), static_cast<float>(weight), isGround});
    }
    if (references.empty())
        throw std::runtime_error("Metric reference CSV contains no data rows.");
    return references;
}
} // namespace

std::vector<SparseReference> loadMetricReferences(const std::string& path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("Cannot open metric reference file: " + path);
    std::ostringstream content;
    content << input.rdbuf();
    const std::string text = content.str();
    const auto dot = path.find_last_of('.');
    std::string extension = dot == std::string::npos ? "" : path.substr(dot + 1);
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (extension == "json")
        return parseJson(text);
    if (extension == "csv")
    {
        std::istringstream csv(text);
        return parseCsv(csv);
    }
    throw std::runtime_error("Metric references must be a .csv or .json file.");
}
