#pragma once

// Dependency-light, streaming .fvecs exporter for Schmate's embedding backend.
// One record: little-endian int32 dimension followed by D little-endian floats.
// This matches the read_fvecs() parser in the RaBitQ benchmark executables.
//
// The exporter accepts one UTF-8 passage/query per line and never retains
// the full embedding corpus in RAM. Blank lines are skipped, with output order
// identical to nonblank input line order. It refuses to overwrite an existing
// output and removes its temporary output if embedding/export fails.

#include "Embedder.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace schmate_fvecs {

namespace fs = std::filesystem;

struct ExportStats {
    size_t records = 0;
    size_t input_lines = 0;
    size_t blank_lines = 0;
    size_t dimension = 0;
};

inline bool blank_line(std::string_view text) {
    for (unsigned char ch : text)
        if (ch != ' ' && ch != '\t' && ch != '\r' &&
            ch != '\n' && ch != '\v' && ch != '\f')
            return false;
    return true;
}

inline void normalize_embedding(std::vector<float>& embedding, size_t dim,
                                const std::string& source, size_t line_no) {
    if (embedding.size() != dim)
        throw std::runtime_error(
            source + ":" + std::to_string(line_no) +
            " returned dimension " + std::to_string(embedding.size()) +
            "; expected " + std::to_string(dim));

    double squared = 0.0;
    for (float value : embedding) {
        if (!std::isfinite(value))
            throw std::runtime_error(
                source + ":" + std::to_string(line_no) +
                " returned a non-finite embedding");
        squared += double(value) * value;
    }
    if (!std::isfinite(squared) || !(squared > 0.0))
        throw std::runtime_error(
            source + ":" + std::to_string(line_no) +
            " returned a zero or invalid embedding");

    const double inv = 1.0 / std::sqrt(squared);
    for (float& value : embedding)
        value = static_cast<float>(double(value) * inv);
}

class PartialFile {
public:
    fs::path path;
    bool committed = false;

    explicit PartialFile(const fs::path& final_path) {
        // Unique temporary file in the same directory as the final output.
        const auto ticks =
            std::chrono::steady_clock::now().time_since_epoch().count();
        path = final_path.string() + ".partial." + std::to_string(ticks);
        if (fs::exists(path))
            throw std::runtime_error(
                "temporary export file already exists: " + path.string());
    }
    ~PartialFile() {
        if (!committed) {
            std::error_code ignored;
            fs::remove(path, ignored);
        }
    }

    PartialFile(const PartialFile&) = delete;
    PartialFile& operator=(const PartialFile&) = delete;
};

// A specified max_records is a required output size. 0 means all records.
inline ExportStats export_text_lines(
    BaseEmbedder& embedder, const fs::path& input_path,
    const fs::path& output_path, size_t max_records,
    const std::string& prefix = std::string()) {

    static_assert(sizeof(float) == 4 && sizeof(int32_t) == 4);
    if constexpr (std::endian::native != std::endian::little)
        throw std::runtime_error("fvecs exporter requires little-endian host");

    if (!fs::is_regular_file(input_path))
        throw std::runtime_error(
            "input is not a regular file: " + input_path.string());

    if (fs::exists(output_path))
        throw std::runtime_error(
            "refusing to overwrite existing output: " + output_path.string());

    if (fs::absolute(input_path).lexically_normal() ==
        fs::absolute(output_path).lexically_normal())
        throw std::invalid_argument("input and output paths must differ");

    const size_t dimension = embedder.embedding_dim();
    if (dimension == 0 ||
        dimension > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("model returned an invalid embedding dimension");

    const int32_t dim32 = static_cast<int32_t>(dimension);

    std::ifstream source(input_path, std::ios::binary);
    if (!source)
        throw std::runtime_error(
            "cannot read input text: " + input_path.string());

    if (!output_path.parent_path().empty())
        fs::create_directories(output_path.parent_path());
    PartialFile partial(output_path);
    std::ofstream output(partial.path, std::ios::binary | std::ios::trunc);
    if (!output)
        throw std::runtime_error(
            "cannot create export: " + partial.path.string());

    ExportStats result;
    result.dimension = dimension;
    std::string text;
    while ((max_records == 0 || result.records < max_records) &&
           std::getline(source, text)) {
        ++result.input_lines;
        if (!text.empty() && text.back() == '\r')
            text.pop_back();
        if (blank_line(text)) {
            ++result.blank_lines;
            continue;
        }

        // SBertGGML may have a single-sequence inference arena. Using
        // encode_text() here avoids assuming a larger batch is configured.
        const std::vector<float> encoded =
            embedder.encode_text(prefix + text);
        std::vector<float> embedding = encoded;
        normalize_embedding(embedding, dimension, input_path.string(),
                            result.input_lines);

        output.write(reinterpret_cast<const char*>(&dim32),
                     sizeof(dim32));
        output.write(reinterpret_cast<const char*>(embedding.data()),
                     dimension * sizeof(float));
        if (!output)
            throw std::runtime_error(
                "write failed at input line " +
                std::to_string(result.input_lines));
        ++result.records;
    }

    if (source.bad())
        throw std::runtime_error(
            "error reading input: " + input_path.string());
    if (result.records == 0)
        throw std::runtime_error(
            "no nonempty text records in: " + input_path.string());
    if (max_records && result.records != max_records)
        throw std::runtime_error(
            "input " + input_path.string() + " has only " +
            std::to_string(result.records) + " nonempty records; requested " +
            std::to_string(max_records));

    output.flush();
    if (!output)
        throw std::runtime_error("failed to flush " + partial.path.string());
    output.close();
    if (!output)
        throw std::runtime_error("failed to close " + partial.path.string());

    if (fs::exists(output_path))
        throw std::runtime_error(
            "output appeared during export: " + output_path.string());
    fs::rename(partial.path, output_path);
    partial.committed = true;
    return result;
}

} // namespace schmate_fvecs
