// Model-free regression checks for the streaming .fvecs writer.
#include "FvecsExporter.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using schmate_fvecs::export_text_lines;

struct MockEmbedder final : BaseEmbedder {
    std::vector<std::string> seen;

    size_t embedding_dim() const override { return 3; }
    size_t Matryoshka_dim() const override { return 0; }
    std::string_view model_name() const override { return "fixture"; }
    std::string_view model_architecture() const override { return "fixture"; }

    std::vector<float> encode_text(const std::string& text,
                                   bool = false) override {
        seen.push_back(text);
        if (text == "P:ZERO") return {0.f, 0.f, 0.f};
        if (text == "P:NAN")
            return {1.f, std::numeric_limits<float>::quiet_NaN(), 0.f};
        if (text == "P:WRONG") return {1.f, 2.f};
        return {3.f, 4.f, 0.f};
    }
};

static void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

static void write_file(const fs::path& file, const std::string& content) {
    std::ofstream out(file, std::ios::binary);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    require(bool(out), "cannot make test input");
}

static void expect_failure(MockEmbedder& embedder,
                           const fs::path& file, const fs::path& out,
                           size_t limit = 0) {
    bool rejected = false;
    try {
        (void)export_text_lines(embedder, file, out, limit, "P:");
    } catch (const std::exception&) {
        rejected = true;
    }
    require(rejected, "export was not rejected");
    require(!fs::exists(out), "failed export left a final file");
}

int main() {
    const auto temp = fs::temp_directory_path() /
        ("schmate-fvecs-test-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp);
    try {
        MockEmbedder fixture;
        const auto input = temp / "input.txt";
        const auto output = temp / "vectors.fvecs";
        write_file(input, "hello\r\n\n \t \r\nworld\n");

        const auto stats = export_text_lines(fixture, input, output, 2, "P:");
        require(stats.dimension == 3 && stats.records == 2,
                "incorrect output record/dimension count");
        require(stats.input_lines == 4 && stats.blank_lines == 2,
                "CRLF/blank line accounting changed");
        require(fixture.seen.size() == 2 &&
                fixture.seen[0] == "P:hello" &&
                fixture.seen[1] == "P:world",
                "prefix/order does not match input lines");
        require(fs::file_size(output) == 2 * (sizeof(int32_t) +
                                               3 * sizeof(float)),
                "wrong .fvecs record size");

        std::ifstream in(output, std::ios::binary);
        for (size_t i = 0; i < 2; ++i) {
            int32_t dim = 0;
            float values[3]{};
            in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
            in.read(reinterpret_cast<char*>(values), sizeof(values));
            require(bool(in) && dim == 3, "bad .fvecs record header");
            require(std::fabs(values[0] - 0.6f) < 1e-6f &&
                    std::fabs(values[1] - 0.8f) < 1e-6f &&
                    values[2] == 0.f, "L2-normalized vector mismatch");
        }
        // Never silently clobber outputs.
        bool overwrite_rejected = false;
        try {
            (void)export_text_lines(fixture, input, output, 2);
        } catch (const std::exception&) {
            overwrite_rejected = true;
        }
        require(overwrite_rejected, "existing output was overwritten");

        const auto insufficient = temp / "insufficient.fvecs";
        expect_failure(fixture, input, insufficient, 3);

        write_file(temp / "invalid.txt", "ZERO\n");
        expect_failure(fixture, temp / "invalid.txt", temp / "zero.fvecs");
        write_file(temp / "invalid.txt", "NAN\n");
        expect_failure(fixture, temp / "invalid.txt", temp / "nan.fvecs");
        write_file(temp / "invalid.txt", "WRONG\n");
        expect_failure(fixture, temp / "invalid.txt", temp / "wrong.fvecs");

        fs::remove_all(temp);
        std::cout << "fvecs_export: OK\n";
        return 0;
    } catch (const std::exception& e) {
        fs::remove_all(temp);
        std::cerr << "fvecs_export regression: " << e.what() << '\n';
        return 1;
    }
}
