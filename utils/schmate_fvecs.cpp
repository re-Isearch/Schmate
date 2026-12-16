// Export real Schmate SBertGGML / bert.cpp text embeddings to .fvecs.
// One UTF-8 passage or query per input line. No vector index is involved.
//
// Example:
//   schmate_fvecs --model /models/encoder.gguf \
//       --base passages.txt --queries questions.txt --out-dir bench/fvecs \
//       --base-limit 100000 --query-limit 200
//
// The output is two files, base.fvecs and queries.fvecs, each using the
// standard int32 dimension + D float32 (little-endian) record layout.
// All vectors are L2-normalized. Existing exports are never overwritten.
// Feed real passages and independently written/search-style queries. The
// tool cannot invent genuine semantic test queries from corpus contents.

#include "FvecsExporter.hpp"
#include "SBertGGML.hpp"

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

namespace fs = std::filesystem;

struct Config {
    std::string model;
    fs::path base_input;
    fs::path query_input;
    fs::path out_dir;
    size_t base_limit = 0;
    size_t query_limit = 0;
    bool use_auto_prefix = true;
    bool base_prefix_set = false;
    bool query_prefix_set = false;
    std::string base_prefix;
    std::string query_prefix;
};

void print_help(const char* executable) {
    std::cout
        << "Export Schmate bert.cpp embeddings in .fvecs format.\n"
        << "Usage:\n  " << executable
        << " --model MODEL.gguf --base passages.txt --queries questions.txt\n"
        << "      --out-dir DIRECTORY [--base-limit N] [--query-limit N]\n"
        << "      [--no-auto-prefix] [--base-prefix TEXT] [--query-prefix TEXT]\n\n"
        << "Input format: one UTF-8 passage/query per line, no header.\n"
        << "Blank lines are skipped, CRLF is supported, lines are NOT chunked.\n"
        << "Outputs: DIRECTORY/base.fvecs and DIRECTORY/queries.fvecs\n"
        << "         each record is LE int32 dimension + D LE float32 values.\n"
        << "Vectors are L2-normalized; zero or non-finite embeddings fail.\n"
        << "A positive limit requires at least that many nonblank lines.\n"
        << "Limit 0 (default) exports all nonblank lines.\n"
        << "Automatic prefixes mirror Schmate BertIndex's model-family rules.\n"
        << "Use --no-auto-prefix to export text exactly as supplied.\n"
        << "Use explicit --base-prefix/--query-prefix to override either role.\n"
        << "Requires a bert.cpp-compatible GGUF model; uses SBertGGML.\n";
}

size_t parse_limit(const std::string& value, const char* name) {
    if (value.empty() || value[0] == '-')
        throw std::invalid_argument(std::string("invalid ") + name);
    size_t position = 0;
    const auto parsed = std::stoull(value, &position);
    if (position != value.size() ||
        parsed > std::numeric_limits<size_t>::max())
        throw std::invalid_argument(std::string("invalid ") + name);
    return static_cast<size_t>(parsed);
}

Config parse(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_help(argv[0]);
            std::exit(0);
        }
        if (arg == "--no-auto-prefix") {
            cfg.use_auto_prefix = false;
            continue;
        }
        if (i + 1 >= argc)
            throw std::invalid_argument("missing value after " + arg);
        const std::string value = argv[++i];
        if (arg == "--model") cfg.model = value;
        else if (arg == "--base") cfg.base_input = value;
        else if (arg == "--queries") cfg.query_input = value;
        else if (arg == "--out-dir") cfg.out_dir = value;
        else if (arg == "--base-limit")
            cfg.base_limit = parse_limit(value, "--base-limit");
        else if (arg == "--query-limit")
            cfg.query_limit = parse_limit(value, "--query-limit");
        else if (arg == "--base-prefix") {
            cfg.base_prefix = value;
            cfg.base_prefix_set = true;
        } else if (arg == "--query-prefix") {
            cfg.query_prefix = value;
            cfg.query_prefix_set = true;
        } else
            throw std::invalid_argument("unknown option: " + arg);
    }
    if (cfg.model.empty() || cfg.base_input.empty() ||
        cfg.query_input.empty() || cfg.out_dir.empty())
        throw std::invalid_argument(
            "required: --model, --base, --queries, --out-dir");
    if (!fs::is_regular_file(cfg.base_input) ||
        !fs::is_regular_file(cfg.query_input))
        throw std::invalid_argument(
            "base and query input paths must be existing text files");
    if (fs::equivalent(cfg.base_input, cfg.query_input))
        throw std::invalid_argument(
            "base and query input files must be distinct; "
            "queries must be held out");
    return cfg;
}

// Matches the model-profile rules used by BertIndex::embedding_prefix().
// Kept local to avoid changing production indexing behavior for this tool.
// Prefixes can always be overridden explicitly by the CLI.
std::pair<std::string, std::string> default_prefixes(
    std::string_view name, std::string_view architecture) {

    if (name.find("e5-mistral") != std::string_view::npos)
        return {"", "Instruct: Retrieve relevant passages\nQuery: "};
    if (name.find("e5") != std::string_view::npos)
        return {"passage: ", "query: "};
    if (name.find("gte-qwen") != std::string_view::npos)
        return {"", "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "};
    if (name.find("gte") != std::string_view::npos)
        return {"", ""};
    if (name.find("sfr-embed") != std::string_view::npos ||
        name.find("salesforce") != std::string_view::npos)
        return {"", "Given a web search query, retrieve relevant passages that answer the query\nQuery: "};
    if (name.find("jina") != std::string_view::npos)
        return {"retrieval.passage", "retrieval.query"};
    if (name.find("mxbai") != std::string_view::npos)
        return {"", "Represent this sentence for searching relevant passages: "};
    // Keep this ordering consistent with the currently implemented
    // BertIndex class detection (the generic BGE branch precedes BGE-M3).
    if (name.find("bge") != std::string_view::npos)
        return {"", "Represent this sentence for searching relevant passages: "};
    if (name.find("instructor") != std::string_view::npos)
        return {"Represent the document for retrieval: ",
                "Represent the query for retrieving relevant documents: "};
    if (architecture == "nomic-bert-moe" ||
        architecture == "nomic-bert")
        return {"search_document: ", "search_query: "};
    if (name.find("stella") != std::string_view::npos)
        return {"", "Instruct: Given a web search query, retrieve relevant passages\nQuery: "};
    if (name.find("arctic") != std::string_view::npos)
        return {"", "Represent this sentence for searching relevant passages: "};
    return {"", ""};
}

std::string display_prefix(const std::string& prefix) {
    if (prefix.empty()) return "(none)";
    std::string escaped;
    for (char c : prefix) {
        if (c == '\n') escaped += "\\n";
        else if (c == '\t') escaped += "\\t";
        else escaped.push_back(c);
    }
    return escaped;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse(argc, argv);
        const fs::path base_out = cfg.out_dir / "base.fvecs";
        const fs::path query_out = cfg.out_dir / "queries.fvecs";

        fs::create_directories(cfg.out_dir);
        if (fs::exists(base_out) || fs::exists(query_out))
            throw std::runtime_error(
                "target directory already contains base.fvecs or queries.fvecs; "
                "choose a new --out-dir to avoid overwriting data");
        if (fs::equivalent(cfg.out_dir, cfg.base_input.parent_path().empty()
                               ? fs::current_path()
                               : cfg.base_input.parent_path()) &&
            cfg.base_input.filename() == base_out.filename())
            throw std::invalid_argument("base input would collide with output");
        if (fs::equivalent(cfg.out_dir, cfg.query_input.parent_path().empty()
                               ? fs::current_path()
                               : cfg.query_input.parent_path()) &&
            cfg.query_input.filename() == query_out.filename())
            throw std::invalid_argument("query input would collide with output");

        std::cerr << "Loading bert.cpp GGUF model: " << cfg.model << '\n'
                  << std::flush;
        SBertGGML embedder(cfg.model);
        if (embedder.embedding_dim() == 0)
            throw std::runtime_error("model reports dimension zero");

        auto prefixes = cfg.use_auto_prefix
            ? default_prefixes(embedder.model_name(),
                               embedder.model_architecture())
            : std::pair<std::string, std::string>{"", ""};
        if (cfg.base_prefix_set) prefixes.first = cfg.base_prefix;
        if (cfg.query_prefix_set) prefixes.second = cfg.query_prefix;

        std::cerr << "Model: " << embedder.model_name()
                  << " architecture=" << embedder.model_architecture()
                  << " dimension=" << embedder.embedding_dim() << '\n'
                  << "Document prefix: " << display_prefix(prefixes.first)
                  << "\nQuery prefix:    " << display_prefix(prefixes.second)
                  << "\nExporting base vectors...\n" << std::flush;

        const auto base = schmate_fvecs::export_text_lines(
            embedder, cfg.base_input, base_out,
            cfg.base_limit, prefixes.first);

        schmate_fvecs::ExportStats queries;
        try {
            std::cerr << "Exported " << base.records
                      << " base embeddings; exporting held-out queries...\n"
                      << std::flush;
            queries = schmate_fvecs::export_text_lines(
                embedder, cfg.query_input, query_out,
                cfg.query_limit, prefixes.second);
        } catch (...) {
            // The outputs are a matched pair. Don't leave a new, orphaned
            // base file when query export fails.
            std::error_code ignored;
            fs::remove(base_out, ignored);
            throw;
        }

        // All exported rows correspond to sequential nonblank input lines.
        std::cerr << "Success:\n"
                  << "  " << base_out << ": " << base.records << " x "
                  << base.dimension << " normalized FP32 vectors ("
                  << base.blank_lines << " blank lines skipped)\n"
                  << "  " << query_out << ": " << queries.records << " x "
                  << queries.dimension << " normalized FP32 vectors ("
                  << queries.blank_lines << " blank lines skipped)\n"
                  << "Both .fvecs files use little-endian int32 dimension + "
                     "float32[D] records, ready for rabitq_centroid_probe.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "schmate_fvecs: " << e.what() << '\n'
                  << "Try schmate_fvecs --help\n";
        return 1;
    }
}
