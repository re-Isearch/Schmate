#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

// Shared public retrieval result; unchanged layout from BertIndex.hpp.
struct SearchResult {
    float score;
    int64_t file_start;
    int64_t file_end;
    size_t label;
    int token_start;
    int token_end;
    int64_t sentence_id;
    int32_t span;
    uint32_t shard;
    std::string text; // optional; intentionally empty for coordinate-only hosts
};
