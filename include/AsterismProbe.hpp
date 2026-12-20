// Experimental, read-only HNSW L0 topology probe for Asterism.
// Requires a quiescent graph: hnswlib link lists are not immutable while
// points are inserted, deleted or rewired. No HIX/offset format changes.
#pragma once

#include "hnswlib/hnswlib.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace asterism {

struct L0Report {
    static constexpr uint32_t invalid = std::numeric_limits<uint32_t>::max();
    // Indexed by HNSW internal tableint, not external labels or SIDs.
    // Deleted nodes have the invalid sentinel.
    std::vector<uint32_t> community;
    std::vector<size_t> community_sizes; // descending, nonempty
    size_t active_nodes = 0;
    size_t directed_edges = 0;
    size_t invalid_edges = 0;
    size_t passes = 0;
    size_t changes = 0;
    size_t boundary_edges = 0;
    size_t communities() const { return community_sizes.size(); }
    double largest_fraction() const {
        return active_nodes && !community_sizes.empty()
            ? double(community_sizes.front()) / double(active_nodes) : 0.0;
    }
    double boundary_fraction() const {
        return directed_edges ? double(boundary_edges) / double(directed_edges) : 0.0;
    }
};

template <typename dist_t>
L0Report inspect_l0(const hnswlib::HierarchicalNSW<dist_t>& index,
                    size_t max_passes = 8, uint32_t seed = 42,
                    const std::vector<uint32_t>* stable_ids = nullptr) {
    const size_t n = index.cur_element_count.load();
    if (n > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Asterism L0 internal IDs require uint32_t");
    if (stable_ids && stable_ids->size() != n)
        throw std::invalid_argument("Asterism stable ID vector length mismatch");
    L0Report result;
    result.community.assign(n, L0Report::invalid);
    std::vector<std::vector<uint32_t>> adjacency(n);
    std::vector<uint32_t> order;
    order.reserve(n);
    // Snapshot once. Never retain pointers to mutable HNSW link arrays.
    for (size_t u = 0; u < n; ++u) {
        if (index.isMarkedDeleted(static_cast<hnswlib::tableint>(u))) continue;
        result.community[u] = stable_ids ? (*stable_ids)[u] : static_cast<uint32_t>(u);
        order.push_back(static_cast<uint32_t>(u));
        const auto* links = index.get_linklist0(static_cast<hnswlib::tableint>(u));
        const size_t degree = index.getListCount(const_cast<hnswlib::linklistsizeint*>(links));
        if (degree > index.maxM0_)
            throw std::runtime_error("Asterism found oversized L0 degree");
        const auto* ids = reinterpret_cast<const hnswlib::tableint*>(links + 1);
        for (size_t j = 0; j < degree; ++j) {
            const size_t v = ids[j];
            if (v >= n) {
                ++result.invalid_edges;
                continue;
            }
            if (index.isMarkedDeleted(static_cast<hnswlib::tableint>(v))) continue;
            adjacency[u].push_back(static_cast<uint32_t>(v));
            ++result.directed_edges;
        }
    }
    result.active_nodes = order.size();
    if (stable_ids) {
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return (*stable_ids)[a] < (*stable_ids)[b];
        });
        for (size_t i = 1; i < order.size(); ++i)
            if ((*stable_ids)[order[i-1]] == (*stable_ids)[order[i]])
                throw std::invalid_argument("Asterism requires unique stable IDs");
        for (auto u : order)
            if ((*stable_ids)[u] == L0Report::invalid)
                throw std::invalid_argument("Asterism stable ID collides with invalid sentinel");
    }

    std::mt19937 rng(seed);
    std::unordered_map<uint32_t, uint32_t> freq;
    freq.reserve(index.maxM0_ + 1);
    for (size_t pass = 0; pass < max_passes; ++pass) {
        bool changed = false;
        std::shuffle(order.begin(), order.end(), rng);
        for (uint32_t u : order) {
            if (adjacency[u].empty()) continue;
            freq.clear();
            uint32_t best = result.community[u], best_count = 0;
            for (uint32_t v : adjacency[u]) {
                const uint32_t label = result.community[v];
                if (label == L0Report::invalid) continue;
                const uint32_t count = ++freq[label];
                if (count > best_count || (count == best_count && label < best)) {
                    best = label;
                    best_count = count;
                }
            }
            if (best != result.community[u]) {
                result.community[u] = best;
                ++result.changes;
                changed = true;
            }
        }
        ++result.passes;
        if (!changed) break;
    }

    std::unordered_map<uint32_t, size_t> sizes;
    sizes.reserve(result.active_nodes);
    for (uint32_t id : result.community)
        if (id != L0Report::invalid) ++sizes[id];
    result.community_sizes.reserve(sizes.size());
    for (const auto& entry : sizes)
        result.community_sizes.push_back(entry.second);
    std::sort(result.community_sizes.begin(), result.community_sizes.end(),
              std::greater<size_t>());

    for (size_t u = 0; u < n; ++u) {
        if (result.community[u] == L0Report::invalid) continue;
        for (uint32_t v : adjacency[u])
            if (result.community[u] != result.community[v]) ++result.boundary_edges;
    }
    return result;
}

} // namespace asterism
