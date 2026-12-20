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
    bool converged = false;  // false when the pass budget was exhausted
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

// Analyze a directed adjacency graph using the same label propagation as
// the HNSW probe. Nodes are identified by their positions in adjacency;
// stable_ids only determine initial labels and visitation ordering.
// Optional active marks deleted nodes without assigning them a community.
// Graph is a snapshot: no topology changes occur during propagation.
inline L0Report inspect_adjacency(
    const std::vector<std::vector<uint32_t>>& adjacency,
    size_t max_passes = 8, uint32_t seed = 42,
    const std::vector<uint32_t>* stable_ids = nullptr,
    const std::vector<uint8_t>* active = nullptr) {
    const size_t n = adjacency.size();
    if (n > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Asterism adjacency IDs require uint32_t");
    if (stable_ids && stable_ids->size() != n)
        throw std::invalid_argument("Asterism stable ID vector length mismatch");
    if (active && active->size() != n)
        throw std::invalid_argument("Asterism active mask length mismatch");

    L0Report result;
    result.community.assign(n, L0Report::invalid);
    std::vector<std::vector<uint32_t>> valid_edges(n);
    std::vector<uint32_t> order;
    order.reserve(n);
    size_t max_degree = 0;
    auto is_live = [&](size_t u) { return !active || (*active)[u] != 0; };
    for (size_t u = 0; u < n; ++u) {
        if (!is_live(u)) continue;
        result.community[u] = stable_ids ? (*stable_ids)[u] : static_cast<uint32_t>(u);
        order.push_back(static_cast<uint32_t>(u));
        for (uint32_t v : adjacency[u]) {
            if (v >= n) {
                ++result.invalid_edges;
                continue;
            }
            if (!is_live(v)) continue;
            valid_edges[u].push_back(v);
            ++result.directed_edges;
        }
        max_degree = std::max(max_degree, valid_edges[u].size());
    }
    result.active_nodes = order.size();
    if (stable_ids) {
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return (*stable_ids)[a] < (*stable_ids)[b];
        });
        for (size_t i = 1; i < order.size(); ++i)
            if ((*stable_ids)[order[i-1]] == (*stable_ids)[order[i]])
                throw std::invalid_argument("Asterism requires unique stable IDs");
        for (uint32_t u : order)
            if ((*stable_ids)[u] == L0Report::invalid)
                throw std::invalid_argument(
                    "Asterism stable ID collides with invalid sentinel");
    }

    std::mt19937 rng(seed);
    std::unordered_map<uint32_t, uint32_t> freq;
    freq.reserve(max_degree + 1);
    for (size_t pass = 0; pass < max_passes; ++pass) {
        bool changed = false;
        std::shuffle(order.begin(), order.end(), rng);
        for (uint32_t u : order) {
            if (valid_edges[u].empty()) continue;
            freq.clear();
            uint32_t best = result.community[u], best_count = 0;
            for (uint32_t v : valid_edges[u]) {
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
        if (!changed) {
            result.converged = true;
            break;
        }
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
        for (uint32_t v : valid_edges[u])
            if (result.community[u] != result.community[v])
                ++result.boundary_edges;
    }
    return result;
}

// An immutable-in-memory view of one quiescent HNSW L0 graph.
// Edges remain directed, and all node indices are HNSW internal tableints.
struct L0Snapshot {
    std::vector<std::vector<uint32_t>> adjacency;
    std::vector<uint8_t> active;
};

// Weak connectivity treats each directed link as an undirected connection.
// This does not assign communities or inspect vector distances.
struct WeakComponents {
    std::vector<uint32_t> component;  // one root per active internal node
    std::vector<size_t> component_sizes;  // descending
    size_t active_nodes = 0;
    size_t components() const { return component_sizes.size(); }
};

inline WeakComponents inspect_weak_components(
    const std::vector<std::vector<uint32_t>>& adjacency,
    const std::vector<uint8_t>* active = nullptr) {
    const size_t n = adjacency.size();
    if (n > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Asterism adjacency IDs require uint32_t");
    if (active && active->size() != n)
        throw std::invalid_argument("Asterism active mask length mismatch");
    std::vector<uint32_t> parent(n);
    std::iota(parent.begin(), parent.end(), uint32_t{0});
    std::vector<size_t> weight(n, 1);
    auto live = [&](size_t u) { return !active || (*active)[u] != 0; };
    auto root = [&](uint32_t u) {
        while (parent[u] != u) {
            parent[u] = parent[parent[u]];
            u = parent[u];
        }
        return u;
    };
    for (size_t u = 0; u < n; ++u) {
        if (!live(u)) continue;
        for (uint32_t v : adjacency[u]) {
            if (v >= n)
                throw std::runtime_error("Asterism weak-component edge out of range");
            if (!live(v)) continue;
            uint32_t a = root(static_cast<uint32_t>(u));
            uint32_t b = root(v);
            if (a == b) continue;
            if (weight[a] < weight[b]) std::swap(a, b);
            parent[b] = a;
            weight[a] += weight[b];
        }
    }
    WeakComponents result;
    result.component.assign(n, L0Report::invalid);
    std::unordered_map<uint32_t, size_t> sizes;
    for (size_t u = 0; u < n; ++u) {
        if (!live(u)) continue;
        const uint32_t c = root(static_cast<uint32_t>(u));
        result.component[u] = c;
        ++sizes[c];
        ++result.active_nodes;
    }
    for (const auto& entry : sizes)
        result.component_sizes.push_back(entry.second);
    std::sort(result.component_sizes.begin(), result.component_sizes.end(),
              std::greater<size_t>());
    return result;
}

// Read-only symmetrized view. Every observed u->v link becomes a vote in
// both directions, unless v->u already exists. Duplicate edges are removed
// rather than accidentally given extra votes. The source graph is unchanged.
struct SymmetrizedAdjacency {
    std::vector<std::vector<uint32_t>> adjacency;
    size_t original_directed_edges = 0;
    size_t reciprocal_original_edges = 0;
    size_t added_reverse_edges = 0;
};

inline SymmetrizedAdjacency symmetrize_adjacency(
    const std::vector<std::vector<uint32_t>>& adjacency,
    const std::vector<uint8_t>* active = nullptr) {
    const size_t n = adjacency.size();
    if (n > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Asterism adjacency IDs require uint32_t");
    if (active && active->size() != n)
        throw std::invalid_argument("Asterism active mask length mismatch");
    auto live = [&](size_t u) { return !active || (*active)[u] != 0; };

    SymmetrizedAdjacency result;
    result.adjacency.resize(n);
    for (size_t u = 0; u < n; ++u) {
        if (!live(u)) continue;
        auto& row = result.adjacency[u];
        for (uint32_t v : adjacency[u]) {
            if (v >= n)
                throw std::runtime_error("Asterism symmetry edge out of range");
            if (live(v)) row.push_back(v);
        }
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
        result.original_directed_edges += row.size();
    }

    // Work from an unmodified directed snapshot when measuring reciprocity.
    std::vector<std::vector<uint32_t>> missing_reverse(n);
    for (size_t u = 0; u < n; ++u) {
        if (!live(u)) continue;
        for (uint32_t v : result.adjacency[u]) {
            const auto& reverse = result.adjacency[v];
            if (std::binary_search(reverse.begin(), reverse.end(),
                                   static_cast<uint32_t>(u))) {
                ++result.reciprocal_original_edges;
            } else {
                missing_reverse[v].push_back(static_cast<uint32_t>(u));
                ++result.added_reverse_edges;
            }
        }
    }
    for (size_t u = 0; u < n; ++u) {
        auto& row = result.adjacency[u];
        row.insert(row.end(), missing_reverse[u].begin(),
                   missing_reverse[u].end());
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    return result;
}

// HNSW L0 snapshot. An optional edge predicate acts only during inspection;
// neither HNSW navigation nor its stored edges are altered.
// Predicate arguments are HNSW internal IDs, not external labels.
template <typename dist_t>
L0Snapshot snapshot_l0(
    const hnswlib::HierarchicalNSW<dist_t>& index,
    const std::function<bool(hnswlib::tableint, hnswlib::tableint)>&
        allow_edge = {}) {
    const size_t n = index.cur_element_count.load();
    if (n > std::numeric_limits<uint32_t>::max())
        throw std::length_error("Asterism L0 internal IDs require uint32_t");
    L0Snapshot snapshot;
    snapshot.active.resize(n);
    for (size_t u = 0; u < n; ++u)
        snapshot.active[u] =
            !index.isMarkedDeleted(static_cast<hnswlib::tableint>(u));
    snapshot.adjacency.resize(n);
    for (size_t u = 0; u < n; ++u) {
        if (!snapshot.active[u]) continue;
        const auto* links =
            index.get_linklist0(static_cast<hnswlib::tableint>(u));
        const size_t degree = index.getListCount(
            const_cast<hnswlib::linklistsizeint*>(links));
        if (degree > index.maxM0_)
            throw std::runtime_error("Asterism found oversized L0 degree");
        const auto* ids =
            reinterpret_cast<const hnswlib::tableint*>(links + 1);
        for (size_t j = 0; j < degree; ++j) {
            const size_t v = ids[j];
            if (v >= n)
                throw std::runtime_error("Asterism found invalid L0 neighbor ID");
            if (!snapshot.active[v]) continue;
            if (allow_edge &&
                !allow_edge(static_cast<hnswlib::tableint>(u),
                            static_cast<hnswlib::tableint>(v))) continue;
            snapshot.adjacency[u].push_back(static_cast<uint32_t>(v));
        }
    }
    return snapshot;
}

template <typename dist_t>
L0Report inspect_l0(
    const hnswlib::HierarchicalNSW<dist_t>& index,
    size_t max_passes = 8, uint32_t seed = 42,
    const std::vector<uint32_t>* stable_ids = nullptr,
    const std::function<bool(hnswlib::tableint, hnswlib::tableint)>&
        allow_edge = {}) {
    const auto snapshot = snapshot_l0(index, allow_edge);
    return inspect_adjacency(snapshot.adjacency, max_passes, seed,
                             stable_ids, &snapshot.active);
}

} // namespace asterism
