// Asterism's first Hunt: inspect L0 topology without altering search behavior.
#include "AsterismProbe.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

static void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

int main() {
    hnswlib::L2Space space(4);
    hnswlib::HierarchicalNSW<float> index(&space, 128, 8, 80, 42);
    // Three deliberately separated clouds. This checks invariants and
    // determinism, NOT whether communities align with semantic relevance.
    for (size_t i = 0; i < 90; ++i) {
        const float center = float(i / 30) * 100.0f;
        const float v[4] = {center + float(i % 5) * 0.02f,
                            center + float(i % 7) * 0.03f,
                            center + float(i % 11) * 0.04f,
                            center + float(i % 13) * 0.01f};
        index.addPoint(v, i + 1000);  // external labels deliberately differ
    }
    const auto first = asterism::inspect_l0(index, 8);
    const auto again = asterism::inspect_l0(index, 8);
    require(first.community == again.community, "same seed must be repeatable");
    require(first.active_nodes == 90, "wrong active population");
    require(first.community.size() == 90, "internal id vector size incorrect");
    require(first.passes >= 1 && first.passes <= 8, "invalid pass count");
    require(first.directed_edges > 0, "missing L0 edges");
    require(first.invalid_edges == 0, "unexpected invalid adjacency");
    require(first.communities() >= 1, "no communities found");
    require(std::accumulate(first.community_sizes.begin(),
                            first.community_sizes.end(), size_t{0}) == 90,
            "community histogram population mismatch");
    require(first.boundary_edges <= first.directed_edges,
            "invalid boundary count");

    index.markDelete(1004);
    const auto deleted = asterism::inspect_l0(index, 8);
    require(deleted.active_nodes == 89, "deleted node should not count");
    // 1004 is the fifth inserted label; internal ID 4, not label 1004.
    require(deleted.community[4] == asterism::L0Report::invalid,
            "deleted node must be marked invalid");
    require(std::accumulate(deleted.community_sizes.begin(),
                            deleted.community_sizes.end(), size_t{0}) == 89,
            "deleted community histogram mismatch");

    std::cout << "Asterism L0: active=" << first.active_nodes
              << " directed_edges=" << first.directed_edges
              << " passes=" << first.passes
              << " communities=" << first.communities()
              << " largest_fraction=" << first.largest_fraction()
              << " boundary_fraction=" << first.boundary_fraction()
              << " after_delete=" << deleted.active_nodes << '\n';
}
