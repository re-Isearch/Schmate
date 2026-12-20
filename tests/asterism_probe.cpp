// Asterism's first Hunt: inspect L0 topology without altering search behavior.
#include "AsterismProbe.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool test, const char* message) {
    if (!test) throw std::runtime_error(message);
}

// Compare partitions by original external label, never by HNSW internal ID.
// Labels in independent runs are arbitrary; pairwise co-assignment is invariant.
static std::vector<uint32_t> by_original_id(
    const hnswlib::HierarchicalNSW<float>& index,
    const asterism::L0Report& report) {
    std::vector<uint32_t> assignment(90, asterism::L0Report::invalid);
    for (size_t internal = 0; internal < report.community.size(); ++internal) {
        const auto label = index.getExternalLabel(static_cast<hnswlib::tableint>(internal));
        require(label >= 1000 && label < 1090, "external label outside fixture");
        assignment[static_cast<size_t>(label - 1000)] = report.community[internal];
    }
    for (auto v : assignment)
        require(v != asterism::L0Report::invalid, "missing original ID");
    return assignment;
}

static double pair_agreement(const std::vector<uint32_t>& a,
                             const std::vector<uint32_t>& b) {
    require(a.size() == b.size(), "partition populations differ");
    size_t agree = 0, pairs = 0;
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = i + 1; j < a.size(); ++j) {
            agree += ((a[i] == a[j]) == (b[i] == b[j]));
            ++pairs;
        }
    return pairs ? double(agree) / double(pairs) : 1.0;
}

static void print_cloud_composition(const char* label,
                                    const asterism::L0Report& r,
                                    const std::vector<uint32_t>& assignment) {
    std::map<uint32_t, std::array<size_t, 3>> composition;
    for (size_t original = 0; original < assignment.size(); ++original)
        ++composition[assignment[original]][original / 30];
    std::vector<std::pair<uint32_t, std::array<size_t, 3>>> rows(
        composition.begin(), composition.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        const size_t sa = a.second[0] + a.second[1] + a.second[2];
        const size_t sb = b.second[0] + b.second[1] + b.second[2];
        return sa != sb ? sa > sb : a.first < b.first;
    });
    require(rows.size() == r.communities(), "reported community count inconsistent");
    std::cout << label << ": communities=" << r.communities()
              << " directed_edges=" << r.directed_edges
              << " boundary_fraction=" << r.boundary_fraction()
              << " passes=" << r.passes
              << " converged=" << (r.converged ? "yes" : "no") << '\n';
    std::cout << "  community  size  cloud_A  cloud_B  cloud_C\n";
    for (const auto& row : rows) {
        const auto& v = row.second;
        std::cout << "  " << row.first << "  "
                  << (v[0] + v[1] + v[2]) << "  "
                  << v[0] << "  " << v[1] << "  " << v[2] << '\n';
    }
}


static std::vector<uint32_t> stable_ids(const hnswlib::HierarchicalNSW<float>& index) {
    std::vector<uint32_t> ids(index.cur_element_count.load());
    for (size_t u = 0; u < ids.size(); ++u) {
        const auto label = index.getExternalLabel(static_cast<hnswlib::tableint>(u));
        require(label >= 1000 && label < 1090, "external label outside fixture");
        ids[u] = static_cast<uint32_t>(label - 1000);
    }
    return ids;
}

// Each entry counts directed edges from one known cloud to another.
static void print_cloud_edges(const char* label,
                              const hnswlib::HierarchicalNSW<float>& index) {
    std::array<std::array<size_t, 3>, 3> matrix{};
    const auto ids = stable_ids(index);
    for (size_t u = 0; u < ids.size(); ++u) {
        const auto* links = index.get_linklist0(static_cast<hnswlib::tableint>(u));
        const auto degree = index.getListCount(
            const_cast<hnswlib::linklistsizeint*>(links));
        require(degree <= index.maxM0_, "invalid degree");
        const auto* neighbors = reinterpret_cast<const hnswlib::tableint*>(links + 1);
        for (size_t j = 0; j < degree; ++j) {
            require(neighbors[j] < ids.size(), "invalid neighbor");
            ++matrix[ids[u] / 30][ids[neighbors[j]] / 30];
        }
    }
    std::cout << label << " L0 directed edges (rows=from, columns=to):\n"
              << "         A    B    C\n";
    size_t cross = 0, total = 0;
    for (size_t i = 0; i < 3; ++i) {
        std::cout << "  " << char('A' + i) << "     ";
        for (size_t j = 0; j < 3; ++j) {
            std::cout << matrix[i][j] << "  ";
            total += matrix[i][j];
            if (i != j) cross += matrix[i][j];
        }
        std::cout << '\n';
    }
    std::cout << "  cross_cloud=" << cross << "/" << total << '\n';
}


static std::array<float, 4> fixture_vector(size_t original) {
    const float center = float(original / 30) * 100.0f;
    return {center + float(original % 5) * 0.02f,
            center + float(original % 7) * 0.03f,
            center + float(original % 11) * 0.04f,
            center + float(original % 13) * 0.01f};
}

static std::vector<std::vector<size_t>> exhaustive_neighbors(size_t k) {
    std::vector<std::vector<size_t>> exact(90);
    for (size_t u = 0; u < 90; ++u) {
        const auto a = fixture_vector(u);
        std::vector<std::pair<double, size_t>> distances;
        for (size_t v = 0; v < 90; ++v) {
            if (v == u) continue;
            const auto b = fixture_vector(v);
            double distance = 0.0;
            for (size_t d = 0; d < a.size(); ++d) {
                const double delta = double(a[d]) - double(b[d]);
                distance += delta * delta;
            }
            distances.emplace_back(distance, v);
        }
        std::sort(distances.begin(), distances.end());
        for (size_t j = 0; j < k; ++j) exact[u].push_back(distances[j].second);
    }
    return exact;
}

// Query the index with its own vectors. Exclude the query vector itself;
// only the remaining top-k neighbors count toward recall.
static double hnsw_recall_at_k(
    const hnswlib::HierarchicalNSW<float>& index,
    const std::vector<std::vector<size_t>>& exact, size_t k) {
    size_t hits = 0;
    for (size_t u = 0; u < exact.size(); ++u) {
        const auto query = fixture_vector(u);
        auto results = index.searchKnn(query.data(), k + 1);
        std::vector<size_t> returned;
        while (!results.empty()) {
            const auto external_label = results.top().second;
            results.pop();
            require(external_label >= 1000 && external_label < 1090,
                    "search returned unknown external label");
            const size_t original = static_cast<size_t>(external_label - 1000);
            if (original != u) returned.push_back(original);
        }
        // Identical coordinates can create distance ties. This reports
        // overlap with the deterministic exact ranking, not distance regret.
        for (size_t v : returned)
            if (std::find(exact[u].begin(), exact[u].end(), v) != exact[u].end())
                ++hits;
    }
    return double(hits) / double(exact.size() * k);
}


static double fixture_distance_squared(size_t a, size_t b) {
    const auto va = fixture_vector(a), vb = fixture_vector(b);
    double sum = 0.0;
    for (size_t d = 0; d < va.size(); ++d) {
        const double delta = double(va[d]) - double(vb[d]);
        sum += delta * delta;
    }
    return sum;
}

// Each HNSW edge is compared to the source point's exact 10-NN radius.
// Cross-cloud edges cannot be exact top-10 neighbors in this fixture.
// This is a geometric diagnostic, not a suggested edge-pruning policy.
static void print_edge_distances(
    const char* label,
    const hnswlib::HierarchicalNSW<float>& index,
    const std::vector<std::vector<size_t>>& exact) {
    const auto ids = stable_ids(index);
    std::vector<double> within_ratios, cross_ratios;
    size_t top10_edges = 0, total = 0;
    for (size_t u = 0; u < ids.size(); ++u) {
        const size_t source = ids[u];
        require(!exact[source].empty(), "missing exact reference neighbors");
        const double radius = std::sqrt(
            fixture_distance_squared(source, exact[source].back()));
        require(radius > 0.0, "source exact-10th-neighbor radius must be positive");
        const auto* links = index.get_linklist0(static_cast<hnswlib::tableint>(u));
        const size_t degree = index.getListCount(
            const_cast<hnswlib::linklistsizeint*>(links));
        require(degree <= index.maxM0_, "L0 node degree out of range");
        const auto* neighbors = reinterpret_cast<const hnswlib::tableint*>(links + 1);
        for (size_t j = 0; j < degree; ++j) {
            require(neighbors[j] < ids.size(), "L0 neighbor out of range");
            const size_t destination = ids[neighbors[j]];
            const double ratio =
                std::sqrt(fixture_distance_squared(source, destination)) / radius;
            require(std::isfinite(ratio), "invalid edge-distance ratio");
            if (source / 30 == destination / 30)
                within_ratios.push_back(ratio);
            else
                cross_ratios.push_back(ratio);
            if (std::find(exact[source].begin(), exact[source].end(),
                          destination) != exact[source].end())
                ++top10_edges;
            ++total;
        }
    }
    auto show = [](const char* kind, std::vector<double>& ratios) {
        std::sort(ratios.begin(), ratios.end());
        std::cout << "  " << kind << " edges=" << ratios.size();
        if (!ratios.empty()) {
            const size_t last = ratios.size() - 1;
            std::cout << " min=" << ratios.front()
                      << " p50=" << ratios[last / 2]
                      << " p90=" << ratios[last * 9 / 10]
                      << " max=" << ratios.back();
        }
        std::cout << '\n';
    };
    std::cout << label
              << " L0 edge length / source's exact 10th-neighbor distance:\n";
    show("within-cloud", within_ratios);
    show("cross-cloud ", cross_ratios);
    std::cout << "  directed edges present in exact top-10="
              << top10_edges << "/" << total << '\n';
}

static void print_recall_sweep(
    const std::string& label,
    hnswlib::HierarchicalNSW<float>& index,
    const std::vector<std::vector<size_t>>& exact, size_t k) {
    // searchKnn requests k+1 because the query itself is excluded.
    // ef must be >= k+1 to make the retrieval budget comparable.
    std::cout << label << " HNSW recall@" << k << " (excluding self):";
    for (size_t ef : {size_t{11}, size_t{16}, size_t{24},
                      size_t{40}, size_t{90}}) {
        require(ef >= k + 1, "ef sweep budget smaller than retrieval size");
        index.setEf(ef);
        std::cout << " ef=" << ef << ":" << hnsw_recall_at_k(index, exact, k);
    }
    std::cout << '\n';
}

static void print_exact_graph(const std::vector<std::vector<size_t>>& exact) {
    std::array<std::array<size_t, 3>, 3> matrix{};
    for (size_t u = 0; u < exact.size(); ++u)
        for (size_t v : exact[u])
            ++matrix[u / 30][v / 30];
    std::cout << "Exact directed kNN graph (k=" << exact.front().size()
              << ", independent of insertion order):\n"
              << "         A    B    C\n";
    for (size_t i = 0; i < 3; ++i) {
        std::cout << "  " << char('A' + i) << "     ";
        for (size_t j = 0; j < 3; ++j) std::cout << matrix[i][j] << "  ";
        std::cout << '\n';
    }
}

// Compare three interpretations of the *same* HNSW L0 graph:
//   0: all navigation links (baseline)
//   1: only links at most 2x the source's exact 10-NN radius
//   2: only links at most 4x that radius
// This does not mutate HNSW, and threshold values are fixture diagnostics,
// not proposals for production community search.
// Compare graph connectivity with label-propagation membership on exactly
// the same directed adjacency snapshot. Weak components ignore edge direction;
// LP still uses directed votes. A connected component may contain multiple
// communities, but a community cannot cross disconnected components.
static void print_weak_evidence(
    const std::string& name,
    const asterism::WeakComponents& weak,
    const asterism::L0Report& communities,
    const std::vector<uint32_t>& original_ids) {
    require(weak.component.size() == communities.community.size() &&
                original_ids.size() == weak.component.size(),
            "component/community population mismatch");
    struct Row {
        std::array<size_t, 3> clouds{};
        std::set<uint32_t> community_labels;
        size_t size() const { return clouds[0] + clouds[1] + clouds[2]; }
    };
    std::map<uint32_t, Row> rows;
    size_t counted = 0;
    for (size_t u = 0; u < original_ids.size(); ++u) {
        if (weak.component[u] == asterism::L0Report::invalid) {
            require(communities.community[u] == asterism::L0Report::invalid,
                    "active community in inactive weak component");
            continue;
        }
        require(original_ids[u] < 90 &&
                    communities.community[u] != asterism::L0Report::invalid,
                "invalid weak component fixture membership");
        auto& row = rows[weak.component[u]];
        ++row.clouds[original_ids[u] / 30];
        row.community_labels.insert(communities.community[u]);
        ++counted;
    }
    require(counted == weak.active_nodes && rows.size() == weak.components(),
            "weak-component accounting mismatch");
    std::vector<std::pair<uint32_t, Row>> ordered(rows.begin(), rows.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        return a.second.size() != b.second.size()
            ? a.second.size() > b.second.size() : a.first < b.first;
    });
    std::cout << name << " weak_components=" << weak.components()
              << " community_count=" << communities.communities()
              << " (weakly connected; directed links treated undirected)\n";
    std::cout << "  component  size  cloud_A  cloud_B  cloud_C  LP_communities\n";
    for (const auto& entry : ordered) {
        const auto& row = entry.second;
        std::cout << "  " << entry.first << "  " << row.size() << "  "
                  << row.clouds[0] << "  " << row.clouds[1] << "  "
                  << row.clouds[2] << "  "
                  << row.community_labels.size() << '\n';
    }
}

// Same outgoing degree at every vector as a frozen HNSW view, but
// select the geometrically nearest vectors rather than HNSW's links.
// Ranking uses exhaustive distances; degree counts still inherit HNSW's
// insertion-order-dependent construction. No mutation of the index.
struct DegreeMatchedExact {
    std::vector<std::vector<uint32_t>> adjacency;
    size_t shared_with_hnsw = 0;
};

static DegreeMatchedExact exact_degree_matched(
    const asterism::L0Snapshot& snapshot,
    const std::vector<uint32_t>& ids,
    const std::vector<std::vector<size_t>>& ranked) {
    const size_t n = snapshot.adjacency.size();
    require(snapshot.active.size() == n && ids.size() == n &&
                ranked.size() == n,
            "degree-matched control population mismatch");
    std::vector<uint32_t> internal_by_original(
        n, asterism::L0Report::invalid);
    for (size_t u = 0; u < n; ++u) {
        // This fixture is evaluated before any deletion.
        require(snapshot.active[u] != 0, "degree-matched fixture is inactive");
        require(ids[u] < n &&
                    internal_by_original[ids[u]] == asterism::L0Report::invalid,
                "degree-matched control requires unique original IDs");
        internal_by_original[ids[u]] = static_cast<uint32_t>(u);
    }

    DegreeMatchedExact result;
    result.adjacency.resize(n);
    for (size_t u = 0; u < n; ++u) {
        const size_t source = ids[u];
        const size_t degree = snapshot.adjacency[u].size();
        require(degree <= ranked[source].size(),
                "degree-matched control needs more exact neighbors");
        auto& row = result.adjacency[u];
        row.reserve(degree);
        for (size_t j = 0; j < degree; ++j) {
            const size_t target = ranked[source][j];
            require(target < n && target != source,
                    "invalid exact neighbor in degree-matched control");
            const uint32_t internal = internal_by_original[target];
            require(internal != asterism::L0Report::invalid,
                    "unmapped degree-matched neighbor");
            row.push_back(internal);
            if (std::find(snapshot.adjacency[u].begin(),
                          snapshot.adjacency[u].end(), internal) !=
                snapshot.adjacency[u].end())
                ++result.shared_with_hnsw;
        }
        require(row.size() == snapshot.adjacency[u].size(),
                "exact control did not preserve source outgoing degree");
    }
    return result;
}

struct ViewAssignments {
    std::array<std::vector<uint32_t>, 3> directed;
    std::array<std::vector<uint32_t>, 3> symmetrized;
    std::array<std::vector<uint32_t>, 3> degree_matched;
};

static ViewAssignments inspect_views(
    const char* run,
    const hnswlib::HierarchicalNSW<float>& index,
    const std::vector<std::vector<size_t>>& exact,
    const std::vector<std::vector<size_t>>& ranked,
    const std::vector<uint32_t>& exact_partition,
    const ViewAssignments* original = nullptr) {
    constexpr size_t passes = 32;
    const auto ids = stable_ids(index);
    std::vector<double> radius_squared(exact.size());
    for (size_t u = 0; u < exact.size(); ++u) {
        require(!exact[u].empty(), "missing exact neighbors");
        radius_squared[u] = fixture_distance_squared(u, exact[u].back());
        require(radius_squared[u] > 0.0, "zero exact local radius");
    }
    ViewAssignments assignments;
    size_t all_edges = 0;
    for (size_t view = 0; view < 3; ++view) {
        const double multiplier = view == 1 ? 2.0 : 4.0;
        size_t cross_kept = 0;
        const auto snapshot = view == 0
            ? asterism::snapshot_l0(index)
            : asterism::snapshot_l0(
                index,
                [&](hnswlib::tableint u, hnswlib::tableint v) {
                    const size_t source = ids[u], target = ids[v];
                    const bool keep =
                        fixture_distance_squared(source, target) <=
                        multiplier * multiplier * radius_squared[source];
                    if (keep && source / 30 != target / 30) ++cross_kept;
                    return keep;
                });
        const auto report = asterism::inspect_adjacency(
            snapshot.adjacency, passes, 42, &ids, &snapshot.active);
        const auto weak = asterism::inspect_weak_components(
            snapshot.adjacency, &snapshot.active);
        require(weak.active_nodes == report.active_nodes,
                "connectivity and label propagation disagree on active nodes");
        require(report.active_nodes == exact.size() && report.invalid_edges == 0,
                "ablation unexpectedly lost or invented nodes");
        if (view == 0) all_edges = report.directed_edges;
        else require(report.directed_edges <= all_edges,
                     "restricted view increased edge count");
        assignments.directed[view] = by_original_id(index, report);
        const std::string name = std::string(run) +
            (view == 0 ? " all L0" : view == 1 ? " L0 <=2x radius" :
                                                  " L0 <=4x radius");
        std::cout << name << " comparison:"
                  << " edges=" << report.directed_edges;
        if (view > 0) std::cout << "/" << all_edges
                                << " cross_cloud_kept=" << cross_kept;
        std::cout << " pair_agreement_with_exact_partition="
                  << pair_agreement(assignments.directed[view], exact_partition);
        if (original)
            std::cout << " pair_agreement_with_original_same_view="
                      << pair_agreement(assignments.directed[view], original->directed[view]);
        std::cout << '\n';
        print_cloud_composition(name.c_str(), report, assignments.directed[view]);
        print_weak_evidence(name, weak, report, ids);

        // Last controlled ablation: preserve each node's L0 outgoing degree,
        // substitute exact geometric neighbor choices, and keep propagation,
        // seed, active population, and stable labels identical.
        if (view > 0) {
            const auto matched = exact_degree_matched(snapshot, ids, ranked);
            const auto matched_report = asterism::inspect_adjacency(
                matched.adjacency, passes, 42, &ids, &snapshot.active);
            const auto matched_weak = asterism::inspect_weak_components(
                matched.adjacency, &snapshot.active);
            require(matched_report.active_nodes == report.active_nodes &&
                        matched_report.directed_edges == report.directed_edges &&
                        matched_report.invalid_edges == 0,
                    "degree-matched control changed population or edge count");
            assignments.degree_matched[view] =
                by_original_id(index, matched_report);
            const auto matched_name = name + " exact-degree-matched";
            std::cout << matched_name << " comparison:"
                      << " outgoing_degrees_identical=yes"
                      << " shared_edges_with_HNSW="
                      << matched.shared_with_hnsw << "/"
                      << report.directed_edges
                      << " pair_agreement_with_filtered_HNSW="
                      << pair_agreement(assignments.degree_matched[view],
                                        assignments.directed[view])
                      << " pair_agreement_with_exact10="
                      << pair_agreement(assignments.degree_matched[view],
                                        exact_partition);
            if (original)
                std::cout << " pair_agreement_with_original_degree_matched="
                          << pair_agreement(assignments.degree_matched[view],
                                            original->degree_matched[view]);
            std::cout << '\n';
            print_cloud_composition(matched_name.c_str(), matched_report,
                                    assignments.degree_matched[view]);
            print_weak_evidence(matched_name, matched_weak,
                                matched_report, ids);
        }

        // Change only the interpretation of this frozen adjacency. Make each
        // one-way vote reciprocal, without doubling existing mutual links.
        const auto symmetry =
            asterism::symmetrize_adjacency(snapshot.adjacency, &snapshot.active);
        require(symmetry.original_directed_edges == report.directed_edges,
                "symmetry saw a different original edge population");
        require(symmetry.reciprocal_original_edges +
                    symmetry.added_reverse_edges == report.directed_edges,
                "reciprocity accounting mismatch");
        size_t symmetric_edge_count = 0;
        for (size_t u = 0; u < symmetry.adjacency.size(); ++u)
            for (uint32_t v : symmetry.adjacency[u]) {
                const auto& reverse = symmetry.adjacency[v];
                require(std::binary_search(reverse.begin(), reverse.end(),
                                           static_cast<uint32_t>(u)),
                        "a symmetrized edge is missing its reverse");
                ++symmetric_edge_count;
            }
        require(symmetric_edge_count ==
                    report.directed_edges + symmetry.added_reverse_edges,
                "symmetrized edge population mismatch");

        const auto sym_report = asterism::inspect_adjacency(
            symmetry.adjacency, passes, 42, &ids, &snapshot.active);
        const auto sym_weak = asterism::inspect_weak_components(
            symmetry.adjacency, &snapshot.active);
        require(sym_report.active_nodes == report.active_nodes &&
                    sym_report.invalid_edges == 0,
                "symmetrization altered the node population");
        require(sym_weak.component_sizes == weak.component_sizes,
                "symmetrization unexpectedly altered weak connectivity");
        assignments.symmetrized[view] = by_original_id(index, sym_report);
        std::cout << name << " symmetrized comparison:"
                  << " reciprocal_original_edges="
                  << symmetry.reciprocal_original_edges << "/"
                  << symmetry.original_directed_edges
                  << " added_reverse_edges=" << symmetry.added_reverse_edges
                  << " symmetrized_edges=" << sym_report.directed_edges
                  << " pair_agreement_directed_vs_symmetric="
                  << pair_agreement(assignments.directed[view],
                                    assignments.symmetrized[view])
                  << " pair_agreement_symmetric_vs_exact="
                  << pair_agreement(assignments.symmetrized[view],
                                    exact_partition);
        if (original)
            std::cout << " pair_agreement_symmetric_vs_original="
                      << pair_agreement(assignments.symmetrized[view],
                                        original->symmetrized[view]);
        std::cout << '\n';
        const auto sym_name = name + " symmetrized";
        print_cloud_composition(sym_name.c_str(), sym_report,
                                assignments.symmetrized[view]);
        print_weak_evidence(sym_name, sym_weak, sym_report, ids);
    }
    return assignments;
}

// An alternative use of HNSW: query it for each point's neighbors and
// build a separate kNN graph, rather than interpreting L0 navigation links
// as relationships. Adjacency is indexed by fixture original ID and
// independent of HNSW internal tableint allocation. HNSW is not mutated.
static std::vector<uint32_t> inspect_query_knn_graph(
    const char* run,
    const hnswlib::HierarchicalNSW<float>& index,
    const std::vector<std::vector<size_t>>& exact,
    const std::vector<uint32_t>& exact_partition,
    const std::vector<uint32_t>* original_query_partition = nullptr) {
    constexpr size_t passes = 32;
    const size_t k = exact.front().size();
    require(k > 0 && exact.size() == 90,
            "query-kNN control needs the 90-vector reference");
    std::vector<std::vector<uint32_t>> adjacency(exact.size());
    size_t matches = 0, cross_cloud = 0;
    for (size_t u = 0; u < exact.size(); ++u) {
        const auto query = fixture_vector(u);
        auto found = index.searchKnn(query.data(), k + 1);
        auto& row = adjacency[u];
        while (!found.empty()) {
            const auto label = found.top().second;
            found.pop();
            require(label >= 1000 && label < 1090,
                    "query graph returned an external label outside fixture");
            const uint32_t v = static_cast<uint32_t>(label - 1000);
            if (v == u) continue;
            row.push_back(v);
        }
        // Canonicalize adjacency independently of priority-queue order.
        std::sort(row.begin(), row.end());
        require(std::adjacent_find(row.begin(), row.end()) == row.end(),
                "query graph contains duplicate neighbors");
        require(row.size() == k,
                "HNSW query did not supply k non-self neighbors");
        for (uint32_t v : row) {
            if (std::find(exact[u].begin(), exact[u].end(), v) != exact[u].end())
                ++matches;
            if (u / 30 != v / 30) ++cross_cloud;
        }
    }
    const auto report =
        asterism::inspect_adjacency(adjacency, passes, 42);
    const auto weak =
        asterism::inspect_weak_components(adjacency);
    require(report.active_nodes == exact.size() &&
                report.invalid_edges == 0 &&
                report.directed_edges == exact.size() * k,
            "invalid HNSW-query-based kNN graph");
    std::vector<uint32_t> ids(exact.size());
    std::iota(ids.begin(), ids.end(), uint32_t{0});
    const std::string name = std::string(run) + " HNSW-query-kNN";
    std::cout << name
              << " independent graph (not internal L0):"
              << " exact_top" << k << "_overlap="
              << matches << "/" << (exact.size() * k)
              << " cross_cloud_edges=" << cross_cloud
              << " pair_agreement_with_exact_partition="
              << pair_agreement(report.community, exact_partition);
    if (original_query_partition)
        std::cout << " pair_agreement_with_original_query_graph="
                  << pair_agreement(report.community, *original_query_partition);
    std::cout << '\n';
    print_cloud_composition(name.c_str(), report, report.community);
    print_weak_evidence(name, weak, report, ids);
    return report.community;
}

static void check_symmetry_fixture() {
    // One missing reverse (0->1), plus a mutual pair (1<->2).
    const std::vector<std::vector<uint32_t>> directed{{1}, {2}, {1}};
    const auto symmetric = asterism::symmetrize_adjacency(directed);
    require(symmetric.original_directed_edges == 3 &&
                symmetric.reciprocal_original_edges == 2 &&
                symmetric.added_reverse_edges == 1,
            "small directed-graph reciprocity regression");
    require(symmetric.adjacency ==
                (std::vector<std::vector<uint32_t>>{{1}, {0, 2}, {1}}),
            "symmetrized adjacency does not contain expected reverse");
    const auto repeated = asterism::symmetrize_adjacency(symmetric.adjacency);
    require(repeated.added_reverse_edges == 0 &&
                repeated.adjacency == symmetric.adjacency,
            "symmetrization should be idempotent");
    const std::vector<uint8_t> active{1, 0, 1};
    const auto masked = asterism::symmetrize_adjacency(directed, &active);
    require(masked.original_directed_edges == 0 &&
                masked.added_reverse_edges == 0,
            "deleted/inactive nodes must not cast or receive votes");
}

int main() {
    check_symmetry_fixture();
    hnswlib::L2Space space(4);
    hnswlib::HierarchicalNSW<float> index(&space, 128, 8, 80, 42);
    constexpr size_t recall_k = 10;
    // One exhaustive ranking supports both the top-10 reference and the
    // per-node degree-matched control (which may require >10 neighbors).
    const auto ranked = exhaustive_neighbors(89);
    auto exact = ranked;
    for (auto& row : exact) row.resize(recall_k);
    print_exact_graph(exact);
    // The exact kNN control is independent of HNSW insertion order. Use the
    // identical propagation routine on its directed 10-NN adjacency graph.
    std::vector<std::vector<uint32_t>> exact_adjacency(exact.size());
    for (size_t u = 0; u < exact.size(); ++u)
        for (size_t v : exact[u])
            exact_adjacency[u].push_back(static_cast<uint32_t>(v));
    const auto exact_view = asterism::inspect_adjacency(exact_adjacency, 32, 42);
    require(exact_view.active_nodes == 90 && exact_view.directed_edges == 900 &&
                exact_view.invalid_edges == 0,
            "exhaustive kNN graph has unexpected topology");
    std::cout << "Exact-10 kNN community control (no HNSW graph):\n";
    print_cloud_composition("  Exact-10 kNN", exact_view, exact_view.community);
    const auto exact_weak = asterism::inspect_weak_components(exact_adjacency);
    require(exact_weak.active_nodes == 90 && exact_weak.components() == 3 &&
                exact_weak.component_sizes ==
                    (std::vector<size_t>{30, 30, 30}),
            "exact kNN weak connectivity differs from known cloud geometry");
    std::vector<uint32_t> exact_ids(90);
    std::iota(exact_ids.begin(), exact_ids.end(), uint32_t{0});
    print_weak_evidence("  Exact-10 kNN", exact_weak, exact_view, exact_ids);
    const auto exact_sym = asterism::symmetrize_adjacency(exact_adjacency);
    const auto exact_sym_view =
        asterism::inspect_adjacency(exact_sym.adjacency, 32, 42);
    const auto exact_sym_weak =
        asterism::inspect_weak_components(exact_sym.adjacency);
    require(exact_sym_weak.component_sizes == exact_weak.component_sizes,
            "exact kNN symmetry altered weak components");
    std::cout << "Exact-10 kNN symmetric control:"
              << " added_reverse_edges=" << exact_sym.added_reverse_edges
              << " directed_vs_symmetric_pair_agreement="
              << pair_agreement(exact_view.community, exact_sym_view.community)
              << '\n';
    print_cloud_composition("  Exact-10 kNN symmetrized", exact_sym_view,
                            exact_sym_view.community);
    print_weak_evidence("  Exact-10 kNN symmetrized", exact_sym_weak,
                        exact_sym_view, exact_ids);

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

    // Known-cloud contingency: a diagnostic, not a correctness oracle.
    // The test inserts labels 1000..1089 in order, hence internal IDs
    // 0..29, 30..59 and 60..89 identify the three synthetic clouds.
    // Group by community label, then display rows by decreasing size.
    std::map<uint32_t, std::array<size_t, 3>> composition;
    for (size_t internal_id = 0; internal_id < first.community.size(); ++internal_id) {
        const uint32_t community = first.community[internal_id];
        require(community != asterism::L0Report::invalid,
                "unexpected inactive node in initial snapshot");
        ++composition[community][internal_id / 30];
    }
    std::vector<std::pair<uint32_t, std::array<size_t, 3>>> rows(
        composition.begin(), composition.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
        const auto asize = a.second[0] + a.second[1] + a.second[2];
        const auto bsize = b.second[0] + b.second[1] + b.second[2];
        return asize != bsize ? asize > bsize : a.first < b.first;
    });
    require(rows.size() == first.communities(),
            "contingency/community count mismatch");
    std::array<size_t, 3> column_totals{};
    size_t row_total = 0;
    for (const auto& row : rows) {
        const size_t count = row.second[0] + row.second[1] + row.second[2];
        row_total += count;
        for (size_t c = 0; c < 3; ++c) column_totals[c] += row.second[c];
    }
    require(row_total == 90 && column_totals == (std::array<size_t, 3>{30, 30, 30}),
            "contingency totals do not match synthetic clouds");

    const auto original_ids = stable_ids(index);
    const auto stable_first = asterism::inspect_l0(index, 8, 42, &original_ids);
    const auto stable_baseline = by_original_id(index, stable_first);
    print_cloud_edges("Original", index);
    print_cloud_composition("Stable-ID original", stable_first, stable_baseline);
    std::cout << "Original internal-vs-stable pair agreement="
              << pair_agreement(by_original_id(index, first), stable_baseline) << '\n';

    const auto original_views =
        inspect_views("Original", index, exact, ranked, exact_view.community);

    // Read recall before deleting the original fixture node.
    print_recall_sweep("Original", index, exact, recall_k);
    // The sweep leaves ef=90. Query before deletion so all 90 labels exist.
    const auto original_query_partition =
        inspect_query_knn_graph("Original", index, exact,
                                exact_view.community);
    print_edge_distances("Original", index, exact);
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
    std::cout << "Community composition (internal IDs, not external labels):\n"
              << "  community  size  cloud_A  cloud_B  cloud_C\n";
    for (const auto& row : rows) {
        const auto& v = row.second;
        std::cout << "  " << row.first << "  "
                  << (v[0] + v[1] + v[2]) << "  "
                  << v[0] << "  " << v[1] << "  " << v[2] << '\n';
    }
    // Same 90 vectors and external labels, different insertion orders.
    // Hold HNSW and propagation random seeds fixed to isolate insertion order.
    const auto baseline = by_original_id(index, first);
    for (uint32_t permutation_seed : {7u, 23u}) {
        std::vector<size_t> insertion_order(90);
        std::iota(insertion_order.begin(), insertion_order.end(), size_t{0});
        std::mt19937 shuffle_rng(permutation_seed);
        std::shuffle(insertion_order.begin(), insertion_order.end(), shuffle_rng);
        hnswlib::HierarchicalNSW<float> shuffled(&space, 128, 8, 80, 42);
        for (size_t original : insertion_order) {
            const float center = float(original / 30) * 100.0f;
            const float v[4] = {center + float(original % 5) * 0.02f,
                                center + float(original % 7) * 0.03f,
                                center + float(original % 11) * 0.04f,
                                center + float(original % 13) * 0.01f};
            shuffled.addPoint(v, original + 1000);
        }
        print_recall_sweep("Shuffle " + std::to_string(permutation_seed),
                           shuffled, exact, recall_k);
        // Same ef=90 budget and 10-neighbor definition as the original.
        inspect_query_knn_graph(
            ("Shuffle " + std::to_string(permutation_seed)).c_str(),
            shuffled, exact, exact_view.community, &original_query_partition);
        print_edge_distances("Shuffled", shuffled, exact);
        const auto shuffled_views =
            inspect_views(("Shuffle " + std::to_string(permutation_seed)).c_str(),
                          shuffled, exact, ranked, exact_view.community, &original_views);
        (void)shuffled_views;
        const auto alt = asterism::inspect_l0(shuffled, 8);
        require(alt.active_nodes == 90 && alt.invalid_edges == 0,
                "shuffled graph invariant violated");
        const auto reordered = by_original_id(shuffled, alt);
        print_cloud_edges("Shuffled", shuffled);
        const auto permuted_ids = stable_ids(shuffled);
        const auto stable_alt = asterism::inspect_l0(shuffled, 8, 42, &permuted_ids);
        const auto stable_reordered = by_original_id(shuffled, stable_alt);
        std::cout << "Stable-ID shuffle seed=" << permutation_seed
                  << " pair_agreement_with_stable_original="
                  << pair_agreement(stable_baseline, stable_reordered)
                  << " internal_vs_stable="
                  << pair_agreement(reordered, stable_reordered) << '\n';
        print_cloud_composition("  Stable-ID shuffled partition",
                                stable_alt, stable_reordered);
        std::cout << "Insertion shuffle seed=" << permutation_seed
                  << " pair_agreement_with_original="
                  << pair_agreement(baseline, reordered) << '\n';
        print_cloud_composition("  Shuffled partition", alt, reordered);
    }

}
