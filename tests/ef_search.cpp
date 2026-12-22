#include "hnswlib/hnswlib.h"

#include <cstdlib>
#include <iostream>
#include <thread>

static void require(bool ok, const char* msg) {
    if (!ok) {
        std::cerr << "per-query ef regression: " << msg << '\n';
        std::abort();
    }
}

int main() {
    hnswlib::L2Space space(2);
    hnswlib::HierarchicalNSW<float> index(&space, 128, 8, 64);
    for (size_t i = 0; i < 64; ++i) {
        float point[2] = {static_cast<float>(i), static_cast<float>(i % 3)};
        index.addPoint(point, i);
    }

    index.setEf(3);  // Persistent default, intentionally smaller than k.
    const float query[2] = {25.0f, 1.0f};
    auto search = [&](size_t ef) {
        for (int i = 0; i < 100; ++i) {
            auto result = index.searchKnnWithEf(query, 10, ef);
            require(result.size() == 10, "ef < k must still return top 10");
        }
    };

    std::thread a(search, 3);
    std::thread b(search, 48);
    a.join();
    b.join();

    require(index.ef_ == 3, "per-query searches modified the index default");
    require(index.searchKnn(query, 10).size() == 10, "default search must use max(ef_, k)");
    const auto closest = index.searchKnnCloserFirstWithEf(query, 10, 3);
    require(closest.size() == 10, "closest-first override lost results");
    for (size_t i = 1; i < closest.size(); ++i)
        require(closest[i - 1].first <= closest[i].first, "closest-first order is wrong");
}
