// Opt-in learned-centroid RaBitQ HIX integration regression.
// This is a new HIX v4 mode with CRP2 codebook; the existing RBQ1 mode
// and its binary records are deliberately not reinterpreted.
#include "unified_hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace hnswlib;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
static void reject(Fn&& f, const char* message) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    require(threw, message);
}

static std::vector<std::vector<float>> samples(size_t dim) {
    std::vector<std::vector<float>> x(32, std::vector<float>(dim));
    for (size_t i = 0; i < x.size(); ++i) {
        x[i][0] = i < 16 ? -0.96f : 0.96f;
        for (size_t d = 1; d < dim; ++d)
            x[i][d] = 0.018f * float(int((i * 7 + d * 11) % 17) - 8);
        double norm_sq = 0;
        for (float v : x[i]) norm_sq += double(v) * v;
        for (float& v : x[i]) v /= float(std::sqrt(norm_sq));
    }
    return x;
}

static UnifiedIndexMeta make_meta(size_t dim, OptBinMode mode) {
    UnifiedIndexMeta meta(dim, 64, Metric::L2, QuantMode::BIN1,
                          mode, StorageType::BIN1, false, 8, 80);
    meta.setIdentifer("mini-unit");
    return meta;
}

int main() {
    namespace fs = std::filesystem;
    constexpr size_t D = 15;
    const auto data = samples(D);
    const auto meta = make_meta(D, OptBinMode::RABITQ_CENTROID);
    const std::string path = "centroid_rabitq.hix";

    require(string_to_bin_mode("RaBitQCentroid") ==
                OptBinMode::RABITQ_CENTROID,
            "RaBitQCentroid spec name not recognized");
    require(bin_mode_to_string(OptBinMode::RABITQ_CENTROID) ==
                "RaBitQCentroid",
            "RaBitQCentroid spec name not stable");
    SpecificationString spec("L2-Binary-RaBitQCentroid");
    require(spec.mode_ == OptBinMode::RABITQ_CENTROID &&
            spec.quantization_ == QuantMode::BIN1 &&
            spec.storage_type_ == StorageType::BIN1,
            "centroid specification parsed incorrectly");

    std::vector<uint8_t> saved_payload;
    {
        UnifiedIndex not_fitted(meta);
        reject([&] { not_fitted.addPoint(data[0].data(), 0); },
               "inserting before fitting must fail");
        reject([&] { not_fitted.fit(data); },
               "generic fit must require an explicit centroid K");
        reject([&] { not_fitted.fit_centroid_rabitq(0, data); },
               "invalid centroid K must fail");
        not_fitted.fit_centroid_rabitq(2, data);
        reject([&] { not_fitted.fit_centroid_rabitq(3, data); },
               "changing K on fitted index must fail");
        for (size_t i = 0; i < data.size(); ++i)
            not_fitted.addPoint(data[i].data(), i);
        not_fitted.setEf(60);
        const auto top = not_fitted.searchKnnCloserFirst(data[0].data(), 5);
        require(!top.empty() && top.front().second < 16,
                "live learned-centroid HNSW did not retrieve correct cluster");
        saved_payload = not_fitted.copy_packed_record(0);
        require(saved_payload.size() == not_fitted.get_data_size() && !saved_payload.empty(),
                "packed record must have the exact codec payload size");
        reject([&] { (void)not_fitted.copy_packed_record(999); },
               "missing packed record label was accepted");
        require(not_fitted.saveIndex(path), "cannot save learned-centroid HIX");
    }

    require(fs::is_regular_file(path), "HIX not persisted");
    {
        UnifiedIndex reopened(meta);
        reopened.require_compatible_index(path);
        require(!reopened.has_graph(),
                "preflight should not allocate an HNSW graph");
        require(reopened.loadIndex(path, true),
                "cannot reopen persisted learned-centroid HIX");
        require(reopened.getCurrentElementCount() == data.size(),
                "reloaded HIX lost indexed vectors");
        const auto persisted_packed = reopened.copy_packed_record(0);
        require(persisted_packed == saved_payload &&
                persisted_packed.size() == reopened.get_data_size(),
                "reopened packed record has incorrect payload size");
        reject([&] { (void)reopened.copy_packed_record(999); },
               "reopened graph accepted missing packed record");
        reopened.setEf(60);
        const auto top = reopened.searchKnnCloserFirst(data[0].data(), 5);
        const auto other = reopened.searchKnnCloserFirst(data[16].data(), 5);
        require(!top.empty() && top.front().second < 16,
                "reopened index failed first cluster search");
        require(!other.empty() && other.front().second >= 16,
                "reopened index failed second cluster search");
        reject([&] { reopened.fit_centroid_rabitq(2, data); },
               "loaded index must not refit codebook");
    }

    {
        // A pre-fit instance knows its target K and must reject a different
        // persisted codebook even when the remaining HIX metadata is equal.
        UnifiedIndex wrong_k(meta);
        wrong_k.fit_centroid_rabitq(3, data);
        reject([&] { wrong_k.require_compatible_index(path); },
               "preflight accepted wrong centroid K");
        reject([&] { (void)wrong_k.loadIndex(path, true); },
               "load accepted wrong centroid K");
    }

    {
        UnifiedIndex wrong_mode(make_meta(D, OptBinMode::RABITQ));
        reject([&] { wrong_mode.require_compatible_index(path); },
               "legacy RBQ1 reader accepted learned-centroid HIX");
        reject([&] { (void)wrong_mode.loadIndex(path, true); },
               "legacy RBQ1 reader loaded learned-centroid HIX");
    }

    {
        // Corrupt CRP2 header without altering the fixed-size HIX meta.
        const std::string corrupt = "centroid_rabitq_corrupt.hix";
        fs::copy_file(path, corrupt, fs::copy_options::overwrite_existing);
        std::streamoff params_at = -1;
        {
            std::ifstream in(corrupt, std::ios::binary);
            UnifiedIndexMeta on_disk;
            require(on_disk.load(in), "cannot locate HIX quantization params");
            params_at = static_cast<std::streamoff>(in.tellg());
        }
        require(params_at >= 0, "invalid params position");
        {
            std::fstream f(corrupt, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(params_at);
            const uint32_t bad_magic = 0;
            f.write(reinterpret_cast<const char*>(&bad_magic), sizeof(bad_magic));
            require(bool(f), "cannot write corrupt test header");
        }
        UnifiedIndex reader(meta);
        reject([&] { reader.require_compatible_index(corrupt); },
               "preflight accepted corrupt CRP2 parameter header");
        reject([&] { (void)reader.loadIndex(corrupt, true); },
               "loader accepted corrupt CRP2 parameter header");
        fs::remove(corrupt);
    }

    {
        // Clearing a corpus invalidates its old trained codebook. A subsequent
        // new corpus must explicitly refit before adding any stored codes.
        UnifiedIndex reset(meta);
        reset.fit_centroid_rabitq(2, data);
        reset.addPoint(data[0].data(), 0);
        reset.clear();
        reject([&] { reset.addPoint(data[0].data(), 0); },
               "clear must invalidate learned-centroid codebook");
        reset.fit_centroid_rabitq(1, data);
        reset.addPoint(data[0].data(), 0);
        require(reset.getCurrentElementCount() == 1,
                "refit after explicit clear cannot build a fresh graph");
    }

    fs::remove(path);
}
