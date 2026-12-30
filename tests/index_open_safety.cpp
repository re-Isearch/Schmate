#include "BertIndexManager.hpp"
#include "SentenceStore.hpp"
#include "VectorDiscovery.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using namespace hnswlib;

static void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "index open regression: " << message << '\n';
        std::exit(1);
    }
}

struct TestEmbedder : SBertGGML {
    TestEmbedder() : SBertGGML(size_t(2)) {
        name = "test-index-opening";
        arch = "bert";
    }
    std::vector<float> encode_text(const std::string&, bool = false) override {
        return {1.0f, 0.0f};
    }
    std::vector<std::vector<float>> encode_batch(
        const std::vector<std::string>& texts, bool = false) override {
        return std::vector<std::vector<float>>(texts.size(), {1.0f, 0.0f});
    }
};

static std::string contents(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

int main() {
    namespace fs = std::filesystem;
    const auto original = fs::current_path();
    auto temp = (original / "index-open-XXXXXX").string();
    require(::mkdtemp(temp.data()) != nullptr, "cannot create temporary directory");
    fs::current_path(temp);

    TestEmbedder embedder;
    HnswConfig config;
    config.max_elements = 16;
    config.M = 4;
    config.ef_construction = 40;
    config.max_tokens_per_chunk = 16;
    config.flush_threshold = 10000;
    config.lock_on_append = false;

    // A genuinely new index has no backing text yet, and must be creatable.
    {
        BertIndex index(embedder, config, "original");
        require(fs::exists("original.txt"), "virgin index failed to create text store");
        index.append("This is an indexed sentence", 101);
        index.flush();
    }
    require(fs::exists("original.hix") && fs::exists("original.obn"),
            "populated index did not persist graph and offsets");

    // Persisted metadata overrides a conflicting creation template before
    // constructing a model-backed manager.
    {
        auto defaults=config;
        defaults.M=0;
        defaults.set_metric(Metric::L2);
        defaults.model_name="another-model";
        const auto fresh=schmate::discover_vector_index("virgin",defaults);
        require(fresh.backend==schmate::VectorBackend::None && fresh.config.M==0,
                "virgin creation defaults lost");
        auto saved=schmate::discover_vector_index("original",defaults);
        require(saved.backend==schmate::VectorBackend::HNSW &&
                saved.config.M==4 && saved.config.metric()==config.metric() &&
                saved.config.model_name==embedder.model_name() &&
                saved.dimension==2,"HIX discovery did not override defaults");
        {
            BertIndexManager reader(embedder,saved.config,1,true);
            require(reader.get("original") && !reader.get("original")->is_hare(),
                    "discovered HIX did not reopen");
        }
        {
            BertIndexManager writer(embedder,saved.config,1,false);
            writer.append("original","Append after changing creation defaults",102);
            writer.flush("original");
        }
        require(fs::exists("original.hix") && !fs::exists("original.hare"),
                "HIX append changed backend");
        {
            BertIndexManager reader(embedder,saved.config,1,true);
            require(reader.knn("original","sentence",2).size()==2,
                    "HIX append after discovery lost a row");
        }
        fs::create_directory("original.hare");
        bool rejected=false;
        try { (void)schmate::discover_vector_index("original",defaults); }
        catch (const std::exception&) { rejected=true; }
        require(rejected,"mixed namespace admitted");
        fs::remove("original.hare");
        fs::copy_file("original.hix","orphan_s2.hix");
        fs::copy_file("original.obn","orphan_s2.obn");
        rejected=false;
        try { (void)schmate::discover_vector_index("orphan",defaults); }
        catch (const std::exception&) { rejected=true; }
        require(rejected,"gapped HIX discovered as virgin");
    }

    // Make a disposable copy with a populated HIX/OBN but no source storage.
    fs::copy_file("original.hix", "broken.hix");
    fs::copy_file("original.obn", "broken.obn");
    const auto original_hix = contents("broken.hix");
    const auto original_obn = contents("broken.obn");
    require(!fs::exists("broken.txt"), "broken test fixture has unexpected store");

    // A failed switch must not poison the manager or create a missing .txt.
    {
        BertIndexManager manager(embedder, config);
        manager.getOrCreate("original");
        bool rejected = false;
        try {
            manager.getOrCreate("broken");
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "populated index without source must be rejected");
        require(!fs::exists("broken.txt"),
                "failed index open created the missing source store");
        require(contents("broken.hix") == original_hix &&
                contents("broken.obn") == original_obn,
                "failed index open changed persisted index files");

        require(manager.shard_count("original") == 1,
                "previous index became unavailable after failed switch");
        manager.getOrCreate("foo");
        require(fs::exists("foo.txt"), "new index after failure was not creatable");
        manager.append("foo", "Brand new standalone content", 103);
    }

    // Legacy empty offset files may exist without a graph or text file.
    {
        OffsetFile empty("empty.obn", 16);
        require(!empty.has_entries(), "unused offsets not virgin");
    }
    require(!fs::exists("empty.hix") && !fs::exists("empty.txt"),
            "empty test fixture already has content");
    {
        BertIndex empty(embedder, config, "empty");
        require(fs::exists("empty.txt"),
                "unpopulated offset sidecar incorrectly blocked a new index");
    }

    fs::current_path(original);
    fs::remove_all(temp);
    std::cout << "Index opening regressions passed\n";
}
