#pragma once

#include "Logger.hpp"

#include <hnswlib/hnswlib.h>
#include <vector>
#include <cstring>
#include <numeric>
#include <cmath>
#include <memory>
#include <unordered_map>
#include <fstream>
#include <algorithm>
#include <cassert>
#include <queue>
#include <functional>
#include <string_view>
#include <stdexcept>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "LSMVectorStorage.h"
#include "Util.hpp"
#include "IO.hpp"
#include "hf_mapper.hpp"
#include "HnswConfig.hpp"
#include "metafilter.hpp"

#ifndef DELAY_ALLOC
#define DELAY_ALLOC  1
#endif

namespace hnswlib {


// This is to encapsulate what index
struct  TargetName {
   TargetName() : id(0) {;}
   TargetName(const std::string &filename, int _id = 0) : name(filename), id(_id) {;}
   std::string name; // For the file to read
   int         id; // For the filter

   operator std::string() const { return name; }
   operator int() const         { return id;   }

   TargetName& operator =(const TargetName& target) {
      name = target.name;
      id   = target.id;
      return *this;
   }

   friend std::string operator+(const TargetName& target, const std::string& other) {
      return target.name + other;
   }

  friend std::ostream& operator<<(std::ostream& os, const TargetName& target) {
    if (target.id == 0) os <<  target.name;
    else os << target.name << "(" << target.id << ")";
    return os;
  }

} ;



//enum class Metric { L1 = 0, L2 = 1, IP = 2, Cosine = 3 };

// Conversion to and from string names
std::string metric_to_string(Metric m);
std::optional<Metric> string_to_metric(const std::string& s);

// Quantization Mode conversions to and from string names
std::optional<QuantMode>  string_to_quantzation(const std::string &s);
std::string quantization_to_string(QuantMode mode);

std::optional<OptBinMode>  string_to_bin_mode(const std::string& s);
std::string bin_mode_to_string(OptBinMode mode);


StorageType string_to_storage_type(const std::string& s);
std::string storage_type_to_string(StorageType type) ;

enum class SimdKind { NONE = 0, AVX2, AVX512, NEON, SVE };
// AVX2:
// Intel Haswell processors (Q2 2013) and newer, except models branded as
// Celeron and Pentium. Celeron and Pentium branded processors starting with
// Tiger Lake (Q3 2020) and newer.
//
// Most modern AMD processors, including AMD's Ryzen and Zen-based CPUs,
// support AVX2 instructions. This means processors like the Ryzen 2000,
// 3000, 5000, and 7000 series, as well as newer generations like Ryzen
// 9000, all have AVX2 support. 

// AVX512:
// Intel processors that support AVX-512 include the Xeon Phi x200 (Knights Landing)
// (first implementation), Xeon Scalable processors (Skylake, Cascade Lake, Cooper Lake,
// Ice Lake, and Rocket Lake), 11th Gen Core processors (Rocket Lake, LGA1200 and
// certain laptop chips like Tiger Lake), and Core X-series processors. Conversely,
// newer 12th, 13th, and 14th Gen Core processors have AVX-512 disabled by default.  
//
// AMD processors with the Zen 4 and newer architectures support AVX-512. This includes
// server-grade processors like the 4th Gen EPYC "Genoa" and client/desktop processors
// like the Ryzen 7000 series and newer (e.g., Ryzen 9 9950X). 

// NEON:
// Most ARM processors support NEON. ARM processors that do not support NEON include
// those with an architecture older than ARMv7, and some ARMv7 Cortex-A series processors
// that had NEON as an optional feature. This includes many older single-board computers
// like the Raspberry Pi 1 and Zero, which use ARMv6 architecture. 

// SVE:
// ARM processors that support SVE include the Fujitsu A64FX, AWS Graviton3, and ARM's
// Neoverse N2 and Cortex-A710 cores, which implement SVE or SVE2 extensions to the
// Armv8-A architecture. However, availability depends on the specific CPU, the
// implementation by the chip vendor (such as Qualcomm, which disables SVE on some of
// its processors), and even the specific Linux kernel being used on a device. 
SimdKind detect_simd();

// ============================================
// UNIFIED INDEX META HEADER 
// ============================================
struct UnifiedIndexMeta {
friend class UnifiedIndex;
    size_t dim_    = 0;
    size_t max_elements_ = 0;
    Metric metric_ = Metric::L2;

    // NOTE: We no longer need to keep track here of count_ since
    // we moved to delayed allocation amd can read the HNSW index
    // itself to decide how many elments we need (when readOnly).!

    // Can't use string since we need to know the size always for peek
    char identifier_[HFModelMap::MAX_MODEL_ID_LENGTH] = {} ; // This is generally the model name

    // Memory overhead:
    // Each label set stores just sizeof(labeltype) per label:
    // 10000 labels × 4 bytes = 40 KB per delta
    // 10 deltas = 400 KB total
    size_t flush_threshold_ =100000;

    QuantMode quantization_ = QuantMode::NONE;
    OptBinMode bin_mode_ = OptBinMode::STANDARD;
    StorageType storage_type_ = StorageType::FLOAT32;

    // Preperation for support of "Russian Dolls" search
    uint32_t matryoshka_dim_ = 0; // 0 means "Use full dim_"


    bool   enable_rescoring_ = false; // Only effects quantized metrics
    bool   normalize_ = false; // Use normalized vectors, Always true for Cosine

    VectorStorageMode storage_mode_ = VectorStorageMode::MEMORY_MAPPED;

    /* Don't really need these as they are stored in the HNSW index */
    size_t M_ = 16;
    size_t ef_construction_ = 200;
    size_t ef_ = 10;

    bool quantizer_fitted_ = false;


    static size_t size() { return sizeof(UnifiedIndexMeta); }

    void print() const {
      std::cerr << "bin_mode = " << bin_mode_to_string(bin_mode_) << std::endl;
      std::cerr << "quantization = " << quantization_to_string(quantization_) << std::endl;
      std::cerr << "storage_type = " << storage_type_to_string(storage_type_) << std::endl;
      std::cerr << "matryoshka_dim_ = " << matryoshka_dim_ << std::endl;
    }

    UnifiedIndexMeta() { ;}
    UnifiedIndexMeta(size_t dim, const HnswConfig &cfg) : dim_(dim) {
       max_elements_    = cfg.max_elements;
       M_               = cfg.M;
       ef_construction_ = cfg.ef_construction;
       ef_              = cfg.ef_search;

       metric_          = cfg.metric();
       quantization_    = cfg.quantization();
       bin_mode_        = cfg.mode();
       enable_rescoring_= cfg.enable_rescoring();
       storage_type_    = cfg.storage_type();
       matryoshka_dim_  = cfg.matryoshka_dim;
       quantizer_fitted_= false;

       setIdentifer(cfg.model_name);

       // cfg.print();
    }
    UnifiedIndexMeta(size_t dim, size_t max_elements,
	Metric metric = Metric::L2,
	QuantMode quantization = QuantMode::NONE,
	OptBinMode bin_mode = OptBinMode::STANDARD,
        StorageType storage_type = StorageType::FLOAT32,
	bool enable_rescoring = false,
	size_t M = 16,
	size_t ef_construction = 200, size_t matryoshka_dim = 0) :
	dim_(dim), max_elements_(max_elements), metric_(metric),
	quantization_(quantization), bin_mode_(bin_mode),
	storage_type_(storage_type), enable_rescoring_(enable_rescoring),
        M_(M), ef_construction_(ef_construction), matryoshka_dim_((uint32_t)matryoshka_dim) {;}

    UnifiedIndexMeta& operator = (const UnifiedIndexMeta& other) {
        std::memcpy(identifier_, other.identifier_, sizeof(identifier_));
	dim_    = other.dim_ ;
	max_elements_ = other.max_elements_;
	metric_ = other.metric_;
	quantization_ = other.quantization_;
	bin_mode_ = other.bin_mode_;
	enable_rescoring_ = other.enable_rescoring_;
	normalize_ = other.normalize_;
	M_ = other.M_;
	ef_construction_ = other.ef_construction_;
	ef_ = other.ef_;
	quantizer_fitted_ = other.quantizer_fitted_;
	storage_type_ = other.storage_type_;
	matryoshka_dim_ = other.matryoshka_dim_;

	return *this;
    }

    // Fixed-size on-disk identifier; never assume a foreign buffer is terminated.
    std::string identifier() const {
        const char* end = static_cast<const char*>(
            std::memchr(identifier_, '\0', sizeof(identifier_)));
        return std::string(identifier_, end ? end : identifier_ + sizeof(identifier_));
    }

    // Used to compare shard signatures; capacity and search-ef may differ.
    inline bool operator == (const UnifiedIndexMeta& other) const {
        return dim_ == other.dim_ &&
               metric_ == other.metric_ &&
               quantization_ == other.quantization_ &&
               bin_mode_ == other.bin_mode_ &&
               normalize_ == other.normalize_ &&
               enable_rescoring_ == other.enable_rescoring_ &&
               storage_type_ == other.storage_type_ &&
               matryoshka_dim_ == other.matryoshka_dim_ &&
               identifier() == other.identifier();
    }

    void setIdentifer(std::string_view name) {
        if (name.size() >= sizeof(identifier_))
            throw std::invalid_argument("Model identifier exceeds the HIX fixed-width limit");
        if (name.find('\0') != std::string_view::npos)
            throw std::invalid_argument("Model identifier contains an embedded NUL");
        std::memset(identifier_, 0, sizeof(identifier_));
        if (!name.empty()) std::memcpy(identifier_, name.data(), name.size());
    }

    bool save(std::ofstream &out) const {
	if (!out.good()) return false;
	// Write header: magic number, metric type, rescoring flag
	writeBinaryPOD(out, magic_);
	writeBinaryPOD(out, version_);
        out.write(identifier_, sizeof(identifier_));

	writeBinaryPOD(out, metric_);
	writeBinaryPOD(out, dim_);
	writeBinaryPOD(out, normalize_);
	writeBinaryPOD(out, enable_rescoring_);
	writeBinaryPOD(out, quantization_);
	writeBinaryPOD(out, bin_mode_);
	writeBinaryPOD(out, storage_type_);
	writeBinaryPOD(out, quantizer_fitted_);

	//
        writeBinaryPOD(out, matryoshka_dim_);

       // Redundant elements (also in HNSW index
	writeBinaryPOD(out, M_);
	writeBinaryPOD(out, ef_construction_);
	writeBinaryPOD(out, ef_);
	writeBinaryPOD(out, max_elements_);

       return out.good();
    }


    bool load(std::ifstream &input) {
        if (!input.good()) return false;
        static_assert(sizeof(bool) == 1, "HIX serializes one-byte booleans");
        const auto read_boolean = [&](bool& output, const char* field) {
            uint8_t byte = 0;
            if (!input.read(reinterpret_cast<char*>(&byte), sizeof(byte)))
                throw std::runtime_error(std::string("Truncated HIX boolean: ") + field);
            if (byte > 1)
                throw std::runtime_error(std::string("Invalid HIX boolean: ") + field);
            output = (byte == 1);
        };

        uint32_t saved_magic = 0;
        readBinaryPOD(input, saved_magic);
        if (!input) return false;
	if (saved_magic != magic_) {
         throw std::runtime_error("Invalid index file: bad magic number");
         return false; // We stop here since its not an index!
	}
        uint8_t saved_version = 0;
        readBinaryPOD(input, saved_version);
        if (!input) return false;
	if (saved_version != version_) {
           if (saved_version > version_) 
	      throw std::runtime_error("Newer format index file: upgrade this software.!");
	   else
	      throw std::runtime_error("Obsolete format index file: re-index!");
           return false; // We stop here since its the wrong version!
	}
        char id[sizeof(identifier_)];
        if (!input.read(id, sizeof(id))) return false;
        if (!std::memchr(id, '\0', sizeof(id)))
            throw std::runtime_error("Invalid HIX model identifier: missing NUL terminator");
        std::memcpy(identifier_, id, sizeof(id));

	readBinaryPOD(input, metric_);
	readBinaryPOD(input, dim_);
        read_boolean(normalize_, "normalize");
        read_boolean(enable_rescoring_, "rescore");
	readBinaryPOD(input, quantization_);
	readBinaryPOD(input, bin_mode_);
        readBinaryPOD(input, storage_type_);
        read_boolean(quantizer_fitted_, "quantizer fitted");
	//
        readBinaryPOD(input, matryoshka_dim_);

       // Redundant elements
	readBinaryPOD(input, M_);
	readBinaryPOD(input, ef_construction_);
	readBinaryPOD(input, ef_);
	readBinaryPOD(input, max_elements_);
       if (!input.good()) return false;
       if (dim_ == 0 || max_elements_ == 0 || matryoshka_dim_ > dim_)
           throw std::runtime_error("Invalid HIX dimension, capacity, or Matryoshka bounds");
       switch (metric_) {
           case Metric::L1:
           case Metric::L2:
           case Metric::IP:
           case Metric::Cosine: break;
           default: throw std::runtime_error("Invalid HIX metric");
       }
       return true;
    }


private:
    inline static constexpr uint32_t magic_  = sizeof(size_t) == sizeof(uint64_t) ?  0x484E5357 : 0x57534E48;
    // V4 introduces a distinct RaBitQ payload, an asymmetric query codec,
    // and remaps the former residual-binary quantization modes.
    // V3 indexes must be rebuilt; the loader rejects incompatible versions.
    inline static constexpr uint8_t version_ = 4;
};


// Look-ahread to get the identifier from an index
// The identifier is typically the name of the embedding model used.
inline std::optional<std::string> get_index_identifier(const std::string filepath) {
    std::ifstream input(filepath, std::ios::binary);
    if (!input) return std::nullopt;
    try {
        UnifiedIndexMeta header;
        if (header.load(input)) return header.identifier();
    } catch (const std::exception&) {
        // This is a probe, not a model-backed load. Bad/truncated HIX files
        // must never turn arbitrary bytes into a purported model identity.
    }
    return std::nullopt;
}


// MOVE THIS LATER TO Util.hpp !!!!!!
inline std::optional<std::string> get_model(const std::string indexPath, const std::string searchPath)
{
    auto name = get_index_identifier(indexPath);
    if (name) {
        auto model = find_ggml_model(*name, searchPath);
	if (model.second != GGML_TYPE::UNKNOWN)
          return model.first;
    }
    return std::nullopt;
}




// Peek at the index file to get element count and max_elements
std::pair<size_t, size_t> peek_index_elements(std::istream& ifs);

// Look at a stored index file and fetch its
// <curent_element_count, max_elements>
std::pair<size_t, size_t> peek_index_elements(const std::string path);

//void normalize_l2(float* vec, size_t dim);
//void normalize_l2_batch(std::vector<std::vector<float>>& embeddings);

// ============================================
// UNIFIED INDEX (supports all metrics)
// ============================================


class UnifiedIndex {
private:
    std::string pathname_;
    size_t additions_since_flush_ = 0;
    size_t changes_since_save_ = 0;
    size_t &flush_threshold_ = meta_.flush_threshold_;

    UnifiedIndexMeta meta_;
    Metric &metric_ = meta_.metric_;
    size_t &dim_ = meta_.dim_;
    bool &enable_rescoring_ = meta_.enable_rescoring_;
    bool &normalize_ = meta_.normalize_;
    QuantMode &quantization_ = meta_.quantization_;
    OptBinMode &bin_mode_ = meta_.bin_mode_;
    StorageType &storage_type_ = meta_.storage_type_;
    bool   &quantizer_fitted_ = meta_.quantizer_fitted_;
    // 
    size_t &max_elements_ = meta_.max_elements_;
    size_t &M_ = meta_.M_;
    size_t &ef_construction_ = meta_.ef_construction_;
    size_t &ef_ = meta_.ef_;

    VectorStorageMode &storage_mode_ = meta_.storage_mode_;
    LSMVectorStorage vector_storage_;

    // meta.print(); // DEBUG 
    
    // Learned-centroid RaBitQ K belongs to the CRP2 codebook, not the fixed
    // HIX v4 header. It is discovered before graph allocation on reopen.
    size_t rabitq_centroid_count_ = 0;
    std::unique_ptr<HierarchicalNSW<float>> index_;
    std::unique_ptr<SpaceInterface<float>> space_;

    // set the identifier name
    bool set_identifier(const std::string& identifier) {
      if (identifier.length() < HFModelMap::MAX_MODEL_ID_LENGTH) {
        meta_.setIdentifer(identifier);
        return true;
      }
      HNSWERR << "Identifier length overflow > " << HFModelMap::MAX_MODEL_ID_LENGTH << "\n";
      return false;
    }

    // std::unordered_map<labeltype, std::vector<float>> original_vectors_;
    
    void create_space();
    void create_index();

    void create_float_space();
    void create_quantized_space();

    // Reject model, dimensions, and vector-space mismatches before graph allocation.
    void require_compatible_metadata(const UnifiedIndexMeta& saved,
                                     const std::string& path) const;

    void addPoint_internal(const float* data, labeltype label);

    double query_similarity_scale(const uint8_t* query) const;
    bool rescore_distance(const float* query, labeltype label, float* distance) const;

    std::priority_queue<std::pair<float, labeltype>> searchKnn_internal(
        const float* query, size_t k, size_t ef, BaseFilterFunctor* isIdAllowed, bool use_rescoring);

    std::vector<std::pair<float, labeltype>> searchKnnCloserFirst_internal(
	const float* query, size_t k, size_t ef, BaseFilterFunctor* isIdAllowed, bool use_rescoring) const;

    
    // static float cosine_similarity(const float* a, const float* b, size_t dim);
    // static float l2_distance(const float* a, const float* b, size_t dim);

public:

  std::string storage_name() const {
    return storage_type_to_string(storage_type_);
  }

   void* get_raw_data(labeltype label) const;
   // Owned, byte-exact quantized payload (not the surrounding HNSW row).
   // Throws for missing/deleted labels; caller must validate codec identity
   // before reinserting the bytes into another graph.
   std::vector<uint8_t> copy_packed_record(labeltype label) const;
   // Zero-requantization transfer for deterministic PASS encodings only.
   // The destination owns its labels; source labels never become HNSW IDs.
   void add_compatible_packed_record(const UnifiedIndex& source,
                                     labeltype source_label, labeltype destination_label);

   inline size_t get_data_size() {
       if (space_) return space_->get_data_size();
       return 0;
    } 
    const std::string get_identifier() const {
      return meta_.identifier();
    }

    void markDelete(labeltype label) {
       if (index_) {
           index_->markDelete(label);
           ++changes_since_save_;
       }
    }
 
    void unmarkDelete(labeltype label) {
       if (index_) {
           index_->unmarkDelete(label);
           ++changes_since_save_;
       }
    }

    void rawAddPoint(const void* data, labeltype label) {
       if (!index_) create_index();
       index_->addPoint(data, label);
       ++changes_since_save_;
    }


    size_t updateDeletedElements(std::function<bool(labeltype)> isDeleted) {
       if (index_) {
           const size_t changed = index_->updateDeletedElements(isDeleted);
           if (changed) ++changes_since_save_;
           return changed;
       }
       return 0; // No index so nothing to delete....
    }


#if defined(DELAY_ALLOC) && DELAY_ALLOC == 1
   UnifiedIndex(const UnifiedIndexMeta& meta);
#endif

   UnifiedIndex(size_t dim, size_t max_elements, 
	const std::string& specification, bool enable_rescoring = false,
        size_t M = 16, size_t ef_construction = 200, size_t flush_threshold = 10000);


    UnifiedIndex(size_t dim, size_t max_elements, Metric metric = Metric::L2,
                 QuantMode quantization = QuantMode::NONE,
                 OptBinMode bin_mode = OptBinMode::STANDARD,
                 bool enable_rescoring = false,
                 size_t M = 16, size_t ef_construction = 200,
                 size_t flush_threshold = 10000);

    void fit(const std::vector<std::vector<float>>& sample_embeddings);
    // Build-time-only: must be called before the first graph insertion.
    // Fixed K/centers are then saved inside the distinct RaBitQCentroid HIX.
    void fit_centroid_rabitq(size_t k,
              const std::vector<std::vector<float>>& corpus_samples);
    void addPoint(const float* data, labeltype label);
    
    // We don't want to use searchKnn but the CloserFirst variant!
    std::priority_queue<std::pair<float, labeltype>> searchKnn(
        const float* query, size_t k, bool use_rescoring = false);
    std::priority_queue<std::pair<float, labeltype>> searchKnnWithEf(
        const float* query, size_t k, size_t ef, bool use_rescoring = false);

    std::vector<std::pair<float, labeltype>> searchWithStopCondition(
        const float* query, float epsilon, size_t min_cand, size_t max_cand,
	BaseFilterFunctor* isIdAllowed = nullptr);

    std::vector<std::pair<float, labeltype>>
        searchKnnCloserFirst(const float* query, size_t k, bool use_rescoring) const;

    std::vector<std::pair<float, labeltype>>
        searchKnnCloserFirst(const float* query, size_t k,
        BaseFilterFunctor* isIdAllowed = nullptr, bool use_rescoring = false) const;

    std::vector<std::pair<float, labeltype>> searchKnnCloserFirstWithEf(
        const float* query, size_t k, size_t ef,
        BaseFilterFunctor* isIdAllowed = nullptr, bool use_rescoring = false) const;

    std::vector<std::pair<float, labeltype>> apply_rescoring( const float* query,
	const std::vector<std::pair<float, labeltype>>& candidates) const;
    
    void setEf(size_t ef);
    size_t getCurrentElementCount() const;

    inline void        set_filepath(const std::string& path) {
        pathname_ = path;
        vector_storage_.set_basename(path);
    }
    inline std::string get_filepath() const                  { return pathname_; }


    bool save();
    bool saveIndex(const std::string& path);
    bool load(bool SearchOnly = false);
    bool loadIndex(const std::string& path, bool SearchOnly = false, size_t requested_capacity = 0);
    // Header-only preflight for deferred writers; does not allocate/load HNSW.
    void require_compatible_index(const std::string& path) const;

    static bool index_available(const std::string& path) {
      auto length = file_size(path);
      if (length > 0 && length > UnifiedIndexMeta::size()) {
#if 1 /* Just test that its at least "large enough" */
         return true;
#else /* Deeper test */
         std::ifstream ifs(filepath, std::ios::binary);
         if (ifs && ifs.good()) {
            // read magic
            uint32_t saved_magic;
            readBinaryPOD(ifs, saved_magic);
            if (saved_magic == UnifiedIndexMeta::magic_) 
              return true;
          }
#endif
      }
      return false;
    }

    bool flush();
    // Adjust the next graph allocation (or grow a resident graph).
    void reserve_capacity(size_t capacity);
    // Save to path and release only the HNSW graph, retaining metadata.
    bool flush_and_release(const std::string& path);
    bool has_graph() const { return static_cast<bool>(index_); }

    // Get vector for rescoring
    const float* getOriginalVector(labeltype label) const;
    void printStats() const; // Only relevant with LSM VectorStorage

    void clear(); // This removes all elements leaving it empty.
    // How many elements? 
    inline size_t size() const { if (index_) return index_->cur_element_count; return 0; }

    size_t bytes_per_vector() const;

    inline size_t bytes_per_index() const { return bytes_per_vector() * max_elements_; }

    inline bool empty() const { return size() == 0; }
    
    inline Metric get_metric() const { return metric_; }
    inline size_t get_dim() const { return dim_; }
    inline bool is_rescoring_enabled() const { return enable_rescoring_; }
    inline const UnifiedIndexMeta& get_meta() const { return meta_; }

    inline bool is_quantized() const {
	return quantization_ != QuantMode::NONE ||
		(bin_mode_ == OptBinMode::PASS && storage_type_ != StorageType::FLOAT32 ); // Added 25.01 for pass through
    }

    inline bool is_binary() { return  (quantization_ == QuantMode::BIN1); };
    inline bool is_ternary() { return (quantization_ == QuantMode::INT158); };
    inline bool is_nibble()  { return  (quantization_ == QuantMode::INT4); };

    float score_from_dist(float dist) const;

    // Knn Closer first returns a pair already sorted
    static inline std::vector<std::pair<float, size_t>>
    sort_best_first(std::vector<std::pair<float, size_t>> &res_vector) {
        return res_vector; // already sorted
    }

    // The standard Knn returns a priorty queue 
    static inline std::vector<std::pair<float, size_t>>
    sort_best_first(const std::priority_queue<std::pair<float,size_t>>& pq) {
        auto tmp = pq;
        std::vector<std::pair<float,size_t>> out;
        out.reserve(tmp.size());
        while (!tmp.empty()) {
            out.push_back(tmp.top());
            tmp.pop();
        }
        std::reverse(out.begin(), out.end());
        return out;
    }

};

} // namespace hnswlib
