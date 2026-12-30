#define DELAY_ALLOC  1

#include "unified_hnsw.hpp"
#include <hnswlib/cosine_similarity.h>
#include <hnswlib/l2_distance.h>

#ifdef __ARM_FEATURE_SVE
# include "arm_sve_suport.hpp"
#endif

#define LSMVECTORSTORAGE 1

/*

Our HNSW design assumes that each index contains fewer than 10 million vectors. Recall that each index represents only the contents of a specific field or path, and that a single document may contain many such fields.
In the worst-case scenario—such as a large textual document where each sentence (including headings) is embedded separately—the total number of sentences effectively corresponds to the entire document. Even in this case, 10 million sentences correspond to approximately 170–210 million words. For our target use cases, this capacity is more than sufficient. Assuming an average of 600 words per document, this supports 280K+ documents per index.
Additionally, we support sharding, allowing this capacity to scale easily to millions of documents per index while maintaining strong performance.
More generally, documents rarely provide complete coverage for a given field. As a result, the practical capacity of an index is typically significantly larger than this worst-case estimate.

*/

namespace hnswlib {

// ============================================================================
// Utility Functions
// ============================================================================
SimdKind detect_simd() {
#ifdef __AVX512F__
    if (AVX512Capable()) return SimdKind::AVX512;
#endif
#if defined(__AVX2__)
    if (AVXCapable()) return SimdKind::AVX2;
#endif
#if defined(__ARM_FEATURE_SVE)
    if (has_sve_runtime()) return SimdKind::SVE;
#endif
#if defined(__ARM_NEON)
    return SimdKind::NEON;
#endif
    return SimdKind::NONE;
}



// ============================================================================
// UnifiedIndex Implementation - Helper Functions
// ============================================================================

void UnifiedIndex::create_space() {
    if (dim_ == 0) {
       space_.reset();
       throw std::runtime_error("Zero (0) dimension vector space specified!!!!");
       return; // This is evil
    }

    if (is_quantized()) {
        create_quantized_space();
    } else {
        create_float_space();
    }

}

void UnifiedIndex::create_float_space() {
    switch (metric_) {
        case Metric::L1:
           space_ = std::make_unique<hnswlib::L1Space>(dim_);
           break;
        case Metric::L2:
            space_ = std::make_unique<hnswlib::L2Space>(dim_);
            break;
        case Metric::Cosine:
            normalize_ = true;
        case Metric::IP:
            space_ = std::make_unique<hnswlib::InnerProductSpace>(dim_);
            break;
    }
}

void UnifiedIndex::create_quantized_space() {
    if (bin_mode_ == OptBinMode::RABITQ_CENTROID) {
        if (quantization_ != QuantMode::BIN1 ||
            storage_type_ != StorageType::BIN1 || metric_ != Metric::L2)
            throw std::invalid_argument(
                "Learned-centroid RaBitQ requires L2/BIN1 storage");
        if (!rabitq_centroid_count_)
            throw std::logic_error(
                "Learned-centroid RaBitQ requires fit_centroid_rabitq(K, samples) before indexing");
        space_ = std::make_unique<SpaceCentroidRaBitQ>(
            dim_, rabitq_centroid_count_);
        return;
    }
    if (bin_mode_ == OptBinMode::RABITQ ||
        bin_mode_ == OptBinMode::RABITQ_EXTENDED) {
        if (quantization_ != QuantMode::BIN1)
            throw std::invalid_argument("RaBitQ requires BIN1 quantization");
        if (metric_ != Metric::L2 && metric_ != Metric::IP &&
            metric_ != Metric::Cosine)
            throw std::invalid_argument("RaBitQ supports L2, IP or cosine");
        if (metric_ == Metric::Cosine) normalize_ = true;
        const bool ip = metric_ == Metric::IP || metric_ == Metric::Cosine;
        if (bin_mode_ == OptBinMode::RABITQ_EXTENDED)
            space_ = std::make_unique<SpaceRaBitQExtended>(dim_, ip);
        else
            space_ = std::make_unique<SpaceRaBitQ>(dim_, ip);
        return;
    }
    switch (metric_) {
        case Metric::L1:
           throw std::runtime_error ("L1 Space Quantization is NOT SUPPORTED!");
           break;
        case Metric::L2:
	   space_ = std::make_unique<hnswlib::SpaceQuantized<float>>(dim_, storage_type_,
		quantization_, bin_mode_);
           break;
        case Metric::Cosine:
           normalize_ = true;
        case Metric::IP:
           space_ = std::make_unique<hnswlib::SpaceQuantizedIP<float>>(dim_, storage_type_,
		quantization_, bin_mode_);
           break;
    }

}

void UnifiedIndex::create_index() {
    if (!M_) throw std::invalid_argument("M=0 selects HARE, not an HNSW graph");
    if (!space_) create_space();
    index_ = std::make_unique<HierarchicalNSW<float>>( space_.get(), max_elements_, M_, ef_construction_);
}


// ============================================================================
// UnifiedIndex Implementation - Constructor
// ============================================================================


#if DELAY_ALLOC == 1
UnifiedIndex::UnifiedIndex(const UnifiedIndexMeta& meta) : meta_(meta) {
  if (!M_) throw std::invalid_argument("M=0 selects HARE, not an HNSW graph");
  normalize_ =  (metric_ == Metric::Cosine);
  vector_storage_.set_dim(dim_);
  vector_storage_.set_storage_mode(storage_mode_);

#if 0
  // XXXX DEBUG
  meta_.print(); 
#endif

}
#endif

UnifiedIndex::UnifiedIndex(size_t dim, size_t max_elements, 
     const std::string& specification, bool enable_rescoring,
     size_t M, size_t ef_construction, size_t flush_threshold)
{
    SpecificationString spec (specification);
    dim_ = dim;
    max_elements_ = max_elements;
    metric_ = spec.metric_;
    quantization_ = spec.quantization_;
    storage_type_ = spec.storage_type_;
    bin_mode_ = spec.mode_;
    enable_rescoring_ = enable_rescoring && (storage_mode_ != VectorStorageMode::DISABLED);

    if (!M) throw std::invalid_argument("M=0 selects HARE, not an HNSW graph");
    M_ = M;
    ef_construction_ = ef_construction;
    ef_ = 10;
    flush_threshold_ = flush_threshold;
    normalize_ = (metric_ == Metric::Cosine);
    vector_storage_.set_dim(dim_);
    vector_storage_.set_storage_mode(storage_mode_);
#if DELAY_ALLOC == 0
    create_index();
#endif

}

UnifiedIndex::UnifiedIndex(size_t dim, size_t max_elements, Metric metric,
    QuantMode quantization, OptBinMode bin_mode, bool enable_rescoring,
    size_t M, size_t ef_construction, size_t flush_threshold) {
    
    dim_ = dim;
    max_elements_ = max_elements;
    metric_ = metric;
    quantization_ = quantization;
    storage_type_ =  toStorageType( quantization_ );
    bin_mode_ = bin_mode;
    enable_rescoring_ = enable_rescoring && (storage_mode_ != VectorStorageMode::DISABLED);

    if (!M) throw std::invalid_argument("M=0 selects HARE, not an HNSW graph");
    M_ = M;
    ef_construction_ = ef_construction;
    ef_ = 10;

    flush_threshold_ = flush_threshold;
 
    normalize_ = (metric == Metric::Cosine);

    vector_storage_.set_dim(dim_);
    vector_storage_.set_storage_mode(storage_mode_);

#if DELAY_ALLOC == 0
    create_index();
#endif
}

// ============================================================================
// UnifiedIndex Implementation - Public Methods
// ============================================================================

void UnifiedIndex::fit(const std::vector<std::vector<float>>& sample_embeddings) {
    if (bin_mode_ == OptBinMode::RABITQ_CENTROID)
        throw std::logic_error(
            "Use fit_centroid_rabitq(K, corpus_samples) to select learned-centroid K");
    if (!space_) create_space(); 

  //// Train later when you have data
  // std::vector<std::vector<float>> samples = get_training_samples();
  // index->fit(samples);  // Now fully trained!

    if (quantization_ != QuantMode::NONE) {
        space_->fit(sample_embeddings);
        quantizer_fitted_ = true;
        ++changes_since_save_;
    }
}


// K and learned codebook are immutable for the lifetime of a live graph.
// The CRP2 parameter header, not the fixed HIX v4 metadata, persists K.
void UnifiedIndex::fit_centroid_rabitq(
    size_t k, const std::vector<std::vector<float>>& corpus_samples) {
    if (bin_mode_ != OptBinMode::RABITQ_CENTROID ||
        metric_ != Metric::L2 ||
        quantization_ != QuantMode::BIN1 ||
        storage_type_ != StorageType::BIN1)
        throw std::logic_error("fit_centroid_rabitq requires L2-BIN1-RaBitQCentroid");
    if (index_ || quantizer_fitted_ || changes_since_save_ || !pathname_.empty())
        throw std::logic_error(
            "Cannot train or change RaBitQ centroids after graph creation or persistence");
    rabitq_centroid_count_ = k;
    try {
        create_space();
        space_->fit(corpus_samples);
        quantizer_fitted_ = true;
        ++changes_since_save_;
    } catch (...) {
        space_.reset();
        rabitq_centroid_count_ = 0;
        throw;
    }
}

// NOTE: We now normalize here. When folded in we must
// remove the normalization for encode_text.
// TODO!!!!
void UnifiedIndex::addPoint(const float* data, labeltype label) {
    if (normalize_) {
        std::vector<float> normalized(data, data + dim_);
        normalize_l2(normalized.data(), dim_);
        addPoint_internal(normalized.data(), label);
    } else {
        addPoint_internal(data, label);
    }
}

void UnifiedIndex::addPoint_internal(const float* data, labeltype label) {
#if DELAY_ALLOC == 1
    // Make sure we have an index, create if needed
    if (!index_) create_index ();
#endif 

if (!index_) std::cerr << "INDEX IS NULL" << std::endl;

    if (is_quantized()) {
      // Need to quantise "
      std::vector<uint8_t> coded(space_->get_data_size());
// std::cerr << "Quantize" << std::endl;
      space_->quantize(data, coded.data());
// std::cerr << "Now ADD Point" << std::endl;
      index_->addPoint(coded.data(), label);
    } else {
      index_->addPoint(data, label);
   }

// std::cerr << "Point Added" << std::endl;

    if (enable_rescoring_) {
#if LSMVECTORSTORAGE
       vector_storage_.addPoint(label, data);
#else
        original_vectors_[label] = std::vector<float>(data, data + dim_);
#endif
    }
    ++changes_since_save_;
    if (++additions_since_flush_ > flush_threshold_ )
      flush();
}


void UnifiedIndex::reserve_capacity(size_t capacity) {
    capacity = std::max<size_t>(1, capacity);
    if (index_) {
        if (capacity > max_elements_) {
            index_->resizeIndex(capacity);
            max_elements_ = capacity;
        }
    } else {
        max_elements_ = capacity;
    }
}

bool UnifiedIndex::flush_and_release(const std::string& path) {
    if (index_ && !saveIndex(path)) return false;
    index_.reset();
    return true;
}

bool UnifiedIndex::flush() {
   if (changes_since_save_ == 0) return true;
   // Before a path is assigned, retain the dirty state for the first save.
   if (!pathname_.empty() && !saveIndex(pathname_)) return false;
   additions_since_flush_ = 0;
   return true;
}

// Get vector for rescoring
const float* UnifiedIndex::getOriginalVector(labeltype label) const {
    if (!enable_rescoring_) return nullptr;
#if LSMVECTORSTORAGE
    return vector_storage_.get_vector(label);
#else
    return original_vectors_[label].first;
#endif
}

bool UnifiedIndex::rescore_distance(const float* query, labeltype label, float* distance) const {
    if (!enable_rescoring_) return false;
    return vector_storage_.with_vector(label, [&](const float* data) {
        if (metric_ == Metric::Cosine) {
            *distance = 1.0f - hnswlib::cosine_similarity(query, data, dim_);
        } else if (metric_ == Metric::IP) {
            *distance = hnswlib::InnerProductDistance(query, data, &dim_);
        } else {
            const float l2 = hnswlib::l2_distance(query, data, dim_);
            *distance = l2 * l2; // Match HNSW's squared L2 metric.
        }
    });
}

/* Masking to handle multiple fields in a single HNSW index */
/* Example
    uint64_t user_id = 42;
    index.addPoint(vec.data(), make_label(user_id, x));

    IdFilter filter{42};
    BaseFilterFunctor* isIdAllowed = &filter;

    auto results = index.searchKnnCloserFirst(query.data(), k, isIdAllowed);

    for (auto& [dist, label] : results) {
        printf("user=%llu  x=%llu  dist=%.4f\n",
               label_user_id(label), label_x(label), dist);
    }
*/


// Query-only calibration is a positive affine transform of the fixed index
// distance. Apply it after traversal so insertion and concurrent searches
// never need a mutable query context in the shared Space.
double UnifiedIndex::query_similarity_scale(const uint8_t* query) const
{
    if (metric_ != Metric::Cosine && metric_ != Metric::IP) return 1.0;
    const auto* space = dynamic_cast<const SpaceQuantizedIP<float>*>(space_.get());
    if (!space || !space->supports_query_energy()) return 1.0;
    const double energy = space->query_energy(query);
    return std::isfinite(energy) && energy > 0.0 ?
        SpaceQuantizedIP<float>::reference_energy / energy : 0.0;
}

static float normalize_query_distance(float distance, double scale)
{
    if (scale == 1.0) return distance;
    // A zero-energy query supplies no semantic interaction.
    if (scale == 0.0) return 1.0f;
    return static_cast<float>(1.0 - scale * (1.0 - double(distance)));
}


std::vector<std::pair<float, labeltype>>
        UnifiedIndex::searchKnnCloserFirst(const float* query, size_t k,
	bool use_rescoring) const {
    // null filter
    return searchKnnCloserFirst(query, k, nullptr, use_rescoring);
}

std::vector<std::pair<float, labeltype>>
	UnifiedIndex::searchKnnCloserFirst(const float* query, size_t k,
	BaseFilterFunctor* isIdAllowed, bool use_rescoring) const {
    return searchKnnCloserFirstWithEf(query, k, ef_, isIdAllowed, use_rescoring);
}

std::vector<std::pair<float, labeltype>>
    UnifiedIndex::searchKnnCloserFirstWithEf(const float* query, size_t k,
    size_t ef, BaseFilterFunctor* isIdAllowed, bool use_rescoring) const {

    if (!index_ || k == 0) return {};

    if (normalize_) {
        std::vector<float> normalized(query, query + dim_);
        normalize_l2(normalized.data(), dim_);
	return searchKnnCloserFirst_internal(normalized.data(), k, ef, isIdAllowed, use_rescoring);
    }

    return searchKnnCloserFirst_internal(query, k, ef, isIdAllowed, use_rescoring);
}

std::vector<std::pair<float, labeltype>>
        UnifiedIndex::searchKnnCloserFirst_internal(const float* query, size_t k,
        size_t ef, BaseFilterFunctor* isIdAllowed, bool use_rescoring) const {

    if (!is_quantized()) {
        return index_->searchKnnCloserFirstWithEf(query, k, ef, isIdAllowed);
    }


    std::vector<uint8_t> quantized;
    quantized.resize(space_->get_query_data_size()); // was get_bytes_per_vector());
    space_->quantize_query(query, quantized.data());

    // With PASS (pass-through we NEVER rescore)
    const double score_scale = query_similarity_scale(quantized.data());
    if (!use_rescoring || !enable_rescoring_ || bin_mode_ == OptBinMode::PASS) {
        auto results = index_->searchKnnCloserFirstWithEf(quantized.data(), k, ef, isIdAllowed);
        for (auto& result : results)
            result.first = normalize_query_distance(result.first, score_scale);
        return results;
    }

     // Get more candidates for rescoring
     size_t rescore_factor = std::max(size_t(3), k * 3);
     size_t num_candidates = std::min(rescore_factor, index_->getCurrentElementCount());

     auto candidates = index_->searchKnnCloserFirstWithEf(quantized.data(), num_candidates, ef, isIdAllowed);
     for (auto& candidate : candidates)
         candidate.first = normalize_query_distance(candidate.first, score_scale);

     // Rescore using original vectors
     auto rescored = apply_rescoring(query, candidates);
        
     // Return top-k
     if (rescored.size() > k) {
	rescored.resize(k);
     }
     return rescored;
}

std::priority_queue<std::pair<float, labeltype>> UnifiedIndex::searchKnn(
    const float* query, size_t k, bool use_rescoring) {
    return searchKnnWithEf(query, k, ef_, use_rescoring);
}

std::priority_queue<std::pair<float, labeltype>> UnifiedIndex::searchKnnWithEf(
    const float* query, size_t k, size_t ef, bool use_rescoring) {
    if (!index_ || k == 0) return {};
    
    if (normalize_) {
        std::vector<float> normalized(query, query + dim_);
        normalize_l2(normalized.data(), dim_);
        return searchKnn_internal(normalized.data(), k, ef, nullptr, use_rescoring);
    } else {
        return searchKnn_internal(query, k, ef, nullptr, use_rescoring);
    }
}

std::priority_queue<std::pair<float, labeltype>> UnifiedIndex::searchKnn_internal(
    const float* query, size_t k, size_t ef, BaseFilterFunctor* isIdAllowed, bool use_rescoring ) {

   // If 32-bit Floating point can pass ..
   if (!is_quantized()) {
      return index_->searchKnnWithEf(query, k, ef, isIdAllowed);
   }

    std::vector<uint8_t> quantized;
    quantized.resize(space_->get_query_data_size()); // was get_bytes_per_vector());
    space_->quantize_query(query, quantized.data());

    const double score_scale = query_similarity_scale(quantized.data());
    if (!use_rescoring || !enable_rescoring_ || bin_mode_ == OptBinMode::PASS) {
        auto results = index_->searchKnnWithEf(quantized.data(), k, ef, isIdAllowed);
        std::priority_queue<std::pair<float, labeltype>> converted;
        while (!results.empty()) {
            auto [dist, label] = results.top();
            results.pop();
            converted.emplace(normalize_query_distance(dist, score_scale), label);
        }
        return converted;
    }
    
    size_t rescore_factor = std::max(size_t(3), k * 3);
    size_t num_candidates = std::min(rescore_factor, index_->getCurrentElementCount());
    
    auto binary_results = index_->searchKnnWithEf(quantized.data(), num_candidates, ef, isIdAllowed);
    
    std::vector<std::pair<float, labeltype>> rescored;
    while (!binary_results.empty()) {
        auto [hamming_dist, label] = binary_results.top();
        binary_results.pop();

        float dist;
        if (rescore_distance(query, label, &dist))
            rescored.emplace_back(dist, label);
        else
            rescored.emplace_back(normalize_query_distance(hamming_dist, score_scale), label);
    }
    std::sort(rescored.begin(), rescored.end());
    
    std::priority_queue<std::pair<float, labeltype>> result;
    for (size_t i = 0; i < std::min(k, rescored.size()); i++) {
        result.push(rescored[i]);
    }
    return result;
}

// Rescore candidates
std::vector<std::pair<float, labeltype>> UnifiedIndex::apply_rescoring(
    const float* query_ptr,
    const std::vector<std::pair<float, labeltype>>& all_candidates) const {

    if (!enable_rescoring_) {
        return  all_candidates;
    }

    std::vector<std::pair<float, labeltype>> rescored;
    rescored.reserve(all_candidates.size());

    for (const auto& [dist, label] : all_candidates) {
        float true_dist;
        if (rescore_distance(query_ptr, label, &true_dist)) {
            rescored.emplace_back(true_dist, label);
        } else {
            // Fallback to approximate distance if vector not found
            rescored.emplace_back(dist, label);
        }
    }

   // Sort by distance (closest first)
   std::sort(rescored.begin(), rescored.end());

   return rescored;
}



std::vector<std::pair<float, labeltype>> UnifiedIndex::searchWithStopCondition(
    const float* query, float epsilon, size_t min_cand, size_t max_cand, BaseFilterFunctor* isIdAllowed) {
    if (!index_ || max_cand == 0) return {};
    
    std::vector<float> query_normalized;
    const float* query_ptr = query;
    
    if (normalize_) {
        query_normalized.assign(query, query + dim_);
        normalize_l2(query_normalized.data(), dim_);
        query_ptr = query_normalized.data();
    }
    
    std::vector<std::pair<float, labeltype>> results;
    
    if (!is_quantized()) {
        // HNSW already explores at least k candidates via max(ef, k).
        // Changing the shared ef here races with other readers.
        auto candidates = index_->searchKnn(query_ptr, max_cand, isIdAllowed);
        
        if (candidates.empty()) return results;
        
        float best_dist = std::numeric_limits<float>::max();
        std::vector<std::pair<float, labeltype>> all_candidates;
        
        while (!candidates.empty()) {
            auto [dist, label] = candidates.top();
            candidates.pop();
            all_candidates.emplace_back(dist, label);
            best_dist = std::min(best_dist, dist);
        }
        
        for (const auto& [dist, label] : all_candidates) {
            if (dist <= best_dist + epsilon) {
                results.emplace_back(dist, label);
            }
        }
        
        if (results.size() < min_cand) {
            std::sort(all_candidates.begin(), all_candidates.end());
            results.clear();
            for (size_t i = 0; i < std::min(min_cand, all_candidates.size()); i++) {
                results.push_back(all_candidates[i]);
            }
        }
        
    } else {
        std::vector<uint8_t> quantized;
        quantized.resize(space_->get_query_data_size());
        space_->quantize_query(query_ptr, quantized.data());
        const double score_scale = query_similarity_scale(quantized.data());
        
        auto candidates = index_->searchKnn(quantized.data(), max_cand, isIdAllowed);
        
        if (candidates.empty()) return results;
        
        float best_dist = std::numeric_limits<float>::max();
        std::vector<std::pair<float, labeltype>> all_candidates;
        
        while (!candidates.empty()) {
            auto [dist, label] = candidates.top();
            candidates.pop();
            float fdist = normalize_query_distance(dist, score_scale);
            all_candidates.emplace_back(fdist, label);
            best_dist = std::min(best_dist, fdist);
        }
        
        if (enable_rescoring_ && bin_mode_ != OptBinMode::PASS) {
            auto rescored = apply_rescoring(query_ptr, all_candidates);
            
            if (!rescored.empty()) {
                std::sort(rescored.begin(), rescored.end());
                best_dist = rescored[0].first;
                
                for (const auto& [dist, label] : rescored) {
                    if (dist <= best_dist + epsilon) {
                        results.emplace_back(dist, label);
                    }
                }
                
                if (results.size() < min_cand) {
                    results.clear();
                    for (size_t i = 0; i < std::min(min_cand, rescored.size()); i++) {
                        results.push_back(rescored[i]);
                    }
                }
                
                return results;
            }
        }
        
        for (const auto& [dist, label] : all_candidates) {
            if (dist <= best_dist + epsilon) {
                results.emplace_back(dist, label);
            }
        }
        
        if (results.size() < min_cand) {
            std::sort(all_candidates.begin(), all_candidates.end());
            results.clear();
            for (size_t i = 0; i < std::min(min_cand, all_candidates.size()); i++) {
                results.push_back(all_candidates[i]);
            }
        }
    }
    
    return results;
}

void UnifiedIndex::setEf(size_t ef) {
    ef_ = ef;
    if (index_) index_->setEf(ef);
}

size_t UnifiedIndex::getCurrentElementCount() const {
    if (index_) return index_->getCurrentElementCount();
    return 0;
}

bool UnifiedIndex::save() {
  if (pathname_.empty()) HNSWERR << "Can't flush index: no path yet defined!\n";
  return saveIndex(pathname_);
}

bool UnifiedIndex::saveIndex(const std::string& path) {
    const size_t changes = changes_since_save_;
    if (path.empty()) return false;
    const bool first_save = pathname_.empty();
    if (first_save) vector_storage_.set_basename(path);

    if (!changes && path == pathname_ && file_size(path) > 0) return true;
    if (!space_ || !index_) {
       HNSWERR << "Unintialized Index. Nothing to save in '" << path << "'!\n";
       return false;
    }

    // A loaded vector store may map the existing index. Write a new inode
    // so the save never truncates data that is still being read through mmap.
    const std::string temporary = path + ".tmp";
    std::ofstream ofs(temporary, std::ios::binary);
    if (!ofs.is_open()) {
        HNSWERR << "Can't save index: '" << path << "' cannot be opened for writing\n";
        return false; // Can't continue
    }
    // The meta carries also the magic number for the index
    if (!meta_.save(ofs)) return false;

    if (meta_.enable_rescoring_ != enable_rescoring_) HNSWERR << "Serious logic error: " << __func__  << "()!!!!!!!\n";

    if (is_quantized() && !space_->save_quantization_params(ofs)) return false;

    if (enable_rescoring_) {

#if LSMVECTORSTORAGE
        // vector_storage_.compact();
        if (! vector_storage_.save_vectors_to_stream(ofs)) {
	    HNSWERR << "Save vectors to '" << path << "' FAILED.\n";
	    return false; // Write failed;
        }
#else
        size_t num_vectors = original_vectors_.size();
        ofs.write(reinterpret_cast<const char*>(&num_vectors), sizeof(size_t));
        
        for (const auto& [label, vec] : original_vectors_) {
            ofs.write(reinterpret_cast<const char*>(&label), sizeof(labeltype));
            ofs.write(reinterpret_cast<const char*>(vec.data()), dim_ * sizeof(float));
        }
#endif
    }

    index_->saveIndex(ofs);

    ofs.flush();
    if (!ofs.good()) return false;
    ofs.close();
    if (!ofs.good()) return false;
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        HNSWERR << "Can't replace index '" << path << "': " << error.message() << "\n";
        return false;
    }

    if (first_save) set_filepath(path);
    if (path == pathname_) {
        changes_since_save_ -= changes;
        additions_since_flush_ = 0;
    }

    return true;
}

bool UnifiedIndex::load(bool searchOnly) {
   return loadIndex(pathname_, searchOnly) ;
}

void UnifiedIndex::require_compatible_metadata(const UnifiedIndexMeta& saved,
                                                const std::string& path) const {
    const auto reject = [&](const std::string& reason) {
        throw std::runtime_error("Incompatible HIX '" + path + "': " + reason);
    };

    if (saved.dim_ == 0 || saved.max_elements_ == 0 || saved.M_ == 0)
        reject("invalid saved dimension, capacity or M");
    if (saved.matryoshka_dim_ > saved.dim_)
        reject("saved Matryoshka dimension exceeds the embedding dimension");
    switch (saved.metric_) {
        case Metric::L1:
        case Metric::L2:
        case Metric::IP:
        case Metric::Cosine: break;
        default: reject("unknown saved metric");
    }

    // A default (dimension-zero) UnifiedIndex can intentionally load the
    // stored index specification. A model-backed index has a known dimension.
    if (dim_ != 0 && saved.dim_ != dim_)
        reject("embedding dimension mismatch: expected " + std::to_string(dim_) +
               ", saved " + std::to_string(saved.dim_));

    const auto expected_model = meta_.identifier();
    if (!expected_model.empty() && saved.identifier() != expected_model)
        // The serialized identifier is untrusted; do not emit its raw bytes
        // into terminal/log diagnostics (Ihix has bounded escaped printing).
        reject("model identifier mismatch (requested model differs from saved HIX)");

    if (dim_ == 0) return; // Explicit metadata-driven load, not a model-backed index.

    // These affect graph distance semantics or vector decoding, and cannot
    // safely be changed merely by loading the graph with another configuration.
    // Saved capacity, M, ef and optional rescoring remain properties of the file.
    if (saved.metric_ != metric_)
        reject("metric mismatch: expected " + metric_to_string(metric_) +
               ", saved " + metric_to_string(saved.metric_));
    if (saved.normalize_ != normalize_)
        reject("index-side normalization mismatch");
    if (saved.quantization_ != quantization_)
        reject("quantization mismatch");
    if (saved.bin_mode_ != bin_mode_)
        reject("optimization mode mismatch");
    if (saved.storage_type_ != storage_type_)
        reject("vector storage type mismatch");
    if (saved.matryoshka_dim_ != meta_.matryoshka_dim_)
        reject("Matryoshka dimension mismatch");
}

void UnifiedIndex::require_compatible_index(const std::string& path) const {
    std::ifstream input(path, std::ios::binary);
    if (!input.is_open())
        throw std::runtime_error("Cannot preflight HIX '" + path + "'");
    UnifiedIndexMeta saved;
    if (!saved.load(input))
        throw std::runtime_error("Truncated or unreadable HIX header: " + path);
    require_compatible_metadata(saved, path);
    if (saved.bin_mode_ == OptBinMode::RABITQ_CENTROID) {
        if (saved.metric_ != Metric::L2 ||
            saved.quantization_ != QuantMode::BIN1 ||
            saved.storage_type_ != StorageType::BIN1 ||
            !saved.quantizer_fitted_)
            throw std::runtime_error("Invalid learned-centroid HIX header");
        const size_t saved_k =
            SpaceCentroidRaBitQ::read_centroid_count(input, saved.dim_);
        if (rabitq_centroid_count_ && rabitq_centroid_count_ != saved_k)
            throw std::runtime_error("Learned-centroid HIX K mismatch");
    }
}

bool UnifiedIndex::loadIndex(const std::string& path, bool searchOnly, size_t requested_capacity) {
    if (path.empty()) return false;

    bool changed = false;

    if (file_size(path) < (off_t)sizeof(UnifiedIndexMeta))
        return false;

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        HNSWERR << "Cannot load index: '" << path << "' cannot be opened for reading: " << strerror(errno) << "\n";
	return false;
    }
    
    // 1. Load Metadata
    UnifiedIndexMeta loaded_meta;

    if (!loaded_meta.load(ifs))
        throw std::runtime_error("Truncated or unreadable HIX header: " + path);
    // Always check before adopting persisted metadata, even in delayed mode.
    require_compatible_metadata(loaded_meta, path);
    if (pathname_.empty()) pathname_ = path;

    // By specifying max_elements_ = 0 we get a allocator
    size_t  max_elements = max_elements_;
    meta_ = loaded_meta;
    const bool learned_centroids = bin_mode_ == OptBinMode::RABITQ_CENTROID;
    if (learned_centroids) {
        if (metric_ != Metric::L2 || quantization_ != QuantMode::BIN1 ||
            storage_type_ != StorageType::BIN1 || !quantizer_fitted_)
            throw std::runtime_error("Invalid learned-centroid HIX metadata");
        const size_t saved_k =
            SpaceCentroidRaBitQ::read_centroid_count(ifs, dim_);
        if (rabitq_centroid_count_ && rabitq_centroid_count_ != saved_k)
            throw std::runtime_error("Learned-centroid HIX K mismatch");
        rabitq_centroid_count_ = saved_k;
    }
    vector_storage_.set_dim(dim_);
    vector_storage_.set_storage_mode(storage_mode_);

    // We want the max of the configured and stored.
    if (max_elements > max_elements_) {
       max_elements_ = max_elements;
       changed = true;
    }
#if 0
    // Check that the index capacity is sufficient
    auto [element_count, max_from_file] = peek_index_elements(ifs);
    if (element_count > max_elements_) {
       if (searchOnly) max_elements_ = elements_count;
       else            max_elements_ = max_from_file;
       changed = true;
    }
#endif
    

#if DELAY_ALLOC == 1
    // Make sure we have an index, create if needed
     if (changed || !space_ || learned_centroids) {
        create_space(); // Graph allocation waits until the required capacity is known.
    }
#endif  

   // 2. Load Quantisation Parameters
   if (is_quantized() && !space_->load_quantization_params(ifs)) return false;


    // 3. Load Vectors
    if (loaded_meta.enable_rescoring_) {

#if LSMVECTORSTORAGE
      // if rescoring: Pass the open stream (reads labels, then mmaps)
      // else skip
      if (!vector_storage_.load_vectors(path, ifs,
        enable_rescoring_ ? storage_mode_ : VectorStorageMode::DISABLED,
        0, /*replay_deltas=*/false)) return false;
#else
        size_t num_vectors;
        ifs.read(reinterpret_cast<char*>(&num_vectors), sizeof(size_t));

        // Know now the number of vectors
        if (enable_rescoring_) {
            original_vectors_.clear();
            for (size_t i = 0; i < num_vectors; i++) {
                labeltype label;
                ifs.read(reinterpret_cast<char*>(&label), sizeof(labeltype));
                std::vector<float> vec(dim_);
                ifs.read(reinterpret_cast<char*>(vec.data()), dim_ * sizeof(float));
		//
		if (!ifs.good()) return false;
		//
                original_vectors_[label] = std::move(vec);
            }
        } else {
	    ifs.seekg( num_vectors * (sizeof(labeltype) + dim_ * sizeof(float)), std::ios::cur) ;
        }
#endif
    }

    // 4. Load HNSW Index. Read-only search needs capacity for the
    // existing population only, not the historic sharding limit.
    // The HNSW header is at the current stream position, after any
    // optional rescoring vectors; peek restores that position.
    if (searchOnly || requested_capacity) {
        const auto [count, stored_capacity] = peek_index_elements(ifs);
        (void)stored_capacity;
        if (!ifs.good()) return false;
        max_elements_ = std::max<size_t>(1, std::max(count, requested_capacity));
    }
    create_index(); // If index exists we write over it!
    index_->loadIndex(ifs, space_.get(), max_elements_);
    index_->setEf(meta_.ef_);


    ifs.close();
    additions_since_flush_ = 0;
    changes_since_save_ = changed ? 1 : 0;
    return true;
}

// This removes all elements leaving it empty.
void UnifiedIndex::clear() {
   // We re-use the space
   if (is_quantized()) {
#if LSMVECTORSTORAGE
     vector_storage_.clear();
#else
     original_vectors_.clear();
#endif
   }
   if (bin_mode_ == OptBinMode::RABITQ_CENTROID) {
       // A cleared corpus must not inherit its old fitted centroid codebook.
       index_.reset();
       space_.reset();
       rabitq_centroid_count_ = 0;
       quantizer_fitted_ = false;
       pathname_.clear();
       additions_since_flush_ = 0;
       changes_since_save_ = 0;
       return;
   }
   create_index();
   additions_since_flush_ = 0;
   ++changes_since_save_;
}

// Peek at the index file to get element count
std::pair<size_t, size_t> peek_index_elements(std::istream& ifs) {
    // Save current position
    std::streampos original_pos = ifs.tellg();
      
    // HNSWlib saves these values at the start of the file (in order):
    size_t offsetLevel0;
    size_t max_elements;
    size_t cur_element_count;
    size_t size_data_per_element;
/*
    size_t label_offset;
    size_t offsetData;
    size_t max_level;
    size_t enterpoint_node;
    size_t maxM;
    size_t maxM0;
    size_t M;
    size_t mult;
    size_t ef_construction;
*/  
    
    // Read the header
    readBinaryPOD(ifs, offsetLevel0);
    readBinaryPOD(ifs, max_elements);
    readBinaryPOD(ifs, cur_element_count);
    readBinaryPOD(ifs, size_data_per_element); // Read this for debugging

    /* std::cout << "MAX elements = " << max_elements << " count=" << cur_element_count <<
        " data_per_element=" << size_data_per_element << std::endl; */

    // Restore position
    ifs.seekg(original_pos);

    return {cur_element_count,max_elements};
}

// Look at a stored index file and fetch its
// <curent_element_count, max_elements>
// We use this to read an index BEFORE we create a Unified Index to make
// use that we allocate suitable sizes
std::pair<size_t, size_t> peek_index_elements(const std::string path) {
    std::ifstream input(path, std::ios::binary);
    if (input.is_open()) {
      input.seekg(UnifiedIndexMeta::size());
      auto result = peek_index_elements(input);
      input.close();
      return result;
    }   
    return {};
}


/*
Dimension of Common SBERT Models:

all-MiniLM-L6-v2            384    Most popular, fast, good quality
all-mpnet-base-v2           768    Higher quality, slower
all-MiniLM-L12-v2           384    Balance of speed/quality
paraphrase-MiniLM-L6-v2     384    Paraphrase detection
paraphrase-mpnet-base-v2    768    Paraphrase detection
multi-qa-MiniLM-L6-cos-v1   384    Question answering
multi-qa-mpnet-base-cos-v1  768    Question answering

*/

size_t UnifiedIndex::bytes_per_vector() const
{
    const size_t vector_bytes = dim_ * sizeof(float);
    const size_t graph_overhead = M_ * 10;  // ~160 bytes for M=16
    size_t total = graph_overhead;

    if (is_quantized()) {
       // Add quant bytes
       total +=  space_->get_data_size(); // This includes RaBitQ residuals
        if (enable_rescoring_) {
#if LSMVECTORSTORAGE
          total += vector_storage_.bytes_per_vector();
#else
          total += vector_bytes;  // Add original 1536 bytes for 384D
#endif
        }
    } else {
        // Float metrics
        total += vector_bytes;
    }
   return total;
}


#if 0
std::string metric_to_string(Metric m) {
  switch(m) {
      case Metric::L1:     return "L1";
      case Metric::L2:     return "L2";
      case Metric::IP:     return "IP";
      case Metric::Cosine: return "Cosine";
      default: return "Unknown";
   }
}

std::optional<Metric> string_to_metric(const std::string& s) {
   if (s.empty()) throw std::runtime_error("Empty distance metric name.");

   const char ch = s.at(0);
   if (s == "L1" || s == "l1" || ch == 'M' || ch == 'm')
        return Metric::L1; // Manhatttan
   if (s == "L2" || s == "l2" || ch == 'E' || ch == 'e')
        return Metric::L2; // Eucledian
   if (ch == 'I' || ch  == 'i')
        return Metric::IP; // InnerProduct
   if (ch == 'C' || ch == 'c')
        return Metric::Cosine;
   LOG_ERROR_S() << "Unknown distance metric: " << s << "\n"; 
   return std::nullopt ;
}


std::optional<QuantMode>  string_to_quantzation(const std::string &s) {
   if (s.empty()) throw std::runtime_error("Empty quantization name.");
   if (s == "Binary" || s == "BINARY" || s == "BIN1" || s == "INT1" || s.at(0) == 'b')
	return QuantMode::BIN1;
   if (s == "Ternary" || s == "1.58" || s == "INT158")
	return QuantMode::INT158;
   if (s == "Nibble" || s == "INT4" || s == "Tetrade" || s == "Semioctet")
	return QuantMode::INT4;
   if (s == "Octet" || s == "INT8" || s == "Quarter" || s.at(0) == 'o')
	return QuantMode::INT8;
   if (s == "Fp32" || s == "FLOAT32" || s == "NONE")
	return QuantMode::NONE;
   LOG_ERROR_S() << "Unknown/unsupported quantization: " << s << "\n";
   return std::nullopt;
}

std::string quantization_to_string(QuantMode mode)
{
   switch (mode) {
     case QuantMode::NONE:   return "Fp32";
     case QuantMode::BIN1:   return "Binary";
     case QuantMode::INT158: return "Ternary";
     case QuantMode::INT4:   return "Nibble";
     case QuantMode::INT8:   return "Octet";
     case QuantMode::FP16:   return "Fp16";
     case QuantMode::BF16:   return "Bf16";
   }
}

// PASS means the Float32 vectors were already quantized!
std::optional<OptBinMode>  string_to_bin_mode(const std::string& s) {
   if (s == "pass")       return OptBinMode::PASS;
   if (s == "standard")   return OptBinMode::STANDARD;
   if (s == "better")     return OptBinMode::BETTER;
   if (s == "centroid")   return OptBinMode::CENTROID;
   if (s == "rotational") return OptBinMode::ROTATIONAL;
   if (s == "RaBitQ")     return OptBinMode::RABITQ;
   if (s == "RaBitQ-Extended" || s == "RaBitQEx")
       return OptBinMode::RABITQ_EXTENDED;
   if (s == "ResidualBin") return OptBinMode::RESIDUAL_BIN;
   if (s == "ResidualBinEx")  return OptBinMode::RESIDUAL_BIN_EXTENDED; 
   LOG_ERROR_S() << "Unknown/unsupported bin_mode: " << s << "\n";
   return std::nullopt;
}

std::string bin_mode_to_string(OptBinMode mode)
{   
   switch (mode) {
      case OptBinMode::PASS:            return "pass";
      case OptBinMode::STANDARD:        return "standard" ;
      case OptBinMode::BETTER:          return "better";
      case OptBinMode::CENTROID:        return "centroid";
      case OptBinMode::ROTATIONAL:      return "rotational";
      case OptBinMode::RABITQ:          return "RaBitQ";
      case OptBinMode::RABITQ_EXTENDED: return "RaBitQEx";
      case OptBinMode::RESIDUAL_BIN_EXTENDED: return "ResidualBinEx";
   case OptBinMode::RESIDUAL_BIN: return "ResidualBin";
   }
  // NOT REACHED
  return "";
}

std::string storage_type_to_string(StorageType type)
{
   switch (type) {
    case StorageType::BIN1:    return "BIN1";   // Binary
    case StorageType::INT2:    return "INT2";   // 2-bit
    case StorageType::INT3:    return "INT3";   // 3-bit
    case StorageType::INT4:    return "INT4";   // 4-bit
    case StorageType::INT5:    return "INT5";   // 5-bit
    case StorageType::INT6:    return "INT6";   // 6-bit
    case StorageType::INT8:    return "INT8";   // 8-bit
    case StorageType::INT16:   return "INT16";  // 16-bit
    case StorageType::INT32:   return "INT32";  // 32-bit 
    case StorageType::INT64:   return "INT64";  // 64-bit
    case StorageType::FP16:    return "FP16";   // 16-bit float
    case StorageType::BF16:    return "BF16";   // 16-bit float
    case StorageType::FLOAT32: return "FP32";   // 32-bit float
    case StorageType::FLOAT64: return "FP64";   // 64-bit float
   }
   // NOT REACHED
   return "";
};


inline int parse_storage_bits(const std::string& str) {
    if (str.empty()) {
        throw std::invalid_argument("Empty storage string");
        return 0;
    }
    // Check for valid prefixes
    bool floating_point = (str.compare(0,2, "FP") == 0 || str.compare(0,2, "Fp") ||
	str.compare(0,2, "BF") == 0 || str.compare(0,2, "Bf") == 0) ;
    if (!floating_point && str.compare(0, 3, "INT") != 0 && str.compare(0, 3, "Int") !=0 &&
	str.compare(0, 3, "BIN") != 0 && str.compare(0, 3, "Bin") !=0) {
        throw std::invalid_argument("Storage string must start with FP, INT or BIN: " + str);
        return 0;
    }
    
    // Extract number after prefix
    size_t prefix_len = floating_point ? 2 : 3; // "INT" or "BIN" (both are equivalent) or "FP"/"BF"
    if (str.length() <= prefix_len) {
        throw std::invalid_argument("No number after prefix in: " + str);
        return 0;
    }
    std::string num_str = str.substr(prefix_len);
    
    try {
        int bits = std::stoi(num_str);
        if (bits <= 0) {
            throw std::invalid_argument("Bit width must be positive: " + str);
            return 0;
        }
        return bits;
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("Invalid number in storage string: " + str);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument("Number too large in storage string: " + str);
    }
}

StorageType string_to_storage_type(const std::string& s)
{
   int bits = parse_storage_bits(s);
   // FP16 or FP32?
   if (s.at(0) == 'F' && bits >= 16) {
     if (bits == 16) return StorageType::FP16;
     return StorageType::FLOAT32;
   }
   // BF16 ?
   if (bits == 16 && (s.at(1) == 'F' || s.at(1) == 'f')) 
     return StorageType::BF16;
   switch (bits) {
        case 1: return StorageType::BIN1;
        case 2: return StorageType::INT2;
        case 3: return StorageType::INT3;
        case 4: return StorageType::INT4;
        case 5: return StorageType::INT5;
        case 6: return StorageType::INT6;
        case 8: return StorageType::INT8;
        case 16:return StorageType::INT16;
	default:
	   HNSWERR << "Support for INT"<< bits << " not implemented!\n";
	   return StorageType::FLOAT32;
   }
}

#endif

#if 0 /* MOVED ELSEWHERE */
/*
Case 1: "L2-BIN1-RABITQ"

tokens = ["L2", "BIN1", "RABITQ"]

quant = BIN1 → not PASS → parse mode

storage unused

Case 2: "L2-PASS-INT4"

tokens = ["L2", "PASS", "INT4"]

quant = PASS → use storage_type instead of mode
*/

bool SpecificationString::parse(const std::string& s) {
    // Split on "-"
    std::vector<std::string> tokens;
    std::stringstream ss(s);
    std::string item;

    while (std::getline(ss, item, '-')) {
        tokens.push_back(item);
    }

    if (tokens.size() != 3) {
        // throw std::runtime_error("Invalid format: expected Metric-Quant-Mode|Storage");
	return false;
    }

    // Parse metric 
    {
      auto metric = string_to_metric(tokens[0]);
      if (metric) metric_ = metric;
    }

    // If quant == PASS, interpret the last token as StorageType
    if (tokens[1] == "PASS" || tokens[1] == "pass") {
        storage_type_ = string_to_storage_type(tokens[2]);
        auto q = hnswlib::toQuantMode(storage_type_);
	quantization_ =  q ? *q : QuantMode::NONE;

        use_storage_ = true;
    } else {
        // Normal case: last tokens are bin/quant mode
        { auto result = string_to_quantzation(tokens[1]);
          if (result) quantization_  = *result;
        }
        {
          auto result = string_to_bin_mode(tokens[2]);
          if (result) mode_ = *result;
        }
        if (mode_ == OptBinMode::RABITQ_EXTENDED) {
            quantization_ = QuantMode::BIN1;
            storage_type_ = StorageType::BIN1;
        }
        use_storage_ = false;
    }

    return true;
}

SpecificationString::  operator std::string() const {
    std::string result;
    // Metric
    result += metric_to_string(metric_);
    result += "-";

    if (use_storage_ && quantization_ != QuantMode::NONE)
        result += bin_mode_to_string(mode_);
    else // Quant
        result += quantization_to_string(quantization_);
    result += "-";

    // Depending on PASS or not, pick mode vs storage
    if (use_storage_)
        result += storage_type_to_string(storage_type_);
    else
        result += bin_mode_to_string(mode_);

    return result;

}

#endif


float UnifiedIndex::score_from_dist(float dist) const {
    // Safety first: guard against invalid or extreme distances
    if (!std::isfinite(dist) || dist > 1e6f) return 0.0f;
    if (dist < -1e6f) return 1.0f;

    switch (metric_) {
        case Metric::L2:
            // For L2 distance: smaller = closer. Map inversely.
            // This keeps results in (0,1] for any reasonable range.
            return 1.0f / (1.0f + dist);

        case Metric::Cosine:
        case Metric::IP:
            // For cosine: distance = 1 - cosine_similarity
            // → similarity = 1 - distance
            // Clamp to [0,1] to avoid minor numeric drift.
            // return (std::clamp(1.0f - dist, 0.0f, 1.0f) + 1.0f)/2.0f;
            return std::clamp((2.0f - dist)/2.0f, 0.0f, 1.0f);

        default:
            // Unknown metric
            return 0.0f;
    }
}


// Statistics
void UnifiedIndex::printStats() const {
    auto stats = vector_storage_.get_stats();
  
    std::cout << "Space:\n";
    std::cout << "   Metric: " << metric_to_string(metric_) << "\n";
    std::cout << "   Dim: " << dim_ << "\n";
    std::cout << "   Storage: " << quantization_to_string(quantization_) << "\n";
    std::cout << "   Mode: " << bin_mode_to_string(bin_mode_) << "\n";

    std::cout << "Additions since flush: " << additions_since_flush_ << "\n";
    std::cout << "Vector Storage Stats:\n";
    std::cout << "  Main vectors: " << stats.main_vectors << "\n";
    std::cout << "  Delta files: " << stats.delta_files << "\n";
    std::cout << "  Pending additions: " << stats.pending_additions << "\n";
    std::cout << "  Total vectors: " << stats.total_vectors << "\n";
}



// Only PASS has an encoding independent of per-shard fitted calibration.
// This is intentionally narrower than a matching UnifiedIndexMeta: even
// STANDARD INT4 or binary modes can have different trained parameters.
void UnifiedIndex::add_compatible_packed_record(
    const UnifiedIndex& source, labeltype source_label, labeltype destination_label) {
    if (&source == this)
        throw std::invalid_argument("Packed transfer requires distinct source and destination indexes");
    if (!(meta_ == source.meta_))
        throw std::invalid_argument("Packed transfer requires identical vector representation metadata");
    if (bin_mode_ != OptBinMode::PASS || !is_quantized() ||
        enable_rescoring_ || source.enable_rescoring_)
        throw std::invalid_argument(
            "Packed transfer currently supports quantized PASS without FP32 rescoring only");
    if (!source.index_ || !source.space_)
        throw std::logic_error("Packed transfer requires a resident source graph");
    if (!space_) create_space();
    if (space_->get_data_size() != source.space_->get_data_size())
        throw std::invalid_argument("Packed transfer codec payload sizes differ");
    const auto packed = source.copy_packed_record(source_label);
    rawAddPoint(packed.data(), destination_label);
}

// Return only the bytes consumed by the Space distance function, never the
// level-0 links or external label stored alongside them. The owned copy
// survives changes to the source graph's allocation or residency.
std::vector<uint8_t> UnifiedIndex::copy_packed_record(labeltype label) const {
    if (!index_ || !space_)
        throw std::logic_error("Cannot copy packed record without a resident graph");
    std::lock_guard<std::mutex> lock(index_->label_lookup_lock);
    const auto it = index_->label_lookup_.find(label);
    if (it == index_->label_lookup_.end() || index_->isMarkedDeleted(it->second))
        throw std::out_of_range("Packed record label is missing or deleted");
    const size_t bytes = space_->get_data_size();
    if (bytes == 0 || bytes != index_->data_size_)
        throw std::runtime_error("Packed record length does not match HNSW storage");
    const auto* payload = reinterpret_cast<const uint8_t*>(
        index_->getDataByInternalId(it->second));
    return std::vector<uint8_t>(payload, payload + bytes);
}

void* UnifiedIndex::get_raw_data(labeltype label) const {
    if (!index_) return nullptr;

    // 1. Find the internal ID from the label
    auto search = index_->label_lookup_.find(label);
    if (search == index_->label_lookup_.end()) {
        return nullptr;
    }

    tableint internal_id = search->second;
    
    // 2. Calculate the offset
    // In some versions, data_level0_memory_ is char*, in others it's specialized.
    // We cast to char* to ensure the pointer arithmetic is in bytes.
    char* base_ptr = (char*)index_->data_level0_memory_;
    return (void*)(base_ptr + (size_t)internal_id * index_->size_data_per_element_);
}

}; // namespace hnswlib
