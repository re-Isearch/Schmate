# Experimental explicit read-only BertIndex route

Build with SCHMATE_BUILD_ENERGY_TESTS=ON and SCHMATE_ENABLE_HARE_READER=ON on supported POSIX GNU/Clang. The normal constructor, default build, HIX discovery, HNSW configuration and M validation remain unchanged. No implicit graphless selection or conversion.

```cpp
// Caller establishes model/source provenance, pins a manifest and
// captures a consistent OBN/IB visibility predicate.
auto view = std::make_shared<const hnswlib::hare::SourceView>(pin, visible);
BertIndex reader(embedder, cfg, existing_source_base,
                 BertIndex::HareReadOnly{view}, opaque_ib_context);
auto hits = reader.knn(query);
```

The explicit constructor opens the existing SentenceStore read-only and uses the supplied immutable SourceView. It does not open a second OBN mapping, construct a graph or discover a HIX. The caller must guarantee the source store corresponds to the pin and remains readable. The pin is fixed for this reader's lifetime; construct a new view/reader for changed visibility or generation. No cross-store synchronization is established here.

The first route supports kNN and default search mode kNN, existing text/model prefix handling, original label/metadata results, label/SID access and source reconstruction. SID-only reconstruction refuses multiple visible spans; get_text(result,true) uses the exact SID/span of a result belonging to the view. Public squared-L2 score uses the existing 1/(1+d) conversion, clamping negative estimator noise only at the public boundary. The numerical shortlist/ranking remains unchanged.

Use Metric::L2, matching embedding dimension, hare.residual and hare.seed. Extra normalization, matryoshka truncation and original-vector rescoring are refused. TwoStage requires candidates >= requested k; Exhaustive refines all visible rows. Fixed QU8/T16 precise scoring is used; research layout/kernel/table precision and graph ef/tuning parameters are not runtime selectors. Nonzero ef override is rejected. Configuration is checked on each kNN request. No claim that matching dimension/seed establishes embedding-model provenance.

Graph-only operations (writes, flush, clear, label allocation, deletion/undelete, non-kNN search, source-context changes and storage-directory changes) are refused. No raw graph storage pointer is exposed. SourceView, queue and manifest writers remain separate. ShardedIndex/BertIndexManager automatic selection, writable integration, source transaction and persistent deletion state are still outstanding. Test uses the actual BertIndex public API, real OBN and existing FileSentenceStore with a model-free E5 mock. Native verification pending.

For a dedicated writable HARE namespace, the batch owner's `capture_hare_view(current_pin, source_visible)` additionally suppresses unpublished recycled slots even if the old and new OffsetEntry values coincide. Use it at a serialized safe point while the batch owner holds the source handles, or establish equivalent consistent source/queue visibility externally. A numerical pin and OBN equality alone are not sufficient for identical-coordinate replacement. Existing pinned views retain their captured masks. See [writable batches](HARE-bert-writer.md).

Independent processes can use the static `BertIndex::capture_hare_view(name, pin, pending_code_budget, pending_metadata_budget, source_visible)` to capture a consistent OBN/pending-label view without acquiring the batch-owner lock. Pin numerical bundles before capture; on busy state or changed manifest, retry with a current pin. Captured searches remain lock-free. See the [writer contract](HARE-bert-writer.md) for cooperation and source-lifetime requirements.

## Query-local deletion retries

The maintainer passed 39/39 tests at 1348195. The explicit read-only route now offers `reader.knn_with_deletion_feedback(query, deleted_labels, max_retries, k)`. The callback receives the actual public hit batch and returns labels it discarded because of source deletion. It can group by MDT record exactly as the existing IB result builder does. It must not change the reader or its configuration or return labels from another batch. Duplicate feedback is harmless; a foreign label is rejected. The callback receives an empty batch if a retry exhausts visible rows (allowing a result builder to clear its previous result set).

The API uses the existing `deletion_threshold_pc` (minimum one hit, fixed from the first batch), filters discarded hits even below threshold or at the retry limit, and reselects candidates using a derived immutable view only when the threshold is met. Query embedding is performed once; the numerical query preparation and scan run again for each retry. A retry must decrease eligible row count. The caller supplies an explicit maximum number of additional searches; zero means filter without retry. No callback or mask is stored for subsequent queries. No source/OBN/manifest changes, persistent tombstones or full-corpus IB lookup. This is the callable BertIndex boundary for the bridge, not yet automatic ShardedIndex/manager/IB dispatch. Existing HNSW retrieval is unchanged. Native regression pending.
