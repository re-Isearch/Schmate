# Experimental HARE source-facing reader

`SourceView` binds a shared pin of an immutable manifest generation to a caller-supplied source visibility predicate `bool(size_t label, const OffsetEntry&)`. It first selects the newest occurrence of each existing Schmate label in admission order, then calls the predicate once per newest occurrence. Suppressed current rows cannot expose superseded occupants. The resulting bitmaps are owned by the view, reused for queries, and never rebuilt per query. No source visibility database or new identifier is introduced.

The caller supplies a consistent source/OBN visibility view while constructing this object (e.g. existing OBN slot validation and the IB GP deletion predicate). Numerical pinning does not snapshot mutable IB/source content, and this adapter does not acquire IB locks or establish a cross-store transaction. The caller must guarantee source coordinates remain readable while using the view. Old views retain copied original metadata and never re-resolve labels in a mutable OBN file. Visibility changes require creating another view with the appropriate pin and source predicate.

```cpp
auto pin = std::shared_ptr<const PinnedGeneration>(new PinnedGeneration(
    store.pin(vector_budget, metadata_budget)));
SourceView view(pin, source_visible);
auto hits = view.search(embedding, {k, candidates});
auto results = view.search_results(embedding, {k, candidates},
                                   sentence_store, score_from_distance);
auto text = view.get_text_by_label(label, sentence_store);
auto source = view.reconstruct_source(sid, span, sentence_store);
```

Search uses the existing global shortlist, original labels and copied OffsetEntry values. SearchResult is the existing public type, moved unchanged into a dependency-light header. The caller supplies the higher-is-better score conversion; no new HARE distance-to-score convention is chosen here. Formatting rejects overflowing public token/span fields and nonfinite scores, drops empty text like BertIndex, and sorts by descending score with stable ties. Raw bound hits retain the full original coordinates.

For reconstruction, collect all eligible matching chunks for an exact (SID,span), not just the retrieved shortlist, then call the existing SentenceStore::get_source once. FileSentenceStore performs its original token-overlap reconstruction; the IB bridge can return the complete field via GetPeerContent. No new text store, source writes or reconstruction algorithm. Distinct slots sharing SID/span remain distinct. Occasional label/SID lookup scans eligible rows rather than introducing another permanent index; production may continue to use existing OBN access paths as appropriate.

The experimental source-view regression links existing sbert_core for the real OffsetFile and FileSentenceStore fixture, but does not load model weights or build a graph. It covers actual recycled OBN slots, cached predicates, concurrent old/current views, exact public result fields, full standalone reconstruction, an external-store test double, and unfiltered consolidation. Production BertIndex selection, actual IB bridge execution, visibility/source transaction coordination, and persistent delete/undelete handling remain outstanding. No production behavior, allocator, numerical or disk format change. Native gate pending.

## Lazy deletion feedback from the IB bridge

The existing EmbeddingIndexer::search result builder groups hits by MDT record, checks the record's deletion flag, counts discarded vector hits and optionally retries according to deletion_threshold_pc. This avoids an IB deletion lookup for every indexed vector. Keep that model for the HARE route: capture ordinary current-slot/pending visibility, discover source deletions during result processing, and use `view.without_labels(deleted_labels)` to derive a new immutable view of the same numerical pin. Supply only labels returned by that pin (never blindly transfer recyclable labels to a newer generation). The derived masks exclude those rows before the next global shortlist; existing masks, including predecessor and pending exclusions, remain in force. The returned view owns its masks and shares the numerical pin, without rechecking the source predicate or changing OBN, queue, manifest or bundles. This operation copies the mask words and scans eligible label metadata only when feedback is applied; it does not introduce a mandatory per-query scan or persistent label map. Compare the old and new eligible counts to detect no progress; a bridge retry loop should stop when below threshold, no new rows were excluded, no candidates remain, or a configured retry budget is exhausted. A fresh source capture can reflect IB restoration. This is a local suppression primitive, not a persistent graph tombstone, and not automatic IB dispatch. The existing GC_DEL / GC_DEL_UPDATE branches are unchanged. Native regression pending.
