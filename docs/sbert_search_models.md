# Standalone sbert_search: model-aware index switching

This behavior is only for the interactive **sbert_search** utility. It does not
change BertIndexManager, the IB EmbeddingIndexer, or any database migration
policy.

## Selecting an index

Start sbert_search with a default model or GGUF path, as before:

    ./build/sbert_search /path/to/all-MiniLM-L6-v2.gguf

For an index without an HIX, that model is the default for new embeddings.
As in the original standalone CLI, **virgin index creation** also derives an
initial PASS vector-storage type from GGUF weight quantization when that type is
not F32 (Q6_K GGUF → INT6 HIX; Q8_0 GGUF → INT8 HIX). This is a deliberate
standalone default, **not** a requirement that embedding-vector storage match
weight quantization. It does not apply when reopening an existing HIX.

For an index with an existing HIX, its persisted **model identifier** selects
the model on startup or at the use <index-name> command:

    [default32]> use older-research
    Switched to index: older-research (model=bge-large-en-v1.5, dim=1024)

The HIX also supplies the index's metric, quantization, optimization mode,
vector storage, and Matryoshka configuration. **Index vector storage and GGUF
weight quantization are independent.** Some original standalone indexes copied
GGUF quantization into the HIX vector storage configuration, so the recorded
storage can sometimes help choose between two same-name GGUF variants. This is
only a legacy heuristic, **not an invariant**: a MiniLM Q6_K GGUF can produce
an index whose persisted vector storage is FP32 if it was created with an FP32
configuration (including by an earlier draft of this PR). Such indexes are valid
and reopen unchanged **when their HIX format version matches the executable**.
The signed low-bit codec repair deliberately requires HIX v3: all older HIX
files must be reindexed, including FP32 HIX files, rather than silently migrated.
To change an existing representation, create a **new, separately named index**.

For example, if default32.hix records model bge-large-en-v1.5 and storage
INT8, and both of these files are installed:

    ../models/bge-large-en-v1.5-q4_k_m.gguf
    ../models/bge-large-en-v1.5-q8_0.gguf

sbert_search reads GGUF general.file_type and automatically selects the Q8_0
file (INT8). It does not confuse Q4_K_M (INT4) with that index or rewrite
stored HIX settings. If zero or multiple files match a non-FP32 hint, or the
HIX stores FP32 and multiple variants exist, model selection needs more context.
The GGUF supplied at startup is preferred if its filename matches the HIX model
identifier; otherwise use the compiled models.bin mapping or an explicit
use <index-name> --model <GGUF-path> selection.

An explicit choice is validated against the HIX model identity, embedding
dimensions and saved graph representation, **not** by equating weight and vector
storage. A cached index already open with another GGUF cannot be silently
reopened with a different file. No rebuild or HIX rewrite occurs. Model IDs
and storage class are not full weight fingerprints.

The use command reads the HIX and first calls the existing find_model()
resolver, which consults **HFModelMap / the compiled models.bin hash table**.
The map stores model ID -> repository|GGUF filename, and is preferred over
filename guessing. ModelMap() currently searches for models.bin in
/opt/nonmonotonic/schmate/etc, /usr/local/ib/etc, and ~/.ib. Only when no
mapped/exact file can be found does standalone sbert_search try matching model
names and GGUF quantization as a fallback.

The selected SBertGGML instance is then loaded or reused, and its identity and
embedding dimensions are checked before switching. Previously selected indexes
remain usable when a switch fails. The mmap-backed compiled map is now shared
safely across value/optional copies, which the existing find_model() loader
makes when returning a compiled mapping.

Model lookup searches the current directory, nearby build/library paths,
~/.ib/models, the startup model's directory, directories in GGUF_PATH,
and the platform's conventional models directory. find_model supports the
compiled HF model mapping. For ambiguous filename variants, non-FP32 saved
storage may break ties as a historical heuristic; it is never a mandatory
compatibility check. FP32 always describes HIX vector storage rather than
forcing an F32 GGUF. The model identifier must resolve to a file; merely
matching a dimension is not enough.

The utility retains a small LRU of index sessions and shared embedder
instances. Eviction cannot free a model still referenced by an active index.
No full model weights/tokenizer fingerprint is present in HIX v4, so the
stored identifier still cannot independently certify identical model files.

## No silent reindex

**Neither use nor a configuration change rebuilds an index.**

**HIX v4** replaces the v3 representation to separate actual one-bit RaBitQ
from Schmate's prior residual-binary heuristic and to support asymmetric query
encoding. The v3 signed low-bit PASS encoders and corrected L2 PASS distances
are retained unchanged. The loader rejects v3 and older HIX files with
`Obsolete format index file: re-index!`; reindex the original corpus rather
than attempting an in-place rename. See
[LowBitPassStorage.md](LowBitPassStorage.md) and
[RaBitQ_HIX4.md](RaBitQ_HIX4.md).

An existing HIX controls its own representation. Attempts to change
model/index-structural parameters using the interactive set command are
rejected when a session is active. Search-time settings remain adjustable.

A future, separate migration mechanism for the IB EmbeddingIndexer may allow
a configuration change to request an explicit rebuild, with an opt-in policy,
access to original source records, temporary replacement index, validation,
and controlled cutover. It is not implemented here.

## Focused checks

With `SCHMATE_BUILD_ENERGY_TESTS=ON`:

```sh
cmake --build build --target standalone_sessions_test sbert_search test_lowbit_pass_test -j 6
ctest --test-dir build -R '^(standalone_sessions|model_guards|index_open_safety|test_lowbit_pass)
 --output-on-failure
```

Then manually test the **shared-library executable**, not only the
static-library CTests:

1. Open a MiniLM-created index and search.
2. With both BGE Q4_K_M and Q8_0 GGUFs installed, use a BGE-large HIX whose
   saved storage is INT8. Confirm it automatically selects Q8_0, reports 1024
   dimensions, and searches with BGE.
3. Switch back to MiniLM; confirm it reuses the model when cached.
4. Attempt `use` on an index whose GGUF is unavailable. Verify the previous
   selection remains active and no index files are changed.
5. Attempt a structural `set` change while an index is active. Verify it
   refuses without scheduling a rebuild.

Because `sbert_search` links **sbert_shared**, build the `sbert_search`
target explicitly after changing standalone or shared-library source.

## Experimental HARE namespaces

With the HARE build option enabled, a new managed index configured with M=0 and L2 kNN is HARE. A configuration-created name.hare directory stores its actual embedder identifier in config.bin (the existing configuration format), together with its initial HARE preferences. On standalone reopen, the session uses that identifier in the same locate_model/find_model/ModelMap resolver used for HIX. The compiled models.bin mapping still chooses a local model filename; no HARE-specific map. HARE residual depth is not a GGUF weight quantization hint, so ambiguous variants require the existing mapping or explicit model selection. The loaded model name must match the persisted identifier and its dimension must match the manifest. This is not a byte-level model fingerprint. For search, kNN and showfull, the standalone writer flushes the pending batch and a separate search-only manager reuses admitted numerical mappings. Legacy explicit HARE roots without creation config need an explicit manager with caller-established provenance. No automatic migration of HIX or old source files.
