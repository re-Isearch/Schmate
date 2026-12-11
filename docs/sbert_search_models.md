# Standalone sbert_search: model-aware index switching

This behavior is only for the interactive **sbert_search** utility. It does not
change BertIndexManager, the IB EmbeddingIndexer, or any database migration
policy.

## Selecting an index

Start sbert_search with a default model or GGUF path, as before:

    ./build/sbert_search /path/to/all-MiniLM-L6-v2.gguf

For an index without an HIX, that model is the default for new embeddings.
For an index with an existing HIX, its persisted **model identifier** selects
the model on startup or at the use <index-name> command:

    [default32]> use older-research
    Switched to index: older-research (model=bge-large-en-v1.5, dim=1024)

The HIX also supplies the index's metric, quantization, optimization mode,
vector storage, and Matryoshka configuration. **In the general architecture,
index vector storage and GGUF weight quantization are independent.** The
original standalone sbert_search did, however, select its index storage from
GGUF weight quantization on index creation. For its existing indexes, the
saved storage is therefore also a practical *model-selection hint*.

For example, if default32.hix records model bge-large-en-v1.5 and storage
INT8, and both of these files are installed:

    ../models/bge-large-en-v1.5-q4_k_m.gguf
    ../models/bge-large-en-v1.5-q8_0.gguf

sbert_search reads GGUF general.file_type and automatically selects the Q8_0
file (INT8). It does not confuse Q4_K_M (INT4) with that index or rewrite
stored HIX settings. If multiple files share the same saved storage class, or
none matches, sbert_search refuses to guess. A user can choose a specific
file using use <index-name> --model <GGUF-path>; the HIX model ID and dimensions
must still match. Since legacy standalone indexes set HIX storage from GGUF
quantization, explicit overrides also check the selected GGUF quantization
against that saved storage. No index file is rebuilt or rewritten on mismatch.
Model IDs and storage class are not weight fingerprints.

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
compiled HF model mapping. For ambiguous filename variants, the saved storage
type breaks ties only where the standalone creation convention applies. The
model identifier must resolve to a file; merely matching a dimension is not
enough.

The utility retains a small LRU of index sessions and shared embedder
instances. Eviction cannot free a model still referenced by an active index.
No full model weights/tokenizer fingerprint is present in HIX v2, so the
stored identifier still cannot independently certify identical model files.

## No silent reindex

**Neither use nor a configuration change rebuilds an index.**

An existing HIX controls its own representation. Attempts to change
model/index-structural parameters using the interactive set command are
rejected when a session is active. Search-time settings remain adjustable.

A future, separate migration mechanism for the IB EmbeddingIndexer may allow
a configuration change to request an explicit rebuild, with an opt-in policy,
access to original source records, temporary replacement index, validation,
and controlled cutover. It is not implemented here.

## Focused checks

With SCHMATE_BUILD_ENERGY_TESTS=ON:

    cmake --build build --target standalone_sessions_test sbert_search -j 6
    ctest --test-dir build -R '^(standalone_sessions|model_guards|index_open_safety)$' --output-on-failure

Then manually test the **shared-library executable**, not only the
static-library CTests:

1. Open a MiniLM-created index and search.
2. With both BGE Q4_K_M and Q8_0 GGUFs installed, use a BGE-large HIX whose
   saved storage is INT8. Confirm it automatically selects Q8_0, reports 1024
   dimensions, and searches with BGE.
3. Switch back to MiniLM; confirm it reuses the model when cached.
4. Attempt use on an index whose GGUF is unavailable. Verify the old
   selection remains active and no indexed files are changed.
5. Attempt a structural set change while an index is active. Verify it
   refuses without scheduling a rebuild.

Because sbert_search links **sbert_shared**, remember to build the
sbert_search target explicitly after changing the standalone source.
