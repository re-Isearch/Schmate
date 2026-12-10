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
vector storage, and Matryoshka configuration. **Index vector storage is not
derived from the weight quantization of its GGUF.**

The use command reads the HIX, resolves its identifier to a GGUF via the
existing find_model/HF model mapping machinery, loads or reuses the appropriate
SBertGGML instance, verifies its identity and embedding dimensions, and only
then switches the active session. Previously selected indexes remain usable
when a switch fails.

Model lookup searches the current directory, nearby build/library paths,
~/.ib/models, the startup model's directory, directories in GGUF_PATH,
and the platform's conventional models directory. find_model supports the
compiled HF model mapping. The model identifier must resolve to a file; merely
matching a dimension is not enough.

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
2. Use a BGE-large-created index with its GGUF discoverable; confirm it
   reports 1024 dimensions and searches with BGE.
3. Switch back to MiniLM; confirm it reuses the model when cached.
4. Attempt use on an index whose GGUF is unavailable. Verify the old
   selection remains active and no indexed files are changed.
5. Attempt a structural set change while an index is active. Verify it
   refuses without scheduling a rebuild.

Because sbert_search links **sbert_shared**, remember to build the
sbert_search target explicitly after changing the standalone source.
