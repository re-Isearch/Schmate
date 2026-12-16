# Exporting real Schmate embeddings for RaBitQ benchmarking

The `schmate_fvecs` executable is a small **Schmate** utility (not a
change to `bert.cpp`). It calls Schmate's existing
`SBertGGML::encode_text()` on a bert.cpp-compatible GGUF model and
writes normalized FP32 vectors for the `rabitq_scale` and
`rabitq_centroid_probe` benchmarks.

## Prepare text

Create **two distinct UTF-8 text files**:

- `passages.txt`: one complete document passage/chunk per line (the
  indexed corpus). Use already-chunked passages short enough for the
  chosen model, since this utility does **not** tokenize/chunk large
  documents before encoding.
- `questions.txt`: one real, held-out search query per line. Query
  text must not be copied directly from the indexed passage file.

Blank or whitespace-only lines are skipped, CRLF is supported, and
order is preserved among exported nonblank lines. This is not a
sampling or relevance-label generator: you must supply representative
text. For repeatable ANN recall, reuse the **same corpus and query
files** for different graph variants.

The benchmark measures nearest-neighbor recall against exhaustive FP32
vectors from the same model, *not human relevance*. For actual semantic
quality evaluation, provide relevance judgments separately.

## Build and export

```bash
cmake -S . -B build -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build build --target schmate_fvecs rabitq_centroid_probe fvecs_export_test
ctest --test-dir build -R '^fvecs_export$' --output-on-failure

./build/schmate_fvecs \
  --model /absolute/path/to/bert-compatible-model.gguf \
  --base /absolute/path/to/passages.txt \
  --queries /absolute/path/to/questions.txt \
  --out-dir bench/fvecs-real-100k \
  --base-limit 100000 \
  --query-limit 200
```

The example requires at least 100,000 nonempty passage lines and 200
nonempty query lines. Set either limit to 0, or omit it, to export **all**
nonempty lines. Existing output files are never silently overwritten:
choose a fresh `--out-dir` to repeat an experiment.

The utility streams text and embeddings, so it does not allocate
the whole 100K corpus. It performs **one embedding at a time** because
the current SBertGGML / bert.cpp constructor prepares a single-text
inference batch; optimization/batching can follow later. Model loading
and inference still use the configured Schmate/bert.cpp backends.

By default, the tool uses the same family-based document/query text
prefix conventions as `BertIndex` for models such as E5, Nomic, BGE,
Jina, and other supported families. It prints the selected prefixes.
If your model expects a different instruction template, override it:

```bash
./build/schmate_fvecs \
  --model /models/encoder.gguf \
  --base passages.txt --queries questions.txt --out-dir bench/other \
  --base-prefix 'passage: ' --query-prefix 'query: '
```

Or pass `--no-auto-prefix` to embed the text as-is. The exact prefix
policy is part of the benchmark's reproducibility specification; don't
compare data sets embedded with different prefix policies or models.

## Output format and verification

The tool creates **exactly two** binary files:

- `bench/fvecs-real-100k/base.fvecs`
- `bench/fvecs-real-100k/queries.fvecs`

Each record is `[int32 dimension, D float32 values]`, both in
little-endian byte order. The vectors are unit-normalized, and a
zero, non-finite, or dimension-mismatched model output is an error.
This is the standard `.fvecs` layout used by both benchmarks.
The exporter refuses to overwrite an existing output, and it cleans
up partial files on normal exceptions.

Run both graph-construction experiments on **the same real embeddings**:

```bash
./build/rabitq_centroid_probe 100000 200 10 1000 10 l2 \
  bench/fvecs-real-100k/base.fvecs \
  bench/fvecs-real-100k/queries.fvecs --compact

./build/rabitq_centroid_probe 100000 200 10 1000 10 l2 \
  bench/fvecs-real-100k/base.fvecs \
  bench/fvecs-real-100k/queries.fvecs --compact-fp32
```

Changing the candidate pool and centroids is a separate controlled
experiment. Start at K=10 and compare K=32 once the baseline is
established. Expect the FP32-built graph to be slower to build than
the residual-proxy graph.

## Current limitations

This exporter works with **bert.cpp-compatible GGUF** via
`SBertGGML`; it does not yet invoke the alternate
`LlamaEmbedder` backend. It does not import HTML, PDF, CSV or
multiline paragraphs, and it does not create realistic query
questions or relevance judgments automatically. Supply already
prepared UTF-8 text files, one passage/query per line.

The exporter and tests were committed to experimental RaBitQ PR #12;
they have **not** been run against the user's actual model in this
environment. The production HIX v4 codec and persisted index
layout remain unchanged.


## Example corpus: Shakespeare XML

The repository includes a Python standard-library utility to extract
the text content of each spoken `<LINE>` (or namespaced TEI `<l>`)
from a Shakespeare XML file into newline-delimited passages.
It also handles a file of **multiple adjacent `<PLAY>...` documents**
with no common root (which ordinary XML parsers reject as
"junk after document element"). It uses a streaming fragment parser,
not a strict XML validator. It drops XML markup, speaker labels and
inline stage directions, normalizes whitespace, preserves spoken-line
order, and does not embed anything itself.

From the Schmate repository root:

```bash
python3 utils/extract_shakespeare.py Shakespeare.xml passages.txt
# Optional: limit size and omit very short lines
python3 utils/extract_shakespeare.py Shakespeare.xml passages-5000.txt \
  --limit 5000 --min-words 3
```

From inside `build/`, if `Shakespeare.xml` lives at repository root:

```bash
python3 ../utils/extract_shakespeare.py ../Shakespeare.xml \
  passages.txt --limit 5000 --min-words 3
```

If output already exists, choose another filename or pass `--force`.
The parser streams the file and supports namespace-like tags,
inline markup and repeated XML declarations between `<PLAY>` fragments.
It fails with an explicit error if no `<LINE>` or `<l>` elements
are present. The output is first written to a temporary file and
replaces an existing output only after success (with `--force`).
Run the regression tests with
`python3 tests/test_extract_shakespeare.py`. For larger ANN/semantic tests, individual one-line verse
fragments may be too short to represent passages well; grouping
adjacent lines by speech into meaningful text chunks is a separate
experiment.

Supply **Shakespeare-related independent questions** as a second
UTF-8 text file. The earlier generic `questions.txt` smoke-test
questions relate to a different corpus and should not be used to
interpret human semantic relevance on Shakespeare.

```bash
./build/schmate_fvecs \
  --model /path/to/bge-large-en-v1.5-q8_0.gguf \
  --base passages-5000.txt --queries shakespeare-questions.txt \
  --out-dir bench/shakespeare-fvecs
```
