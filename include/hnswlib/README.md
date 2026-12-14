# HNSWlib in Schmate

This directory contains Schmate's **extended C++ HNSWlib fork**, based on
[nmslib/hnswlib](https://github.com/nmslib/hnswlib). HNSW (Hierarchical
Navigable Small World) supplies approximate nearest-neighbor graph search.
Schmate adds quantized spaces, multiple vector representations, search
extensions and an application-facing persistent index layer.

**This is not the upstream Python-package README.** The old `pip install
hnswlib`, `hnswlib.Index` and NumPy examples describe the upstream bindings,
not Schmate's supported C++ integration. For upstream APIs, releases and
installation instructions, see
[nmslib/hnswlib](https://github.com/nmslib/hnswlib). The Schmate repository
builds its integrated code with **C++20**.

See also the [project README](../../README.md) and [license](LICENSE).

## Where the pieces live

| Layer | Implementation | Responsibility |
| --- | --- | --- |
| HNSW graph | [`hnswalg.h`](hnswalg.h), [`hnswlib.h`](hnswlib.h) | Graph construction, approximate kNN search, updates, deletions, filters and search stop conditions |
| Floating-point spaces | [`space_ip.h`](space_ip.h), [`space_l2.h`](space_l2.h), [`space_l1.h`](space_l1.h) | Native vector distances |
| Quantized IP/cosine | [`space_quantized_ip.h`](space_quantized_ip.h) | Packed inner products, binary/ternary and higher-level quantizers |
| Quantized L2 | [`space_quantized.h`](space_quantized.h) | Packed squared-L2 distances and quantizers |
| Vector encoding | [`int_storage.h`](int_storage.h), [`quantized.h`](quantized.h) | `StorageType`, `QuantMode`, `OptBinMode`, encoding and decoding |
| Schmate index facade | [`UnifiedIndex`](../unified_hnsw.hpp), [implementation](../../src/unified_hnsw.cpp) | Selects graph/space, persistence, search results and optional rescoring |
| Original vectors for rescoring | [`LSMVectorStorage`](../LSMVectorStorage.h) | Optional FP32 originals, including memory-mapped storage |
| Text/model integration | [`BertIndex`](../BertIndex.hpp), [`sbert_search`](../../src/main.cpp) | Sentence embeddings, search sessions and passage retrieval |

The HNSW graph itself is separate from the Schmate `.hix` wrapper, the
GGUF model reader and the original-text/offset stores.

## Three different choices: model, storage, quantizer

Do **not** conflate the precision of GGUF **model weights** with the
representation of **embedding vectors** in HNSW.

1. **GGUF weights:** inference may use Q2, Q3, Q4, Q5, Q6, Q8 or floating-point
   weights. The embedder still returns floating-point embedding components.
2. **`StorageType`:** the on-graph representation, such as `INT5`, `INT6`,
   `INT8`, `FP16` or `FLOAT32`.
3. **`QuantMode` + `OptBinMode`:** whether Schmate uses fixed-format `PASS`
   encoding or a further quantizer (binary, ternary, trained INT4/INT8, etc.),
   and the optimization strategy used by that quantizer.

The standalone `sbert_search` utility **defaults newly created indexes**
to the corresponding low-bit **PASS storage class** for non-F32 GGUF models;
for example, Q5_K weights → INT5 vectors and Q6_K weights → INT6 vectors.
This is a **default for new standalone indexes**, not a mathematical claim
that the tensor format and vector format are identical. An existing HIX's
saved representation takes precedence, and switching models/indexes never
silently rebuilds its graph. See
[model-aware standalone sessions](../../docs/sbert_search_models.md).

For full-precision models, an ordinary FP32 graph or a separately chosen
RaBitQ graph with original-vector rescoring are distinct options. Schmate
does not impose a universal INT8/FP32 bucket, nor require one particular
bit width or quantizer.

## Fixed-format PASS vector storage

`PASS` stores the chosen vector representation directly in the HNSW graph,
without running a separate trainable quantizer. For integer PASS, normalized
floating-point embeddings are **encoded into signed fixed-point components**;
they are not GGUF's block-quantized tensor bytes.

The table shows only the **payload** for a 384-dimensional vector, excluding
graph links, index metadata, padding and any optional original FP32 vectors:

| PASS storage | Payload at 384D | Encoding / current status |
| --- | ---: | --- |
| `INT2` | 96 B | Signed, scaled, 2-bit packed |
| `INT3` | 144 B | Signed, scaled, 3-bit packed |
| `INT4` | 192 B | Signed nibbles; original 64× scale retained |
| `INT5` | 240 B | Signed, scaled, 5-bit packed |
| `INT6` | 288 B | Signed, scaled, 6-bit packed |
| `INT8` | 384 B | Signed bytes, 127× scale |
| `FP16` | 768 B | Half-precision floating values |
| `BF16` | 768 B | Brain floating-point values |
| `FLOAT32` | 1,536 B | Ordinary full-precision vectors |

Signed INT2/3/5/6 use two's-complement packed values and a
dimension-dependent fixed scale; INT4 and INT8 retain their established
codecs. The low-bit factors are *heuristics for unit-normalized embeddings*,
not promises of equal precision or equal recall at different bit widths.
See [signed low-bit PASS and HIX v3](../../docs/LowBitPassStorage.md).

`BIN1` (1-bit) is also a storage/quantization option, but is **not** a
signed-integer PASS score-calibration case. `QuantMode::INT158` is ternary
quantization and is **not** synonymous with signed `StorageType::INT2` PASS.

Other names, including `FP4` and `INT16`, exist in the storage enum. An
enum entry alone is **not** a guarantee that every packer, space, distance
and persistence combination has the same tested behavior as the PASS
formats above. `INT32`, `INT64` and `FLOAT64` are explicitly marked
unsupported in `int_storage.h`.

### Distances and query energy

- **Floating-point IP and L2:** use the decoded floating-point values;
  cosine requests normalize input vectors.
- **Signed integer IP/cosine PASS:** insertion and traversal use a fixed
  native denominator. On returning results, Schmate calibrates by the
  *query's* packed energy: `distance = 1 - dot(q, x) / dot(q, q)`.
  This preserves graph ranking; it is **not** full cosine normalization
  because candidate energy is not in the denominator.
- A zero-energy integer query has neutral returned distance `1` (the
  public score is `0.5`), rather than division by zero.
- **Signed integer L2 PASS:** uses the actual stored bit width and returns
  squared distances in the dequantized embedding units.

See [query-energy calibration](../../docs/QueryEnergy.md) and
[floating-point PASS distances](../../docs/FloatingPassThrough.md).
Score thresholds and retrieval quality must be validated for the chosen
model, corpus, metric and codec.

## Other quantization and rescoring paths

The quantizer layer includes `BIN1`, `INT158`, `INT4` and `INT8`
modes. Under **HIX v4** the modes `RABITQ`, `RESIDUAL_BIN`, and
`RESIDUAL_BIN_EXTENDED` are distinct:

- `RABITQ` is a new, experimental one-bit RaBitQ implementation with a
  zero centroid, a seeded random orthogonal transform, a per-data-vector
  alignment factor, and an **asymmetric floating-point query code**. At
  384D the stored code occupies 60 bytes (48 sign bytes, 8 bytes of
  factors, 4 bytes of type tag). The query code is transient, 1544 bytes.
  Graph construction currently uses a symmetric sign-correlation
  **proxy**, unlike the paper's original-vector graph construction.
  This implementation has not yet been benchmark-validated.
- `RESIDUAL_BIN` and `RESIDUAL_BIN_EXTENDED` are the original Schmate
  experimental binary-plus-sparse-residual codecs, formerly called
  `RABITQ` and `RABITQ_EXTENDED`. Their original 384D payloads are
  112 and 304 bytes. They are **not implementations of the Gao–Long
  RaBitQ estimator** and retain known residual-coordinate limitations.

The HIX v4 loader explicitly refuses v3 files. Rebuild existing indexes
before using this branch. See [RaBitQ HIX v4](../../docs/RaBitQ_HIX4.md).

For a **non-PASS** quantized index, `UnifiedIndex` can optionally keep
original FP32 vectors in `LSMVectorStorage`, including memory-mapped
storage. With rescoring enabled and **requested by the search call**,
the index fetches additional approximate candidates and reranks them using
those originals. For example, the closer-first overload accepts
`use_rescoring = true`. Merely storing original vectors does not mean
every kNN call automatically reranks.

**PASS deliberately bypasses this FP32-rescoring path.** A Q6_K model
using INT6 PASS is distinct from a full-precision model using
binary/RaBitQ approximate search plus FP32 rescoring.

Historical M1 benchmarks and blanket recommendations such as
“always use RaBitQ” are not a current performance contract. Re-benchmark
against an FP32 reference and a representative corpus before choosing a
storage/quantization tradeoff.

## Schmate HIX persistence: version 4

The application-facing `UnifiedIndex` saves a **HIX header** followed by
its index data. The header records the model identifier, embedding
dimensions, metric, vector storage type, quantization/optimization mode,
rescoring configuration, Matryoshka dimension and graph settings.

- The **magic** identifies the format family.
- The **version** distinguishes incompatible layouts/codecs. It is
  currently **4**.
- A mismatched model, dimension, metric or representation is rejected
  before adopting the graph.
- A v2 file is rejected with
  `Obsolete format index file: re-index!`.

The v3 change fixes low-bit signed encodings and PASS distance semantics.
**Rebuild old HIX indexes from the original source corpus** before using
the current binary; this applies even to FP32 HIX files, because the
version is part of every HIX header. There is intentionally no implicit
migration and no requirement to preserve broken encodings.

A saved model **identifier is not a cryptographic weight/tokenizer
fingerprint**. Selecting the correct GGUF variant still matters.
See [HIX/model session behavior](../../docs/sbert_search_models.md).
This HIX version is the Schmate wrapper; it should not be confused with
upstream HNSWlib's own standalone serialization format.

## Minimal C++ example

This uses a normalized input vector with **INT6 PASS** and an IP graph.
`UnifiedIndex` takes original `float` vectors and handles packing:

```cpp
#include "unified_hnsw.hpp"
#include <cmath>
#include <vector>

using namespace hnswlib;

int main() {
    constexpr size_t dim = 384;
    std::vector<float> embedding(dim);
    for (size_t i = 0; i < dim; ++i)
        embedding[i] = std::sin(0.13 * double(i + 1));
    normalize_l2(embedding.data(), dim);

    UnifiedIndexMeta meta(dim, 1000, Metric::IP,
                          QuantMode::NONE, OptBinMode::PASS,
                          StorageType::INT6, false, 16, 200);
    meta.storage_mode_ = VectorStorageMode::DISABLED; // No FP32 rescoring

    UnifiedIndex index(meta);
    index.addPoint(embedding.data(), 42);
    index.setEf(64);
    auto hits = index.searchKnnCloserFirst(embedding.data(), 5, false);
    index.saveIndex("example.hix"); // HIX v4

    return hits.empty() ? 1 : 0;
}
```

The snippet illustrates the API, not a standalone one-file build: the
`UnifiedIndex` implementation links against Schmate's core library.
For end-to-end text and model selection, use `BertIndex` or `sbert_search`.

## Build and regression checks

The top-level CMake configuration integrates the fork with the
`bert.cpp`/GGML backend. The focused HNSW/vector checks can run without
loading a model:

```sh
# From the repository root
SANITIZE=address bash tests/run_energy_tests.sh

# Full backend-linked persistence and model/session tests
cmake -S . -B build -DSCHMATE_BUILD_ENERGY_TESTS=ON
cmake --build build --target vector_persistence_test standalone_sessions_test -j 4
ctest --test-dir build -R '^(vector_persistence|standalone_sessions)$' --output-on-failure
```

The standalone runner checks native and legacy header layouts, energy,
Q8 PASS, low-bit PASS, floating-point PASS and SIMD/scalar parity.
The `vector_persistence` CTest exercises FP32 original-vector storage
and rescoring as well as graph persistence.

This project retains HNSWlib's algorithmic basis and license; see
[nmslib/hnswlib](https://github.com/nmslib/hnswlib), the local
[LICENSE](LICENSE), and the original
[HNSW paper](https://arxiv.org/abs/1603.09320).
