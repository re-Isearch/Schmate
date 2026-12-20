# Signed low-bit PASS storage (introduced with HIX v3)

> **Current format:** HIX v4. The signed PASS codec originated in v3,
> but v4 indexes must be rebuilt from source; the loader rejects v3 files.

Schmate's INT2, INT3, INT4, INT5, INT6 and INT8 PASS codecs store signed
fixed-point **embedding components**, not GGUF model-weight bytes. GGUF
inference produces float embeddings even when the weights are Q2/Q3/Q4/Q5/Q6/Q8.
The standalone index-creation policy maps the GGUF weight precision class to a
PASS vector-storage type, but those two representations are not bitwise
identical.

## Codec contract

For normalized input components `x[i]`, INT2, INT3, INT5 and INT6 now encode

```
scale = factor(bits) * sqrt(dimension)
q[i] = clamp(round(x[i] * scale), -max_code, +max_code)
max_code = (1 << (bits - 1)) - 1
```

The signed codes use two's complement, packed low-bit first into each byte.
The unused most-negative code is reserved so the encoder treats positive and
negative values symmetrically. The scale is fixed for an entire vector dimension:
no per-vector scale bytes are required, so physical storage remains exactly
`ceil(dimension * bits / 8)`.

| Storage | Scale | Encoded range |
| --- | --- | --- |
| INT2 | `0.75 * sqrt(dimension)` | −1 to +1 |
| INT3 | `1.5 * sqrt(dimension)` | −3 to +3 |
| INT4 | `64` (unchanged) | −8 to +7 |
| INT5 | `5 * sqrt(dimension)` | −15 to +15 |
| INT6 | `8 * sqrt(dimension)` | −31 to +31 |
| INT8 | `127` (unchanged) | −127 to +127 |

The factors are initial fixed-point heuristics for unit-normalized SBERT
embeddings. They were checked against deterministic, isotropic normalized
synthetic vectors at dimensions 384, 768 and 1024, using exact top-k recall
relative to FP32 dot products. They are **not** a substitute for recall and
latency benchmarks with actual model-generated embeddings. In particular,
INT2 is very coarse and cannot be expected to match higher-precision recall.

INT4 and INT8 retain their established packed encodings; the formerly
unsigned/unscaled INT2, INT3, INT5 and INT6 encoders are deliberately replaced.

## Distances and query energy

IP and cosine PASS decode the signed integers and use the fixed native HNSW
traversal distance. Query-energy calibration is applied **after traversal**
so it does not perturb the graph metric:

```
native_distance = 1 - dot(q_code, x_code) / reference_energy
query_energy    = dot(q_code, q_code)
returned_distance = 1 - dot(q_code, x_code) / query_energy
```

When query energy is zero, the returned distance is 1 (neutral score 0.5).
The public score is `clamp((2 - returned_distance)/2, 0, 1)`.
The calibrated dot is query-normalized rather than a full cosine similarity.

L2 PASS now reads the **actual bit width** (previously hardcoded to four bits)
and reports the squared distance in dequantized embedding units:

```
l2_squared = sum((x_code[i] - y_code[i])^2) / scale^2
```

The public unpack helper uses the same scale and signed-bit decoding. The
implementation's integer PASS input contract is unit-normalized embeddings;
the binary RaBitQ path and its FP32 memory-mapped rescoring are unchanged.

## HIX v3, no migrations

The HIX magic and metadata layout are unchanged. Only the version byte moves
from 2 to 3. Because earlier low-bit bytes did not encode the same numbers,
the loader **rejects v2 indexes** with
`Obsolete format index file: re-index!`. Rebuild all existing indexes from
their source text when using v3 (including FP32 and INT8 indexes, which carry
the same HIX header version). No legacy decoder or implicit migration is
provided.

## Tests

`tests/test_lowbit_pass.cpp` exercises all six signed PASS widths at odd and
standard embedding dimensions, both input float types, negative components,
guard bytes, independent signed-bit decoding, query-energy calibration,
native IP and scaled L2 distances, HNSW search, save/reload, v2 rejection,
and a deterministic 384D synthetic top-5 recall floor against exact FP32 dots.

Run the standalone vector/quantization checks with:

```sh
bash tests/run_energy_tests.sh
```

For full `BertIndex`/`SBertGGML`-linked persistence checks, configure the
normal CMake suite with `-DSCHMATE_BUILD_ENERGY_TESTS=ON`, build its
`vector_persistence_test` target, and run:

```sh
ctest --test-dir build -R '^vector_persistence
 --output-on-failure
```

The standalone runner prints those commands. `SANITIZE=address` instruments
the standalone checks only; CMake has its own sanitizer configuration.

The fresh MiniLM Q6_K → INT6 HIX no longer produced the earlier uniform
`0.500000` results: the author's real 2016-election queries produced
differentiated, relevant scores. This checks the original failure mode but
does not establish general model/bit-width recall.
