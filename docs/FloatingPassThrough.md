# Floating-point PASS distances

FP8 E4M3, FP16, and BF16 are floating-point PASS formats, not signed integer
codes. In particular FP8 is eight bits per value but must not use the INT8 decoder.
FP16 and BF16 are likewise not signed 16-bit integer codes. The old PASS inner-product path selected a decoder from bit width alone:
it treated FP16/BF16 exponent and mantissa bits as integer magnitudes and divided
their dot product by the signed-code reference energy. Unrelated vectors could
produce huge negative distances, which the public score mapping clamped to 1.
The L2 PASS path also selected four-bit nibbles for these floating formats.

FP8 E4M3, FP16, BF16, and FP32 PASS decode their actual values before computing:

```
IP distance = 1 - sum(a[i] * b[i])
squared L2 distance = sum((a[i] - b[i])^2)
```

Cosine searches retain UnifiedIndex's existing normalization of input floats.
Floating PASS does not apply signed-integer query-energy calibration or the
integer reference denominator. Signed Q4/Q8 calibration is unchanged. Packed
unaligned addresses and FP8/FP16 subnormal decoding are covered by the tests.
The stored floating encodings and index header format do not change. New graph
rows are padded to keep subsequent link lists aligned when the packed vector
has an odd byte count or an odd number of 16-bit components. The header already
stores the row stride and preserves this padding on reload.

## FP8 E4M3 GGUF and storage

GGUF `general.file_type = 29` means `MOSTLY_F8_E4M3`, while individual
`GGML_TYPE_F8_E4M3` tensors have ggml tensor type **43**. These are
different enums. Schmate maps the GGUF file type through its model format
lookup to `StorageType::FP8_E4M3` and selects PASS. The FP32 embeddings
returned by bert.cpp or llama.cpp are encoded as OCP E4M3FN bytes (one byte
per component), using round-to-nearest-even, signed zeros, subnormals,
and finite saturation at 448. This is not a cast to signed INT8 and is
independent of how ggml runs the model or scales its weights.

`FP8_E4M3` is PASS storage only: no new Schmate quantization algorithm.
Explicit configuration: `L2-PASS-FP8_E4M3` (aliases `FP8` and `F8_E4M3`).
The new enum value is appended so existing serialized storage codes remain
unchanged. An FP8 graph requires an FP8-aware Schmate to reload it.

## Existing indexes

Rebuild FP16/BF16 PASS graphs constructed with the broken distance function
after updating: their stored values are intact, but their graph links were
built using the wrong metric. Rebuild explicit quantized-space FP32 PASS graphs
if they used that same path; ordinary unquantized FP32 indexes used float
kernels already and are unaffected.

Older graphs with unaligned packed row strides need rebuilding to receive the
new row padding; loading does not rewrite their stored rows.

## Regression

Run `bash tests/run_energy_tests.sh`, or build the focused model-independent
Q8 and floating PASS tests:

```sh
cmake -S tests/q8 -B build-pass
cmake --build build-pass
ctest --test-dir build-pass --output-on-failure
```

The floating test covers E4M3 byte patterns, rounding, saturation, NaNs, signed
zeros, floating IP/L2 distances, FP8/FP16 subnormals, signs,
unaligned buffers, odd dimensions, graph row alignment before/after reload,
IP/L2 units, and the production
ordered/heap/filtered/epsilon search and save/reload paths at 768D and 1024D.
It checks unrelated vectors against float-reference distances so clamped
all-one scores cannot hide a broken metric. No model weights are required.
