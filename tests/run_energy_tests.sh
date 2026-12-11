#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$repo/build"
test_build=$(mktemp -d "$repo/build/energy-tests.XXXXXX")
trap 'rm -rf "$test_build"' EXIT
cxx=${CXX:-c++}
# Compile the headers normally so missing includes or stale APIs fail here,
# instead of being hidden by forced standard-header includes.
flags=(-std=c++20 -O1 -g -pipe -pthread
       -ffunction-sections -fdata-sections -I"$repo/include")
linker_flag=-Wl,--gc-sections
if [[ $(uname -s) == Darwin ]]; then linker_flag=-Wl,-dead_strip; fi
# macOS ships Bash 3.2: under set -u, an empty array's [@] expansion
# may be an error. Keep all expanded arrays nonempty. Compiler flags also
# apply to the link step, so SANITIZE=address links the ASan runtime.
objects=()
if [[ ${SANITIZE:-} == address ]]; then
    flags+=(-fsanitize=address -fno-omit-frame-pointer)
fi
for source_file in src/unified_hnsw.cpp src/HnswConfig.cpp src/Logger.cpp src/FileLock.cpp; do
    object_file="$test_build/${source_file##*/}.o"
    TMPDIR="$test_build" "$cxx" "${flags[@]}" -c "$repo/$source_file" -o "$object_file"
    objects+=("$object_file")
done
compile_header_layout() {
    local layout=$1
    shift
    TMPDIR="$test_build" "$cxx" "${flags[@]}" "$@" \
        "$repo/tests/header_layout.cpp" "${objects[@]}" "$linker_flag" -o "$test_build/header_layout_$layout"
    (cd "$test_build" && "./header_layout_$layout")
}
compile_header_layout canonical
compile_header_layout legacy -DSCHMATE_TEST_LEGACY_HEADERS_FIRST
for test_name in vector_energy vector_persistence test_q8_passthrough test_lowbit_pass test_float_passthrough test_simd_storage; do
    TMPDIR="$test_build" "$cxx" "${flags[@]}" -c "$repo/tests/$test_name.cpp" -o "$test_build/$test_name.o"
    "$cxx" "${flags[@]}" "$test_build/$test_name.o" "${objects[@]}" "$linker_flag" -o "$test_build/$test_name"
    (cd "$test_build" && "./$test_name")
done
