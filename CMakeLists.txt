cmake_minimum_required(VERSION 3.16)
project(sbert_search)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# =========================
# C++ Standard
# =========================
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# =========================
# Options
# =========================
option(USE_THREADPOOL "Use cached thread pool for parallel_search" OFF)
option(SCHMATE_BUILD_ENERGY_TESTS "Build focused vector and search regression tests" OFF)
option(SCHMATE_HARE_OMP_SIMD "Enable isolated HARE OpenMP SIMD research experiment" OFF)
option(SCHMATE_ENABLE_HARE_READER "Enable experimental HARE backend (read and write)" OFF)


# ====================================================================
# Enforce Binary Realignment and Hardware Acceleration Macros
# ====================================================================
if(APPLE)
    # Force BOTH libraries to see the exact same struct fields
    # GGML_USE_METAL must track GGML_METAL: defining it while the Metal
    # backend is disabled leaves bert_choose_backends() calling
    # ggml_backend_metal_init(), which is then never linked.
    if(GGML_METAL)
      add_compile_definitions(GGML_USE_METAL=1)
    endif()
    add_compile_definitions(GGML_USE_ACCELERATE=1)
    
    # Ensure optimization matching prevents memory reordering bugs
    add_compile_options(-O3 -fPIC)
endif()

# =========================
# External Subdirectories (Modernized!)
# =========================
# This automatically registers named targets: 'ggml' and 'bert' (or whatever bert.cpp defines)
#add_subdirectory(ggml)

# ====================================================================
# Peer-Directory Dependency Integration (Symlink Isolation)
# ====================================================================

# Force CMake to treat the symlink path exactly as a local subdirectory 
# rather than escaping out to the absolute realpath sibling directory.
add_subdirectory(
    "${CMAKE_CURRENT_SOURCE_DIR}/bert.cpp"    # The logical path inside Schmate
    "${CMAKE_CURRENT_BINARY_DIR}/bert_build"  # Isolate all its compile files here!
)

# =========================
# Core sources (library only)
# =========================
set(CORE_SOURCES
    src/BertIndex.cpp
    src/HnswConfig.cpp
    src/ShardedIndex.cpp
    src/BertIndexManager.cpp
    src/Util.cpp
    src/OffsetFile.cpp
    src/Logger.cpp
    src/FileLock.cpp
    src/SBertGGML.cpp
    src/hf_mapper.cpp
    src/StringEmbedding.cpp
    src/FileStreamCache.cpp
    src/unified_hnsw.cpp
)

set(EXTENDED_SOURCES
    ${CORE_SOURCES}
    src/EmbeddingIndexer.cpp
)

# =========================
# STATIC LIB
# =========================
add_library(sbert_core STATIC ${CORE_SOURCES})

target_include_directories(sbert_core BEFORE
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include        # Crucial: Maps absolutely to /Volumes/Celeritas/CoreQuarry/Schmate/include
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/bert.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/bert.cpp/ggml
)

target_link_libraries(sbert_core
    PUBLIC
        bert   # <-- Link directly to the named target from add_subdirectory
        ggml   # <-- Link directly to the named target from add_subdirectory
)

if(SCHMATE_BUILD_ENERGY_TESTS)
    enable_testing()
    find_package(Threads REQUIRED)
    foreach(test_name vector_energy vector_persistence search_energy ef_search header_layout test_lowbit_pass rotational_quantization rabitq_v1 rabitq_extended rabitq_dense hare_config rabitq_centroid_space rabitq_centroid_hix packed_transfer)
        add_executable(${test_name}_test tests/${test_name}.cpp)
        target_link_libraries(${test_name}_test PRIVATE sbert_core Threads::Threads)
        add_test(NAME ${test_name} COMMAND ${test_name}_test)
        file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/${test_name}")
        set_tests_properties(${test_name} PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/${test_name}")
    endforeach()
    # BertIndex references the sentence-store bridge; standalone tests need its fallback.
    target_sources(vector_persistence_test PRIVATE src/StandaloneSentenceStore.cpp)
    add_executable(sentence_store_test tests/sentence_store.cpp)
    target_link_libraries(sentence_store_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME sentence_store COMMAND sentence_store_test)
    add_executable(offset_file_test tests/offset_file.cpp)
    target_link_libraries(offset_file_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME offset_file COMMAND offset_file_test)
    set_tests_properties(offset_file PROPERTIES TIMEOUT 60)
    add_executable(shard_merge_paths_test tests/shard_merge_paths.cpp
                   src/StandaloneSentenceStore.cpp)
    target_link_libraries(shard_merge_paths_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME shard_merge_paths COMMAND shard_merge_paths_test)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/shard_merge_paths")
    set_tests_properties(shard_merge_paths PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/shard_merge_paths")
    add_executable(rabitq_centroid_ingest_test tests/rabitq_centroid_ingest.cpp
                   src/StandaloneSentenceStore.cpp)
    target_link_libraries(rabitq_centroid_ingest_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME rabitq_centroid_ingest COMMAND rabitq_centroid_ingest_test)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/rabitq_centroid_ingest")
    set_tests_properties(rabitq_centroid_ingest PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/rabitq_centroid_ingest")
    add_executable(index_open_safety_test tests/index_open_safety.cpp
                   src/StandaloneSentenceStore.cpp)
    target_link_libraries(index_open_safety_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME index_open_safety COMMAND index_open_safety_test)
    add_executable(model_guards_test tests/model_guards.cpp
                   src/StandaloneSentenceStore.cpp)
    target_link_libraries(model_guards_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME model_guards COMMAND model_guards_test)
    add_executable(standalone_sessions_test tests/standalone_sessions.cpp
                   src/StandaloneSentenceStore.cpp)
    target_include_directories(standalone_sessions_test PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(standalone_sessions_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME standalone_sessions COMMAND standalone_sessions_test)
    add_executable(header_layout_legacy_test tests/header_layout.cpp)
    target_compile_definitions(header_layout_legacy_test PRIVATE SCHMATE_TEST_LEGACY_HEADERS_FIRST)
    target_link_libraries(header_layout_legacy_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME header_layout_legacy COMMAND header_layout_legacy_test)

    # Manual performance experiment, intentionally not a CTest.
    # It runs many full HNSW builds plus exhaustive FP32/codec oracles.
    add_executable(rotation_comparison tests/rotation_comparison.cpp)
    target_link_libraries(rotation_comparison PRIVATE sbert_core Threads::Threads)
    # Manual large-scale recall / exact-rerank benchmark, not a CTest.
    add_executable(rabitq_scale tests/rabitq_scale.cpp)
    target_link_libraries(rabitq_scale PRIVATE sbert_core Threads::Threads)
    # Manual estimator-only comparison: zero vs learned-centroid RaBitQ.
    # No HNSW graph; report exhaustive FP32-neighbor candidate coverage.
    add_executable(rabitq_centroid_probe tests/rabitq_centroid_probe.cpp)
    target_link_libraries(rabitq_centroid_probe PRIVATE sbert_core Threads::Threads)
    # Manual graph-free FP32 oracle: base RaBitQ, extended RaBitQ, native Q8.
    # Empirical quality only; do not gate CTest on expected recall.
    add_executable(rabitq_extended_probe tests/rabitq_extended_probe.cpp)
    target_link_libraries(rabitq_extended_probe PRIVATE sbert_core Threads::Threads)

    # Isolated research-only arithmetic policies. Do not apply relaxed
    # flags to the encoder, reference, validator, other tests or sbert_core.
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        foreach(profile precise fma relaxed fast)
            add_library(hare_coarse_${profile} OBJECT src/hare_coarse_scan.cpp)
            target_include_directories(hare_coarse_${profile} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
            target_compile_definitions(hare_coarse_${profile} PRIVATE
                                       HARE_LAB_SCAN=scan_${profile})
            target_compile_options(hare_coarse_${profile} PRIVATE
                                   -O3 -fno-lto)
            if(profile STREQUAL "fast")
                # Compile only, never add -ffast-math to the executable link.
                target_compile_options(hare_coarse_${profile} PRIVATE -ffast-math)
                target_compile_definitions(hare_coarse_${profile} PRIVATE HARE_LAB_FAST=1)
            else()
                target_compile_options(hare_coarse_${profile} PRIVATE -fno-fast-math)
            endif()
            set_target_properties(hare_coarse_${profile} PROPERTIES
                                  INTERPROCEDURAL_OPTIMIZATION FALSE)
            if(profile STREQUAL "precise")
                target_compile_options(hare_coarse_${profile} PRIVATE -ffp-contract=off)
            elseif(profile STREQUAL "fma")
                target_compile_options(hare_coarse_${profile} PRIVATE -ffp-contract=fast)
            elseif(profile STREQUAL "relaxed")
                target_compile_options(hare_coarse_${profile} PRIVATE
                    -fno-signed-zeros -fno-trapping-math -fassociative-math -ffp-contract=fast)
            endif()
        endforeach()
        add_library(hare_coarse_kernels STATIC
            src/hare_scoring.cpp
            $<TARGET_OBJECTS:hare_coarse_precise>
            $<TARGET_OBJECTS:hare_coarse_fma>
            $<TARGET_OBJECTS:hare_coarse_relaxed>
            $<TARGET_OBJECTS:hare_coarse_fast>)
        # Only the adapter source is compiled here; policy objects keep their own flags.
        target_compile_options(hare_coarse_kernels PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        target_include_directories(hare_coarse_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
        set_target_properties(hare_coarse_kernels PROPERTIES
                              LINKER_LANGUAGE CXX INTERPROCEDURAL_OPTIMIZATION FALSE)
        add_executable(hare_coarse_lab tests/hare_coarse_lab.cpp)
        target_compile_options(hare_coarse_lab PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        set_target_properties(hare_coarse_lab PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        target_link_libraries(hare_coarse_lab PRIVATE hare_coarse_kernels sbert_core Threads::Threads)
        if(SCHMATE_HARE_OMP_SIMD)
            # SIMD-only: no OpenMP parallel regions or extra runtime dependency.
            # Test a real directive, including Apple Clang frontend fallback.
            include(CheckCXXSourceCompiles)
            include(CMakePushCheckState)
            cmake_push_check_state(RESET)
            set(_hare_simd_source [=[
                int main() {
                    int a[16] = {};
                    #pragma omp simd
                    for (int i=0; i<16; ++i) a[i]=i;
                    return a[0];
                }
            ]=])
            if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
                set(_hare_pragma_warning -Werror=pragmas)
            else()
                set(_hare_pragma_warning -Werror=ignored-pragmas)
            endif()
            set(CMAKE_REQUIRED_FLAGS "-fopenmp-simd -Werror=unknown-pragmas ${_hare_pragma_warning}")
            check_cxx_source_compiles("${_hare_simd_source}" SCHMATE_HARE_OMP_SIMD_DIRECT)
            if(SCHMATE_HARE_OMP_SIMD_DIRECT)
                set(_hare_simd_flags -fopenmp-simd)
            elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                set(CMAKE_REQUIRED_FLAGS "-Xclang -fopenmp-simd -Werror=unknown-pragmas -Werror=ignored-pragmas")
                check_cxx_source_compiles("${_hare_simd_source}" SCHMATE_HARE_OMP_SIMD_FRONTEND)
                if(SCHMATE_HARE_OMP_SIMD_FRONTEND)
                    set(_hare_simd_flags -Xclang -fopenmp-simd)
                endif()
            endif()
            cmake_pop_check_state()
            if(NOT _hare_simd_flags)
                message(FATAL_ERROR "HARE SIMD experiment: compiler rejected OpenMP SIMD-only flags")
            endif()
            message(STATUS "HARE OpenMP SIMD flags: ${_hare_simd_flags}")
            add_library(hare_coarse_omp OBJECT src/hare_coarse_scan.cpp)
            target_include_directories(hare_coarse_omp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
            target_compile_definitions(hare_coarse_omp PRIVATE HARE_LAB_SCAN=scan_omp_simd HARE_LAB_OMP=1)
            target_compile_options(hare_coarse_omp PRIVATE
                -O3 -fno-lto -fno-fast-math -fno-signed-zeros -fno-trapping-math
                -fassociative-math -ffp-contract=fast ${_hare_simd_flags}
                -Werror=unknown-pragmas ${_hare_pragma_warning})
            set_target_properties(hare_coarse_omp PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                target_compile_options(hare_coarse_omp PRIVATE
                    -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize)
            endif()
            target_sources(hare_coarse_kernels PRIVATE $<TARGET_OBJECTS:hare_coarse_omp>)
            target_compile_definitions(hare_coarse_lab PRIVATE HARE_LAB_HAVE_OMP=1)
        endif()
        add_test(NAME hare_coarse_lab_smoke COMMAND hare_coarse_lab --self-test)
        # Test the library directly without linking the inference/index stack.
        add_executable(hare_kernel_library_test tests/hare_kernel_library.cpp)
        target_link_libraries(hare_kernel_library_test PRIVATE hare_coarse_kernels)
        target_compile_options(hare_kernel_library_test PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        set_target_properties(hare_kernel_library_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        add_test(NAME hare_kernel_library COMMAND hare_kernel_library_test)
        add_executable(hare_scoring_test tests/hare_scoring.cpp)
        target_link_libraries(hare_scoring_test PRIVATE hare_coarse_kernels)
        target_compile_options(hare_scoring_test PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        set_target_properties(hare_scoring_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        add_test(NAME hare_scoring COMMAND hare_scoring_test)

        # Immutable graph-free reference consumer, separate from the kernels.
        add_library(hare_memory_index STATIC src/hare_memory_index.cpp)
        target_link_libraries(hare_memory_index PUBLIC hare_coarse_kernels)
        target_compile_options(hare_memory_index PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        set_target_properties(hare_memory_index PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        add_executable(hare_memory_index_test tests/hare_memory_index.cpp)
        target_link_libraries(hare_memory_index_test PRIVATE hare_memory_index Threads::Threads)
        target_compile_options(hare_memory_index_test PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        set_target_properties(hare_memory_index_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        add_test(NAME hare_memory_index COMMAND hare_memory_index_test)
        add_executable(hare_snapshot_test tests/hare_snapshot.cpp)
        target_link_libraries(hare_snapshot_test PRIVATE hare_memory_index Threads::Threads)
        target_compile_options(hare_snapshot_test PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        set_target_properties(hare_snapshot_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        add_test(NAME hare_snapshot COMMAND hare_snapshot_test)
        # Reuse Schmate's OffsetEntry, with no model or IB linkage.
        add_library(hare_bound_segment STATIC src/hare_bound_segment.cpp src/hare_bound_bundle.cpp)
        target_link_libraries(hare_bound_segment PUBLIC hare_memory_index)
        target_compile_options(hare_bound_segment PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        set_target_properties(hare_bound_segment PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        add_executable(hare_bound_segment_test tests/hare_bound_segment.cpp)
        target_link_libraries(hare_bound_segment_test PRIVATE hare_bound_segment Threads::Threads)
        target_compile_options(hare_bound_segment_test PRIVATE
                               -O3 -fno-fast-math -ffp-contract=off -fno-lto)
        set_target_properties(hare_bound_segment_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        add_test(NAME hare_bound_segment COMMAND hare_bound_segment_test)
        if(UNIX)
            add_library(hare_manifest STATIC src/hare_manifest.cpp)
            target_link_libraries(hare_manifest PUBLIC hare_bound_segment)
            target_compile_options(hare_manifest PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_manifest PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            add_executable(hare_manifest_test tests/hare_manifest.cpp)
            target_link_libraries(hare_manifest_test PRIVATE hare_manifest Threads::Threads)
            target_compile_options(hare_manifest_test PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_manifest_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            add_test(NAME hare_manifest COMMAND hare_manifest_test)
            set_tests_properties(hare_manifest PROPERTIES TIMEOUT 60)
            add_library(hare_source_view STATIC src/hare_source_view.cpp)
            target_link_libraries(hare_source_view PUBLIC hare_manifest)
            target_compile_options(hare_source_view PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_source_view PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            add_executable(hare_source_view_test tests/hare_source_view.cpp)
            # Exercise the real OffsetFile and FileSentenceStore, with no
            # model weights, graph construction or IB bridge required.
            target_link_libraries(hare_source_view_test PRIVATE hare_source_view sbert_core Threads::Threads)
            target_compile_options(hare_source_view_test PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_source_view_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            add_test(NAME hare_source_view COMMAND hare_source_view_test)
            add_library(hare_deferred_append STATIC src/hare_deferred_append.cpp)
            target_link_libraries(hare_deferred_append PUBLIC hare_manifest)
            target_compile_options(hare_deferred_append PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_deferred_append PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            add_executable(hare_deferred_append_test tests/hare_deferred_append.cpp)
            target_link_libraries(hare_deferred_append_test PRIVATE hare_deferred_append Threads::Threads)
            target_compile_options(hare_deferred_append_test PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_deferred_append_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            add_test(NAME hare_deferred_append COMMAND hare_deferred_append_test)
            add_library(hare_durable_append STATIC src/hare_durable_append.cpp)
            target_link_libraries(hare_durable_append PUBLIC hare_manifest)
            target_compile_options(hare_durable_append PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_durable_append PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            add_executable(hare_durable_append_test tests/hare_durable_append.cpp)
            target_link_libraries(hare_durable_append_test PRIVATE hare_durable_append Threads::Threads)
            target_compile_options(hare_durable_append_test PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_durable_append_test PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
            add_test(NAME hare_durable_append COMMAND hare_durable_append_test)
            set_tests_properties(hare_durable_append PROPERTIES TIMEOUT 60)
            add_executable(hare_check tools/hare_check.cpp)
            target_link_libraries(hare_check PRIVATE hare_memory_index)
            target_compile_options(hare_check PRIVATE
                                   -O3 -fno-fast-math -ffp-contract=off -fno-lto)
            set_target_properties(hare_check PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
        endif()
    endif()

    # Standalone measured configuration selector; no model/codec dependencies.
    add_executable(hare_tune tools/hare_tune.cpp)
    target_include_directories(hare_tune PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME hare_tune_selection COMMAND hare_tune --self-test)
    # Manual two-shard PASS compaction benchmark; excludes model inference.
    # Deliberately not registered with CTest.
    add_executable(packed_merge_bench tests/packed_merge_bench.cpp)
    target_link_libraries(packed_merge_bench PRIVATE sbert_core Threads::Threads)
    # No model weights required: check the binary export contract.
    add_executable(fvecs_export_test tests/fvecs_export.cpp)
    target_include_directories(fvecs_export_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME fvecs_export COMMAND fvecs_export_test)
endif()

# =========================
# SHARED LIB
# =========================
add_library(sbert_shared SHARED ${CORE_SOURCES})


# ─────────────────────────────────────────────
# Resolve the true physical path of the ib symlink
# ─────────────────────────────────────────────
get_filename_component(IB_PHYSICAL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/ib/src" REALPATH)

# Diagnostic verification print
message(STATUS "[Schmate Config] Resolved ib/src realpath to: ${IB_PHYSICAL_SRC}")


target_include_directories(sbert_shared BEFORE
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include        # engine headers
        ${CMAKE_CURRENT_SOURCE_DIR}/bert.cpp       # Pulls bert.h cleanly
        ${CMAKE_CURRENT_SOURCE_DIR}/bert.cpp/ggml  # Pulls matching ggml.h cleanly
)

target_link_libraries(sbert_shared
    PUBLIC
        bert
        ggml
)

set_target_properties(sbert_shared PROPERTIES
    OUTPUT_NAME "sbert"
)

# =========================
# Threadpool
# =========================
if(USE_THREADPOOL)
    target_compile_definitions(sbert_core PUBLIC USE_THREADPOOL)
    target_compile_definitions(sbert_shared PUBLIC USE_THREADPOOL)
endif()

# =========================
# OpenMP
# =========================
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(sbert_core PUBLIC OpenMP::OpenMP_CXX)
    target_link_libraries(sbert_shared PUBLIC OpenMP::OpenMP_CXX)
endif()

# =========================
# Executables
# =========================
add_executable(sbert_search src/main.cpp)
add_executable(config_editor utils/config_editor.cpp)
add_executable(test_reconstruct tests/test_reconstruct.cpp)
add_executable(vector_background utils/vector_background.cpp)
# Export real text embeddings as standard .fvecs for RaBitQ benchmarking.
# Standalone tool: no production HNSW/HIX changes.
add_executable(schmate_fvecs utils/schmate_fvecs.cpp)
target_link_libraries(schmate_fvecs PRIVATE sbert_core)
foreach(utility config_editor test_reconstruct vector_background)
    target_sources(${utility} PRIVATE src/StandaloneSentenceStore.cpp)
endforeach()
target_link_libraries(vector_background PRIVATE sbert_core)

option(SCHMATE_BUILD_Q8_TESTS "Build model-independent Q8 and floating PASS regressions" OFF)
if(SCHMATE_BUILD_Q8_TESTS)
    enable_testing()
    add_subdirectory(tests/q8)
endif()

# =========================
# Link executables → shared lib
# =========================
target_link_libraries(sbert_search PRIVATE sbert_shared)
target_link_libraries(config_editor PRIVATE sbert_shared)
target_link_libraries(test_reconstruct PRIVATE sbert_shared)

# =========================
# Optimization
# =========================
#target_compile_options(sbert_core PRIVATE -O3)
#target_compile_options(sbert_shared PRIVATE -O3)

# =========================
# macOS specific fixes
# =========================
if(APPLE)
    # Enable rpath globally
    set(CMAKE_MACOSX_RPATH ON)

    # Shared lib install name
    set_target_properties(sbert_shared PROPERTIES
        INSTALL_NAME_DIR "@rpath"
	VERSION 2.0
	SOVERSION 2
    )

    # Crucial Fix: Let your executables discover both your shared lib 
    # AND the newly compiled nested GGML dylibs at runtime.
    set_target_properties(sbert_search config_editor test_reconstruct PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        BUILD_RPATH "@loader_path"
        INSTALL_RPATH "@executable_path"
    )

    # Accelerate framework (GGML handles this internally now, but kept if your core source needs it)
    target_link_libraries(sbert_core PUBLIC "-framework Accelerate")
    target_link_libraries(sbert_shared PUBLIC "-framework Accelerate")
endif()

target_link_options(sbert_shared PRIVATE
    "-Wl,-undefined,dynamic_lookup"
)

# =========================
# EXTENDED LIB
# =========================
add_library(sbert_extended SHARED ${EXTENDED_SOURCES})

set_target_properties(sbert_extended PROPERTIES
    VERSION 2.0
    SOVERSION 2
)

# Apply to sbert_extended (or whichever target compiles BertIndex.cpp)
target_include_directories(sbert_extended BEFORE
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include        # Crucial: Maps absolutely to /Volumes/Celeritas/CoreQuarry/Schmate/include
        ${CMAKE_CURRENT_SOURCE_DIR}/bert.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/bert.cpp/ggml
        ${CMAKE_SOURCE_DIR}/include
        ${IB_PHYSICAL_SRC}                         # True physical path to common.hxx
        lib/src

)

target_link_libraries(sbert_extended
    PUBLIC
        bert
        ggml
)

target_link_options(sbert_extended PRIVATE
    "-Wl,-undefined,dynamic_lookup"
)

set_target_properties(sbert_extended PROPERTIES
    OUTPUT_NAME "schmate"
)



# ==========================================
# macOS Runtime Dependency Paths (RPATH Fixing)
# ==========================================
if(APPLE)
    # 1. Force RPATH on globally
    set(CMAKE_MACOSX_RPATH ON)

    # 2. Tell the shared libraries to register themselves as relocatable
    set_target_properties(sbert_shared sbert_extended PROPERTIES
        INSTALL_NAME_DIR "@rpath"
    )

    # 3. Hard-code search zones inside your CLI Executables
    # This instructs dyld to search exactly where the executable runs, 
    # as well as inside the nested build artifact output directories.
    set_target_properties(sbert_search config_editor test_reconstruct PROPERTIES
        BUILD_WITH_INSTALL_RPATH FALSE
        BUILD_RPATH "@loader_path;@loader_path/bert.cpp;@loader_path/bert.cpp/ggml/src"
        INSTALL_RPATH "@executable_path;@executable_path/bert.cpp;@executable_path/bert.cpp/ggml/src"
    )

    # 4. Accelerate framework binding
    target_link_libraries(sbert_core PUBLIC "-framework Accelerate")
    target_link_libraries(sbert_shared PUBLIC "-framework Accelerate")
endif()

# Explicit experimental dispatch; default builds remain HNSW-only.
# The HARE archive is currently built by the energy-test configuration.
if(SCHMATE_ENABLE_HARE_READER)
    if(NOT TARGET hare_source_view)
        message(FATAL_ERROR "SCHMATE_ENABLE_HARE_READER requires SCHMATE_BUILD_ENERGY_TESTS=ON and supported UNIX GNU/Clang")
    endif()
    foreach(target sbert_core sbert_shared sbert_extended)
        target_compile_definitions(${target} PRIVATE SCHMATE_ENABLE_HARE_READER=1)
        target_link_libraries(${target} PUBLIC hare_source_view hare_durable_append)
    endforeach()
    add_executable(hare_bert_reader_test tests/hare_bert_reader.cpp
                   src/StandaloneSentenceStore.cpp)
    target_link_libraries(hare_bert_reader_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME hare_bert_reader COMMAND hare_bert_reader_test)
    add_executable(hare_bert_writer_test tests/hare_bert_writer.cpp
                   src/StandaloneSentenceStore.cpp)
    target_link_libraries(hare_bert_writer_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME hare_bert_writer COMMAND hare_bert_writer_test)
    add_executable(hare_manager_test tests/hare_manager.cpp
                   src/StandaloneSentenceStore.cpp)
    target_link_libraries(hare_manager_test PRIVATE sbert_core Threads::Threads)
    add_test(NAME hare_manager COMMAND hare_manager_test)

    # Real managed-reader benchmark. The tiny smoke run validates the
    # fixture and equality of all paths, not a latency threshold.
    add_executable(hare_managed_bench tools/hare_managed_bench.cpp
                   src/StandaloneSentenceStore.cpp)
    target_link_libraries(hare_managed_bench PRIVATE sbert_core Threads::Threads)
    target_compile_options(hare_managed_bench PRIVATE
                           -O3 -fno-fast-math -ffp-contract=off -fno-lto)
    set_target_properties(hare_managed_bench PROPERTIES INTERPROCEDURAL_OPTIMIZATION FALSE)
    add_test(NAME hare_managed_bench_smoke COMMAND hare_managed_bench --smoke)
    set_tests_properties(hare_managed_bench_smoke PROPERTIES TIMEOUT 60)
    add_test(NAME hare_managed_concurrent_smoke COMMAND hare_managed_bench --concurrent-smoke)
    set_tests_properties(hare_managed_concurrent_smoke PROPERTIES TIMEOUT 60)
    add_test(NAME hare_managed_append_only_smoke COMMAND hare_managed_bench --append-only-smoke)
    set_tests_properties(hare_managed_append_only_smoke PROPERTIES TIMEOUT 60)
    add_test(NAME hare_managed_tombstone_smoke COMMAND hare_managed_bench --tombstone-smoke)
    set_tests_properties(hare_managed_tombstone_smoke PROPERTIES TIMEOUT 60)
    add_test(NAME hare_managed_tombstone_clustered_smoke COMMAND hare_managed_bench --tombstone-clustered-smoke)
    set_tests_properties(hare_managed_tombstone_clustered_smoke PROPERTIES TIMEOUT 60)
endif()
