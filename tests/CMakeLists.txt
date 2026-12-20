# Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

# CPU-only unit tests for geniex-qairt. Enabled with -DGENIEX_BUILD_TESTS=ON.
# Layout mirrors core/src/; shared fixtures + doubles live in tests/testing/.

include(CTest)
include(FetchContent)

# ── GoogleTest ───────────────────────────────────────────────────────────────
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.15.2
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)  # match MSVC shared CRT
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)  # provides gtest_discover_tests()

# gtest-printers.h's char8_t/char32_t Unicode-literal fallback trips
# -Wcharacter-conversion (an error by default on newer clang-cl); this is
# vendored code we don't control, not a defect in our own sources, so
# silence it on the four GoogleTest targets rather than repo-wide.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    foreach(_gtest_target gtest gtest_main gmock gmock_main)
        if(TARGET ${_gtest_target})
            target_compile_options(${_gtest_target} PRIVATE
                $<IF:$<BOOL:${MSVC}>,/clang:-Wno-character-conversion,-Wno-character-conversion>)
        endif()
    endforeach()
endif()

# ── Coverage instrumentation (opt-in: -DGENIEX_COVERAGE=ON) ──────────────────
# Applied only to the test targets, which compile core/src directly, so the
# instrumented region is exactly the code under test. clang-cl only.
if(GENIEX_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR
            "GENIEX_COVERAGE requires a Clang toolchain. Re-run cmake with "
            "-T ClangCL (Visual Studio generator) or a clang/clang-cl compiler.")
    endif()
    # clang-cl needs the flags forwarded via /clang:; plain clang takes them
    # directly. The linker needs them too, to emit the profile runtime.
    if(MSVC)  # clang-cl presents an MSVC-style driver
        set(GENIEX_COVERAGE_COMPILE_FLAGS
            /clang:-fprofile-instr-generate /clang:-fcoverage-mapping)
        set(GENIEX_COVERAGE_LINK_FLAGS -fprofile-instr-generate)
    else()
        set(GENIEX_COVERAGE_COMPILE_FLAGS
            -fprofile-instr-generate -fcoverage-mapping)
        set(GENIEX_COVERAGE_LINK_FLAGS -fprofile-instr-generate)
    endif()
endif()

# ── Helper: register one unit-test executable ────────────────────────────────
# geniex_add_unit_test(<name> SOURCES <a.cpp>... [LIBS <lib>...])
function(geniex_add_unit_test NAME)
    cmake_parse_arguments(ARG "" "" "SOURCES;LIBS" ${ARGN})
    add_executable(${NAME} ${ARG_SOURCES})
    target_link_libraries(${NAME} PRIVATE GTest::gtest_main ${ARG_LIBS})
    target_include_directories(${NAME} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/core/include
        ${GENIEX_INCLUDE_DIRS}
        # Header-only transitive deps from core/include/types.h. We do NOT link
        # geniex-proc: its tokenizers-cpp/sentencepiece/abseil build tree blows
        # past the Windows 260-char MAX_PATH limit.
        ${CMAKE_SOURCE_DIR}/third-party/geniex-proc/include
        ${CMAKE_SOURCE_DIR}/third-party/geniex-proc/third-party/xtensor/include
        ${CMAKE_SOURCE_DIR}/third-party/geniex-proc/third-party/xtl/include
    )
    target_compile_definitions(${NAME} PRIVATE ${GENIEX_COMPILE_DEFS})
    # We compile geniex_core/geniex_vlm TUs directly into the test exe, so the
    # export macros must resolve to dllexport (definition), not dllimport.
    if(WIN32)
        target_compile_definitions(${NAME} PRIVATE geniex_core_EXPORTS geniex_vlm_EXPORTS)
    endif()
    if(GENIEX_COVERAGE)
        target_compile_options(${NAME} PRIVATE ${GENIEX_COVERAGE_COMPILE_FLAGS})
        target_link_options(${NAME} PRIVATE ${GENIEX_COVERAGE_LINK_FLAGS})
    endif()
    set_target_properties(${NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    gtest_discover_tests(${NAME}
        # PRE_TEST avoids a GoogleTestAddTests bug that mis-splits VS install
        # paths containing spaces ("Microsoft Visual Studio") at build time.
        DISCOVERY_MODE PRE_TEST
        PROPERTIES
            LABELS  "unit;cpu"
            TIMEOUT 60
    )
endfunction()

# ── Pure-logic suites (no test doubles) ──────────────────────────────────────
geniex_add_unit_test(tts_pipeline_test SOURCES core/pipeline/tts_pipeline_test.cpp)
geniex_add_unit_test(execution_profile_test SOURCES core/execution_profile_test.cpp)
geniex_add_unit_test(phonon_bundle_test SOURCES core/phonon_bundle_test.cpp)
target_include_directories(phonon_bundle_test PRIVATE "${CMAKE_SOURCE_DIR}/models"
    "${CMAKE_SOURCE_DIR}/third-party/geniex-proc/third-party")

if(GENIEX_BUILD_TTS)
    add_executable(phonon_device_test phonon_device_test.cpp)
    target_link_libraries(phonon_device_test PRIVATE GTest::gtest_main geniex_tts)
    set_target_properties(phonon_device_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    gtest_discover_tests(phonon_device_test DISCOVERY_MODE PRE_TEST PROPERTIES LABELS "device;npu" TIMEOUT 120)
endif()
geniex_add_unit_test(utils_test
    SOURCES
        core/utils_test.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
)

geniex_add_unit_test(threadpool_test
    SOURCES
        core/threadpool_test.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
)

# HTP runtime folder precedence. selectHtpDir is pure, so this needs no device.
# runtime.cpp supplies ensure_fastrpc_alias (a no-op off Linux) and geniex_core_dir.
geniex_add_unit_test(runtime_test
    SOURCES
        core/runtime_test.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
)

# ── Graph round-trips (real Graph + link-time QnnApi stub) ───────────────────
geniex_add_unit_test(graph_test
    SOURCES
        core/graph_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
)

# ── LLM CPU-side input providers (real Graph + link-time QnnApi stub) ─────────
geniex_add_unit_test(input_provider_test
    SOURCES
        core/llm/input_provider_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
)

# ── KV cache byte layouts (flat / HMX-tiled addressing, restride, rebase) ────
geniex_add_unit_test(kv_layout_test
    SOURCES
        core/llm/kv_layout_test.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
)

# ── KeyDiff token scoring/selection (pure functions, no QNN/graph dependency) ─
geniex_add_unit_test(kv_eviction_test
    SOURCES
        core/llm/kv_eviction_test.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
)

# ── LLM pure-math utilities (RoPE variants, masking, tensor helpers) ─────────
geniex_add_unit_test(llm_utils_test
    SOURCES
        core/llm/llm_utils_test.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
)

# ── Model accessors + applyConnections (real Graph + link-time QnnApi stub) ──
# model_init.cpp is included so Model::initialize() links (it is never called
# by model_test). stub_qnnapi.cpp satisfies all QNN SDK symbols it references.
# model_init.cpp reads the bundle core count via llm/llm_spec_loader.h, which
# pulls the spec-loader/provider/model TUs into the link (same set as
# llm_spec_loader_test below).
geniex_add_unit_test(model_test
    SOURCES
        core/model_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
    LIBS
        geniex-proc
)

# ── LLM bundle/spec loading (parseHtpCoreCount, modelConfigFromDirectory) ────
# llm_spec_loader.cpp pulls the provider/model TUs, so the source list matches
# llm_model_test minus its orchestration test file.
geniex_add_unit_test(llm_spec_loader_test
    SOURCES
        core/llm/llm_spec_loader_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
    LIBS
        geniex-proc
)

# ── LLM prefill/decode orchestration (real LLMModel + link-time QnnApi stub) ──
# model_init.cpp included for link completeness; never called. See model_test note above.
# speculative_llm_model.cpp is linked because testable_llm_model.hpp defines
# TestableSpeculativeLLMModel, whose vtable now references the subclass's
# createInputProviders override.
geniex_add_unit_test(llm_model_test
    SOURCES
        core/llm/llm_model_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/speculative_llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
    LIBS
        geniex-proc
)

# ── SpeculativeLLMModel batched/tree decode (real subclass + QnnApi stub) ─────
# The batched/tree-decode + row-commit + stride-toggle primitives EAGLE drives.
# model_init.cpp included for link completeness; never called.
geniex_add_unit_test(speculative_llm_model_test
    SOURCES
        core/llm/speculative_llm_model_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/speculative_llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
    LIBS
        geniex-proc
)

# ── EAGLE speculative decoder (two fixture-backed LLMModels + QnnApi stub) ────
# eagle_model.cpp drives a target and a draft LLMModel; both are injected as CPU
# graph fixtures. model_init.cpp and eagle_model_init.cpp are included for link
# completeness (their device-only initialize() paths are never called).
geniex_add_unit_test(eagle_model_test
    SOURCES
        core/llm/eagle_model_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/eagle_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/eagle_model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/speculative_llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
    LIBS
        geniex-proc
)

# ── LLMPipeline over a scripted fake generator (no QNN) ──────────────────────
# llm_pipeline.cpp references LLMModel for its optional capabilities, so the
# LLMModel TUs link here too. model_init.cpp is included for link completeness;
# never called.
geniex_add_unit_test(llm_pipeline_test
    SOURCES
        core/pipeline/llm_pipeline_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/pipeline/llm_pipeline.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/speculative_llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
    LIBS
        geniex-proc
)

# ── qwen3_eaglet genie_config parser (header-only adapter, no device) ────────
# parseEagletConfig lives in models/qwen3_eaglet/qwen3_eaglet.h, whose includes
# pull in the full EagleModel/LLMModel chain (inline makeModel constructs them),
# so the same core TUs as eagle_model_test must link even though only the
# header-only parser is exercised. QnnApi is satisfied by the link-time stub.
geniex_add_unit_test(qwen3_eaglet_test
    SOURCES
        models/qwen3_eaglet_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/eagle_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/eagle_model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/speculative_llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
    LIBS
        geniex-proc
)
target_include_directories(qwen3_eaglet_test PRIVATE
    ${CMAKE_SOURCE_DIR}/models/qwen3_eaglet
)

# ── dispatch routing (models/dispatch.h) ────────────────────────────────────
# dispatch.h is header-only and, before this test, included by nothing -- so its
# inline bodies were never compiled. Including it here type-checks them and
# exercises the fallback guards, which return before any backend work.
#
# Its includes pull the gemma4 / SSD / VLM factories, so those TUs must link even
# though only the LLM entry point is called. QnnApi is satisfied by the link-time
# stub; needs GENIEX_BUILD_VLM for the vision sources.
if(GENIEX_BUILD_VLM)
    geniex_add_unit_test(dispatch_test
        SOURCES
            models/dispatch_test.cpp
            testing/stub_qnnapi.cpp
            ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
            ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
            ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
            ${CMAKE_SOURCE_DIR}/core/src/model.cpp
            ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
            ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
            ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/speculative_llm_model.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/eagle_model.cpp
            ${CMAKE_SOURCE_DIR}/core/src/llm/eagle_model_init.cpp
            ${CMAKE_SOURCE_DIR}/core/src/pipeline/llm_pipeline.cpp
            ${CMAKE_SOURCE_DIR}/core/src/pipeline/vlm_pipeline.cpp
            ${CMAKE_SOURCE_DIR}/core/src/vlm/vlm_model.cpp
            ${CMAKE_SOURCE_DIR}/core/src/vlm/vlm_input_provider.cpp
            ${CMAKE_SOURCE_DIR}/core/src/vlm/vision_encoder.cpp
            ${CMAKE_SOURCE_DIR}/core/src/vlm/vit_utils.cpp
            ${CMAKE_SOURCE_DIR}/core/src/vlm/vlm_utils.cpp
            ${CMAKE_SOURCE_DIR}/models/llama3_2_ssd/ssd_model.cpp
            ${CMAKE_SOURCE_DIR}/models/gemma4/gemma4.cpp
            ${CMAKE_SOURCE_DIR}/models/qwen2_5_vl/qwen2_5_vl.cpp
            ${CMAKE_SOURCE_DIR}/models/qwen3_vl/qwen3_vl.cpp
            ${CMAKE_SOURCE_DIR}/models/intern3_5_vl/intern3_5_vl.cpp
            ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
            ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
            ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
            ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
            ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
        LIBS
            geniex-proc
            geniex-proc-vision
    )
    target_include_directories(dispatch_test PRIVATE ${CMAKE_SOURCE_DIR}/models)
endif()

# ── VLM pure-math utilities (no test doubles) ────────────────────────────────
geniex_add_unit_test(vit_utils_test
    SOURCES
        core/vlm/vit_utils_test.cpp
        ${CMAKE_SOURCE_DIR}/core/src/vlm/vit_utils.cpp
)

geniex_add_unit_test(vlm_utils_test
    SOURCES
        core/vlm/vlm_utils_test.cpp
        ${CMAKE_SOURCE_DIR}/core/src/vlm/vlm_utils.cpp
)

# ── VLM input providers (real Graph + link-time QnnApi stub) ─────────────────
geniex_add_unit_test(vlm_input_provider_test
    SOURCES
        core/vlm/vlm_input_provider_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/vlm/vlm_input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
    LIBS
        geniex-proc
)

# ── VLM prefill/decode orchestration (real VLMModel + link-time QnnApi stub) ──
# model_init.cpp included for link completeness; never called. See model_test note above.
geniex_add_unit_test(vlm_model_test
    SOURCES
        core/vlm/vlm_model_test.cpp
        testing/stub_qnnapi.cpp
        ${CMAKE_SOURCE_DIR}/core/src/vlm/vlm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/vlm/vlm_input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/vlm/vision_encoder.cpp
        ${CMAKE_SOURCE_DIR}/core/src/graph.cpp
        ${CMAKE_SOURCE_DIR}/core/src/utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/logging.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/model_init.cpp
        ${CMAKE_SOURCE_DIR}/core/src/runtime.cpp
        ${CMAKE_SOURCE_DIR}/core/src/threadpool.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_model.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_layout.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/kv_eviction.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_utils.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/llm_spec_loader.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/input_provider.cpp
        ${CMAKE_SOURCE_DIR}/core/src/llm/quantized_lut.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/IOTensor.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/ClientBuffer.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/RpcMem.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/dlwrap.cpp
        ${CMAKE_SOURCE_DIR}/qnn-api/src/qnn-utils.cpp
    LIBS
        geniex-proc
)

