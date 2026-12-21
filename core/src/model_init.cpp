// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

// Device-only Model initialization: QNN backend load, HTP path resolution, and
// graph setup. Separated from model.cpp so that file's CPU-reachable code can
// be measured by the coverage surface without pulling in QNN/HTP dependencies.

#include <cstdarg>
#include <cstring>

#include "QnnConfig.hpp"
#include "llm/llm_spec_loader.h"  // parseHtpCoreCount, resolveHtpPerfConfig
#include "logging.h"
#include "model.h"
#include "qnn-utils.hpp"
#include "runtime.h"

namespace geniex {

// Bridges QNN's va_list callback into geniex logging. Uses vsnprintf rather than
// a variadic wrapper because QNN delivers an already-formatted va_list. Prefixes
// "[QNN] " to distinguish QNN-internal messages from library-originated ones.
static constexpr size_t kQnnLogBufSize = 1024;

// Some QNN messages arrive at ERROR level but are not actionable:
//
//   * teardown artifacts — when the HTP context is freed, FastRPC may report that
//     a buffer it already reclaimed "failed to unmap" (error 0x3a /
//     AEE_ENOSUCHMAP);
//   * "[ERROR][SetBufName][SW|NSW] status=-1" — the HTP backend tries to attach a
//     debug name to each graph I/O buffer and the shipped context binaries carry
//     no name table, so it reports -1 once per tensor. The SDK's own qnn-net-run
//     prints the same lines against these binaries and still exits 0 with correct
//     output, so it is a property of the assets, not of this runtime.
//
// Both fire on every single run and only alarm users, so drop them before they
// reach the log sink. Matching stays narrow on purpose: a broad filter here would
// hide real QNN errors, which are the main diagnostic signal when a graph fails.
static bool isBenignQnnMessage(const char* msg) {
    static constexpr const char* kBenignSubstrings[] = {
        "fastrpc memory failed to unmap",
        "fastrpc memory unmap error reporting failed",
        "UnMapping buffer fd",
        "[SetBufName]",
    };
    for (const char* needle : kBenignSubstrings) {
        if (std::strstr(msg, needle) != nullptr) return true;
    }
    return false;
}

static void qnnLogCallback(const char* fmt, uint32_t level, uint64_t /*timestamp*/, va_list args) {
    char buf[kQnnLogBufSize];
    vsnprintf(buf, sizeof(buf), fmt, args);

    if (isBenignQnnMessage(buf)) return;

    // QNN numeric levels: 1=ERROR, 2=WARN, 3=INFO, 4=VERBOSE, 5=DEBUG.
    LogLevel mapped;
    switch (level) {
        case 1:
            mapped = LogLevel::Error;
            break;
        case 2:
            mapped = LogLevel::Warn;
            break;
        case 3:
            mapped = LogLevel::Info;
            break;
        case 4:
            mapped = LogLevel::Trace;
            break;
        default:
            mapped = LogLevel::Debug;
            break;
    }

    if (geniex_log_callback) {
        auto msg = fmt::format("[QNN] {}", buf);
        geniex_log_callback(mapped, msg.c_str());
    }
}

// ModelConfig::num_cores, else the size of the htp_backend_ext_config.json
// `devices[].cores` list (so hand-built configs still get the bundle's count).
static uint32_t requestedHtpCores(const ModelConfig& model_cfg) {
    if (model_cfg.num_cores != 0) return model_cfg.num_cores;
    if (model_cfg.htp_config_path.empty()) return 0;
    return parseHtpCoreCount(model_cfg.htp_config_path);
}

// Multicore is a device-creation setting: a binary compiled for N cores (num_nsps)
// loads only on a device created with exactly N, and QnnApi sizes the device from
// the binaries (falling back to `configured`). Setting
// QNN_HTP_GRAPH_CONFIG_OPTION_NUM_CORES on prebuilt graphs does not repartition them.
void Model::reportHtpCores(uint32_t configured) {
    const uint32_t binary_cores = api_->binaryHtpCores();
    const uint32_t wanted       = api_->requestedHtpCores();
    const uint32_t device_cores = api_->deviceNumCores();
    GENIEX_LOG_INFO("HTP cores: platform {}, context binaries {}, device {} (0 = not reported)",
        api_->getHtpDeviceNumCores(),
        binary_cores,
        device_cores);
    if (binary_cores > 0 && configured > 0 && configured != binary_cores) {
        GENIEX_LOG_WARN(
            "num_cores / htp_backend_ext_config.json asks for {} HTP core(s) but the context binaries "
            "were compiled for {}; using {}",
            configured,
            binary_cores,
            binary_cores);
    }
    if (wanted > 1 && device_cores != wanted) {
        GENIEX_LOG_WARN("Wanted {} HTP cores but the device has {}; {}-core context binaries will not load",
            wanted,
            device_cores,
            wanted);
    }
}

bool Model::initialize(const QnnRuntimeConfig& runtime_cfg, const ModelConfig& model_cfg) {
    if (initialized_) return true;
    model_cfg_ = model_cfg;

    // Must precede any QNN stub load, including when the caller pinned every path and
    // resolveHtpPaths() returns early.
    ensure_fastrpc_alias();

    QnnRuntimeConfig resolved_cfg = runtime_cfg;
    resolveHtpPaths(resolved_cfg);

    api_ = std::make_unique<QnnApi>();

    io_tensor_ = std::make_shared<IOTensor>(BufferAlloc::SHARED_BUFFER, api_->getQnnInterfaceVer());
    api_->setIOTensorBufferMgr(io_tensor_.get());

    // extensions_path is kept for source compatibility only; no extensions library
    // is loaded any more (see the note in QnnApi::initialize).
    if (resolved_cfg.extensions_path.has_value() && !resolved_cfg.extensions_path->empty()) {
        GENIEX_LOG_INFO("extensions_path is ignored; HTP config is applied via the QNN C API directly");
    }

    // Bundle htp_backend_ext_config.json knobs are defaults; anything the caller
    // set on model_cfg wins over them.
    const HtpPerfConfig htp_perf = resolveHtpPerfConfig(model_cfg);

    // Before initializeHtp(), which creates the device.
    const uint32_t requested_cores = requestedHtpCores(model_cfg);
    api_->setRequestedHtpCores(requested_cores);
    api_->setMaxContextLength(model_cfg.max_context_length);

    const bool ok = api_->initializeHtp(resolved_cfg.backend_path.value(),
        model_cfg.model_paths,
        htp_perf,
        {},
        true,
        resolved_cfg.system_lib_path.value_or(""),
        resolved_cfg.debug,
        0,
        0,
        model_cfg.mmap_context_bins,
        false,
        model_cfg.file_read_budget_mb,
        true,
        false,
        {},
        false,
        false,
        static_cast<uint32_t>(resolved_cfg.log_level),
        qnnLogCallback,
        model_cfg.enable_optrace,
        model_cfg.optrace_output_path);

    if (!ok) {
        return false;
    }

    if (api_->perfVoteApplied()) {
        GENIEX_LOG_INFO("HTP power vote applied (perf_profile={}, rpc_control_latency={}us)",
            static_cast<int>(htp_perf.profile),
            htp_perf.rpc_control_latency_us);
    } else {
        GENIEX_LOG_WARN("HTP power vote was NOT applied; the NSP runs at the backend default power state");
    }

    reportHtpCores(requested_cores);

    auto quallaPerf = qualla::QnnUtils::qnnToQuallaPerformanceProfile(htp_perf.profile);
    api_->setPerfProfile(quallaPerf);

    qnn_wrapper_api::GraphInfo_t** graphs_info = api_->getGraphsInfo();
    const uint32_t                 count       = api_->getGraphsCount();

    graphs_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        qnn_wrapper_api::GraphInfo_t* g   = graphs_info[i];
        Qnn_ContextHandle_t           ctx = api_->getContexts(g);
        graphs_.emplace_back(g, api_.get(), io_tensor_.get());
        if (!graphs_.back().setup(ctx)) {
            return false;
        }
    }

    if (!onInitialized()) {
        return false;
    }

    initialized_ = true;
    return true;
}

}  // namespace geniex
