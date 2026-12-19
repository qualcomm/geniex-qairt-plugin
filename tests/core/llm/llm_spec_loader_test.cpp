// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause
//
// Bundle-parsing coverage for llm_spec_loader: parseHtpCoreCount, the
// htp_backend_ext_config.json → ModelConfig.num_cores wiring in
// modelConfigFromDirectory, and parseModelArchitecture. Pure filesystem + JSON
// logic; no QNN runtime.

#include "llm/llm_spec_loader.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace geniex {
namespace {

namespace fs = std::filesystem;

class SpecLoaderBundleTest : public ::testing::Test {
   protected:
    void SetUp() override {
        dir_ = fs::temp_directory_path() /
               ("geniex_spec_loader_test_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_" +
                   ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::create_directories(dir_);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    fs::path write(const std::string& name, const std::string& content) {
        fs::path p = dir_ / name;
        std::ofstream(p) << content;
        return p;
    }

    fs::path dir_;
};

constexpr const char* kSingleCoreConfig = R"({
  "devices": [
    {
      "soc_model": 77,
      "dsp_arch": "v73",
      "cores": [ { "core_id": 0, "perf_profile": "burst", "rpc_control_latency": 100 } ]
    }
  ],
  "memory": { "mem_type": "shared_buffer" },
  "context": { "weight_sharing_enabled": true }
})";

constexpr const char* kDualCoreConfig = R"({
  "devices": [
    {
      "soc_model": 77,
      "dsp_arch": "v73",
      "cores": [
        { "core_id": 0, "perf_profile": "burst", "rpc_control_latency": 100 },
        { "core_id": 1, "perf_profile": "burst", "rpc_control_latency": 100 }
      ]
    }
  ]
})";

TEST_F(SpecLoaderBundleTest, CoreCountMissingFileIsZero) {
    EXPECT_EQ(parseHtpCoreCount(dir_ / "nonexistent.json"), 0u);
}

TEST_F(SpecLoaderBundleTest, CoreCountMalformedJsonIsZero) {
    auto p = write("htp_backend_ext_config.json", "{ not json");
    EXPECT_EQ(parseHtpCoreCount(p), 0u);
}

TEST_F(SpecLoaderBundleTest, CoreCountNoDevicesKeyIsZero) {
    auto p = write("htp_backend_ext_config.json", R"({"memory": {"mem_type": "shared_buffer"}})");
    EXPECT_EQ(parseHtpCoreCount(p), 0u);
}

TEST_F(SpecLoaderBundleTest, CoreCountDevicesNotArrayIsZero) {
    auto p = write("htp_backend_ext_config.json", R"({"devices": {"cores": []}})");
    EXPECT_EQ(parseHtpCoreCount(p), 0u);
}

TEST_F(SpecLoaderBundleTest, CoreCountDeviceWithoutCoresIsZero) {
    auto p = write("htp_backend_ext_config.json", R"({"devices": [{"soc_model": 77}]})");
    EXPECT_EQ(parseHtpCoreCount(p), 0u);
}

TEST_F(SpecLoaderBundleTest, CoreCountSingleCore) {
    auto p = write("htp_backend_ext_config.json", kSingleCoreConfig);
    EXPECT_EQ(parseHtpCoreCount(p), 1u);
}

TEST_F(SpecLoaderBundleTest, CoreCountDualCore) {
    auto p = write("htp_backend_ext_config.json", kDualCoreConfig);
    EXPECT_EQ(parseHtpCoreCount(p), 2u);
}

TEST_F(SpecLoaderBundleTest, CoreCountTakesMaxAcrossDevices) {
    auto p = write("htp_backend_ext_config.json", R"({
      "devices": [
        { "cores": [ { "core_id": 0 } ] },
        { "cores": [ { "core_id": 0 }, { "core_id": 1 }, { "core_id": 2 } ] }
      ]
    })");
    EXPECT_EQ(parseHtpCoreCount(p), 3u);
}

TEST_F(SpecLoaderBundleTest, ModelConfigPicksUpCoreCountFromBundle) {
    write("tokenizer.json", "{}");
    write("model.bin", "stub");
    write("htp_backend_ext_config.json", kDualCoreConfig);

    ModelConfig cfg = modelConfigFromDirectory(dir_);
    EXPECT_EQ(cfg.num_cores, 2u);
    EXPECT_FALSE(cfg.htp_config_path.empty());
}

TEST_F(SpecLoaderBundleTest, ModelConfigDefaultsToZeroCoresWithoutHtpConfig) {
    write("tokenizer.json", "{}");
    write("model.bin", "stub");

    ModelConfig cfg = modelConfigFromDirectory(dir_);
    EXPECT_EQ(cfg.num_cores, 0u);
    EXPECT_TRUE(cfg.htp_config_path.empty());
}

// -- parseHtpConfig -----------------------------------------------------------
// These knobs used to be applied by QnnHtpNetRunExtensions; we now read them
// ourselves and hand them to the QNN C API, so the parsing is worth pinning down.
// Only keys the QAIRT schema marks "Used by qnn-net-run" are applied -- see
// <qairt-sdk>/docs/QAIRT-Docs/QNN/general/htp/htp_backend.html

TEST_F(SpecLoaderBundleTest, ParseHtpConfigReadsEveryLoadTimeKnob) {
    auto          p = write("htp.json", R"({
  "devices": [{"soc_model": 60, "dsp_arch": "v73",
               "cores": [{"core_id": 0, "perf_profile": "burst", "rpc_control_latency": 100,
                          "rpc_polling_time": 9999, "hmx_timeout_us": 300000,
                          "adaptive_polling_time": 42}]}],
  "memory": {"mem_type": "shared_buffer"}
})");
    HtpPerfConfig cfg;
    parseHtpConfig(p, cfg);
    EXPECT_EQ(cfg.profile, PerfProfile::BURST);
    EXPECT_EQ(cfg.rpc_control_latency_us, 100u);
    EXPECT_EQ(cfg.rpc_polling_time_us, 9999u);
    EXPECT_EQ(cfg.hmx_timeout_us, 300000u);
    EXPECT_EQ(cfg.adaptive_polling_time_us, 42u);
}

TEST_F(SpecLoaderBundleTest, ParseHtpConfigMapsEveryProfileName) {
    const std::pair<const char*, PerfProfile> cases[] = {
        {"low_balanced", PerfProfile::LOW_BALANCED},
        {"balanced", PerfProfile::BALANCED},
        {"default", PerfProfile::DEFAULT},
        {"high_performance", PerfProfile::HIGH_PERFORMANCE},
        {"sustained_high_performance", PerfProfile::SUSTAINED_HIGH_PERFORMANCE},
        {"burst", PerfProfile::BURST},
        {"extreme_power_saver", PerfProfile::EXTREME_POWER_SAVER},
        {"low_power_saver", PerfProfile::LOW_POWER_SAVER},
        {"power_saver", PerfProfile::POWER_SAVER},
        {"high_power_saver", PerfProfile::HIGH_POWER_SAVER},
        {"system_settings", PerfProfile::SYSTEM_SETTINGS},
    };
    for (const auto& [name, expected] : cases) {
        auto          p = write(std::string("htp_") + name + ".json",
            std::string(R"({"devices":[{"cores":[{"perf_profile":")") + name + R"("}]}]})");
        HtpPerfConfig cfg;
        cfg.profile = PerfProfile::INVALID;
        parseHtpConfig(p, cfg);
        EXPECT_EQ(cfg.profile, expected) << "perf_profile: " << name;
    }
}

TEST_F(SpecLoaderBundleTest, ParseHtpConfigKeepsDefaultOnUnknownProfile) {
    auto          p = write("htp.json", R"({"devices":[{"cores":[{"perf_profile":"ludicrous_speed"}]}]})");
    HtpPerfConfig cfg;
    parseHtpConfig(p, cfg);
    EXPECT_EQ(cfg.profile, PerfProfile::BURST);  // untouched
}

TEST_F(SpecLoaderBundleTest, ParseHtpConfigOnlyFirstCoreVotes) {
    auto          p = write("htp.json", R"({"devices":[{"cores":[
        {"core_id":0,"perf_profile":"power_saver","rpc_control_latency":42},
        {"core_id":1,"perf_profile":"burst","rpc_control_latency":999}]}]})");
    HtpPerfConfig cfg;
    parseHtpConfig(p, cfg);
    EXPECT_EQ(cfg.profile, PerfProfile::POWER_SAVER);
    EXPECT_EQ(cfg.rpc_control_latency_us, 42u);
}

// weight_sharing_enabled is annotated "Used by qnn-context-binary-generator during
// offline preparation": it is decided when the .bin is generated, so a runtime that
// loads a prebuilt binary must NOT try to apply it. It must also not warn -- ignoring
// it is correct behaviour, and a warning here would train people to ignore warnings.
TEST_F(SpecLoaderBundleTest, ParseHtpConfigIgnoresOfflinePreparationKeys) {
    auto          p = write("htp.json", R"({
  "graphs": [{"vtcm_mb": 8, "weights_packing": true, "num_cores": 4}],
  "context": {"weight_sharing_enabled": true},
  "devices": [{"soc_model": 60, "dsp_arch": "v73",
               "cores": [{"core_id": 0, "perf_profile": "burst"}]}]
})");
    HtpPerfConfig cfg;
    EXPECT_NO_THROW(parseHtpConfig(p, cfg));
    // The load-time key still lands...
    EXPECT_EQ(cfg.profile, PerfProfile::BURST);
    // ...and nothing offline leaked into the load-time knobs.
    EXPECT_EQ(cfg.rpc_control_latency_us, 0u);
    EXPECT_EQ(cfg.hmx_timeout_us, 0u);
}

TEST_F(SpecLoaderBundleTest, ParseHtpConfigMissingFileLeavesKnobsAlone) {
    HtpPerfConfig cfg;
    parseHtpConfig(dir_ / "does_not_exist.json", cfg);
    EXPECT_EQ(cfg.profile, PerfProfile::BURST);
    EXPECT_EQ(cfg.rpc_control_latency_us, 0u);
    EXPECT_EQ(cfg.rpc_polling_time_us, 0u);
}

TEST_F(SpecLoaderBundleTest, ParseHtpConfigMalformedJsonIsNotFatal) {
    auto          p = write("htp.json", "{ this is not json ");
    HtpPerfConfig cfg;
    EXPECT_NO_THROW(parseHtpConfig(p, cfg));
    EXPECT_EQ(cfg.profile, PerfProfile::BURST);
}

TEST_F(SpecLoaderBundleTest, ParseHtpConfigWarnsOnKeysItDoesNotApply) {
    // Keys that are neither applied nor documented offline-only must warn, so a bundle
    // relying on one is never silently downgraded.
    auto          p = write("htp.json", R"({
  "devices": [{"pd_session": "unsigned", "cores": [{"core_id": 0, "profiling_level": "basic"}]}],
  "context": {"share_resources": true, "reused_io_limit_mb": 32},
  "unexpected_section": {"a": 1}
})");
    HtpPerfConfig cfg;
    EXPECT_NO_THROW(parseHtpConfig(p, cfg));
    EXPECT_EQ(cfg.profile, PerfProfile::BURST);
}

// -- resolveHtpPerfConfig ------------------------------------------------------
// Model::initialize seeds HtpPerfConfig from ModelConfig and used to let
// parseHtpConfig unconditionally clobber it with the bundle's json -- these
// pin the fixed precedence: caller > bundle json > HtpPerfConfig's default.

TEST_F(SpecLoaderBundleTest, ResolveHtpPerfConfigCallerProfileOverridesBundle) {
    ModelConfig model_cfg;
    model_cfg.htp_config_path = write("htp.json", R"({"devices":[{"cores":[{"perf_profile":"burst"}]}]})").string();
    model_cfg.perf_profile    = PerfProfile::BALANCED;
    EXPECT_EQ(resolveHtpPerfConfig(model_cfg).profile, PerfProfile::BALANCED);
}

TEST_F(SpecLoaderBundleTest, ResolveHtpPerfConfigBundleProfileWinsWhenCallerSilent) {
    ModelConfig model_cfg;
    model_cfg.htp_config_path =
        write("htp.json", R"({"devices":[{"cores":[{"perf_profile":"power_saver"}]}]})").string();
    EXPECT_EQ(resolveHtpPerfConfig(model_cfg).profile, PerfProfile::POWER_SAVER);
}

TEST_F(SpecLoaderBundleTest, ResolveHtpPerfConfigDefaultsToBurstWithNoBundleAndNoCaller) {
    ModelConfig   model_cfg;
    HtpPerfConfig cfg = resolveHtpPerfConfig(model_cfg);
    EXPECT_EQ(cfg.profile, PerfProfile::BURST);
    EXPECT_EQ(cfg.rpc_control_latency_us, 0u);
    EXPECT_EQ(cfg.rpc_polling_time_us, 0u);
    EXPECT_EQ(cfg.hmx_timeout_us, 0u);
    EXPECT_EQ(cfg.adaptive_polling_time_us, 0u);
}

TEST_F(SpecLoaderBundleTest, ResolveHtpPerfConfigCallerProfileAppliesWithoutBundle) {
    ModelConfig model_cfg;
    model_cfg.perf_profile = PerfProfile::LOW_BALANCED;
    EXPECT_EQ(resolveHtpPerfConfig(model_cfg).profile, PerfProfile::LOW_BALANCED);
}

TEST_F(SpecLoaderBundleTest, ResolveHtpPerfConfigCallerOverridesOnlyTheKnobsItSets) {
    ModelConfig model_cfg;
    model_cfg.htp_config_path = write("htp.json", R"({"devices":[{"cores":[
        {"rpc_control_latency": 100, "rpc_polling_time": 9999,
         "hmx_timeout_us": 300000, "adaptive_polling_time": 42}]}]})")
                                    .string();
    model_cfg.rpc_control_latency_us = 7;
    HtpPerfConfig cfg                = resolveHtpPerfConfig(model_cfg);
    EXPECT_EQ(cfg.rpc_control_latency_us, 7u);     // caller wins
    EXPECT_EQ(cfg.rpc_polling_time_us, 9999u);     // bundle, caller left it at 0
    EXPECT_EQ(cfg.hmx_timeout_us, 300000u);        // bundle
    EXPECT_EQ(cfg.adaptive_polling_time_us, 42u);  // bundle
}

TEST_F(SpecLoaderBundleTest, ResolveHtpPerfConfigUnknownBundleProfileFallsBackToDefault) {
    ModelConfig model_cfg;
    model_cfg.htp_config_path =
        write("htp.json", R"({"devices":[{"cores":[{"perf_profile":"ludicrous_speed"}]}]})").string();
    EXPECT_EQ(resolveHtpPerfConfig(model_cfg).profile, PerfProfile::BURST);
}

TEST_F(SpecLoaderBundleTest, ResolveHtpPerfConfigUnknownBundleProfileKeepsCallerProfile) {
    ModelConfig model_cfg;
    model_cfg.htp_config_path =
        write("htp.json", R"({"devices":[{"cores":[{"perf_profile":"ludicrous_speed"}]}]})").string();
    model_cfg.perf_profile = PerfProfile::POWER_SAVER;
    EXPECT_EQ(resolveHtpPerfConfig(model_cfg).profile, PerfProfile::POWER_SAVER);
}

TEST_F(SpecLoaderBundleTest, ResolveHtpPerfConfigMissingBundleFileKeepsCallerProfile) {
    ModelConfig model_cfg;
    model_cfg.htp_config_path = (dir_ / "does_not_exist.json").string();
    model_cfg.perf_profile    = PerfProfile::BALANCED;
    EXPECT_EQ(resolveHtpPerfConfig(model_cfg).profile, PerfProfile::BALANCED);
}

// ── parseModelArchitecture ───────────────────────────────────────────────────

TEST_F(SpecLoaderBundleTest, ArchitectureMissingConfigJsonIsEmpty) { EXPECT_EQ(parseModelArchitecture(dir_), ""); }

TEST_F(SpecLoaderBundleTest, ArchitectureMalformedJsonIsEmpty) {
    write("config.json", "{not valid json");
    EXPECT_EQ(parseModelArchitecture(dir_), "");
}

TEST_F(SpecLoaderBundleTest, ArchitectureMissingKeyIsEmpty) {
    write("config.json", R"({"model_type": "phi3"})");
    EXPECT_EQ(parseModelArchitecture(dir_), "");
}

TEST_F(SpecLoaderBundleTest, ArchitectureNotArrayIsEmpty) {
    write("config.json", R"({"architectures": "Phi3ForCausalLM"})");
    EXPECT_EQ(parseModelArchitecture(dir_), "");
}

TEST_F(SpecLoaderBundleTest, ArchitectureEmptyArrayIsEmpty) {
    write("config.json", R"({"architectures": []})");
    EXPECT_EQ(parseModelArchitecture(dir_), "");
}

TEST_F(SpecLoaderBundleTest, ArchitectureFirstElementNotStringIsEmpty) {
    write("config.json", R"({"architectures": [123]})");
    EXPECT_EQ(parseModelArchitecture(dir_), "");
}

TEST_F(SpecLoaderBundleTest, ArchitectureReadsFirstElement) {
    write("config.json", R"({"architectures": ["Qwen3ForCausalLM", "SomethingElse"]})");
    EXPECT_EQ(parseModelArchitecture(dir_), "Qwen3ForCausalLM");
}

// An eaglet/speculative bundle declares dialog.engine as an ARRAY (target +
// draft). Only the target's ctx-bins belong to this model -- the draft is a
// separate engine the speculative driver loads itself.
TEST_F(SpecLoaderBundleTest, ModelConfigPicksTargetEngineFromEngineArray) {
    write("tokenizer.json", "{}");
    write("target_1.bin", "stub");
    write("target_2.bin", "stub");
    write("draft.bin", "stub");
    write("embedding_table.bin", "stub");
    write("genie_config.json", R"({
      "dialog": {
        "embedding": { "lut-path": "embedding_table.bin" },
        "engine": [
          { "role": "target", "model": { "binary": { "ctx-bins": ["target_1.bin", "target_2.bin"] } } },
          { "role": "draft",  "model": { "binary": { "ctx-bins": ["draft.bin"] } } }
        ]
      }
    })");

    ModelConfig cfg = modelConfigFromDirectory(dir_);
    ASSERT_EQ(cfg.model_paths.size(), 2u);
    EXPECT_NE(cfg.model_paths[0].find("target_1.bin"), std::string::npos);
    EXPECT_NE(cfg.model_paths[1].find("target_2.bin"), std::string::npos);
    // The embedding LUT is a plain .bin in the same directory; it must never be
    // handed to contextCreateFromBinary.
    for (const auto& p : cfg.model_paths) EXPECT_EQ(p.find("embedding_table.bin"), std::string::npos);
    ASSERT_TRUE(cfg.embedding_path.has_value());
    EXPECT_NE(cfg.embedding_path->find("embedding_table.bin"), std::string::npos);
}

// A single-engine bundle keeps dialog.engine as an object.
TEST_F(SpecLoaderBundleTest, ModelConfigReadsSingleEngineObject) {
    write("tokenizer.json", "{}");
    write("only.bin", "stub");
    write("genie_config.json", R"({
      "dialog": { "engine": { "model": { "binary": { "ctx-bins": ["only.bin"] } } } }
    })");

    ModelConfig cfg = modelConfigFromDirectory(dir_);
    ASSERT_EQ(cfg.model_paths.size(), 1u);
    EXPECT_NE(cfg.model_paths[0].find("only.bin"), std::string::npos);
}

// The HTP extensions file is named by the config; the fixed
// htp_backend_ext_config.json is only a default.
TEST_F(SpecLoaderBundleTest, ModelConfigReadsHtpExtensionsNamedByConfig) {
    write("tokenizer.json", "{}");
    write("m.bin", "stub");
    write("htp_backend_ext_config_mc.json", kDualCoreConfig);
    write("genie_config.json", R"({
      "dialog": {
        "engine": [
          { "role": "target",
            "backend": { "extensions": "htp_backend_ext_config_mc.json" },
            "model": { "binary": { "ctx-bins": ["m.bin"] } } }
        ]
      }
    })");

    ModelConfig cfg = modelConfigFromDirectory(dir_);
    EXPECT_NE(cfg.htp_config_path.find("htp_backend_ext_config_mc.json"), std::string::npos);
    EXPECT_EQ(cfg.num_cores, 2u);
}

// Genie's thread pool settings map onto the decode pool.
TEST_F(SpecLoaderBundleTest, ModelConfigReadsGenieThreadSettings) {
    write("tokenizer.json", "{}");
    write("m.bin", "stub");
    write("genie_config.json", R"({
      "dialog": { "engine": {
        "n-threads": 3,
        "backend": { "QnnHtp": { "cpu-mask": "0xe0", "poll": true } },
        "model": { "binary": { "ctx-bins": ["m.bin"] } } } }
    })");

    ModelConfig cfg = modelConfigFromDirectory(dir_);
    EXPECT_EQ(cfg.n_decode_workers, 3u);
    EXPECT_EQ(cfg.decode_cpu_mask, 0xe0u);
    EXPECT_TRUE(cfg.decode_poll);
}

// A numeric cpu-mask is accepted; absent or mistyped keys keep the defaults.
TEST_F(SpecLoaderBundleTest, ModelConfigGenieThreadSettingsKeepDefaults) {
    write("tokenizer.json", "{}");
    write("m.bin", "stub");
    write("genie_config.json", R"({
      "dialog": { "engine": {
        "n-threads": "three",
        "backend": { "QnnHtp": { "cpu-mask": 12, "poll": "yes" } },
        "model": { "binary": { "ctx-bins": ["m.bin"] } } } }
    })");

    const ModelConfig defaults;
    ModelConfig       cfg = modelConfigFromDirectory(dir_);
    EXPECT_EQ(cfg.n_decode_workers, defaults.n_decode_workers);
    EXPECT_EQ(cfg.decode_cpu_mask, 12u);
    EXPECT_EQ(cfg.decode_poll, defaults.decode_poll);
}

// The glob fallback (no genie_config.json) must still work.
TEST_F(SpecLoaderBundleTest, ModelConfigGlobsBinsWithoutGenieConfig) {
    write("tokenizer.json", "{}");
    write("a.bin", "stub");
    write("b.bin", "stub");

    ModelConfig cfg = modelConfigFromDirectory(dir_);
    EXPECT_EQ(cfg.model_paths.size(), 2u);
}

TEST_F(SpecLoaderBundleTest, BundleDirOfEmptyModelPathsThrows) {
    ModelConfig cfg;
    EXPECT_THROW(bundleDirOf(cfg), std::runtime_error);
}

TEST_F(SpecLoaderBundleTest, BundleDirOfIsBinFolderWhenConfigSitsBesideIt) {
    write("genie_config.json", "{}");
    ModelConfig cfg;
    cfg.model_paths = {(dir_ / "a.bin").string()};
    EXPECT_EQ(bundleDirOf(cfg), dir_);
}

TEST_F(SpecLoaderBundleTest, BundleDirOfClimbsFromPerEngineFolderToConfig) {
    write("genie_config.json", "{}");
    fs::create_directories(dir_ / "target");
    ModelConfig cfg;
    cfg.model_paths = {(dir_ / "target" / "a.bin").string()};
    EXPECT_EQ(bundleDirOf(cfg), dir_);
}

TEST_F(SpecLoaderBundleTest, BundleDirOfFallsBackToBinFolderWithoutConfig) {
    fs::create_directories(dir_ / "target");
    ModelConfig cfg;
    cfg.model_paths = {(dir_ / "target" / "a.bin").string()};
    EXPECT_EQ(bundleDirOf(cfg), dir_ / "target");
}

TEST_F(SpecLoaderBundleTest, ModelConfigFindsDifferentlyNamedGenieConfig) {
    write("tokenizer.json", "{}");
    write("a.bin", "stub");
    write("qwen3-t2t-htp-eaglet.json",
        R"({"dialog": {"type": "eaglet", "engine": {"model": {"binary": {"ctx-bins": ["a.bin"]}}}}})");

    ModelConfig cfg = modelConfigFromDirectory(dir_);
    EXPECT_EQ(cfg.model_paths.size(), 1u);
}

// Legacy layout keys model_files / inputs / outputs by name; the proto-JSON layout uses arrays
// of objects carrying `filename` / `name`. Both must yield the same parse.
TEST_F(SpecLoaderBundleTest, ParseMetadataArrayLayoutMatchesLegacy) {
    write("metadata.json", R"({"model_files": {"part1_of_1.bin": {
        "inputs": {"input_ids": {"shape": [1, 1]},
                   "past_key_0_in": {"shape": [8, 1, 128, 4095]},
                   "past_value_0_in": {"shape": [8, 1, 4095, 128]}},
        "outputs": {"logits": {"shape": [1, 1, 32000]},
                    "past_key_0_out": {"shape": [8, 1, 128, 1]},
                    "past_value_0_out": {"shape": [8, 1, 1, 128]}}}}})");
    const auto legacy = parseQAIRTMetadata(dir_);

    write("metadata.json", R"({"model_files": [{"filename": "part1_of_1.bin",
        "inputs": [{"name": "input_ids", "shape": [1, 1]},
                   {"shape": [9, 9]},
                   {"name": "past_key_0_in", "shape": [8, 1, 128, 4095]},
                   {"name": "past_value_0_in", "shape": [8, 1, 4095, 128]}],
        "outputs": [{"name": "logits", "shape": [1, 1, 32000]},
                    {"name": "past_key_0_out", "shape": [8, 1, 128, 1]},
                    {"name": "past_value_0_out", "shape": [8, 1, 1, 128]}]}]})");
    const auto proto = parseQAIRTMetadata(dir_);

    EXPECT_EQ(proto.shards.size(), legacy.shards.size());
    EXPECT_EQ(proto.num_hidden_layers, legacy.num_hidden_layers);
    EXPECT_EQ(proto.num_kv_heads, legacy.num_kv_heads);
    EXPECT_EQ(proto.head_dim, legacy.head_dim);
    EXPECT_EQ(proto.vocab_size, legacy.vocab_size);
}

TEST_F(SpecLoaderBundleTest, ParseMetadataRejectsModelFilesOfWrongType) {
    write("metadata.json", R"({"model_files": "part1_of_1.bin"})");
    EXPECT_THROW(parseQAIRTMetadata(dir_), std::runtime_error);
}

}  // namespace
}  // namespace geniex
