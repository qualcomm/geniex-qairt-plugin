// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause
//
// Unit tests for core/src/llm/llm_model.cpp - the prefill/decode orchestration
// loop. Drives a real LLMModel against a CPU-only graph fixture and the
// link-time QnnApi stub; no QNN device bring-up. A test-only subclass injects
// the loaded graphs and calls onInitialized() to bypass Model::initialize().

#include "llm/llm_model.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "QnnApi.hpp"
#include "llm/kv_layout.h"
#include "llm/llm_utils.h"
#include "testing/kv_probe.hpp"
#include "testing/llm_fixture.hpp"
#include "testing/stub_qnnapi.hpp"
#include "testing/testable_llm_model.hpp"

namespace {

using geniex::testing::LLMFixture;
using geniex::testing::NoDecodePoolEnv;
using geniex::testing::TestableLLMModel;

// Builds an initialized model over a fresh fixture. Holds both alive.
struct ModelFixture {
    NoDecodePoolEnv  no_pool;
    LLMFixture       fx;
    TestableLLMModel model{LLMFixture::makeSpec()};

    ModelFixture() { EXPECT_TRUE(model.initFromFixture(fx)); }
};

geniex::GenerationConfig greedyConfig(int32_t max_tokens) {
    geniex::GenerationConfig cfg;
    cfg.enable_sampling = false;  // argmax fast path
    cfg.max_tokens      = max_tokens;
    return cfg;
}

// Single-shard fixture whose first input is an integer token-id tensor
// (`input_ids`) alongside a float `input_embeds`. Exercises the isIntegerDtype
// guard: hidden_size must be read from the float embedding, never from the
// integer token-id input.
struct IntInputFixture {
    static constexpr uint32_t kVocab      = 8;
    static constexpr uint32_t kHidden     = 4;
    static constexpr uint32_t kKVHeads    = 1;
    static constexpr uint32_t kHeadDim    = 2;
    static constexpr uint32_t kContextLen = 16;
    static constexpr uint32_t kArPrefill  = 4;
    static constexpr uint32_t kArDecode   = 1;

    QnnApi   api;
    IOTensor io{BufferAlloc::DEFAULT};

    std::deque<geniex::testing::GraphInfoBuilder> builders;
    std::vector<geniex::Graph>                    graphs;

    IntInputFixture() {
        const uint32_t kv_capacity = kContextLen - kArDecode;
        addGraph("prefill_ar4_cl16_1_of_1", kArPrefill, kv_capacity);
        addGraph("token_ar1_cl16_1_of_1", kArDecode, kv_capacity);
    }

    IntInputFixture(const IntInputFixture&)            = delete;
    IntInputFixture& operator=(const IntInputFixture&) = delete;

    static geniex::LLMSpec makeSpec() {
        geniex::LLMSpec spec;
        spec.state_blocks.push_back(geniex::makeKVStateBlock());
        return spec;
    }

   private:
    void addGraph(const std::string& name, uint32_t ar, uint32_t kv_capacity) {
        using geniex::testing::TensorDesc;
        std::vector<TensorDesc> inputs{
            {"input_ids", QNN_DATATYPE_INT_32, {ar}},
            {"input_embeds", QNN_DATATYPE_FLOAT_32, {ar, kHidden}},
            {"attention_mask", QNN_DATATYPE_FLOAT_32, {ar, kContextLen}},
            {"past_key_0_in", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kHeadDim, kv_capacity}},
            {"past_value_0_in", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kv_capacity, kHeadDim}},
        };
        std::vector<TensorDesc> outputs{
            {"logits", QNN_DATATYPE_FLOAT_32, {ar, kVocab}},
            {"past_key_0_out", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kHeadDim, ar}},
            {"past_value_0_out", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, ar, kHeadDim}},
        };
        builders.emplace_back(name, inputs, outputs);
        geniex::Graph g(&builders.back().graphInfo(), &api, &io);
        g.setup(/*context=*/nullptr);
        graphs.push_back(std::move(g));
    }
};

}  // namespace

// onInitialized derives the runtime shape from the loaded graph names.
TEST(LLMModel, InitializesFromGraphNames) {
    ModelFixture mf;
    EXPECT_EQ(mf.model.nPast(), 0u);
}

// vocabSize() reports the value carried on LLMSpec (from the bundle's
// metadata.json logits shape at spec-build time), independent of nPast/graphs.
TEST(LLMModel, VocabSize) {
    ModelFixture mf;
    EXPECT_EQ(mf.model.vocabSize(), LLMFixture::kVocab);
}

// inferSpecFromGraphs derives every architecture shape and the KV tensor pairs
// purely from the loaded graph tensors — no metadata.json.
TEST(LLMModel, InfersShapesAndKVPairsFromGraphs) {
    ModelFixture mf;
    const auto&  spec = mf.model.spec_;
    EXPECT_EQ(spec.hidden_size, LLMFixture::kHidden);
    EXPECT_EQ(spec.num_kv_heads, LLMFixture::kKVHeads);
    EXPECT_EQ(spec.head_dim, LLMFixture::kHeadDim);
    EXPECT_EQ(spec.vocab_size, LLMFixture::kVocab);
    EXPECT_EQ(spec.seq_len_prefill, LLMFixture::kArPrefill);
    EXPECT_EQ(spec.seq_len_decode, LLMFixture::kArDecode);
    ASSERT_EQ(spec.context_lengths.size(), 1u);
    EXPECT_EQ(spec.context_lengths[0], LLMFixture::kContextLen);

    // One KV-only shard with kKVLayers resolved pairs, named by the default pattern.
    ASSERT_EQ(spec.state_blocks.size(), 1u);
    ASSERT_EQ(spec.state_blocks[0].shard_pairs.size(), 1u);
    ASSERT_EQ(spec.state_blocks[0].shard_pairs[0].size(), LLMFixture::kKVLayers);
    EXPECT_EQ(spec.state_blocks[0].shard_pairs[0][0].key_in, "past_key_0_in");
    EXPECT_EQ(spec.state_blocks[0].shard_pairs[0][0].value_out, "past_value_0_out");
}

// A multi-shard model resolves KV pairs only on the KV-owning shard; the
// lm-head-only shard gets an empty pair list.
TEST(LLMModel, InfersEmptyKVPairsForLMHeadShard) {
    using geniex::testing::MultiShardFixture;
    NoDecodePoolEnv   no_pool;
    MultiShardFixture fx;
    TestableLLMModel  model{MultiShardFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    const auto& pairs = model.spec_.state_blocks[0].shard_pairs;
    ASSERT_EQ(pairs.size(), 2u);
    EXPECT_EQ(pairs[0].size(), MultiShardFixture::kKVLayers);  // shard 0 owns KV
    EXPECT_TRUE(pairs[1].empty());                             // shard 1 is lm-head-only
    EXPECT_TRUE(model.spec_.shards[1].lm_head_only);
}

// A short prefill + single decode step emits exactly the token the stub was
// told to produce (greedy argmax, sampling disabled).
TEST(LLMModel, GreedyDecodeEmitsStubToken) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    const std::vector<int32_t> prompt = {1, 2, 3};
    auto                       out    = mf.model.generate(prompt, greedyConfig(/*max_tokens=*/1));

    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0], 5);
    EXPECT_EQ(mf.model.nPast(), prompt.size() + 1);

    geniex::testing::stubSetNextToken(-1);
}

// Generation stops at an EOS token and excludes it from the output.
TEST(LLMModel, StopsOnEosAndExcludesIt) {
    geniex::LLMSpec spec = LLMFixture::makeSpec();
    spec.eos_token_ids   = {7};

    NoDecodePoolEnv  no_pool;
    LLMFixture       fx;
    TestableLLMModel model{spec};
    ASSERT_TRUE(model.initFromFixture(fx));

    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(7);  // first sampled token is EOS

    auto out = model.generate({1, 2}, greedyConfig(/*max_tokens=*/5));
    EXPECT_TRUE(out.empty());

    geniex::testing::stubSetNextToken(-1);
}

// token_callback returning false stops generation early.
TEST(LLMModel, CallbackStopsEarly) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(3);

    int  calls          = 0;
    auto stop_after_two = [&calls](int32_t) { return ++calls < 2; };
    auto out            = mf.model.generate({1}, greedyConfig(/*max_tokens=*/10), stop_after_two);

    EXPECT_EQ(calls, 2);
    EXPECT_EQ(out.size(), 2u);

    geniex::testing::stubSetNextToken(-1);
}

// A prompt longer than the max context length is rejected up front (prefill),
// distinct from a window filled mid-generation (see ThrowsWhenGenerationExceedsContext).
TEST(LLMModel, ThrowsWhenPromptExceedsContext) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(0);

    std::vector<int32_t> prompt(LLMFixture::kContextLen + 1, 1);
    EXPECT_THROW(mf.model.generate(prompt, greedyConfig(/*max_tokens=*/1)), geniex::PromptTooLongError);

    geniex::testing::stubSetNextToken(-1);
}

// computeSlideDiscard mirrors llama.cpp's context-shift heuristic: normally
// discards ~half of (n_past - n_keep), but discards at least enough to fit
// n_fit more when that alone demands more room.
TEST(LLMModel, ComputeSlideDiscardHalfWindow) {
    // n_past=4096, n_fit=1, max_cl=4096, n_keep=4:
    // needed = 4096+1-4096+1 = 2; half = 4096/2-4 = 2044; max(2044,2) = 2044.
    EXPECT_EQ(TestableLLMModel::computeSlideDiscard(4096, 1, 4096, 4), 2044u);
}

TEST(LLMModel, ComputeSlideDiscardNeededDominatesOnBigChunk) {
    // n_past=4090, n_fit=2048, max_cl=4096, n_keep=4:
    // needed = 4090+2048-4096+1 = 2043; half = 4090/2-4 = 2041; max(2041,2043) = 2043.
    EXPECT_EQ(TestableLLMModel::computeSlideDiscard(4090, 2048, 4096, 4), 2043u);
}

TEST(LLMModel, ComputeSlideDiscardNoOpWhenAtOrBelowNKeep) {
    EXPECT_EQ(TestableLLMModel::computeSlideDiscard(4, 1, 4096, 4), 0u);
    EXPECT_EQ(TestableLLMModel::computeSlideDiscard(2, 1, 4096, 4), 0u);
}

// With sliding_window enabled, a prompt that would otherwise exceed the max
// context length instead evicts the oldest tokens (above n_keep) and
// continues, rather than throwing ContextLengthExceededError.
TEST(LLMModel, SlidingWindowEvictsAndContinuesOnLongPrompt) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    // LLMFixture::kContextLen == 16. Prime n_past close to the ceiling with a
    // first turn, then send a second prompt that would overflow without eviction.
    geniex::GenerationConfig cfg = greedyConfig(/*max_tokens=*/1);
    cfg.sliding_window           = true;
    cfg.sliding_window_n_keep    = 2;

    auto out1 = mf.model.generate({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, cfg);  // n_past -> 11
    ASSERT_EQ(out1.size(), 1u);
    EXPECT_EQ(mf.model.nPast(), 11u);

    // A 6-token prompt would push n_past to 11+6+1(decode)=18 > 16; without
    // sliding_window this throws (see ThrowsWhenPromptExceedsContext).
    auto out2 = mf.model.generate({11, 12, 13, 14, 15, 16}, cfg);
    ASSERT_EQ(out2.size(), 1u);
    EXPECT_EQ(out2[0], 5);
    // Some eviction must have happened: n_past after this call is strictly
    // less than what it would be without eviction (11+6+1=18), and still
    // fits within kContextLen.
    EXPECT_LE(mf.model.nPast(), LLMFixture::kContextLen);
    EXPECT_LT(mf.model.nPast(), 18u);

    geniex::testing::stubSetNextToken(-1);
}

// Without sliding_window, the same scenario as above still throws -- sliding
// eviction is strictly opt-in and doesn't change default behavior. The overflow
// is detected during prefill (the accumulated prompt doesn't fit), so it is a
// PromptTooLongError rather than a mid-generation ContextLengthExceededError.
TEST(LLMModel, SlidingWindowDisabledByDefaultStillThrows) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    auto out1 = mf.model.generate({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, greedyConfig(/*max_tokens=*/1));
    ASSERT_EQ(out1.size(), 1u);

    EXPECT_THROW(
        mf.model.generate({11, 12, 13, 14, 15, 16}, greedyConfig(/*max_tokens=*/1)), geniex::PromptTooLongError);

    geniex::testing::stubSetNextToken(-1);
}

// A prompt that fits at prefill but whose generation would overflow the window
// forces eviction from *inside* the decode loop (slideWindowEvict's
// at_decode_stride=true path), not the prefill-time check above -- the KV
// buffer is at decode stride throughout and must be restrided to prefill
// stride, re-prefilled, then restrided back to decode stride in place.
TEST(LLMModel, SlidingWindowEvictsMidDecodeLoop) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    geniex::GenerationConfig cfg = greedyConfig(/*max_tokens=*/10);
    cfg.sliding_window           = true;
    cfg.sliding_window_n_keep    = 2;

    // LLMFixture::kContextLen == 16. A 10-token prompt leaves n_past == 10;
    // 6 decode steps reach n_past == 16, at which point the 7th step's
    // n_past_+1 > max_cl check must evict mid-loop to keep going.
    auto out = mf.model.generate({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, cfg);
    EXPECT_EQ(out.size(), 10u);
    EXPECT_LE(mf.model.nPast(), LLMFixture::kContextLen);

    geniex::testing::stubSetNextToken(-1);
}

// KeyDiff eviction policy wiring (https://arxiv.org/abs/2504.15364): same scenario as
// SlidingWindowEvictsAndContinuesOnLongPrompt, but selecting survivors by key-vector
// distinctiveness instead of FIFO discard. The stub graph's KV buffers hold whatever
// Graph::execute()'s test double writes, not meaningful attention keys, so this exercises the
// detile/dequant/aggregate/select/reprefill plumbing end-to-end rather than asserting on which
// specific tokens survive.
TEST(LLMModel, KeyDiffEvictsAndContinuesOnLongPrompt) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    geniex::GenerationConfig cfg = greedyConfig(/*max_tokens=*/1);
    cfg.sliding_window           = true;
    cfg.sliding_window_n_keep    = 2;
    cfg.eviction_policy          = geniex::KVEvictionPolicy::KeyDiff;
    cfg.keydiff_recent_window    = 2;

    auto out1 = mf.model.generate({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, cfg);  // n_past -> 11
    ASSERT_EQ(out1.size(), 1u);
    EXPECT_EQ(mf.model.nPast(), 11u);

    // A 6-token prompt would push n_past to 11+6+1(decode)=18 > 16; without eviction this throws.
    auto out2 = mf.model.generate({11, 12, 13, 14, 15, 16}, cfg);
    ASSERT_EQ(out2.size(), 1u);
    EXPECT_EQ(out2[0], 5);
    EXPECT_LE(mf.model.nPast(), LLMFixture::kContextLen);
    EXPECT_LT(mf.model.nPast(), 18u);

    geniex::testing::stubSetNextToken(-1);
}

// KeyDiff eviction triggered from inside the decode loop (keyDiffEvict's at_decode_stride=true
// path) -- mirrors SlidingWindowEvictsMidDecodeLoop.
TEST(LLMModel, KeyDiffEvictsMidDecodeLoop) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    geniex::GenerationConfig cfg = greedyConfig(/*max_tokens=*/10);
    cfg.sliding_window           = true;
    cfg.sliding_window_n_keep    = 2;
    cfg.eviction_policy          = geniex::KVEvictionPolicy::KeyDiff;
    cfg.keydiff_recent_window    = 2;

    auto out = mf.model.generate({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, cfg);
    EXPECT_EQ(out.size(), 10u);
    EXPECT_LE(mf.model.nPast(), LLMFixture::kContextLen);

    geniex::testing::stubSetNextToken(-1);
}

// A prompt that fits at prefill but whose generation fills the window mid-decode
// throws ContextLengthExceededError -- distinct from the up-front PromptTooLongError.
// With max_tokens large enough, the decode loop advances n_past past kContextLen.
TEST(LLMModel, ThrowsWhenGenerationExceedsContext) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);  // non-EOS: keeps decoding until the window fills

    // 10-token prompt prefills fine (n_past -> 11 after the first decode); asking
    // for more tokens than the remaining window forces a mid-generation overflow.
    EXPECT_THROW(mf.model.generate({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, greedyConfig(/*max_tokens=*/20)),
        geniex::ContextLengthExceededError);

    geniex::testing::stubSetNextToken(-1);
}

// Multiple decode steps emit one token per step until max_tokens.
TEST(LLMModel, MultiStepDecode) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(4);

    auto out = mf.model.generate({1, 2}, greedyConfig(/*max_tokens=*/3));
    EXPECT_EQ(out.size(), 3u);
    for (int32_t t : out) EXPECT_EQ(t, 4);

    geniex::testing::stubSetNextToken(-1);
}

// enable_sampling drives the geniex-proc sampler chain (prepareSampler path)
// instead of the greedy argmax fast path.
TEST(LLMModel, SamplingPathRuns) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(2);  // one-hot peak -> sampler picks it

    geniex::GenerationConfig cfg;
    cfg.enable_sampling = true;
    cfg.temperature     = 0.0f;  // degenerates to greedy inside the chain
    cfg.max_tokens      = 2;
    auto out            = mf.model.generate({1}, cfg);

    EXPECT_EQ(out.size(), 2u);
    geniex::testing::stubSetNextToken(-1);
}

// resetKVCache returns the model to a pristine n_past, allowing re-generation.
TEST(LLMModel, ResetKVCache) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(3);

    mf.model.generate({1, 2}, greedyConfig(/*max_tokens=*/1));
    EXPECT_GT(mf.model.nPast(), 0u);

    mf.model.resetKVCache();
    EXPECT_EQ(mf.model.nPast(), 0u);

    geniex::testing::stubSetNextToken(-1);
}

// KV cache round-trips through a file: save after generation, load into a
// fresh model, n_past is restored.
TEST(LLMModel, SaveLoadKVCacheRoundTrip) {
    const auto path = (std::filesystem::temp_directory_path() / "geniex_kvcache.bin").string();

    {
        ModelFixture mf;
        geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
        geniex::testing::stubSetNextToken(3);
        mf.model.generate({1, 2}, greedyConfig(/*max_tokens=*/1));
        EXPECT_NO_THROW(mf.model.saveKVCacheToFile(path));
        geniex::testing::stubSetNextToken(-1);
    }

    NoDecodePoolEnv  no_pool;
    LLMFixture       fx;
    TestableLLMModel fresh{LLMFixture::makeSpec()};
    ASSERT_TRUE(fresh.initFromFixture(fx));
    EXPECT_EQ(fresh.nPast(), 0u);
    fresh.loadKVCacheFromFile(path);
    EXPECT_GT(fresh.nPast(), 0u);

    std::remove(path.c_str());
}

// save/load report errors on bad paths.
TEST(LLMModel, KVCacheFileErrors) {
    ModelFixture mf;
    EXPECT_THROW(mf.model.loadKVCacheFromFile("no_such_kvcache.bin"), std::runtime_error);
    EXPECT_THROW(mf.model.saveKVCacheToFile("Z:/nonexistent_dir/x/kvcache.bin"), std::runtime_error);
}

// With the decode pool enabled, the KV write-back runs through the threadpool
// path (decode_pool_ non-null) rather than inline.
TEST(LLMModel, DecodePoolPath) {
    _putenv_s("GENIEX_DECODE_WORKERS", "1");
    LLMFixture       fx;
    TestableLLMModel model{LLMFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(3);
    auto out = model.generate({1, 2}, greedyConfig(/*max_tokens=*/3));
    EXPECT_EQ(out.size(), 3u);

    geniex::testing::stubSetNextToken(-1);
    _putenv_s("GENIEX_DECODE_WORKERS", "");
}

// grammar_str set without a tokenizer takes the warn-and-skip path in
// prepareSampler (grammar disabled, generation still runs).
TEST(LLMModel, GrammarWithoutTokenizerWarns) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(2);

    geniex::GenerationConfig cfg;
    cfg.enable_sampling = true;
    cfg.grammar_str     = "root ::= \"a\"";
    cfg.tokenizer       = nullptr;  // no tokenizer -> grammar disabled
    cfg.max_tokens      = 1;
    auto out            = mf.model.generate({1}, cfg);
    EXPECT_EQ(out.size(), 1u);

    geniex::testing::stubSetNextToken(-1);
}

// graphIndex() addresses graphs_ as a dense phase x shard x cl grid. A hole in it
// used to resolve silently to a neighbouring graph rather than fail. This became
// reachable from our own code once the runtime started deliberately loading a
// subset of context-length variants, so it must be rejected at init.
TEST(LLMModel, RejectsIncompleteContextLengthGrid) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv no_pool;

    // The decode graph for the smaller CL is missing: 3 graphs for a 2x1x2 grid.
    MultiCLFixture   fx({
        {"prefill_ar4_cl8_1_of_1", MultiCLFixture::kArPrefill},
        {"prefill_ar4_cl16_1_of_1", MultiCLFixture::kArPrefill},
        {"token_ar1_cl16_1_of_1", MultiCLFixture::kArDecode},
    });
    TestableLLMModel model{MultiCLFixture::makeSpec()};
    EXPECT_FALSE(model.initFromFixture(fx));
}

// Two graphs claiming one (phase, shard, cl) slot is the other way the grid can be
// wrong, and cardinality alone would not catch it.
TEST(LLMModel, RejectsDuplicateGridSlot) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv no_pool;

    MultiCLFixture   fx({
        {"prefill_ar4_cl8_1_of_1", MultiCLFixture::kArPrefill},
        {"prefill_ar4_cl16_1_of_1", MultiCLFixture::kArPrefill},
        {"token_ar1_cl8_1_of_1", MultiCLFixture::kArDecode},
        {"token_ar1_cl16_1_of_1", MultiCLFixture::kArDecode},
        // Same phase/shard/cl as the graph above, different name.
        {"decode_ar1_cl16_1_of_1", MultiCLFixture::kArDecode},
    });
    TestableLLMModel model{MultiCLFixture::makeSpec()};
    EXPECT_FALSE(model.initFromFixture(fx));
}

// min_decode_seq_len (SSD's tree pass) opts a bundle into a third AR width,
// but only if some variant actually satisfies the requested width.
TEST(LLMModel, RejectsWhenMinDecodeSeqLenExceedsWidestArWidth) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv no_pool;

    MultiCLFixture  fx({
        {"prefill_ar4_cl16_1_of_1", MultiCLFixture::kArPrefill},
        {"token_ar1_cl16_1_of_1", MultiCLFixture::kArDecode},
    });
    geniex::LLMSpec spec    = MultiCLFixture::makeSpec();
    spec.min_decode_seq_len = 5;  // wider than the widest AR variant (4)
    TestableLLMModel model{spec};
    EXPECT_FALSE(model.initFromFixture(fx));
}

// With min_decode_seq_len satisfied, a third AR width is kept (not rejected)
// and the driver picks it as the decode width; the other two collapse the
// grid back down to a well-formed 2-phase x 1-shard x 1-CL layout.
TEST(LLMModel, AcceptsThirdArWidthWhenMinDecodeSeqLenIsSatisfied) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv no_pool;

    MultiCLFixture  fx({
        {"prefill_ar4_cl16_1_of_1", MultiCLFixture::kArPrefill},
        {"speculate_ar2_cl16_1_of_1", 2},
        {"token_ar1_cl16_1_of_1", MultiCLFixture::kArDecode},
    });
    geniex::LLMSpec spec    = MultiCLFixture::makeSpec();
    spec.min_decode_seq_len = 2;  // satisfied exactly by the ar2 variant
    TestableLLMModel model{spec};
    ASSERT_TRUE(model.initFromFixture(fx));
    EXPECT_EQ(model.spec_.seq_len_prefill, MultiCLFixture::kArPrefill);
    EXPECT_EQ(model.spec_.seq_len_decode, 2u);
}

// LLMSpec models exactly two AR lengths. A third has nowhere to go: it would be
// assigned phase 1 alongside decode and collide.
TEST(LLMModel, RejectsMoreThanTwoArLengths) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv no_pool;

    MultiCLFixture   fx({
        {"prefill_ar4_cl16_1_of_1", MultiCLFixture::kArPrefill},
        {"speculate_ar2_cl16_1_of_1", 2},
        {"token_ar1_cl16_1_of_1", MultiCLFixture::kArDecode},
    });
    TestableLLMModel model{MultiCLFixture::makeSpec()};
    EXPECT_FALSE(model.initFromFixture(fx));
}

// The well-formed grid must still be accepted — the guard above is not allowed to
// reject the shape every real bundle has.
TEST(LLMModel, AcceptsCompleteContextLengthGrid) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv  no_pool;
    MultiCLFixture   fx;
    TestableLLMModel model{MultiCLFixture::makeSpec()};
    EXPECT_TRUE(model.initFromFixture(fx));
}

// A prompt that overruns the smaller CL triggers promoteCL -> reshapeKV,
// upgrading the active context length mid-prefill. Uses the 2-CL fixture.
TEST(LLMModel, PromotesContextLengthOnLongPrompt) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv  no_pool;
    MultiCLFixture   fx;
    TestableLLMModel model{MultiCLFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    geniex::testing::stubSetVocabSize(MultiCLFixture::kVocab);
    geniex::testing::stubSetNextToken(3);

    // CL0=8, ar_prefill=4 -> promotion fires when n_past+chunk > 8-4=4.
    // A 6-token prompt chunks as [4,2]; the second chunk promotes CL0 -> CL1.
    std::vector<int32_t> prompt(6, 1);
    auto                 out = model.generate(prompt, greedyConfig(/*max_tokens=*/1));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0], 3);

    geniex::testing::stubSetNextToken(-1);
}

// Regression: reshapeKV must physically restride the global (CL-scaled) KV
// cache when growing from a smaller to a larger context length. The Gemma3/4
// multi-block refactor guarded the restride on `kvCapacityOf(...) == old_kv_len`,
// which is false whenever the prefill graph's logical kv_len differs from the
// live n_past (always true on real multi-CL models). That skipped the primary
// block's restride, leaving rows at the old stride so decode past the first CL
// bucket read stale KV -> runaway repetition. This test seeds the key/value
// buffers at the OLD stride, calls reshapeKV, and asserts every row moved to the
// NEW stride. It fails against the buggy guard and passes with the kind-based one.
TEST(LLMModel, ReshapeKVRestridesGlobalCacheOnExpand) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv  no_pool;
    MultiCLFixture   fx;
    TestableLLMModel model{MultiCLFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    // active_cl_idx_ stays 0: reshapeKV reads the phase-0 graph at the OLD cl.
    model.active_cl_idx_ = 0;
    geniex::Graph& g     = model.graph(model.graphIndex(/*phase=*/0, /*shard=*/0, /*cl_idx=*/0));

    const geniex::StateBlockSpec& kv = model.requireKVStateBlock();
    ASSERT_EQ(kv.kind, geniex::StateBlockKind::KV);
    ASSERT_FALSE(kv.shard_pairs.empty());
    ASSERT_FALSE(kv.shard_pairs[0].empty());
    const auto& pair = kv.shard_pairs[0][0];

    // Key layout [kKVHeads, 1, kHeadDim, kv_len] -> n_rows = kKVHeads * kHeadDim.
    const geniex::TensorSpec& key_spec = g.inputSpec(pair.key_in);
    const size_t              key_rows = key_spec.shape[0] * key_spec.shape[2];
    // Value layout [kKVHeads, 1, kv_len, kHeadDim] -> n_rows = kKVHeads, row width = kHeadDim.
    const geniex::TensorSpec& val_spec  = g.inputSpec(pair.value_in);
    const size_t              val_rows  = val_spec.shape[0];
    const size_t              val_width = val_spec.shape[3];

    // The physical buffer is pre-sized to the MAX stride any phase reshapes to
    // (kCL1 - kArDecode); the new stride must not exceed that per-row capacity or
    // reshapeKV (and this test's seed) would overrun the buffer. Grow into it.
    const size_t kNewKv = key_spec.shape[3];  // == kCL1 - kArDecode
    const size_t kOldKv = MultiCLFixture::kCL0 - MultiCLFixture::kArDecode;
    const size_t kValid = kOldKv;  // all old-stride tokens are live
    ASSERT_LT(kOldKv, kNewKv);

    // Seed each key row r with a unique ramp [r*100 .. r*100 + kOldKv-1] at the
    // OLD stride, then fill the whole (max-capacity) buffer with a sentinel so a
    // skipped restride can't accidentally leave the expected value at the new offset.
    auto* key_buf = static_cast<float*>(g.inputPtr(pair.key_in));
    std::fill_n(key_buf, key_rows * kNewKv, -1.0f);
    for (size_t r = 0; r < key_rows; ++r)
        for (size_t t = 0; t < kOldKv; ++t) key_buf[r * kOldKv + t] = static_cast<float>(r * 100 + t);

    auto* val_buf = static_cast<float*>(g.inputPtr(pair.value_in));
    std::fill_n(val_buf, val_rows * kNewKv * val_width, -1.0f);
    for (size_t r = 0; r < val_rows; ++r)
        for (size_t t = 0; t < kOldKv; ++t)
            for (size_t d = 0; d < val_width; ++d)
                val_buf[(r * kOldKv + t) * val_width + d] = static_cast<float>(r * 1000 + t * 10 + d);

    model.reshapeKV(/*shard=*/0, kOldKv, kNewKv, kValid);

    // After restride, row r's live tokens must be readable at the NEW stride.
    for (size_t r = 0; r < key_rows; ++r)
        for (size_t t = 0; t < kOldKv; ++t)
            EXPECT_FLOAT_EQ(key_buf[r * kNewKv + t], static_cast<float>(r * 100 + t))
                << "key row " << r << " tok " << t;

    for (size_t r = 0; r < val_rows; ++r)
        for (size_t t = 0; t < kOldKv; ++t)
            for (size_t d = 0; d < val_width; ++d)
                EXPECT_FLOAT_EQ(val_buf[(r * kNewKv + t) * val_width + d], static_cast<float>(r * 1000 + t * 10 + d))
                    << "val row " << r << " tok " << t << " dim " << d;
}

// A 2-shard model exercises discoverShardTensorNames (lm_head_only on shard 1),
// inter-shard hidden-state connections, and the LM-head skip on non-final
// prefill chunks (a multi-chunk prompt). The final logits come from shard 1.
TEST(LLMModel, MultiShardPrefillAndConnections) {
    using geniex::testing::MultiShardFixture;
    NoDecodePoolEnv   no_pool;
    MultiShardFixture fx;
    TestableLLMModel  model{MultiShardFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    geniex::testing::stubSetVocabSize(MultiShardFixture::kVocab);
    geniex::testing::stubSetNextToken(6);

    // 6-token prompt (> ar_prefill=4) -> chunks [4,2]; chunk 0 skips the
    // LM-head-only shard, chunk 1 runs it.
    std::vector<int32_t> prompt(6, 1);
    auto                 out = model.generate(prompt, greedyConfig(/*max_tokens=*/2));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0], 6);

    geniex::testing::stubSetNextToken(-1);
}

// A bundle whose shards are `2_of_3` / `3_of_3` with no `1_of_3` (the leading
// shard is an off-graph CPU embedding LUT, as in EAGLE/eaglet). onInitialized
// must count the LOADED shards (2), not the `_of_T` total (3): otherwise the
// KV/graph tables are sized to 3 and initKVBuffers indexes past the 4 loaded
// graphs (historically an out_of_range throw). A full prefill+decode then
// exercises the dense shard-rank remap end-to-end.
TEST(LLMModel, ExternalLeadingShardInitAndDecode) {
    using geniex::testing::ExternalLeadingShardFixture;
    NoDecodePoolEnv             no_pool;
    ExternalLeadingShardFixture fx;
    TestableLLMModel            model{ExternalLeadingShardFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    // Two loaded shards, ranked to dense slots 0 (body, owns KV) and 1 (lm-head).
    ASSERT_EQ(model.spec_.shards.size(), 2u);
    EXPECT_TRUE(model.spec_.shards[1].lm_head_only);
    const auto& pairs = model.spec_.state_blocks[0].shard_pairs;
    ASSERT_EQ(pairs.size(), 2u);
    EXPECT_EQ(pairs[0].size(), ExternalLeadingShardFixture::kKVLayers);
    EXPECT_TRUE(pairs[1].empty());

    geniex::testing::stubSetVocabSize(ExternalLeadingShardFixture::kVocab);
    geniex::testing::stubSetNextToken(6);
    auto out = model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/2));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0], 6);
    geniex::testing::stubSetNextToken(-1);
}

// prefill's optional capture reassembles one body-feature row per token
// across every prefill chunk. The prefill output buffer alone retains only the
// final chunk, so a >seq_len_prefill prompt must be captured incrementally —
// the EAGLE draft-seed path depends on the full per-position feature history.
TEST(LLMModel, PrefillCapturesFeaturesAcrossChunks) {
    using geniex::testing::ExternalLeadingShardFixture;
    NoDecodePoolEnv             no_pool;
    ExternalLeadingShardFixture fx;
    TestableLLMModel            model{ExternalLeadingShardFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    // ar_prefill=4, so a 6-token prompt chunks as [4, 2].
    const std::vector<int32_t> prompt(6, 1);
    std::vector<uint8_t>       feats;
    model.prefill(prompt,
        /*rope_theta=*/1000000.0f,
        /*feature_rows=*/nullptr,
        /*feature_row_bytes=*/0,
        /*feature_name=*/"",
        &feats,
        "last_hidden_states");

    const size_t body = model.graphIndex(/*phase=*/0, /*shard=*/0, /*cl=*/0);
    const auto&  spec = model.outputTensorSpec(body, "last_hidden_states");
    const size_t row  = spec.shape.back() * spec.elementSize();
    EXPECT_EQ(feats.size(), prompt.size() * row);  // one row per prompt token
    EXPECT_EQ(model.nPast(), prompt.size());
}

// forwardLogits (final-token mode) runs a single prefill pass and returns one
// vocab-sized logits row. The stub writes a one-hot peak at g_next_token on
// every row, so the returned row's argmax is that token.
TEST(LLMModel, ForwardLogitsLastPosition) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    auto logits = mf.model.forwardLogits({1, 2, 3}, /*all_positions=*/false);

    ASSERT_EQ(logits.size(), LLMFixture::kVocab);
    const auto argmax = std::max_element(logits.begin(), logits.end()) - logits.begin();
    EXPECT_EQ(argmax, 5);
    // KV cache is left clean for the next caller.
    EXPECT_EQ(mf.model.nPast(), 0u);

    geniex::testing::stubSetNextToken(-1);
}

// forwardLogits (all-positions mode) returns [n_tokens, vocab] row-major. Every
// row is the stub's one-hot peak, so each position's argmax is g_next_token.
TEST(LLMModel, ForwardLogitsAllPositions) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(2);

    const std::vector<int32_t> tokens = {1, 2, 3};
    auto                       logits = mf.model.forwardLogits(tokens, /*all_positions=*/true);

    ASSERT_EQ(logits.size(), tokens.size() * LLMFixture::kVocab);
    for (size_t pos = 0; pos < tokens.size(); ++pos) {
        const float* row    = logits.data() + pos * LLMFixture::kVocab;
        const auto   argmax = std::max_element(row, row + LLMFixture::kVocab) - row;
        EXPECT_EQ(argmax, 2) << "position " << pos;
    }
    EXPECT_EQ(mf.model.nPast(), 0u);

    geniex::testing::stubSetNextToken(-1);
}

// all-positions mode must span multiple prefill chunks: a prompt longer than
// seq_len_prefill chunks as [4, 2], and forwardLogits must collect logits for
// every position across both chunks (the LM head runs on the non-final chunk too).
TEST(LLMModel, ForwardLogitsAllPositionsSpansChunks) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(1);

    std::vector<int32_t> tokens(LLMFixture::kArPrefill + 2, 7);  // 6 tokens -> chunks [4, 2]
    auto                 logits = mf.model.forwardLogits(tokens, /*all_positions=*/true);

    ASSERT_EQ(logits.size(), tokens.size() * LLMFixture::kVocab);
    for (size_t pos = 0; pos < tokens.size(); ++pos) {
        const float* row    = logits.data() + pos * LLMFixture::kVocab;
        const auto   argmax = std::max_element(row, row + LLMFixture::kVocab) - row;
        EXPECT_EQ(argmax, 1) << "position " << pos;
    }

    geniex::testing::stubSetNextToken(-1);
}

// forwardLogits validates its input: empty tokens throw, and an over-long
// sequence throws ContextLengthExceededError (without consuming KV state).
TEST(LLMModel, ForwardLogitsRejectsBadInput) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);

    EXPECT_THROW(mf.model.forwardLogits({}, /*all_positions=*/false), std::invalid_argument);

    std::vector<int32_t> too_long(LLMFixture::kContextLen + 1, 1);
    EXPECT_THROW(mf.model.forwardLogits(too_long, /*all_positions=*/false), geniex::ContextLengthExceededError);
}

// forwardLogits repeated calls are independent: each starts from a clean KV
// cache, so a second call over the same tokens matches the first.
TEST(LLMModel, ForwardLogitsIsRepeatable) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(4);

    const std::vector<int32_t> tokens = {1, 2};
    auto                       first  = mf.model.forwardLogits(tokens, /*all_positions=*/false);
    auto                       second = mf.model.forwardLogits(tokens, /*all_positions=*/false);
    EXPECT_EQ(first, second);

    geniex::testing::stubSetNextToken(-1);
}

// Without an embedding table the CPU-side provider cannot write rows, so the
// model must refuse embedding input rather than decode garbage.
TEST(LLMModel, EmbeddingInputUnsupportedWithoutTable) {
    ModelFixture mf;
    EXPECT_FALSE(mf.model.supportsInputEmbeddings());
    EXPECT_THROW(mf.model.generateFromEmbeddings(std::vector<float>(LLMFixture::kHidden, 1.0f)), std::runtime_error);
}

// Row r of the table is all-r, so a token lookup is distinguishable from a
// caller-supplied row.
struct EmbeddingTableFixture {
    ModelFixture mf;
    std::string  path;

    EmbeddingTableFixture() {
        std::vector<float> table(LLMFixture::kVocab * LLMFixture::kHidden);
        for (size_t r = 0; r < LLMFixture::kVocab; ++r)
            for (size_t c = 0; c < LLMFixture::kHidden; ++c) table[r * LLMFixture::kHidden + c] = static_cast<float>(r);
        path = (std::filesystem::temp_directory_path() / "geniex_llm_embd_table.bin").string();
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char*>(table.data()), static_cast<std::streamsize>(table.size() * 4));
        mf.model.findEmbeddingProvider("input_embeds")->loadTable(path, LLMFixture::kVocab, LLMFixture::kHidden);
    }
    ~EmbeddingTableFixture() { std::remove(path.c_str()); }

    std::vector<float> prefillRows(size_t rows) {
        const auto& g   = mf.model.graph(mf.model.graphIndex(/*phase=*/0, /*shard=*/0, /*cl_idx=*/0));
        const auto* got = static_cast<const float*>(g.inputPtr("input_embeds"));
        return {got, got + rows * LLMFixture::kHidden};
    }
};

// Supplied rows reach the prefill tensor verbatim and decode continues from
// the position after them.
TEST(LLMModel, GenerateFromEmbeddingsFeedsRowsAtNPast) {
    EmbeddingTableFixture fx;
    ASSERT_TRUE(fx.mf.model.supportsInputEmbeddings());
    EXPECT_EQ(fx.mf.model.hiddenSize(), LLMFixture::kHidden);
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    const std::vector<float> first = {10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12};
    auto                     out   = fx.mf.model.generateFromEmbeddings(first, greedyConfig(/*max_tokens=*/1));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0], 5);
    EXPECT_EQ(fx.mf.model.nPast(), 3u + 1u);
    EXPECT_EQ(fx.prefillRows(3), first);

    // Second turn starts at nPast()=4: the rows must follow the cached history.
    const std::vector<float> second = {20, 20, 20, 20, 21, 21, 21, 21};
    out                             = fx.mf.model.generateFromEmbeddings(second, greedyConfig(/*max_tokens=*/1));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(fx.mf.model.nPast(), 4u + 2u + 1u);
    EXPECT_EQ(fx.prefillRows(2), second);

    geniex::testing::stubSetNextToken(-1);
}

// The splice is released after each call, so a following token turn looks the
// table up again.
TEST(LLMModel, GenerateFromEmbeddingsReleasesOverride) {
    EmbeddingTableFixture fx;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    fx.mf.model.generateFromEmbeddings(std::vector<float>(LLMFixture::kHidden, 99.0f), greedyConfig(1));
    fx.mf.model.resetKVCache();
    fx.mf.model.generate({2}, greedyConfig(1));
    EXPECT_EQ(fx.prefillRows(1), std::vector<float>(LLMFixture::kHidden, 2.0f));

    geniex::testing::stubSetNextToken(-1);
}

TEST(LLMModel, GenerateFromEmbeddingsRejectsBadSize) {
    EmbeddingTableFixture fx;
    EXPECT_THROW(fx.mf.model.generateFromEmbeddings({}), std::invalid_argument);
    EXPECT_THROW(
        fx.mf.model.generateFromEmbeddings(std::vector<float>(LLMFixture::kHidden + 1, 1.0f)), std::invalid_argument);
}

// inferSpecFromGraphs must read hidden_size from the named embedding tensor
// (`input_embeds`) and never from the token-id input (`input_ids`), even though
// input_ids is the first non-special input. in_state_name is still input_ids,
// which drives the token-id embedding provider.
TEST(LLMModel, IntegerInputSkippedForHiddenSize) {
    NoDecodePoolEnv  no_pool;
    IntInputFixture  fx;
    TestableLLMModel model{IntInputFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    EXPECT_EQ(model.spec_.hidden_size, IntInputFixture::kHidden);  // from input_embeds, not input_ids
    EXPECT_EQ(model.spec_.vocab_size, IntInputFixture::kVocab);
    EXPECT_EQ(model.spec_.shards[0].in_state_name, "input_ids");
}

namespace {

// Single-shard fixture whose hidden-state tensors carry arbitrary
// compiler-assigned names (`embedding` out) instead of a canonical
// `hidden_states` / `inputs_embeds`. This reproduces
// qualcomm/Qwen3-4B-Instruct-2507, whose graphs name the hidden state
// `embedding` / `add_82384`. hidden_size must still be inferred by tensor role
// + dtype, not by name. The first-shard input stays `input_ids` (as in the
// real model) so embedding-provider selection is unaffected.
struct ArbitraryHiddenNameFixture {
    static constexpr uint32_t kVocab      = 8;
    static constexpr uint32_t kHidden     = 4;
    static constexpr uint32_t kKVHeads    = 1;
    static constexpr uint32_t kHeadDim    = 2;
    static constexpr uint32_t kContextLen = 16;
    static constexpr uint32_t kArPrefill  = 4;
    static constexpr uint32_t kArDecode   = 1;

    QnnApi   api;
    IOTensor io{BufferAlloc::DEFAULT};

    std::deque<geniex::testing::GraphInfoBuilder> builders;
    std::vector<geniex::Graph>                    graphs;

    ArbitraryHiddenNameFixture() {
        const uint32_t kv_capacity = kContextLen - kArDecode;
        addGraph("prefill_ar4_cl16_1_of_1", kArPrefill, kv_capacity);
        addGraph("token_ar1_cl16_1_of_1", kArDecode, kv_capacity);
    }

    ArbitraryHiddenNameFixture(const ArbitraryHiddenNameFixture&)            = delete;
    ArbitraryHiddenNameFixture& operator=(const ArbitraryHiddenNameFixture&) = delete;

    static geniex::LLMSpec makeSpec() {
        geniex::LLMSpec spec;
        spec.state_blocks.push_back(geniex::makeKVStateBlock());
        return spec;
    }

   private:
    void addGraph(const std::string& name, uint32_t ar, uint32_t kv_capacity) {
        using geniex::testing::TensorDesc;
        // Token-id input; the hidden state is the arbitrarily-named float output.
        std::vector<TensorDesc> inputs{
            {"input_ids", QNN_DATATYPE_INT_32, {ar}},
            {"attention_mask", QNN_DATATYPE_FLOAT_32, {ar, kContextLen}},
            {"past_key_0_in", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kHeadDim, kv_capacity}},
            {"past_value_0_in", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kv_capacity, kHeadDim}},
        };
        std::vector<TensorDesc> outputs{
            {"add_82384", QNN_DATATYPE_FLOAT_32, {ar, kHidden}},
            {"logits", QNN_DATATYPE_FLOAT_32, {ar, kVocab}},
            {"past_key_0_out", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kHeadDim, ar}},
            {"past_value_0_out", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, ar, kHeadDim}},
        };
        builders.emplace_back(name, inputs, outputs);
        geniex::Graph g(&builders.back().graphInfo(), &api, &io);
        g.setup(/*context=*/nullptr);
        graphs.push_back(std::move(g));
    }
};

}  // namespace

// inferSpecFromGraphs must infer hidden_size from the hidden-state tensor's
// shape even when it has no canonical name — here the `add_82384` output, one
// of the arbitrary names qualcomm/Qwen3-4B-Instruct-2507 uses. Regression guard
// for the name-allowlist bug that failed such models.
TEST(LLMModel, InfersHiddenSizeFromArbitrarilyNamedTensor) {
    NoDecodePoolEnv            no_pool;
    ArbitraryHiddenNameFixture fx;
    TestableLLMModel           model{ArbitraryHiddenNameFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    EXPECT_EQ(model.spec_.hidden_size, ArbitraryHiddenNameFixture::kHidden);  // from add_82384 output
    EXPECT_EQ(model.spec_.vocab_size, ArbitraryHiddenNameFixture::kVocab);
}

namespace {

// Single-shard fixture carrying BOTH a global (past_*) and a sliding-window
// (swa_*) KV cache plus a swa_attention_mask, like Gemma3/4. The swa cache has a
// small fixed window so a modest prompt overflows it, exercising updateKV's
// window-wrap path (shiftKVLeft on key+value) that the global cache never hits.
// A second onInitialized-detected state block is auto-appended from swa_key_*.
struct SwaFixture {
    static constexpr uint32_t kVocab      = 8;
    static constexpr uint32_t kHidden     = 4;
    static constexpr uint32_t kKVHeads    = 1;
    static constexpr uint32_t kHeadDim    = 2;
    static constexpr uint32_t kContextLen = 16;
    static constexpr uint32_t kArPrefill  = 4;
    static constexpr uint32_t kArDecode   = 1;
    static constexpr uint32_t kSwaWindow  = 4;  // swa cache capacity (small -> overflows)

    QnnApi   api;
    IOTensor io{BufferAlloc::DEFAULT};

    std::deque<geniex::testing::GraphInfoBuilder> builders;
    std::vector<geniex::Graph>                    graphs;

    SwaFixture() {
        const uint32_t kv_capacity = kContextLen - kArDecode;
        addGraph("prefill_ar4_cl16_1_of_1", kArPrefill, kv_capacity);
        addGraph("token_ar1_cl16_1_of_1", kArDecode, kv_capacity);
    }

    SwaFixture(const SwaFixture&)            = delete;
    SwaFixture& operator=(const SwaFixture&) = delete;

    static geniex::LLMSpec makeSpec() {
        geniex::LLMSpec spec;
        spec.state_blocks.push_back(geniex::makeKVStateBlock());
        // swa block is auto-detected + appended by onInitialized from swa_key_*.
        spec.swa_window = kSwaWindow;
        return spec;
    }

   private:
    void addGraph(const std::string& name, uint32_t ar, uint32_t kv_capacity) {
        using geniex::testing::TensorDesc;
        std::vector<TensorDesc> inputs{
            {"input_embeds", QNN_DATATYPE_FLOAT_32, {ar, kHidden}},
            {"attention_mask", QNN_DATATYPE_FLOAT_32, {ar, kContextLen}},
            {"swa_attention_mask", QNN_DATATYPE_FLOAT_32, {ar, kSwaWindow + ar}},
            {"past_key_0_in", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kHeadDim, kv_capacity}},
            {"past_value_0_in", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kv_capacity, kHeadDim}},
            {"swa_key_0_in", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kHeadDim, kSwaWindow}},
            {"swa_value_0_in", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kSwaWindow, kHeadDim}},
        };
        std::vector<TensorDesc> outputs{
            {"logits", QNN_DATATYPE_FLOAT_32, {ar, kVocab}},
            {"past_key_0_out", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kHeadDim, ar}},
            {"past_value_0_out", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, ar, kHeadDim}},
            {"swa_key_0_out", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, kHeadDim, ar}},
            {"swa_value_0_out", QNN_DATATYPE_FLOAT_32, {kKVHeads, 1, ar, kHeadDim}},
        };
        builders.emplace_back(name, inputs, outputs);
        geniex::Graph g(&builders.back().graphInfo(), &api, &io);
        g.setup(/*context=*/nullptr);
        graphs.push_back(std::move(g));
    }
};

}  // namespace

// onInitialized auto-detects the swa_key_* tensors and appends a second
// (sliding-window) KV state block alongside the global past_* block.
TEST(LLMModel, DetectsSlidingWindowKVBlock) {
    NoDecodePoolEnv  no_pool;
    SwaFixture       fx;
    TestableLLMModel model{SwaFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    // Two KV blocks: global past_* and the auto-appended swa_*.
    ASSERT_EQ(model.spec_.state_blocks.size(), 2u);
    EXPECT_EQ(model.spec_.state_blocks[1].key_out_pattern, "swa_key_{}_out");
    ASSERT_EQ(model.spec_.state_blocks[1].shard_pairs.size(), 1u);
    ASSERT_FALSE(model.spec_.state_blocks[1].shard_pairs[0].empty());
    EXPECT_EQ(model.spec_.state_blocks[1].shard_pairs[0][0].key_in, "swa_key_0_in");
}

// reshapeKV must skip sliding-window (swa_*) blocks: their kv_len is a fixed
// window that stays constant across CL variants, so restriding them would
// corrupt the cache. This asserts the swa block is tagged SlidingWindowKV (so
// the kind-based guard excludes it) yet is still a discoverable KV block, and
// that a reshapeKV call leaves the swa buffer byte-for-byte unchanged.
TEST(LLMModel, ReshapeKVLeavesSlidingWindowBlockUntouched) {
    NoDecodePoolEnv  no_pool;
    SwaFixture       fx;
    TestableLLMModel model{SwaFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    ASSERT_EQ(model.spec_.state_blocks.size(), 2u);
    const geniex::StateBlockSpec& swa = model.spec_.state_blocks[1];
    EXPECT_EQ(swa.kind, geniex::StateBlockKind::SlidingWindowKV);
    EXPECT_TRUE(geniex::isKVStateBlock(swa.kind));  // still a KV block for updateKV / name-set paths
    ASSERT_FALSE(swa.shard_pairs.empty());
    ASSERT_FALSE(swa.shard_pairs[0].empty());
    const auto& swa_pair = swa.shard_pairs[0][0];

    model.active_cl_idx_ = 0;
    geniex::Graph& g     = model.graph(model.graphIndex(/*phase=*/0, /*shard=*/0, /*cl_idx=*/0));

    auto*        swa_key = static_cast<float*>(g.inputPtr(swa_pair.key_in));
    const size_t win     = g.inputSpec(swa_pair.key_in).byteCount() / sizeof(float);
    for (size_t i = 0; i < win; ++i) swa_key[i] = static_cast<float>(i + 1);
    const std::vector<float> before(swa_key, swa_key + win);

    model.reshapeKV(/*shard=*/0, /*old_kv_len=*/8, /*new_kv_len=*/15, /*n_valid=*/8);

    const std::vector<float> after(swa_key, swa_key + win);
    EXPECT_EQ(before, after);  // swa window untouched by a global-cache restride
}

// Generating past the swa window forces updateKV's overflow branch: the fixed
// swa cache (capacity kSwaWindow=4) shifts left (shiftKVLeft on key + value)
// once it fills, while the global cache just grows. Drives enough decode steps
// that the swa cache overflows, covering shiftKVLeft and the wrap path.
TEST(LLMModel, SlidingWindowKVCacheWrapsOnOverflow) {
    NoDecodePoolEnv  no_pool;
    SwaFixture       fx;
    TestableLLMModel model{SwaFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));

    geniex::testing::stubSetVocabSize(SwaFixture::kVocab);
    geniex::testing::stubSetNextToken(4);

    // Prompt (3) + several decode steps push total tokens well past the swa
    // window of 4, so updateKV must wrap the swa cache at least once.
    auto out = model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/6));
    ASSERT_EQ(out.size(), 6u);
    for (int32_t t : out) EXPECT_EQ(t, 4);
    EXPECT_EQ(model.nPast(), 3u + 6u);

    geniex::testing::stubSetNextToken(-1);
}

// ─── Recurrent (linear-attention) state ─────────────────────────────────────────

namespace {

using geniex::testing::RecurrentFixture;

// Builds an initialized model over a fresh RecurrentFixture. Holds both alive.
struct RecurrentModelFixture {
    NoDecodePoolEnv  no_pool;
    RecurrentFixture fx;
    TestableLLMModel model{RecurrentFixture::makeSpec()};

    explicit RecurrentModelFixture(bool with_linear_attn_mask = false) : fx(with_linear_attn_mask) {
        EXPECT_TRUE(model.initFromFixture(fx));
    }

    geniex::Graph& prefill() { return model.graph(model.graphIndex(/*phase=*/0, /*shard=*/0, /*cl_idx=*/0)); }
    geniex::Graph& decode() { return model.graph(model.graphIndex(/*phase=*/1, /*shard=*/0, /*cl_idx=*/0)); }
};

std::vector<uint16_t> readU16(geniex::Graph& g, const std::string& name, bool output = false) {
    const size_t n   = (output ? g.outputSpec(name) : g.inputSpec(name)).byteCount() / sizeof(uint16_t);
    const auto*  ptr = static_cast<const uint16_t*>(output ? g.outputPtr(name) : g.inputPtr(name));
    return std::vector<uint16_t>(ptr, ptr + n);
}

void fillU16(void* buf, size_t n, uint16_t first) {
    auto* p = static_cast<uint16_t*>(buf);
    for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint16_t>(first + i);
}

}  // namespace

// onInitialized auto-detects conv_state_* / recurrent_state_* and appends a Recurrent block that maps the conv
// window to the key slot and the recurrent matrix to the value slot. A plain KV model stays non-recurrent.
TEST(LLMModel, DetectsRecurrentStateBlock) {
    RecurrentModelFixture mf;

    EXPECT_TRUE(mf.model.has_recurrent_);
    ASSERT_EQ(mf.model.spec_.state_blocks.size(), 2u);
    const geniex::StateBlockSpec& rec = mf.model.spec_.state_blocks[1];
    EXPECT_EQ(rec.kind, geniex::StateBlockKind::Recurrent);
    EXPECT_FALSE(geniex::isKVStateBlock(rec.kind));  // fixed size: never appended to or restrided
    ASSERT_EQ(rec.shard_pairs.size(), 1u);
    ASSERT_EQ(rec.shard_pairs[0].size(), 1u);
    EXPECT_EQ(rec.shard_pairs[0][0].key_in, "conv_state_1_in");
    EXPECT_EQ(rec.shard_pairs[0][0].key_out, "conv_state_1_out");
    EXPECT_EQ(rec.shard_pairs[0][0].value_in, "recurrent_state_1_in");
    EXPECT_EQ(rec.shard_pairs[0][0].value_out, "recurrent_state_1_out");

    // The full-attention layer still gets its normal KV pairs.
    ASSERT_EQ(mf.model.spec_.state_blocks[0].shard_pairs[0].size(), 1u);

    ModelFixture plain;
    EXPECT_FALSE(plain.model.has_recurrent_);
}

TEST(LLMModel, RecurrentInputNameSetListsStateInputsOnly) {
    RecurrentModelFixture mf;
    const auto            names = mf.model.buildRecurrentInputNameSet();
    EXPECT_EQ(names, (std::unordered_set<std::string>{"conv_state_1_in", "recurrent_state_1_in"}));
}

// A fresh sequence starts from the encoding of real 0.0, which for a quantized state is -offset, not raw 0.
TEST(LLMModel, FreshRecurrentStateIsQuantizedZero) {
    RecurrentModelFixture mf;
    for (geniex::Graph* g : {&mf.prefill(), &mf.decode()}) {
        for (const char* name : {"conv_state_1_in", "recurrent_state_1_in"}) {
            for (uint16_t v : readU16(*g, name)) EXPECT_EQ(v, RecurrentFixture::kZeroEncoding) << name;
        }
    }
}

// The pass that just ran leaves its new state in the `_out` tensors; advancing copies it into `_in`.
TEST(LLMModel, AdvanceRecurrentStateCopiesOutToIn) {
    RecurrentModelFixture mf;
    geniex::Graph&        g = mf.prefill();

    fillU16(const_cast<void*>(g.outputPtr("conv_state_1_out")), RecurrentFixture::kConvElems, 1000);
    fillU16(const_cast<void*>(g.outputPtr("recurrent_state_1_out")), RecurrentFixture::kRecElems, 2000);

    mf.model.advanceRecurrentState(/*s=*/0, /*phase=*/0);

    EXPECT_EQ(readU16(g, "conv_state_1_in"), readU16(g, "conv_state_1_out", /*output=*/true));
    EXPECT_EQ(readU16(g, "recurrent_state_1_in"), readU16(g, "recurrent_state_1_out", /*output=*/true));
    EXPECT_EQ(readU16(g, "conv_state_1_in").front(), 1000);
    EXPECT_EQ(readU16(g, "recurrent_state_1_in").back(), 2000 + RecurrentFixture::kRecElems - 1);
}

TEST(LLMModel, AdvanceRecurrentStateIsNoOpWithoutRecurrentState) {
    ModelFixture mf;
    EXPECT_NO_THROW(mf.model.advanceRecurrentState(/*s=*/0, /*phase=*/0));
}

// Prefill and decode both carry the state forward: after a full generate the carried state is still in place.
TEST(LLMModel, RecurrentStateSurvivesPrefillAndDecode) {
    RecurrentModelFixture mf;
    geniex::testing::stubSetVocabSize(RecurrentFixture::kVocab);
    geniex::testing::stubSetNextToken(3);

    fillU16(mf.prefill().inputPtr("recurrent_state_1_in"), RecurrentFixture::kRecElems, 300);
    const auto before = readU16(mf.prefill(), "recurrent_state_1_in");

    // The stub copies each input to the output at the same index, so a correctly carried state is unchanged.
    auto out = mf.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/3));
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(readU16(mf.prefill(), "recurrent_state_1_in"), before);

    geniex::testing::stubSetNextToken(-1);
}

// A new conversation must not inherit the previous one's state.
TEST(LLMModel, ResetKVCacheClearsRecurrentState) {
    RecurrentModelFixture mf;
    fillU16(mf.prefill().inputPtr("conv_state_1_in"), RecurrentFixture::kConvElems, 7);
    fillU16(mf.decode().inputPtr("recurrent_state_1_in"), RecurrentFixture::kRecElems, 7);

    mf.model.resetKVCache();

    for (uint16_t v : readU16(mf.prefill(), "conv_state_1_in")) EXPECT_EQ(v, RecurrentFixture::kZeroEncoding);
    for (uint16_t v : readU16(mf.decode(), "recurrent_state_1_in")) EXPECT_EQ(v, RecurrentFixture::kZeroEncoding);
}

// Replaying the history (longrope regime switch, eviction) restarts the state from empty, otherwise the old
// state would be folded in a second time.
TEST(LLMModel, ReprefillAllRestartsRecurrentStateFromZero) {
    RecurrentModelFixture mf;
    geniex::testing::stubSetVocabSize(RecurrentFixture::kVocab);
    geniex::testing::stubSetNextToken(3);

    mf.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/1));
    fillU16(mf.prefill().inputPtr("conv_state_1_in"), RecurrentFixture::kConvElems, 900);

    mf.model.reprefillAll(/*at_decode_stride=*/true);

    // The identity stub echoes the (reset) input, so a replay that started from zero ends at zero.
    for (uint16_t v : readU16(mf.prefill(), "conv_state_1_in")) EXPECT_EQ(v, RecurrentFixture::kZeroEncoding);

    geniex::testing::stubSetNextToken(-1);
}

// A recurrent state summarises the whole history, so it cannot be cut back to an earlier position.
TEST(LLMModel, RewindKVCacheRejectsShrinkingRecurrentModel) {
    RecurrentModelFixture mf;
    geniex::testing::stubSetVocabSize(RecurrentFixture::kVocab);
    geniex::testing::stubSetNextToken(3);
    mf.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/1));
    const size_t n = mf.model.nPast();
    ASSERT_GT(n, 1u);

    EXPECT_THROW(mf.model.rewindKVCache(n - 1), std::logic_error);
    EXPECT_NO_THROW(mf.model.rewindKVCache(n));  // no-op rewind is fine
    EXPECT_EQ(mf.model.nPast(), n);

    geniex::testing::stubSetNextToken(-1);
}

TEST(LLMModel, RewindKVCacheStillWorksForPlainModel) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(3);
    mf.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/1));
    const size_t n = mf.model.nPast();
    ASSERT_GT(n, 1u);

    EXPECT_NO_THROW(mf.model.rewindKVCache(n - 1));
    EXPECT_EQ(mf.model.nPast(), n - 1);

    geniex::testing::stubSetNextToken(-1);
}

// The saved cache carries the recurrent state, otherwise a restored conversation would continue from empty.
TEST(LLMModel, SaveLoadKVCacheRoundTripsRecurrentState) {
    const auto            path = (std::filesystem::temp_directory_path() / "geniex_recurrent_kvcache.bin").string();
    std::vector<uint16_t> conv, rec;

    {
        RecurrentModelFixture mf;
        geniex::testing::stubSetVocabSize(RecurrentFixture::kVocab);
        geniex::testing::stubSetNextToken(3);
        mf.model.generate({1, 2}, greedyConfig(/*max_tokens=*/1));
        fillU16(mf.prefill().inputPtr("conv_state_1_in"), RecurrentFixture::kConvElems, 500);
        fillU16(mf.prefill().inputPtr("recurrent_state_1_in"), RecurrentFixture::kRecElems, 600);
        conv = readU16(mf.prefill(), "conv_state_1_in");
        rec  = readU16(mf.prefill(), "recurrent_state_1_in");
        mf.model.saveKVCacheToFile(path);
        geniex::testing::stubSetNextToken(-1);
    }

    RecurrentModelFixture fresh;
    fresh.model.loadKVCacheFromFile(path);
    EXPECT_EQ(readU16(fresh.prefill(), "conv_state_1_in"), conv);
    EXPECT_EQ(readU16(fresh.prefill(), "recurrent_state_1_in"), rec);

    std::remove(path.c_str());
}

// When a bundle exports linear_attn_mask, the real tokens of a chunk are 1 and the padded tail is 0.
TEST(LLMModel, LinearAttnMaskMarksRealTokensOnly) {
    RecurrentModelFixture mf(/*with_linear_attn_mask=*/true);
    geniex::testing::stubSetVocabSize(RecurrentFixture::kVocab);
    geniex::testing::stubSetNextToken(3);

    // 3 real tokens in a 4-wide prefill chunk -> one padded slot.
    mf.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/1));

    const auto*              raw = static_cast<const float*>(mf.prefill().inputPtr("linear_attn_mask"));
    const std::vector<float> mask(raw, raw + RecurrentFixture::kArPrefill);
    EXPECT_EQ(mask, (std::vector<float>{1.f, 1.f, 1.f, 0.f}));

    geniex::testing::stubSetNextToken(-1);
}

// The input is optional: a bundle without it (the common case) must run unchanged.
TEST(LLMModel, RunsWithoutLinearAttnMaskInput) {
    RecurrentModelFixture mf(/*with_linear_attn_mask=*/false);
    geniex::testing::stubSetVocabSize(RecurrentFixture::kVocab);
    geniex::testing::stubSetNextToken(3);

    auto out = mf.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/2));
    EXPECT_EQ(out.size(), 2u);

    geniex::testing::stubSetNextToken(-1);
}

// isEndOfGeneration returns true for a token in spec_.eos_token_ids even when
// no tokenizer is present, and false for any other token.
TEST(LLMModel, IsEndOfGenerationMatchesSpecEosIds) {
    geniex::LLMSpec spec = LLMFixture::makeSpec();
    spec.eos_token_ids   = {7, 42};
    TestableLLMModel model{spec};

    geniex::GenerationConfig cfg;  // no tokenizer

    EXPECT_TRUE(model.isEndOfGeneration(7, cfg));
    EXPECT_TRUE(model.isEndOfGeneration(42, cfg));
    EXPECT_FALSE(model.isEndOfGeneration(1, cfg));
    EXPECT_FALSE(model.isEndOfGeneration(0, cfg));
}

// isEndOfGeneration returns false (not a crash) when gen_cfg.tokenizer is null,
// even for a token that is not in eos_token_ids.
TEST(LLMModel, IsEndOfGenerationNullTokenizerIsSafe) {
    ModelFixture             mf;
    geniex::GenerationConfig cfg;  // tokenizer = nullptr
    EXPECT_FALSE(mf.model.isEndOfGeneration(99, cfg));
}

// discoverKVPairs resolves per-head KV tensors whose names carry an optional
// `_h<n>` suffix (e.g. `swa_key_0_h0_out`, `swa_key_0_h1_out`). Each matched
// output becomes its own KVTensorPair; the suffix is preserved in all siblings.
TEST(LLMModel, DiscoverKVPairsHandlesPerHeadSuffix) {
    using geniex::testing::GraphInfoBuilder;
    using geniex::testing::TensorDesc;

    // Two-head SWA export: layer 0 has h0 and h1 tensors.
    static constexpr uint32_t kH  = 1;
    static constexpr uint32_t kHD = 2;
    static constexpr uint32_t kKV = 4;
    static constexpr uint32_t kAR = 1;

    QnnApi   api;
    IOTensor io{BufferAlloc::DEFAULT};

    std::vector<TensorDesc> inputs{
        {"input_embeds", QNN_DATATYPE_FLOAT_32, {kAR, 4}},
        {"swa_key_0_h0_in", QNN_DATATYPE_FLOAT_32, {kH, 1, kHD, kKV}},
        {"swa_value_0_h0_in", QNN_DATATYPE_FLOAT_32, {kH, 1, kKV, kHD}},
        {"swa_key_0_h1_in", QNN_DATATYPE_FLOAT_32, {kH, 1, kHD, kKV}},
        {"swa_value_0_h1_in", QNN_DATATYPE_FLOAT_32, {kH, 1, kKV, kHD}},
    };
    std::vector<TensorDesc> outputs{
        {"logits", QNN_DATATYPE_FLOAT_32, {kAR, 8}},
        {"swa_key_0_h0_out", QNN_DATATYPE_FLOAT_32, {kH, 1, kHD, kAR}},
        {"swa_value_0_h0_out", QNN_DATATYPE_FLOAT_32, {kH, 1, kAR, kHD}},
        {"swa_key_0_h1_out", QNN_DATATYPE_FLOAT_32, {kH, 1, kHD, kAR}},
        {"swa_value_0_h1_out", QNN_DATATYPE_FLOAT_32, {kH, 1, kAR, kHD}},
    };

    GraphInfoBuilder builder("token_ar1_cl8_1_of_1", inputs, outputs);
    geniex::Graph    g(&builder.graphInfo(), &api, &io);
    g.setup(/*context=*/nullptr);

    geniex::StateBlockSpec block = geniex::makeSwaKVStateBlock();
    auto                   pairs = TestableLLMModel::discoverKVPairs(g, block);

    // Both heads resolved as separate pairs with the _h<n> suffix preserved.
    ASSERT_EQ(pairs.size(), 2u);
    EXPECT_EQ(pairs[0].key_out, "swa_key_0_h0_out");
    EXPECT_EQ(pairs[0].key_in, "swa_key_0_h0_in");
    EXPECT_EQ(pairs[0].value_out, "swa_value_0_h0_out");
    EXPECT_EQ(pairs[0].value_in, "swa_value_0_h0_in");
    EXPECT_EQ(pairs[1].key_out, "swa_key_0_h1_out");
    EXPECT_EQ(pairs[1].key_in, "swa_key_0_h1_in");
    EXPECT_EQ(pairs[1].value_out, "swa_value_0_h1_out");
    EXPECT_EQ(pairs[1].value_in, "swa_value_0_h1_in");
}

// Packed global-KV export: each cache is one `[1,H,...]` input paired with one `[1,H,...]` output, so the
// ordinary name-based discovery applies and both sides report the same head count.
TEST(LLMModel, DiscoverKVPairsHandlesPackedHeads) {
    using geniex::testing::GraphInfoBuilder;
    using geniex::testing::TensorDesc;

    static constexpr uint32_t kH  = 2;
    static constexpr uint32_t kHD = 2;
    static constexpr uint32_t kKV = 4;
    static constexpr uint32_t kAR = 1;

    QnnApi   api;
    IOTensor io{BufferAlloc::DEFAULT};

    std::vector<TensorDesc> inputs{
        {"input_embeds", QNN_DATATYPE_FLOAT_32, {kAR, 4}},
        {"past_key_5_in", QNN_DATATYPE_FLOAT_32, {1, kH, kHD, kKV}},
        {"past_value_5_in", QNN_DATATYPE_FLOAT_32, {1, kH, kKV, kHD}},
    };
    std::vector<TensorDesc> outputs{
        {"logits", QNN_DATATYPE_FLOAT_32, {kAR, 8}},
        {"past_key_5_out", QNN_DATATYPE_FLOAT_32, {1, kH, kHD, kAR}},
        {"past_value_5_out", QNN_DATATYPE_FLOAT_32, {1, kH, kAR, kHD}},
    };

    GraphInfoBuilder builder("token_ar1_cl8_1_of_1", inputs, outputs);
    geniex::Graph    g(&builder.graphInfo(), &api, &io);
    g.setup(/*context=*/nullptr);

    auto pairs = TestableLLMModel::discoverKVPairs(g, geniex::makeKVStateBlock());

    ASSERT_EQ(pairs.size(), 1u);
    EXPECT_EQ(pairs[0].key_in, "past_key_5_in");
    EXPECT_EQ(pairs[0].key_out, "past_key_5_out");
    EXPECT_EQ(pairs[0].value_in, "past_value_5_in");
    EXPECT_EQ(pairs[0].value_out, "past_value_5_out");

    // Packed input and output both report H heads, so copyTokens sees matching geometry.
    EXPECT_EQ(geniex::kv::geometryOf(g.inputSpec("past_key_5_in"), /*is_key=*/true).n_heads, size_t{kH});
    EXPECT_EQ(geniex::kv::geometryOf(g.outputSpec("past_key_5_out"), /*is_key=*/true).n_heads, size_t{kH});
    EXPECT_EQ(geniex::kv::geometryOf(g.inputSpec("past_value_5_in"), /*is_key=*/false).n_heads, size_t{kH});
    EXPECT_EQ(geniex::kv::geometryOf(g.outputSpec("past_value_5_out"), /*is_key=*/false).n_heads, size_t{kH});
}

// A tiled (HMX_WEIGHT_LAYOUT) cache can only shift in whole 32-token blocks;
// an unaligned shift degrades to an element-wise re-tile and logs a one-time
// warning. This drives that specific branch directly, bypassing the full
// decode loop.
TEST(LLMModel, ShiftKVLeftWarnsOnceForUnalignedTiledShift) {
    using geniex::testing::GraphInfoBuilder;
    using geniex::testing::TensorDesc;

    QnnApi     api;
    IOTensor   io{BufferAlloc::DEFAULT};
    TensorDesc key_in{"past_key_0_in", QNN_DATATYPE_UFIXED_POINT_8, {1, 1, 32, 64}};
    key_in.data_format = QNN_TENSOR_DATA_FORMAT_HMX_WEIGHT_LAYOUT;
    std::vector<TensorDesc> inputs{key_in};
    std::vector<TensorDesc> outputs{{"logits", QNN_DATATYPE_FLOAT_32, {1, 8}}};
    GraphInfoBuilder        builder("token_ar1_cl64_1_of_1", inputs, outputs);
    geniex::Graph           g(&builder.graphInfo(), &api, &io);
    g.setup(/*context=*/nullptr);

    TestableLLMModel model{geniex::LLMSpec{}};
    // Two calls: the static "warned" latch means only the first actually logs,
    // but both must run the shift itself without throwing.
    EXPECT_NO_THROW(model.shiftKVLeft(g, "past_key_0_in", /*shift=*/5, /*is_key=*/true));
    EXPECT_NO_THROW(model.shiftKVLeft(g, "past_key_0_in", /*shift=*/3, /*is_key=*/true));
}

// A model can carry both a flat global KV block and a tiled (HMX) sliding-
// window block at once (a real export could ship a tiled swa_* cache
// alongside a flat global one). The layout-detection pass at init must accept
// the mix, and the tiled swa_* block alone must not flip native_kv_ (which
// changes the *global* cache's stride arithmetic).
TEST(LLMModel, DetectsMixedFlatAndTiledKVLayout) {
    using geniex::testing::GraphInfoBuilder;
    using geniex::testing::TensorDesc;
    NoDecodePoolEnv no_pool;

    static constexpr uint32_t kSwaHeadDim = 32;
    static constexpr uint32_t kSwaWindow  = 32;

    QnnApi                       api;
    IOTensor                     io{BufferAlloc::DEFAULT};
    std::deque<GraphInfoBuilder> builders;
    std::vector<geniex::Graph>   graphs;

    auto addGraph = [&](const std::string& name, uint32_t ar) {
        std::vector<TensorDesc> inputs{
            {"input_embeds", QNN_DATATYPE_FLOAT_32, {ar, 4}},
            {"attention_mask", QNN_DATATYPE_FLOAT_32, {ar, 16}},
            {"swa_attention_mask", QNN_DATATYPE_FLOAT_32, {ar, kSwaWindow + ar}},
            {"past_key_0_in", QNN_DATATYPE_FLOAT_32, {1, 1, 2, 15}},
            {"past_value_0_in", QNN_DATATYPE_FLOAT_32, {1, 1, 15, 2}},
        };
        TensorDesc swa_key_in{"swa_key_0_in", QNN_DATATYPE_UFIXED_POINT_8, {1, 1, kSwaHeadDim, kSwaWindow}};
        swa_key_in.data_format = QNN_TENSOR_DATA_FORMAT_HMX_WEIGHT_LAYOUT;
        TensorDesc swa_val_in{"swa_value_0_in", QNN_DATATYPE_UFIXED_POINT_8, {1, 1, kSwaWindow, kSwaHeadDim}};
        swa_val_in.data_format = QNN_TENSOR_DATA_FORMAT_HMX_WEIGHT_LAYOUT;
        inputs.push_back(swa_key_in);
        inputs.push_back(swa_val_in);

        std::vector<TensorDesc> outputs{
            {"logits", QNN_DATATYPE_FLOAT_32, {ar, 8}},
            {"past_key_0_out", QNN_DATATYPE_FLOAT_32, {1, 1, 2, ar}},
            {"past_value_0_out", QNN_DATATYPE_FLOAT_32, {1, 1, ar, 2}},
        };
        TensorDesc swa_key_out{"swa_key_0_out", QNN_DATATYPE_UFIXED_POINT_8, {1, 1, kSwaHeadDim, ar}};
        swa_key_out.data_format = QNN_TENSOR_DATA_FORMAT_HMX_WEIGHT_LAYOUT;
        TensorDesc swa_val_out{"swa_value_0_out", QNN_DATATYPE_UFIXED_POINT_8, {1, 1, ar, kSwaHeadDim}};
        swa_val_out.data_format = QNN_TENSOR_DATA_FORMAT_HMX_WEIGHT_LAYOUT;
        outputs.push_back(swa_key_out);
        outputs.push_back(swa_val_out);

        builders.emplace_back(name, inputs, outputs);
        geniex::Graph g(&builders.back().graphInfo(), &api, &io);
        g.setup(/*context=*/nullptr);
        graphs.push_back(std::move(g));
    };
    addGraph("prefill_ar4_cl16_1_of_1", 4);
    addGraph("token_ar1_cl16_1_of_1", 1);

    struct Fixture {
        IOTensor&                   io;
        std::vector<geniex::Graph>& graphs;
    } fx{io, graphs};

    geniex::LLMSpec spec;
    spec.state_blocks.push_back(geniex::makeKVStateBlock());
    spec.swa_window = kSwaWindow;
    TestableLLMModel model{spec};
    ASSERT_TRUE(model.initFromFixture(fx));

    ASSERT_EQ(model.spec_.state_blocks.size(), 2u);
    geniex::Graph& g0 = model.graph(model.graphIndex(/*phase=*/0, /*shard=*/0, /*cl_idx=*/0));
    EXPECT_EQ(geniex::kv::formatOf(g0.inputSpec("past_key_0_in")), geniex::kv::KVFormat::Flat);
    EXPECT_EQ(geniex::kv::formatOf(g0.inputSpec("swa_key_0_in")), geniex::kv::KVFormat::HmxTiled);
    EXPECT_FALSE(model.native_kv_);
}

// ─────────────────────────────────────────────────────────────────────────────
// llm_spec_loader public API (JSON-sourced spec + provider factories)
// ─────────────────────────────────────────────────────────────────────────────
namespace {

// Writes a minimal metadata.json + genie_config.json into a unique temp dir and
// removes the tree on destruction.
struct TempBundle {
    std::filesystem::path dir;

    TempBundle() {
        dir = std::filesystem::temp_directory_path() / ("geniex_loader_test_" + std::to_string(counter_++));
        std::filesystem::create_directories(dir);
        write("metadata.json", kMetadata);
        write("genie_config.json", kGenieConfig);
    }
    ~TempBundle() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    TempBundle(const TempBundle&)            = delete;
    TempBundle& operator=(const TempBundle&) = delete;

   private:
    void              write(const char* name, const char* body) const { std::ofstream(dir / name) << body; }
    static inline int counter_ = 0;

    static constexpr const char* kMetadata = R"({
        "model_id": "test_llm",
        "vision_preprocessing": {
            "image_width": 336, "image_height": 336, "patch_size": 14,
            "temporal_patch_size": 2, "spatial_merge_size": 2,
            "normalize_mean": [0.5, 0.5, 0.5], "normalize_std": [0.5, 0.5, 0.5]
        },
        "model_files": {
            "ar4_cl16_1_of_1": {
                "inputs": {
                    "inputs_embeds": { "shape": [1, 4, 4] },
                    "attention_mask": { "shape": [1, 4, 16] },
                    "past_key_0_in": { "shape": [1, 1, 2, 16] }
                },
                "outputs": {
                    "logits": { "shape": [1, 4, 8] },
                    "past_key_0_out": { "shape": [1, 1, 2, 4] }
                }
            },
            "vision_encoder.bin": { "inputs": {}, "outputs": {} }
        }
    })";

    static constexpr const char* kGenieConfig = R"({
        "dialog": {
            "type": "basic",
            "context": { "bos-token": 1, "eos-token": [2, 3], "pad-token": 0 },
            "engine": {
                "model": {
                    "positional-encoding": {
                        "rope-theta": 1000000.0,
                        "rope-scaling": { "rope-type": "llama3", "factor": 8.0 }
                    }
                }
            },
            "sampler": { "seed": 42, "temp": 0.7, "top-k": 40, "top-p": 0.9 }
        }
    })";
};

}  // namespace

// parseQAIRTMetadata derives shapes and the vision block from metadata.json
// (retained for the VLM path and model_id dispatch).
TEST(LLMSpecLoader, ParsesMetadataShapesAndVision) {
    TempBundle bundle;
    const auto meta = geniex::parseQAIRTMetadata(bundle.dir);

    EXPECT_EQ(meta.model_id, "test_llm");
    EXPECT_EQ(meta.hidden_size, 4u);
    EXPECT_EQ(meta.num_kv_heads, 1u);
    EXPECT_EQ(meta.head_dim, 2u);
    EXPECT_EQ(meta.vocab_size, 8u);
    EXPECT_EQ(meta.num_hidden_layers, 1u);
    EXPECT_EQ(meta.first_shard_input_hint, "inputs_embeds");
    EXPECT_EQ(meta.vision_encoder_graph, "vision_encoder.bin");
    ASSERT_TRUE(meta.vision_preprocessing.has_value());
    EXPECT_EQ(meta.vision_preprocessing->image_width, 336);
    EXPECT_EQ(meta.vision_preprocessing->patch_size, 14);
}

// parseQAIRTMetadata throws when the bundle has no recognizable shard entries.
TEST(LLMSpecLoader, ParseMetadataThrowsWithoutShards) {
    const auto dir = std::filesystem::temp_directory_path() / "geniex_loader_empty";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "metadata.json") << R"({"model_files": {}})";
    EXPECT_THROW(geniex::parseQAIRTMetadata(dir), std::runtime_error);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// parseGenieConfig reads dialog tokens and the RoPE base/scaling.
TEST(LLMSpecLoader, ParsesGenieConfig) {
    TempBundle bundle;
    const auto gc = geniex::parseGenieConfig(bundle.dir);

    EXPECT_EQ(gc.dialog_type, "basic");
    EXPECT_EQ(gc.bos_token_id, 1);
    EXPECT_EQ(gc.pad_token_id, 0);
    ASSERT_EQ(gc.eos_token_ids.size(), 2u);
    EXPECT_EQ(gc.eos_token_ids[0], 2);
    EXPECT_EQ(gc.eos_token_ids[1], 3);
    EXPECT_FLOAT_EQ(gc.rope_theta, 1000000.0f);
    EXPECT_TRUE(std::holds_alternative<geniex::Llama3RopeScaling>(gc.rope_scaling));
}

// Gemma3/4 genie_config: proportional (partial-rotary) global RoPE, a separate
// local-positional-encoding block, and a perlayer-embedding stream. Exercises
// the Gemma-specific branches in parseGenieConfig / parseRopeScaling.
TEST(LLMSpecLoader, ParsesGemmaDualRopeAndPerLayerEmbedding) {
    const auto dir = std::filesystem::temp_directory_path() / "geniex_loader_gemma";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "genie_config.json") << R"({
        "dialog": {
            "type": "basic",
            "context": { "bos-token": 2, "eos-token": 1, "pad-token": 0 },
            "engine": {
                "model": {
                    "positional-encoding": {
                        "rope-theta": 1000000.0,
                        "rope-scaling": { "rope-type": "proportional", "partial-rotary-factor": 0.25 }
                    },
                    "local-positional-encoding": {
                        "rope-theta": 10000.0,
                        "rope-scaling": { "rope-type": "proportional", "partial-rotary-factor": 0.5 }
                    }
                }
            },
            "embedding": { "lut-path": "embedding_fp32.bin", "size": 1536 },
            "perlayer-embedding": { "lut-path": "per_layer_fp32.bin", "size": 8960 }
        }
    })";

    const auto gc = geniex::parseGenieConfig(dir);

    // Single-integer eos-token parses to a one-element list.
    ASSERT_EQ(gc.eos_token_ids.size(), 1u);
    EXPECT_EQ(gc.eos_token_ids[0], 1);
    // Global RoPE is proportional -> PartialRopeScaling.
    EXPECT_TRUE(std::holds_alternative<geniex::PartialRopeScaling>(gc.rope_scaling));
    // Local (sliding-window) RoPE block parsed with its own theta + scaling.
    EXPECT_TRUE(gc.local_positional_encoding_present);
    EXPECT_FLOAT_EQ(gc.local_rope_theta, 10000.0f);
    EXPECT_TRUE(std::holds_alternative<geniex::PartialRopeScaling>(gc.local_rope_scaling));
    // Both embedding streams resolved to absolute, bundle-relative paths.
    ASSERT_TRUE(gc.embedding_lut_path.has_value());
    EXPECT_EQ(*gc.embedding_lut_path, (dir / "embedding_fp32.bin").string());
    ASSERT_TRUE(gc.perlayer_embedding_lut_path.has_value());
    EXPECT_EQ(*gc.perlayer_embedding_lut_path, (dir / "per_layer_fp32.bin").string());
    EXPECT_EQ(gc.perlayer_embedding_size, 8960u);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// Phi-style longrope config: the factor sets and the pretrained window are parsed.
TEST(LLMSpecLoader, ParsesLongRopeScaling) {
    const auto dir = std::filesystem::temp_directory_path() / "geniex_loader_longrope";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "genie_config.json") << R"({
        "dialog": {
            "type": "basic",
            "context": { "size": 4096, "bos-token": 1, "eos-token": 2 },
            "engine": {
                "model": {
                    "positional-encoding": {
                        "rope-theta": 10000,
                        "rope-scaling": {
                            "rope-type": "longrope",
                            "factor": 32.0,
                            "original-max-position-embeddings": 4096,
                            "long-factor": [1.0, 2.0, 4.0],
                            "short-factor": [1.0, 1.0, 1.0]
                        }
                    }
                }
            }
        }
    })";

    const auto gc = geniex::parseGenieConfig(dir);

    ASSERT_TRUE(std::holds_alternative<geniex::LongRopeScaling>(gc.rope_scaling));
    const auto& lrs = std::get<geniex::LongRopeScaling>(gc.rope_scaling);
    EXPECT_FLOAT_EQ(lrs.factor, 32.0f);
    EXPECT_EQ(lrs.original_max_position_embeddings, 4096u);
    EXPECT_EQ(lrs.long_factor, (std::vector<float>{1.0f, 2.0f, 4.0f}));
    EXPECT_EQ(lrs.short_factor, (std::vector<float>{1.0f, 1.0f, 1.0f}));

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// "max-position-embeddings" is accepted in place of "factor".
TEST(LLMSpecLoader, LongRopeFactorFromMaxPositionEmbeddings) {
    const auto dir = std::filesystem::temp_directory_path() / "geniex_loader_longrope_maxpos";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "genie_config.json") << R"({
        "dialog": {
            "engine": {
                "model": {
                    "positional-encoding": {
                        "rope-scaling": {
                            "rope-type": "longrope",
                            "max-position-embeddings": 131072,
                            "original-max-position-embeddings": 4096,
                            "long-factor": [1.0],
                            "short-factor": [1.0]
                        }
                    }
                }
            }
        }
    })";

    const auto gc = geniex::parseGenieConfig(dir);

    ASSERT_TRUE(std::holds_alternative<geniex::LongRopeScaling>(gc.rope_scaling));
    EXPECT_FLOAT_EQ(std::get<geniex::LongRopeScaling>(gc.rope_scaling).factor, 32.0f);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// Without "factor" or "max-position-embeddings" the scale stays unknown, and the window falls back to 4096.
TEST(LLMSpecLoader, LongRopeWithoutFactorLeavesItUnknown) {
    const auto dir = std::filesystem::temp_directory_path() / "geniex_loader_longrope_nofactor";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "genie_config.json") << R"({
        "dialog": {
            "engine": {
                "model": {
                    "positional-encoding": {
                        "rope-scaling": {
                            "rope-type": "longrope",
                            "long-factor": [1.0],
                            "short-factor": [1.0]
                        }
                    }
                }
            }
        }
    })";

    const auto gc = geniex::parseGenieConfig(dir);

    ASSERT_TRUE(std::holds_alternative<geniex::LongRopeScaling>(gc.rope_scaling));
    const auto& lrs = std::get<geniex::LongRopeScaling>(gc.rope_scaling);
    EXPECT_FLOAT_EQ(lrs.factor, 0.0f);
    EXPECT_EQ(lrs.original_max_position_embeddings, 4096u);

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

namespace {

geniex::ParsedGenieConfig longRopeConfig(
    size_t original, std::vector<float> short_f, std::vector<float> long_f, float factor = 0.0f) {
    geniex::LongRopeScaling lrs;
    lrs.short_factor                     = std::move(short_f);
    lrs.long_factor                      = std::move(long_f);
    lrs.original_max_position_embeddings = original;
    lrs.factor                           = factor;
    geniex::ParsedGenieConfig gc;
    gc.rope_scaling = lrs;
    return gc;
}

}  // namespace

// The factory yields a longrope provider that starts on the short factors and knows the pretrained window.
TEST(LLMSpecLoader, LongRopeProviderStartsShortWithItsWindow) {
    const auto gc = longRopeConfig(/*original=*/4096, {1.0f, 1.0f}, {2.0f, 4.0f}, /*factor=*/32.0f);

    auto  provider = geniex::makeRoPEProvider(/*head_dim=*/4, gc);
    auto* longrope = dynamic_cast<geniex::LongRoPEInputProvider*>(provider.get());
    ASSERT_NE(longrope, nullptr);
    EXPECT_FALSE(longrope->usesLongFactors());
    EXPECT_EQ(longrope->originalMaxPositionEmbeddings(), 4096u);
}

// A missing window falls back to 4096, and a missing scale to the 131072-token default.
TEST(LLMSpecLoader, LongRopeProviderFallsBackWhenWindowAndScaleAreUnset) {
    auto gc = longRopeConfig(/*original=*/0, {1.0f, 1.0f}, {2.0f, 4.0f});

    auto  provider = geniex::makeRoPEProvider(/*head_dim=*/4, gc);
    auto* longrope = dynamic_cast<geniex::LongRoPEInputProvider*>(provider.get());
    ASSERT_NE(longrope, nullptr);
    EXPECT_EQ(longrope->originalMaxPositionEmbeddings(), 4096u);
}

// parseGenieSamplerConfig reads the dialog.sampler defaults.
TEST(LLMSpecLoader, ParsesSamplerConfig) {
    TempBundle bundle;
    const auto s = geniex::parseGenieSamplerConfig(bundle.dir);

    ASSERT_TRUE(s.seed.has_value());
    EXPECT_EQ(*s.seed, 42u);
    ASSERT_TRUE(s.temperature.has_value());
    EXPECT_FLOAT_EQ(*s.temperature, 0.7f);
    ASSERT_TRUE(s.top_k.has_value());
    EXPECT_EQ(*s.top_k, 40);
}

// Missing genie_config.json yields all-default structs, never a throw.
TEST(LLMSpecLoader, MissingGenieConfigReturnsDefaults) {
    const auto dir = std::filesystem::temp_directory_path() / "geniex_loader_no_cfg";
    std::filesystem::create_directories(dir);
    const auto gc = geniex::parseGenieConfig(dir);
    EXPECT_EQ(gc.dialog_type, "basic");
    EXPECT_TRUE(gc.eos_token_ids.empty());
    EXPECT_TRUE(std::holds_alternative<geniex::StandardRope>(gc.rope_scaling));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

// buildSpecSkeleton carries the JSON-sourced fields and a default KV block;
// tensor-derived fields stay zero until inference.
TEST(LLMSpecLoader, BuildsSkeletonSpec) {
    geniex::ParsedGenieConfig gc;
    gc.bos_token_id  = 1;
    gc.eos_token_ids = {2, 3};

    const auto spec = geniex::buildSpecSkeleton(gc);
    EXPECT_EQ(spec.bos_token_id, 1);
    EXPECT_EQ(spec.eos_token_ids, (std::vector<int32_t>{2, 3}));
    EXPECT_EQ(spec.hidden_size, 0u);  // filled later by inferSpecFromGraphs
    ASSERT_EQ(spec.state_blocks.size(), 1u);
    EXPECT_EQ(spec.state_blocks[0].kind, geniex::StateBlockKind::KV);
}

// makeRoPEProvider selects a non-null provider for every rope-scaling variant.
TEST(LLMSpecLoader, MakesRoPEProviderForEveryVariant) {
    constexpr size_t          kHeadDim = 64;
    geniex::ParsedGenieConfig gc;

    gc.rope_scaling = geniex::StandardRope{};
    EXPECT_NE(geniex::makeRoPEProvider(kHeadDim, gc), nullptr);

    gc.rope_scaling = geniex::Llama3RopeScaling{8.0f, 1.0f, 4.0f, 8192};
    EXPECT_NE(geniex::makeRoPEProvider(kHeadDim, gc), nullptr);

    geniex::LongRopeScaling lrs;
    lrs.long_factor                      = std::vector<float>(kHeadDim / 2, 1.0f);
    lrs.short_factor                     = std::vector<float>(kHeadDim / 2, 1.0f);
    lrs.original_max_position_embeddings = 4096;
    gc.rope_scaling                      = lrs;
    EXPECT_NE(geniex::makeRoPEProvider(kHeadDim, gc), nullptr);

    gc.rope_scaling = geniex::PartialRopeScaling{0.5f, 1.0f};
    EXPECT_NE(geniex::makeRoPEProvider(kHeadDim, gc), nullptr);

    geniex::MRopeScaling mrs;
    mrs.mrope_section = {16, 24, 24};
    gc.rope_scaling   = mrs;
    EXPECT_NE(geniex::makeRoPEProvider(kHeadDim, gc), nullptr);
}

// makeEmbeddingProvider maps the first-shard input name to a provider and
// rejects unknown names.
TEST(LLMSpecLoader, MakesEmbeddingProviderByInputName) {
    geniex::ParsedGenieConfig gc;
    gc.eos_token_ids = {2};

    EXPECT_NE(geniex::makeEmbeddingProvider("input_ids", gc), nullptr);
    EXPECT_NE(geniex::makeEmbeddingProvider("inputs_embeds", gc), nullptr);
    EXPECT_NE(geniex::makeEmbeddingProvider("input_embeds", gc), nullptr);
    EXPECT_THROW(geniex::makeEmbeddingProvider("bogus_tensor", gc), std::runtime_error);
}

// modelConfigFromDirectory: a multi-engine dialog (eaglet: target + draft)
// must resolve to the target engine only. Exercises the array-engine target
// selection, ctx-bins, the HTP-extensions override, and the embedding LUT
// discovery all at once.
TEST(LLMSpecLoader, ModelConfigFromDirectoryMultiEngineResolvesTargetCtxBins) {
    const auto      dir = std::filesystem::temp_directory_path() / "geniex_loader_multi_engine";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);

    std::ofstream(dir / "tokenizer.json") << "{}";
    std::ofstream(dir / "target_ctx.bin") << "ctxbin";
    std::ofstream(dir / "custom_ext.json") << R"({"devices":[{"cores":[{}, {}]}]})";
    std::ofstream(dir / "embedding_weights.raw") << "embed";

    std::ofstream(dir / "genie_config.json") << R"({
        "dialog": {
            "engine": [
                {"role": "draft", "model": {"binary": {"ctx-bins": ["draft_ctx.bin"]}}},
                {"role": "target", "model": {"binary": {"ctx-bins": ["target_ctx.bin"]}},
                 "backend": {"extensions": "custom_ext.json"}}
            ],
            "embedding": {"lut-path": "embedding_weights.raw"}
        }
    })";

    const auto cfg = geniex::modelConfigFromDirectory(dir);

    ASSERT_EQ(cfg.model_paths.size(), 1u);
    EXPECT_EQ(cfg.model_paths[0], (dir / "target_ctx.bin").string());
    EXPECT_EQ(cfg.htp_config_path, (dir / "custom_ext.json").string());
    EXPECT_EQ(cfg.num_cores, 2u);
    ASSERT_TRUE(cfg.embedding_path.has_value());
    EXPECT_EQ(*cfg.embedding_path, (dir / "embedding_weights.raw").string());

    std::filesystem::remove_all(dir, ec);
}

// A single-engine dialog (engine is an OBJECT, not an array) is the common
// case; ctx-bins resolve directly off it with no target/draft selection.
TEST(LLMSpecLoader, ModelConfigFromDirectorySingleEngineObjectResolvesCtxBins) {
    const auto      dir = std::filesystem::temp_directory_path() / "geniex_loader_single_engine";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);

    std::ofstream(dir / "tokenizer.json") << "{}";
    std::ofstream(dir / "shard_ctx.bin") << "ctxbin";
    std::ofstream(dir / "genie_config.json") << R"({
        "dialog": {
            "engine": {"model": {"binary": {"ctx-bins": ["shard_ctx.bin"]}}}
        }
    })";

    const auto cfg = geniex::modelConfigFromDirectory(dir);

    ASSERT_EQ(cfg.model_paths.size(), 1u);
    EXPECT_EQ(cfg.model_paths[0], (dir / "shard_ctx.bin").string());
    EXPECT_FALSE(cfg.embedding_path.has_value());

    std::filesystem::remove_all(dir, ec);
}

// ── Native (HMX-tiled) KV cache ──────────────────────────────────────────────
//
// Modeled on the real native-kv bundle (Llama-3.2-3B-Instruct-SSD w4a16): a
// SCATTER cache (kv_len == CL, cache_index input) tiled on both KV in/out. These
// exercise LLMModel's orchestration -- detection, clearing, write-back,
// cache_index, mask geometry -- not the tiled byte order itself (that's
// kv_layout_test.cpp's job); they read back through kv::detile and compare
// against flat reference data.

namespace {

using geniex::testing::NativeKVFixture;

struct NativeModelFixture {
    NoDecodePoolEnv  no_pool;
    NativeKVFixture  fx;
    TestableLLMModel model{NativeKVFixture::makeSpec()};

    NativeModelFixture() { EXPECT_TRUE(model.initFromFixture(fx)); }
};

// The KV input buffer of the (phase, cl) graph, de-tiled to `n_tok` tokens.
std::vector<uint8_t> detiledKV(TestableLLMModel& m, size_t phase, const std::string& name, bool is_key, size_t n_tok) {
    geniex::Graph&       g   = m.graph(m.graphIndex(phase, 0, 0));
    const auto           geo = geniex::kv::geometryOf(g.inputSpec(name), is_key);
    std::vector<uint8_t> out(geo.n_heads * geo.head_dim * n_tok, 0);
    geniex::kv::detile(geo, static_cast<const uint8_t*>(g.inputPtr(name)), out.data(), n_tok);
    return out;
}

// De-tiles `n_tok` tokens out of a graph's own KV OUTPUT buffer, read back AFTER
// generate(): the stub's index-based identity copy (stub_qnnapi.cpp) overwrites
// KV outputs with unrelated input bytes, so a pre-generate snapshot wouldn't
// exercise updateKV/copyKV at all.
std::vector<uint8_t> detiledFrom(const geniex::kv::KVGeometry& geo, const void* ptr, size_t n_tok) {
    std::vector<uint8_t> out(geo.n_heads * geo.head_dim * n_tok, 0);
    geniex::kv::detile(geo, static_cast<const uint8_t*>(ptr), out.data(), n_tok);
    return out;
}

}  // namespace

// A tiled bundle is detected, and the fresh buffers are cleared to 0x00 rather
// than the ufixed8 midpoint 0x80 -- HMX applies no zero-point offset. The real
// bundle's KV OUTPUTS are tiled too, not just its inputs.
TEST(NativeKV, DetectedAndClearedToZero) {
    NativeModelFixture nf;
    const auto&        pairs = nf.model.requireKVStateBlock().shard_pairs[0];
    ASSERT_FALSE(pairs.empty());

    geniex::Graph& g = nf.model.graph(nf.model.graphIndex(0, 0, 0));
    EXPECT_EQ(geniex::kv::formatOf(g.inputSpec(pairs[0].key_in)), geniex::kv::KVFormat::HmxTiled);
    EXPECT_EQ(geniex::kv::formatOf(g.outputSpec(pairs[0].key_out)), geniex::kv::KVFormat::HmxTiled);
    EXPECT_TRUE(nf.model.kvScatter());

    nf.model.resetKVCache();
    const auto*  buf   = static_cast<const uint8_t*>(g.inputPtr(pairs[0].key_in));
    const size_t bytes = g.inputSpec(pairs[0].key_in).byteCount();
    for (size_t i = 0; i < bytes; ++i) ASSERT_EQ(buf[i], 0x00) << "byte " << i;
}

// A scatter cache's kv_len is the full context length at EVERY phase -- there
// is no reserved tail, and no restride between prefill and decode strides.
TEST(NativeKV, PhaseCapacitiesAreTheFullContextLength) {
    NativeModelFixture nf;
    EXPECT_EQ(nf.model.kvLen(0, 0), NativeKVFixture::kContextLen);
    EXPECT_EQ(nf.model.kvLen(1, 0), NativeKVFixture::kContextLen);
}

// Prefill writes the tiled KV output into the tiled cache at the scatter write
// cursor (n_past == 0 for the first chunk), with no rebase since both sides are
// tiled. Reference is read from key_out AFTER generate(), per detiledFrom's
// comment.
TEST(NativeKV, PrefillWriteBackLandsAtTheScatterCursor) {
    NativeModelFixture nf;
    nf.model.resetKVCache();

    const auto& pairs = nf.model.requireKVStateBlock().shard_pairs[0];
    ASSERT_FALSE(pairs.empty());

    geniex::Graph& pg      = nf.model.graph(nf.model.graphIndex(0, 0, 0));
    const auto     out_geo = geniex::kv::geometryOf(pg.outputSpec(pairs[0].key_out), /*is_key=*/true);
    ASSERT_EQ(out_geo.format, geniex::kv::KVFormat::HmxTiled);

    const size_t         n_tok = 3;
    std::vector<int32_t> prompt(n_tok, 1);
    nf.model.generate(prompt, greedyConfig(1));
    ASSERT_GE(nf.model.nPast(), n_tok);

    const int rebase = geniex::kv::deriveRebase(pg.inputSpec(pairs[0].key_in), pg.outputSpec(pairs[0].key_out));
    ASSERT_EQ(rebase, 0) << "a tiled cache fed by a tiled output needs no rebase";

    const auto expected = detiledFrom(out_geo, pg.outputPtr(pairs[0].key_out), n_tok);
    const auto got      = detiledKV(nf.model, 0, pairs[0].key_in, /*is_key=*/true, n_tok);
    ASSERT_EQ(got, expected);
}

// cache_index carries round32(n_past) for a native cache -- block-granular
// scatter-write.
TEST(NativeKV, CacheIndexTracksTheWriteCursor) {
    NativeModelFixture nf;
    nf.model.resetKVCache();

    const size_t         n_tok = 5;
    std::vector<int32_t> prompt(n_tok, 1);
    nf.model.generate(prompt, greedyConfig(1));

    // Check the DECODE graph -- prefill's cache_index (n_past=0) is now stale.
    geniex::Graph& dg  = nf.model.graph(nf.model.graphIndex(1, 0, 0));
    const auto*    idx = static_cast<const int32_t*>(dg.inputPtr("cache_index"));
    ASSERT_NE(idx, nullptr);
    EXPECT_EQ(idx[0], 32) << "round32(n_tok=5) == 32";
}

// Cached tokens must survive a second turn untouched: nothing about a scatter
// cache's write cursor should disturb earlier entries.
TEST(NativeKV, EarlierTokensSurviveASecondTurn) {
    NativeModelFixture nf;
    nf.model.resetKVCache();

    const auto& pairs = nf.model.requireKVStateBlock().shard_pairs[0];

    const size_t         n_tok = 5;
    std::vector<int32_t> prompt(n_tok, 1);
    nf.model.generate(prompt, greedyConfig(1));
    const auto before = detiledKV(nf.model, 0, pairs[0].value_in, /*is_key=*/false, n_tok);

    nf.model.generate(prompt, greedyConfig(1));
    const auto after = detiledKV(nf.model, 0, pairs[0].value_in, /*is_key=*/false, n_tok);
    EXPECT_EQ(before, after) << "tokens 0..n_tok must be untouched by the second turn";
}

// ── Multi-turn conversations ─────────────────────────────────────────────────
// A second generate() continues the conversation held in the KV cache, so a turn
// passes only its new tokens. These tests check the position counter, the token
// history and the tokens the cache holds across turns, including turns that stop
// early, are refused, or follow a reset.

namespace {

using geniex::testing::KVFromEmbedsScope;
using geniex::testing::kvRowTokens;
using geniex::testing::loadIdentityEmbeddingTable;

std::vector<int32_t> concat(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

// A model whose KV rows identify the token that produced them: the stub derives
// each KV row from the first element of its embedding row, and the embedding
// table maps token t to all-t. Token 0 is left out of the conversations below
// because an empty row reads as 0.
struct TrackedModel {
    NoDecodePoolEnv   no_pool;
    KVFromEmbedsScope kv_from_embeds;
    LLMFixture        fx;
    TestableLLMModel  model{LLMFixture::makeSpec()};

    TrackedModel() {
        EXPECT_TRUE(model.initFromFixture(fx));
        loadIdentityEmbeddingTable(model, LLMFixture::kVocab, LLMFixture::kHidden);
        geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    }
    ~TrackedModel() { geniex::testing::stubSetNextToken(-1); }
    TrackedModel(const TrackedModel&)            = delete;
    TrackedModel& operator=(const TrackedModel&) = delete;
};

// nPast counts every token the conversation holds: each turn's prompt plus the
// tokens it generated, all of which the decode loop feeds back and commits.
TEST(LLMModelMultiTurn, NPastAccumulatesAcrossTurns) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    mf.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/2));
    EXPECT_EQ(mf.model.nPast(), 3u + 2u);

    mf.model.generate({4, 6}, greedyConfig(/*max_tokens=*/3));
    EXPECT_EQ(mf.model.nPast(), 3u + 2u + 2u + 3u);

    mf.model.generate({7}, greedyConfig(/*max_tokens=*/1));
    EXPECT_EQ(mf.model.nPast(), 3u + 2u + 2u + 3u + 1u + 1u);

    geniex::testing::stubSetNextToken(-1);
}

// The history lists the token at every position, in order: each turn's prompt
// followed by the tokens it generated.
TEST(LLMModelMultiTurn, TokenHistoryFollowsTheConversation) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(5);

    mf.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/2));
    EXPECT_EQ(mf.model.token_history_, (std::vector<int32_t>{1, 2, 3, 5, 5}));
    EXPECT_EQ(mf.model.token_history_.size(), mf.model.nPast());

    mf.model.generate({4, 6}, greedyConfig(/*max_tokens=*/2));
    EXPECT_EQ(mf.model.token_history_, (std::vector<int32_t>{1, 2, 3, 5, 5, 4, 6, 5, 5}));
    EXPECT_EQ(mf.model.token_history_.size(), mf.model.nPast());

    geniex::testing::stubSetNextToken(-1);
}

// A prompt that spans several prefill chunks lands at the right positions, and
// the next turn starts where the previous one ended.
TEST(LLMModelMultiTurn, ChunkedPromptsAppendAtNPast) {
    TrackedModel t;
    geniex::testing::stubSetNextToken(7);

    // The prefill width is 4, so 6 tokens prefill as [4, 2].
    t.model.generate({1, 2, 3, 4, 5, 6}, greedyConfig(/*max_tokens=*/1));
    t.model.generate({2, 3, 1, 5, 4}, greedyConfig(/*max_tokens=*/1));

    const std::vector<int32_t> expected = concat({{1, 2, 3, 4, 5, 6}, {7}, {2, 3, 1, 5, 4}, {7}});
    ASSERT_EQ(t.model.nPast(), expected.size());
    EXPECT_EQ(t.model.token_history_, expected);
    EXPECT_EQ(kvRowTokens(t.model, expected.size()).keys, expected);
}

// The cache really holds the tokens of every turn, in order: each KV row was
// written for the token at that position, and a later turn leaves earlier rows
// untouched.
TEST(LLMModelMultiTurn, CacheHoldsEveryTurnsTokensInOrder) {
    TrackedModel t;
    geniex::testing::stubSetNextToken(7);

    t.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/2));
    const std::vector<int32_t> after_first = {1, 2, 3, 7, 7};
    {
        const auto rows = kvRowTokens(t.model, after_first.size());
        EXPECT_EQ(rows.keys, after_first);
        EXPECT_EQ(rows.values, after_first);
    }

    t.model.generate({4, 5}, greedyConfig(/*max_tokens=*/2));
    const std::vector<int32_t> after_second = concat({after_first, {4, 5}, {7, 7}});
    ASSERT_EQ(t.model.nPast(), after_second.size());
    const auto rows = kvRowTokens(t.model, after_second.size());
    EXPECT_EQ(rows.keys, after_second);
    EXPECT_EQ(rows.values, after_second);
}

// A turn that ends on the callback commits only the tokens that were fed back,
// so the token the callback refused is not in the cache.
TEST(LLMModelMultiTurn, CallbackStopCommitsOnlyFedTokens) {
    TrackedModel t;
    geniex::testing::stubSetNextToken(6);

    int  calls = 0;
    auto out   = t.model.generate({1, 2}, greedyConfig(/*max_tokens=*/10), [&](int32_t) { return ++calls < 3; });
    ASSERT_EQ(out.size(), 3u);

    EXPECT_EQ(t.model.nPast(), 2u + 2u);
    EXPECT_EQ(t.model.token_history_, (std::vector<int32_t>{1, 2, 6, 6}));
    EXPECT_EQ(kvRowTokens(t.model, 4).keys, (std::vector<int32_t>{1, 2, 6, 6}));

    geniex::testing::stubSetNextToken(4);
    t.model.generate({3}, greedyConfig(/*max_tokens=*/1));
    const std::vector<int32_t> expected = {1, 2, 6, 6, 3, 4};
    EXPECT_EQ(t.model.token_history_, expected);
    EXPECT_EQ(kvRowTokens(t.model, expected.size()).keys, expected);
}

// An EOS ends the turn without entering the cache.
TEST(LLMModelMultiTurn, EosIsNotCommitted) {
    geniex::LLMSpec spec = LLMFixture::makeSpec();
    spec.eos_token_ids   = {7};

    NoDecodePoolEnv   no_pool;
    KVFromEmbedsScope kv_from_embeds;
    LLMFixture        fx;
    TestableLLMModel  model{spec};
    ASSERT_TRUE(model.initFromFixture(fx));
    loadIdentityEmbeddingTable(model, LLMFixture::kVocab, LLMFixture::kHidden);
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);

    geniex::testing::stubSetNextToken(7);
    EXPECT_TRUE(model.generate({1, 2}, greedyConfig(/*max_tokens=*/5)).empty());
    EXPECT_EQ(model.nPast(), 2u);
    EXPECT_EQ(model.token_history_, (std::vector<int32_t>{1, 2}));

    geniex::testing::stubSetNextToken(4);
    model.generate({3}, greedyConfig(/*max_tokens=*/1));
    EXPECT_EQ(model.token_history_, (std::vector<int32_t>{1, 2, 3, 4}));
    EXPECT_EQ(kvRowTokens(model, 4).keys, (std::vector<int32_t>{1, 2, 3, 4}));

    geniex::testing::stubSetNextToken(-1);
}

// A prompt that would overflow the window is refused before anything is
// touched, so the conversation can carry on.
TEST(LLMModelMultiTurn, RejectedPromptLeavesTheConversationIntact) {
    TrackedModel t;
    geniex::testing::stubSetNextToken(7);

    t.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/1));
    const auto history = t.model.token_history_;
    const auto held    = t.model.nPast();

    std::vector<int32_t> too_long(LLMFixture::kContextLen, 1);
    EXPECT_THROW(t.model.generate(too_long, greedyConfig(/*max_tokens=*/1)), geniex::PromptTooLongError);
    EXPECT_EQ(t.model.nPast(), held);
    EXPECT_EQ(t.model.token_history_, history);

    t.model.generate({4}, greedyConfig(/*max_tokens=*/1));
    const auto expected = concat({history, {4, 7}});
    EXPECT_EQ(t.model.token_history_, expected);
    EXPECT_EQ(kvRowTokens(t.model, expected.size()).keys, expected);
}

// After a reset the next turn starts from position zero with no trace of the old
// conversation, in the history or in the cache.
TEST(LLMModelMultiTurn, ResetDiscardsTheConversation) {
    TrackedModel t;
    geniex::testing::stubSetNextToken(7);

    t.model.generate({1, 2, 3, 4}, greedyConfig(/*max_tokens=*/2));
    ASSERT_EQ(t.model.nPast(), 6u);

    t.model.resetKVCache();
    EXPECT_EQ(t.model.nPast(), 0u);
    EXPECT_TRUE(t.model.token_history_.empty());

    t.model.generate({5, 6}, greedyConfig(/*max_tokens=*/1));
    EXPECT_EQ(t.model.token_history_, (std::vector<int32_t>{5, 6, 7}));
    // Rows past the new conversation hold nothing from the old one.
    EXPECT_EQ(kvRowTokens(t.model, 6).keys, (std::vector<int32_t>{5, 6, 7, 0, 0, 0}));
}

// A turn with no token budget still commits its prompt; only the sampled token
// is left out.
TEST(LLMModelMultiTurn, ZeroMaxTokensStillCommitsThePrompt) {
    TrackedModel t;
    geniex::testing::stubSetNextToken(7);

    t.model.generate({1, 2}, greedyConfig(/*max_tokens=*/0));
    EXPECT_EQ(t.model.nPast(), 2u);
    EXPECT_EQ(t.model.token_history_, (std::vector<int32_t>{1, 2}));

    t.model.generate({3}, greedyConfig(/*max_tokens=*/0));
    EXPECT_EQ(t.model.token_history_, (std::vector<int32_t>{1, 2, 3}));
    EXPECT_EQ(kvRowTokens(t.model, 3).keys, (std::vector<int32_t>{1, 2, 3}));
}

// Saving a conversation and loading it into a fresh model resumes it: position,
// history and the tokens held in the cache all come back, and the next turn
// appends to them. The fixture keeps prompt rows and decode rows in different
// buffers and the file holds only the prompt side, so the saved conversation is
// built from prompts alone.
TEST(LLMModelMultiTurn, SavedConversationResumesInAFreshModel) {
    const auto path = (std::filesystem::temp_directory_path() / "geniex_multiturn_kv.bin").string();

    {
        TrackedModel t;
        t.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/0));
        t.model.generate({4, 5}, greedyConfig(/*max_tokens=*/0));
        t.model.saveKVCacheToFile(path);
    }

    TrackedModel fresh;
    fresh.model.loadKVCacheFromFile(path);
    std::remove(path.c_str());

    EXPECT_EQ(fresh.model.nPast(), 5u);
    EXPECT_EQ(fresh.model.token_history_, (std::vector<int32_t>{1, 2, 3, 4, 5}));
    EXPECT_EQ(kvRowTokens(fresh.model, 5).keys, (std::vector<int32_t>{1, 2, 3, 4, 5}));

    geniex::testing::stubSetNextToken(7);
    fresh.model.generate({6}, greedyConfig(/*max_tokens=*/1));
    const std::vector<int32_t> expected = {1, 2, 3, 4, 5, 6, 7};
    EXPECT_EQ(fresh.model.token_history_, expected);
    EXPECT_EQ(kvRowTokens(fresh.model, expected.size()).keys, expected);
}

// Growing into a larger context length in a later turn keeps the position counter
// and history correct and writes the new rows at the right positions. The fixture
// does not share one buffer across context lengths, so the restride of the old
// rows is covered by the reshape test above rather than here.
TEST(LLMModelMultiTurn, ContextPromotionInALaterTurnKeepsPositionsRight) {
    using geniex::testing::MultiCLFixture;
    NoDecodePoolEnv   no_pool;
    KVFromEmbedsScope kv_from_embeds;
    MultiCLFixture    fx;
    TestableLLMModel  model{MultiCLFixture::makeSpec()};
    ASSERT_TRUE(model.initFromFixture(fx));
    loadIdentityEmbeddingTable(model, MultiCLFixture::kVocab, MultiCLFixture::kHidden);
    geniex::testing::stubSetVocabSize(MultiCLFixture::kVocab);
    geniex::testing::stubSetNextToken(7);

    // The first context length holds 8 positions with a prefill width of 4.
    model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/1));
    ASSERT_EQ(model.active_cl_idx_, 0u);

    // The second turn needs more than the first context length can hold.
    model.generate({4, 5, 6, 1}, greedyConfig(/*max_tokens=*/2));
    ASSERT_EQ(model.active_cl_idx_, 1u);

    const std::vector<int32_t> expected = concat({{1, 2, 3}, {7}, {4, 5, 6, 1}, {7, 7}});
    ASSERT_EQ(model.nPast(), expected.size());
    EXPECT_EQ(model.token_history_, expected);
    EXPECT_EQ(kvRowTokens(model, expected.size()).keys, expected);

    geniex::testing::stubSetNextToken(-1);
}

using geniex::testing::LongRopeFixture;

// A model over graphs that take RoPE tables as inputs, configured for longrope with a small pretrained window so a
// test can cross it. The two factor sets differ, so the table a position receives identifies the set in use.
struct LongRopeModel {
    static constexpr float kScale = 32.0f;

    static std::vector<float> shortFactors() { return {1.0f, 1.0f}; }
    static std::vector<float> longFactors() { return {2.0f, 8.0f}; }

    static geniex::ParsedGenieConfig config(size_t window) {
        geniex::LongRopeScaling lrs;
        lrs.short_factor                     = shortFactors();
        lrs.long_factor                      = longFactors();
        lrs.original_max_position_embeddings = window;
        lrs.factor                           = kScale;
        geniex::ParsedGenieConfig gc;
        gc.rope_scaling = lrs;
        return gc;
    }

    size_t            window;
    NoDecodePoolEnv   no_pool;
    KVFromEmbedsScope kv_from_embeds;
    LongRopeFixture   fx;
    TestableLLMModel  model;

    explicit LongRopeModel(size_t pretrained_window = 6)
        : window(pretrained_window), model(LongRopeFixture::makeSpec(), config(pretrained_window)) {
        EXPECT_TRUE(model.initFromFixture(fx));
        loadIdentityEmbeddingTable(model, LongRopeFixture::kVocab, LongRopeFixture::kHidden);
        geniex::testing::stubSetVocabSize(LongRopeFixture::kVocab);
    }
    ~LongRopeModel() { geniex::testing::stubSetNextToken(-1); }
    LongRopeModel(const LongRopeModel&)            = delete;
    LongRopeModel& operator=(const LongRopeModel&) = delete;

    bool usesLong() const { return model.longrope_provider_ && model.longrope_provider_->usesLongFactors(); }

    // The cos/sin table last written to the `phase` graph is the one `factors` give `positions`.
    void expectRope(size_t phase, const std::vector<float>& factors, const std::vector<int32_t>& positions) {
        const geniex::LongRoPEEmbedding ref(LongRopeFixture::kHeadDim,
            10000.0f,
            factors,
            static_cast<int>(std::lround(kScale * static_cast<float>(window))),
            static_cast<int>(window));
        const auto [cos_ref, sin_ref] = ref.forward(positions);
        ASSERT_EQ(cos_ref.size(), positions.size() * LongRopeFixture::kHalfDim);

        const auto& g   = model.graph(model.graphIndex(phase, /*shard=*/0, /*cl_idx=*/0));
        const auto* cos = static_cast<const float*>(g.inputPtr("position_ids_cos"));
        const auto* sin = static_cast<const float*>(g.inputPtr("position_ids_sin"));
        for (size_t i = 0; i < cos_ref.size(); ++i) {
            EXPECT_NEAR(cos[i], cos_ref[i], 1e-5) << "cos[" << i << "]";
            EXPECT_NEAR(sin[i], sin_ref[i], 1e-5) << "sin[" << i << "]";
        }
    }
};

// A sequence that fits the pretrained window keeps the short factors, up to and including the window itself.
TEST(LLMModelLongRope, StaysOnShortFactorsWithinTheWindow) {
    LongRopeModel m;
    geniex::testing::stubSetNextToken(7);

    m.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/3));

    EXPECT_EQ(m.model.nPast(), m.window);
    EXPECT_FALSE(m.usesLong());
    m.expectRope(/*phase=*/0, LongRopeModel::shortFactors(), {0, 1, 2, 0});
    m.expectRope(/*phase=*/1, LongRopeModel::shortFactors(), {5});
}

// A prompt longer than the window is rotated with the long factors from its first chunk, so the one chunk of this
// prompt must already carry them.
TEST(LLMModelLongRope, PromptPastTheWindowStartsOnLongFactors) {
    LongRopeModel m(/*pretrained_window=*/3);
    geniex::testing::stubSetNextToken(7);

    m.model.generate({1, 2, 3, 4}, greedyConfig(/*max_tokens=*/0));

    EXPECT_TRUE(m.usesLong());
    m.expectRope(/*phase=*/0, LongRopeModel::longFactors(), {0, 1, 2, 3});
}

// Decoding on past the window keeps every position on the long factors, and the cache holds the same tokens.
TEST(LLMModelLongRope, LongPromptAndDecodeStayOnLongFactors) {
    LongRopeModel m;
    geniex::testing::stubSetNextToken(7);

    m.model.generate({1, 2, 3, 4, 5, 6, 7, 1}, greedyConfig(/*max_tokens=*/1));

    EXPECT_TRUE(m.usesLong());
    const std::vector<int32_t> expected = {1, 2, 3, 4, 5, 6, 7, 1, 7};
    EXPECT_EQ(m.model.nPast(), expected.size());
    EXPECT_EQ(m.model.token_history_, expected);
    m.expectRope(/*phase=*/0, LongRopeModel::longFactors(), {4, 5, 6, 7});
    m.expectRope(/*phase=*/1, LongRopeModel::longFactors(), {8});
}

// Crossing the window while decoding rebuilds the cache under the long factors: the last prefill the model ran is the
// replay of the six cached tokens, and the history and cache rows are intact afterwards.
TEST(LLMModelLongRope, CrossingTheWindowWhileDecodingReplaysTheCache) {
    LongRopeModel m;
    geniex::testing::stubSetNextToken(7);

    m.model.generate({1, 2, 3, 4}, greedyConfig(/*max_tokens=*/5));

    EXPECT_TRUE(m.usesLong());
    const std::vector<int32_t> expected = {1, 2, 3, 4, 7, 7, 7, 7, 7};
    EXPECT_EQ(m.model.nPast(), expected.size());
    EXPECT_EQ(m.model.token_history_, expected);
    EXPECT_EQ(kvRowTokens(m.model, expected.size()).keys, expected);
    m.expectRope(/*phase=*/0, LongRopeModel::longFactors(), {4, 5, 0, 0});
    m.expectRope(/*phase=*/1, LongRopeModel::longFactors(), {8});
}

// A later turn that takes the conversation past the window replays the earlier turns before its own prompt.
TEST(LLMModelLongRope, CrossingTheWindowInALaterTurnReplaysEarlierTurns) {
    LongRopeModel m;
    geniex::testing::stubSetNextToken(7);

    m.model.generate({1, 2, 3, 4, 5, 6}, greedyConfig(/*max_tokens=*/0));
    ASSERT_EQ(m.model.nPast(), m.window);
    EXPECT_FALSE(m.usesLong());
    m.expectRope(/*phase=*/0, LongRopeModel::shortFactors(), {4, 5, 0, 0});

    m.model.generate({2}, greedyConfig(/*max_tokens=*/0));

    EXPECT_TRUE(m.usesLong());
    const std::vector<int32_t> expected = {1, 2, 3, 4, 5, 6, 2};
    EXPECT_EQ(m.model.nPast(), expected.size());
    EXPECT_EQ(m.model.token_history_, expected);
    EXPECT_EQ(kvRowTokens(m.model, expected.size()).keys, expected);
    m.expectRope(/*phase=*/0, LongRopeModel::longFactors(), {6, 0, 0, 0});
}

// Rows that came from caller-supplied embeddings cannot be rebuilt from token ids, so growing past the window on top
// of them is refused and the sequence is left as it was.
TEST(LLMModelLongRope, RefusesToReplayEmbeddingRowsFromAnEarlierTurn) {
    LongRopeModel m;
    geniex::testing::stubSetNextToken(7);

    m.model.generateFromEmbeddings(
        std::vector<float>(3 * LongRopeFixture::kHidden, 1.0f), greedyConfig(/*max_tokens=*/1));
    ASSERT_EQ(m.model.nPast(), 4u);
    EXPECT_TRUE(m.model.history_has_placeholders_);

    EXPECT_THROW(m.model.generate({1, 2, 3, 4, 5}, greedyConfig(/*max_tokens=*/1)), std::runtime_error);
    EXPECT_FALSE(m.usesLong());
    EXPECT_EQ(m.model.nPast(), 4u);
}

// The same refusal applies when the embedding rows themselves are what grows past the window.
TEST(LLMModelLongRope, RefusesToReplayEmbeddingRowsWithinTheSameTurn) {
    LongRopeModel m;
    geniex::testing::stubSetNextToken(7);

    EXPECT_THROW(m.model.generateFromEmbeddings(
                     std::vector<float>(3 * LongRopeFixture::kHidden, 1.0f), greedyConfig(/*max_tokens=*/5)),
        std::runtime_error);
    EXPECT_FALSE(m.usesLong());
}

// Resetting starts a new sequence: short factors again, and the cache is replayable again.
TEST(LLMModelLongRope, ResetStartsANewSequenceOnShortFactors) {
    LongRopeModel m;
    geniex::testing::stubSetNextToken(7);

    m.model.generate({1, 2, 3, 4, 5, 6, 7, 1}, greedyConfig(/*max_tokens=*/0));
    ASSERT_TRUE(m.usesLong());
    m.model.resetKVCache();
    EXPECT_FALSE(m.usesLong());

    m.model.generateFromEmbeddings(
        std::vector<float>(3 * LongRopeFixture::kHidden, 1.0f), greedyConfig(/*max_tokens=*/0));
    ASSERT_TRUE(m.model.history_has_placeholders_);
    m.model.resetKVCache();
    EXPECT_FALSE(m.model.history_has_placeholders_);

    m.model.generate({1, 2}, greedyConfig(/*max_tokens=*/0));
    EXPECT_FALSE(m.usesLong());
    m.expectRope(/*phase=*/0, LongRopeModel::shortFactors(), {0, 1, 0, 0});
}

// Scoring a sequence starts it on the factor set its length calls for, and leaves the model reset.
TEST(LLMModelLongRope, ForwardLogitsPicksTheFactorSetForTheSequence) {
    LongRopeModel m;

    m.model.forwardLogits({1, 2, 3, 4, 5, 6, 7, 1});
    m.expectRope(/*phase=*/0, LongRopeModel::longFactors(), {4, 5, 6, 7});
    EXPECT_FALSE(m.usesLong());

    m.model.forwardLogits({1, 2, 3});
    m.expectRope(/*phase=*/0, LongRopeModel::shortFactors(), {0, 1, 2, 0});
    EXPECT_FALSE(m.usesLong());
}

namespace {

// Whether a model that loads the saved cache of a `prompt_len`-token prompt plus `generated` tokens is on the long
// factors.
bool loadedCacheUsesLong(size_t prompt_len, int32_t generated) {
    static int counter = 0;
    const auto path =
        (std::filesystem::temp_directory_path() / ("geniex_longrope_kv_" + std::to_string(counter++) + ".bin"))
            .string();
    {
        LongRopeModel src;
        geniex::testing::stubSetNextToken(7);
        src.model.generate(std::vector<int32_t>(prompt_len, 1), greedyConfig(generated));
        src.model.saveKVCacheToFile(path);
    }
    LongRopeModel dst;
    dst.model.loadKVCacheFromFile(path);
    std::remove(path.c_str());
    return dst.usesLong();
}

}  // namespace

// A loaded cache carries no record of its factor set, so it is taken from how long the sequence is.
TEST(LLMModelLongRope, LoadedCacheFollowsItsLength) {
    EXPECT_FALSE(loadedCacheUsesLong(/*prompt_len=*/3, /*generated=*/1));  // 4 tokens
    EXPECT_FALSE(loadedCacheUsesLong(/*prompt_len=*/5, /*generated=*/1));  // 6 tokens, the window itself
    EXPECT_TRUE(loadedCacheUsesLong(/*prompt_len=*/6, /*generated=*/1));   // 7 tokens
}

// A cache too long to replay in one prefill pass cannot switch; the failed attempt leaves the model unchanged.
TEST(LLMModelLongRope, FailedReplayLeavesTheModelOnShortFactors) {
    LongRopeModel m(/*pretrained_window=*/30);
    geniex::testing::stubSetNextToken(7);

    m.model.generate(std::vector<int32_t>(29, 1), greedyConfig(/*max_tokens=*/0));
    ASSERT_EQ(m.model.nPast(), 29u);

    EXPECT_THROW(m.model.generate({2, 3}, greedyConfig(/*max_tokens=*/1)), geniex::ContextLengthExceededError);
    EXPECT_FALSE(m.usesLong());
    EXPECT_EQ(m.model.nPast(), 29u);
}

// The replay needs a history that matches the cache.
TEST(LLMModelLongRope, ReplayRefusesAnInconsistentHistory) {
    LongRopeModel m;
    geniex::testing::stubSetNextToken(7);
    m.model.generate({1, 2, 3}, greedyConfig(/*max_tokens=*/1));

    m.model.token_history_.pop_back();

    EXPECT_THROW(m.model.reprefillAll(/*at_decode_stride=*/false), std::runtime_error);
}

// A decode pool splits each KV write-back across its workers, overlaps prefill
// write-back with the next execute, and runs the CL-promotion and prefill->decode
// restrides on the pool. The cache must end up exactly as with no pool.
TEST(LLMModelMultiTurn, PooledKVWriteBackMatchesInline) {
    using geniex::testing::MultiCLFixture;
    const auto run = [](const char* workers) {
        _putenv_s("GENIEX_DECODE_WORKERS", workers);
        _putenv_s("GENIEX_DECODE_POLL", "1");
        _putenv_s("GENIEX_CLOCK_KEEPER_THREADS", "0");
        KVFromEmbedsScope kv_from_embeds;
        MultiCLFixture    fx;
        TestableLLMModel  model{MultiCLFixture::makeSpec()};
        EXPECT_TRUE(model.initFromFixture(fx));
        loadIdentityEmbeddingTable(model, MultiCLFixture::kVocab, MultiCLFixture::kHidden);
        geniex::testing::stubSetVocabSize(MultiCLFixture::kVocab);
        geniex::testing::stubSetNextToken(7);

        // 6 tokens prefill as [4, 2]; the second chunk promotes CL 8 -> 16.
        model.generate({1, 2, 3, 4, 5, 6}, greedyConfig(/*max_tokens=*/3));
        EXPECT_EQ(model.active_cl_idx_, 1u);
        const auto rows = kvRowTokens(model, model.nPast());

        geniex::testing::stubSetNextToken(-1);
        _putenv_s("GENIEX_DECODE_WORKERS", "");
        _putenv_s("GENIEX_DECODE_POLL", "");
        _putenv_s("GENIEX_CLOCK_KEEPER_THREADS", "");
        return rows;
    };

    const auto serial = run("0");
    const auto pooled = run("3");
    EXPECT_EQ(serial.keys, (std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 7, 7}));
    EXPECT_EQ(pooled.keys, serial.keys);
    EXPECT_EQ(pooled.values, serial.values);
}

// resetKVCache() resets the sampler in place instead of dropping it, so the next
// generate() with the same config reuses it and samples as on the first run.
TEST(LLMModel, ResetKVCacheKeepsSampler) {
    ModelFixture mf;
    geniex::testing::stubSetVocabSize(LLMFixture::kVocab);
    geniex::testing::stubSetNextToken(2);

    geniex::GenerationConfig cfg;
    cfg.enable_sampling = true;
    cfg.seed            = 7;
    cfg.max_tokens      = 3;
    const auto  first   = mf.model.generate({1}, cfg);
    const auto* sampler = mf.model.sampler_.get();
    ASSERT_NE(sampler, nullptr);

    mf.model.resetKVCache();
    EXPECT_EQ(mf.model.sampler_.get(), sampler);
    EXPECT_EQ(mf.model.generate({1}, cfg), first);
    EXPECT_EQ(mf.model.sampler_.get(), sampler);

    geniex::testing::stubSetNextToken(-1);
}

}  // namespace
