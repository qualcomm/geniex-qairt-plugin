// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "geniex-proc/sampler.h"
#include "geniex_export.h"
#include "llm/input_provider.h"
#include "llm/llm_spec_loader.h"  // ParsedGenieConfig
#include "llm/llm_types.h"
#include "llm/token_generator.h"
#include "model.h"
#include "threadpool.h"
#include "types.h"

namespace geniex {

// Thrown by LLMModel::generate when the in-flight generation fills up the
// context window mid-decode (partial output exists).
class GENIEX_API ContextLengthExceededError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

// Thrown by LLMModel::generate when the prompt itself does not fit the max
// context length (prefill fails before any token is produced).
class GENIEX_API PromptTooLongError : public std::runtime_error {
   public:
    using std::runtime_error::runtime_error;
};

class GENIEX_API LLMModel : public Model, public TokenGenerator {
   public:
    explicit LLMModel(LLMSpec spec, ParsedGenieConfig gc = {});
    ~LLMModel() override;

    // Restored after the user-declared destructor suppressed the implicit moves.
    LLMModel(LLMModel&&) noexcept            = default;
    LLMModel& operator=(LLMModel&&) noexcept = default;

    // Returns generated token IDs (excluding the prompt).
    // token_callback is called with each sampled token; return false to stop early.
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_tokens, const GenerationConfig& gen_cfg = {},
        std::function<bool(int32_t)> token_callback = nullptr) override;

    // True when the first shard consumes a float embedding tensor written by an
    // EmbeddingInputProvider (`input_embeds` / `inputs_embeds`) that has an
    // embedding table loaded. Bundles that take `input_ids` and embed on-device
    // cannot accept caller-supplied embeddings.
    bool supportsInputEmbeddings();

    // Width of one embedding row; 0 if the model has not been initialized yet.
    size_t hiddenSize() const { return spec_.hidden_size; }

    // Like generate(), but the prompt is supplied as pre-computed embeddings:
    // flat row-major [n_rows, hiddenSize()], n_rows = input_embeds.size() / hiddenSize().
    // Rows land at the absolute positions nPast() .. nPast() + n_rows - 1 and
    // bypass the token lookup; decoded tokens are looked up as usual.
    // Throws std::runtime_error if !supportsInputEmbeddings(), and
    // std::invalid_argument if the size is zero or not a whole number of rows.
    // The history records placeholder ids, so sliding-window eviction must not be
    // enabled for these turns.
    std::vector<int32_t> generateFromEmbeddings(std::vector<float> input_embeds, const GenerationConfig& gen_cfg = {},
        std::function<bool(int32_t)> token_callback = nullptr);

    // Raw logits from a single (non-autoregressive) forward pass over `tokens`.
    // No sampling, no decode loop -- runs the prefill path and reads the LM-head
    // output directly. Intended for on-target metrics (perplexity, MMLU, MMMU)
    // that score model outputs rather than generate text.
    //
    // all_positions == false (default): returns the last token's logits row,
    //   `vocab_size` floats. Sufficient for next-token / multiple-choice scoring.
    // all_positions == true: returns every position's logits, row-major
    //   [tokens.size(), vocab_size] (tokens.size() * vocab_size floats), so the
    //   caller can compute the per-token log-likelihoods perplexity needs.
    //
    // Runs against a fresh KV cache: it calls resetKVCache() on entry so the
    // result depends only on `tokens`, and again on exit so the model is left
    // clean for the next call. Throws ContextLengthExceededError if `tokens`
    // does not fit the largest context length, and std::invalid_argument if
    // `tokens` is empty. Not affected by, and does not touch, generate()'s
    // sampler state.
    std::vector<float> forwardLogits(const std::vector<int32_t>& tokens, bool all_positions = false) override;

    void resetKVCache() override;
    void saveKVCacheToFile(const std::string& path) const override;
    void loadKVCacheFromFile(const std::string& path) override;

    size_t nPast() const override;

    // Vocabulary size inferred from the LM-head graph's logits tensor (last
    // dim). 0 if the model has not been initialized yet.
    size_t vocabSize() const override;

    // Must be called before initialize().
    void addInputProvider(std::unique_ptr<InputProvider> provider);

    // Returns the EmbeddingInputProvider that writes `tensor_name`, or nullptr.
    //
    // Resolved here, inside geniex_core, on purpose: the providers are
    // constructed in this library, and a dynamic_cast performed in a consumer
    // binary would have to match RTTI across the DLL boundary.
    EmbeddingInputProvider* findEmbeddingProvider(const std::string& tensor_name);

    // Read-only spec accessor for cooperating decoders (e.g. a speculative
    // driver that owns a second engine and must know its inferred layout).
    const LLMSpec& spec() const { return spec_; }

    // Index into spec().context_lengths currently in use; advances as the
    // sequence grows into larger context lengths. A driver that reads graph
    // buffers directly needs it to address decode-phase graph slots.
    size_t activeContextLengthIndex() const { return active_cl_idx_; }

    // Cached-token capacity (kv_len) of the primary KV cache in the
    // (phase, cl_idx) graphs: CL minus the tail reserved for this pass's fresh
    // keys.
    //
    // That tail is the AR width for a flat cache, but round32(AR) for an
    // HMX-tiled one, whose addressing is 32-granular -- so an AR-8 draft graph
    // in a native bundle carries kv_len = CL - 32, not CL - 8. Public because a
    // cooperating driver (the EAGLE loop) needs the other engine's capacity too.
    size_t kvLen(size_t phase, size_t cl_idx) const;

    // Maps (phase, shard, cl_idx) → graphs_ index. Public so a driver holding
    // this engine as a plain LLMModel (e.g. a speculative decoder) can address
    // its graphs directly. phase: 0 = prefill, 1 = decode.
    size_t graphIndex(size_t phase, size_t shard, size_t cl_idx) const;

    // Blocks until all jobs enqueued on this engine's decode pool have finished
    // (no-op if no pool). Orders an async KV commit before the next KV read.
    void drainDecodePool();

    // Rewinds n_past_ to `n_past` without touching KV buffers. Speculative tree
    // building commits scratch KV past the accepted length so deeper tree levels
    // can attend to their ancestors; after the tree is verified the driver
    // rewinds to the committed length. The stale scratch rows are harmless -- the
    // next commit/decode overwrites them. Only valid to shrink n_past_.
    void rewindKVCache(size_t n_past);

    // Byte pointer / spec of a graph output tensor, for cross-engine feature
    // transfer (target body last_hidden_states → draft hidden_states input).
    const void*       outputBytes(size_t graph_idx, const std::string& name) const;
    const TensorSpec& outputTensorSpec(size_t graph_idx, const std::string& name) const;

    // Runs a plain chunked prefill over `tokens` (advancing n_past_) with an
    // optional per-chunk feature seed written into `feature_name`. Public so a
    // speculative driver can prefill its draft engine in lock-step with the
    // target. `feature_rows` supplies one seed row (feature_row_bytes each) per
    // token when non-null. When `captured_features` is non-null it receives one
    // body-feature row per token (from `capture_name`), reassembled across chunks
    // — the prefill output buffer only retains the final chunk, so a driver that
    // needs every position's hidden state must capture here.
    void prefill(const std::vector<int32_t>& tokens, float rope_theta, const uint8_t* feature_rows,
        size_t feature_row_bytes, const std::string& feature_name, std::vector<uint8_t>* captured_features = nullptr,
        const std::string& capture_name = {});

    // Pin the CPU cluster high across a decode window by starting the busy-spin
    // clock keeper on this model's decode pool (no-op if disabled or already
    // running); stop releases it back to the governor. generate() brackets its
    // own loop with these; a driver that runs decodeBatch() directly (e.g. the
    // EAGLE speculative loop over the target) must call them around its decode
    // passes to get the same sustained HTP clocks.
    void startClockKeeper();
    void stopClockKeeper();

   protected:
    bool onInitialized() override;

    // Fills spec_'s tensor-derived fields (shapes, shard wiring, KV pairs) from
    // the loaded graphs_, which onInitialized has sorted by (phase, shard, cl).
    // Sole source of truth for hyperparameters; throws if a field can't resolve.
    void inferSpecFromGraphs();

    // Resolves the KV tensor pairs a shard graph owns. Layer indices are global
    // and may be non-zero-based and non-contiguous across shards, so they are
    // read from the matched tensor names rather than assumed.
    static std::vector<KVTensorPair> discoverKVPairs(const Graph& g, const StateBlockSpec& block);

    // Builds the CPU-side input providers after the spec is inferred.
    // Subclasses override to supply modality-specific providers.
    virtual void createInputProviders();

    // Adds the global-RoPE provider (cos/sin) when the graphs expose a position
    // tensor. Shared with subclasses that build their own embedding provider but
    // still need the standard RoPE wiring.
    void createRoPEProviders();

    // head_dim for a named RoPE cos tensor, scanning all shards' prefill graphs
    // (cos tensor's last dim is head_dim/2). 0 if no shard exposes it.
    size_t discoverRopeHeadDim(const char* cos_tensor_name) const;

    // Reads the last logits row, then either runs the cached sampler chain
    // (advancing penalty / DRY state) or returns argmax when sampler_ is null.
    int32_t sampleNextToken(size_t phase, size_t token_offset = 0);

    // Stops on configured EOS ids and on any token the tokenizer flags as end-of-generation.
    bool isEndOfGeneration(int32_t token, const GenerationConfig& gen_cfg) const;

    // Reads the last logits row from the LM-head output. Shared by the
    // greedy fast path and the sampler-driven path.
    void readLastLogits(size_t phase, size_t token_offset, std::vector<float>& out) const;

    // (Re)build the cached sampler from `gen_cfg` and seed it with this
    // turn's prompt. Called once at the top of generate(). Reuses the
    // existing sampler when config is unchanged so penalty / DRY history
    // persists across multi-turn calls. No-op when sampling is disabled.
    void prepareSampler(const GenerationConfig& gen_cfg, const std::vector<int32_t>& prompt_tokens);

    const StateBlockSpec& requireKVStateBlock() const;

    // Writes a graph's per-shard inputs (attention masks, providers) then executes it.
    // `extra_inputs`, when set, runs after the providers and before execute so a caller
    // can inject inputs the provider chain does not cover — the speculative prefill uses
    // it to write RoPE itself (EAGLE suppresses the RoPE provider) and to seed features.
    void runShard(size_t shard, size_t phase, size_t cl_idx, const LLMRunContext& ctx,
        const std::function<void(Graph&)>& extra_inputs = {});

    // Strided copy of KV tokens between two distinct buffers (output→input after execution).
    // A flat memcpy would corrupt data because src/dst have different strides in the token dim.
    void copyKV(Graph& src_g, const std::string& src_name, bool src_is_output, Graph& dst_g,
        const std::string& dst_name, size_t src_off, size_t dst_off, size_t n_tok, bool is_key);
    void updateKV(size_t s, size_t phase, size_t dst_off, size_t n_tok);
    // updateKV over the KV pairs with index % n_parts == part.
    void updateKVPart(size_t s, size_t phase, size_t dst_off, size_t n_tok, size_t part, size_t n_parts);
    // Queues shard s's KV write-back and recurrent-state advance on the decode pool as
    // one job per worker (inline without workers). `pending`, if set, counts the jobs
    // still running so a caller can wait for this shard alone.
    void enqueueKVUpdate(
        size_t s, size_t phase, size_t dst_off, size_t n_tok, std::shared_ptr<std::atomic<size_t>> pending = nullptr);
    // reshapeKV queued on the decode pool; drainDecodePool() completes it.
    void reshapeKVAsync(size_t shard, size_t old_kv_len, size_t new_kv_len, size_t n_valid);
    std::vector<std::function<void()>> restrideJobs(size_t shard, size_t old_kv_len, size_t new_kv_len, size_t n_valid);
    // fn(i) for i in [0, n) across the decode pool and the caller. Not from a pool job.
    void parallelFor(size_t n, const std::function<void(size_t)>& fn);

    // Token capacity (kv_len) of a KV input tensor, read from its shape.
    size_t kvCapacityOf(Graph& g, const std::string& name, bool is_key) const;

    // Byte bias for writes into `kv_in_name` (0 unless a tiled cache is fed by a
    // flat graph output). Looked up from kv_rebase_, resolved at init.
    int kvRebaseFor(const std::string& kv_in_name) const;

    // True when the primary KV cache is a scatter cache (see kv_scatter_).
    bool kvScatter() const { return kv_scatter_; }

    // Column where a pass starting at `n_past` places its fresh KV, and the width
    // of the mask's key axis. Together these describe the cache geometry to
    // get_attention_mask().
    size_t kvNewBase(size_t phase, size_t cl_idx, size_t n_past) const;
    size_t kvMaskWidth(size_t phase, size_t cl_idx) const;

    // Writes spec_.cache_index_name on `g` when the graph exposes it. No-op for a
    // concat cache.
    void writeCacheIndex(Graph& g, size_t index) const;
    // Shift a fixed-window KV input buffer left by `shift` tokens (drop oldest),
    // making room to append at the tail. Used by sliding-window (swa_*) caches.
    void shiftKVLeft(Graph& g, const std::string& name, size_t shift, bool is_key);

    // Adjusts KV cache stride in-place when promoting to a larger context length.
    // Expanding iterates backward; contracting forward to handle overlapping regions safely.
    void reshapeKV(size_t shard, size_t old_kv_len, size_t new_kv_len, size_t n_valid);

    // Promotes active_cl_idx_ to the smallest CL whose `capacity_phase` graphs can
    // hold `required` cached tokens, restriding all KV layers from the current CL
    // to the new CL at `stride_phase`'s stride.
    //
    // The two phases differ when the buffer currently carries one phase's stride
    // but is being sized for the other's capacity (e.g. generate()'s cleanup
    // promotes for prefill capacity while still at decode stride). Both are
    // resolved through kvLen(), not CL - seq_len.
    bool promoteCL(size_t required, size_t capacity_phase, size_t stride_phase);
    // The CL index promoteCL(required, capacity_phase, ...) would switch to.
    size_t clForCapacity(size_t required, size_t capacity_phase) const;

    // Number of oldest tokens (above n_keep) to discard so `n_fit` more fit within max_cl.
    // Mirrors llama.cpp's context-shift heuristic (~half of n_past - n_keep, or more if
    // needed to fit n_fit). Returns 0 when n_past <= n_keep.
    static size_t computeSlideDiscard(size_t n_past, size_t n_fit, size_t max_cl, size_t n_keep);

    // Evicts the oldest `n_discard` tokens above the anchored `n_keep` prefix, then re-prefills
    // the surviving tail (recovered from token_history_) instead of relocating its cached KV --
    // QAIRT's compiled graphs cache post-RoPE K/V with no facility to re-rotate cached history,
    // so a byte relocation would leave survivors' RoPE rotation at an out-of-distribution
    // position. `at_decode_stride` must be true when called mid-decode-loop. Updates n_past_ and
    // token_history_. Thin wrapper around reprefillKeep() for a contiguous keep set.
    void slideWindowEvict(size_t n_discard, size_t n_keep, bool at_decode_stride);

    // KeyDiff eviction (https://arxiv.org/abs/2504.15364): scores every resident token's key
    // vector against the mean key (the paper's efficient O(n) anchor variant), averaged across
    // every layer and head this cache owns (the paper evicts independently per head/layer, but
    // this runtime shares one attention mask / position cursor across all of them), then keeps
    // the most distinctive `target_count` tokens via kv::selectKeyDiffSurvivors. [0, n_keep) and
    // the last `recent_window` tokens are never eviction candidates. Reuses reprefillKeep() for
    // the same post-RoPE-caching reason slideWindowEvict does.
    void keyDiffEvict(size_t target_count, size_t n_keep, size_t recent_window, bool at_decode_stride);

    // Shared re-prefill core for slideWindowEvict/keyDiffEvict: `keep_indices` (ascending,
    // indices into the current token_history_) are the tokens to retain. The longest contiguous
    // [0, prefix_len) run already sits at the right physical offset and position, so it is kept
    // in place; only the remainder is re-prefilled (recovered from token_history_). Updates
    // n_past_ and token_history_. `at_decode_stride` must be true when called mid-decode-loop.
    void reprefillKeep(const std::vector<size_t>& keep_indices, bool at_decode_stride);

    // A longrope bundle rotates with its short factors while a sequence fits the pretrained window and with its
    // long factors, at every position, once it outgrows it. Cached keys are already rotated, so the first time a
    // sequence ends past the window (`seq_end` tokens in total) the cached prefix is replayed under the long
    // factors. Happens at most once per sequence; no-op for other bundles. `at_decode_stride` says which KV
    // layout is active at the call site. Throws if the prefix cannot be replayed.
    void ensureLongRopeRegime(size_t seq_end, bool at_decode_stride);

    // Rebuilds the whole KV cache by replaying the recorded token history from position 0.
    void reprefillAll(bool at_decode_stride);

    // Runs a chunked prefill pass over `tokens`, writing fresh KV starting at the current n_past_
    // and advancing n_past_ (and token_history_) as each chunk completes. Assumes the KV buffer is
    // currently strided for prefill; callers coming from decode stride must reshapeKV first (see
    // slideWindowEvict). If `last_chunk_size_out` is non-null, receives the final chunk's token
    // count -- needed by generate() to sample the first token, but not by slideWindowEvict's
    // re-prefill, which re-derives already-generated history and passes nullptr.
    //
    // If `all_logits_out` is non-null, every chunk's LM-head logits are appended to it row-major
    // ([chunk_size, vocab_size] per chunk), so the full pass yields [tokens.size(), vocab_size].
    // This also forces the LM-head shard to run on every chunk (the non-final-chunk skip that
    // generate()/slideWindowEvict rely on is suppressed), which costs extra compute -- pass nullptr
    // (the default) unless per-position logits are actually needed. Used by forwardLogits().
    void prefillChunks(
        const std::vector<int32_t>& tokens, size_t* last_chunk_size_out, std::vector<float>* all_logits_out = nullptr);

    // Per-chunk hooks that specialize the shared prefill loop. The plain path (prefillChunks)
    // leaves them empty; the speculative path (prefill) uses them to write RoPE + a feature
    // seed before each shard executes and to capture a body-feature row after each chunk.
    struct PrefillHooks {
        // Force the LM head to run on every chunk, not just the final one. prefillChunks sets
        // this when collecting per-position logits; the speculative prefill leaves it false.
        bool run_lm_head_every_chunk = false;
        // Extra graph inputs written after providers, before execute (speculative RoPE / feature seed).
        // Receives the graph, the chunk's run context, and the running token offset into `tokens`.
        std::function<void(Graph&, const LLMRunContext&, size_t processed)> write_shard_inputs;
        // Runs after a chunk's shard loop completes (speculative feature capture).
        std::function<void(size_t chunk_size)> on_chunk_done;
    };

    // Chunked prefill skeleton shared by prefillChunks() and prefill(): walks `tokens` in
    // seq_len_prefill-sized chunks, runs each shard (skipping the LM-head shard on non-final
    // chunks unless hooks.run_lm_head_every_chunk), and advances n_past_ / token_history_.
    // Assumes the KV buffer is already strided for prefill. `last_chunk_size_out`, when set,
    // receives the final chunk's token count.
    void prefillLoop(const std::vector<int32_t>& tokens, const PrefillHooks& hooks, size_t* last_chunk_size_out);

    LLMSpec                                     spec_;
    ParsedGenieConfig                           gc_;  // JSON-sourced RoPE / token config
    std::vector<std::unique_ptr<InputProvider>> input_providers_;
    size_t                                      shard_count_ = 0;  // total graphs = 2 × shard_count_ × num_cl_
    size_t                                      num_cl_      = 0;
    size_t active_cl_idx_ = 0;  // index into spec_.context_lengths; advances during prefill

    std::vector<std::vector<Connection>>
        shard_hidden_state_;  // outer index = CL variant; hidden state across adjacent prefill shards
    std::vector<std::vector<Connection>> decode_shard_hidden_state_;  // same for decode shards

    size_t kv_state_block_idx_ = std::numeric_limits<size_t>::max();
    size_t n_past_             = 0;

    // KV input tensor name -> byte bias applied when a graph KV output is written
    // into it. Non-zero only for an HMX-tiled cache fed by a flat output; empty
    // for every flat bundle. Resolved by resolveKVLayout().
    std::unordered_map<std::string, int> kv_rebase_;

    // True when the primary KV cache is a SCATTER cache: kv_in spans the whole
    // context length and the graph places this pass's fresh KV inside it at the
    // column given by spec_.cache_index_name, instead of concatenating a separate
    // AR-wide block after a (CL - AR)-wide cache.
    //
    // Consequences, all funnelled through kvLen(): every slot is addressable so
    // there is no reserved tail, kv_len no longer differs between prefill and
    // decode (so the phase restride becomes a no-op), and the attention mask puts
    // the fresh keys at n_past rather than at the end of the axis.
    bool kv_scatter_ = false;

    // True when the primary KV cache is HMX-tiled (ENABLE_NATIVE_KV bundle).
    // Set by resolveKVLayout(); only kvLen() consults it -- every buffer access
    // dispatches on the individual tensor's own format instead.
    bool native_kv_ = false;

    // True when the bundle carries recurrent (linear-attention) state; see StateBlockKind::Recurrent.
    bool has_recurrent_ = false;

    // Token IDs resident in the KV cache: token_history_[i] == the token at KV position i.
    // token_history_.size() == n_past_ always. Populated by prefillChunks() and generate()'s
    // decode loop; truncated by slideWindowEvict() and cleared by resetKVCache(). Exists so
    // slideWindowEvict can recover the surviving tail's token IDs to re-prefill them.
    std::vector<int32_t> token_history_;

    // Longrope RoPE provider, or null for other RoPE schemes. Non-owning.
    LongRoPEInputProvider* longrope_provider_ = nullptr;

    // True when some cached rows came from caller-supplied embeddings, so the recorded token ids cannot
    // reproduce them and the cache cannot be rebuilt from the history.
    bool history_has_placeholders_ = false;

    // Cached sampler state. `sampler_` is null when sampling is disabled
    // (greedy fast path); otherwise it persists across multi-turn calls so
    // penalty / DRY history spans the conversation. `sampler_cfg_` records
    // the config used to build it; prepareSampler() rebuilds when it changes.
    std::unique_ptr<Sampler> sampler_;
    GenerationConfig         sampler_cfg_;
    bool                     sampler_cfg_valid_ = false;

    // Background workers overlapping KV write-back with HTP execute during decode.
    // Also hosts the clock-keeper spinners (active across the decode window).
    std::unique_ptr<ThreadPool> decode_pool_;
    unsigned                    clock_keeper_threads_ = 1;  // GENIEX_CLOCK_KEEPER_THREADS overrides (0 = off)
    uint64_t                    decode_cpu_mask_      = 0;  // shared by KV workers and clock keeper

    // Recurrent (linear-attention) state. Unlike a KV cache it has a fixed size and is rewritten whole on every
    // pass, so there is nothing to append or restride: the `_out` tensors of the pass that just ran simply become
    // the `_in` tensors of the next one.
    //
    // Names of every recurrent `_in` tensor across all shards.
    std::unordered_set<std::string> buildRecurrentInputNameSet() const;
    // Sets every recurrent `_in` buffer to quantized zero (the empty state of a fresh sequence).
    void initRecurrentBuffers();
    // Copies shard `s`'s freshly computed state (out) into its input buffers for the next pass.
    void advanceRecurrentState(size_t s, size_t phase);

   private:
    void buildConnections();

    // Validates every KV tensor's declared layout, resolves the per-tensor rebase
    // into kv_rebase_, and logs what was detected. Called once from
    // onInitialized() after the spec is inferred: a native bundle that silently
    // fell back to the flat path would be an expensive bug to chase, and an
    // unrepresentable tiled geometry must fail at load, not mid-generation.
    void resolveKVLayout();

    // KV input tensor names across all shards, taken from the resolved KV pairs.
    std::unordered_set<std::string> buildKVInputNameSet() const;

    // One-shot fill of every KV input buffer with the encoded-zero pattern
    // for its dtype
    void initKVBuffers();
};

}  // namespace geniex
