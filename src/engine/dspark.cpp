#include "engine/dspark.hpp"
#include "kernels/ink4060_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <unordered_set>

namespace ink4060 {

namespace {

inline size_t align_up_256(size_t n) { return (n + 255ULL) & ~255ULL; }

inline bool check_cuda(cudaError_t ce, const char* what, std::string* err) {
    if (ce == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(ce);
    return false;
}

inline float bf16_to_f32_host(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

}  // namespace

DSparkDrafter::~DSparkDrafter() { shutdown(); }

void DSparkDrafter::shutdown() {
    ready_ = false;
    draft_graphs_.clear();
    prefix_cache_map_.clear();
    prefix_cache_lru_.clear();
    prefix_cache_bytes_ = 0;
    ssd_store_.reset();
    last_f_rnn_owner_ = nullptr;
    if (cuda_backend_) {
        cuda_backend_->free_vram(d_fuse_alpha_);
        cuda_backend_->free_vram(d_fold_q8_codes_);
        cuda_backend_->free_vram(d_fold_q8_sc_);
        cuda_backend_->free_vram(d_fold_bias_);
        cuda_backend_->free_vram(d_rnn_w_state_);
        cuda_backend_->free_vram(d_rnn_w_ctx_);
        cuda_backend_->free_vram(d_global_kv_slab_);
        for (auto* r : resident_local_rings_) cuda_backend_->free_vram(r);
        cuda_backend_->free_vram(scratch_slab_);
        cuda_backend_->free_pinned_ram(h_anchor_stage_);
        cuda_backend_->free_pinned_ram(h_top1_id_stage_);
        cuda_backend_->free_pinned_ram(h_draft_ids_stage_);
        cuda_backend_->free_pinned_ram(h_meta_stage_);
        cuda_backend_->free_pinned_ram(h_block_table_stage_);
    }
    d_fuse_alpha_ = nullptr;
    d_fold_q8_codes_ = nullptr;
    d_fold_q8_sc_ = nullptr;
    d_fold_bias_ = nullptr;
    d_rnn_w_state_ = nullptr;
    d_rnn_w_ctx_ = nullptr;
    d_global_kv_slab_ = nullptr;
    resident_local_rings_.clear();
    resident_owners_.clear();
    free_global_blocks_.clear();
    scratch_slab_ = nullptr;
    scratch_bytes_ = 0;
    d_draft_ids_ = nullptr;
    d_step_meta_ = nullptr;
    h_anchor_stage_ = nullptr;
    h_top1_id_stage_ = nullptr;
    h_draft_ids_stage_ = nullptr;
    h_meta_stage_ = nullptr;
    h_block_table_stage_ = nullptr;
    layers_.clear();
    total_vram_bytes_ = 0;
    weights_ = nullptr;
    cuda_backend_.reset();
    stream_ = nullptr;
}

bool DSparkDrafter::bind_weights(std::string* err) {
    auto req = [&](const std::string& name) -> const LoadedTensor* {
        const LoadedTensor* t = weights_->find(name);
        if (!t && err) *err = "DSparkDrafter missing tensor: " + name;
        return t;
    };

    t_embed_ = req("model.llm.embed.weight");
    t_embed_norm_ = req("model.llm.embed_norm.weight");
    t_unembed_ = req("model.llm.unembed.weight");
    t_fuse_weight_ = req("mtp.fuse_weight");
    t_mask_embed_ = req("mtp.mask_embed");
    t_norm_ = req("mtp.norm.weight");
    t_mh_dflare_norm_ = req("mtp.markov_head.dflare_norm.weight");
    t_mh_rnn_proj_w_ = req("mtp.markov_head.rnn_proj.weight");
    t_mh_rnn_proj_b_ = req("mtp.markov_head.rnn_proj.bias");
    t_mh_hidden_out_w_ = req("mtp.markov_head.hidden_out.weight");
    t_mh_hidden_out_b_ = req("mtp.markov_head.hidden_out.bias");
    t_mh_markov_w1_ = req("mtp.markov_head.markov_w1.weight");
    if (!t_embed_ || !t_embed_norm_ || !t_unembed_ || !t_fuse_weight_ || !t_mask_embed_ || !t_norm_ ||
        !t_mh_dflare_norm_ || !t_mh_rnn_proj_w_ || !t_mh_rnn_proj_b_ ||
        !t_mh_hidden_out_w_ || !t_mh_hidden_out_b_ || !t_mh_markov_w1_) {
        return false;
    }

    std::unordered_set<int> local_set(mtp_.local_layer_ids.begin(), mtp_.local_layer_ids.end());
    layers_.assign(mtp_.num_hidden_layers, DSparkLayerWeights{});
    int loc_idx = 0;
    for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
        DSparkLayerWeights& lw = layers_[i];
        lw.is_local = (local_set.find(i) != local_set.end());
        lw.local_idx = lw.is_local ? (loc_idx++) : -1;
        const std::string p = "mtp.layers." + std::to_string(i);
        lw.dflare_norm = req(p + ".dflare_norm.weight");
        lw.input_layernorm = req(p + ".input_layernorm.weight");
        lw.post_attention_layernorm = req(p + ".post_attention_layernorm.weight");
        lw.q_proj = req(p + ".self_attn.q_proj.weight");
        lw.k_proj = req(p + ".self_attn.k_proj.weight");
        lw.v_proj = req(p + ".self_attn.v_proj.weight");
        lw.o_proj = req(p + ".self_attn.o_proj.weight");
        lw.k_proj_ctx = req(p + ".self_attn.k_proj_ctx.weight");
        lw.v_proj_ctx = req(p + ".self_attn.v_proj_ctx.weight");
        lw.q_norm = req(p + ".self_attn.q_norm.weight");
        lw.k_norm = req(p + ".self_attn.k_norm.weight");
        lw.k_norm_ctx = req(p + ".self_attn.k_norm_ctx.weight");
        lw.gate_proj = req(p + ".mlp.gate_proj.weight");
        lw.up_proj = req(p + ".mlp.up_proj.weight");
        lw.down_proj = req(p + ".mlp.down_proj.weight");
        if (!lw.dflare_norm || !lw.input_layernorm || !lw.post_attention_layernorm ||
            !lw.q_proj || !lw.k_proj || !lw.v_proj || !lw.o_proj || !lw.k_proj_ctx || !lw.v_proj_ctx ||
            !lw.q_norm || !lw.k_norm || !lw.k_norm_ctx ||
            !lw.gate_proj || !lw.up_proj || !lw.down_proj) {
            return false;
        }
    }
    return true;
}

bool DSparkDrafter::init_derived_weights(std::string* err) {
    const int C = mtp_.hidden_size;
    const int R = mtp_.markov_rank;
    const int V = cfg_.unpadded_vocab_size;
    const int num_rows_fw = mtp_.num_hidden_layers + 1;
    const int num_taps = static_cast<int>(mtp_.target_layer_ids.size());

    // 1. Compute fuse_alpha = softmax(fuse_weight.float(), dim=-1)
    std::vector<uint16_t> fw_bf16(static_cast<size_t>(num_rows_fw) * num_taps);
    cuda_backend_->copy_d2h(fw_bf16.data(), t_fuse_weight_->ptr, fw_bf16.size() * sizeof(uint16_t));
    std::vector<float> alpha(fw_bf16.size());
    for (int r = 0; r < num_rows_fw; ++r) {
        float mx = -1e30f;
        for (int t = 0; t < num_taps; ++t) {
            const float v = bf16_to_f32_host(fw_bf16[r * num_taps + t]);
            alpha[r * num_taps + t] = v;
            mx = std::max(mx, v);
        }
        double sum = 0.0;
        for (int t = 0; t < num_taps; ++t) {
            alpha[r * num_taps + t] = std::exp(alpha[r * num_taps + t] - mx);
            sum += alpha[r * num_taps + t];
        }
        for (int t = 0; t < num_taps; ++t) {
            alpha[r * num_taps + t] = static_cast<float>(alpha[r * num_taps + t] / sum);
        }
    }
    d_fuse_alpha_ = static_cast<float*>(cuda_backend_->alloc_vram(alpha.size() * sizeof(float)));
    if (!d_fuse_alpha_) {
        if (err) *err = "Failed allocating d_fuse_alpha_";
        return false;
    }
    cuda_backend_->copy_h2d(d_fuse_alpha_, alpha.data(), alpha.size() * sizeof(float));
    total_vram_bytes_ += alpha.size() * sizeof(float);

    // 2. Split rnn_proj.weight [3*R, 2*R + 2*C] into BF16 w_state [3*R, 2*R] and w_ctx [3*R, 2*C]
    const size_t w_state_bytes = static_cast<size_t>(3 * R) * (2 * R) * sizeof(__nv_bfloat16);
    const size_t w_ctx_bytes = static_cast<size_t>(3 * R) * (2 * C) * sizeof(__nv_bfloat16);
    d_rnn_w_state_ = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(w_state_bytes));
    d_rnn_w_ctx_ = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(w_ctx_bytes));
    if (!d_rnn_w_state_ || !d_rnn_w_ctx_) {
        if (err) *err = "Failed allocating split rnn_proj weights";
        return false;
    }
    total_vram_bytes_ += w_state_bytes + w_ctx_bytes;
    if (t_mh_rnn_proj_w_->meta.qtype == QuantType::Q8_G32) {
        launch_dspark_split_rnn_proj_q8(
            reinterpret_cast<const int8_t*>(t_mh_rnn_proj_w_->sub_ptr(0)),
            reinterpret_cast<const __half*>(t_mh_rnn_proj_w_->sub_ptr(1)),
            d_rnn_w_state_, d_rnn_w_ctx_, 3 * R, 2 * R, 2 * C, stream_);
    } else {
        // BF16 fallback: split row-by-row
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(t_mh_rnn_proj_w_->ptr);
        const int tot_k = 2 * R + 2 * C;
        for (int row = 0; row < 3 * R; ++row) {
            cudaMemcpyAsync(d_rnn_w_state_ + static_cast<size_t>(row) * (2 * R),
                            src + static_cast<size_t>(row) * tot_k,
                            static_cast<size_t>(2 * R) * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_rnn_w_ctx_ + static_cast<size_t>(row) * (2 * C),
                            src + static_cast<size_t>(row) * tot_k + 2 * R,
                            static_cast<size_t>(2 * C) * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
        }
    }

    // 3. Fold hidden_out into target unembed:
    //    fold_weight = unembed [V, C] @ hidden_out.weight [C, R] -> Q8_G32 [V, R] (~51 MiB!)
    //    fold_bias   = unembed [V, C] @ hidden_out.bias [C]      -> FP32 [V]     (~0.8 MiB)
    const size_t fold_codes_bytes = static_cast<size_t>(V) * R;
    const size_t fold_sc_bytes = static_cast<size_t>(V) * (R / 32) * sizeof(__half);
    const size_t fold_bias_bytes = static_cast<size_t>(V) * sizeof(float);
    d_fold_q8_codes_ = static_cast<int8_t*>(cuda_backend_->alloc_vram(fold_codes_bytes));
    d_fold_q8_sc_ = static_cast<__half*>(cuda_backend_->alloc_vram(fold_sc_bytes));
    d_fold_bias_ = static_cast<float*>(cuda_backend_->alloc_vram(fold_bias_bytes));
    if (!d_fold_q8_codes_ || !d_fold_q8_sc_ || !d_fold_bias_) {
        if (err) *err = "Failed allocating folded Markov LM head";
        return false;
    }
    total_vram_bytes_ += fold_codes_bytes + fold_sc_bytes + fold_bias_bytes;

    // Temporary chunk buffers (~12 MiB, freed right after folding!)
    constexpr int kFoldChunk = 1024;
    auto* tmp_ho_t = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(static_cast<size_t>(R) * C * sizeof(__nv_bfloat16)));
    auto* tmp_u_bf = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(static_cast<size_t>(kFoldChunk) * C * sizeof(__nv_bfloat16)));
    auto* tmp_fold_fp32 = static_cast<float*>(cuda_backend_->alloc_vram(static_cast<size_t>(kFoldChunk) * R * sizeof(float)));
    if (!tmp_ho_t || !tmp_u_bf || !tmp_fold_fp32) {
        cuda_backend_->free_vram(tmp_ho_t);
        cuda_backend_->free_vram(tmp_u_bf);
        cuda_backend_->free_vram(tmp_fold_fp32);
        if (err) *err = "Failed allocating temp buffers for LM head folding";
        return false;
    }

    // Transpose hidden_out.weight [C, R] -> [R, C] BF16
    launch_dspark_transpose_bf16(reinterpret_cast<const __nv_bfloat16*>(t_mh_hidden_out_w_->ptr),
                                 tmp_ho_t, C, R, stream_);

    // fold_bias = unembed @ hidden_out.bias (single GEMV!)
    launch_linear(reinterpret_cast<const __nv_bfloat16*>(t_mh_hidden_out_b_->ptr),
                  t_unembed_, nullptr, d_fold_bias_, 1, V, C);

    // Chunked fold_weight = unembed[r0..r1] @ tmp_ho_t^T -> Q8_G32
    for (int r0 = 0; r0 < V; r0 += kFoldChunk) {
        const int nr = std::min(kFoldChunk, V - r0);
        if (t_unembed_->meta.qtype == QuantType::Q6_G32) {
            launch_dspark_dequant_q6_rows(
                t_unembed_->sub_ptr(0), t_unembed_->sub_ptr(1),
                reinterpret_cast<const __half*>(t_unembed_->sub_ptr(2)),
                tmp_u_bf, r0, nr, C, stream_);
        } else if (t_unembed_->meta.qtype == QuantType::Q8_G32) {
            launch_dspark_dequant_q8_rows(
                reinterpret_cast<const int8_t*>(t_unembed_->sub_ptr(0)),
                reinterpret_cast<const __half*>(t_unembed_->sub_ptr(1)),
                tmp_u_bf, r0, nr, C, stream_);
        } else if (t_unembed_->meta.qtype == QuantType::BF16) {
            cudaMemcpyAsync(tmp_u_bf,
                            reinterpret_cast<const __nv_bfloat16*>(t_unembed_->ptr) + static_cast<size_t>(r0) * C,
                            static_cast<size_t>(nr) * C * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
        } else {
            cuda_backend_->free_vram(tmp_ho_t);
            cuda_backend_->free_vram(tmp_u_bf);
            cuda_backend_->free_vram(tmp_fold_fp32);
            if (err) *err = "Unsupported unembed QuantType in DSparkDrafter::init_derived_weights";
            return false;
        }
        launch_gemm_bf16_prefill(tmp_u_bf, tmp_ho_t, nullptr, tmp_fold_fp32, nr, R, C, stream_);
        launch_dspark_quant_fp32_to_q8_rows(tmp_fold_fp32, d_fold_q8_codes_, d_fold_q8_sc_, r0, nr, R, stream_);
    }

    if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark fold sync", err)) {
        cuda_backend_->free_vram(tmp_ho_t);
        cuda_backend_->free_vram(tmp_u_bf);
        cuda_backend_->free_vram(tmp_fold_fp32);
        return false;
    }
    cuda_backend_->free_vram(tmp_ho_t);
    cuda_backend_->free_vram(tmp_u_bf);
    cuda_backend_->free_vram(tmp_fold_fp32);
    return true;
}

bool DSparkDrafter::alloc_kv_and_scratch(int max_total_context_tokens, int max_prefill_chunk,
                                         int resident_local_slots, std::string* err) {
    max_prefill_chunk_ = std::max(8, max_prefill_chunk);
    const int C = mtp_.hidden_size;
    const int H = mtp_.num_attention_heads;
    const int KVH = mtp_.num_key_value_heads;
    const int Q = H * mtp_.head_dim;
    const int KV = KVH * mtp_.head_dim;
    const int IM = mtp_.intermediate_size;
    const int B = mtp_.block_size;
    const int NS = B - 1;
    const int R = mtp_.markov_rank;
    const int V = cfg_.unpadded_vocab_size;

    // 1. Dynamic Global KV Pool for Layer 1 (paged 16-token Q8_0 blocks, 34.0 KiB/block)
    global_block_bytes_ = static_cast<size_t>(kDsparkBlockTokens) * static_cast<size_t>(KVH) * 272ULL;
    max_blocks_ = std::max(64, (max_total_context_tokens + kDsparkBlockTokens - 1) / kDsparkBlockTokens);
    const size_t global_slab_bytes = static_cast<size_t>(max_blocks_) * global_block_bytes_;
    d_global_kv_slab_ = static_cast<uint8_t*>(cuda_backend_->alloc_vram(global_slab_bytes));
    if (!d_global_kv_slab_) {
        if (err) *err = "Failed allocating DSpark Layer-1 Global KV slab";
        return false;
    }
    total_vram_bytes_ += global_slab_bytes;
    free_global_blocks_.clear();
    free_global_blocks_.reserve(static_cast<size_t>(max_blocks_));
    for (int i = max_blocks_ - 1; i >= 0; --i) free_global_blocks_.push_back(i);

    // 2. Resident Local SWA-1024 Ring slots for Layers 0 & 2 (BF16, 8.0 MiB per resident slot)
    const int n_local_layers = static_cast<int>(mtp_.local_layer_ids.size());
    local_ring_bytes_ = static_cast<size_t>(n_local_layers) * static_cast<size_t>(mtp_.sliding_window_size) *
                        2ULL * static_cast<size_t>(KV) * sizeof(__nv_bfloat16);
    const int n_res = std::max(1, resident_local_slots);
    resident_local_rings_.assign(static_cast<size_t>(n_res), nullptr);
    resident_owners_.assign(static_cast<size_t>(n_res), nullptr);
    for (int i = 0; i < n_res; ++i) {
        resident_local_rings_[i] = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(local_ring_bytes_));
        if (!resident_local_rings_[i]) {
            if (err) *err = "Failed allocating DSpark local SWA ring slot";
            return false;
        }
        cuda_backend_->zero_vram(resident_local_rings_[i], local_ring_bytes_);
        total_vram_bytes_ += local_ring_bytes_;
    }

    // 3. Scratch workspace (~16 MiB)
    size_t off = 0;
    auto plan = [&](size_t bytes) -> size_t {
        const size_t cur = off;
        off += align_up_256(bytes);
        return cur;
    };
    const size_t o_ctx_norm = plan(static_cast<size_t>(max_prefill_chunk_) * C * sizeof(__nv_bfloat16));
    const size_t o_k_ctx = plan(static_cast<size_t>(max_prefill_chunk_) * KV * sizeof(__nv_bfloat16));
    const size_t o_v_ctx = plan(static_cast<size_t>(max_prefill_chunk_) * KV * sizeof(__nv_bfloat16));
    const size_t o_f_rnn = plan(static_cast<size_t>(C) * sizeof(__nv_bfloat16));
    const size_t o_anchor = plan(static_cast<size_t>(C) * sizeof(__nv_bfloat16));
    const size_t o_resid = plan(static_cast<size_t>(B) * C * sizeof(__nv_bfloat16));
    const size_t o_h = plan(static_cast<size_t>(B) * C * sizeof(__nv_bfloat16));
    const size_t o_q = plan(static_cast<size_t>(B) * Q * sizeof(__nv_bfloat16));
    const size_t o_k = plan(static_cast<size_t>(B) * KV * sizeof(__nv_bfloat16));
    const size_t o_v = plan(static_cast<size_t>(B) * KV * sizeof(__nv_bfloat16));
    const size_t o_attn = plan(static_cast<size_t>(B) * Q * sizeof(__nv_bfloat16));
    const size_t o_o = plan(static_cast<size_t>(B) * C * sizeof(__nv_bfloat16));
    const size_t o_gate = plan(static_cast<size_t>(B) * IM * sizeof(__nv_bfloat16));
    const size_t o_up = plan(static_cast<size_t>(B) * IM * sizeof(__nv_bfloat16));
    const size_t o_mmid = plan(static_cast<size_t>(B) * IM * sizeof(__nv_bfloat16));
    const size_t o_mout = plan(static_cast<size_t>(B) * C * sizeof(__nv_bfloat16));
    const size_t o_po = plan(static_cast<size_t>(B) * H * kAttnMaxSplits * 128 * sizeof(float));
    const size_t o_pml = plan(static_cast<size_t>(B) * H * kAttnMaxSplits * sizeof(float2));
    const size_t o_base_lg = plan(static_cast<size_t>(NS) * V * sizeof(float));
    const size_t o_mctx_in = plan(static_cast<size_t>(NS) * 2 * C * sizeof(__nv_bfloat16));
    const size_t o_mctx = plan(static_cast<size_t>(NS) * 3 * R * sizeof(float));
    const size_t o_min = plan(static_cast<size_t>(2 * R) * sizeof(__nv_bfloat16));
    const size_t o_mraw = plan(static_cast<size_t>(3 * R) * sizeof(float));
    const size_t o_mlat = plan(static_cast<size_t>(R) * sizeof(__nv_bfloat16));
    const size_t o_sbias = plan(static_cast<size_t>(V) * sizeof(float));
    const size_t o_slg = plan(static_cast<size_t>(V) * sizeof(float));
    const size_t o_tval = plan(sizeof(float));
    const size_t o_tid = plan(sizeof(int32_t));
    const size_t o_dids = plan(8ULL * sizeof(int32_t));
    const size_t o_meta = plan(sizeof(DecodeStepMeta));
    const size_t o_btab = plan(static_cast<size_t>(max_blocks_) * sizeof(int32_t));

    scratch_bytes_ = off;
    scratch_slab_ = static_cast<uint8_t*>(cuda_backend_->alloc_vram(scratch_bytes_));
    if (!scratch_slab_) {
        if (err) *err = "Failed allocating DSpark scratch VRAM";
        return false;
    }
    total_vram_bytes_ += scratch_bytes_;

    auto at = [&](size_t o) -> void* { return scratch_slab_ + o; };
    d_ctx_norm_ = static_cast<__nv_bfloat16*>(at(o_ctx_norm));
    d_k_ctx_ = static_cast<__nv_bfloat16*>(at(o_k_ctx));
    d_v_ctx_ = static_cast<__nv_bfloat16*>(at(o_v_ctx));
    d_f_rnn_ = static_cast<__nv_bfloat16*>(at(o_f_rnn));
    d_anchor_raw_ = static_cast<__nv_bfloat16*>(at(o_anchor));
    d_blk_resid_ = static_cast<__nv_bfloat16*>(at(o_resid));
    d_blk_h_ = static_cast<__nv_bfloat16*>(at(o_h));
    d_blk_q_ = static_cast<__nv_bfloat16*>(at(o_q));
    d_blk_k_ = static_cast<__nv_bfloat16*>(at(o_k));
    d_blk_v_ = static_cast<__nv_bfloat16*>(at(o_v));
    d_blk_attn_ = static_cast<__nv_bfloat16*>(at(o_attn));
    d_blk_o_ = static_cast<__nv_bfloat16*>(at(o_o));
    d_blk_gate_ = static_cast<__nv_bfloat16*>(at(o_gate));
    d_blk_up_ = static_cast<__nv_bfloat16*>(at(o_up));
    d_blk_mlp_mid_ = static_cast<__nv_bfloat16*>(at(o_mmid));
    d_blk_mlp_out_ = static_cast<__nv_bfloat16*>(at(o_mout));
    d_part_o_ = static_cast<float*>(at(o_po));
    d_part_ml_ = static_cast<float2*>(at(o_pml));
    d_base_logits_ = static_cast<float*>(at(o_base_lg));
    d_markov_ctx_in_ = static_cast<__nv_bfloat16*>(at(o_mctx_in));
    d_markov_ctx_ = static_cast<float*>(at(o_mctx));
    d_markov_in_ = static_cast<__nv_bfloat16*>(at(o_min));
    d_markov_raw_ = static_cast<float*>(at(o_mraw));
    d_markov_latent_ = static_cast<__nv_bfloat16*>(at(o_mlat));
    d_step_bias_ = static_cast<float*>(at(o_sbias));
    d_step_logits_ = static_cast<float*>(at(o_slg));
    d_top1_val_ = static_cast<float*>(at(o_tval));
    d_top1_id_ = static_cast<int32_t*>(at(o_tid));
    d_draft_ids_ = static_cast<int32_t*>(at(o_dids));
    d_step_meta_ = static_cast<DecodeStepMeta*>(at(o_meta));
    d_block_table_ = static_cast<int32_t*>(at(o_btab));

    h_anchor_stage_ = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_pinned_ram(static_cast<size_t>(C) * sizeof(__nv_bfloat16)));
    h_top1_id_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(sizeof(int32_t)));
    h_draft_ids_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(8ULL * sizeof(int32_t)));
    h_meta_stage_ = static_cast<DecodeStepMeta*>(cuda_backend_->alloc_pinned_ram(sizeof(DecodeStepMeta)));
    h_block_table_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(static_cast<size_t>(max_blocks_) * sizeof(int32_t)));
    if (!h_anchor_stage_ || !h_top1_id_stage_ || !h_draft_ids_stage_ || !h_meta_stage_ || !h_block_table_stage_) {
        if (err) *err = "Failed allocating DSpark pinned staging";
        return false;
    }

    draft_graphs_.clear();
    draft_graphs_.resize(static_cast<size_t>(n_res));
    for (int i = 0; i < n_res; ++i) {
        for (int ns = 1; ns <= 7; ++ns) {
            draft_graphs_[static_cast<size_t>(i)][static_cast<size_t>(ns)] = std::make_unique<DecodeCudaGraph>();
        }
    }
    return true;
}

bool DSparkDrafter::init(const Ik4060ModelWeights& weights,
                         std::shared_ptr<CudaMemoryBackend> cuda_backend,
                         int max_total_context_tokens,
                         int max_prefill_chunk,
                         int resident_local_slots,
                         std::string* err) {
    shutdown();
    weights_ = &weights;
    cuda_backend_ = std::move(cuda_backend);
    cfg_ = weights.config();
    mtp_ = cfg_.mtp;
    stream_ = cuda_backend_->stream();

    if (!mtp_.enabled) {
        if (err) *err = "Model config has mtp.enabled = false (no DSpark drafter)";
        return false;
    }
    if (!bind_weights(err)) return false;
    if (!init_derived_weights(err)) { shutdown(); return false; }
    if (!alloc_kv_and_scratch(max_total_context_tokens, max_prefill_chunk, resident_local_slots, err)) {
        shutdown();
        return false;
    }
    ready_ = true;
    return true;
}

void DSparkDrafter::launch_linear(const __nv_bfloat16* x, const LoadedTensor* w,
                                  __nv_bfloat16* out_bf16, float* out_fp32,
                                  int rows, int N, int K) const {
    if (w->meta.qtype == QuantType::Q8_G32) {
        const auto* codes = reinterpret_cast<const int8_t*>(w->sub_ptr(0));
        const auto* sc = reinterpret_cast<const __half*>(w->sub_ptr(1));
        if (rows >= 2 && rows <= 8) {
            launch_gemv_batch_q8_g32(x, codes, sc, out_bf16, out_fp32, rows, N, K, stream_);
        } else {
            launch_gemm_q8_g32_prefill(x, codes, sc, out_bf16, out_fp32, rows, N, K, stream_);
        }
    } else if (w->meta.qtype == QuantType::Q6_G32) {
        const auto* lo4 = w->sub_ptr(0);
        const auto* hi2 = w->sub_ptr(1);
        const auto* sc = reinterpret_cast<const __half*>(w->sub_ptr(2));
        if (rows >= 2 && rows <= 8) {
            launch_gemv_batch_q6_g32(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream_);
        } else {
            launch_gemm_q6_g32_prefill(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream_);
        }
    } else {
        launch_gemm_bf16_prefill(x, reinterpret_cast<const __nv_bfloat16*>(w->ptr),
                                 out_bf16, out_fp32, rows, N, K, stream_);
    }
}

void DSparkDrafter::set_cuda_graph(bool enabled) {
    use_cuda_graph_ = enabled;
    if (!enabled) {
        for (auto& arr : draft_graphs_) {
            for (auto& g : arr) {
                if (g) g->reset();
            }
        }
    }
}

size_t DSparkDrafter::draft_graph_num_nodes(int ns) const {
    if (ns < 1 || ns > 7) return 0;
    for (const auto& arr : draft_graphs_) {
        const auto& g = arr[static_cast<size_t>(ns)];
        if (g && g->is_captured()) return g->num_nodes();
    }
    return 0;
}

uint64_t DSparkDrafter::hash_prefix_tokens(const int32_t* tokens, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = reinterpret_cast<const uint8_t*>(tokens);
    const size_t nbytes = count * sizeof(int32_t);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(count);
    h *= 1099511628211ULL;
    return h;
}

bool DSparkDrafter::save_prefix_checkpoint(uint64_t prefix_hash, const DSparkSeqState& dseq,
                                           size_t max_cache_bytes, int expected_ctx_len,
                                           const std::unordered_set<uint64_t>* protected_pack_ids,
                                           uint64_t protected_ckpt_hash) {
    if (!ready_ || !dseq.has_f_rnn || dseq.ctx_start != 0 || dseq.ctx_len <= 0) return false;
    if (expected_ctx_len > 0 && dseq.ctx_len != expected_ctx_len) return false;
    const size_t need_blocks = static_cast<size_t>((dseq.ctx_len + kDsparkBlockTokens - 1) / kDsparkBlockTokens);
    if (dseq.global_blocks.size() < need_blocks) return false;
    const size_t gbytes = need_blocks * global_block_bytes_;
    const size_t f_rnn_bytes = static_cast<size_t>(mtp_.hidden_size) * sizeof(uint16_t);
    const size_t entry_bytes = local_ring_bytes_ + gbytes + f_rnn_bytes;
    const bool ssd_ready = (ssd_store_ != nullptr && ssd_store_->is_open());
    const bool fits_ram = (entry_bytes <= max_cache_bytes);
    if (!fits_ram && !ssd_ready) return false;

    // If already present in RAM, move to front (LRU) and ensure persisted on SSD if attached
    auto it = prefix_cache_map_.find(prefix_hash);
    if (it != prefix_cache_map_.end()) {
        prefix_cache_lru_.splice(prefix_cache_lru_.begin(), prefix_cache_lru_, it->second);
        if (ssd_ready && !ssd_store_->has_dspark_checkpoint(prefix_hash)) {
            const PrefixCheckpoint& cur = *it->second;
            (void)ssd_store_->write_dspark_checkpoint(
                prefix_hash, cur.ctx_start, cur.ctx_len, mtp_.hidden_size, global_block_bytes_,
                cur.f_rnn_bf16.data(), cur.f_rnn_bf16.size(),
                cur.local_rings.data(), cur.local_rings.size(),
                cur.global_blocks_data.data(), cur.global_blocks_data.size(),
                nullptr, protected_pack_ids, protected_ckpt_hash);
        }
        return true;
    }

    // If too large for RAM and already persisted on SSD, avoid redundant ~200 MiB GPU->Host D2H copy!
    if (!fits_ram && ssd_ready && ssd_store_->has_dspark_checkpoint(prefix_hash)) {
        return true;
    }

    PrefixCheckpoint ckpt{};
    ckpt.hash = prefix_hash;
    ckpt.ctx_start = dseq.ctx_start;
    ckpt.ctx_len = dseq.ctx_len;
    ckpt.total_bytes = entry_bytes;

    // Ensure GPU stream finished any async ingest before D2H snapshot
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    if (last_f_rnn_owner_ == &dseq && d_f_rnn_) {
        ckpt.f_rnn_bf16.resize(static_cast<size_t>(mtp_.hidden_size));
        cuda_backend_->copy_d2h(ckpt.f_rnn_bf16.data(), d_f_rnn_, f_rnn_bytes);
    } else if (dseq.f_rnn_bf16.size() == static_cast<size_t>(mtp_.hidden_size)) {
        ckpt.f_rnn_bf16 = dseq.f_rnn_bf16;
    } else {
        return false;
    }

    ckpt.local_rings.resize(local_ring_bytes_);
    if (dseq.resident_local_slot >= 0 &&
        static_cast<size_t>(dseq.resident_local_slot) < resident_local_rings_.size() &&
        resident_owners_[static_cast<size_t>(dseq.resident_local_slot)] == &dseq) {
        cuda_backend_->copy_d2h(ckpt.local_rings.data(),
                                resident_local_rings_[static_cast<size_t>(dseq.resident_local_slot)],
                                local_ring_bytes_);
    } else if (dseq.ram_local_rings) {
        std::memcpy(ckpt.local_rings.data(), dseq.ram_local_rings, local_ring_bytes_);
    } else {
        return false;
    }

    ckpt.global_blocks_data.resize(gbytes);
    for (size_t i = 0; i < need_blocks; ++i) {
        const int32_t b = dseq.global_blocks[i];
        cudaMemcpyAsync(ckpt.global_blocks_data.data() + i * global_block_bytes_,
                        d_global_kv_slab_ + static_cast<size_t>(b) * global_block_bytes_,
                        global_block_bytes_, cudaMemcpyDeviceToHost, stream_);
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;

    // Persist to Tier-2 NVMe SSD so DSpark stays ON across RAM eviction and full server restarts!
    bool ssd_ok = false;
    if (ssd_ready) {
        ssd_ok = ssd_store_->write_dspark_checkpoint(
            prefix_hash, ckpt.ctx_start, ckpt.ctx_len, mtp_.hidden_size, global_block_bytes_,
            ckpt.f_rnn_bf16.data(), ckpt.f_rnn_bf16.size(),
            ckpt.local_rings.data(), ckpt.local_rings.size(),
            ckpt.global_blocks_data.data(), ckpt.global_blocks_data.size(),
            nullptr, protected_pack_ids, protected_ckpt_hash);
    }

    if (fits_ram) {
        // Evict LRU RAM entries until within RAM budget (evicted entries remain safely on SSD!)
        while (!prefix_cache_lru_.empty() && (prefix_cache_bytes_ + entry_bytes > max_cache_bytes)) {
            const auto& tail = prefix_cache_lru_.back();
            prefix_cache_bytes_ -= tail.total_bytes;
            prefix_cache_map_.erase(tail.hash);
            prefix_cache_lru_.pop_back();
        }
        prefix_cache_lru_.push_front(std::move(ckpt));
        prefix_cache_map_[prefix_hash] = prefix_cache_lru_.begin();
        prefix_cache_bytes_ += entry_bytes;
        return true;
    }
    return ssd_ok;
}

bool DSparkDrafter::upload_prefix_checkpoint(const PrefixCheckpoint& ckpt, DSparkSeqState& dseq) {
    const size_t n_blocks = ckpt.global_blocks_data.size() / global_block_bytes_;
    release_seq(dseq);
    if (free_global_blocks_.size() < n_blocks) return false;

    dseq.ctx_start = ckpt.ctx_start;
    dseq.ctx_len = ckpt.ctx_len;
    dseq.f_rnn_bf16 = ckpt.f_rnn_bf16;
    dseq.has_f_rnn = !ckpt.f_rnn_bf16.empty();
    dseq.adaptive_draft_steps = 4;
    dseq.ema_accepted = 2.0f;

    dseq.global_blocks.reserve(n_blocks);
    for (size_t i = 0; i < n_blocks; ++i) {
        const int32_t b = free_global_blocks_.back();
        free_global_blocks_.pop_back();
        dseq.global_blocks.push_back(b);
        cudaMemcpyAsync(d_global_kv_slab_ + static_cast<size_t>(b) * global_block_bytes_,
                        ckpt.global_blocks_data.data() + i * global_block_bytes_,
                        global_block_bytes_, cudaMemcpyHostToDevice, stream_);
    }
    __nv_bfloat16* local_ring = pin_local_ring(dseq);
    cudaMemcpyAsync(local_ring, ckpt.local_rings.data(), local_ring_bytes_,
                    cudaMemcpyHostToDevice, stream_);
    if (dseq.has_f_rnn) {
        cudaMemcpyAsync(d_f_rnn_, dseq.f_rnn_bf16.data(),
                        dseq.f_rnn_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
        last_f_rnn_owner_ = &dseq;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        release_seq(dseq);
        return false;
    }
    return true;
}

bool DSparkDrafter::restore_prefix_checkpoint(uint64_t prefix_hash, DSparkSeqState& dseq, int expected_ctx_len) {
    if (!ready_) return false;
    auto it = prefix_cache_map_.find(prefix_hash);
    if (it != prefix_cache_map_.end()) {
        const PrefixCheckpoint& ckpt = *it->second;
        if (expected_ctx_len > 0 && ckpt.ctx_len != expected_ctx_len) return false;
        prefix_cache_lru_.splice(prefix_cache_lru_.begin(), prefix_cache_lru_, it->second);
        return upload_prefix_checkpoint(ckpt, dseq);
    }

    // Tier-2 SSD fallback: restore DSpark checkpoint from NVMe SSD after RAM eviction or server restart!
    if (ssd_store_ && ssd_store_->is_open()) {
        PrefixCheckpoint ckpt{};
        ckpt.hash = prefix_hash;
        if (!ssd_store_->read_dspark_checkpoint(prefix_hash, expected_ctx_len,
                                                mtp_.hidden_size, global_block_bytes_, local_ring_bytes_,
                                                ckpt.ctx_start, ckpt.ctx_len,
                                                ckpt.f_rnn_bf16, ckpt.local_rings, ckpt.global_blocks_data)) {
            return false;
        }
        ckpt.total_bytes = ckpt.f_rnn_bf16.size() * sizeof(uint16_t) +
                           ckpt.local_rings.size() + ckpt.global_blocks_data.size();
        if (!upload_prefix_checkpoint(ckpt, dseq)) return false;

        // Warm RAM LRU with the restored checkpoint if it fits within default 512 MiB RAM budget
        constexpr size_t kDefaultDsparkRamBudget = 512ULL * 1024 * 1024;
        if (ckpt.total_bytes <= kDefaultDsparkRamBudget) {
            while (!prefix_cache_lru_.empty() && (prefix_cache_bytes_ + ckpt.total_bytes > kDefaultDsparkRamBudget)) {
                const auto& tail = prefix_cache_lru_.back();
                prefix_cache_bytes_ -= tail.total_bytes;
                prefix_cache_map_.erase(tail.hash);
                prefix_cache_lru_.pop_back();
            }
            prefix_cache_bytes_ += ckpt.total_bytes;
            prefix_cache_lru_.push_front(std::move(ckpt));
            prefix_cache_map_[prefix_hash] = prefix_cache_lru_.begin();
        }
        return true;
    }

    return false;
}

void DSparkDrafter::reset_seq(DSparkSeqState& dseq, int ctx_start) {
    release_seq(dseq);
    dseq.ctx_start = ctx_start;
    dseq.ctx_len = 0;
    dseq.has_f_rnn = false;
    dseq.f_rnn_bf16.assign(static_cast<size_t>(mtp_.hidden_size), 0);
    dseq.adaptive_draft_steps = 4;
    dseq.ema_accepted = 2.0f;
}

void DSparkDrafter::release_seq(DSparkSeqState& dseq) {
    if (last_f_rnn_owner_ == &dseq) last_f_rnn_owner_ = nullptr;
    for (int32_t b : dseq.global_blocks) free_global_blocks_.push_back(b);
    dseq.global_blocks.clear();
    if (dseq.resident_local_slot >= 0 &&
        static_cast<size_t>(dseq.resident_local_slot) < resident_owners_.size()) {
        if (resident_owners_[dseq.resident_local_slot] == &dseq) {
            resident_owners_[dseq.resident_local_slot] = nullptr;
        }
        dseq.resident_local_slot = -1;
    }
    if (dseq.ram_local_rings && cuda_backend_) {
        cuda_backend_->free_pinned_ram(dseq.ram_local_rings);
        dseq.ram_local_rings = nullptr;
    }
    dseq.ctx_len = 0;
    dseq.has_f_rnn = false;
}

bool DSparkDrafter::ensure_global_blocks(DSparkSeqState& dseq, int rel_tokens) {
    if (rel_tokens <= 0) return true;
    const size_t need = static_cast<size_t>((rel_tokens + kDsparkBlockTokens - 1) / kDsparkBlockTokens);
    while (dseq.global_blocks.size() < need) {
        if (free_global_blocks_.empty()) return false;
        dseq.global_blocks.push_back(free_global_blocks_.back());
        free_global_blocks_.pop_back();
    }
    return true;
}

__nv_bfloat16* DSparkDrafter::pin_local_ring(DSparkSeqState& dseq) {
    dseq.last_use_tick = ++lru_clock_;
    if (dseq.resident_local_slot >= 0 &&
        resident_owners_[dseq.resident_local_slot] == &dseq) {
        return resident_local_rings_[dseq.resident_local_slot];
    }

    int chosen = -1;
    for (size_t i = 0; i < resident_owners_.size(); ++i) {
        if (resident_owners_[i] == nullptr) { chosen = static_cast<int>(i); break; }
    }
    if (chosen < 0) {
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < resident_owners_.size(); ++i) {
            if (resident_owners_[i]->last_use_tick < oldest) {
                oldest = resident_owners_[i]->last_use_tick;
                chosen = static_cast<int>(i);
            }
        }
        // Evict victim's local SWA rings (8 MiB) to pinned host RAM
        DSparkSeqState* victim = resident_owners_[chosen];
        if (!victim->ram_local_rings) {
            victim->ram_local_rings = cuda_backend_->alloc_pinned_ram(local_ring_bytes_);
        }
        if (victim->ram_local_rings) {
            cuda_backend_->copy_d2h(victim->ram_local_rings, resident_local_rings_[chosen], local_ring_bytes_);
        }
        victim->resident_local_slot = -1;
        resident_owners_[chosen] = nullptr;
    }

    resident_owners_[chosen] = &dseq;
    dseq.resident_local_slot = chosen;
    if (dseq.ram_local_rings) {
        cuda_backend_->copy_h2d(resident_local_rings_[chosen], dseq.ram_local_rings, local_ring_bytes_);
        cuda_backend_->free_pinned_ram(dseq.ram_local_rings);
        dseq.ram_local_rings = nullptr;
    } else {
        cuda_backend_->zero_vram(resident_local_rings_[chosen], local_ring_bytes_);
    }
    return resident_local_rings_[chosen];
}

void DSparkDrafter::upload_block_table(const DSparkSeqState& dseq) {
    const int n = static_cast<int>(dseq.global_blocks.size());
    if (n <= 0) return;
    std::memcpy(h_block_table_stage_, dseq.global_blocks.data(), static_cast<size_t>(n) * sizeof(int32_t));
    cudaMemcpyAsync(d_block_table_, h_block_table_stage_, static_cast<size_t>(n) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);
}

bool DSparkDrafter::ingest_context_taps(DSparkSeqState& dseq,
                                        const __nv_bfloat16* d_taps_bf16,
                                        int pos0,
                                        int count,
                                        bool update_f_rnn,
                                        std::string* err,
                                        bool sync_after) {
    if (!ready_ || count <= 0) return true;
    if (count > max_prefill_chunk_) {
        if (err) *err = "DSparkDrafter::ingest_context_taps count exceeds max_prefill_chunk";
        return false;
    }
    if (pos0 < dseq.ctx_start) {
        if (err) *err = "DSparkDrafter::ingest_context_taps pos0 < ctx_start";
        return false;
    }

    const int rel_pos0 = pos0 - dseq.ctx_start;
    if (!ensure_global_blocks(dseq, rel_pos0 + count)) {
        if (err) *err = "DSparkDrafter Layer-1 Global KV pool exhausted";
        return false;
    }
    __nv_bfloat16* local_ring = pin_local_ring(dseq);
    upload_block_table(dseq);

    const int C = mtp_.hidden_size;
    const int KVH = mtp_.num_key_value_heads;
    const int KV = KVH * mtp_.head_dim;
    const int num_taps = static_cast<int>(mtp_.target_layer_ids.size());

    for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
        const DSparkLayerWeights& lw = layers_[i];
        launch_dspark_mix_rmsnorm(d_taps_bf16, d_fuse_alpha_ + i * num_taps,
                                  reinterpret_cast<const __nv_bfloat16*>(lw.dflare_norm->ptr),
                                  d_ctx_norm_, count, num_taps, C, mtp_.rms_norm_eps, stream_);
        launch_linear(d_ctx_norm_, lw.k_proj_ctx, d_k_ctx_, nullptr, count, KV, C);
        launch_linear(d_ctx_norm_, lw.v_proj_ctx, d_v_ctx_, nullptr, count, KV, C);
        launch_dspark_qk_norm_rope(nullptr, d_k_ctx_, nullptr,
                                   reinterpret_cast<const __nv_bfloat16*>(lw.k_norm_ctx->ptr),
                                   pos0, count, 0, KVH, mtp_.head_dim,
                                   mtp_.rope_theta, mtp_.rms_norm_eps, stream_);
        if (lw.is_local) {
            launch_dspark_kv_write_local_bf16(d_k_ctx_, d_v_ctx_, local_ring,
                                              pos0, count, lw.local_idx, mtp_.sliding_window_size,
                                              KVH, mtp_.head_dim, stream_);
        } else {
            launch_dspark_kv_write_global_q8(d_k_ctx_, d_v_ctx_, d_global_kv_slab_, d_block_table_,
                                             rel_pos0, count, KVH, mtp_.head_dim, stream_);
        }
    }

    if (update_f_rnn) {
        if (last_f_rnn_owner_ != nullptr && last_f_rnn_owner_ != &dseq && last_f_rnn_owner_->has_f_rnn) {
            last_f_rnn_owner_->f_rnn_bf16.resize(static_cast<size_t>(C));
            cudaMemcpyAsync(last_f_rnn_owner_->f_rnn_bf16.data(), d_f_rnn_,
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        }
        const __nv_bfloat16* last_tap = d_taps_bf16 + static_cast<size_t>(count - 1) * num_taps * C;
        launch_dspark_mix_rmsnorm(last_tap, d_fuse_alpha_ + mtp_.num_hidden_layers * num_taps,
                                  reinterpret_cast<const __nv_bfloat16*>(t_mh_dflare_norm_->ptr),
                                  d_f_rnn_, 1, num_taps, C, mtp_.rms_norm_eps, stream_);
        if (sync_after) {
            dseq.f_rnn_bf16.resize(static_cast<size_t>(C));
            cudaMemcpyAsync(dseq.f_rnn_bf16.data(), d_f_rnn_,
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
        }
        dseq.has_f_rnn = true;
        last_f_rnn_owner_ = &dseq;
    }

    if (sync_after) {
        if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark ingest_context_taps sync", err)) return false;
    }
    dseq.ctx_len = std::max(dseq.ctx_len, rel_pos0 + count);
    return true;
}

bool DSparkDrafter::draft_block(DSparkSeqState& dseq,
                                int32_t anchor_token,
                                int pos_start,
                                const SamplingParams& sp,
                                std::vector<int32_t>& out_draft_tokens,
                                std::vector<std::vector<float>>* out_draft_probs,
                                std::string* err,
                                int num_draft_steps) {
    if (!ready_) {
        if (err) *err = "DSparkDrafter not initialized";
        return false;
    }
    const int C = mtp_.hidden_size;
    const int H = mtp_.num_attention_heads;
    const int KVH = mtp_.num_key_value_heads;
    const int Q = H * mtp_.head_dim;
    const int KV = KVH * mtp_.head_dim;
    const int IM = mtp_.intermediate_size;
    const int B = mtp_.block_size;
    const int max_ns = B - 1;
    const int NS = (num_draft_steps > 0 && num_draft_steps < max_ns) ? num_draft_steps : max_ns;
    const int R = mtp_.markov_rank;
    const int V = cfg_.unpadded_vocab_size;

    __nv_bfloat16* local_ring = pin_local_ring(dseq);
    const int res_slot = dseq.resident_local_slot;
    upload_block_table(dseq);
    if (last_f_rnn_owner_ != &dseq) {
        if (last_f_rnn_owner_ != nullptr && last_f_rnn_owner_->has_f_rnn) {
            last_f_rnn_owner_->f_rnn_bf16.resize(static_cast<size_t>(C));
            cudaMemcpyAsync(last_f_rnn_owner_->f_rnn_bf16.data(), d_f_rnn_,
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        }
        if (dseq.has_f_rnn && dseq.f_rnn_bf16.size() == static_cast<size_t>(C)) {
            cudaMemcpyAsync(d_f_rnn_, dseq.f_rnn_bf16.data(),
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
        } else {
            cudaMemsetAsync(d_f_rnn_, 0, static_cast<size_t>(C) * sizeof(uint16_t), stream_);
        }
        last_f_rnn_owner_ = &dseq;
    }

    // Upload per-round dynamic inputs outside CUDA Graph
    const size_t vocab_rows = static_cast<size_t>(t_embed_->meta.shape[0]);
    const int32_t tid = (anchor_token >= 0 && static_cast<size_t>(anchor_token) < vocab_rows) ? anchor_token : 0;
    const auto* emb_table = reinterpret_cast<const __nv_bfloat16*>(t_embed_->ptr);
    std::memcpy(h_anchor_stage_, emb_table + static_cast<size_t>(tid) * C, static_cast<size_t>(C) * sizeof(__nv_bfloat16));
    cudaMemcpyAsync(d_anchor_raw_, h_anchor_stage_, static_cast<size_t>(C) * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, stream_);

    h_meta_stage_->pos = pos_start;
    h_meta_stage_->seq_len = dseq.ctx_start;
    cudaMemcpyAsync(d_step_meta_, h_meta_stage_, sizeof(DecodeStepMeta), cudaMemcpyHostToDevice, stream_);
    h_draft_ids_stage_[0] = anchor_token;
    cudaMemcpyAsync(d_draft_ids_, h_draft_ids_stage_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    const bool w1_is_q8 = (t_mh_markov_w1_->meta.qtype == QuantType::Q8_G32);
    const int w1_vocab = static_cast<int>(t_mh_markov_w1_->meta.shape[0]);

    auto enqueue_transformer_and_ctx = [&](const DecodeStepMeta* meta_ptr) {
        launch_rms_norm_bf16(d_anchor_raw_, nullptr,
                             reinterpret_cast<const __nv_bfloat16*>(t_embed_norm_->ptr),
                             d_blk_resid_, 1, C, cfg_.rms_norm_eps, stream_);
        for (int b = 1; b < B; ++b) {
            cudaMemcpyAsync(d_blk_resid_ + static_cast<size_t>(b) * C, t_mask_embed_->ptr,
                            static_cast<size_t>(C) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        }
        for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
            const DSparkLayerWeights& lw = layers_[i];
            if (i == 0) {
                launch_rms_norm_bf16(d_blk_resid_, nullptr,
                                     reinterpret_cast<const __nv_bfloat16*>(lw.input_layernorm->ptr),
                                     d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);
            } else {
                launch_dspark_add_rmsnorm(d_blk_mlp_out_, d_blk_resid_,
                                          reinterpret_cast<const __nv_bfloat16*>(lw.input_layernorm->ptr),
                                          d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);
            }
            launch_linear(d_blk_h_, lw.q_proj, d_blk_q_, nullptr, B, Q, C);
            launch_linear(d_blk_h_, lw.k_proj, d_blk_k_, nullptr, B, KV, C);
            launch_linear(d_blk_h_, lw.v_proj, d_blk_v_, nullptr, B, KV, C);
            launch_dspark_qk_norm_rope(d_blk_q_, d_blk_k_,
                                       reinterpret_cast<const __nv_bfloat16*>(lw.q_norm->ptr),
                                       reinterpret_cast<const __nv_bfloat16*>(lw.k_norm->ptr),
                                       pos_start, B, H, KVH, mtp_.head_dim,
                                       mtp_.rope_theta, mtp_.rms_norm_eps, stream_, meta_ptr);

            const void* ctx_kv = lw.is_local ? static_cast<const void*>(local_ring)
                                             : static_cast<const void*>(d_global_kv_slab_);
            launch_dspark_block_attn(d_blk_q_, d_blk_k_, d_blk_v_, ctx_kv,
                                     lw.is_local ? nullptr : d_block_table_,
                                     d_part_o_, d_part_ml_, d_blk_attn_,
                                     dseq.ctx_start, pos_start, B,
                                     lw.is_local ? 1 : 0, lw.local_idx, mtp_.sliding_window_size,
                                     H, KVH, stream_, meta_ptr);

            launch_linear(d_blk_attn_, lw.o_proj, d_blk_o_, nullptr, B, C, Q);
            launch_dspark_add_rmsnorm(d_blk_o_, d_blk_resid_,
                                      reinterpret_cast<const __nv_bfloat16*>(lw.post_attention_layernorm->ptr),
                                      d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);

            launch_linear(d_blk_h_, lw.gate_proj, d_blk_gate_, nullptr, B, IM, C);
            launch_linear(d_blk_h_, lw.up_proj, d_blk_up_, nullptr, B, IM, C);
            launch_dspark_silu_mul(d_blk_gate_, d_blk_up_, d_blk_mlp_mid_, static_cast<int64_t>(B) * IM, stream_);
            launch_linear(d_blk_mlp_mid_, lw.down_proj, d_blk_mlp_out_, nullptr, B, C, IM);
        }

        launch_dspark_add_rmsnorm(d_blk_mlp_out_, d_blk_resid_,
                                  reinterpret_cast<const __nv_bfloat16*>(t_norm_->ptr),
                                  d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);

        const __nv_bfloat16* spec_hidden = d_blk_h_ + C;  // skip anchor row 0
        launch_linear(spec_hidden, t_unembed_, nullptr, d_base_logits_, NS, V, C);
        launch_dspark_build_markov_ctx_inputs(spec_hidden, d_f_rnn_, d_markov_ctx_in_, NS, C, stream_);
        launch_gemm_bf16_prefill(d_markov_ctx_in_, d_rnn_w_ctx_, nullptr, d_markov_ctx_, NS, 3 * R, 2 * C, stream_);
        launch_dspark_add_bias_bf16_to_fp32(d_markov_ctx_,
                                            reinterpret_cast<const __nv_bfloat16*>(t_mh_rnn_proj_b_->ptr),
                                            NS, 3 * R, stream_);
        cudaMemsetAsync(d_markov_in_, 0, static_cast<size_t>(R) * sizeof(__nv_bfloat16), stream_);
    };

    out_draft_tokens.resize(static_cast<size_t>(NS));
    if (out_draft_probs) {
        out_draft_probs->clear();
        if (sp.temperature > 0.0f) out_draft_probs->resize(static_cast<size_t>(NS));
    }

    // Fast path: Greedy DSpark Block-8 runs ENTIRE 3-layer transformer + ALL NS Markov steps
    // inside ONE WDDM CUDA Graph with ZERO intermediate CPU syncs!
    if (sp.temperature <= 0.0f) {
        auto enqueue_greedy_all = [&](const DecodeStepMeta* meta_ptr) {
            enqueue_transformer_and_ctx(meta_ptr);
            for (int s = 0; s < NS; ++s) {
                launch_dspark_markov_w1_lookup(
                    w1_is_q8 ? reinterpret_cast<const int8_t*>(t_mh_markov_w1_->sub_ptr(0)) : nullptr,
                    w1_is_q8 ? reinterpret_cast<const __half*>(t_mh_markov_w1_->sub_ptr(1)) : nullptr,
                    w1_is_q8 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(t_mh_markov_w1_->ptr),
                    0, w1_vocab, R, d_markov_in_ + R, stream_, d_draft_ids_ + s);
                launch_gemm_bf16_prefill(d_markov_in_, d_rnn_w_state_, nullptr, d_markov_raw_, 1, 3 * R, 2 * R, stream_);
                launch_dspark_markov_gate(d_markov_raw_, d_markov_ctx_ + static_cast<size_t>(s) * (3 * R),
                                          d_markov_in_, d_markov_latent_, R, stream_);
                launch_dspark_markov_q8_top1(d_markov_latent_, d_fold_q8_codes_, d_fold_q8_sc_,
                                             d_base_logits_ + static_cast<size_t>(s) * V, d_fold_bias_,
                                             d_step_bias_, reinterpret_cast<int32_t*>(d_step_logits_),
                                             d_draft_ids_ + s + 1, V, R, cfg_.final_logit_softcapping, stream_);
            }
        };

        if (use_cuda_graph_ && res_slot >= 0 && static_cast<size_t>(res_slot) < draft_graphs_.size() &&
            NS >= 1 && NS <= 7) {
            DecodeCudaGraph& dgraph = *draft_graphs_[static_cast<size_t>(res_slot)][static_cast<size_t>(NS)];
            if (!dgraph.is_captured() || dgraph.captured_slot_id() != res_slot) {
                if (!check_cuda(cudaStreamSynchronize(stream_), "draft pre-capture sync", err)) return false;
                if (!dgraph.begin_capture(stream_, err)) return false;
                enqueue_greedy_all(d_step_meta_);
                if (!dgraph.end_capture(stream_, res_slot, err)) return false;
            }
            if (!dgraph.launch(stream_, err)) return false;
        } else {
            enqueue_greedy_all(d_step_meta_);
        }

        cudaMemcpyAsync(h_draft_ids_stage_ + 1, d_draft_ids_ + 1,
                        static_cast<size_t>(NS) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark greedy draft sync", err)) return false;
        for (int s = 0; s < NS; ++s) out_draft_tokens[s] = h_draft_ids_stage_[s + 1];
        return true;
    }

    // Sampled path (temperature > 0): runs transformer + host top-p Markov loop
    enqueue_transformer_and_ctx(nullptr);
    std::vector<float> step_logits_host(static_cast<size_t>(V));
    int32_t prev = anchor_token;
    for (int s = 0; s < NS; ++s) {
        launch_dspark_markov_w1_lookup(
            w1_is_q8 ? reinterpret_cast<const int8_t*>(t_mh_markov_w1_->sub_ptr(0)) : nullptr,
            w1_is_q8 ? reinterpret_cast<const __half*>(t_mh_markov_w1_->sub_ptr(1)) : nullptr,
            w1_is_q8 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(t_mh_markov_w1_->ptr),
            prev, w1_vocab, R, d_markov_in_ + R, stream_);

        launch_gemm_bf16_prefill(d_markov_in_, d_rnn_w_state_, nullptr, d_markov_raw_, 1, 3 * R, 2 * R, stream_);
        launch_dspark_markov_gate(d_markov_raw_, d_markov_ctx_ + static_cast<size_t>(s) * (3 * R),
                                  d_markov_in_, d_markov_latent_, R, stream_);

        launch_gemv_q8_g32(d_markov_latent_, d_fold_q8_codes_, d_fold_q8_sc_,
                           nullptr, d_step_bias_, V, R, stream_);
        launch_dspark_add_softcap_fp32(d_base_logits_ + static_cast<size_t>(s) * V,
                                       d_step_bias_, d_fold_bias_, d_step_logits_,
                                       V, cfg_.final_logit_softcapping, stream_);

        cudaMemcpyAsync(step_logits_host.data(), d_step_logits_,
                        static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark markov sample sync", err)) return false;

        std::vector<float> probs;
        ModelRunner::compute_sampling_probs(step_logits_host.data(), V, sp, probs);

        std::mt19937_64 rng(sp.seed ^ 0xD5A2C001ULL ^ (static_cast<uint64_t>(pos_start + s) * 0x517cc1b727220a95ULL));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const double u = u01(rng);
        double acc = 0.0;
        int32_t chosen = 0;
        int32_t last_nonzero = 0;
        bool picked = false;
        for (int i = 0; i < V; ++i) {
            if (probs[i] <= 0.0f) continue;
            last_nonzero = i;
            acc += probs[i];
            if (acc >= u) { chosen = i; picked = true; break; }
        }
        if (!picked) chosen = last_nonzero;
        prev = chosen;
        if (out_draft_probs) (*out_draft_probs)[s] = std::move(probs);
        out_draft_tokens[s] = prev;
    }
    return true;
}

bool DSparkDrafter::speculative_step(ModelRunner& runner,
                                     SequenceKvState& seq,
                                     DSparkSeqState& dseq,
                                     int32_t anchor_token,
                                     const SamplingParams& sp,
                                     std::vector<int32_t>& out_emitted_tokens,
                                     DSparkStats* stats,
                                     std::string* err,
                                     int fixed_draft_steps) {
    const int pos0 = seq.num_tokens;
    const int max_ns = mtp_.block_size - 1;
    const int ns = (fixed_draft_steps > 0)
                       ? std::min(fixed_draft_steps, max_ns)
                       : std::clamp(dseq.adaptive_draft_steps, 3, max_ns);

    std::vector<int32_t> draft_toks;
    std::vector<std::vector<float>> draft_probs;
    if (!draft_block(dseq, anchor_token, pos0, sp, draft_toks,
                     (sp.temperature > 0.0f) ? &draft_probs : nullptr, err, ns)) {
        return false;
    }

    int32_t verify_tokens[8];
    verify_tokens[0] = anchor_token;
    for (int i = 0; i < ns; ++i) verify_tokens[i + 1] = draft_toks[i];

    int accepted_kv = 0;
    if (!runner.verify_block(seq, verify_tokens, ns + 1, sp,
                             (sp.temperature > 0.0f) ? &draft_probs : nullptr,
                             &accepted_kv, &out_emitted_tokens, err)) {
        return false;
    }

    // Ingest the `accepted_kv` committed target taps into DSpark context KV & update f_rnn (async on stream_!)
    if (!ingest_context_taps(dseq, runner.d_tap_buf(), pos0, accepted_kv, true, err, /*sync_after=*/false)) {
        return false;
    }

    const int acc_drafts = std::max(0, accepted_kv - 1);
    dseq.ema_accepted = 0.70f * dseq.ema_accepted + 0.30f * static_cast<float>(acc_drafts);
    // MoE-bandwidth-optimal horizon on RTX 4060 Ti (each extra verify row activates ~5-6 unique experts):
    // stay tight (ns=2..3) during lower-acceptance reasoning/prose, and surge (+2 up to 7) on code streaks!
    if (acc_drafts == ns && ns < max_ns) {
        dseq.adaptive_draft_steps = std::min(max_ns, ns + 2);
    } else if (dseq.ema_accepted < 1.30f) {
        dseq.adaptive_draft_steps = 3;
    } else if (dseq.ema_accepted < 2.60f) {
        dseq.adaptive_draft_steps = 4;
    } else if (dseq.ema_accepted < 4.20f) {
        dseq.adaptive_draft_steps = 5;
    } else {
        dseq.adaptive_draft_steps = max_ns;
    }

    if (stats) {
        stats->total_rounds += 1;
        stats->total_drafted += static_cast<uint64_t>(ns);
        stats->total_accepted_drafts += static_cast<uint64_t>(acc_drafts);
        stats->total_emitted += static_cast<uint64_t>(out_emitted_tokens.size());
    }
    return true;
}

}  // namespace ink4060
