#include "models.h"
#include "llama-impl.h"
#include "llama-kv-cache-iswa.h"

#include <cstring>

void llama_model_gemma4::load_arch_hparams(llama_model_loader & ml) {
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    uint32_t n_kv_shared_layers = 0;
    ml.get_key(LLM_KV_ATTENTION_SHARED_KV_LAYERS, n_kv_shared_layers, false);

    hparams.n_layer_kv_from_start = hparams.n_layer_all - (int32_t)n_kv_shared_layers;
    hparams.f_attention_scale     = 1.0f; // Gemma4 uses self.scaling = 1.0 (no pre-attn scaling)

    // shared layers read the KV of the last layer with own KV and the same SWA type
    GGML_ASSERT(hparams.n_layer_kv_from_start >= 2);
    for (uint32_t il = hparams.n_layer_kv_from_start; il < hparams.n_layer_all; il++) {
        hparams.kv_source_impl[il] = hparams.n_layer_kv_from_start - (hparams.is_swa(il) ? 2 : 1);
    }

    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,          hparams.rope_freq_base_train_swa, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA,    hparams.n_embd_head_k_swa);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,  hparams.n_embd_head_v_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    // when non_causal is set, the model will use bidirectional attention on SWA layers only, while dense layers will remain causal
    // ref: use_bidirectional_attention == "vision" in HF config
    // note: E2B/E4B are always causal, bypassing this logic
    hparams.non_causal_type = LLAMA_NON_CAUSAL_TYPE_SWA_ONLY;

    switch (hparams.n_layer()) {
        case 30: type = LLM_TYPE_26B_A4B; break;
        case 35: type = LLM_TYPE_E2B; break;
        case 42: type = LLM_TYPE_E4B; break;
        case 48: type = LLM_TYPE_12B; break;
        case 60: type = LLM_TYPE_31B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_gemma4::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const uint32_t n_embd_per_layer = hparams.n_embd_per_layer;
    const int64_t  n_ff_exp         = hparams.n_ff_exp();

    if (n_embd_head_k != n_embd_head_v) {
        throw std::runtime_error("Gemma 4 requires n_embd_head_k == n_embd_head_v");
    }
    if (hparams.n_embd_head_k_swa != hparams.n_embd_head_v_swa) {
        throw std::runtime_error("Gemma 4 requires n_embd_head_k_swa == n_embd_head_v_swa");
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    if (n_embd_per_layer > 0) {
        per_layer_tok_embd   = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),    {n_embd_per_layer * n_layer, n_vocab}, TENSOR_READ_LAZY);
        per_layer_model_proj = create_tensor(tn(LLM_TENSOR_PER_LAYER_MODEL_PROJ, "weight", 0), {n_embd, n_embd_per_layer * n_layer}, 0);
        per_layer_proj_norm  = create_tensor(tn(LLM_TENSOR_PER_LAYER_PROJ_NORM,  "weight", 0), {n_embd_per_layer}, 0);
    }

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

    int rope_freqs_flag = 0;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int64_t n_head      = hparams.n_head(i);
        const int64_t n_embd_head = hparams.n_embd_head_k(i);
        const int64_t n_embd_k    = hparams.n_embd_k_gqa(i);
        const int64_t n_embd_v    = hparams.n_embd_v_gqa(i);
        const int     kv_flags    = hparams.has_kv(i) ? 0 : TENSOR_NOT_REQUIRED;

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        // note: use_alternative_attention (v_proj is optional, if it's not present, use k_proj)
        layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", i),
            {n_embd, n_embd_head * n_head + n_embd_k + n_embd_v}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        if (!layer.wqkv) {
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_embd_head * n_head}, 0);
            layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, n_embd_k}, kv_flags);
            layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, n_embd_v}, TENSOR_NOT_REQUIRED);
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head * n_head, n_embd}, 0);

        layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", i), {n_embd_head}, 0);
        layer.attn_k_norm    = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,    "weight", i), {n_embd_head}, kv_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        layer.out_scale = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE, "weight", i), {1u}, TENSOR_NOT_REQUIRED);

        if (!hparams.is_swa(i)) {
            // full_attention layers use rope_freqs for proportional rope
            layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), {n_embd_head/2}, rope_freqs_flag);
            rope_freqs_flag = TENSOR_DUPLICATED;
        }

        // handle use_double_wide_mlp
        int64_t n_ff_cur = hparams.n_ff(i);

        // for expert layers, we use normal FFN as shared expert (same as python code)
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff_cur}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff_cur}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_cur, n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // MoE router
        layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, TENSOR_NOT_REQUIRED | TENSOR_NO_SCALE);
        bool has_expert = layer.ffn_gate_inp != nullptr;

        // norm
        if (has_expert) {
            layer.ffn_gate_inp_s = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "scale", i), {n_embd}, 0);

            layer.ffn_pre_norm_2  = create_tensor(tn(LLM_TENSOR_FFN_PRE_NORM_2,  "weight", i), {n_embd}, 0);
            layer.ffn_post_norm_1 = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_1, "weight", i), {n_embd}, 0);
            layer.ffn_post_norm_2 = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM_2, "weight", i), {n_embd}, 0);

            // MoE FFN
            layer.ffn_gate_up_exps  = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS,  "weight", i), {n_embd, n_ff_exp * 2, n_expert}, TENSOR_NOT_REQUIRED);

            if (layer.ffn_gate_up_exps == nullptr) {
                layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
                layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            }

            layer.ffn_down_exps     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,     "weight", i), {n_ff_exp, n_embd, n_expert}, 0);

            // per-expert scale will be loaded as down_exps_s at the end of the current switch case
        }

        // per-layer embeddings
        if (n_embd_per_layer > 0) {
            layer.per_layer_inp_gate   = create_tensor(tn(LLM_TENSOR_PER_LAYER_INP_GATE,  "weight", i), {n_embd, n_embd_per_layer}, 0);
            layer.per_layer_proj       = create_tensor(tn(LLM_TENSOR_PER_LAYER_PROJ,      "weight", i), {n_embd_per_layer, n_embd}, 0);
            layer.per_layer_post_norm  = create_tensor(tn(LLM_TENSOR_PER_LAYER_POST_NORM, "weight", i), {n_embd}, 0);
        }
    }
}

llama_model::memory_layers llama_model_gemma4::get_memory_layers(const llama_memory_params &, const llama_cparams &) const {
    memory_layers res;

    res.reuse = [this](int32_t il) -> int32_t {
        return hparams.has_kv(il) ? -1 : (int32_t) hparams.kv_source(il);
    };

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_gemma4::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// get 2D slice view from a 3D tensor, the idx corresponds to the 3rd dim
static ggml_tensor * gemma4_view_2d_slice(ggml_context * ctx0, ggml_tensor * x, int idx) {
    GGML_ASSERT(idx < (int) x->ne[2]);
    return ggml_view_2d(ctx0, x, x->ne[0], x->ne[1], x->nb[1], idx * x->nb[2]);
}

class llm_graph_input_gemma4_prune : public llm_graph_input_i {
    int64_t n_slices;
    int64_t n_slice_tokens;
    int64_t n_slice_outputs;
public:
    ggml_tensor * full_mask      = nullptr;
    ggml_tensor * full_mask_swa  = nullptr;
    ggml_tensor * out_mask       = nullptr;
    ggml_tensor * out_mask_swa   = nullptr;
    ggml_tensor * inp_prune_ids  = nullptr;
    ggml_tensor * inp_prune_keep = nullptr;
    llm_graph_input_gemma4_prune(int64_t n_slices, int64_t n_slice_tokens, int64_t n_slice_outputs)
            : n_slices(n_slices), n_slice_tokens(n_slice_tokens), n_slice_outputs(n_slice_outputs) {}

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    static int64_t max_outputs_per_slice(
        const llama_ubatch & ubatch, int64_t n_slices, int64_t n_slice_tokens
    );
};

llama_model_gemma4::graph::graph(const llm_graph_params & params) :
        llm_graph_context(params),
        n_embd_per_layer(model.hparams.n_embd_per_layer) {
    ggml_tensor * cur;
    ggml_tensor * inpL;

    // do the PLE first to guarantee it is done in the host buffer
    // ref: https://github.com/ggml-org/llama.cpp/pull/30160
    ggml_tensor * inp_per_layer = nullptr;
    if (model.per_layer_tok_embd) {
        inp_per_layer = build_inp_per_layer();
        ggml_build_forward_expand(gf, inp_per_layer);
    }

    // important: do not normalize weights for raw embeddings input (i.e. encoded image emdeddings)
    inpL = build_inp_embd(model.tok_embd, sqrtf(n_embd));
    cb(inpL, "inp_scaled", -1);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    // TODO: is causal == true correct? might need some changes
    auto * inp_attn = build_attn_inp_kv_iswa();

    auto inp_attn_prune = *inp_attn;

    const bool needs_unmasked_nextn =
        cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;

    // KV-shared layers do not write to the KV cache, so prune non-output token rows before the first KV-shared layer
    bool prune_shared = !needs_unmasked_nextn &&
                        hparams.n_layer_kv_from_start > 0 && hparams.n_layer_kv_from_start < n_layer &&
                        !cparams.embeddings;
    for (int il = (int) hparams.n_layer_kv_from_start; prune_shared && il <= n_layer; ++il) {
        prune_shared = !cparams.embeddings_layer_inp[il];
    }

    int64_t n_rows = n_tokens;

    ggml_tensor * inp_prune_ids = nullptr;
    ggml_tensor * inp_prune_keep = nullptr;
    ggml_tensor * inp_out_ids = prune_shared ? nullptr : build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        if (prune_shared && il == (int) hparams.n_layer_kv_from_start) {
            ggml_tensor * full     = inp_attn->self_attn_mask.raw;
            ggml_tensor * full_swa = inp_attn->self_attn_mask_swa.raw;

            const int64_t n_slices = full->ne[3], n_slice_tokens = full->ne[1];
            const int64_t n_slice_outputs = llm_graph_input_gemma4_prune::max_outputs_per_slice(ubatch, n_slices, n_slice_tokens);

            n_rows = n_slices * n_slice_outputs;

            auto prune_input = std::make_unique<llm_graph_input_gemma4_prune>(n_slices, n_slice_tokens, n_slice_outputs);
            prune_input->full_mask = full;
            prune_input->full_mask_swa = full_swa;
            prune_input->out_mask = ggml_new_tensor_4d(ctx0, full->type, full->ne[0], n_slice_outputs, 1, n_slices);
            prune_input->out_mask_swa = ggml_new_tensor_4d(ctx0, full_swa->type, full_swa->ne[0], n_slice_outputs, 1, n_slices);
            prune_input->inp_prune_ids  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rows);
            prune_input->inp_prune_keep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);

            ggml_set_input(prune_input->out_mask);
            ggml_set_input(prune_input->out_mask_swa);
            ggml_set_input(prune_input->inp_prune_ids);
            ggml_set_input(prune_input->inp_prune_keep);

            inp_prune_ids  = prune_input->inp_prune_ids;
            inp_prune_keep = prune_input->inp_prune_keep;

            inpL = ggml_get_rows(ctx0, inpL, inp_prune_ids);
            inp_pos = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inp_pos, 1, n_tokens), inp_prune_ids), n_rows);

            inp_attn_prune.self_attn_mask.raw = prune_input->out_mask;
            inp_attn_prune.self_attn_mask_swa.raw = prune_input->out_mask_swa;
            inp_attn = &inp_attn_prune;

            res->add_input(std::move(prune_input));
        }

        const int64_t n_embd_head = hparams.n_embd_head_k(il);
        GGML_ASSERT(n_embd_head == hparams.n_embd_head_v(il));

        const int64_t n_head    = hparams.n_head(il);
        const int64_t n_head_kv = hparams.n_head_kv(il);

        res->t_layer_inp[il] = inpL;

        // norm
        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // Q projection (shared for both non-KV and KV layers)
        // this is to mirror Gemma4Attention in pytorch code
        ggml_tensor * qkv_fused = nullptr;
        ggml_tensor * Qcur;
        if (model.layers[il].wqkv) {
            qkv_fused = build_lora_mm(model.layers[il].wqkv, cur);
            cb(qkv_fused, "wqkv", il);
            const int64_t q_dim = n_embd_head * n_head;
            Qcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_fused, q_dim, n_rows, qkv_fused->nb[1], 0));
        } else {
            Qcur = build_lora_mm(model.layers[il].wq, cur);
        }
        {
            cb(Qcur, "Qcur", il);

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_rows);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_pos", il);
        }

        // self-attention
        if (hparams.has_kv(il)) {
            ggml_tensor * Kcur;
            ggml_tensor * Vcur;
            if (qkv_fused) {
                const int64_t q_dim = n_embd_head * n_head;
                const int64_t k_dim = n_embd_head * n_head_kv;
                const int64_t v_dim = n_embd_head * n_head_kv;
                const size_t  esize = ggml_element_size(qkv_fused);
                Kcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_fused, k_dim, n_tokens, qkv_fused->nb[1], q_dim * esize));
                Vcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_fused, v_dim, n_tokens, qkv_fused->nb[1], (q_dim + k_dim) * esize));
            } else {
                Kcur = build_lora_mm(model.layers[il].wk, cur);
                Vcur = model.layers[il].wv
                       ? build_lora_mm(model.layers[il].wv, cur)
                       : Kcur; // if v_proj is not present, use Kcur as Vcur
            }
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);

            cb(Kcur, "Kcur_normed", il);
            cb(Vcur, "Vcur_normed", il);

            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Kcur, "Kcur_pos", il);

            cur = build_attn(inp_attn, model.layers[il].wo,
                    nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    hparams.f_attention_scale, il);
        } else {
            // reuse KV cache of earlier layers
            cur = build_attn(inp_attn,
                    model.layers[il].wo, nullptr,
                    Qcur, nullptr, nullptr, nullptr, nullptr, nullptr, hparams.f_attention_scale, il);
        }

        if (il == 0 && inp_per_layer) {
            // fold per_layer_input_scale (1/sqrt(2)) from project_per_layer_inputs() into tok_embd_scale
            const float tok_embd_scale = sqrtf((float) n_embd_per_layer) / sqrtf(2.0f);

            inp_per_layer = ggml_scale     (ctx0, inp_per_layer, tok_embd_scale);
            inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_per_layer, n_layer, inp_per_layer->ne[1]);

            // inp_per_layer shape: [n_embd_per_layer, n_tokens, n_layer]
            inp_per_layer = project_per_layer_inputs(inpL, inp_per_layer);
        }

        // keep all rows when extracting unmasked nextn embeddings (MTP target needs the hidden state for every token)
        if (!prune_shared && il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }
        cur = build_norm(cur,
                model.layers[il].attn_post_norm, nullptr,
                LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * attn_out = ggml_add(ctx0, cur, inpL);
        cb(attn_out, "attn_out", il);

        // feed-forward network
        const bool is_moe_layer = model.layers[il].ffn_gate_inp != nullptr;
        if (is_moe_layer) {
            // MLP (shared exp)
            ggml_tensor * cur_mlp = build_norm(attn_out,
                    model.layers[il].ffn_norm, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_mlp, "ffn_norm_1", il);

            cur_mlp = build_ffn(cur_mlp,
                    model.layers[il].ffn_up,   nullptr,
                    model.layers[il].ffn_gate, nullptr,
                    model.layers[il].ffn_down, nullptr,
                    nullptr,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cur_mlp = build_norm(cur_mlp,
                    model.layers[il].ffn_post_norm_1, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_mlp, "ffn_mlp", il);

            // Expert FFN
            ggml_tensor * cur_moe = build_norm(attn_out,
                    model.layers[il].ffn_pre_norm_2, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_moe, "ffn_norm_2", il);

            // multiply before scaling so rms_norm + mul fuses and scale runs on [n_expert] logits
            ggml_tensor * tmp = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
            tmp = ggml_mul(ctx0, tmp, model.layers[il].ffn_gate_inp_s);
            ggml_tensor * logits = build_lora_mm(model.layers[il].ffn_gate_inp, tmp); // [n_expert, n_rows]
            logits = ggml_scale(ctx0, logits, 1.0f / sqrtf((float) n_embd));
            cb(logits, "ffn_moe_logits", il);

            cur_moe = build_moe_ffn(cur_moe,
                    nullptr, // gate_inp
                    model.layers[il].ffn_up_exps,
                    model.layers[il].ffn_gate_exps,
                    model.layers[il].ffn_down_exps,
                    nullptr, // exp_probs_b (not used for gemma4)
                    n_expert, n_expert_used,
                    LLM_FFN_GELU, true,
                    1.0f,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                    il, logits,
                    model.layers[il].ffn_gate_up_exps);
            cur_moe = build_norm(cur_moe,
                    model.layers[il].ffn_post_norm_2, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur_moe, "ffn_moe", il);

            cur = ggml_add(ctx0, cur_mlp, cur_moe);
            cb(cur, "ffn_moe_combined", il);
        } else {
            cur = build_norm(attn_out,
                    model.layers[il].ffn_norm, nullptr,
                    LLM_NORM_RMS, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   nullptr,
                    model.layers[il].ffn_gate, nullptr,
                    model.layers[il].ffn_down, nullptr,
                    nullptr,
                    LLM_FFN_GELU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        }
        cur = build_norm(cur,
                model.layers[il].ffn_post_norm, nullptr,
                LLM_NORM_RMS, -1);
        cb(cur, "ffn_post_norm", il);

        // residual connection
        cur = ggml_add(ctx0, cur, attn_out);

        // per-layer embedding
        if (inp_per_layer) {
            ggml_tensor * pe_in = cur;
            cb(cur, "pe_in", il);

            cur = build_lora_mm(model.layers[il].per_layer_inp_gate, cur); // [n_embd_per_layer, n_rows]
            cur = ggml_gelu(ctx0, cur);

            ggml_tensor * inp_this_layer = gemma4_view_2d_slice(ctx0, inp_per_layer, il); // [n_embd_per_layer, n_tokens]

            if (prune_shared && !hparams.has_kv(il)) {
                inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_prune_ids);
            } else if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
                inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_out_ids);
            }

            cur = ggml_mul(ctx0, cur, inp_this_layer);
            cur = build_lora_mm(model.layers[il].per_layer_proj, cur); // [n_embd, n_rows]
            cur = build_norm(cur, model.layers[il].per_layer_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "per_layer_embd_out", il);

            // residual connection
            cur = ggml_add(ctx0, pe_in, cur);
        }

        // layer_scalar
        if (model.layers[il].out_scale) {
            cur = ggml_mul(ctx0, cur, model.layers[il].out_scale);
            cb(cur, "out_scaled", il);
        }

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;
    if (prune_shared) {
        cur = ggml_get_rows(ctx0, cur, inp_prune_keep);
    }

    cur = build_norm(cur,
            model.output_norm, nullptr,
            LLM_NORM_RMS, -1);

    // Expose the post-output-norm hidden state (the LM-head input feature) so that
    // MTP draft contexts can read it via llama_get_embeddings_nextn_ith() as the
    // recurrent h input. This matches the reference (transformers/vLLM/SGLang),
    // which feeds the drafter the target's post-final-norm hidden state.
    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

class llm_graph_input_gemma4_ple : public llm_graph_input_i {
public:
    llm_graph_input_gemma4_ple(const llama_model & model) : model(model) {}

    void set_input(const llama_ubatch * ubatch) override {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);

        if (ubatch->token) {
            if (prefetch) {
                llama_prefetch_rows(ple, ubatch->token, ubatch->n_tokens);
            }
            ggml_backend_tensor_set(tokens, ubatch->token, 0, ubatch->n_tokens * ggml_element_size(tokens));
        } else {
            const int32_t padding = 0;
            if (prefetch) {
                // [TAG_GEMMA4_IMG_PADDING]
                llama_prefetch_rows(ple, &padding, 1);
            }
            ggml_backend_tensor_set(token0, &padding, 0, ggml_element_size(token0));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.token ? tokens && tokens->ne[0] == params.ubatch.n_tokens : tokens == nullptr;
    }

    ggml_tensor * tokens = nullptr;
    ggml_tensor * token0 = nullptr;

    const llama_model & model;
};

// equivalent to get_per_layer_inputs() in python code
// output shape: [n_embd_per_layer, n_layer, n_tokens]
ggml_tensor * llama_model_gemma4::graph::build_inp_per_layer() {
    auto inp = std::make_unique<llm_graph_input_gemma4_ple>(model);

    ggml_tensor * inp_per_layer;
    // mixed ubatch: embd rows have token id 0, same padding row as below
    // TODO: use ggml_build_forward_select
    if (ubatch.token) {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp_per_layer = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->tokens);
        cb(inp_per_layer, "inp_per_layer_selected", -1);
    } else {
        // Multimodal embedding path: use padding token (ID=0) embedding
        // TODO: verify if this is the correct behavior in transformers implementation

        // [TAG_GEMMA4_IMG_PADDING]
        inp->token0 = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(inp->token0);
        res->t_inp_tokens = inp->token0;

        inp_per_layer = ggml_get_rows(ctx0, model.per_layer_tok_embd, inp->token0);
        cb(inp_per_layer, "inp_per_layer_multimodal", -1);
    }
    res->add_input(std::move(inp));
    return inp_per_layer;
}

// equivalent to project_per_layer_inputs() in python code
// this calculates the per-layer inputs, so the final tensor shape will have n_layer as the last dim
// inp_batch     shape: [n_embd, n_tokens]
// inp_per_layer shape: [n_embd_per_layer, n_layer, n_tokens] (from build_inp_per_layer)
// output shape: [n_embd_per_layer, n_tokens, n_layer]
ggml_tensor * llama_model_gemma4::graph::project_per_layer_inputs(ggml_tensor * inp_batch, ggml_tensor * inp_per_layer) {
    const float per_layer_projection_scale = 1.0f / sqrtf((float) n_embd);
    const float per_layer_input_scale      = 1.0f / sqrtf(2.0f);

    // note: this matrix multiplication will be performed in the input layer (i.e. on the CPU)
    // fold per_layer_input_scale into proj_norm_w and per_layer_projection_scale into proj_eps
    ggml_tensor * proj_norm_w = ggml_scale(ctx0, model.per_layer_proj_norm, per_layer_input_scale);
    ggml_build_forward_expand(gf, proj_norm_w);

    ggml_tensor * per_layer_proj;
    per_layer_proj = build_lora_mm(model.per_layer_model_proj, inp_batch);
    per_layer_proj = ggml_reshape_3d(ctx0, per_layer_proj, n_embd_per_layer, n_layer, n_tokens);

    const float proj_eps = hparams.f_norm_rms_eps / (per_layer_projection_scale * per_layer_projection_scale);
    per_layer_proj = ggml_rms_norm(ctx0, per_layer_proj, proj_eps);
    per_layer_proj = ggml_mul(ctx0, per_layer_proj, proj_norm_w);
    cb(per_layer_proj, "per_layer_proj", -1);

    inp_per_layer = ggml_add(ctx0, per_layer_proj, inp_per_layer);
    cb(inp_per_layer, "inp_per_layer", -1);

    // permute to shape: [n_embd_per_layer, n_tokens, n_layer]
    // keep contiguous: with a layer split, a strided slice copied to another device also copies the rows of all other layers
    return ggml_cont(ctx0, ggml_permute(ctx0, inp_per_layer, 0, 2, 1, 3));
}

void llm_graph_input_gemma4_prune::set_input(const llama_ubatch * ubatch) {
    std::vector<std::vector<int32_t>> selected(n_slices);

    for (int32_t s = 0; s < n_slices; ++s) {
        for (int32_t t = 0; t < n_slice_tokens; ++t) {
            const int32_t i = s * n_slice_tokens + t;
            if (ubatch->output[i]) {
                selected[s].push_back(i);
            }
        }
    }

    std::vector<int32_t> take, keep;
    for (int32_t s = 0; s < n_slices; ++s) {
        const auto & ids = selected[s];

        for (int32_t j = 0; j < int32_t(ids.size()); ++j) {
            keep.push_back(s * n_slice_outputs + j);
        }

        take.insert(take.end(), ids.begin(), ids.end());
        const int32_t dummy = ids.empty() ? s * n_slice_tokens : ids.back();
        take.insert(take.end(), n_slice_outputs - ids.size(), dummy);
    }

    GGML_ASSERT(take.size() == size_t(inp_prune_ids->ne[0]));
    if (!take.empty()) {
        ggml_backend_tensor_set(inp_prune_ids, take.data(), 0,
                                take.size() * sizeof(int32_t));
    }

    auto copy_mask = [&](const ggml_tensor * full, ggml_tensor * out) {
        if (take.empty() || !out->buffer) {
            return;
        }

        GGML_ASSERT(full->buffer && ggml_backend_buffer_is_host(full->buffer));
        const size_t row_bytes = full->ne[0] * ggml_element_size(full);
        const auto * src = static_cast<const uint8_t *>(full->data);
        std::vector<uint8_t> packed(take.size() * row_bytes);

        for (size_t j = 0; j < take.size(); ++j) {
            memcpy(packed.data() + j * row_bytes,
                        src + take[j] * row_bytes,
                        row_bytes);
        }

        ggml_backend_tensor_set(out, packed.data(), 0, packed.size());
    };

    copy_mask(full_mask, out_mask);
    copy_mask(full_mask_swa, out_mask_swa);

    if (!keep.empty()) {
        ggml_backend_tensor_set(
            inp_prune_keep, keep.data(), 0,
            keep.size() * sizeof(int32_t));
    }
}

bool llm_graph_input_gemma4_prune::can_reuse(const llm_graph_params & params) {
    const auto & ubatch = params.ubatch;

    if (ubatch.n_tokens != n_slices * n_slice_tokens || !ubatch.output) {
        return false;
    }

    return max_outputs_per_slice(ubatch, n_slices, n_slice_tokens) == n_slice_outputs;
}

int64_t llm_graph_input_gemma4_prune::max_outputs_per_slice(const llama_ubatch & ubatch, int64_t n_slices, int64_t n_slice_tokens) {
    int64_t res = 0;

    for (int32_t s = 0; s < n_slices; ++s) {
        int64_t m = 0;
        for (int32_t t = 0; t < n_slice_tokens; ++t) {
            const int32_t i = s * n_slice_tokens + t;
            if (ubatch.output[i]) {
                m++;
            }
        }
        res = std::max(res, m);
    }
    return res;
}

namespace {

static std::vector<uint8_t> gemma4_copy_tensor_bytes(const ggml_tensor * t) {
    if (!t || !t->data) {
        return {};
    }
    const size_t n = ggml_nbytes(t);
    std::vector<uint8_t> out(n);
    std::memcpy(out.data(), t->data, n);
    return out;
}

class llm_graph_input_gemma4_raw_bytes : public llm_graph_input_i {
public:
    llm_graph_input_gemma4_raw_bytes(ggml_tensor * tensor, const void * data, size_t nbytes) :
        tensor(tensor), data(data), nbytes(nbytes) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        if (tensor && tensor->buffer && data && nbytes > 0) {
            ggml_backend_tensor_set(tensor, data, 0, nbytes);
        }
    }

    ggml_tensor * tensor = nullptr;
    const void *  data   = nullptr;
    size_t        nbytes = 0;
};

class llm_graph_input_attn_kv_iswa_snapshot : public llm_graph_input_attn_kv_iswa {
public:
    llm_graph_input_attn_kv_iswa_snapshot(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx,
            const gemma4_rolling_ubatch_snapshot & snap,
            bool pruned_active) :
        llm_graph_input_attn_kv_iswa(hparams, cparams, mctx),
        snap(snap),
        pruned_active(pruned_active) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        auto upload = [](ggml_tensor * t, const ggml_tensor * dev_t, const std::vector<uint8_t> & bytes) {
            if (t && t != dev_t && t->buffer && !bytes.empty()) {
                ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
            }
        };
        upload(self_k_idxs,            snap.dev_base_k_idxs,       snap.base_k_idxs);
        upload(self_v_idxs,            snap.dev_base_v_idxs,       snap.base_v_idxs);
        upload(self_k_idxs_swa,        snap.dev_swa_k_idxs,        snap.swa_k_idxs);
        upload(self_v_idxs_swa,        snap.dev_swa_v_idxs,        snap.swa_v_idxs);
        upload(self_attn_mask.rows,     snap.dev_base_kq_mask_rows, snap.base_kq_mask_rows);
        upload(self_attn_mask_swa.rows, snap.dev_swa_kq_mask_rows,  snap.swa_kq_mask_rows);
        upload(self_attn_mask.raw,
               pruned_active ? snap.dev_prune_mask_base : snap.dev_base_kq_mask_raw,
               pruned_active ? snap.prune_mask_base     : snap.base_kq_mask_raw);
        upload(self_attn_mask_swa.raw,
               pruned_active ? snap.dev_prune_mask_swa  : snap.dev_swa_kq_mask_raw,
               pruned_active ? snap.prune_mask_swa      : snap.swa_kq_mask_raw);
    }

    const gemma4_rolling_ubatch_snapshot & snap;
    bool pruned_active = false;
};

} // namespace

void llama_model_gemma4::capture_rolling_snapshot(
        const llm_graph_params & params,
        gemma4_rolling_ubatch_snapshot & snap) const {
    const auto * mctx_iswa = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);
    const auto * mctx_base = mctx_iswa->get_base();
    const auto * mctx_swa  = mctx_iswa->get_swa();

    snap = {};
    snap.ubatch         = params.ubatch;
    snap.n_outputs      = params.n_outputs;
    snap.base_n_kv      = mctx_base->get_n_kv();
    snap.base_n_kv_rows = mctx_base->get_n_kv_rows();
    snap.swa_n_kv       = mctx_swa->get_n_kv();
    snap.swa_n_kv_rows  = mctx_swa->get_n_kv_rows();

    llm_graph_result tmp_res(128);
    llm_graph_params iswa_params = params;
    iswa_params.res = &tmp_res;

    struct snapshot_builder : public graph {
        snapshot_builder(const llm_graph_params & p) : graph(p, no_build{}) {}
    };
    snapshot_builder g(iswa_params);

    auto * inp_attn = g.build_attn_inp_kv_iswa();

    const int n_layer = hparams.n_layer();
    const bool needs_unmasked_nextn =
        params.cparams.embeddings_nextn && !params.cparams.embeddings_nextn_masked;
    bool prune_shared = !needs_unmasked_nextn &&
                        hparams.n_layer_kv_from_start > 0 && hparams.n_layer_kv_from_start < n_layer &&
                        !params.cparams.embeddings;
    for (int il = (int) hparams.n_layer_kv_from_start; prune_shared && il <= n_layer; ++il) {
        prune_shared = !params.cparams.embeddings_layer_inp[il];
    }
    snap.prune_shared = prune_shared;

    llm_graph_input_gemma4_prune * prune_ptr = nullptr;
    if (prune_shared) {
        ggml_tensor * full     = inp_attn->self_attn_mask.raw;
        ggml_tensor * full_swa = inp_attn->self_attn_mask_swa.raw;

        const int64_t n_slices = full->ne[3];
        const int64_t n_slice_tokens = full->ne[1];
        const int64_t n_slice_outputs = llm_graph_input_gemma4_prune::max_outputs_per_slice(
                params.ubatch, n_slices, n_slice_tokens);

        snap.n_slices        = n_slices;
        snap.n_slice_outputs = n_slice_outputs;
        snap.n_rows_pruned   = n_slices * n_slice_outputs;
        snap.prune_base_ne0  = full->ne[0];
        snap.prune_swa_ne0   = full_swa->ne[0];

        if (snap.n_rows_pruned > 0) {
            auto prune_input = std::make_unique<llm_graph_input_gemma4_prune>(n_slices, n_slice_tokens, n_slice_outputs);
            prune_input->full_mask      = full;
            prune_input->full_mask_swa  = full_swa;
            prune_input->out_mask       = ggml_new_tensor_4d(tmp_res.get_ctx(), full->type,     full->ne[0],     n_slice_outputs, 1, n_slices);
            prune_input->out_mask_swa   = ggml_new_tensor_4d(tmp_res.get_ctx(), full_swa->type, full_swa->ne[0], n_slice_outputs, 1, n_slices);
            prune_input->inp_prune_ids  = ggml_new_tensor_1d(tmp_res.get_ctx(), GGML_TYPE_I32, snap.n_rows_pruned);
            prune_input->inp_prune_keep = ggml_new_tensor_1d(tmp_res.get_ctx(), GGML_TYPE_I32, params.n_outputs);
            prune_ptr = static_cast<llm_graph_input_gemma4_prune *>(tmp_res.add_input(std::move(prune_input)));
        }
    }

    llm_graph_input_pos inp_pos(hparams.n_pos_per_embd(), hparams.rope_section_order);
    inp_pos.pos = ggml_new_tensor_1d(tmp_res.get_ctx(), GGML_TYPE_I32,
            (int64_t) params.ubatch.n_tokens * hparams.n_pos_per_embd());

    ggml_backend_buffer_ptr tmp_buf(
            ggml_backend_alloc_ctx_tensors_from_buft(tmp_res.get_ctx(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(tmp_buf != nullptr);

    inp_pos.set_input(&params.ubatch);
    snap.pos_bytes = gemma4_copy_tensor_bytes(inp_pos.pos);

    inp_attn->set_input(&params.ubatch);
    snap.base_k_idxs       = gemma4_copy_tensor_bytes(inp_attn->self_k_idxs);
    snap.base_v_idxs       = gemma4_copy_tensor_bytes(inp_attn->self_v_idxs);
    snap.base_kq_mask_raw  = gemma4_copy_tensor_bytes(inp_attn->self_attn_mask.raw);
    snap.base_kq_mask_rows = gemma4_copy_tensor_bytes(inp_attn->self_attn_mask.rows);
    snap.swa_k_idxs        = gemma4_copy_tensor_bytes(inp_attn->self_k_idxs_swa);
    snap.swa_v_idxs        = gemma4_copy_tensor_bytes(inp_attn->self_v_idxs_swa);
    snap.swa_kq_mask_raw   = gemma4_copy_tensor_bytes(inp_attn->self_attn_mask_swa.raw);
    snap.swa_kq_mask_rows  = gemma4_copy_tensor_bytes(inp_attn->self_attn_mask_swa.rows);
    if (inp_attn->self_attn_mask.raw) {
        snap.mask_type = inp_attn->self_attn_mask.raw->type;
        for (int d = 0; d < 4; ++d) {
            snap.base_mask_ne[d] = inp_attn->self_attn_mask.raw->ne[d];
        }
    }
    if (inp_attn->self_attn_mask.rows) {
        snap.base_rows_ne[0] = inp_attn->self_attn_mask.rows->ne[0];
        snap.base_rows_ne[1] = inp_attn->self_attn_mask.rows->ne[1];
    }
    if (inp_attn->self_attn_mask_swa.raw) {
        snap.mask_type = inp_attn->self_attn_mask_swa.raw->type;
        for (int d = 0; d < 4; ++d) {
            snap.swa_mask_ne[d] = inp_attn->self_attn_mask_swa.raw->ne[d];
        }
    }
    if (inp_attn->self_attn_mask_swa.rows) {
        snap.swa_rows_ne[0] = inp_attn->self_attn_mask_swa.rows->ne[0];
        snap.swa_rows_ne[1] = inp_attn->self_attn_mask_swa.rows->ne[1];
    }

    if (prune_ptr) {
        prune_ptr->set_input(&params.ubatch);
        snap.prune_ids       = gemma4_copy_tensor_bytes(prune_ptr->inp_prune_ids);
        snap.prune_keep      = gemma4_copy_tensor_bytes(prune_ptr->inp_prune_keep);
        snap.prune_mask_base = gemma4_copy_tensor_bytes(prune_ptr->out_mask);
        snap.prune_mask_swa  = gemma4_copy_tensor_bytes(prune_ptr->out_mask_swa);
    }
}

ggml_cgraph * llama_model_gemma4::build_rolling_embed(
        const llm_graph_params & params,
        ggml_tensor * dev_res_slice,
        ggml_tensor * dev_ple_slice) const {
    struct embed_graph : public graph {
        embed_graph(
                const llm_graph_params & p,
                ggml_tensor * dev_res_slice,
                ggml_tensor * dev_ple_slice) : graph(p, no_build{}) {
            ggml_tensor * inp_per_layer = nullptr;
            if (model.per_layer_tok_embd) {
                inp_per_layer = build_inp_per_layer();
                ggml_build_forward_expand(gf, inp_per_layer);
            }

            ggml_tensor * inpL = build_inp_embd(model.tok_embd, sqrtf(n_embd));
            cb(inpL, "inp_scaled", -1);

            if (model.per_layer_tok_embd) {
                const float tok_embd_scale = sqrtf((float) n_embd_per_layer) / sqrtf(2.0f);
                inp_per_layer = ggml_scale     (ctx0, inp_per_layer, tok_embd_scale);
                inp_per_layer = ggml_reshape_3d(ctx0, inp_per_layer, n_embd_per_layer, n_layer, inp_per_layer->ne[1]);
                inp_per_layer = project_per_layer_inputs(inpL, inp_per_layer);
                GGML_ASSERT(dev_ple_slice != nullptr);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, inp_per_layer, dev_ple_slice));
            }

            if (dev_res_slice != nullptr) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, inpL, dev_res_slice));
            } else {
                ggml_build_forward_expand(gf, inpL);
                res->t_embd = inpL;
            }
        }
    } g(params, dev_res_slice, dev_ple_slice);

    g.res->set_outputs(params);
    return g.res->get_gf();
}

ggml_cgraph * llama_model_gemma4::build_rolling_layer(
        const llm_graph_params & params,
        int il,
        const gemma4_rolling_ubatch_snapshot & snap,
        const float * host_res,
        ggml_tensor * dev_res_slice,
        ggml_tensor * dev_ple_slice) const {
    struct layer_graph : public graph {
        layer_graph(
                const llm_graph_params & p,
                int il,
                const gemma4_rolling_ubatch_snapshot & snap,
                const float * host_res,
                ggml_tensor * dev_res_slice,
                ggml_tensor * dev_ple_slice) : graph(p, no_build{}) {
            const auto * mctx_iswa = static_cast<const llama_kv_cache_iswa_context *>(p.mctx);
            const auto * mctx_base = mctx_iswa->get_base();
            const auto * mctx_swa  = mctx_iswa->get_swa();

            const bool pruned_active = snap.prune_shared && il >= (int) hparams.n_layer_kv_from_start;
            const bool do_prune_now  = snap.prune_shared && il == (int) hparams.n_layer_kv_from_start;
            const int64_t in_rows = (pruned_active && !do_prune_now) ? snap.n_rows_pruned : n_tokens;
            const int64_t n_rows  = pruned_active ? snap.n_rows_pruned : n_tokens;

            ggml_tensor * inpL = nullptr;
            if (dev_res_slice != nullptr) {
                inpL = (in_rows == n_tokens)
                    ? dev_res_slice
                    : ggml_view_2d(ctx0, dev_res_slice, n_embd, in_rows, dev_res_slice->nb[1], 0);
            } else {
                inpL = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, in_rows);
                ggml_set_input(inpL);
                ggml_set_name(inpL, "rolling_res_in");
                res->add_input(std::make_unique<llm_graph_input_gemma4_raw_bytes>(
                        inpL, host_res, (size_t) n_embd * in_rows * sizeof(float)));
            }

            ggml_tensor * inp_pos = snap.dev_pos ? snap.dev_pos : build_inp_pos();
            ggml_tensor * inp_prune_ids = nullptr;
            if (pruned_active) {
                if (snap.dev_prune_ids != nullptr) {
                    inp_prune_ids = snap.dev_prune_ids;
                } else {
                    inp_prune_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rows);
                    ggml_set_input(inp_prune_ids);
                    res->add_input(std::make_unique<llm_graph_input_gemma4_raw_bytes>(
                            inp_prune_ids, snap.prune_ids.data(), snap.prune_ids.size()));
                }

                if (do_prune_now) {
                    inpL = ggml_get_rows(ctx0, inpL, inp_prune_ids);
                }
                inp_pos = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inp_pos, 1, n_tokens), inp_prune_ids), n_rows);
            }

            if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il] &&
                    cparams.embeddings_layer_inp_dev && layer_inp_dev != nullptr) {
                int64_t col = 0;
                for (int l = 0; l < il; ++l) {
                    if (cparams.embeddings_layer_inp[l]) {
                        col++;
                    }
                }
                auto inp_bi = std::make_unique<llm_graph_input_batch_idxs>();
                inp_bi->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_rows);
                ggml_set_input(inp_bi->idxs);
                ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1],
                        layer_inp_dev->nb[1], col * n_embd * ggml_element_size(layer_inp_dev));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, inpL, n_embd, n_rows), inp_bi->idxs));
                res->add_input(std::move(inp_bi));
            }

            auto attn_inp = std::make_unique<llm_graph_input_attn_kv_iswa_snapshot>(
                    hparams, cparams, mctx_iswa, snap, pruned_active);
            const bool is_swa = hparams.is_swa(il);
            const auto mask_type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

            if (!is_swa) {
                if (hparams.has_kv(il)) {
                    attn_inp->self_k_idxs = snap.dev_base_k_idxs ? snap.dev_base_k_idxs : mctx_base->build_input_k_idxs(ctx0, ubatch);
                    attn_inp->self_v_idxs = snap.dev_base_v_idxs ? snap.dev_base_v_idxs : mctx_base->build_input_v_idxs(ctx0, ubatch);
                }
                attn_inp->self_attn_mask.n_kv = snap.base_n_kv;
                if (pruned_active) {
                    if (snap.dev_prune_mask_base != nullptr) {
                        attn_inp->self_attn_mask.raw = snap.dev_prune_mask_base;
                    } else {
                        attn_inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, mask_type, snap.prune_base_ne0, snap.n_slice_outputs, 1, snap.n_slices);
                        ggml_set_input(attn_inp->self_attn_mask.raw);
                        ggml_set_name(attn_inp->self_attn_mask.raw, "attn_inp_kq_mask");
                    }
                    if (!snap.base_kq_mask_rows.empty()) {
                        if (snap.dev_base_kq_mask_rows != nullptr) {
                            attn_inp->self_attn_mask.rows = snap.dev_base_kq_mask_rows;
                        } else {
                            attn_inp->self_attn_mask.rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, snap.base_n_kv_rows, snap.n_slices);
                            ggml_set_input(attn_inp->self_attn_mask.rows);
                            ggml_set_name(attn_inp->self_attn_mask.rows, "attn_inp_kv_rows");
                        }
                    }
                } else if (snap.base_kq_mask_rows.empty()) {
                    if (snap.dev_base_kq_mask_raw != nullptr) {
                        attn_inp->self_attn_mask.raw = snap.dev_base_kq_mask_raw;
                    } else {
                        const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
                        attn_inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, mask_type, snap.base_n_kv, n_tokens / n_stream, 1, n_stream);
                        ggml_set_input(attn_inp->self_attn_mask.raw);
                        ggml_set_name(attn_inp->self_attn_mask.raw, "attn_inp_kq_mask");
                    }
                } else {
                    const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);
                    if (snap.dev_base_kq_mask_rows != nullptr) {
                        attn_inp->self_attn_mask.rows = snap.dev_base_kq_mask_rows;
                    } else {
                        attn_inp->self_attn_mask.rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, snap.base_n_kv_rows, n_slices);
                        ggml_set_input(attn_inp->self_attn_mask.rows);
                        ggml_set_name(attn_inp->self_attn_mask.rows, "attn_inp_kv_rows");
                    }
                    if (snap.dev_base_kq_mask_raw != nullptr) {
                        attn_inp->self_attn_mask.raw = snap.dev_base_kq_mask_raw;
                    } else {
                        attn_inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, mask_type, snap.base_n_kv_rows, n_tokens / n_slices, 1, n_slices);
                        ggml_set_input(attn_inp->self_attn_mask.raw);
                        ggml_set_name(attn_inp->self_attn_mask.raw, "attn_inp_kq_mask");
                    }
                }
                attn_inp->self_k_rot = mctx_base->get_k_rot();
                attn_inp->self_v_rot = mctx_base->get_v_rot();
            } else {
                if (hparams.has_kv(il)) {
                    attn_inp->self_k_idxs_swa = snap.dev_swa_k_idxs ? snap.dev_swa_k_idxs : mctx_swa->build_input_k_idxs(ctx0, ubatch);
                    attn_inp->self_v_idxs_swa = snap.dev_swa_v_idxs ? snap.dev_swa_v_idxs : mctx_swa->build_input_v_idxs(ctx0, ubatch);
                }
                attn_inp->self_attn_mask_swa.n_kv = snap.swa_n_kv;
                if (pruned_active) {
                    if (snap.dev_prune_mask_swa != nullptr) {
                        attn_inp->self_attn_mask_swa.raw = snap.dev_prune_mask_swa;
                    } else {
                        attn_inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, mask_type, snap.prune_swa_ne0, snap.n_slice_outputs, 1, snap.n_slices);
                        ggml_set_input(attn_inp->self_attn_mask_swa.raw);
                        ggml_set_name(attn_inp->self_attn_mask_swa.raw, "attn_inp_kq_mask_swa");
                    }
                    if (!snap.swa_kq_mask_rows.empty()) {
                        if (snap.dev_swa_kq_mask_rows != nullptr) {
                            attn_inp->self_attn_mask_swa.rows = snap.dev_swa_kq_mask_rows;
                        } else {
                            attn_inp->self_attn_mask_swa.rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, snap.swa_n_kv_rows, snap.n_slices);
                            ggml_set_input(attn_inp->self_attn_mask_swa.rows);
                            ggml_set_name(attn_inp->self_attn_mask_swa.rows, "attn_inp_kv_rows_swa");
                        }
                    }
                } else if (snap.swa_kq_mask_rows.empty()) {
                    if (snap.dev_swa_kq_mask_raw != nullptr) {
                        attn_inp->self_attn_mask_swa.raw = snap.dev_swa_kq_mask_raw;
                    } else {
                        const int64_t n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;
                        attn_inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, mask_type, snap.swa_n_kv, n_tokens / n_stream, 1, n_stream);
                        ggml_set_input(attn_inp->self_attn_mask_swa.raw);
                        ggml_set_name(attn_inp->self_attn_mask_swa.raw, "attn_inp_kq_mask_swa");
                    }
                } else {
                    const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);
                    if (snap.dev_swa_kq_mask_rows != nullptr) {
                        attn_inp->self_attn_mask_swa.rows = snap.dev_swa_kq_mask_rows;
                    } else {
                        attn_inp->self_attn_mask_swa.rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, snap.swa_n_kv_rows, n_slices);
                        ggml_set_input(attn_inp->self_attn_mask_swa.rows);
                        ggml_set_name(attn_inp->self_attn_mask_swa.rows, "attn_inp_kv_rows_swa");
                    }
                    if (snap.dev_swa_kq_mask_raw != nullptr) {
                        attn_inp->self_attn_mask_swa.raw = snap.dev_swa_kq_mask_raw;
                    } else {
                        attn_inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, mask_type, snap.swa_n_kv_rows, n_tokens / n_slices, 1, n_slices);
                        ggml_set_input(attn_inp->self_attn_mask_swa.raw);
                        ggml_set_name(attn_inp->self_attn_mask_swa.raw, "attn_inp_kq_mask_swa");
                    }
                }
                attn_inp->self_k_rot_swa = mctx_swa->get_k_rot();
                attn_inp->self_v_rot_swa = mctx_swa->get_v_rot();
            }
            auto * inp_attn = static_cast<llm_graph_input_attn_kv_iswa *>(res->add_input(std::move(attn_inp)));

            const int64_t n_embd_head = hparams.n_embd_head_k(il);
            GGML_ASSERT(n_embd_head == hparams.n_embd_head_v(il));
            const int64_t n_head    = hparams.n_head(il);
            const int64_t n_head_kv = hparams.n_head_kv(il);

            ggml_tensor * cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            ggml_tensor * qkv_fused = nullptr;
            ggml_tensor * Qcur;
            if (model.layers[il].wqkv) {
                qkv_fused = build_lora_mm(model.layers[il].wqkv, cur);
                cb(qkv_fused, "wqkv", il);
                const int64_t q_dim = n_embd_head * n_head;
                Qcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_fused, q_dim, n_rows, qkv_fused->nb[1], 0));
            } else {
                Qcur = build_lora_mm(model.layers[il].wq, cur);
            }
            {
                cb(Qcur, "Qcur", il);
                Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_rows);
                Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
                cb(Qcur, "Qcur_normed", il);
                Qcur = build_rope(Qcur, inp_pos, il);
                cb(Qcur, "Qcur_pos", il);
            }

            if (hparams.has_kv(il)) {
                ggml_tensor * Kcur;
                ggml_tensor * Vcur;
                if (qkv_fused) {
                    const int64_t q_dim = n_embd_head * n_head;
                    const int64_t k_dim = n_embd_head * n_head_kv;
                    const int64_t v_dim = n_embd_head * n_head_kv;
                    const size_t  esize = ggml_element_size(qkv_fused);
                    Kcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_fused, k_dim, n_tokens, qkv_fused->nb[1], q_dim * esize));
                    Vcur = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_fused, v_dim, n_tokens, qkv_fused->nb[1], (q_dim + k_dim) * esize));
                } else {
                    Kcur = build_lora_mm(model.layers[il].wk, cur);
                    Vcur = model.layers[il].wv
                           ? build_lora_mm(model.layers[il].wv, cur)
                           : Kcur;
                }
                cb(Kcur, "Kcur", il);
                cb(Vcur, "Vcur", il);

                Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
                Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

                Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
                Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
                cb(Kcur, "Kcur_normed", il);
                cb(Vcur, "Vcur_normed", il);

                Kcur = build_rope(Kcur, inp_pos, il);
                cb(Kcur, "Kcur_pos", il);

                cur = build_attn(inp_attn, model.layers[il].wo,
                        nullptr, Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                        hparams.f_attention_scale, il);
            } else {
                cur = build_attn(inp_attn,
                        model.layers[il].wo, nullptr,
                        Qcur, nullptr, nullptr, nullptr, nullptr, nullptr, hparams.f_attention_scale, il);
            }

            cur = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_post_norm", il);

            ggml_tensor * attn_out = ggml_add(ctx0, cur, inpL);
            cb(attn_out, "attn_out", il);

            const bool is_moe_layer = model.layers[il].ffn_gate_inp != nullptr;
            if (is_moe_layer) {
                ggml_tensor * cur_mlp = build_norm(attn_out, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
                cb(cur_mlp, "ffn_norm_1", il);

                cur_mlp = build_ffn(cur_mlp,
                        model.layers[il].ffn_up,   nullptr,
                        model.layers[il].ffn_gate, nullptr,
                        model.layers[il].ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_GELU, LLM_FFN_PAR, il);
                cur_mlp = build_norm(cur_mlp, model.layers[il].ffn_post_norm_1, nullptr, LLM_NORM_RMS, il);
                cb(cur_mlp, "ffn_mlp", il);

                ggml_tensor * cur_moe = build_norm(attn_out, model.layers[il].ffn_pre_norm_2, nullptr, LLM_NORM_RMS, il);
                cb(cur_moe, "ffn_norm_2", il);

                ggml_tensor * tmp = ggml_rms_norm(ctx0, attn_out, hparams.f_norm_rms_eps);
                tmp = ggml_mul(ctx0, tmp, model.layers[il].ffn_gate_inp_s);
                ggml_tensor * logits = build_lora_mm(model.layers[il].ffn_gate_inp, tmp);
                logits = ggml_scale(ctx0, logits, 1.0f / sqrtf((float) n_embd));
                cb(logits, "ffn_moe_logits", il);

                cur_moe = build_moe_ffn(cur_moe,
                        nullptr,
                        model.layers[il].ffn_up_exps,
                        model.layers[il].ffn_gate_exps,
                        model.layers[il].ffn_down_exps,
                        nullptr,
                        n_expert, n_expert_used,
                        LLM_FFN_GELU, true,
                        1.0f,
                        LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX,
                        il, logits,
                        model.layers[il].ffn_gate_up_exps);
                cur_moe = build_norm(cur_moe, model.layers[il].ffn_post_norm_2, nullptr, LLM_NORM_RMS, il);
                cb(cur_moe, "ffn_moe", il);

                cur = ggml_add(ctx0, cur_mlp, cur_moe);
                cb(cur, "ffn_moe_combined", il);
            } else {
                cur = build_norm(attn_out, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
                cb(cur, "ffn_norm", il);

                cur = build_ffn(cur,
                        model.layers[il].ffn_up,   nullptr,
                        model.layers[il].ffn_gate, nullptr,
                        model.layers[il].ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_GELU, LLM_FFN_PAR, il);
                cb(cur, "ffn_out", il);
            }

            cur = build_norm(cur, model.layers[il].ffn_post_norm, nullptr, LLM_NORM_RMS, -1);
            cb(cur, "ffn_post_norm", il);

            cur = ggml_add(ctx0, cur, attn_out);

            if (dev_ple_slice != nullptr) {
                ggml_tensor * pe_in = cur;
                cb(cur, "pe_in", il);

                cur = build_lora_mm(model.layers[il].per_layer_inp_gate, cur);
                cur = ggml_gelu(ctx0, cur);

                ggml_tensor * inp_this_layer = gemma4_view_2d_slice(ctx0, dev_ple_slice, il);
                if (pruned_active) {
                    inp_this_layer = ggml_get_rows(ctx0, inp_this_layer, inp_prune_ids);
                }

                cur = ggml_mul(ctx0, cur, inp_this_layer);
                cur = build_lora_mm(model.layers[il].per_layer_proj, cur);
                cur = build_norm(cur, model.layers[il].per_layer_post_norm, nullptr, LLM_NORM_RMS, il);
                cb(cur, "per_layer_embd_out", il);

                cur = ggml_add(ctx0, pe_in, cur);
            }

            if (model.layers[il].out_scale) {
                cur = ggml_mul(ctx0, cur, model.layers[il].out_scale);
                cb(cur, "out_scaled", il);
            }

            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);

            if (dev_res_slice != nullptr) {
                ggml_tensor * dst_res = (n_rows == n_tokens)
                    ? dev_res_slice
                    : ggml_view_2d(ctx0, dev_res_slice, n_embd, n_rows, dev_res_slice->nb[1], 0);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, dst_res));
            } else {
                ggml_build_forward_expand(gf, cur);
                res->t_embd = cur;
            }
        }
    } g(params, il, snap, host_res, dev_res_slice, dev_ple_slice);

    g.res->set_outputs(params);
    return g.res->get_gf();
}

ggml_cgraph * llama_model_gemma4::build_rolling_head(
        const llm_graph_params & params,
        const gemma4_rolling_ubatch_snapshot & snap,
        const float * host_res,
        ggml_tensor * dev_res_slice) const {
    struct head_graph : public graph {
        head_graph(
                const llm_graph_params & p,
                const gemma4_rolling_ubatch_snapshot & snap,
                const float * host_res,
                ggml_tensor * dev_res_slice) : graph(p, no_build{}) {
            const int64_t in_rows = snap.prune_shared ? snap.n_rows_pruned : n_tokens;

            ggml_tensor * cur = nullptr;
            if (dev_res_slice != nullptr) {
                cur = (in_rows == n_tokens)
                    ? dev_res_slice
                    : ggml_view_2d(ctx0, dev_res_slice, n_embd, in_rows, dev_res_slice->nb[1], 0);
            } else {
                cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, in_rows);
                ggml_set_input(cur);
                ggml_set_name(cur, "rolling_res_in");
                res->add_input(std::make_unique<llm_graph_input_gemma4_raw_bytes>(
                        cur, host_res, (size_t) n_embd * in_rows * sizeof(float)));
            }

            if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer] &&
                    cparams.embeddings_layer_inp_dev && layer_inp_dev != nullptr) {
                int64_t col = 0;
                for (int l = 0; l < n_layer; ++l) {
                    if (cparams.embeddings_layer_inp[l]) {
                        col++;
                    }
                }
                auto inp_bi = std::make_unique<llm_graph_input_batch_idxs>();
                inp_bi->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, in_rows);
                ggml_set_input(inp_bi->idxs);
                ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1],
                        layer_inp_dev->nb[1], col * n_embd * ggml_element_size(layer_inp_dev));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, cur, n_embd, in_rows), inp_bi->idxs));
                res->add_input(std::move(inp_bi));
            }

            if (snap.prune_shared) {
                ggml_tensor * inp_prune_keep = snap.dev_prune_keep;
                if (inp_prune_keep == nullptr) {
                    inp_prune_keep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
                    ggml_set_input(inp_prune_keep);
                    res->add_input(std::make_unique<llm_graph_input_gemma4_raw_bytes>(
                            inp_prune_keep, snap.prune_keep.data(), snap.prune_keep.size()));
                }
                cur = ggml_get_rows(ctx0, cur, inp_prune_keep);
            }

            cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

            if (cparams.embeddings_nextn) {
                cb(cur, "h_nextn", -1);
                res->t_h_nextn = cur;
                ggml_build_forward_expand(gf, cur);
            }

            if (n_outputs > 0) {
                if (!snap.prune_shared && n_outputs < n_tokens) {
                    ggml_tensor * inp_out_ids = build_inp_out_ids();
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                }

                cb(cur, "result_norm", -1);
                res->t_embd = cur;

                cur = build_lora_mm(model.output, cur);

                if (hparams.f_final_logit_softcapping) {
                    cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
                    cur = ggml_tanh(ctx0, cur);
                    cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
                }

                cb(cur, "result_output", -1);
                res->t_logits = cur;
            }
        }
    } g(params, snap, host_res, dev_res_slice);

    g.build_logits();
    g.build_sampling();
    g.build_h_nextn_dev();
    g.res->set_outputs(params);
    return g.res->get_gf();
}
