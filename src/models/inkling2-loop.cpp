#include "models.h"
#include "../llama-memory-hybrid-iswa.h"

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    const size_t n_slot = n_phys + (size_t) (n_passes - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;

    // DSpark target features are indexed by layer visit, not by cache slot
    int visit = 0;

    for (int il = 0; il < start; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            res->t_layer_inp[visit++] = cur;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query, il), &loop);
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }
    GGML_ASSERT(visit == n_layer);
    build_output(cur, blocks);
}

namespace {

static std::vector<uint8_t> inkling2_copy_tensor_bytes(const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr) {
        return {};
    }
    const size_t nb = ggml_nbytes(t);
    std::vector<uint8_t> out(nb);
    std::memcpy(out.data(), t->data, nb);
    return out;
}

class llm_graph_input_inkling2_raw_bytes : public llm_graph_input_i {
public:
    llm_graph_input_inkling2_raw_bytes(ggml_tensor * dst, const void * src, size_t nbytes) :
        dst(dst), src(src), nbytes(nbytes) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        if (dst && dst->buffer && src && nbytes > 0) {
            ggml_backend_tensor_set(dst, src, 0, nbytes);
        }
    }

    ggml_tensor * dst    = nullptr;
    const void  * src    = nullptr;
    size_t        nbytes = 0;
};

class llm_graph_input_mem_hybrid_iswa_rel_snapshot : public llm_graph_input_mem_hybrid_iswa_rel {
public:
    llm_graph_input_mem_hybrid_iswa_rel_snapshot(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx,
            uint32_t extent,
            uint32_t extent_swa,
            const inkling2_rolling_ubatch_snapshot &     snap) :
        llm_graph_input_mem_hybrid_iswa_rel(cparams, std::move(inp_attn), std::move(inp_rs), mctx, extent, extent_swa),
        snap(snap) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        auto set_if = [](ggml_tensor * t, const ggml_tensor * pre, const std::vector<uint8_t> & buf) {
            if (t && t != pre && t->buffer && !buf.empty()) {
                ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
            }
        };
        if (inp_attn) {
            set_if(inp_attn->self_k_idxs,             snap.dev_base_k_idxs,  snap.base_k_idxs);
            set_if(inp_attn->self_v_idxs,             snap.dev_base_v_idxs,  snap.base_v_idxs);
            set_if(inp_attn->self_attn_mask.raw,      snap.dev_base_kq_mask, snap.base_kq_mask_raw);
            set_if(inp_attn->self_attn_mask.rows,     nullptr,               snap.base_kq_mask_rows);
            set_if(inp_attn->self_k_idxs_swa,         snap.dev_swa_k_idxs,   snap.swa_k_idxs);
            set_if(inp_attn->self_v_idxs_swa,         snap.dev_swa_v_idxs,   snap.swa_v_idxs);
            set_if(inp_attn->self_attn_mask_swa.raw,  snap.dev_swa_kq_mask,  snap.swa_kq_mask_raw);
            set_if(inp_attn->self_attn_mask_swa.rows, nullptr,               snap.swa_kq_mask_rows);
        }
        set_if(self_rel_pos,     snap.dev_rel_pos,     snap.rel_pos);
        set_if(self_rel_pos_swa, snap.dev_rel_pos_swa, snap.rel_pos_swa);
        if (inp_rs) {
            set_if(inp_rs->s_copy,   snap.dev_rs_s_copy,   snap.rs_s_copy);
            set_if(inp_rs->rep_n,    snap.dev_rs_rep_n,    snap.rs_rep_n);
            set_if(inp_rs->rep_cols, snap.dev_rs_rep_cols, snap.rs_rep_cols);
        }
    }

    const inkling2_rolling_ubatch_snapshot & snap;
};

} // namespace

void llama_model_inkling2_loop::capture_rolling_snapshot(
        const llm_graph_params & params,
        inkling2_rolling_ubatch_snapshot & snap) const {
    const auto * mctx_hyb  = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);
    const auto * mctx_iswa = mctx_hyb->get_attn();
    const auto * mctx_base = mctx_iswa->get_base();
    const auto * mctx_swa  = mctx_iswa->get_swa();
    const auto * mctx_recr = mctx_hyb->get_recr();

    snap = {};
    snap.ubatch         = params.ubatch;
    snap.n_outputs      = params.n_outputs;
    snap.base_n_kv      = mctx_base->get_n_kv();
    snap.base_n_kv_rows = mctx_base->get_n_kv_rows();
    snap.swa_n_kv       = mctx_swa->get_n_kv();
    snap.swa_n_kv_rows  = mctx_swa->get_n_kv_rows();
    snap.recr_st        = mctx_recr->capture_rolling_state();

    llm_graph_result tmp_res(128);
    llm_graph_params hyb_params = params;
    hyb_params.res = &tmp_res;

    struct snapshot_builder : public graph {
        snapshot_builder(const llm_graph_params & p) : graph(p, no_build{}) {}
        using graph::build_inp_mem_hybrid_iswa_rel;
    };
    snapshot_builder g(hyb_params);

    auto * inp = g.build_inp_mem_hybrid_iswa_rel(hparams.n_relative_extent, hparams.n_swa);
    auto * inp_attn = inp->get_attn();
    auto * inp_rs   = inp->get_recr();

    snap.has_rep        = inp_rs->has_rep;
    snap.rs_n_conv      = inp_rs->n_conv;
    snap.rs_n_pend      = inp_rs->n_pend;
    snap.use_1d_rel_pos = inp->self_rel_pos->ne[1] == 1;
    snap.mask_type      = inp_attn->self_attn_mask.raw->type;
    for (int d = 0; d < 4; ++d) {
        snap.base_mask_ne[d] = inp_attn->self_attn_mask.raw->ne[d];
        snap.swa_mask_ne[d]  = inp_attn->self_attn_mask_swa.raw->ne[d];
    }

    ggml_backend_buffer_ptr tmp_buf(
            ggml_backend_alloc_ctx_tensors_from_buft(tmp_res.get_ctx(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(tmp_buf != nullptr);

    inp->set_input(&params.ubatch);
    snap.base_k_idxs       = inkling2_copy_tensor_bytes(inp_attn->self_k_idxs);
    snap.base_v_idxs       = inkling2_copy_tensor_bytes(inp_attn->self_v_idxs);
    snap.base_kq_mask_raw  = inkling2_copy_tensor_bytes(inp_attn->self_attn_mask.raw);
    snap.base_kq_mask_rows = inkling2_copy_tensor_bytes(inp_attn->self_attn_mask.rows);
    snap.swa_k_idxs        = inkling2_copy_tensor_bytes(inp_attn->self_k_idxs_swa);
    snap.swa_v_idxs        = inkling2_copy_tensor_bytes(inp_attn->self_v_idxs_swa);
    snap.swa_kq_mask_raw   = inkling2_copy_tensor_bytes(inp_attn->self_attn_mask_swa.raw);
    snap.swa_kq_mask_rows  = inkling2_copy_tensor_bytes(inp_attn->self_attn_mask_swa.rows);
    snap.rel_pos           = inkling2_copy_tensor_bytes(inp->self_rel_pos);
    snap.rel_pos_swa       = inkling2_copy_tensor_bytes(inp->self_rel_pos_swa);
    snap.rs_s_copy         = inkling2_copy_tensor_bytes(inp_rs->s_copy);
    snap.rs_rep_n          = inkling2_copy_tensor_bytes(inp_rs->rep_n);
    snap.rs_rep_cols       = inkling2_copy_tensor_bytes(inp_rs->rep_cols);
}

ggml_cgraph * llama_model_inkling2_loop::build_rolling_embed(
        const llm_graph_params & params,
        ggml_tensor * dev_cur_out) const {
    struct embed_graph : public graph {
        using graph::gf;
        embed_graph(const llm_graph_params & p, ggml_tensor * dev_cur_out) : graph(p, no_build{}) {
            ggml_tensor * cur = build_inp_embd(model.tok_embd);
            if (ubatch.token) {
                cur = build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
            }
            if (dev_cur_out != nullptr) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, dev_cur_out));
            } else {
                res->t_embd = cur;
                ggml_build_forward_expand(gf, cur);
            }
        }
    };
    embed_graph g(params, dev_cur_out);
    return g.gf;
}

ggml_cgraph * llama_model_inkling2_loop::build_rolling_layer(
        const llm_graph_params & params,
        const inkling2_rolling_layer_io & io,
        const inkling2_rolling_ubatch_snapshot & snap) const {
    struct layer_graph : public graph {
        using graph::gf;
        layer_graph(
                const llm_graph_params & p,
                const inkling2_rolling_layer_io & io,
                const inkling2_rolling_ubatch_snapshot & snap) : graph(p, no_build{}) {
            const auto & m         = static_cast<const llama_model_inkling2_loop &>(model);
            const auto * mctx_hyb  = static_cast<const llama_memory_hybrid_iswa_context *>(p.mctx);
            const auto * mctx_iswa = mctx_hyb->get_attn();
            const auto * mctx_base = mctx_iswa->get_base();
            const auto * mctx_swa  = mctx_iswa->get_swa();
            const auto * mctx_recr = mctx_hyb->get_recr();

            auto make_in = [&](ggml_tensor * dev_t, const float * host_ptr, const char * name) -> ggml_tensor * {
                if (dev_t != nullptr) {
                    return dev_t;
                }
                ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
                ggml_set_input(t);
                ggml_set_name(t, name);
                res->add_input(std::make_unique<llm_graph_input_inkling2_raw_bytes>(
                        t, host_ptr, (size_t) n_embd * n_tokens * sizeof(float)));
                return t;
            };

            ggml_tensor * cur_in = make_in(io.dev_cur_in, io.host_cur_in, "rolling_cur_in");

            if ((size_t) io.visit < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[io.visit] &&
                    cparams.embeddings_layer_inp_dev && layer_inp_dev != nullptr) {
                int64_t col = 0;
                for (int l = 0; l < io.visit; ++l) {
                    if (cparams.embeddings_layer_inp[l]) {
                        col++;
                    }
                }
                auto inp_bi = std::make_unique<llm_graph_input_batch_idxs>();
                inp_bi->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
                ggml_set_input(inp_bi->idxs);
                ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1],
                        layer_inp_dev->nb[1], col * n_embd * ggml_element_size(layer_inp_dev));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, cur_in, n_embd, n_tokens), inp_bi->idxs));
                res->add_input(std::move(inp_bi));
            }

            if (io.dev_block_out != nullptr) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur_in, io.dev_block_out));
            }

            std::vector<ggml_tensor *> blocks;
            const size_t n_blocks = std::max(io.dev_blocks_in.size(), io.host_blocks_in.size());
            blocks.reserve(n_blocks + 1);
            for (size_t i = 0; i < n_blocks; ++i) {
                ggml_tensor * dt = i < io.dev_blocks_in.size()  ? io.dev_blocks_in[i]  : nullptr;
                const float * hp = i < io.host_blocks_in.size() ? io.host_blocks_in[i] : nullptr;
                blocks.push_back(make_in(dt, hp, "rolling_block_in"));
            }

            const bool is_swa = hparams.is_swa(io.il);
            if (!is_swa) {
                ggml_tensor * inp_pos = snap.dev_pos != nullptr ? snap.dev_pos : build_inp_pos();
                tau = ggml_scale_bias(ctx0, ggml_cast(ctx0, inp_pos, GGML_TYPE_F32), 1.0f, 1.0f);
                tau = ggml_log(ctx0, ggml_clamp(ctx0, ggml_scale(ctx0, tau, 1.0f/hparams.n_log_scale_floor), 1.0f, INFINITY));
                tau = ggml_reshape_3d(ctx0, ggml_scale_bias(ctx0, tau, hparams.f_log_scale_alpha, 1.0f), 1, 1, n_tokens);
                ggml_build_forward_expand(gf, tau);
            }

            auto inp_rs_u = std::make_unique<llm_graph_input_rs>(mctx_recr);
            {
                const int64_t n_rs   = snap.recr_st.n_rs;
                const int64_t n_seqs = ubatch.n_seqs;
                if (snap.dev_rs_s_copy != nullptr) {
                    inp_rs_u->s_copy = snap.dev_rs_s_copy;
                } else {
                    inp_rs_u->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
                    ggml_set_input(inp_rs_u->s_copy);
                    ggml_set_name(inp_rs_u->s_copy, "rs_s_copy");
                }
                inp_rs_u->s_copy_main = ggml_view_1d(ctx0, inp_rs_u->s_copy, n_seqs, 0);
                inp_rs_u->s_copy_tail = ggml_view_1d(ctx0, inp_rs_u->s_copy, n_rs - 1, inp_rs_u->s_copy->nb[0]);
                inp_rs_u->head        = snap.recr_st.head;
                inp_rs_u->rs_z        = snap.recr_st.rs_z;
                inp_rs_u->rs_in_place = snap.recr_st.rs_in_place;
                inp_rs_u->s_copy_rows = ggml_view_1d(ctx0, inp_rs_u->s_copy, inp_rs_u->rs_in_place ? 0 : n_rs, 0);

                inp_rs_u->has_rep = snap.has_rep;
                if (inp_rs_u->has_rep) {
                    inp_rs_u->n_conv = snap.rs_n_conv;
                    inp_rs_u->n_pend = snap.rs_n_pend;
                    if (snap.dev_rs_rep_cols != nullptr) {
                        inp_rs_u->rep_cols = snap.dev_rs_rep_cols;
                    } else {
                        inp_rs_u->rep_cols = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp_rs_u->n_conv, n_seqs);
                        ggml_set_input(inp_rs_u->rep_cols);
                        ggml_set_name(inp_rs_u->rep_cols, "rs_rep_cols");
                    }
                    const int64_t n_conv_r = hparams.ssm_d_conv - 1;
                    inp_rs_u->rep_cols_r = n_conv_r == inp_rs_u->n_conv
                        ? inp_rs_u->rep_cols
                        : ggml_view_2d(ctx0, inp_rs_u->rep_cols, n_conv_r, n_seqs, inp_rs_u->rep_cols->nb[1], 0);
                    inp_rs_u->rep_cols_p = nullptr;
                    if (snap.dev_rs_rep_n != nullptr) {
                        inp_rs_u->rep_n = snap.dev_rs_rep_n;
                    } else {
                        inp_rs_u->rep_n = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
                        ggml_set_input(inp_rs_u->rep_n);
                        ggml_set_name(inp_rs_u->rep_n, "rs_rep_n");
                    }
                }
            }

            auto inp_attn_u = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_iswa);
            if (!is_swa) {
                inp_attn_u->self_k_idxs = snap.dev_base_k_idxs != nullptr ? snap.dev_base_k_idxs : mctx_base->build_input_k_idxs(ctx0, ubatch);
                inp_attn_u->self_v_idxs = snap.dev_base_v_idxs != nullptr ? snap.dev_base_v_idxs : mctx_base->build_input_v_idxs(ctx0, ubatch);
                inp_attn_u->self_attn_mask.n_kv = snap.base_n_kv;
                if (snap.dev_base_kq_mask != nullptr) {
                    inp_attn_u->self_attn_mask.raw = snap.dev_base_kq_mask;
                } else {
                    inp_attn_u->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, snap.mask_type,
                            snap.base_mask_ne[0], snap.base_mask_ne[1], snap.base_mask_ne[2], snap.base_mask_ne[3]);
                    ggml_set_input(inp_attn_u->self_attn_mask.raw);
                    ggml_set_name(inp_attn_u->self_attn_mask.raw, "attn_inp_kq_mask");
                }
                inp_attn_u->self_k_rot = mctx_base->get_k_rot();
                inp_attn_u->self_v_rot = mctx_base->get_v_rot();
            } else {
                inp_attn_u->self_k_idxs_swa = snap.dev_swa_k_idxs != nullptr ? snap.dev_swa_k_idxs : mctx_swa->build_input_k_idxs(ctx0, ubatch);
                inp_attn_u->self_v_idxs_swa = snap.dev_swa_v_idxs != nullptr ? snap.dev_swa_v_idxs : mctx_swa->build_input_v_idxs(ctx0, ubatch);
                inp_attn_u->self_attn_mask_swa.n_kv = snap.swa_n_kv;
                if (snap.dev_swa_kq_mask != nullptr) {
                    inp_attn_u->self_attn_mask_swa.raw = snap.dev_swa_kq_mask;
                } else {
                    inp_attn_u->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, snap.mask_type,
                            snap.swa_mask_ne[0], snap.swa_mask_ne[1], snap.swa_mask_ne[2], snap.swa_mask_ne[3]);
                    ggml_set_input(inp_attn_u->self_attn_mask_swa.raw);
                    ggml_set_name(inp_attn_u->self_attn_mask_swa.raw, "attn_inp_kq_mask_swa");
                }
                inp_attn_u->self_k_rot_swa = mctx_swa->get_k_rot();
                inp_attn_u->self_v_rot_swa = mctx_swa->get_v_rot();
            }

            auto inp_u = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel_snapshot>(
                    cparams, std::move(inp_attn_u), std::move(inp_rs_u), mctx_hyb,
                    hparams.n_relative_extent, hparams.n_swa, snap);
            if (!is_swa) {
                if (snap.dev_rel_pos != nullptr) {
                    inp_u->self_rel_pos = snap.dev_rel_pos;
                } else {
                    inp_u->self_rel_pos = snap.use_1d_rel_pos
                        ? ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) snap.base_n_kv + n_tokens)
                        : ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, (int64_t) snap.base_n_kv, n_tokens);
                    ggml_set_input(inp_u->self_rel_pos);
                    ggml_set_name(inp_u->self_rel_pos, "attn_inp_rel_pos");
                }
            } else {
                if (snap.dev_rel_pos_swa != nullptr) {
                    inp_u->self_rel_pos_swa = snap.dev_rel_pos_swa;
                } else {
                    inp_u->self_rel_pos_swa = snap.use_1d_rel_pos
                        ? ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) snap.swa_n_kv + n_tokens)
                        : ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, (int64_t) snap.swa_n_kv, n_tokens);
                    ggml_set_input(inp_u->self_rel_pos_swa);
                    ggml_set_name(inp_u->self_rel_pos_swa, "attn_inp_rel_pos_swa");
                }
            }

            inp  = static_cast<llm_graph_input_mem_hybrid_iswa_rel *>(res->add_input(std::move(inp_u)));
            recr = inp->get_recr();

            ggml_tensor * cur = nullptr;
            if (io.has_loop) {
                std::vector<ggml_tensor *> bank;
                const size_t n_bank = std::max(io.dev_bank_in.size(), io.host_bank_in.size());
                bank.reserve(n_bank);
                for (size_t i = 0; i < n_bank; ++i) {
                    ggml_tensor * dt = i < io.dev_bank_in.size()  ? io.dev_bank_in[i]  : nullptr;
                    const float * hp = i < io.host_bank_in.size() ? io.host_bank_in[i] : nullptr;
                    bank.push_back(make_in(dt, hp, "rolling_bank_in"));
                }
                ggml_tensor * bank_out = make_in(io.dev_bank_out_in, io.host_bank_out_in, "rolling_bank_out_in");
                const auto & loop = m.loop_layers[io.ip - m.core_start];
                cur = build_layer(io.il, io.ip, cur_in, blocks, mix(bank, bank_out, loop.msg_query, io.il), &loop);
            } else {
                cur = build_layer(io.il, io.ip, cur_in, blocks);
            }

            if (io.dev_cur_out != nullptr) {
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, cur, io.dev_cur_out));
            } else {
                res->t_embd = cur;
                ggml_build_forward_expand(gf, cur);
            }
        }
    };
    layer_graph g(params, io, snap);
    return g.gf;
}

ggml_cgraph * llama_model_inkling2_loop::build_rolling_head(
        const llm_graph_params & params,
        const inkling2_rolling_ubatch_snapshot & snap,
        ggml_tensor * dev_cur_in,
        const float * host_cur_in,
        const std::vector<ggml_tensor *> & dev_blocks_in,
        const std::vector<const float *> & host_blocks_in) const {
    GGML_UNUSED(snap);
    struct head_graph : public graph {
        using graph::gf;
        head_graph(
                const llm_graph_params & p,
                ggml_tensor * dev_cur_in,
                const float * host_cur_in,
                const std::vector<ggml_tensor *> & dev_blocks_in,
                const std::vector<const float *> & host_blocks_in) : graph(p, no_build{}) {
            auto make_in = [&](ggml_tensor * dev_t, const float * host_ptr, const char * name) -> ggml_tensor * {
                if (dev_t != nullptr) {
                    return dev_t;
                }
                ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
                ggml_set_input(t);
                ggml_set_name(t, name);
                res->add_input(std::make_unique<llm_graph_input_inkling2_raw_bytes>(
                        t, host_ptr, (size_t) n_embd * n_tokens * sizeof(float)));
                return t;
            };

            inp_out_ids = build_inp_out_ids();
            ggml_tensor * cur = make_in(dev_cur_in, host_cur_in, "rolling_cur_in");
            std::vector<ggml_tensor *> blocks;
            const size_t n_blocks = std::max(dev_blocks_in.size(), host_blocks_in.size());
            blocks.reserve(n_blocks);
            for (size_t i = 0; i < n_blocks; ++i) {
                ggml_tensor * dt = i < dev_blocks_in.size()  ? dev_blocks_in[i]  : nullptr;
                const float * hp = i < host_blocks_in.size() ? host_blocks_in[i] : nullptr;
                blocks.push_back(make_in(dt, hp, "rolling_block_in"));
            }

            build_output(cur, blocks);
            if (res->t_logits != nullptr) {
                ggml_build_forward_expand(gf, res->t_logits);
            }

            if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer] &&
                    cparams.embeddings_layer_inp_dev && layer_inp_dev != nullptr && res->t_layer_inp[n_layer] != nullptr) {
                int64_t col = 0;
                for (int l = 0; l < n_layer; ++l) {
                    if (cparams.embeddings_layer_inp[l]) {
                        col++;
                    }
                }
                auto inp_bi = std::make_unique<llm_graph_input_batch_idxs>();
                inp_bi->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
                ggml_set_input(inp_bi->idxs);
                ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1],
                        layer_inp_dev->nb[1], col * n_embd * ggml_element_size(layer_inp_dev));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, res->t_layer_inp[n_layer], n_embd, n_tokens), inp_bi->idxs));
                res->add_input(std::move(inp_bi));
            }
        }
    };
    head_graph g(params, dev_cur_in, host_cur_in, dev_blocks_in, host_blocks_in);
    return g.gf;
}
