#pragma once

#include "ggml-backend.h"
#include "llama-moe-cache.h"

#include <memory>
#include <vector>

struct llama_model;

// Streams host-resident MoE layers into a 2-slot GPU ring buffer ahead of compute
// during layer-major prefill. When an MoE cache with enough capacity is present,
// it borrows the cache's tail 2*n_expert slots in-place (zero extra VRAM) and
// restores them before decode; otherwise it allocates its own 2-slot ring buffer.
class llama_rolling_prefill {
public:
    llama_rolling_prefill(
            const llama_model & model,
            const std::vector<ggml_backend_t> & backends,
            const std::vector<ggml_backend_buffer_type_t> & bufts,
            llama_moe_cache * moe_cache = nullptr);
    ~llama_rolling_prefill();

    bool is_available() const;
    bool is_layer_streamed(int32_t il) const;
    int32_t get_slot_for_layer(int32_t il) const;

    void set_active_slot(int32_t slot);
    bool is_active() const;

    ggml_backend_t get_primary_backend() const;

    ggml_tensor * get_experts(const ggml_tensor * w) const;
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    void begin(const std::vector<int32_t> * visit_order = nullptr);
    void wait_layer(ggml_backend_t compute_backend, int32_t il);
    void release_layer(ggml_backend_t compute_backend, int32_t il);
    void start_restore(ggml_backend_t compute_backend);
    void end(ggml_backend_t compute_backend);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_rolling_prefill_ptr = std::unique_ptr<llama_rolling_prefill>;
