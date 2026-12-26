// SPDX-License-Identifier: Apache-2.0
// Gemma4 DirectRuntime T=1 dense decode path (M1). Synapse SDPA remains the
// prefill path; the GraphBuilder decoder stays available as an A/B fallback.
#pragma once

#include "g2e/direct_mme.hpp"
#include "g2e/runtime.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace g2e {

class Gemma4;

class Gemma4Direct {
public:
    explicit Gemma4Direct(Gemma4& model);
    ~Gemma4Direct();
    Gemma4Direct(const Gemma4Direct&) = delete;
    Gemma4Direct& operator=(const Gemma4Direct&) = delete;

    bool initialize();
    bool ready() const { return ready_; }
    bool failed() const { return failed_; }
    const std::string& failure_reason() const { return failure_reason_; }
    uint64_t fallback_count() const { return fallback_count_; }
    uint64_t plan_build_count() const { return plan_build_count_; }
    uint64_t plan_clear_count() const { return plan_clear_count_; }
    uint64_t lazy_plan_build_count() const { return lazy_plan_build_count_; }
    uint32_t plan_count() const { return uint32_t(plans_.size() + (head_plan_ ? 1u : 0u)); }
    bool author_moe_bank_ready() const { return author_moe_bank_ready_; }
    bool moe_direct_ready() const { return moe_direct_ready_; }
    const DeviceBuffer& last_hidden() const { return xn_; }
    bool step(int32_t token, bool want_logits, std::vector<float>* logits, int32_t* argmax,
              std::vector<std::vector<float>>* layer_trace = nullptr);
    struct StageTrace {
        std::vector<float> x, xn, q, k, v, ctx, o, dense, layer, cos, sin, cos_bf, sin_bf, host_cos_bf, host_sin_bf, scores, probs, q_padded, local_k_debug, local_v_debug, ctx_padded_debug, gate_up, act;
    };
    StageTrace trace_stage0(int32_t token, uint32_t stop);
    StageTrace trace_attention_external(const std::vector<float>& q, const std::vector<float>& k,
                                        const std::vector<float>& v, uint32_t layer = 0);
    void on_slot_resized();
    void warmup(uint32_t capacity);
    std::string summary() const;

private:
    struct Fp8Weight {
        uint64_t q = 0, snat = 0, sint = 0;
        uint32_t n = 0, k = 0, npad = 0;
    };
    struct LayerPlan {
        std::unique_ptr<DirectPlan> plan;
        std::unique_ptr<DirectPlan> post;
        int valid_tag = -1;
        int row_tag = -1;
    };
    struct ExpertWeight {
        uint64_t w13 = 0, s13 = 0, w2 = 0, s2 = 0;
    };

    bool build_plan(uint32_t layer, uint32_t full_rows, LayerPlan& out, uint32_t trace_stop = 0);
    bool build_head_plan(std::unique_ptr<DirectPlan>& out);
    bool init_author_moe_bank();
    bool build_moe_stages(DirectPlan& plan, int& nsob, int& prev, uint32_t& prev_cnt,
                          uint32_t layer, uint32_t H, uint32_t F);
    void disable(const std::string& reason);
    void upload_rope_bf();
    const Fp8Weight& weight(const std::string& name) const;
    uint64_t waddr(const std::string& name) const;
    uint64_t saddr(const std::string& name) const;

    Gemma4& m_;
    std::unique_ptr<DirectRuntime> rt_;
    std::map<std::string, MmeTemplate> mme_;
    std::map<std::string, uint64_t> isa_;
    std::map<std::string, Fp8Weight> fp8_;
    std::map<uint32_t, ExpertWeight> expert_weights_;
    bool author_moe_bank_ready_ = false;
    bool moe_direct_ready_ = false;
    DeviceBuffer scales_;
    std::map<std::pair<uint32_t, uint32_t>, LayerPlan> plans_;
    std::unique_ptr<DirectPlan> head_plan_;
    bool ready_ = false, failed_ = false, built_head_ = false;
    std::string failure_reason_, lmhead_desc_;
    uint64_t fallback_count_ = 0;
    uint64_t plan_build_count_ = 0, plan_clear_count_ = 0, lazy_plan_build_count_ = 0;

    DeviceBuffer x_, xn_, xq_, xs_, zero_, scalar_one_, ff_, norm_resid_;
    DeviceBuffer raw_, bf_, q_, k_new_direct_, v_new_direct_, act_, actq_, acts_;
    DeviceBuffer local_k_, local_v_, scores_, probs_, ctx_, q_padded_, ctx_padded_;
    DeviceBuffer moe_xq_, moe_xs_, router_raw_, router_logits_, route_ids_, route_weights_, moe_y_, moe_ys_, routed_direct_;
    std::vector<DeviceBuffer> router_prep_;
    DeviceBuffer rope_cos_l_bf_, rope_sin_l_bf_, rope_cos_g_bf_, rope_sin_g_bf_;
    DeviceBuffer logits_raw_, logits_bf_, logits_f32_, argmax_vals_, argmax_ids_;
    HostBuffer argmax_host_;
};

}  // namespace g2e
