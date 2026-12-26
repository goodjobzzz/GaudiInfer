// SPDX-License-Identifier: Apache-2.0
#include "g2e/gemma4_direct.hpp"

#include "g2e/gemma4.hpp"
#include "g2e/numeric.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace g2e {
namespace {

uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }
uint32_t ceil128(uint64_t x) { return uint32_t((x + 127u) / 128u); }
uint32_t f32_bits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }

DirectTpcTensor tt(uint64_t addr, DType dtype, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t;
    t.addr = addr;
    t.dtype = dtype;
    t.dims = uint32_t(sizes.size());
    std::copy(sizes.begin(), sizes.end(), t.sizes);
    return t;
}

uint32_t add_tpc(DirectPlan& p, uint64_t isa, std::span<const DirectTpcTensor> tensors,
                 std::span<const uint32_t> srfs, std::array<uint32_t, 5> grid,
                 uint32_t split_dim, int wait_sob, uint32_t wait_target, int sig_sob,
                 std::span<const int> srf_tags = {}) {
    const uint32_t active = std::min<uint32_t>(24, grid[split_dim]);
    p.add_tpc_grid(isa, tensors, srfs, grid, split_dim, active, wait_sob, wait_target,
                   sig_sob, 0xa, {}, 0, srf_tags);
    return active;
}

}  // namespace

Gemma4Direct::Gemma4Direct(Gemma4& model) : m_(model), argmax_host_(model.device(), 24u * 8u) {}
Gemma4Direct::~Gemma4Direct() = default;

void Gemma4Direct::disable(const std::string& reason) {
    ready_ = false;
    failed_ = true;
    failure_reason_ = reason;
    ++fallback_count_;
    if (!plans_.empty()) ++plan_clear_count_;
    plans_.clear();
    head_plan_.reset();
    built_head_ = false;
}

void Gemma4Direct::on_slot_resized() {
    if (!plans_.empty()) ++plan_clear_count_;
    plans_.clear();
}

const Gemma4Direct::Fp8Weight& Gemma4Direct::weight(const std::string& name) const {
    auto it = fp8_.find(name);
    if (it == fp8_.end()) throw std::runtime_error("gemma4 direct: missing FP8 weight " + name);
    return it->second;
}
uint64_t Gemma4Direct::waddr(const std::string& name) const {
    return m_.w_.arena().address() + weight(name).q;
}
uint64_t Gemma4Direct::saddr(const std::string& name) const {
    return scales_.address() + weight(name).sint;
}

bool Gemma4Direct::init_author_moe_bank() {
    if (!m_.cfg_.author_experts) return true;
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, F = c.expert_padded_intermediate;
    for (uint32_t l = 0; l < c.layers; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        auto check = [&](const std::string& name, const Shape& shape) {
            m_.w_.check(name + ".q", DType::F8, shape);
            m_.w_.check(name + ".s", DType::F32,
                        {shape[0], ceil128(shape[1]), ceil128(shape[2])});
        };
        check(p + "mlp.experts.w13", {c.experts, H, 2 * F});
        check(p + "mlp.experts.w2", {c.experts, F, H});
        auto& e = expert_weights_[l];
        e.w13 = m_.w_.at(p + "mlp.experts.w13.q").offset;
        e.s13 = m_.w_.at(p + "mlp.experts.w13.s").offset;
        e.w2 = m_.w_.at(p + "mlp.experts.w2.q").offset;
        e.s2 = m_.w_.at(p + "mlp.experts.w2.s").offset;
    }
    author_moe_bank_ready_ = true;
    return true;
}

bool Gemma4Direct::initialize() {
    if (ready_ || failed_) return ready_;
    const char* direct_env = std::getenv("G2E_GEMMA4_DIRECT");
    if (!direct_env || std::string(direct_env) != "1") {
        failure_reason_ = "not_opted_in";
        return false;
    }
    const auto& gc = m_.cfg_;
    const bool dense31 = !gc.is_moe() && gc.hidden == 5376 && gc.intermediate == 21504 &&
        gc.heads == 32 && gc.local_kv_heads == 16 && gc.global_kv_heads == 4 && gc.layers <= 60;
    const bool a4b = gc.is_moe() && gc.author_experts && gc.hidden == 2816 && gc.intermediate == 2112 &&
        gc.heads == 16 && gc.local_kv_heads == 8 && gc.global_kv_heads == 2 && gc.layers <= 30 &&
        gc.experts == 128 && gc.topk == 8 && gc.moe_inter == 704 && gc.expert_padded_intermediate == 768;
    if ((!dense31 && !a4b) || gc.vocab != 262144 || gc.sliding_window != 1024 ||
        gc.local_head_dim != 256 || gc.global_head_dim != 512 || gc.final_logit_softcapping != 30.0f || !gc.layers)
        return false;
    if (m_.bf16_head_active()) {
        failure_reason_ = "bf16_head_not_supported_direct";
        return false;
    }
    const std::array<uint32_t, 11> buckets{256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u,
                                          32768u, 65536u, 131072u, 262144u};
    if (std::find(buckets.begin(), buckets.end(), m_.max_ctx_) == buckets.end()) return false;
    try {
        m_.ensure_token_embedding();
        if (a4b) init_author_moe_bank();
        const char* dd = std::getenv("G2E_GEMMA4_MME_DESC_DIR");
        const std::string desc_dir = dd && *dd ? dd
            : (std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_gemma4");
        const char* td = std::getenv("G2E_TPC_OBJ_DIR");
        const std::string tpc_dir = td && *td ? td : std::string(G2E_TPC_OBJ_DIR);
        std::ifstream manifest_file(desc_dir + "/manifest.json");
        if (!manifest_file) throw std::runtime_error("gemma4 direct: missing descriptor manifest");
        const auto manifest = nlohmann::json::parse(manifest_file);
        if (manifest.value("schema", "") != "g2e-gemma4-mme-descriptors-v1")
            throw std::runtime_error("gemma4 direct: unsupported descriptor manifest");
        rt_ = std::make_unique<DirectRuntime>(m_.dev_);
        rt_->set_options({.spin_wait = true, .mme_diff = true, .pdma_patches = true});
        // Production Qwen4Moe contract: DirectRuntime exists, then a tiny
        // Synapse TPC+MME anchor runs before finish_init / any Direct kernel.
        // ensure_token_embedding() may already have run, so do not rely on it.
        {
            m_.stream_.zero(m_.h_[0], 0, uint64_t(m_.cfg_.hidden) * 2);
            auto& anchor = m_.head_recipe(1, true);
            std::vector<Binding> bindings{{"x_in", &m_.h_[0], 0},
                {"final_norm", &m_.w_.arena(), m_.w_.at("final_norm.weight").offset}};
            const std::string head = m_.lm_head_tied_ ? "token_emb.weight" : "lm_head.weight";
            const bool row_head = m_.w_.has(head + ".w") && m_.w_.has(head + ".s") &&
                m_.w_.at(head + ".w").dtype == DType::F8 && m_.w_.at(head + ".s").dtype == DType::F32;
            if (row_head && !m_.bf16_head_active()) {
                bindings.push_back(m_.w_.bind("lm_head_f8", head + ".w"));
                bindings.push_back(m_.w_.bind("lm_head_s", head + ".s"));
            } else {
                m_.ensure_lm_head();
                bindings.push_back({"lm_head_bf16", m_.lm_head_tied_ ? &m_.token_emb_bf16_ : &m_.lm_head_bf16_, 0});
            }
            bindings.push_back({"argmax_out", &m_.argmax_, 0});
            anchor.enqueue(m_.stream_, bindings);
            m_.stream_.synchronize();
            std::fprintf(stderr, "[gemma4_direct] Synapse TPC+MME anchor complete\n");
        }
        auto load_isa = [&](const char* name) {
            const std::string path = tpc_dir + "/" + name + ".o";
            if (!std::filesystem::exists(path)) throw std::runtime_error("gemma4 direct: missing " + path);
            isa_[name] = rt_->load_tpc_elf(path);
        };
        for (const char* k : {"gemma4_embed_bf16_gaudi2", "gemma4_norm_quant_bf16_gaudi2",
                              "gemma4_norm_rope_bf16_gaudi2", "gemma4_gather_kv_bf16_gaudi2",
                              "gemma4_kv_commit_bf16_gaudi2", "gemma4_attn_softmax_scalar_bf16_gaudi2",
                              "gemma4_q_pad_bf16_gaudi2", "gemma4_ctx_compact_flat_bf16_gaudi2",
                              "gemma4_gelu_mul_bf16_gaudi2", "gemma4_softcap_f32_gaudi2",
                              "gemma4_fp8_rescale_bf16_gaudi2", "gemma4_fp8_rescale_f32_bf16_gaudi2", "gemma4_add_bf16_gaudi2",
                              "q4e_row_quant_f8_gaudi2", "q4e_fp8_rescale_bf16_gaudi2",
                              "q4e_argmax_f32_gaudi2"}) load_isa(k);
        if (a4b) {
            for (const char* k : {"gemma4_add_bf16_gaudi2", "gemma4_block_quant_f8_gaudi2", "gemma4_moe_up_gu2_bf16_gaudi2",
                                  "gemma4_moe_down_bf16_gaudi2", "gemma4_moe_combine_gaudi2",
                                  "gemma4_router_topk_bf16_gaudi2"}) load_isa(k);
        }
        auto load_mme = [&](const std::string& name, uint32_t M, uint32_t K, uint32_t N,
                            const std::string& a, const std::string& b, bool tb,
                            const std::string& c = "bf16") -> const MmeTemplate& {
            const auto& descriptors = manifest.at("descriptors");
            if (!descriptors.contains(name)) throw std::runtime_error("gemma4 direct: manifest missing " + name);
            const auto& e = descriptors.at(name);
            if (e.value("M", 0u) != M || e.value("K", 0u) != K || e.value("N", 0u) != N ||
                e.value("A", "") != a || e.value("B", "") != b || e.value("C", "") != c ||
                e.value("transpose_b", false) != tb)
                throw std::runtime_error("gemma4 direct: descriptor manifest mismatch " + name);
            auto it = mme_.find(name);
            if (it == mme_.end()) {
                std::string path = desc_dir + "/" + name + "/mme_debug";
                if (!std::filesystem::exists(path)) path = desc_dir + "/" + name;
                it = mme_.emplace(name, MmeTemplate::load_dir(path)).first;
            }
            if (!it->second.signal_count || !it->second.engine_mask || it->second.descs.empty())
                throw std::runtime_error("gemma4 direct: descriptor has no MME completion signal " + name);
            return it->second;
        };
        const uint32_t H = m_.cfg_.hidden, F = m_.cfg_.intermediate;
        const uint32_t QL = m_.cfg_.heads * m_.cfg_.local_head_dim, QF = m_.cfg_.heads * m_.cfg_.global_head_dim;
        const uint32_t KL = m_.cfg_.local_kv_heads * m_.cfg_.local_head_dim;
        const uint32_t KF = m_.cfg_.global_kv_heads * m_.cfg_.global_head_dim;
        const std::string dp = a4b ? "gemma_a4b_d_" : "gemma_d_";
        load_mme(dp + "q_f32", 1, H, QL, "f8", "f8", true, "f32");
        load_mme(dp + "qfull_f32", 1, H, QF, "f8", "f8", true, "f32");
        load_mme(dp + "k_f32", 1, H, KL, "f8", "f8", true, "f32");
        load_mme(dp + "v_f32", 1, H, KL, "f8", "f8", true, "f32");
        load_mme(dp + "kfull_f32", 1, H, KF, "f8", "f8", true, "f32");
        load_mme(dp + "vfull_f32", 1, H, KF, "f8", "f8", true, "f32");
        load_mme(dp + "o_f32", 1, QL, H, "f8", "f8", true, "f32");
        load_mme(dp + "ofull_f32", 1, QF, H, "f8", "f8", true, "f32");
        load_mme(dp + "gate_f32", 1, H, F, "f8", "f8", true, "f32");
        load_mme(dp + "up_f32", 1, H, F, "f8", "f8", true, "f32");
        load_mme(dp + "down_f32", 1, F, H, "f8", "f8", true, "f32");
        lmhead_desc_ = dp + "lmhead_f32";
        if (m_.cfg_.vocab != 262144) lmhead_desc_ = dp + "lmhead_" + std::to_string(m_.cfg_.vocab) + "_f32";
        load_mme(lmhead_desc_, 1, H, m_.cfg_.vocab, "f8", "f8", true, "f32");
        if (a4b) load_mme(dp + "router_f8", 1, H, 128, "f8", "f8", true);
        load_mme("gemma_d_lqk_128", 128, 256, 1536, "bf16", "bf16", true);
        load_mme("gemma_d_lpv_128", 128, 1536, 256, "bf16", "bf16", false);
        for (uint32_t s : {256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u,
                           65536u, 131072u, 262144u}) {
            if (s > m_.max_ctx_) continue;
            load_mme("gemma_d_fqk_128_" + std::to_string(s), 128, 512, s, "bf16", "bf16", true);
            load_mme("gemma_d_fpv_128_" + std::to_string(s), 128, s, 512, "bf16", "bf16", false);
        }

        struct Pending { std::string name, pack; uint64_t q_delta, s_delta; uint32_t n, k, npad; };
        std::vector<Pending> pending;
        auto add = [&](const std::string& name, const std::string& pack, uint64_t q_delta = 0,
                       uint64_t s_delta = 0, uint32_t n = 0) {
            if (!m_.w_.has(pack + ".w") || !m_.w_.has(pack + ".s")) throw std::runtime_error("gemma4 direct: row weights absent");
            if (m_.w_.at(pack + ".w").dtype != DType::F8 || m_.w_.at(pack + ".s").dtype != DType::F32)
                throw std::runtime_error("gemma4 direct: expected F8 weights + F32 row scales");
            const auto& e = m_.w_.at(pack + ".w");
            const auto& se = m_.w_.at(pack + ".s");
            if (e.shape.size() != 2 || se.shape.size() != 1 || se.shape[0] != e.shape[0])
                throw std::runtime_error("gemma4 direct: malformed row-scale shape");
            const uint32_t rows = n ? n : uint32_t(e.shape[0]);
            const uint32_t k = uint32_t(e.shape[1]);
            if (!rows || !k) throw std::runtime_error("gemma4 direct: empty weight matrix");
            if (q_delta && (q_delta % k || uint64_t(rows) + q_delta / k > e.shape[0]))
                throw std::runtime_error("gemma4 direct: weight slice outside tensor");
            if (s_delta && (s_delta % 4 || uint64_t(rows) + s_delta / 4 > se.shape[0]))
                throw std::runtime_error("gemma4 direct: scale slice outside tensor");
            Pending p{name, pack, q_delta, s_delta, rows, k, 0};
            p.npad = (p.n + 127u) & ~127u;
            pending.push_back(std::move(p));
        };
        for (uint32_t l = 0; l < m_.cfg_.layers; ++l) {
            const std::string p = "L" + std::to_string(l) + ".";
            const uint32_t d = m_.cfg_.head_dim(l), kv = m_.cfg_.kv_heads(l);
            add(p + "q", p + "attn.q_proj.weight");
            add(p + "k", p + "attn.k_proj.weight");
            if (!m_.cfg_.is_full(l) || !m_.cfg_.attention_k_eq_v) add(p + "v", p + "attn.v_proj.weight");
            add(p + "o", p + "attn.o_proj.weight");
            add(p + "gate", p + "mlp.gate_up_proj.weight", 0, 0, F);
            add(p + "up", p + "mlp.gate_up_proj.weight", uint64_t(F) * H, uint64_t(F) * 4, F);
            add(p + "down", p + "mlp.down_proj.weight");
            if (m_.cfg_.is_moe()) add(p + "router", p + "mlp.router.weight");
            (void)d; (void)kv;
        }
        const std::string head_pack = m_.lm_head_tied_ ? "token_emb.weight" : "lm_head.weight";
        add("lm_head", head_pack);
        uint64_t scale_bytes = 0;
        for (auto& p : pending) {
            auto& f = fp8_[p.name];
            f.q = m_.w_.at(p.pack + ".w").offset + p.q_delta;
            f.snat = m_.w_.at(p.pack + ".s").offset + p.s_delta;
            f.sint = scale_bytes;
            f.n = p.n; f.k = p.k; f.npad = p.npad;
            scale_bytes = align256(scale_bytes + uint64_t(p.npad) * 4);
        }
        scales_ = DeviceBuffer(m_.dev_, scale_bytes);
        {
            HostBuffer host(m_.dev_, scale_bytes);
            std::memset(host.data(), 0, scale_bytes);
            for (const auto& p : pending) {
                const auto& f = fp8_.at(p.name);
                const auto raw = m_.w_.read(p.pack + ".s");
                if (raw.size() < (f.snat - m_.w_.at(p.pack + ".s").offset) + uint64_t(f.n) * 4)
                    throw std::runtime_error("gemma4 direct: truncated row scales");
                std::vector<float> nat(f.npad, 0.0f);
                std::memcpy(nat.data(), raw.data() + p.s_delta, uint64_t(f.n) * 4);
                const auto inter = DirectRuntime::interleave_f32_scales(nat);
                std::memcpy(static_cast<uint8_t*>(host.data()) + f.sint, inter.data(), inter.size() * 4);
            }
            m_.stream_.upload(host, 0, scales_, 0, scale_bytes);
            m_.stream_.synchronize();
        }

        const uint64_t max_linear = std::max<uint64_t>(2 * F, 2 * m_.cfg_.heads * std::max(m_.cfg_.local_head_dim, m_.cfg_.global_head_dim)) + 256;
        x_ = DeviceBuffer(m_.dev_, uint64_t(H) * 2);
        xn_ = DeviceBuffer(m_.dev_, uint64_t(H) * 2);
        xq_ = DeviceBuffer(m_.dev_, std::max<uint64_t>(H, uint64_t(m_.cfg_.heads) * std::max(m_.cfg_.local_head_dim, m_.cfg_.global_head_dim)));
        xs_ = DeviceBuffer(m_.dev_, 4);
        zero_ = DeviceBuffer(m_.dev_, uint64_t(H) * 2);
        scalar_one_ = DeviceBuffer(m_.dev_, 4);
        ff_ = DeviceBuffer(m_.dev_, uint64_t(H) * 2);
        norm_resid_ = DeviceBuffer(m_.dev_, uint64_t(H) * 2);
        rope_cos_l_bf_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.local_head_dim) );
        rope_sin_l_bf_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.local_head_dim) );
        rope_cos_g_bf_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.global_head_dim) );
        rope_sin_g_bf_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.global_head_dim) );
        raw_ = DeviceBuffer(m_.dev_, max_linear * 4);
        bf_ = DeviceBuffer(m_.dev_, max_linear * 2);
        q_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.heads) * std::max(m_.cfg_.local_head_dim, m_.cfg_.global_head_dim) * 2);
        k_new_direct_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.local_kv_heads) * m_.cfg_.local_head_dim * 2);
        v_new_direct_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.local_kv_heads) * m_.cfg_.local_head_dim * 2);
        act_ = DeviceBuffer(m_.dev_, uint64_t(F) * 2);
        actq_ = DeviceBuffer(m_.dev_, F);
        acts_ = DeviceBuffer(m_.dev_, 4);
        const uint32_t local_s = m_.cfg_.sliding_window + 512;
        local_k_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.local_kv_heads) * local_s * m_.cfg_.local_head_dim * 2);
        local_v_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.local_kv_heads) * local_s * m_.cfg_.local_head_dim * 2);
        constexpr uint32_t kMpad = 128;
        uint64_t max_score_elems = 0, max_q_elems = 0;
        for (uint32_t l = 0; l < m_.cfg_.layers; ++l) {
            const uint32_t s = m_.cfg_.is_full(l) ? m_.max_ctx_ : local_s;
            max_score_elems = std::max<uint64_t>(max_score_elems, uint64_t(s) * m_.cfg_.kv_heads(l) * kMpad);
            max_q_elems = std::max<uint64_t>(max_q_elems, uint64_t(m_.cfg_.kv_heads(l)) * kMpad * m_.cfg_.head_dim(l));
        }
        scores_ = DeviceBuffer(m_.dev_, max_score_elems * 2);
        probs_ = DeviceBuffer(m_.dev_, max_score_elems * 2);
        q_padded_ = DeviceBuffer(m_.dev_, max_q_elems * 2);
        ctx_padded_ = DeviceBuffer(m_.dev_, max_q_elems * 2);
        ctx_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.heads) * std::max(m_.cfg_.local_head_dim, m_.cfg_.global_head_dim) * 2);
        if (a4b) {
            moe_xq_ = DeviceBuffer(m_.dev_, H);
            moe_xs_ = DeviceBuffer(m_.dev_, uint64_t(ceil128(H)) * 4);
            router_raw_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.experts) * 2);
            router_logits_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.experts) * 2);
            route_ids_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.topk) * 4);
            route_weights_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.topk) * 4);
            moe_y_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.topk) * m_.cfg_.expert_padded_intermediate * 2);
            moe_ys_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.topk) * H * 2);
            routed_direct_ = DeviceBuffer(m_.dev_, uint64_t(H) * 2);
            router_prep_.resize(m_.cfg_.layers);
            HostBuffer router_prep_host(m_.dev_, uint64_t(m_.cfg_.layers) * H * 2);
            const float root = std::pow(float(H), -0.5f);
            for (uint32_t l = 0; l < m_.cfg_.layers; ++l) {
                const std::string name = "L" + std::to_string(l) + ".mlp.router.scale";
                const auto raw = m_.w_.read(name);
                uint16_t* dst = router_prep_host.as<uint16_t>() + uint64_t(l) * H;
                for (uint32_t i = 0; i < H; ++i) {
                    uint16_t bits;
                    std::memcpy(&bits, raw.data() + uint64_t(i) * 2, 2);
                    dst[i] = to_bf16(from_bf16(bits) * root);
                }
                router_prep_[l] = DeviceBuffer(m_.dev_, uint64_t(H) * 2);
                m_.stream_.upload(router_prep_host, uint64_t(l) * H * 2, router_prep_[l], 0, uint64_t(H) * 2);
            }
            m_.stream_.synchronize();
        }
        logits_raw_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.vocab) * 4);
        logits_bf_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.vocab) * 2);
        logits_f32_ = DeviceBuffer(m_.dev_, uint64_t(m_.cfg_.vocab) * 4);
        argmax_vals_ = DeviceBuffer(m_.dev_, 24u * 4);
        argmax_ids_ = DeviceBuffer(m_.dev_, 24u * 4);
        {
            HostBuffer hz(m_.dev_, uint64_t(H) * 2);
            HostBuffer hs(m_.dev_, 4);
            std::memset(hz.data(), 0, uint64_t(H) * 2);
            const float one = 1.0f;
            std::memcpy(hs.data(), &one, 4);
            m_.stream_.upload(hz, 0, zero_, 0, uint64_t(H) * 2);
            m_.stream_.upload(hs, 0, scalar_one_, 0, 4);
            m_.stream_.synchronize();
        }
        if (a4b && !moe_direct_ready_) {
            disable("m2_moe_runtime_pending");
            return false;
        }
        ready_ = true;
        std::fprintf(stderr, "[gemma4_direct] T=1 skeleton ready: mode=%s H=%u F=%u moe_bank=%d descriptors=%s\n",
                     a4b ? "a4b" : "31b-dense", H, F, author_moe_bank_ready_ ? 1 : 0, desc_dir.c_str());
        return true;
    } catch (const std::exception& e) {
        disable(e.what());
        std::fprintf(stderr, "[gemma4_direct] fallback to Synapse: %s\n", e.what());
        return false;
    }
}

bool Gemma4Direct::build_plan(uint32_t layer, uint32_t full_rows, LayerPlan& out, uint32_t trace_stop) {
    const auto& c = m_.cfg_;
    const bool full = c.is_full(layer);
    const uint32_t D = c.head_dim(layer), KV = c.kv_heads(layer), G = c.heads / KV;
    const uint32_t H = c.hidden, F = c.intermediate;
    const uint32_t S = full ? full_rows : c.sliding_window + 512;
    const std::string p = "L" + std::to_string(layer) + ".";
    const std::string dp = c.is_moe() ? "gemma_a4b_d_" : "gemma_d_";
    auto plan = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;
    int prev = -1;
    uint32_t prev_cnt = 0;
    auto set_prev = [&](int sig, uint32_t cnt) { prev = sig; prev_cnt = cnt; };
    auto finish_plan = [&]() {
        const DirectTpcTensor t[] = {tt(zero_.address(), DType::BF16, {H, 1}),
            tt(zero_.address(), DType::BF16, {H, 1}), tt(norm_resid_.address(), DType::BF16, {H, 1})};
        add_tpc(*plan, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(t, 3), {},
                {H / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, -1);
        plan->prepare();
        if (out.plan) out.post = std::move(plan);
        else out.plan = std::move(plan);
        ++plan_build_count_;
        return true;
    };
    const float eps = c.eps, inv_h = 1.0f / float(H), inv240 = 1.0f / 240.0f;

    // Token embedding gather (scaled by sqrt(backbone_hidden)).
    if (layer == 0) {
        const uint32_t srfs[] = {f32_bits(std::sqrt(float(H)))};
        const DirectTpcTensor t[] = {tt(m_.token_emb_bf16_.address(), DType::BF16, {H, c.vocab}),
            tt(m_.ids_.address(), DType::I32, {1, 1}), tt(x_.address(), DType::BF16, {H, 1})};
        int s = nsob++;
        prev_cnt = add_tpc(*plan, isa_.at("gemma4_embed_bf16_gaudi2"), t, srfs,
                           {(H + 127) / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        prev = s;
        if (trace_stop == 1) return finish_plan();
    }
    // x -> RMSNorm(x) + FP8 activation.
    {
        const uint32_t srfs[] = {f32_bits(eps), f32_bits(inv_h), f32_bits(inv240), 0u};
        const DirectTpcTensor t[] = {
            tt(x_.address(), DType::BF16, {H, 1}), tt(m_.w_.arena().address() + m_.w_.at(p + "input_layernorm.weight").offset, DType::BF16, {H, 1}),
            tt(zero_.address(), DType::BF16, {H, 1}), tt(scalar_one_.address(), DType::F32, {1, 1}),
            tt(xn_.address(), DType::BF16, {H, 1}), tt(xq_.address(), DType::F8, {H, 1}),
            tt(xs_.address(), DType::F32, {1, 1}), tt(norm_resid_.address(), DType::BF16, {H, 1})};
        const int sig = nsob++;
        const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_norm_quant_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, sig);
        set_prev(sig, cnt);
        if (trace_stop == 2) return finish_plan();
    }
    auto linear = [&](const std::string& desc, uint64_t input, uint64_t scale, const std::string& wn,
                      uint64_t raw, uint64_t bf) {
        const auto& tm = mme_.at(desc);
        int s = nsob++;
        plan->add_mme(tm, input, waddr(wn), raw, 0, prev, prev_cnt, s);
        const uint32_t cnt = tm.signal_count;
        s = nsob++;
        const DirectTpcTensor t[] = {tt(raw, DType::F32, {weight(wn).n, 1}),
            tt(scale, DType::F32, {1, 1}), tt(m_.w_.arena().address() + weight(wn).snat, DType::F32, {weight(wn).n, 1}),
            tt(bf, DType::BF16, {weight(wn).n, 1})};
        const uint32_t tc = add_tpc(*plan, isa_.at("gemma4_fp8_rescale_f32_bf16_gaudi2"), t, {},
                                    {(weight(wn).n + 127) / 128, 1, 1, 1, 1}, 0, s - 1, cnt, s);
        set_prev(s, tc);
    };
    linear(full ? dp + "qfull_f32" : dp + "q_f32", xq_.address(), xs_.address(), p + "q",
           raw_.address(), q_.address());
    const uint64_t qdim = uint64_t(c.heads) * D, kdim = uint64_t(KV) * D;
    linear(full ? dp + "kfull_f32" : dp + "k_f32", xq_.address(), xs_.address(), p + "k",
           raw_.address() + qdim * 4, k_new_direct_.address());
    if (!full || !c.attention_k_eq_v) {
        linear(full ? dp + "vfull_f32" : dp + "v_f32", xq_.address(), xs_.address(), p + "v",
               raw_.address() + (qdim + kdim) * 4, v_new_direct_.address());
    } else {
        // Global K=V uses the raw K projection; V still gets its own norm.
        int s = nsob++;
        plan->add_mme(mme_.at(dp + "kfull_f32"), xq_.address(), waddr(p + "k"),
                      raw_.address() + (qdim + kdim) * 4, 0, prev, prev_cnt, s);
        const uint32_t cnt = mme_.at(dp + "kfull_f32").signal_count;
        s = nsob++;
        const DirectTpcTensor t[] = {tt(raw_.address() + (qdim + kdim) * 4, DType::F32, {KV * D, 1}),
            tt(xs_.address(), DType::F32, {1, 1}),
            tt(m_.w_.arena().address() + weight(p + "k").snat, DType::F32, {KV * D, 1}),
            tt(v_new_direct_.address(), DType::BF16, {KV * D, 1})};
        const uint32_t tc = add_tpc(*plan, isa_.at("gemma4_fp8_rescale_f32_bf16_gaudi2"), t, {},
                                    {(KV * D + 127) / 128, 1, 1, 1, 1}, 0, s - 1, cnt, s);
        set_prev(s, tc);
    }
    if (trace_stop == 7) return finish_plan();
    auto norm_rope = [&](uint64_t in, uint64_t out, const std::string& weight_name, uint32_t heads, bool rope, bool learned) {
        int s = nsob++;
        const uint32_t srfs[] = {f32_bits(eps), (rope && trace_stop != 8) ? 1u : 0u, learned ? 1u : 0u, 0u};
        const int tags[] = {-1, -1, -1, -1};
        const uint32_t half = D / 2;
        const DirectTpcTensor t[] = {tt(in, DType::BF16, {D, heads}),
            tt(m_.w_.arena().address() + m_.w_.at(weight_name).offset, DType::BF16, {D, 1}),
            tt(full ? rope_cos_g_bf_.address() : rope_cos_l_bf_.address(), DType::BF16, {half, 1}),
            tt(full ? rope_sin_g_bf_.address() : rope_sin_l_bf_.address(), DType::BF16, {half, 1}),
            tt(out, DType::BF16, {D, heads})};
        if (heads <= 24) {
            const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_norm_rope_bf16_gaudi2"), t, srfs,
                                         {heads, 1, 1, 1, 1}, 0, prev, prev_cnt, s, tags);
            set_prev(s, cnt);
        } else {
            // One head per TPC command. A full-24 barrier after the producer
            // makes the input visible without spending 24 monitors per head.
            int sb = nsob++;
            const DirectTpcTensor zb[] = {tt(zero_.address(), DType::BF16, {H, 1}),
                tt(zero_.address(), DType::BF16, {H, 1}), tt(norm_resid_.address(), DType::BF16, {H, 1})};
            const uint32_t cb = add_tpc(*plan, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(zb, 3), {},
                                        {24, 1, 1, 1, 1}, 0, prev, prev_cnt, sb);
            for (uint32_t h = 0; h < heads; ++h) {
                const uint32_t hs[] = {f32_bits(eps), (rope && trace_stop != 8) ? 1u : 0u, learned ? 1u : 0u, h};
                add_tpc(*plan, isa_.at("gemma4_norm_rope_bf16_gaudi2"), t, hs,
                        {1, 1, 1, 1, 1}, 0, -1, 0, -1, tags);
            }
            int sf = nsob++;
            const uint32_t cf = add_tpc(*plan, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(zb, 3), {},
                                        {24, 1, 1, 1, 1}, 0, -1, 0, sf);
            set_prev(sf, cf);
            (void)cb;
        }
    };
    norm_rope(q_.address(), q_.address(), p + "attn.q_norm.weight", c.heads, true, true);
    norm_rope(k_new_direct_.address(), k_new_direct_.address(), p + "attn.k_norm.weight", KV, true, true);
    norm_rope(v_new_direct_.address(), v_new_direct_.address(), p + "attn.q_norm.weight", KV, false, false);
    if (trace_stop == 3 || trace_stop == 8) return finish_plan();
    {
        constexpr uint32_t kMpad = 128;
        const uint32_t srfs[] = {G, kMpad}; const int tags[] = {-1, -1};
        const DirectTpcTensor t[] = {tt(q_.address(), DType::BF16, {D, c.heads}),
            tt(q_padded_.address(), DType::BF16, {D * kMpad * KV, 1})};
        int s = nsob++;
        const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_q_pad_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s, tags);
        set_prev(s, cnt);
    }
    {
        const int row_tag = 20000 + int(layer);
        const uint32_t row = full ? m_.pos_ : m_.pos_ % c.sliding_window;
        const uint32_t srfs[] = {row};
        const int tags[] = {row_tag};
        const uint32_t stride = c.cache_stride(layer, m_.cap_);
        const DirectTpcTensor t[] = {tt(k_new_direct_.address(), DType::BF16, {D, KV}),
            tt(v_new_direct_.address(), DType::BF16, {D, KV}),
            tt(m_.k_cache_[layer].address(), DType::BF16, {D, stride, KV}),
            tt(m_.v_cache_[layer].address(), DType::BF16, {D, stride, KV})};
        int s = nsob++;
        const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_kv_commit_bf16_gaudi2"), t, srfs,
                                     {KV, 1, 1, 1, 1}, 0, prev, prev_cnt, s, tags);
        set_prev(s, cnt);
        out.valid_tag = 10000 + int(layer);
        out.row_tag = row_tag;
    }
    if (!full) {
        for (uint32_t h = 0; h < KV; ++h) {
            const uint64_t stride = uint64_t(c.sliding_window + 1) * D * 2;
            int sg = nsob++;
            const DirectTpcTensor tg[] = {
                tt(m_.k_cache_[layer].address() + uint64_t(h) * stride, DType::BF16, {D, c.sliding_window + 1}),
                tt(m_.v_cache_[layer].address() + uint64_t(h) * stride, DType::BF16, {D, c.sliding_window + 1}),
                tt(m_.ring_idx_.address(), DType::I32, {S, 1}),
                tt(local_k_.address() + uint64_t(h) * S * D * 2, DType::BF16, {D, S}),
                tt(local_v_.address() + uint64_t(h) * S * D * 2, DType::BF16, {D, S})};
            const uint32_t cg = add_tpc(*plan, isa_.at("gemma4_gather_kv_bf16_gaudi2"), tg, {},
                                        {S, 1, 1, 1, 1}, 0, prev, prev_cnt, sg);
            set_prev(sg, cg);
        }
    }
    // QK^T for every KV head, one concurrent MME stage.
    {
        int s = nsob++;
        uint32_t cnt = 0;
        for (uint32_t h = 0; h < KV; ++h) {
            const uint64_t kbase = full
                ? m_.k_cache_[layer].address() + uint64_t(h) * c.cache_stride(layer, m_.cap_) * D * 2
                : local_k_.address() + uint64_t(h) * S * D * 2;
            plan->add_mme(mme_.at(full ? "gemma_d_fqk_128_" + std::to_string(S) : "gemma_d_lqk_128"),
                          q_padded_.address() + uint64_t(h) * 128 * D * 2, kbase,
                          scores_.address() + uint64_t(h) * 128 * S * 2, 0,
                          h == 0 ? prev : -1, h == 0 ? prev_cnt : 0, s);
            cnt += mme_.at(full ? "gemma_d_fqk_128_" + std::to_string(S) : "gemma_d_lqk_128").signal_count;
        }
        set_prev(s, cnt);
    }
    {
        const DirectTpcTensor t[] = {tt(zero_.address(), DType::BF16, {H, 1}),
            tt(zero_.address(), DType::BF16, {H, 1}), tt(norm_resid_.address(), DType::BF16, {H, 1})};
        add_tpc(*plan, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(t, 3), {},
                {H / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, -1);
    }
    plan->prepare();
    out.plan = std::move(plan);
    ++plan_build_count_;
    plan = std::make_unique<DirectPlan>(*rt_);
    nsob = 0; prev = -1; prev_cnt = 0;
    {
        const uint32_t valid = full ? m_.pos_ + 1 : std::min(m_.pos_ + 1, c.sliding_window);
        const DirectTpcTensor t[] = {tt(scores_.address(), DType::BF16, {S * 128 * KV, 1}),
                                     tt(probs_.address(), DType::BF16, {S * 128 * KV, 1})};
        const DirectTpcTensor zb[] = {tt(zero_.address(), DType::BF16, {c.hidden, 1}),
            tt(zero_.address(), DType::BF16, {c.hidden, 1}), tt(norm_resid_.address(), DType::BF16, {c.hidden, 1})};
        int sb = nsob++;
        const uint32_t cb = add_tpc(*plan, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(zb, 3), {},
                                    {c.hidden / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, sb);
        for (uint32_t h = 0; h < KV; ++h) for (uint32_t r = 0; r < G; ++r) {
            const uint32_t srfs[] = {valid, f32_bits(1.0f), G, 0u, 128u, r, h, S};
            const int tags[] = {out.valid_tag, -1, -1, -1, -1, -1, -1, -1};
            add_tpc(*plan, isa_.at("gemma4_attn_softmax_scalar_bf16_gaudi2"), t, srfs,
                    {1, 1, 1, 1, 1}, 0, -1, 0, -1, tags);
        }
        int sf = nsob++;
        const uint32_t cf = add_tpc(*plan, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(zb, 3), {},
                                    {c.hidden / 128, 1, 1, 1, 1}, 0, -1, 0, sf);
        set_prev(sf, cf);
        (void)cb;
    }
    {
        int s = nsob++;
        uint32_t cnt = 0;
        for (uint32_t h = 0; h < KV; ++h) {
            const uint64_t vbase = full
                ? m_.v_cache_[layer].address() + uint64_t(h) * c.cache_stride(layer, m_.cap_) * D * 2
                : local_v_.address() + uint64_t(h) * S * D * 2;
            plan->add_mme(mme_.at(full ? "gemma_d_fpv_128_" + std::to_string(S) : "gemma_d_lpv_128"),
                          probs_.address() + uint64_t(h) * 128 * S * 2, vbase,
                          ctx_padded_.address() + uint64_t(h) * 128 * D * 2, 0,
                          h == 0 ? prev : -1, h == 0 ? prev_cnt : 0, s);
            cnt += mme_.at(full ? "gemma_d_fpv_128_" + std::to_string(S) : "gemma_d_lpv_128").signal_count;
        }
        set_prev(s, cnt);
    }
    {
        const uint32_t srfs[] = {G, 128u, D, KV}; const int tags[] = {-1, -1, -1, -1};
        const DirectTpcTensor t[] = {tt(ctx_padded_.address(), DType::BF16, {D * 128 * KV, 1}),
                                     tt(ctx_.address(), DType::BF16, {D * c.heads, 1})};
        int s = nsob++;
        const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_ctx_compact_flat_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s, tags);
        set_prev(s, cnt);
        if (trace_stop == 4) return finish_plan();
    }
    // Quantize attention output, O projection, post-attention norm + residual.
    {
        int s = nsob++;
        const uint32_t qdim = c.heads * D;
        const DirectTpcTensor t[] = {tt(ctx_.address(), DType::BF16, {qdim, 1}),
            tt(xq_.address(), DType::F8, {qdim, 1}), tt(xs_.address(), DType::F32, {1, 1})};
        const uint32_t cnt = add_tpc(*plan, isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        set_prev(s, cnt);
    }
    linear(full ? dp + "ofull_f32" : dp + "o_f32", xq_.address(), xs_.address(), p + "o", raw_.address(), bf_.address());
    if (trace_stop == 5) return finish_plan();
    {
        const uint32_t srfs[] = {f32_bits(eps), f32_bits(inv_h), f32_bits(inv240), 1u};
        const DirectTpcTensor t[] = {tt(bf_.address(), DType::BF16, {H, 1}),
            tt(m_.w_.arena().address() + m_.w_.at(p + "post_attention_layernorm.weight").offset, DType::BF16, {H, 1}),
            tt(x_.address(), DType::BF16, {H, 1}), tt(scalar_one_.address(), DType::F32, {1, 1}),
            tt(xn_.address(), DType::BF16, {H, 1}), tt(xq_.address(), DType::F8, {H, 1}),
            tt(xs_.address(), DType::F32, {1, 1}), tt(x_.address(), DType::BF16, {H, 1})};
        int s = nsob++;
        const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_norm_quant_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        set_prev(s, cnt);
    }
    // Shared dense MLP input: RMSNorm(x, pre_feedforward_layernorm).
    {
        const uint32_t srfs[] = {f32_bits(eps), f32_bits(inv_h), f32_bits(inv240), 0u};
        const DirectTpcTensor t[] = {tt(x_.address(), DType::BF16, {H, 1}),
            tt(m_.w_.arena().address() + m_.w_.at(p + "pre_feedforward_layernorm.weight").offset, DType::BF16, {H, 1}),
            tt(zero_.address(), DType::BF16, {H, 1}), tt(scalar_one_.address(), DType::F32, {1, 1}),
            tt(xn_.address(), DType::BF16, {H, 1}), tt(xq_.address(), DType::F8, {H, 1}),
            tt(xs_.address(), DType::F32, {1, 1}), tt(norm_resid_.address(), DType::BF16, {H, 1})};
        int s = nsob++;
        const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_norm_quant_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        set_prev(s, cnt);
    }
    if (trace_stop == 9) return finish_plan();
    // Shared dense GELU MLP (present in both dense and A4B layers).
    linear(dp + "gate_f32", xq_.address(), xs_.address(), p + "gate", raw_.address(), bf_.address());
    linear(dp + "up_f32", xq_.address(), xs_.address(), p + "up", raw_.address() + uint64_t(F) * 4,
           bf_.address() + uint64_t(F) * 2);
    if (trace_stop == 10) return finish_plan();
    {
        int s = nsob++;
        const DirectTpcTensor t[] = {tt(bf_.address(), DType::BF16, {F, 1}),
            tt(bf_.address() + uint64_t(F) * 4, DType::BF16, {F, 1}), tt(act_.address(), DType::BF16, {F, 1})};
        const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_gelu_mul_bf16_gaudi2"), t, {},
                                     {(F + 127) / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        set_prev(s, cnt);
        if (trace_stop == 11) return finish_plan();
    }
    {
        int s = nsob++;
        const DirectTpcTensor t[] = {tt(act_.address(), DType::BF16, {F, 1}),
            tt(actq_.address(), DType::F8, {F, 1}), tt(acts_.address(), DType::F32, {1, 1})};
        const uint32_t cnt = add_tpc(*plan, isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        set_prev(s, cnt);
    }
    linear(dp + "down_f32", actq_.address(), acts_.address(), p + "down", raw_.address(), bf_.address());
    if (trace_stop == 6) return finish_plan();
    if (c.is_moe()) {
        if (!moe_direct_ready_ || !build_moe_stages(*plan, nsob, prev, prev_cnt, layer, H, F))
            throw std::runtime_error("gemma4 direct: M2 author MoE stages are not runtime-ready");
    }
    {
        const DeviceBuffer& ff_input = c.is_moe() ? ff_ : bf_;
        const uint32_t srfs[] = {f32_bits(eps), f32_bits(inv_h), f32_bits(inv240), 1u};
        const DirectTpcTensor t[] = {tt(ff_input.address(), DType::BF16, {H, 1}),
            tt(m_.w_.arena().address() + m_.w_.at(p + "post_feedforward_layernorm.weight").offset, DType::BF16, {H, 1}),
            tt(x_.address(), DType::BF16, {H, 1}),
            tt(m_.w_.arena().address() + m_.w_.at(p + "layer_scalar").offset, DType::F32, {1, 1}),
            tt(xn_.address(), DType::BF16, {H, 1}), tt(xq_.address(), DType::F8, {H, 1}),
            tt(xs_.address(), DType::F32, {1, 1}), tt(x_.address(), DType::BF16, {H, 1})};
        const int s = nsob++;
        const uint32_t cnt = add_tpc(*plan, isa_.at("gemma4_norm_quant_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        set_prev(s, cnt);
    }
    return finish_plan();
}

bool Gemma4Direct::build_moe_stages(DirectPlan& plan, int& nsob, int& prev, uint32_t& prev_cnt,
                                    uint32_t layer, uint32_t H, uint32_t F) {
    const auto& c = m_.cfg_;
    const uint32_t E = c.experts, K = c.topk, KB = ceil128(H), FP = c.expert_padded_intermediate;
    const std::string p = "L" + std::to_string(layer) + ".";
    const std::string dp = "gemma_a4b_d_";
    auto finish = [&](int sig, uint32_t cnt) { prev = sig; prev_cnt = cnt; };
    auto norm_vec = [&](uint64_t input, uint64_t weight, uint64_t output) {
        int s = nsob++;
        const uint32_t srfs[] = {f32_bits(c.eps), f32_bits(1.0f / float(H)), f32_bits(1.0f / 240.0f), 0u};
        const DirectTpcTensor t[] = {tt(input, DType::BF16, {H, 1}),
            tt(weight, DType::BF16, {H, 1}), tt(zero_.address(), DType::BF16, {H, 1}),
            tt(scalar_one_.address(), DType::F32, {1, 1}), tt(output, DType::BF16, {H, 1}),
            tt(xq_.address(), DType::F8, {H, 1}), tt(xs_.address(), DType::F32, {1, 1}),
            tt(norm_resid_.address(), DType::BF16, {H, 1})};
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_norm_quant_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        finish(s, cnt);
    };
    // Router: unscaled RMSNorm(x) * router_scale / sqrt(H), then row-FP8 GEMM.
    norm_vec(x_.address(), router_prep_[layer].address(), xn_.address());
    {
        int s = nsob++;
        plan.add_mme(mme_.at(dp + "router_f8"), xq_.address(), waddr(p + "router"), router_raw_.address(), 0,
                     prev, prev_cnt, s);
        const uint32_t cnt = mme_.at(dp + "router_f8").signal_count;
        int sr = nsob++;
        const DirectTpcTensor t[] = {tt(router_raw_.address(), DType::BF16, {E, 1}),
            tt(xs_.address(), DType::F32, {1, 1}), tt(saddr(p + "router"), DType::F32, {weight(p + "router").npad, 1}),
            tt(router_logits_.address(), DType::BF16, {E, 1})};
        const uint32_t tc = add_tpc(plan, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {},
                                    {(E + 127) / 128, 1, 1, 1, 1}, 0, s, cnt, sr);
        finish(sr, tc);
    }
    {
        int s = nsob++;
        const DirectTpcTensor t[] = {tt(router_logits_.address(), DType::BF16, {E, 1}),
            tt(route_ids_.address(), DType::I32, {K, 1}), tt(route_weights_.address(), DType::F32, {K, 1})};
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_router_topk_bf16_gaudi2"), t, {},
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        finish(s, cnt);
    }
    // Expert input uses the second pre-FF RMSNorm, then per-128 block quant.
    norm_vec(x_.address(), m_.w_.arena().address() + m_.w_.at(p + "pre_feedforward_layernorm_2.weight").offset,
             xn_.address());
    {
        int s = nsob++;
        const DirectTpcTensor t[] = {tt(xn_.address(), DType::BF16, {H, 1}),
            tt(moe_xq_.address(), DType::F8, {H, 1}), tt(moe_xs_.address(), DType::F32, {KB, 1})};
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_block_quant_f8_gaudi2"), t, {},
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        finish(s, cnt);
    }
    const auto& ew = expert_weights_.at(layer);
    {
        int s = nsob++;
        const DirectTpcTensor t[] = {tt(moe_xq_.address(), DType::F8, {H, 1}),
            tt(moe_xs_.address(), DType::F32, {KB, 1}), tt(route_ids_.address(), DType::I32, {K, 1}),
            tt(m_.w_.arena().address() + ew.w13, DType::F8, {2 * FP, H, E}),
            tt(m_.w_.arena().address() + ew.s13, DType::F32, {12, KB, E}),
            tt(moe_y_.address(), DType::BF16, {FP, K, 1})};
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_moe_up_gu2_bf16_gaudi2"), std::span<const DirectTpcTensor>(t, 6), {},
                                     {FP / 256, K, 1, 1, 1}, 1, prev, prev_cnt, s);
        finish(s, cnt);
    }
    {
        int s = nsob++;
        const DirectTpcTensor t[] = {tt(moe_y_.address(), DType::BF16, {FP, K, 1}),
            tt(route_ids_.address(), DType::I32, {K, 1}),
            tt(m_.w_.arena().address() + ew.w2, DType::F8, {H, FP, E}),
            tt(m_.w_.arena().address() + ew.s2, DType::F32, {KB, FP / 128, E}),
            tt(moe_ys_.address(), DType::BF16, {H, K, 1})};
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_moe_down_bf16_gaudi2"), std::span<const DirectTpcTensor>(t, 5), {},
                                     {H / 256, K, 1, 1, 1}, 0, prev, prev_cnt, s);
        finish(s, cnt);
    }
    {
        int s = nsob++;
        const DirectTpcTensor t[] = {tt(moe_ys_.address(), DType::BF16, {H, K, 1}),
            tt(route_weights_.address(), DType::F32, {K, 1}), tt(route_ids_.address(), DType::I32, {K, 1}),
            tt(m_.w_.arena().address() + m_.w_.at(p + "mlp.router.per_expert_scale").offset, DType::BF16, {E, 1}),
            tt(routed_direct_.address(), DType::BF16, {H, 1})};
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_moe_combine_gaudi2"), std::span<const DirectTpcTensor>(t, 5), {},
                                     {H / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        finish(s, cnt);
    }
    // Gemma A4B combines normalized shared-dense and routed branches.
    norm_vec(bf_.address(), m_.w_.arena().address() + m_.w_.at(p + "post_feedforward_layernorm_1.weight").offset,
             ff_.address());
    norm_vec(routed_direct_.address(), m_.w_.arena().address() + m_.w_.at(p + "post_feedforward_layernorm_2.weight").offset,
             xn_.address());
    {
        int s = nsob++;
        const DirectTpcTensor t[] = {tt(ff_.address(), DType::BF16, {H, 1}),
            tt(xn_.address(), DType::BF16, {H, 1}), tt(ff_.address(), DType::BF16, {H, 1})};
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(t, 3), {},
                                     {H / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        finish(s, cnt);
    }
    (void)F;
    return true;
}

bool Gemma4Direct::build_head_plan(std::unique_ptr<DirectPlan>& out) {
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, V = c.vocab;
    auto plan = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0, prev = -1; uint32_t prev_cnt = 0;
    {
        const uint32_t srfs[] = {f32_bits(c.eps), f32_bits(1.0f / float(H)), f32_bits(1.0f / 240.0f), 0u};
        const DirectTpcTensor t[] = {tt(x_.address(), DType::BF16, {H, 1}),
            tt(m_.w_.arena().address() + m_.w_.at("final_norm.weight").offset, DType::BF16, {H, 1}),
            tt(zero_.address(), DType::BF16, {H, 1}), tt(scalar_one_.address(), DType::F32, {1, 1}),
            tt(xn_.address(), DType::BF16, {H, 1}), tt(xq_.address(), DType::F8, {H, 1}),
            tt(xs_.address(), DType::F32, {1, 1}), tt(norm_resid_.address(), DType::BF16, {H, 1})};
        int s = nsob++;
        prev_cnt = add_tpc(*plan, isa_.at("gemma4_norm_quant_bf16_gaudi2"), t, srfs,
                           {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        prev = s;
    }
    {
        int s = nsob++;
        plan->add_mme(mme_.at(lmhead_desc_), xq_.address(), waddr("lm_head"), logits_raw_.address(), 0,
                      prev, prev_cnt, s);
        prev = s; prev_cnt = mme_.at(lmhead_desc_).signal_count;
    }
    {
        int s = nsob++;
        const auto& f = weight("lm_head");
        const DirectTpcTensor t[] = {tt(logits_raw_.address(), DType::F32, {V, 1}),
            tt(xs_.address(), DType::F32, {1, 1}),
            tt(m_.w_.arena().address() + f.snat, DType::F32, {V, 1}),
            tt(logits_bf_.address(), DType::BF16, {V, 1})};
        prev_cnt = add_tpc(*plan, isa_.at("gemma4_fp8_rescale_f32_bf16_gaudi2"), t, {},
                           {(V + 127) / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        prev = s;
    }
    {
        int s = nsob++;
        const uint32_t srfs[] = {f32_bits(c.final_logit_softcapping)};
        const DirectTpcTensor t[] = {tt(logits_bf_.address(), DType::BF16, {V, 1}),
                                     tt(logits_f32_.address(), DType::F32, {V, 1})};
        prev_cnt = add_tpc(*plan, isa_.at("gemma4_softcap_f32_gaudi2"), t, srfs,
                           {(V + 127) / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
        prev = s;
    }
    {
        const DirectTpcTensor t[] = {tt(logits_f32_.address(), DType::F32, {V, 1}),
            tt(argmax_vals_.address(), DType::F32, {24, 1}), tt(argmax_ids_.address(), DType::I32, {24, 1})};
        add_tpc(*plan, isa_.at("q4e_argmax_f32_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, prev, prev_cnt, -1);
    }
    plan->prepare();
    out = std::move(plan);
    built_head_ = true;
    ++plan_build_count_;
    return true;
}

Gemma4Direct::StageTrace Gemma4Direct::trace_attention_external(const std::vector<float>& q,
                                                                  const std::vector<float>& k,
                                                                  const std::vector<float>& v, uint32_t layer) {
    if (!ready_ && !initialize()) throw std::runtime_error("gemma4 direct trace: unavailable");
    if (layer >= m_.cfg_.layers) throw std::invalid_argument("gemma4 direct trace: layer out of range");
    const auto& c = m_.cfg_;
    const bool full = c.is_full(layer);
    const uint32_t D = c.head_dim(layer), KV = c.kv_heads(layer), G = c.heads / KV;
    const uint32_t QD = c.heads * D, KD = KV * D;
    if (q.size() != QD || k.size() != KD || v.size() != KD)
        throw std::invalid_argument("gemma4 direct trace: QKV size");
    HostBuffer qkv_host(m_.dev_, uint64_t(QD + 2 * KD) * 2);
    auto fill = [&](const std::vector<float>& src, uint64_t offset) {
        for (size_t i = 0; i < src.size(); ++i)
            qkv_host.as<uint16_t>()[offset / 2 + i] = to_bf16(src[i]);
    };
    fill(q, 0); fill(k, uint64_t(QD) * 2); fill(v, uint64_t(QD + KD) * 2);
    m_.stream_.upload(qkv_host, 0, q_, 0, uint64_t(QD) * 2);
    m_.stream_.upload(qkv_host, uint64_t(QD) * 2, k_new_direct_, 0, uint64_t(KD) * 2);
    m_.stream_.upload(qkv_host, uint64_t(QD + KD) * 2, v_new_direct_, 0, uint64_t(KD) * 2);
    const uint32_t S = full ? m_.round_capacity(m_.pos_ + 1) : c.sliding_window + 512;
    const uint32_t valid = full ? m_.pos_ + 1 : std::min(m_.pos_ + 1, c.sliding_window);
    if (!full) {
        const uint32_t first = m_.pos_ + 1 > c.sliding_window ? m_.pos_ + 1 - c.sliding_window : 0;
        for (uint32_t i = 0; i < valid; ++i) m_.ring_host_->as<int32_t>()[i] = int32_t((first + i) % c.sliding_window);
        for (uint32_t i = valid; i < S; ++i) m_.ring_host_->as<int32_t>()[i] = int32_t(c.sliding_window);
        m_.stream_.upload(*m_.ring_host_, 0, m_.ring_idx_, 0, uint64_t(S) * 4);
    }
    m_.stream_.synchronize();
    DirectPlan plan(*rt_);
    int nsob = 0, prev = -1; uint32_t prev_cnt = 0;
    auto finish = [&](int s, uint32_t cnt) { prev = s; prev_cnt = cnt; };
    {
        constexpr uint32_t kMpad = 128;
        const uint32_t srfs[] = {G, kMpad}; const int tags[] = {-1, -1};
        const DirectTpcTensor t[] = {tt(q_.address(), DType::BF16, {D, c.heads}),
            tt(q_padded_.address(), DType::BF16, {D * kMpad * KV, 1})};
        int s = nsob++;
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_q_pad_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s, tags);
        finish(s, cnt);
    }
    {
        const uint32_t row = full ? m_.pos_ : m_.pos_ % c.sliding_window;
        const uint32_t srfs[] = {row}; const int tags[] = {1};
        const uint32_t stride = c.cache_stride(layer, m_.cap_);
        const DirectTpcTensor t[] = {tt(k_new_direct_.address(), DType::BF16, {D, KV}),
            tt(v_new_direct_.address(), DType::BF16, {D, KV}),
            tt(m_.k_cache_[layer].address(), DType::BF16, {D, stride, KV}),
            tt(m_.v_cache_[layer].address(), DType::BF16, {D, stride, KV})};
        int s = nsob++;
        const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_kv_commit_bf16_gaudi2"), t, srfs,
                                     {KV, 1, 1, 1, 1}, 0, prev, prev_cnt, s, tags);
        finish(s, cnt);
    }
    if (!full) {
        for (uint32_t h = 0; h < KV; ++h) {
            const uint64_t stride = uint64_t(c.sliding_window + 1) * D * 2;
            int s = nsob++;
            const DirectTpcTensor t[] = {
                tt(m_.k_cache_[layer].address() + uint64_t(h) * stride, DType::BF16, {D, c.sliding_window + 1}),
                tt(m_.v_cache_[layer].address() + uint64_t(h) * stride, DType::BF16, {D, c.sliding_window + 1}),
                tt(m_.ring_idx_.address(), DType::I32, {S, 1}),
                tt(local_k_.address() + uint64_t(h) * S * D * 2, DType::BF16, {D, S}),
                tt(local_v_.address() + uint64_t(h) * S * D * 2, DType::BF16, {D, S})};
            const uint32_t cnt = add_tpc(plan, isa_.at("gemma4_gather_kv_bf16_gaudi2"), std::span<const DirectTpcTensor>(t, 5), {},
                                         {S, 1, 1, 1, 1}, 0, prev, prev_cnt, s);
            finish(s, cnt);
        }
    }
    {
        int s = nsob++; uint32_t cnt = 0;
        for (uint32_t h = 0; h < KV; ++h) {
            const uint64_t kb = full ? m_.k_cache_[layer].address() + uint64_t(h) * c.cache_stride(layer, m_.cap_) * D * 2
                                     : local_k_.address() + uint64_t(h) * S * D * 2;
            plan.add_mme(mme_.at(full ? "gemma_d_fqk_128_" + std::to_string(S) : "gemma_d_lqk_128"),
                         q_padded_.address() + uint64_t(h) * 128 * D * 2, kb,
                         scores_.address() + uint64_t(h) * 128 * S * 2, 0,
                         h == 0 ? prev : -1, h == 0 ? prev_cnt : 0, s);
            cnt += mme_.at(full ? "gemma_d_fqk_128_" + std::to_string(S) : "gemma_d_lqk_128").signal_count;
        }
        finish(s, cnt);
    }
    {
        const DirectTpcTensor t[] = {tt(zero_.address(), DType::BF16, {c.hidden, 1}),
            tt(zero_.address(), DType::BF16, {c.hidden, 1}), tt(norm_resid_.address(), DType::BF16, {c.hidden, 1})};
        add_tpc(plan, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(t, 3), {},
                {c.hidden / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, -1);
    }
    plan.prepare(); plan.run();
    DirectPlan post(*rt_);
    nsob = 0; prev = -1; prev_cnt = 0;
    {
        const DirectTpcTensor t[] = {tt(scores_.address(), DType::BF16, {S * 128 * KV, 1}),
                                     tt(probs_.address(), DType::BF16, {S * 128 * KV, 1})};
        const DirectTpcTensor zb[] = {tt(zero_.address(), DType::BF16, {c.hidden, 1}),
            tt(zero_.address(), DType::BF16, {c.hidden, 1}), tt(norm_resid_.address(), DType::BF16, {c.hidden, 1})};
        int sb = nsob++;
        const uint32_t cb = add_tpc(post, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(zb, 3), {},
                                    {c.hidden / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, sb);
        for (uint32_t h = 0; h < KV; ++h) for (uint32_t r = 0; r < G; ++r) {
            const uint32_t srfs[] = {valid, f32_bits(1.0f), G, 0u, 128u, r, h, S};
            const int tags[] = {-1, -1, -1, -1, -1, -1, -1, -1};
            add_tpc(post, isa_.at("gemma4_attn_softmax_scalar_bf16_gaudi2"), t, srfs,
                    {1, 1, 1, 1, 1}, 0, -1, 0, -1, tags);
        }
        int sf = nsob++;
        const uint32_t cf = add_tpc(post, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(zb, 3), {},
                                    {c.hidden / 128, 1, 1, 1, 1}, 0, -1, 0, sf);
        finish(sf, cf);
        (void)cb;
    }
    {
        int s = nsob++; uint32_t cnt = 0;
        for (uint32_t h = 0; h < KV; ++h) {
            const uint64_t vb = full ? m_.v_cache_[layer].address() + uint64_t(h) * c.cache_stride(layer, m_.cap_) * D * 2
                                     : local_v_.address() + uint64_t(h) * S * D * 2;
            post.add_mme(mme_.at(full ? "gemma_d_fpv_128_" + std::to_string(S) : "gemma_d_lpv_128"),
                         probs_.address() + uint64_t(h) * 128 * S * 2, vb,
                         ctx_padded_.address() + uint64_t(h) * 128 * D * 2, 0,
                         h == 0 ? prev : -1, h == 0 ? prev_cnt : 0, s);
            cnt += mme_.at(full ? "gemma_d_fpv_128_" + std::to_string(S) : "gemma_d_lpv_128").signal_count;
        }
        finish(s, cnt);
    }
    {
        const uint32_t srfs[] = {G, 128u, D, KV}; const int tags[] = {-1, -1, -1, -1};
        const DirectTpcTensor t[] = {tt(ctx_padded_.address(), DType::BF16, {D * 128 * KV, 1}),
                                     tt(ctx_.address(), DType::BF16, {D * c.heads, 1})};
        int s = nsob++;
        const uint32_t cnt = add_tpc(post, isa_.at("gemma4_ctx_compact_flat_bf16_gaudi2"), t, srfs,
                                     {1, 1, 1, 1, 1}, 0, prev, prev_cnt, s, tags);
        finish(s, cnt);
    }
    {
        // Author plans terminate with a TPC host-credit stage, not a raw MME
        // host signal; this also guarantees all PV engines have retired.
        const DirectTpcTensor t[] = {tt(zero_.address(), DType::BF16, {c.hidden, 1}),
            tt(zero_.address(), DType::BF16, {c.hidden, 1}), tt(norm_resid_.address(), DType::BF16, {c.hidden, 1})};
        add_tpc(post, isa_.at("gemma4_add_bf16_gaudi2"), std::span<const DirectTpcTensor>(t, 3), {},
                {c.hidden / 128, 1, 1, 1, 1}, 0, prev, prev_cnt, -1);
    }
    post.prepare();
    post.run();
    StageTrace out;
    HostBuffer h(m_.dev_, uint64_t(QD) * 2);
    m_.stream_.download(ctx_, 0, h, 0, uint64_t(QD) * 2);
    m_.stream_.synchronize();
    out.ctx.resize(QD);
    for (uint32_t i = 0; i < QD; ++i) out.ctx[i] = from_bf16(h.as<uint16_t>()[i]);
    out.ctx_padded_debug.resize(uint64_t(G) * D);
    HostBuffer hcp(m_.dev_, uint64_t(G) * D * 2);
    m_.stream_.download(ctx_padded_, 0, hcp, 0, uint64_t(G) * D * 2);
    m_.stream_.synchronize();
    for (size_t i = 0; i < out.ctx_padded_debug.size(); ++i) out.ctx_padded_debug[i] = from_bf16(hcp.as<uint16_t>()[i]);
    out.q.resize(QD); out.k.resize(KD); out.v.resize(KD);
    for (uint32_t i = 0; i < QD; ++i) out.q[i] = q[i];
    for (uint32_t i = 0; i < KD; ++i) { out.k[i] = k[i]; out.v[i] = v[i]; }
    out.q_padded.resize(uint64_t(128) * D);
    HostBuffer hq(m_.dev_, uint64_t(128) * D * 2);
    m_.stream_.download(q_padded_, 0, hq, 0, uint64_t(128) * D * 2);
    m_.stream_.synchronize();
    for (size_t i = 0; i < out.q_padded.size(); ++i) out.q_padded[i] = from_bf16(hq.as<uint16_t>()[i]);
    if (!full) {
        out.local_k_debug.resize(D); out.local_v_debug.resize(D);
        HostBuffer hk(m_.dev_, uint64_t(D) * 2), hv(m_.dev_, uint64_t(D) * 2);
        const uint64_t valid_off = 0;
        m_.stream_.download(local_k_, valid_off, hk, 0, uint64_t(D) * 2);
        m_.stream_.download(local_v_, valid_off, hv, 0, uint64_t(D) * 2);
        m_.stream_.synchronize();
        for (uint32_t i = 0; i < D; ++i) {
            out.local_k_debug[i] = from_bf16(hk.as<uint16_t>()[i]);
            out.local_v_debug[i] = from_bf16(hv.as<uint16_t>()[i]);
        }
    }
    HostBuffer hsc(m_.dev_, uint64_t(S) * 128 * KV * 2), hpr(m_.dev_, uint64_t(S) * 128 * KV * 2);
    m_.stream_.download(scores_, 0, hsc, 0, uint64_t(S) * 128 * KV * 2);
    m_.stream_.download(probs_, 0, hpr, 0, uint64_t(S) * 128 * KV * 2);
    m_.stream_.synchronize();
    out.scores.resize(uint64_t(S) * 128 * KV); out.probs.resize(uint64_t(S) * 128 * KV);
    for (size_t i = 0; i < out.scores.size(); ++i) {
        out.scores[i] = from_bf16(hsc.as<uint16_t>()[i]);
        out.probs[i] = from_bf16(hpr.as<uint16_t>()[i]);
    }
    return out;
}

void Gemma4Direct::upload_rope_bf() {
    const uint32_t lh = m_.cfg_.local_head_dim / 2, gh = m_.cfg_.global_head_dim / 2;
    HostBuffer cl(m_.dev_, uint64_t(lh) * 2), sl(m_.dev_, uint64_t(lh) * 2);
    HostBuffer cg(m_.dev_, uint64_t(gh) * 2), sg(m_.dev_, uint64_t(gh) * 2);
    for (uint32_t i = 0; i < lh; ++i) {
        cl.as<uint16_t>()[i] = to_bf16(m_.rope_local_host_->as<float>()[i]);
        sl.as<uint16_t>()[i] = to_bf16(m_.rope_local_host_->as<float>()[lh + i]);
    }
    for (uint32_t i = 0; i < gh; ++i) {
        cg.as<uint16_t>()[i] = to_bf16(m_.rope_global_host_->as<float>()[i]);
        sg.as<uint16_t>()[i] = to_bf16(m_.rope_global_host_->as<float>()[gh + i]);
    }
    m_.stream_.upload(cl, 0, rope_cos_l_bf_, 0, uint64_t(lh) * 2);
    m_.stream_.upload(sl, 0, rope_sin_l_bf_, 0, uint64_t(lh) * 2);
    m_.stream_.upload(cg, 0, rope_cos_g_bf_, 0, uint64_t(gh) * 2);
    m_.stream_.upload(sg, 0, rope_sin_g_bf_, 0, uint64_t(gh) * 2);
    m_.stream_.synchronize();
}

bool Gemma4Direct::step(int32_t token, bool want_logits, std::vector<float>* logits, int32_t* argmax,
                        std::vector<std::vector<float>>* layer_trace) {
    if (!ready_ && !initialize()) return false;
    if (token < 0 || uint32_t(token) >= m_.cfg_.vocab) throw std::invalid_argument("gemma4 direct: token id out of range");
    const auto& c = m_.cfg_;
    if (m_.pos_ + 1 > m_.cap_ || m_.pos_ + 1 > m_.max_ctx_) throw std::runtime_error("gemma4 direct: context capacity");
    const uint32_t full_rows = m_.round_capacity(m_.pos_ + 1);
    const uint32_t local_s = c.sliding_window + 512;
    const uint32_t valid = std::min(m_.pos_ + 1, c.sliding_window);

    std::vector<DirectPlan*> chain;
    chain.reserve(c.layers * 2 + 1);
    try {
        for (uint32_t l = 0; l < c.layers; ++l) {
            const uint32_t rows = c.is_full(l) ? full_rows : local_s;
            auto key = std::make_pair(l, rows);
            auto it = plans_.find(key);
            if (it == plans_.end()) {
                LayerPlan lp;
                if (!build_plan(l, rows, lp)) throw std::runtime_error("gemma4 direct: plan build failed");
                ++lazy_plan_build_count_;
                it = plans_.emplace(key, std::move(lp)).first;
            }
            auto& lp = it->second;
            const uint32_t v = c.is_full(l) ? m_.pos_ + 1 : valid;
            const uint32_t row = c.is_full(l) ? m_.pos_ : m_.pos_ % c.sliding_window;
            lp.plan->patch_srf(lp.valid_tag, v);
            lp.plan->patch_srf(lp.row_tag, row);
            chain.push_back(lp.plan.get());
            if (lp.post) {
                lp.post->patch_srf(lp.valid_tag, v);
                chain.push_back(lp.post.get());
            }
        }
        if (!built_head_) build_head_plan(head_plan_);
        chain.push_back(head_plan_.get());
    } catch (const std::exception& e) {
        disable(e.what());
        std::fprintf(stderr, "[gemma4_direct] request-time fallback to Synapse: %s\n", e.what());
        return false;
    }

    const uint32_t first = m_.pos_ + 1 > c.sliding_window ? m_.pos_ + 1 - c.sliding_window : 0;
    for (uint32_t i = 0; i < valid; ++i) m_.ring_host_->as<int32_t>()[i] = int32_t((first + i) % c.sliding_window);
    for (uint32_t i = valid; i < local_s; ++i) m_.ring_host_->as<int32_t>()[i] = int32_t(c.sliding_window);
    m_.stream_.upload(*m_.ring_host_, 0, m_.ring_idx_, 0, uint64_t(local_s) * 4);
    *m_.ids_host_->as<int32_t>() = token;
    m_.stream_.upload(*m_.ids_host_, 0, m_.ids_, 0, 4);
    m_.upload_rope(0, m_.pos_, 1);
    for (uint32_t l = 0; l < c.layers; ++l) if (c.is_full(l)) { m_.upload_rope(l, m_.pos_, 1); break; }
    upload_rope_bf();

    const auto t0 = std::chrono::steady_clock::now();
    if (layer_trace) {
        layer_trace->clear();
        layer_trace->reserve(c.layers);
        HostBuffer trace_host(m_.dev_, uint64_t(c.hidden) * 2);
        for (uint32_t l = 0; l < c.layers; ++l) {
            chain[2 * l]->run();
            if (chain[2 * l + 1]) chain[2 * l + 1]->run();
            m_.stream_.download(x_, 0, trace_host, 0, uint64_t(c.hidden) * 2);
            m_.stream_.synchronize();
            std::vector<float> row(c.hidden);
            for (uint32_t i = 0; i < c.hidden; ++i)
                row[i] = from_bf16(trace_host.as<uint16_t>()[i]);
            layer_trace->push_back(std::move(row));
        }
        chain[2 * c.layers]->run();
    } else {
        rt_->run_chain(chain);  // runtime failures after KV mutation must fail/reset, not fallback
    }
    if (argmax) {
        rt_->pdma_d2h_sync(argmax_vals_.address(), argmax_host_.as<float>(), 24 * 4);
        rt_->pdma_d2h_sync(argmax_ids_.address(), argmax_host_.as<int32_t>() + 24, 24 * 4);
        int best = 0;
        for (int i = 1; i < 24; ++i) if (argmax_host_.as<float>()[i] > argmax_host_.as<float>()[best]) best = i;
        *argmax = argmax_host_.as<int32_t>()[24 + best];
    }
    if (want_logits && logits) {
        logits->resize(c.vocab);
        rt_->pdma_d2h_sync(logits_f32_.address(), logits->data(), uint64_t(c.vocab) * 4);
    }
    m_.last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

Gemma4Direct::StageTrace Gemma4Direct::trace_stage0(int32_t token, uint32_t stop) {
    if (!ready_ && !initialize()) throw std::runtime_error("gemma4 direct trace: unavailable");
    if (token < 0 || uint32_t(token) >= m_.cfg_.vocab) throw std::invalid_argument("gemma4 direct trace: token range");
    const auto& c = m_.cfg_;
    const uint32_t rows = c.is_full(0) ? m_.round_capacity(m_.pos_ + 1) : c.sliding_window + 512;
    LayerPlan lp;
    if (!build_plan(0, rows, lp, stop)) throw std::runtime_error("gemma4 direct trace: plan build");
    const uint32_t valid = std::min(m_.pos_ + 1, c.sliding_window);
    lp.plan->patch_srf(lp.valid_tag, c.is_full(0) ? m_.pos_ + 1 : valid);
    lp.plan->patch_srf(lp.row_tag, c.is_full(0) ? m_.pos_ : m_.pos_ % c.sliding_window);
    *m_.ids_host_->as<int32_t>() = token;
    m_.stream_.upload(*m_.ids_host_, 0, m_.ids_, 0, 4);
    if (!c.is_full(0)) {
        const uint32_t local_s = c.sliding_window + 512;
        const uint32_t valid = std::min(m_.pos_ + 1, c.sliding_window);
        const uint32_t first = m_.pos_ + 1 > c.sliding_window ? m_.pos_ + 1 - c.sliding_window : 0;
        for (uint32_t i = 0; i < valid; ++i) m_.ring_host_->as<int32_t>()[i] = int32_t((first + i) % c.sliding_window);
        for (uint32_t i = valid; i < local_s; ++i) m_.ring_host_->as<int32_t>()[i] = int32_t(c.sliding_window);
        m_.stream_.upload(*m_.ring_host_, 0, m_.ring_idx_, 0, uint64_t(local_s) * 4);
    }
    m_.upload_rope(0, m_.pos_, 1);
    for (uint32_t l = 0; l < c.layers; ++l) if (c.is_full(l)) { m_.upload_rope(l, m_.pos_, 1); break; }
    upload_rope_bf();
    lp.plan->run();
    if (lp.post) {
        lp.post->patch_srf(lp.valid_tag, c.is_full(0) ? m_.pos_ + 1 : valid);
        lp.post->run();
    }
    StageTrace out;
    HostBuffer host(m_.dev_, std::max<uint64_t>({uint64_t(c.heads) * std::max(c.local_head_dim, c.global_head_dim), uint64_t(c.hidden), uint64_t(2 * c.intermediate)}) * 2);
    auto download = [&](const DeviceBuffer& src, uint64_t bytes, std::vector<float>& dst) {
        m_.stream_.download(src, 0, host, 0, bytes);
        m_.stream_.synchronize();
        dst.resize(bytes / 2);
        for (size_t i = 0; i < dst.size(); ++i) dst[i] = from_bf16(host.as<uint16_t>()[i]);
    };
    download(x_, uint64_t(c.hidden) * 2, out.x);
    {
        const uint32_t half = c.head_dim(0) / 2;
        HostBuffer fhc(m_.dev_, uint64_t(half) * 4), fhs(m_.dev_, uint64_t(half) * 4);
        const DeviceBuffer& cs = c.is_full(0) ? m_.global_cos_ : m_.local_cos_;
        const DeviceBuffer& sn = c.is_full(0) ? m_.global_sin_ : m_.local_sin_;
        m_.stream_.download(cs, 0, fhc, 0, uint64_t(half) * 4);
        m_.stream_.download(sn, 0, fhs, 0, uint64_t(half) * 4);
        m_.stream_.synchronize();
        out.cos.assign(fhc.as<float>(), fhc.as<float>() + half);
        out.sin.assign(fhs.as<float>(), fhs.as<float>() + half);
        HostBuffer bfc(m_.dev_, uint64_t(half) * 2), bfs(m_.dev_, uint64_t(half) * 2);
        const DeviceBuffer& bcs = c.is_full(0) ? rope_cos_g_bf_ : rope_cos_l_bf_;
        const DeviceBuffer& bsn = c.is_full(0) ? rope_sin_g_bf_ : rope_sin_l_bf_;
        m_.stream_.download(bcs, 0, bfc, 0, uint64_t(half) * 2);
        m_.stream_.download(bsn, 0, bfs, 0, uint64_t(half) * 2);
        m_.stream_.synchronize();
        out.cos_bf.resize(half); out.sin_bf.resize(half);
        out.host_cos_bf.resize(half); out.host_sin_bf.resize(half);
        const HostBuffer& hs = c.is_full(0) ? *m_.rope_global_host_ : *m_.rope_local_host_;
        for (uint32_t i = 0; i < half; ++i) {
            out.cos_bf[i] = from_bf16(bfc.as<uint16_t>()[i]);
            out.sin_bf[i] = from_bf16(bfs.as<uint16_t>()[i]);
            out.host_cos_bf[i] = from_bf16(to_bf16(hs.as<float>()[i]));
            out.host_sin_bf[i] = from_bf16(to_bf16(hs.as<float>()[half + i]));
        }
    }
    if (stop >= 2) download(xn_, uint64_t(c.hidden) * 2, out.xn);
    if (stop >= 3) {
        download(q_, uint64_t(c.heads) * c.head_dim(0) * 2, out.q);
        download(k_new_direct_, uint64_t(c.kv_heads(0)) * c.head_dim(0) * 2, out.k);
        download(v_new_direct_, uint64_t(c.kv_heads(0)) * c.head_dim(0) * 2, out.v);
    }
    if (stop >= 4) download(ctx_, uint64_t(c.heads) * c.head_dim(0) * 2, out.ctx);
    if (stop == 5) download(bf_, uint64_t(c.hidden) * 2, out.o);
    if (stop >= 6) download(bf_, uint64_t(c.hidden) * 2, out.dense);
    if (stop == 10) download(bf_, uint64_t(2 * c.intermediate) * 2, out.gate_up);
    if (stop == 11) download(act_, uint64_t(c.intermediate) * 2, out.act);
    if (stop == 12) download(x_, uint64_t(c.hidden) * 2, out.layer);
    return out;
}

void Gemma4Direct::warmup(uint32_t capacity) {
    if (!ready_ && !initialize()) return;
    try {
        const uint32_t full_rows = m_.round_capacity(std::max<uint32_t>(capacity, 1));
        const uint32_t local_rows = m_.cfg_.sliding_window + 512;
        for (uint32_t l = 0; l < m_.cfg_.layers; ++l) {
            const uint32_t rows = m_.cfg_.is_full(l) ? full_rows : local_rows;
            const auto key = std::make_pair(l, rows);
            if (!plans_.count(key)) {
                LayerPlan lp;
                if (!build_plan(l, rows, lp)) throw std::runtime_error("gemma4 direct: warmup plan build failed");
                plans_.emplace(key, std::move(lp));
            }
        }
        if (!built_head_) build_head_plan(head_plan_);
    } catch (const std::exception& e) {
        disable(e.what());
        std::fprintf(stderr, "[gemma4_direct] warmup fallback to Synapse: %s\n", e.what());
    }
}

std::string Gemma4Direct::summary() const {
    return ready_ ? "gemma4_direct_t1" : "gemma4_synapse";
}

}  // namespace g2e
