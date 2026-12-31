#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace sd_gpu {

// ============================================================================
// MatrixAutomatonPolicy: "Turn Automaton Control Functions into a Matrix Model"
//
// Maps an 8-D normalized runtime telemetry state vector s_t into K=6 lossless
// execution modes via a single matrix-vector product u = W * s_t (<50 ns CPU).
//
// Each row W[a] predicts expected throughput (tok/s / 25.0) for action `a`
// in state `s_t`, and updates online from real measured (committed_tok / ms).
// Because every action preserves exact target verification semantics, policy
// exploration and online adaptation are 100% mathematically lossless.
// ============================================================================

struct AutomatonActionSpec {
    const char* name;
    float p_omit;        // Pre-verify confidence cutoff applied BEFORE Layer 0
    bool  mid_trim;      // Enable Mid-Flight Speculative Trim brake inside MoE
    float trim_fut_ms;   // Future layer stall weight for Mid-Flight Trim
    bool  nonblock_la;   // Allow background lookahead I/O concurrently with FG
};

class MatrixAutomatonPolicy {
public:
    static constexpr int kStateDim  = 8;
    static constexpr int kNumActions = 6;

    // 8 normalized state features in [0, 1]
    // [0] bias (1.0)
    // [1] n_active_norm = (n_active - 1) / 3.0
    // [2] ema_miss_pressure = clamp(miss_rate * 8.0)
    // [3] ema_io_frac = clamp(io_ms / round_ms)
    // [4] ema_acc_rate = clamp(accepted / proposed)
    // [5] ema_la_hit_rate = clamp(la_hits / la_sub)
    // [6] draft_conf_mean (current round, available BEFORE Layer 0)
    // [7] draft_conf_tail (min confidence in current round)
    using StateVec = std::array<float, kStateDim>;

    static constexpr AutomatonActionSpec kActions[kNumActions] = {
        {"B1_TIGHT",     0.62f, false, 0.00f, true }, // A0: cold/hard B=1
        {"B1_BALANCED",  0.52f, false, 0.00f, true }, // A1: V8.1-proven B=1 sweet spot + io_uring LA
        {"B1_WIDE",      0.44f, false, 0.00f, true }, // A2: warm/predictable B=1 + io_uring LA
        {"B1_WIDETRIM",  0.38f, true,  0.22f, true }, // A3: wide + Mid-Flight Brake + io_uring LA
        {"MULTI_FGPRIO", 0.50f, false, 0.00f, false}, // A4: multi-slot conservative FG I/O
        {"MULTI_NBLA",   0.45f, false, 0.00f, true }, // A5: multi-slot non-blocking LA
    };

    MatrixAutomatonPolicy() {
        init_priors();
    }

    void set_learning(bool en, float lr = 0.04f, float beta = 0.03f, float l2 = 0.002f) {
        learn_enabled_ = en;
        lr_            = lr;
        explore_beta_  = beta;
        l2_reg_        = l2;
    }

    // Build normalized state vector s_t right before Layer 0 verification.
    StateVec build_state(int n_active, const std::vector<float>& draft_confs) const {
        StateVec s{};
        s[0] = 1.0f;
        s[1] = clamp01(static_cast<float>(std::max(1, n_active) - 1) / 3.0f);
        s[2] = clamp01(ema_miss_rate_ * 8.0f);
        s[3] = clamp01(ema_io_frac_);
        s[4] = clamp01(ema_acc_rate_);
        s[5] = clamp01(ema_la_hit_rate_);

        if (!draft_confs.empty()) {
            float sum = 0.0f;
            float mn  = 1.0f;
            for (float c : draft_confs) {
                const float cc = clamp01(c);
                sum += cc;
                if (cc < mn) mn = cc;
            }
            s[6] = sum / static_cast<float>(draft_confs.size());
            s[7] = mn;
        } else {
            s[6] = 0.50f;
            s[7] = 0.50f;
        }
        return s;
    }

    // Single matrix-vector multiply u = W * s_t (+ tiny UCB bonus if learning).
    int select_action(const StateVec& s, float* out_pred_tps = nullptr) const {
        int best_a = 1;
        float best_score = -1e9f;
        float best_raw   = 0.0f;
        const bool is_b1 = (s[1] < 0.01f);
        const int a_beg = is_b1 ? 0 : 4;
        const int a_end = is_b1 ? 4 : kNumActions;
        best_a = is_b1 ? 1 : 5;
        for (int a = a_beg; a < a_end; ++a) {
            float raw = 0.0f;
            for (int d = 0; d < kStateDim; ++d) {
                raw += W_[a][d] * s[d];
            }
            float ucb = 0.0f;
            if (learn_enabled_ && explore_beta_ > 0.0f) {
                ucb = explore_beta_ / std::sqrt(1.0f + static_cast<float>(pulls_[a]));
            }
            const float sc = raw + ucb;
            if (sc > best_score) {
                best_score = sc;
                best_raw   = raw;
                best_a     = a;
            }
        }
        if (out_pred_tps != nullptr) {
            *out_pred_tps = best_raw * kRewardScaleTps;
        }
        return best_a;
    }

    // Pre-Verify Omit: slice DSpark draft tokens BEFORE Layer 0 using action's p_omit.
    // Keeps DSpark completely stateless/simple (ready for dedicated p150 drafter).
    static int apply_pre_verify_omit(
        const AutomatonActionSpec& act,
        int n_min,
        std::vector<int32_t>& draft_toks,
        std::vector<float>& draft_confs) {
        const size_t n = std::min(draft_toks.size(), draft_confs.size());
        size_t keep = n;
        for (size_t i = 0; i < n; ++i) {
            if (static_cast<int>(i) >= n_min && draft_confs[i] < act.p_omit) {
                keep = i;
                break;
            }
        }
        const int dropped = static_cast<int>(draft_toks.size() - keep);
        if (keep < draft_toks.size()) {
            draft_toks.resize(keep);
            draft_confs.resize(keep);
        }
        return dropped;
    }

    // Observe real round outcome: updates rolling telemetry + online Matrix W update.
    void observe_round(
        int action,
        const StateVec& s,
        int committed_toks,
        double round_ms,
        int proposed_draft,
        int accepted_draft,
        uint64_t d_hit,
        uint64_t d_miss,
        uint64_t d_la_hit,
        uint64_t d_la_sub,
        double d_io_ms) {

        if (action < 0 || action >= kNumActions) return;
        const double safe_ms = std::max(5.0, round_ms);
        const float obs_tps = std::max(1.0f, std::min(120.0f,
            static_cast<float>(committed_toks * 1000.0 / safe_ms)));
        const float r_norm = obs_tps / kRewardScaleTps;

        ++pulls_[action];
        reward_sum_[action] += static_cast<double>(obs_tps);
        ++total_updates_;

        // Update exponential moving averages (alpha = 0.20)
        constexpr float kAlpha = 0.20f;
        const uint64_t tot_exp = d_hit + d_miss;
        if (tot_exp > 0) {
            const float mr = static_cast<float>(d_miss) / static_cast<float>(tot_exp);
            ema_miss_rate_ = (1.0f - kAlpha) * ema_miss_rate_ + kAlpha * mr;
        }
        if (round_ms > 1.0) {
            const float iof = clamp01(static_cast<float>(d_io_ms / safe_ms));
            ema_io_frac_ = (1.0f - kAlpha) * ema_io_frac_ + kAlpha * iof;
        }
        if (proposed_draft > 0) {
            const float ar = clamp01(static_cast<float>(accepted_draft) / static_cast<float>(proposed_draft));
            ema_acc_rate_ = (1.0f - kAlpha) * ema_acc_rate_ + kAlpha * ar;
        }
        if (d_la_sub > 0) {
            const float lr = clamp01(static_cast<float>(d_la_hit) / static_cast<float>(d_la_sub));
            ema_la_hit_rate_ = (1.0f - kAlpha) * ema_la_hit_rate_ + kAlpha * lr;
        }

        if (!learn_enabled_) return;
        // Guard against cold-start warmup outliers poisoning single-slot policy weights
        if (s[1] < 0.05f && round_ms > 250.0) return;

        // Online regularized linear policy update (predicting normalized tok/s)
        float pred = 0.0f;
        float s_norm2 = 0.0f;
        for (int d = 0; d < kStateDim; ++d) {
            pred    += W_[action][d] * s[d];
            s_norm2 += s[d] * s[d];
        }
        const float err = std::max(-1.0f, std::min(1.0f, r_norm - pred));
        const float step = lr_ / std::max(1.0f, s_norm2);
        for (int d = 0; d < kStateDim; ++d) {
            W_[action][d] += step * err * s[d] - l2_reg_ * (W_[action][d] - W0_[action][d]);
        }
    }

    bool save_matrix(const std::string& path) const {
        if (path.empty()) return false;
        std::ofstream ofs(path);
        if (!ofs.is_open()) return false;
        ofs << "# SD_MATRIX_AUTOMATON_V1 K=" << kNumActions << " D=" << kStateDim
            << " updates=" << total_updates_ << "\n";
        ofs << "# features: bias n_active miss_press io_frac acc_rate la_hit conf_mean conf_tail\n";
        for (int a = 0; a < kNumActions; ++a) {
            const double mean_tps = (pulls_[a] > 0) ? (reward_sum_[a] / static_cast<double>(pulls_[a])) : 0.0;
            ofs << kActions[a].name << " " << pulls_[a] << " " << mean_tps;
            for (int d = 0; d < kStateDim; ++d) {
                ofs << " " << W_[a][d];
            }
            ofs << "\n";
        }
        return true;
    }

    bool load_matrix(const std::string& path) {
        if (path.empty()) return false;
        std::ifstream ifs(path);
        if (!ifs.is_open()) return false;
        std::string line;
        int loaded = 0;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string name;
            uint64_t pulls = 0;
            double mean_tps = 0.0;
            if (!(iss >> name >> pulls >> mean_tps)) continue;
            int idx = -1;
            for (int a = 0; a < kNumActions; ++a) {
                if (name == kActions[a].name) { idx = a; break; }
            }
            if (idx < 0) continue;
            bool ok = true;
            float row[kStateDim] = {};
            for (int d = 0; d < kStateDim; ++d) {
                if (!(iss >> row[d])) { ok = false; break; }
            }
            if (!ok) continue;
            for (int d = 0; d < kStateDim; ++d) W_[idx][d] = row[d];
            pulls_[idx]      = pulls;
            reward_sum_[idx] = mean_tps * static_cast<double>(pulls);
            ++loaded;
        }
        return loaded == kNumActions;
    }

    std::string format_summary() const {
        std::ostringstream oss;
        oss << "[MATRIX-AUTO] upd=" << total_updates_ << " |";
        for (int a = 0; a < kNumActions; ++a) {
            if (pulls_[a] == 0) continue;
            const double avg = reward_sum_[a] / static_cast<double>(pulls_[a]);
            char buf[64];
            std::snprintf(buf, sizeof(buf), " %s:%llu(%.1f)",
                          kActions[a].name, static_cast<unsigned long long>(pulls_[a]), avg);
            oss << buf;
        }
        return oss.str();
    }

    uint64_t total_updates() const { return total_updates_; }

private:
    static constexpr float kRewardScaleTps = 25.0f;

    static float clamp01(float v) {
        return (v < 0.0f) ? 0.0f : ((v > 1.0f) ? 1.0f : v);
    }

    void init_priors() {
        // Physics-informed initial matrix W0 (normalized expected tok/s = value * 25.0):
        //   Features: [0:bias, 1:n_act, 2:miss_p, 3:io_frac, 4:acc, 5:la_hit, 6:conf_m, 7:conf_t]
        //   - At B=1 (n_act=0): A1(BALANCED) leads by default; A2(WIDE) wins when high acc/conf & low miss;
        //     A0(TIGHT) wins when heavy miss_p & low acc; A3(WIDETRIM) competes on moderate conf/high miss.
        //   - At B>=2 (n_act>=0.33): A5(MULTI_NBLA) leads decisively (proven 22.8 t/s on GB10 B=4!),
        //     with A4(MULTI_FGPRIO) close behind so online learning can flip if hardware prefers FGPRIO.
        const float init[kNumActions][kStateDim] = {
            // bias,  n_act, miss_p, io_fr,   acc,  la_ht, conf_m, conf_t
            { 0.68f, -0.55f,  0.12f,  0.08f, -0.06f, 0.00f, -0.04f, -0.06f}, // A0: B1_TIGHT (0.60)
            { 0.80f, -0.55f,  0.00f,  0.00f,  0.04f, 0.02f,  0.04f,  0.02f}, // A1: B1_BALANCED (0.50)
            { 0.66f, -0.55f, -0.14f, -0.10f,  0.14f, 0.06f,  0.12f,  0.08f}, // A2: B1_WIDE (0.42)
            { 0.60f, -0.55f,  0.08f,  0.06f, -0.02f, -0.04f, 0.04f, -0.08f}, // A3: B1_WIDETRIM (0.35+trim)
            { 0.30f,  0.75f,  0.04f,  0.04f,  0.02f, 0.00f,  0.02f,  0.00f}, // A4: MULTI_FGPRIO
            { 0.34f,  0.88f,  0.06f,  0.04f,  0.04f, 0.04f,  0.02f,  0.00f}, // A5: MULTI_NBLA (nonblock_la=ON)
        };
        for (int a = 0; a < kNumActions; ++a) {
            pulls_[a]      = 0;
            reward_sum_[a] = 0.0;
            for (int d = 0; d < kStateDim; ++d) {
                W0_[a][d] = init[a][d];
                W_[a][d]  = init[a][d];
            }
        }
        total_updates_ = 0;
    }

    float W_[kNumActions][kStateDim]  = {};
    float W0_[kNumActions][kStateDim] = {};
    uint64_t pulls_[kNumActions]      = {};
    double reward_sum_[kNumActions]   = {};
    uint64_t total_updates_           = 0;

    bool  learn_enabled_ = true;
    float lr_            = 0.04f;
    float explore_beta_  = 0.03f;
    float l2_reg_        = 0.002f;

    // Rolling hardware/workload telemetry EMAs
    float ema_miss_rate_   = 0.06f;
    float ema_io_frac_     = 0.45f;
    float ema_acc_rate_    = 0.65f;
    float ema_la_hit_rate_ = 0.90f;
};

} // namespace sd_gpu
