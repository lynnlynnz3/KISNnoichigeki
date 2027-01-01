// 通常ARの1位置で、2枚の3090がそれぞれ担当するexpert行を同時に計算する。
// 重み転送、VRAM slotの読了待ち、行列演算には直前のmode 4アダプタを使用する。
#include "baseline.inc"

namespace {
constexpr int kSerialSchedule = 4;
constexpr int kDualSchedule = 5;
constexpr int kDualMultiSchedule = 6;   // R675: 5 に加えて、複数位置の計算も3090で行う
constexpr size_t kMultiChecks = 2;      // R675: gate/up/downごとに逐次計算と照合する回数
constexpr size_t kDecodePositions = 1;
constexpr size_t kOwnerStride = 4;
constexpr size_t kSpillLayers = 7;
constexpr size_t kProjectionRoles = 3;
constexpr size_t kProjectionsPerToken = kSpillLayers * kProjectionRoles;
constexpr size_t kCardCount = 2;

// R755: cold expert tensors end with an all-zero expert that stands for "computed on the hot side"
bool is_zero_pad_expert(const ggml_tensor* weights, int32_t id) {
    return std::strstr(weights->name, "_exps_cold") != nullptr && id == int32_t(weights->ne[2] - 1);
}

struct OrdinaryDual {
    Routed serial;
    std::unordered_set<std::string> checked_roles;
    size_t dual_nodes = 0;
    size_t both_cards_used = 0;
    size_t multi_nodes = 0;                                   // R675
    std::unordered_map<std::string, size_t> multi_checked;    // R675: role -> 照合した回数

    static const char* projection_role(const ggml_tensor* dst) {
        for (const char* candidate : {"gate", "up", "down"}) {
            const auto marker = std::string("ffn_") + candidate + "_exps";
            if (std::strstr(dst->src[0]->name, marker.c_str())) {
                return candidate;
            }
        }
        throw std::runtime_error("unknown multi-position expert projection");
    }

    // R675: 複数位置。2枚のAdapterで、それぞれの持ち主のexpertの行を同時に計算する。
    void run_multi(ggml_tensor* dst) {
        validate(dst);
        const auto* weights = dst->src[0];
        const auto* activation = dst->src[1];
        const auto* ids = dst->src[2];
        const size_t tokens = size_t(ids->ne[1]);
        const size_t picks = size_t(ids->ne[0]);
        const auto layout = deepseek_dram_r103::make_entry_layout(tokens, picks, size_t(activation->ne[1]));
        const std::array<Adapter*, kCardCount> cards{&serial.a, &serial.b};
        std::array<std::vector<size_t>, kCardCount> assigned;
        std::array<int32_t, kMaxEntries> selected{};
        for (size_t entry = 0; entry < layout.output_rows; ++entry) {
            const size_t token = entry / picks;
            const size_t slot = entry % picks;
            std::memcpy(&selected[entry], static_cast<const char*>(ids->data) +
                        token * ids->nb[1] + slot * ids->nb[0], sizeof(selected[entry]));
            if (selected[entry] < 0 || selected[entry] >= weights->ne[2]) {
                throw std::runtime_error("invalid multi-position expert");
            }
            if (is_zero_pad_expert(weights, selected[entry])) {   // R755
                std::memset(static_cast<char*>(dst->data) + entry * size_t(dst->nb[1]), 0, size_t(dst->ne[0]) * sizeof(float));
                continue;
            }
            const size_t owner = size_t(selected[entry]) % kOwnerStride == 0 ? 0 : 1;
            assigned[owner].push_back(entry);
        }
        auto compute_rows = [&](size_t owner) {
            if (!assigned[owner].empty()) {
                cards[owner]->execute_entries(dst, layout, selected, assigned[owner]);
            }
        };
        if (!assigned.front().empty() && !assigned.back().empty()) {
            auto pending = std::async(std::launch::async, compute_rows, 0);
            compute_rows(1);
            pending.get();
        } else {
            compute_rows(0);
            compute_rows(1);
        }
        const size_t width = size_t(dst->ne[0]);
        for (size_t owner = 0; owner < cards.size(); ++owner) {
            for (size_t entry : assigned[owner]) {
                std::memcpy(static_cast<char*>(dst->data) + entry * size_t(dst->nb[1]),
                            cards[owner]->host_output + entry * width, width * sizeof(float));
            }
        }
        const char* role = projection_role(dst);
        if (multi_checked[role] < kMultiChecks) {
            check_multi_against_single(dst, role);
            ++multi_checked[role];
        }
        if (++multi_nodes % kProjectionsPerToken == 0) {
            std::fprintf(stderr, "DUAL_MULTI_NODES %zu tokens=%zu\n", multi_nodes, tokens);
        }
    }

    // R675: 同じ入力を1位置ずつ、逐次の経路（mode 4）で計算し、全出力のbyte一致を確かめる。
    void check_multi_against_single(ggml_tensor* dst, const char* role) {
        const auto* activation = dst->src[1];
        const auto* ids = dst->src[2];
        const size_t tokens = size_t(ids->ne[1]);
        std::vector<float> expected(size_t(dst->nb[2]) * tokens / sizeof(float));
        for (size_t token = 0; token < tokens; ++token) {
            ggml_tensor ids_view = *ids;
            ids_view.ne[1] = 1;
            ids_view.data = static_cast<char*>(ids->data) + token * ids->nb[1];
            ggml_tensor activation_view = *activation;
            activation_view.ne[2] = 1;
            activation_view.data = static_cast<char*>(activation->data) + token * activation->nb[2];
            ggml_tensor reference = *dst;
            reference.ne[2] = 1;
            reference.src[1] = &activation_view;
            reference.src[2] = &ids_view;
            reference.data = reinterpret_cast<char*>(expected.data()) + token * dst->nb[2];
            serial.run(&reference, kSerialSchedule);
        }
        if (std::memcmp(dst->data, expected.data(), size_t(dst->nb[2]) * tokens) != 0) {
            throw std::runtime_error(std::string("multi-position/single mismatch: ") + role);
        }
        std::fprintf(stderr, "DUAL_MULTI_REFERENCE_OK %s tokens=%zu\n", role, tokens);
    }

    // 入力・重みは両カードから読取り専用。各カードは専用cacheと出力バッファを持つ。
    // 同時処理の失敗時もfutureの破棄で先に開始した処理の終了を待ち、部分結果を公開しない。
    void run_dual(ggml_tensor* dst) {
        validate(dst);
        const auto* weights = dst->src[0];
        const auto* activation = dst->src[1];
        const auto* ids = dst->src[2];
        const auto layout = deepseek_dram_r103::make_entry_layout(
            kDecodePositions, ids->ne[0], activation->ne[1]);
        const std::array<Adapter*, kCardCount> cards{&serial.a, &serial.b};
        std::array<std::vector<size_t>, kCardCount> assigned;
        std::array<int32_t, kMaxEntries> selected{};
        for (size_t row = 0; row < layout.output_rows; ++row) {
            const char* id_bytes = static_cast<const char*>(ids->data) + row * ids->nb[0];
            std::memcpy(&selected[row], id_bytes, sizeof(selected[row]));
            if (selected[row] < 0 || selected[row] >= weights->ne[2]) {
                throw std::runtime_error("invalid ordinary AR expert");
            }
            if (is_zero_pad_expert(weights, selected[row])) {   // R755
                std::memset(static_cast<float*>(dst->data) + row * size_t(dst->ne[0]), 0, size_t(dst->ne[0]) * sizeof(float));
                continue;
            }
            // mode 4と同じ1:3の固定owner。各行がどちらか一方の集合にだけ入る。
            const size_t owner = size_t(selected[row]) % kOwnerStride == 0 ? 0 : 1;
            assigned[owner].push_back(row);
        }
        auto compute_rows = [&](size_t owner) {
            if (!assigned[owner].empty()) {
                cards[owner]->execute_entries(dst, layout, selected, assigned[owner]);
            }
        };
        const bool both = !assigned.front().empty() && !assigned.back().empty();
        if (both) {
            auto pending = std::async(std::launch::async, compute_rows, 0);
            compute_rows(1);
            pending.get();
            ++both_cards_used;
        } else {
            compute_rows(0);
            compute_rows(1);
        }
        // execute_entriesはD2Hまで同期する。両方の完了後に元のrouter順へ戻す。
        const size_t width = size_t(dst->ne[0]);
        for (size_t owner = 0; owner < cards.size(); ++owner) {
            for (size_t row : assigned[owner]) {
                std::memcpy(static_cast<float*>(dst->data) + row * width,
                            cards[owner]->host_output + row * width, width * sizeof(float));
            }
        }
        if (both && checked_roles.size() < kProjectionRoles) {
            check_against_serial(dst);
        }
        ++dual_nodes;
        if (dual_nodes % kProjectionsPerToken == 0) {
            std::fprintf(stderr, "DUAL_AR_NODES %zu %zu\n", dual_nodes, both_cards_used);
        }
    }

    // 同じ入力・同じ重みを逐次の実装でも計算し、全出力行の一致を検査する。
    // 一致した投影だけを記録し、不一致なら後続ノードへ渡さずに終了する。
    void check_against_serial(ggml_tensor* dst) {
        const char* role = nullptr;
        for (const char* candidate : {"gate", "up", "down"}) {
            const auto marker = std::string("ffn_") + candidate + "_exps";
            if (std::strstr(dst->src[0]->name, marker.c_str())) {
                role = candidate;
                break;
            }
        }
        if (!role) {
            throw std::runtime_error("unknown ordinary AR expert projection");
        }
        if (checked_roles.count(role) != 0) {
            return;
        }
        const size_t bytes = size_t(dst->ne[0]) * size_t(dst->ne[1]) * sizeof(float);
        std::vector<float> expected(bytes / sizeof(float));
        ggml_tensor reference = *dst;
        reference.data = expected.data();
        serial.run(&reference, kSerialSchedule);
        if (std::memcmp(dst->data, expected.data(), bytes) != 0) {
            throw std::runtime_error(std::string("ordinary dual/serial mismatch: ") + role);
        }
        checked_roles.insert(role);
        std::fprintf(stderr, "DUAL_AR_REFERENCE_OK %s\n", role);
    }
};
// R675: 1位置と複数位置で同じ2つのAdapter（同じVRAM cache）を共有する
OrdinaryDual& multi_group() {
    static OrdinaryDual group;
    return group;
}
}  // namespace

extern "C" int q397_strata_host_mmid_r117(ggml_tensor* dst, int worker) {
    if (dst->src[0]->type != GGML_TYPE_IQ3_XXS) {
        return 0;
    }
    if (dst->src[2]->ne[1] != kDecodePositions) {
        // R675: 複数位置はschedule 6のときだけ3090で計算する。それ以外は従来どおりCPUへ戻す。
        static const auto multi_schedule = mode_address();
        if (*multi_schedule != kDualMultiSchedule) {
            return 0;
        }
        if (worker == 0) {
            try {
                transfer_mode = kSerialSchedule;
                multi_group().run_multi(dst);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "DUAL_MULTI_FATAL %s\n", error.what());
                std::abort();
            }
        }
        return 1;
    }
    // 1要求ずつ処理し、runnerは要求の間だけscheduleを書き換える。worker 0だけがcacheを更新する。
    if (worker == 0) {
        try {
            static const auto schedule = mode_address();
            const int mode = *schedule;
            if (mode != kSerialSchedule && mode != kDualSchedule && mode != kDualMultiSchedule) {
                throw std::runtime_error("ordinary AR schedule must be 4, 5 or 6");
            }
            transfer_mode = kSerialSchedule;
            OrdinaryDual& group = multi_group();
            if (mode == kDualSchedule || mode == kDualMultiSchedule) {
                group.run_dual(dst);
            } else {
                group.serial.run(dst, kSerialSchedule);
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "DUAL_AR_FATAL %s\n", error.what());
            std::abort();
        }
    }
    return 1;
}
