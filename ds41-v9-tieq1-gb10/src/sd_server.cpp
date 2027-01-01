// ============================================================================
// sd_server.cpp
//
// 責務 (Responsibility):
//   - DeepSeek-V4.1-Flash-1214 (552B MoE) + GPU 常駐 DSpark ドラフタの
//     軽量 OpenAI 互換 HTTP/1.1 サーバ（外部ライブラリ依存ゼロ）。
//   - 対応エンドポイント:
//       * GET  /health
//       * GET  /v1/models
//       * POST /tokenize            ({"prompt":...} と {"content":...} の両方をネイティブ対応!)
//       * POST /v1/chat/completions (stream=true SSE および stream=false JSON)
//       * POST /v1/completions      (stream=true SSE および stream=false JSON)
//
// ここでは扱わないこと (Out of Scope):
//   - CUDA カーネル実装（sd_model.cu / sd_dspark.cu / sd_tieq_moe.cu）。
// ============================================================================
#include "sd_dspark.cuh"
#include "sd_model.hpp"
#include "sd_matrix_automaton.hpp"
#include "sd_tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

// 最小限の安全 JSON エスケープ・パーサ（外部依存ゼロ）
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

bool parse_json_string(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '\"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '\"') return true;
        if (c == '\\' && i < s.size()) {
            const char e = s[i++];
            switch (e) {
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (i + 4 <= s.size()) {
                        unsigned int cp = 0;
                        std::sscanf(s.substr(i, 4).c_str(), "%x", &cp);
                        i += 4;
                        if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

// トップレベル JSON オブジェクト (depth == 1) のキーのみを安全に探索する。
// 文字列値リテラル内部（プロンプト本文中の JSON 例等）やネストオブジェクトの誤一致を防ぐ。
bool find_json_field(const std::string& body, const std::string& key, size_t& val_pos) {
    size_t i = 0;
    skip_ws(body, i);
    if (i >= body.size() || body[i] != '{') return false;
    int brace_depth = 0;
    int bracket_depth = 0;
    while (i < body.size()) {
        skip_ws(body, i);
        if (i >= body.size()) break;
        const char c = body[i];
        if (c == '\"') {
            std::string tok;
            if (!parse_json_string(body, i, tok)) return false;
            if (brace_depth == 1 && bracket_depth == 0) {
                size_t q = i;
                skip_ws(body, q);
                if (q < body.size() && body[q] == ':') {
                    ++q;
                    skip_ws(body, q);
                    if (tok == key) {
                        val_pos = q;
                        return true;
                    }
                    i = q;
                }
            }
            continue;
        }
        if (c == '{') ++brace_depth;
        else if (c == '}') {
            --brace_depth;
            if (brace_depth <= 0) break;
        } else if (c == '[') ++bracket_depth;
        else if (c == ']') --bracket_depth;
        ++i;
    }
    return false;
}

bool extract_json_str(const std::string& body, const std::string& key, std::string& out) {
    size_t pos = 0;
    if (!find_json_field(body, key, pos)) return false;
    return parse_json_string(body, pos, out);
}

bool extract_json_int(const std::string& body, const std::string& key, int& out) {
    size_t pos = 0;
    if (!find_json_field(body, key, pos)) return false;
    if (pos >= body.size() || (body[pos] != '-' && (body[pos] < '0' || body[pos] > '9'))) return false;
    out = std::atoi(body.c_str() + pos);
    return true;
}

bool extract_json_float(const std::string& body, const std::string& key, float& out) {
    size_t pos = 0;
    if (!find_json_field(body, key, pos)) return false;
    if (pos >= body.size() || (body[pos] != '-' && body[pos] != '.' && (body[pos] < '0' || body[pos] > '9'))) return false;
    out = static_cast<float>(std::atof(body.c_str() + pos));
    return true;
}

bool extract_json_bool(const std::string& body, const std::string& key, bool& out) {
    size_t pos = 0;
    if (!find_json_field(body, key, pos)) return false;
    if (body.compare(pos, 4, "true") == 0) { out = true; return true; }
    if (body.compare(pos, 5, "false") == 0) { out = false; return true; }
    return false;
}

std::vector<sd_gpu::ChatMessage> extract_chat_messages(const std::string& body) {
    std::vector<sd_gpu::ChatMessage> msgs;
    size_t pos = 0;
    if (!find_json_field(body, "messages", pos)) return msgs;
    if (pos >= body.size() || body[pos] != '[') return msgs;
    ++pos;
    while (pos < body.size()) {
        skip_ws(body, pos);
        if (pos >= body.size() || body[pos] == ']') break;
        if (body[pos] == ',') { ++pos; continue; }
        if (body[pos] != '{') break;
        // Extract one message object {...} respecting quotes
        const size_t obj_beg = pos;
        int depth = 0;
        bool in_str = false;
        while (pos < body.size()) {
            const char c = body[pos++];
            if (c == '\\' && in_str) { if (pos < body.size()) ++pos; continue; }
            if (c == '\"') in_str = !in_str;
            else if (!in_str) {
                if (c == '{') ++depth;
                else if (c == '}') { if (--depth == 0) break; }
            }
        }
        const std::string obj = body.substr(obj_beg, pos - obj_beg);
        sd_gpu::ChatMessage m;
        extract_json_str(obj, "role", m.role);
        extract_json_str(obj, "content", m.content);
        if (!m.role.empty()) msgs.push_back(std::move(m));
    }
    return msgs;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void send_http_json(int fd, int status, const std::string& json) {
    std::ostringstream oss;
    const char* reason = (status == 200) ? " OK" : (status == 404 ? " Not Found" : (status == 500 ? " Internal Server Error" : " Bad Request"));
    oss << "HTTP/1.1 " << status << reason << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << json.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json;
    const std::string resp = oss.str();
    send_all(fd, resp.data(), resp.size());
}

// Incomplete UTF-8 bytes helper (so SSE chunks never split mid-multibyte char)
size_t valid_utf8_prefix_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    // Check last 1..3 bytes for an incomplete UTF-8 lead sequence
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0xC0u) == 0x80u) continue;  // continuation byte
        size_t expected = 1;
        if ((c & 0x80u) == 0x00u) expected = 1;
        else if ((c & 0xE0u) == 0xC0u) expected = 2;
        else if ((c & 0xF0u) == 0xE0u) expected = 3;
        else if ((c & 0xF8u) == 0xF0u) expected = 4;
        if (back < expected) return n - back;
        return n;
    }
    return n;
}

int32_t sample_token_from_logits(const std::vector<float>& logits, float temperature, float top_p, std::mt19937& rng) {
    if (temperature <= 1e-4f) {
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    // Top-40 + top_p nucleus temperature sampling
    const int kTopK = 40;
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(kTopK + 1);
    for (size_t i = 0; i < logits.size(); ++i) {
        const float v = logits[i];
        if (static_cast<int>(top.size()) < kTopK) {
            top.emplace_back(v, static_cast<int32_t>(i));
            if (static_cast<int>(top.size()) == kTopK) {
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            }
        } else if (v > top.back().first) {
            top.back() = {v, static_cast<int32_t>(i)};
            for (int j = kTopK - 1; j > 0 && top[j].first > top[j - 1].first; --j) {
                std::swap(top[j], top[j - 1]);
            }
        }
    }
    if (static_cast<int>(top.size()) < kTopK) {
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    const float mx = top[0].first;
    std::vector<double> probs(top.size());
    double sum = 0.0;
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp((static_cast<double>(top[i].first) - static_cast<double>(mx)) / static_cast<double>(temperature));
        sum += probs[i];
    }
    size_t keep = top.size();
    double keep_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0) {
        const double cutoff = static_cast<double>(top_p) * sum;
        double cum = 0.0;
        keep = 0;
        for (size_t i = 0; i < top.size(); ++i) {
            cum += probs[i];
            ++keep;
            if (cum >= cutoff) break;
        }
        keep_sum = cum;
    }
    std::uniform_real_distribution<double> dist(0.0, keep_sum);
    double r = dist(rng);
    for (size_t i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.0) return top[i].second;
    }
    return top[0].second;
}

volatile sig_atomic_t g_stop = 0;
void handle_sig(int) { g_stop = 1; }

}  // namespace

int main(int argc, char** argv) {
    struct sigaction sa{};
    sa.sa_handler = handle_sig;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // SA_RESTART なし: SIGTERM/SIGINT で accept() を即座に中断
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);

    sd_gpu::Ds41EngineOptions opts;
    opts.engram_mode = sd_gpu::parse_engram_mode_from_env();
    std::string dspark_path;
    std::string eb64_dir;
    std::string bind_host = "0.0.0.0";
    std::string model_alias = "DeepSeek-V4.1-Flash-552B-V9-TIEQ1";
    int port = 18445;
    int draft_n_max = 5;
    int draft_n_min = 1;
    float draft_p_min = 0.50f;
    float harq_thresh = 0.0f;  // Pass-1 Top-1 確率がこれ未満ならローカル SSD Stage-2 差分で HARQ 補正 (0=OFF, 1.01=常時2段)
    bool  crossword_num = false;      // 数字・演算・記号スパン中心に Batch-Union TXDR-TIEQ1 厳密 Crossword 検証
    int   cw_board_max = 12;          // Numeric Crossword の最大盤面トークン数 (1..32)
    float cw_relax_margin = 2.0f;     // 盤面内の非数字トークンに対する R689 緩和マージン (数字/演算/EOG は常に厳密 Top-1)
    bool  crossword_full = false;     // 全盤面・確率許容型フル Crossword (数字は厳密 Top-1、一般語は p_draft/p_top1 >= cw_soft_ratio)
    float cw_soft_ratio  = 0.20f;     // 確率許容型フル Crossword の許容比 (0.20 => log-gap <= 1.609)
    float kl_perturb_thresh = 0.0f;   // 後半層変調 KL(P_Q || P_Q') > thresh で HARQ 発火 (0=OFF)
    int   kl_start_layer    = 30;     // 量子化変調の開始層 (既定 L30-39 = 後半10層のみ, 追加RAM 0 GiB)
    bool  corr_automaton    = false;  // パラメータゼロ補正オートマトン (PM6_Sim 位相変調 -> TXDR-TIEQ1)
    int   corr_pm_mode      = 6;      // 既定: mode=6 (FWHT-64 入出力共役位相相似回転 R_{-theta} o MoE o R_{+theta})
    float corr_pm_angle_rad = 0.45f;  // 既定位相回転角 [rad] (Sub1152 縮退行列と併用で適合率 50%・再現率 48%・定家単発捕獲)
    bool  corr_pm_conjugate = false;  // true で +/-theta 共役位相ペア 2 回照合
    int   corr_pm_sub_ff    = 1152;   // 縮退行列プローブ有効ニューロン数 (既定: 1152=1/2縮退, 0=全2304, 576=1/4縮退)
    int   corr_batch_max    = 1;      // 複数トークン一括 TXDR バッチ長 (既定1=単発+Pass1先読み最速; >1=実験用Batch-Union)
    bool  corr_ooo_async    = false;  // 単一リクエスト非同期 OoO TXDR 検証 (opt-in: --corr-ooo, 先行 TIEQ1 + 裏 40 層 TXDR + 不一致時ロールバック)
    // 非同期 OoO 検証ウィンドウの最大先行トークン数 (kCompStateRingSlots=64 と kRawKvRingSlots-SWA=128 未満を厳守)
    // 直前に不一致ロールバックが起きた直後 (corr_hyst=1) は連続訂正クラスタによる無駄打ちを防ぐため 8 トークンへ自動縮小。
    constexpr int kCorrOooMaxSpecWindowTokens  = 48;
    constexpr int kCorrOooHystSpecWindowTokens = 8;
    bool use_dspark = true;
    int max_parallel = 2;
    std::string automaton_matrix_path;
    std::string early_la_path;
    float early_la_thresh = 0.72f;

    auto require_arg = [&](int& idx, const char* flag_name) -> const char* {
        if (idx + 1 >= argc) {
            std::fprintf(stderr, "[sd_server] ERROR: option '%s' requires a value.\n", flag_name);
            std::exit(2);
        }
        return argv[++idx];
    };

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf(
                "Usage: %s --gguf-dir <dir> --pack-dir <dir> [options]\n"
                "Required:\n"
                "  --gguf-dir <dir>       Directory containing DS41 GGUF shards (dense + tokenizer + engram)\n"
                "  --pack-dir <dir>       Directory containing Pure TIEQ1 1.531 bpw pack (hot-00..39.bin)\n"
                "Optional:\n"
                "  --eb64-dir <dir>       Optional separate Rank-64 Eigen-Bypass EB64 pack directory\n"
                "  --delta-dir <dir|url>  TXDR-TIEQ1 bit-exact residual pack directory or tcp://<host>:<port>\n"
                "  --corr-automaton       Enable zero-parameter PM6_Sim phase-modulation error-correction automaton\n"
                "  --pm-mode <N>          Phase-modulation mode (default: 6 = FWHT-64 unitary similarity rotation)\n"
                "  --pm-angle <rad>       Phase rotation angle in radians (default: 0.45)\n"
                "  --pm-sub-ff <N>        Reduced-matrix probe width (default: 1152 = 1/2 submatrix; 0 = full 2304)\n"
                "  --pm-conj              Enable conjugate +/-theta double-probe verification\n"
                "  --kl-layer <0..39>     Start layer for PM6_Sim probe (default: 30)\n"
                "  --delta-layers <spec>  Restrict TXDR correction layers, e.g. 0-39 or 10-29\n"
                "  --corr-batch <1..16>   Batch-TXDR verify width (default: 1; >1 experimental)\n"
                "  --corr-ooo             Enable single-request deferred async OoO TXDR verify + rollback (opt-in)\n"
                "  --harq-thresh <F>      Confidence-threshold 2-stage TXDR HARQ (0 = OFF)\n"
                "  --crossword-num        Enable numeric-span Batch-Union TXDR Crossword verification\n"
                "  --crossword-full       Enable full-sequence soft-accept TXDR Crossword verification\n"
                "  --dspark <file>        Optional DSpark speculative drafter GGUF (Q2_K / MXFP4 / Q8_0)\n"
                "  --no-dspark            Disable speculative drafting\n"
                "  --draft-n-max <N>      Max speculative draft tokens per round (default: 5)\n"
                "  --draft-p-min <F>      Min confidence threshold for draft continuation (default: 0.50)\n"
                "  --host <ip>            Bind IPv4 address (default: 0.0.0.0)\n"
                "  --port <N>             HTTP listen port (default: 18445)\n"
                "  --alias <name>         Model ID advertised on /v1/models\n"
                "  --cache-gb <G>         TIEQ1 RAM budget in GiB (98.0 = 100%% resident on 128 GB GB10)\n"
                "  --max-ctx <N>          Max context length in tokens up to 1048576 (default: 16384)\n"
                "  --parallel <1..16>     Max concurrent slots (default: 2)\n",
                argv[0]);
            return 0;
        }
        else if (std::strcmp(argv[i], "--host") == 0) bind_host = require_arg(i, "--host");
        else if (std::strcmp(argv[i], "--port") == 0) port = std::atoi(require_arg(i, "--port"));
        else if (std::strcmp(argv[i], "--alias") == 0) model_alias = require_arg(i, "--alias");
        else if (std::strcmp(argv[i], "--gguf-dir") == 0) opts.gguf_dir = require_arg(i, "--gguf-dir");
        else if (std::strcmp(argv[i], "--eb64-dir") == 0) eb64_dir = require_arg(i, "--eb64-dir");
        else if (std::strcmp(argv[i], "--cache-gb") == 0) opts.tieq_cache_gib = std::atof(require_arg(i, "--cache-gb"));
        else if (std::strcmp(argv[i], "--tieq-dir") == 0 || std::strcmp(argv[i], "--pack-dir") == 0) opts.tieq_pack_dir = require_arg(i, argv[i]);
        else if (std::strcmp(argv[i], "--dspark") == 0) dspark_path = require_arg(i, "--dspark");
        else if (std::strcmp(argv[i], "--no-dspark") == 0) use_dspark = false;
        else if (std::strcmp(argv[i], "--draft-n-max") == 0) draft_n_max = std::max(1, std::atoi(require_arg(i, "--draft-n-max")));
        else if (std::strcmp(argv[i], "--draft-p-min") == 0) draft_p_min = static_cast<float>(std::atof(require_arg(i, "--draft-p-min")));
        else if (std::strcmp(argv[i], "--delta-dir") == 0) opts.tieq_delta_dir = require_arg(i, "--delta-dir");
        else if (std::strcmp(argv[i], "--delta-cache-gb") == 0) opts.tieq_delta_cache_gib = std::atof(require_arg(i, "--delta-cache-gb"));
        else if (std::strcmp(argv[i], "--harq-thresh") == 0) harq_thresh = static_cast<float>(std::atof(require_arg(i, "--harq-thresh")));
        else if (std::strcmp(argv[i], "--crossword-num") == 0) crossword_num = true;
        else if (std::strcmp(argv[i], "--crossword-board") == 0) cw_board_max = std::max(1, std::min(32, std::atoi(require_arg(i, "--crossword-board"))));
        else if (std::strcmp(argv[i], "--crossword-relax-margin") == 0) cw_relax_margin = static_cast<float>(std::atof(require_arg(i, "--crossword-relax-margin")));
        else if (std::strcmp(argv[i], "--crossword-full") == 0) crossword_full = true;
        else if (std::strcmp(argv[i], "--crossword-soft-ratio") == 0) cw_soft_ratio = static_cast<float>(std::atof(require_arg(i, "--crossword-soft-ratio")));
        else if (std::strcmp(argv[i], "--kl-perturb") == 0) kl_perturb_thresh = static_cast<float>(std::atof(require_arg(i, "--kl-perturb")));
        else if (std::strcmp(argv[i], "--kl-layer") == 0) kl_start_layer = std::max(0, std::min(39, std::atoi(require_arg(i, "--kl-layer"))));
        else if (std::strcmp(argv[i], "--corr-automaton") == 0) corr_automaton = true;
        else if (std::strcmp(argv[i], "--pm-mode") == 0) corr_pm_mode = std::atoi(require_arg(i, "--pm-mode"));
        else if (std::strcmp(argv[i], "--pm-angle") == 0) corr_pm_angle_rad = static_cast<float>(std::atof(require_arg(i, "--pm-angle")));
        else if (std::strcmp(argv[i], "--pm-conj") == 0) corr_pm_conjugate = true;
        else if (std::strcmp(argv[i], "--pm-sub-ff") == 0) corr_pm_sub_ff = std::max(0, std::min(2304, std::atoi(require_arg(i, "--pm-sub-ff"))));
        else if (std::strcmp(argv[i], "--corr-batch") == 0) corr_batch_max = std::max(1, std::min(16, std::atoi(require_arg(i, "--corr-batch"))));
        else if (std::strcmp(argv[i], "--corr-ooo") == 0) corr_ooo_async = true;
        else if (std::strcmp(argv[i], "--2stage-paired") == 0) opts.two_stage_paired = true;
        else if (std::strcmp(argv[i], "--delta-layers") == 0) {
            std::string spec(require_arg(i, "--delta-layers"));
            uint64_t mask = 0;
            size_t pos = 0;
            while (pos < spec.size()) {
                size_t comma = spec.find(44, pos);
                std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
                size_t dash = tok.find(45);
                if (dash != std::string::npos) {
                    int a = std::atoi(tok.substr(0, dash).c_str());
                    int b = std::atoi(tok.substr(dash + 1).c_str());
                    for (int l = std::max(0, a); l <= std::min(39, b); ++l) mask |= (1ull << l);
                } else if (!tok.empty()) {
                    int l = std::atoi(tok.c_str());
                    if (l >= 0 && l < 40) mask |= (1ull << l);
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            opts.tieq_delta_layer_mask = mask;
            opts.tieq_delta_always_on  = (mask != 0);
        }
        else if (std::strcmp(argv[i], "--automaton-matrix") == 0) automaton_matrix_path = require_arg(i, "--automaton-matrix");
        else if (std::strcmp(argv[i], "--early-la") == 0) early_la_path = require_arg(i, "--early-la");
        else if (std::strcmp(argv[i], "--early-la-thresh") == 0) early_la_thresh = static_cast<float>(std::atof(require_arg(i, "--early-la-thresh")));
        else if (std::strcmp(argv[i], "--max-ctx") == 0) opts.max_ctx = std::max(64, std::atoi(require_arg(i, "--max-ctx")));
        else if (std::strcmp(argv[i], "--hot-manifest") == 0) {
            opts.hot_manifest_path = require_arg(i, "--hot-manifest");
        }
        else if (std::strcmp(argv[i], "--parallel") == 0) {
            max_parallel = std::max(1, std::min(sd_gpu::kTieqMaxOooSlots, std::atoi(require_arg(i, "--parallel"))));
            opts.max_parallel = max_parallel;
        }
        else {
            std::fprintf(stderr,
                "[sd_server] ERROR: unknown option: %s\n"
                "Run '%s --help' for usage.\n",
                argv[i], argv[0]);
            return 2;
        }
    }

    if (!eb64_dir.empty()) {
        ::setenv("SD_EIGEN_BYPASS_DIR", eb64_dir.c_str(), 1);
    }

    if (opts.gguf_dir.empty() || opts.tieq_pack_dir.empty()) {
        std::fprintf(stderr,
            "[sd_server] ERROR: --gguf-dir and --pack-dir are required.\n"
            "Run '%s --help' for usage.\n",
            argv[0]);
        return 2;
    }
    if (dspark_path.empty()) {
        use_dspark = false;
    }
    if (corr_automaton) opts.tieq_delta_always_on = false;

    sd_gpu::Ds41BpeTokenizer tokenizer;
    if (!tokenizer.load_from_gguf(opts.gguf_dir)) {
        std::fprintf(stderr, "[sd_server] FATAL: tokenizer init failed\n");
        return 1;
    }

    sd_gpu::Ds41GpuModel model;
    if (!model.init(opts)) {
        std::fprintf(stderr, "[sd_server] FATAL: target model init failed\n");
        return 1;
    }

    if (!early_la_path.empty()) {
        if (model.moe_mut().load_early_lookahead(early_la_path, early_la_thresh) &&
            !model.moe().is_all_resident()) {
            model.set_layer_trace_hooks(
                [&model](int il, int m_cur, const float* d_x_f32, cudaStream_t st) {
                    model.moe_mut().run_early_lookahead_at_layer(il, d_x_f32, m_cur, st);
                },
                nullptr);
        }
    }

    sd_gpu::Ds41DsparkDrafter drafter;
    if (use_dspark) {
        if (!drafter.init(dspark_path, model)) {
            std::fprintf(stderr, "[sd_server] WARN: DSpark init failed, falling back to tc=1\n");
            use_dspark = false;
        }
    }

    const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) { std::perror("socket"); return 1; }
    int opt = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    if (bind_host == "0.0.0.0" || bind_host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[sd_server] ERROR: invalid --host IPv4 address: %s\n", bind_host.c_str());
        ::close(listen_fd);
        return 2;
    }
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        return 1;
    }
    if (::listen(listen_fd, 16) < 0) {
        std::perror("listen");
        return 1;
    }

    bool cross_batch = true;
    if (const char* e = std::getenv("SD_GPU_CROSS_BATCH")) {
        cross_batch = (std::atoi(e) != 0);
    }
    bool cont_draft_ooo = true;
    if (const char* e = std::getenv("SD_GPU_CONT_DRAFT_OOO")) {
        cont_draft_ooo = (std::atoi(e) != 0);
    }
    bool use_matrix_auto = true;
    if (const char* e = std::getenv("SD_GPU_MATRIX_AUTOMATON")) {
        use_matrix_auto = (std::atoi(e) != 0);
    }
    bool matrix_auto_learn = true;
    if (const char* e = std::getenv("SD_GPU_AUTOMATON_LEARN")) {
        matrix_auto_learn = (std::atoi(e) != 0);
    }
    float matrix_auto_beta = 0.03f;
    if (const char* e = std::getenv("SD_GPU_AUTOMATON_BETA")) {
        matrix_auto_beta = static_cast<float>(std::atof(e));
    }
    sd_gpu::MatrixAutomatonPolicy matrix_auto;
    matrix_auto.set_learning(matrix_auto_learn, 0.04f, matrix_auto_beta, 0.002f);
    bool matrix_loaded = false;
    if (!automaton_matrix_path.empty()) {
        matrix_loaded = matrix_auto.load_matrix(automaton_matrix_path);
    }
    if (corr_automaton && model.moe().has_delta()) {
        model.set_tail_capture_layer(kl_start_layer);
        std::printf("[sd_server] ZERO-PARAM PHASE-MODULATION AUTOMATON v5 ENABLED: L%02d-39 mode=%d angle=%.2frad conj=%s sub_ff=%d corr_batch=%d corr_ooo=%s -> TXDR-TIEQ1 (0 GiB extra RAM, 0 prob thresholds!)\n",
                    kl_start_layer, corr_pm_mode, corr_pm_angle_rad, corr_pm_conjugate ? "ON(+-)" : "OFF(1x)",
                    corr_pm_sub_ff > 0 ? corr_pm_sub_ff : 2304, corr_batch_max, corr_ooo_async ? "ON(6-bank)" : "OFF");
    }
    if (kl_perturb_thresh > 0.0f && model.moe().has_delta()) {
        model.set_tail_capture_layer(kl_start_layer);
        std::printf("[sd_server] KL-PERTURB MONITOR ENABLED: L%02d-39 Tier-0 drop | kl_thresh=%.3f (0 GiB extra RAM!)\n", kl_start_layer, kl_perturb_thresh);
    }
    if (crossword_full && model.moe().has_delta()) {
        std::printf("[sd_server] SOFT-ACCEPT FULL CROSSWORD ENABLED: board=%d soft_ratio=%.2f (digits strict Top-1!)\n", cw_board_max, cw_soft_ratio);
    }
    std::printf("[sd_server] LISTENING on %s:%d | alias=%s | dspark=%s (n_max=%d p_min=%.2f) | parallel=%d%s | cont_draft_ooo=%s | matrix_auto=%s(learn=%s,loaded=%s)\n",
                bind_host.c_str(), port, model_alias.c_str(), use_dspark ? "ON" : "OFF", draft_n_max, draft_p_min,
                max_parallel, (max_parallel >= 2 ? " (OoO-Layer)" : ""),
                cont_draft_ooo ? "ON" : "OFF",
                use_matrix_auto ? "ON" : "OFF",
                matrix_auto_learn ? "ON" : "OFF",
                matrix_loaded ? "YES" : "NO");
    std::fflush(stdout);

    struct PendingReq {
        int cfd = -1;
        bool is_chat = false;
        bool do_stream = false;
        bool active_dspark = false;
        bool req_sync_miss = false;
        bool req_no_evict = false;
        bool is_verify_surprisal = false;
        std::vector<int32_t> draft_ids;
        int max_tokens = 4096;
        float temperature = 0.0f;
        float top_p = 1.0f;
        bool enable_thinking = false;
        int seed = 42;
        std::vector<int32_t> prompt_ids;
    };

    enum class SlotStage { kPrefill, kDecode };
    struct ActiveSlot {
        int slot_id = 0;
        PendingReq req;
        SlotStage stage = SlotStage::kPrefill;
        int n_prompt = 0;
        int snap_target = 0;
        int reused_len = 0;
        int pf_off = 0;
        int dspark_inj_start = 0;
        bool snap_saved = false;
        bool thinking_tag_emitted = false;

        int32_t id_last = 0;
        int pos0 = 0;
        std::mt19937 rng{42};
        std::string full_text;
        std::string pending_utf8;
        std::string finish_reason = "length";
        bool client_gone = false;
        int n_gen = 0;
        int n_rounds = 0;
        int n_harq_checked = 0;
        int n_harq_flipped = 0;
        double total_harq_ms = 0.0;
        int n_cw_boards = 0;
        int n_cw_tokens = 0;
        int n_cw_flipped = 0;
        double total_cw_ms = 0.0;
        int n_kl_checked = 0;
        int n_kl_triggered = 0;
        double total_kl_ms = 0.0;
        int corr_hyst = 0; // オートマトン履歴状態: 1 = 直前に真の誤り訂正発生 (次ラウンドも PROBE 警戒)
        int n_draft_proposed = 0;
        int n_draft_accepted = 0;
        int ooo_switches = 0;

        // 単一リクエスト遅延 OoO TXDR 検証バッファ (--corr-ooo 有効時のみ使用)
        // 不変条件:
        //   - ooo_buf は未送信の先行 TIEQ1 予測列。sl.pos0 == ooo_win_pos0 + ooo_buf.size() を常に維持する。
        //   - ooo_triggers 先頭は model.is_async_txdr_active() で現在非同期検証中の発火点。
        struct DeferredTriggerEntry {
            int     pos      = 0;  // 検証対象 KV 位置 [tokens]
            int32_t in_tok   = 0;  // モデル入力トークン ID
            int32_t cand_tok = 0;  // TIEQ1 予測候補トークン ID
            int     buf_idx  = 0;  // ooo_buf 内インデックス
            std::vector<int32_t> pass1_hints;
        };
        int ooo_win_pos0 = 0;
        std::vector<int32_t> ooo_buf;
        bool ooo_buf_hit_eog = false;
        std::deque<DeferredTriggerEntry> ooo_triggers;
        int n_ooo_async_matched = 0;
        int n_ooo_async_flipped = 0;
        int n_ooo_spec_saved_toks = 0;

        std::chrono::steady_clock::time_point t_req0{};
        std::chrono::steady_clock::time_point t_dec0{};
        double prompt_ms = 0.0;
        double total_draft_ms = 0.0;
        double total_verify_ms = 0.0;

        uint64_t hit0 = 0, miss0 = 0, la_hit0 = 0, la_sub0 = 0, trim0 = 0, trim_save0 = 0;
        double io_ms0 = 0.0, eg_ms0 = 0.0;
    };

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<PendingReq> pending_q;
    std::mutex tok_mu;

    // 非ブロッキング HTTP 受付スレッド（ヘルスチェック / models / tokenize を即時応答し、生成要求をキューへ投入）
    std::thread accept_thr([&]() {
    while (!g_stop) {
        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        const int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &clilen);
        if (cfd < 0) continue;
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        std::string req;
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, static_cast<size_t>(n));
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    const std::string hdrs = req.substr(0, header_end);
                    size_t clp = hdrs.find("Content-Length:");
                    if (clp == std::string::npos) clp = hdrs.find("content-length:");
                    if (clp != std::string::npos) {
                        content_len = static_cast<size_t>(std::atoll(hdrs.c_str() + clp + 15));
                    }
                }
            }
            if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) {
                break;
            }
        }
        if (header_end == std::string::npos) { ::close(cfd); continue; }

        const size_t sp1 = req.find(' ');
        const size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) { ::close(cfd); continue; }
        const std::string method = req.substr(0, sp1);
        const std::string path   = req.substr(sp1 + 1, sp2 - sp1 - 1);
        const std::string body   = req.substr(header_end + 4, content_len);

        if (method == "OPTIONS") {
            const std::string cors =
                "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
            send_all(cfd, cors.data(), cors.size());
            ::close(cfd);
            continue;
        }
        if (path == "/health") {
            send_http_json(cfd, 200, "{\"status\":\"ok\"}");
            ::close(cfd);
            continue;
        }
        if (path == "/v1/models" || path == "/models") {
            const std::string j =
                "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_alias) +
                "\",\"object\":\"model\",\"owned_by\":\"synapse-direct-gpu\"}]}";
            send_http_json(cfd, 200, j);
            ::close(cfd);
            continue;
        }
        if (path == "/tokenize") {
            std::string txt;
            if (!extract_json_str(body, "content", txt)) {
                extract_json_str(body, "prompt", txt);
            }
            std::vector<int32_t> ids;
            {
                std::lock_guard<std::mutex> tlk(tok_mu);
                ids = tokenizer.encode(txt, false);
            }
            std::ostringstream oss;
            oss << "{\"tokens\":[";
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i > 0) oss << ',';
                oss << ids[i];
            }
            oss << "]}";
            send_http_json(cfd, 200, oss.str());
            ::close(cfd);
            continue;
        }

        if (path == "/v1/verify_surprisal") {
            std::string prompt_txt, draft_txt;
            extract_json_str(body, "prompt", prompt_txt);
            extract_json_str(body, "draft", draft_txt);
            bool use_chat_fmt = false;
            extract_json_bool(body, "is_chat", use_chat_fmt);
            PendingReq pr;
            pr.cfd = cfd;
            pr.is_verify_surprisal = true;
            if (use_chat_fmt) {
                std::vector<sd_gpu::ChatMessage> msgs;
                msgs.push_back({"user", prompt_txt});
                prompt_txt = tokenizer.format_chat(msgs, true);
            } else if (prompt_txt.find("<｜begin▁of▁sentence｜>") == std::string::npos) {
                prompt_txt = "<｜begin▁of▁sentence｜>" + prompt_txt;
            }
            {
                std::lock_guard<std::mutex> tlk(tok_mu);
                pr.prompt_ids = tokenizer.encode(prompt_txt, false);
                pr.draft_ids  = tokenizer.encode(draft_txt, false);
            }
            if (pr.prompt_ids.empty() || pr.draft_ids.empty()) {
                send_http_json(cfd, 400, "{\"error\":\"empty prompt or draft\"}");
                ::close(cfd);
                continue;
            }
            {
                std::lock_guard<std::mutex> qlk(q_mu);
                pending_q.push_back(std::move(pr));
            }
            q_cv.notify_one();
            continue;
        }

        const bool is_chat = (path == "/v1/chat/completions" || path == "/chat/completions");
        const bool is_comp = (path == "/v1/completions" || path == "/completions");
        if (!is_chat && !is_comp) {
            send_http_json(cfd, 404, "{\"error\":\"not found\"}");
            ::close(cfd);
            continue;
        }

        PendingReq pr;
        pr.cfd = cfd;
        pr.is_chat = is_chat;
        if (!extract_json_int(body, "max_tokens", pr.max_tokens)) {
            extract_json_int(body, "max_completion_tokens", pr.max_tokens);
        }
        if (pr.max_tokens <= 0) pr.max_tokens = 4096;
        extract_json_float(body, "temperature", pr.temperature);
        extract_json_float(body, "top_p", pr.top_p);
        extract_json_bool(body, "stream", pr.do_stream);
        extract_json_int(body, "seed", pr.seed);
        // DeepSeek-V4.1 思考モード制御: reasoning_effort ("low"/"medium"/"high"/"max"等),
        // enable_thinking / thinking / thinking_mode に対応（未指定時は高速な非思考モード維持）
        {
            std::string re_str;
            if (extract_json_str(body, "reasoning_effort", re_str) && !re_str.empty()) {
                pr.enable_thinking = (re_str != "none");
            }
            std::string tm_str;
            if (extract_json_str(body, "thinking_mode", tm_str)) {
                if (tm_str == "thinking") pr.enable_thinking = true;
                else if (tm_str == "chat") pr.enable_thinking = false;
            }
            bool tb = false;
            if (extract_json_bool(body, "thinking", tb)) pr.enable_thinking = tb;
            if (extract_json_bool(body, "enable_thinking", tb)) pr.enable_thinking = tb;
        }
        bool req_no_dspark = false;
        extract_json_bool(body, "no_dspark", req_no_dspark);
        extract_json_bool(body, "sync_miss", pr.req_sync_miss);
        extract_json_bool(body, "no_evict", pr.req_no_evict);
        pr.active_dspark = use_dspark && !req_no_dspark;

        std::string prompt_text;
        if (is_chat) {
            const auto msgs = extract_chat_messages(body);
            prompt_text = tokenizer.format_chat(msgs, true, pr.enable_thinking);
        } else {
            extract_json_str(body, "prompt", prompt_text);
            if (prompt_text.find("<｜begin▁of▁sentence｜>") == std::string::npos) {
                prompt_text = "<｜begin▁of▁sentence｜>" + prompt_text;
            }
        }

        {
            std::lock_guard<std::mutex> tlk(tok_mu);
            pr.prompt_ids = tokenizer.encode(prompt_text, false);
        }
        if (pr.prompt_ids.empty()) pr.prompt_ids.push_back(tokenizer.bos_id());
        if (static_cast<int>(pr.prompt_ids.size()) >= opts.max_ctx - 16) {
            pr.prompt_ids.resize(static_cast<size_t>(opts.max_ctx - 16));
        }

        {
            std::lock_guard<std::mutex> qlk(q_mu);
            pending_q.push_back(std::move(pr));
        }
        q_cv.notify_one();
    }
    });





    auto is_stop_tok = [&](const ActiveSlot& sl, int32_t tok_id) -> bool {
        return sl.req.is_chat ? tokenizer.is_chat_stop(tok_id) : tokenizer.is_eog(tok_id);
    };

    auto emit_raw_str = [&](ActiveSlot& sl, const std::string& piece) {
        if (piece.empty()) return;
        sl.full_text += piece;
        if (!sl.req.do_stream) return;
        sl.pending_utf8 += piece;
        const size_t ok_len = valid_utf8_prefix_len(sl.pending_utf8);
        if (ok_len == 0) return;
        const std::string to_send = sl.pending_utf8.substr(0, ok_len);
        sl.pending_utf8.erase(0, ok_len);
        std::string chunk_json;
        if (sl.req.is_chat) {
            chunk_json = "data: {\"id\":\"sd-1\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                         json_escape(model_alias) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                         json_escape(to_send) + "\"},\"finish_reason\":null}]}\n\n";
        } else {
            chunk_json = "data: {\"id\":\"sd-1\",\"object\":\"text_completion\",\"model\":\"" +
                         json_escape(model_alias) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                         json_escape(to_send) + "\",\"finish_reason\":null}]}\n\n";
        }
        if (!send_all(sl.req.cfd, chunk_json.data(), chunk_json.size())) {
            sl.client_gone = true;
            sl.finish_reason = "stop";
        }
    };

    auto emit_piece = [&](ActiveSlot& sl, int32_t tok_id) {
        if (sl.req.is_chat && sl.req.enable_thinking && !sl.thinking_tag_emitted) {
            sl.thinking_tag_emitted = true;
            emit_raw_str(sl, "<think>");
        }
        emit_raw_str(sl, tokenizer.decode_token(tok_id, true));
    };

    auto finalize_slot = [&](std::unique_ptr<ActiveSlot>& sl_ptr) {
        ActiveSlot& sl = *sl_ptr;
        if (model.is_async_txdr_active() && model.async_txdr_slot() == sl.slot_id) {
            model.cancel_async_txdr_verify();
        }
        sl.ooo_buf.clear();
        sl.ooo_triggers.clear();
        sl.ooo_buf_hit_eog = false;
        const auto t_dec_end = std::chrono::steady_clock::now();
        const double decode_ms = (sl.n_rounds > 0 || sl.n_gen > 1)
            ? std::chrono::duration<double, std::milli>(t_dec_end - sl.t_dec0).count()
            : 0.0;
        const double pred_tps   = (decode_ms > 0.0 && sl.n_gen > 1) ? ((sl.n_gen - 1) * 1000.0 / decode_ms) : 0.0;
        const double prompt_tps = (sl.prompt_ms > 0.0) ? (sl.n_prompt * 1000.0 / sl.prompt_ms) : 0.0;
        const double mean_len   = (sl.n_rounds > 0) ? (static_cast<double>(sl.n_gen) / sl.n_rounds) : 1.0;

        const uint64_t d_hit    = model.moe().total_hit_exps() - sl.hit0;
        const uint64_t d_miss   = model.moe().total_miss_exps() - sl.miss0;
        const uint64_t d_la_hit = model.moe().total_la_hits() - sl.la_hit0;
        const uint64_t d_la_sub = model.moe().total_la_submitted() - sl.la_sub0;
        const uint64_t d_trim   = model.moe().stat_trim_events() - sl.trim0;
        const uint64_t d_tsave  = model.moe().stat_trim_saved_misses() - sl.trim_save0;
        const double d_io_ms    = model.moe().stat_miss_io_ms() - sl.io_ms0;
        const double d_eg_ms    = model.engram().wait_io_ms() - sl.eg_ms0;

        std::printf("[REQ s%d] %s prompt=%d (reused=%d, %.1f ms, %.1f t/s) gen=%d (%.1f ms, %.2f t/s) rounds=%d mean=%.2f acc=%d/%d dft=%.1fms vrf=%.1fms io=%.1fms eg=%.1fms hit=%llu/%llu la=%llu/%llu ela=%llu/%llu trim=%llu(save=%llu) ooo_sw=%d harq=%d/%d(%.1fms) kl=%d/%d(%.1fms) cw=%d/%d/%db(%.1fms) ooo_txdr=%d/%d(saved=%d)\n",
                    sl.slot_id, sl.req.is_chat ? "chat" : "comp", sl.n_prompt, sl.reused_len, sl.prompt_ms, prompt_tps,
                    sl.n_gen, decode_ms, pred_tps, sl.n_rounds, mean_len,
                    sl.n_draft_accepted, sl.n_draft_proposed,
                    (sl.n_rounds > 0 ? sl.total_draft_ms / sl.n_rounds : 0.0),
                    (sl.n_rounds > 0 ? sl.total_verify_ms / sl.n_rounds : 0.0),
                    (sl.n_rounds > 0 ? d_io_ms / sl.n_rounds : 0.0),
                    (sl.n_rounds > 0 ? d_eg_ms / sl.n_rounds : 0.0),
                    static_cast<unsigned long long>(d_hit),
                    static_cast<unsigned long long>(d_hit + d_miss),
                    static_cast<unsigned long long>(d_la_hit),
                    static_cast<unsigned long long>(d_la_sub),
                    static_cast<unsigned long long>(model.moe().total_early_la_hits()),
                    static_cast<unsigned long long>(model.moe().total_early_la_submitted()),
                    static_cast<unsigned long long>(d_trim),
                    static_cast<unsigned long long>(d_tsave),
                    sl.ooo_switches, sl.n_harq_flipped, sl.n_harq_checked, sl.total_harq_ms, sl.n_kl_triggered, sl.n_kl_checked, sl.total_kl_ms, sl.n_cw_flipped, sl.n_cw_tokens, sl.n_cw_boards, sl.total_cw_ms,
                    sl.n_ooo_async_matched, sl.n_ooo_async_flipped, sl.n_ooo_spec_saved_toks);
        if (use_matrix_auto) {
            std::printf("%s\n", matrix_auto.format_summary().c_str());
            if (!automaton_matrix_path.empty()) {
                matrix_auto.save_matrix(automaton_matrix_path);
            }
        }
        std::fflush(stdout);

        if (sl.req.do_stream) {
            if (!sl.pending_utf8.empty()) {
                std::string flush_chunk;
                if (sl.req.is_chat) {
                    flush_chunk = "data: {\"id\":\"sd-1\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                                  json_escape(model_alias) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                                  json_escape(sl.pending_utf8) + "\"},\"finish_reason\":null}]}\n\n";
                } else {
                    flush_chunk = "data: {\"id\":\"sd-1\",\"object\":\"text_completion\",\"model\":\"" +
                                  json_escape(model_alias) + "\",\"choices\":[{\"index\":0,\"text\":\"" +
                                  json_escape(sl.pending_utf8) + "\"},\"finish_reason\":null}]}\n\n";
                }
                send_all(sl.req.cfd, flush_chunk.data(), flush_chunk.size());
                sl.pending_utf8.clear();
            }
            std::ostringstream tail;
            if (sl.req.is_chat) {
                tail << "data: {\"id\":\"sd-1\",\"object\":\"chat.completion.chunk\",\"model\":\""
                     << json_escape(model_alias) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                     << sl.finish_reason << "\"}],\"usage\":{\"prompt_tokens\":" << sl.n_prompt
                     << ",\"completion_tokens\":" << sl.n_gen << ",\"total_tokens\":" << (sl.n_prompt + sl.n_gen)
                     << "},\"timings\":{\"prompt_n\":" << sl.n_prompt << ",\"prompt_ms\":" << sl.prompt_ms
                     << ",\"prompt_per_second\":" << prompt_tps << ",\"predicted_n\":" << sl.n_gen
                     << ",\"predicted_ms\":" << decode_ms << ",\"predicted_per_second\":" << pred_tps << "}}\n\n"
                     << "data: [DONE]\n\n";
            } else {
                tail << "data: {\"id\":\"sd-1\",\"object\":\"text_completion\",\"model\":\""
                     << json_escape(model_alias) << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\""
                     << sl.finish_reason << "\"}],\"usage\":{\"prompt_tokens\":" << sl.n_prompt
                     << ",\"completion_tokens\":" << sl.n_gen << ",\"total_tokens\":" << (sl.n_prompt + sl.n_gen)
                     << "},\"timings\":{\"prompt_n\":" << sl.n_prompt << ",\"prompt_ms\":" << sl.prompt_ms
                     << ",\"prompt_per_second\":" << prompt_tps << ",\"predicted_n\":" << sl.n_gen
                     << ",\"predicted_ms\":" << decode_ms << ",\"predicted_per_second\":" << pred_tps << "}}\n\n"
                     << "data: [DONE]\n\n";
            }
            const std::string tstr = tail.str();
            send_all(sl.req.cfd, tstr.data(), tstr.size());
        } else {
            std::ostringstream resp;
            if (sl.req.is_chat) {
                resp << "{\"id\":\"sd-1\",\"object\":\"chat.completion\",\"model\":\""
                     << json_escape(model_alias) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                     << json_escape(sl.full_text) << "\"},\"finish_reason\":\"" << sl.finish_reason
                     << "\"}],\"usage\":{\"prompt_tokens\":" << sl.n_prompt
                     << ",\"completion_tokens\":" << sl.n_gen << ",\"total_tokens\":" << (sl.n_prompt + sl.n_gen)
                     << "},\"timings\":{\"prompt_n\":" << sl.n_prompt << ",\"prompt_ms\":" << sl.prompt_ms
                     << ",\"prompt_per_second\":" << prompt_tps << ",\"predicted_n\":" << sl.n_gen
                     << ",\"predicted_ms\":" << decode_ms << ",\"predicted_per_second\":" << pred_tps << "}}";
            } else {
                resp << "{\"id\":\"sd-1\",\"object\":\"text_completion\",\"model\":\""
                     << json_escape(model_alias) << "\",\"choices\":[{\"index\":0,\"text\":\""
                     << json_escape(sl.full_text) << "\",\"finish_reason\":\"" << sl.finish_reason
                     << "\"}],\"usage\":{\"prompt_tokens\":" << sl.n_prompt
                     << ",\"completion_tokens\":" << sl.n_gen << ",\"total_tokens\":" << (sl.n_prompt + sl.n_gen)
                     << "},\"timings\":{\"prompt_n\":" << sl.n_prompt << ",\"prompt_ms\":" << sl.prompt_ms
                     << ",\"prompt_per_second\":" << prompt_tps << ",\"predicted_n\":" << sl.n_gen
                     << ",\"predicted_ms\":" << decode_ms << ",\"predicted_per_second\":" << pred_tps << "}}";
            }
            send_http_json(sl.req.cfd, 200, resp.str());
        }
        ::close(sl.req.cfd);
        sl_ptr.reset();
    };

    auto pick_next_b1 = [&](ActiveSlot& sl, int logit_idx) -> int32_t {
        if (sl.req.temperature <= 1e-4f) return model.argmax_logit(logit_idx);
        std::vector<float> lg;
        model.copy_logits_to_host(logit_idx, lg);
        return sample_token_from_logits(lg, sl.req.temperature, sl.req.top_p, sl.rng);
    };

    auto eval_b1_top1_prob = [&](int logit_idx, int32_t& out_tok, float& out_p1) {
        std::vector<float> lg;
        model.copy_logits_to_host(logit_idx, lg);
        int best_i = 0;
        float best_v = lg[0];
        for (size_t i = 1; i < lg.size(); ++i) {
            if (lg[i] > best_v) { best_v = lg[i]; best_i = static_cast<int>(i); }
        }
        double sum_e = 0.0;
        for (size_t i = 0; i < lg.size(); ++i) {
            const float d = lg[i] - best_v;
            if (d > -30.0f) sum_e += std::exp(static_cast<double>(d));
        }
        out_tok = static_cast<int32_t>(best_i);
        out_p1  = static_cast<float>(1.0 / std::max(sum_e, 1e-12));
    };

    // 数字・数式演算子・単位記号など 1.53bit でこぼしやすい危険トークン判定
    auto is_numeric_risk_tok = [&](int32_t tok_id) -> bool {
        if (tok_id < 0 || tokenizer.is_eog(tok_id)) return false;
        const std::string pc = tokenizer.decode_token(tok_id, true);
        if (pc.empty()) return false;
        for (size_t i = 0; i < pc.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(pc[i]);
            if (c >= '0' && c <= '9') return true;
            // UTF-8 全角数字 ０..９ (EF BC 90..99)
            if (c == 0xEF && i + 2 < pc.size() && static_cast<unsigned char>(pc[i + 1]) == 0xBC) {
                const unsigned char c2 = static_cast<unsigned char>(pc[i + 2]);
                if (c2 >= 0x90 && c2 <= 0x99) return true;
            }
            // UTF-8 乗除・不等号 (× C3 97, ÷ C3 B7, ± C2 B1)
            if (c == 0xC3 && i + 1 < pc.size()) {
                const unsigned char c1 = static_cast<unsigned char>(pc[i + 1]);
                if (c1 == 0x97 || c1 == 0xB7) return true;
            }
            if (c == 0xC2 && i + 1 < pc.size() && static_cast<unsigned char>(pc[i + 1]) == 0xB1) return true;
        }
        return false;
    };

        auto run_harq_2stage_single = [&](ActiveSlot& sl, int s, int32_t in_tok, int pos_at, int32_t pass1_tok, int tok_batch_idx = 0) -> int32_t {
        const auto th0 = std::chrono::steady_clock::now();
        model.truncate_history_slot(s, pos_at);
        // Pass-1 (TIEQ1) の全 40 層ルータ選択結果を用いて L00/L01 から層間先読みを即時起動する。
        model.moe_mut().begin_pass1_delta_prefetch(tok_batch_idx);
        model.moe_mut().set_use_delta_pass(true);
        std::vector<int32_t> one = {in_tok};
        model.forward_tokens(one, pos_at, true, nullptr);
        model.moe_mut().set_use_delta_pass(false);
        model.moe_mut().end_pass1_delta_prefetch();
        const int32_t repaired = pick_next_b1(sl, 0);
        sl.total_harq_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - th0).count();
        ++sl.n_harq_checked;
        if (repaired != pass1_tok) ++sl.n_harq_flipped;
        return repaired;
    };

    auto pick_next_ooo = [&](ActiveSlot& sl, int logit_idx) -> int32_t {
        if (sl.req.temperature <= 1e-4f) return model.argmax_logit_slot(sl.slot_id, logit_idx);
        std::vector<float> lg;
        model.copy_logits_to_host_slot(sl.slot_id, logit_idx, lg);
        return sample_token_from_logits(lg, sl.req.temperature, sl.req.top_p, sl.rng);
    };

    std::unique_ptr<ActiveSlot> slots[sd_gpu::kTieqMaxOooSlots];

    while (!g_stop) {
        int n_active = 0;
        for (int s = 0; s < sd_gpu::kTieqMaxOooSlots; ++s) {
            if (slots[s]) ++n_active;
        }

        // 1. 待機キューから空きスロットへ投入 (max_parallel = 1..4)
        {
            std::unique_lock<std::mutex> qlk(q_mu);
            if (n_active == 0 && pending_q.empty()) {
                q_cv.wait_for(qlk, std::chrono::milliseconds(200), [&]() {
                    return g_stop || !pending_q.empty();
                });
                if (g_stop) break;
            }
            if (n_active == 0 && !pending_q.empty() && pending_q.front().is_verify_surprisal) {
                PendingReq vreq = std::move(pending_q.front());
                pending_q.pop_front();
                qlk.unlock();
                sd_gpu::SurprisalVerifyResult vr;
                const bool ok = model.verify_sequence_surprisal(vreq.prompt_ids, vreq.draft_ids, vr);
                if (!ok) {
                    send_http_json(vreq.cfd, 500, "{\"error\":\"verify_sequence_surprisal failed\"}");
                } else {
                    std::ostringstream oss;
                    const double vtps = (vr.draft_ms > 0.0)
                        ? (static_cast<double>(vreq.draft_ids.size()) * 1000.0 / vr.draft_ms) : 0.0;
                    oss << "{\"n_prompt\":" << vreq.prompt_ids.size()
                        << ",\"n_draft\":" << vreq.draft_ids.size()
                        << ",\"prompt_ms\":" << vr.prompt_ms
                        << ",\"draft_ms\":" << vr.draft_ms
                        << ",\"verify_tps\":" << vtps
                        << ",\"draft_ids\":[";
                    for (size_t i = 0; i < vreq.draft_ids.size(); ++i) {
                        if (i) oss << ',';
                        oss << vreq.draft_ids[i];
                    }
                    oss << "],\"argmax_ids\":[";
                    for (size_t i = 0; i < vr.argmax_ids.size(); ++i) {
                        if (i) oss << ',';
                        oss << vr.argmax_ids[i];
                    }
                    oss << "],\"delta\":[";
                    for (size_t i = 0; i < vr.delta.size(); ++i) {
                        if (i) oss << ',';
                        oss << vr.delta[i];
                    }
                    oss << "],\"prob\":[";
                    for (size_t i = 0; i < vr.prob.size(); ++i) {
                        if (i) oss << ',';
                        oss << vr.prob[i];
                    }
                    oss << "],\"draft_pieces\":[";
                    for (size_t i = 0; i < vreq.draft_ids.size(); ++i) {
                        if (i) oss << ',';
                        oss << "\"" << json_escape(tokenizer.decode_token(vreq.draft_ids[i], true)) << "\"";
                    }
                    oss << "],\"argmax_pieces\":[";
                    for (size_t i = 0; i < vr.argmax_ids.size(); ++i) {
                        if (i) oss << ',';
                        oss << "\"" << json_escape(tokenizer.decode_token(vr.argmax_ids[i], true)) << "\"";
                    }
                    oss << "]}";
                    send_http_json(vreq.cfd, 200, oss.str());
                }
                ::close(vreq.cfd);
                continue;
            }
            while (n_active < max_parallel && !pending_q.empty() && !pending_q.front().is_verify_surprisal) {
                int s = -1;
                for (int cand = 0; cand < max_parallel; ++cand) {
                    if (!slots[cand]) { s = cand; break; }
                }
                if (s < 0) break;
                auto sl = std::make_unique<ActiveSlot>();
                sl->slot_id = s;
                sl->req = std::move(pending_q.front());
                pending_q.pop_front();
                sl->rng.seed(static_cast<uint32_t>(sl->req.seed));
                sl->n_prompt = static_cast<int>(sl->req.prompt_ids.size());
                sl->dspark_inj_start = std::max(0, sl->n_prompt - 128);
                sl->t_req0 = std::chrono::steady_clock::now();

                if (sl->req.do_stream) {
                    const std::string hdr =
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                        "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\n"
                        "Connection: close\r\n\r\n";
                    send_all(sl->req.cfd, hdr.data(), hdr.size());
                }

                if (n_active == 0) {
                    model.moe_mut().reset_stats();
                    model.engram_mut().reset_stats();
                }
                model.moe_mut().set_debug_sync_miss(sl->req.req_sync_miss);
                model.moe_mut().set_debug_no_evict(sl->req.req_no_evict);

                sl->hit0    = model.moe().total_hit_exps();
                sl->miss0   = model.moe().total_miss_exps();
                sl->la_hit0 = model.moe().total_la_hits();
                sl->la_sub0 = model.moe().total_la_submitted();
                sl->trim0      = model.moe().stat_trim_events();
                sl->trim_save0 = model.moe().stat_trim_saved_misses();
                sl->io_ms0  = model.moe().stat_miss_io_ms();
                sl->eg_ms0  = model.engram().wait_io_ms();

                model.set_active_slot(s);
                if (use_dspark) drafter.set_active_slot(s);
                // マルチターン時の圧縮KV/Indexer整合性を厳密に保つため、毎回クリーンなKVで開始する
                model.reset_sequence_slot(s);
                sl->snap_target = 0;
                sl->snap_saved = true;
                sl->reused_len = 0;
                sl->pf_off = sl->reused_len;
                slots[s] = std::move(sl);
                ++n_active;
            }
        }
        if (n_active == 0) continue;

        // 2. プリフィル中のスロットを 1 チャンク前進（他スロット到着時も飢餓させない <=512 チャンク）
        bool did_prefill = false;
        for (int s = 0; s < sd_gpu::kTieqMaxOooSlots; ++s) {
            if (!slots[s] || slots[s]->stage != SlotStage::kPrefill) continue;
            ActiveSlot& sl = *slots[s];
            model.set_active_slot(s);
            if (use_dspark) drafter.set_active_slot(s);

            bool has_queued = false;
            {
                std::lock_guard<std::mutex> qlk(q_mu);
                has_queued = !pending_q.empty();
            }
            const int max_chunk = (n_active >= 2 || has_queued) ? std::min(opts.max_batch, 512) : opts.max_batch;

            if (!sl.snap_saved && sl.pf_off < sl.snap_target) {
                const int chunk = std::min(max_chunk, sl.snap_target - sl.pf_off);
                std::vector<int32_t> sub(sl.req.prompt_ids.begin() + sl.pf_off,
                                         sl.req.prompt_ids.begin() + sl.pf_off + chunk);
                model.forward_tokens(sub, sl.pf_off, false, nullptr);
                if (use_dspark && (sl.pf_off + chunk > sl.dspark_inj_start)) {
                    drafter.inject_target_hidden(model, sl.pf_off, chunk);
                }
                sl.pf_off += chunk;
                if (sl.pf_off >= sl.snap_target) {
                    std::vector<int32_t> snap_vec(sl.req.prompt_ids.begin(),
                                                  sl.req.prompt_ids.begin() + sl.snap_target);
                    model.save_prefix_snapshot(snap_vec);
                    if (use_dspark) drafter.save_kv_snapshot(model.stream());
                    sl.snap_saved = true;
                }
            } else if (sl.pf_off < sl.n_prompt) {
                const int chunk = std::min(max_chunk, sl.n_prompt - sl.pf_off);
                std::vector<int32_t> sub(sl.req.prompt_ids.begin() + sl.pf_off,
                                         sl.req.prompt_ids.begin() + sl.pf_off + chunk);
                model.forward_tokens(sub, sl.pf_off, false, nullptr);
                if (use_dspark && (sl.pf_off + chunk > sl.dspark_inj_start)) {
                    drafter.inject_target_hidden(model, sl.pf_off, chunk);
                }
                sl.pf_off += chunk;
            }

            if (sl.pf_off >= sl.n_prompt) {
                sl.prompt_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - sl.t_req0).count();
                sl.id_last = pick_next_b1(sl, 0);
                sl.pos0    = sl.n_prompt;
                if (crossword_num && model.moe().has_delta() && sl.n_prompt > 0 && is_numeric_risk_tok(sl.id_last)) {
                    const int32_t last_prompt_tok = sl.req.prompt_ids.back();
                    const int32_t orig_tok = sl.id_last;
                    const auto tcw0 = std::chrono::steady_clock::now();
                    model.truncate_history_slot(s, sl.n_prompt - 1);
                    model.moe_mut().set_use_delta_pass(true);
                    std::vector<int32_t> one = {last_prompt_tok};
                    model.forward_tokens(one, sl.n_prompt - 1, true, nullptr);
                    model.moe_mut().set_use_delta_pass(false);
                    sl.id_last = pick_next_b1(sl, 0);
                    sl.total_cw_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcw0).count();
                    ++sl.n_cw_boards;
                    ++sl.n_cw_tokens;
                    if (sl.id_last != orig_tok) ++sl.n_cw_flipped;
                    if (sl.req.active_dspark) drafter.inject_target_hidden(model, sl.n_prompt - 1, 1);
                }
                if (is_stop_tok(sl, sl.id_last)) {
                    sl.finish_reason = "stop";
                } else {
                    emit_piece(sl, sl.id_last);
                    ++sl.n_gen;
                }
                sl.t_dec0 = std::chrono::steady_clock::now();
                sl.stage = SlotStage::kDecode;
                if (sl.finish_reason == "stop" || sl.n_gen >= sl.req.max_tokens || sl.pos0 >= opts.max_ctx - 16) {
                    finalize_slot(slots[s]);
                }
            }
            did_prefill = true;
            break;
        }
        if (did_prefill) continue;

        // 3. デコード実行: 1 スロット時は B=1 M2 先読み高速経路、2〜4 スロット時は方法 A (N-Slot OoO 層インタリーブ)!
        int dec_slots[sd_gpu::kTieqMaxOooSlots];
        int n_dec = 0;
        for (int s = 0; s < sd_gpu::kTieqMaxOooSlots; ++s) {
            if (slots[s] && slots[s]->stage == SlotStage::kDecode) {
                dec_slots[n_dec++] = s;
            }
        }

        if (n_dec >= 2) {
            sd_gpu::MatrixAutomatonPolicy::StateVec multi_state{};
            int multi_act_id = 5;
            float multi_p_omit = draft_p_min;
            const uint64_t m_hit0 = model.moe().total_hit_exps();
            const uint64_t m_miss0 = model.moe().total_miss_exps();
            const uint64_t m_lah0 = model.moe().total_la_hits();
            const uint64_t m_las0 = model.moe().total_la_submitted();
            const double   m_io0  = model.moe().stat_miss_io_ms();
            int multi_commit_sum = 0;
            int multi_prop_sum   = 0;
            int multi_acc_sum    = 0;
            if (use_matrix_auto) {
                static const std::vector<float> kEmptyConfs;
                multi_state = matrix_auto.build_state(n_dec, kEmptyConfs);
                multi_act_id = matrix_auto.select_action(multi_state);
                const auto& mact = sd_gpu::MatrixAutomatonPolicy::kActions[multi_act_id];
                multi_p_omit = mact.p_omit;
                model.moe_mut().set_nonblock_la(mact.nonblock_la);
                model.moe_mut().set_mid_trim_mode(false, 0.0f);
            }

            std::vector<int32_t> slot_draft_toks[sd_gpu::kTieqMaxOooSlots];

            auto run_slot_draft = [&](int s, sd_gpu::OooSlotInput& out_inp) -> bool {
                if (!slots[s]) return false;
                ActiveSlot& sl = *slots[s];
                model.set_active_slot(s);
                if (use_dspark) drafter.set_active_slot(s);
                slot_draft_toks[s].clear();
                // SSD ストリーミング時は B>=4 で DSpark 棄却トークン分の無駄な SSD 読込を防ぐため tc=1 (100% 確定) で横バッチ償却！
                const bool allow_multi_dspark = ((model.moe().is_all_resident() && !model.moe().use_delta_pass()) || n_dec < 4);
                if (allow_multi_dspark && sl.req.active_dspark && (sl.req.max_tokens - sl.n_gen) >= 2) {
                    const auto td0 = std::chrono::steady_clock::now();
                    const int nm = std::min(draft_n_max, sl.req.max_tokens - sl.n_gen);
                    drafter.draft_block(model, sl.id_last, sl.pos0, nm, draft_n_min, multi_p_omit, slot_draft_toks[s]);
                    multi_prop_sum += static_cast<int>(slot_draft_toks[s].size());
                    sl.total_draft_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - td0).count();
                    sl.n_draft_proposed += static_cast<int>(slot_draft_toks[s].size());
                }
                out_inp.start_pos = sl.pos0;
                out_inp.token_ids.clear();
                out_inp.token_ids.reserve(1 + slot_draft_toks[s].size());
                out_inp.token_ids.push_back(sl.id_last);
                for (int32_t d : slot_draft_toks[s]) out_inp.token_ids.push_back(d);
                return true;
            };

            auto run_slot_verify_commit = [&](int s, double round_ms, int add_switches) -> bool {
                if (!slots[s]) return false;
                ActiveSlot& sl = *slots[s];
                model.set_active_slot(s);
                if (use_dspark) drafter.set_active_slot(s);
                sl.total_verify_ms += round_ms;
                sl.ooo_switches    += add_switches;
                ++sl.n_rounds;

                int accepted = 0;
                int32_t bonus_tok = -1;
                for (size_t di = 0; di < slot_draft_toks[s].size(); ++di) {
                    const int32_t tgt_tok = pick_next_ooo(sl, static_cast<int>(di));
                    if (tgt_tok == slot_draft_toks[s][di]) {
                        ++accepted;
                        ++sl.n_draft_accepted;
                        if (is_stop_tok(sl, tgt_tok)) {
                            sl.finish_reason = "stop";
                            break;
                        }
                        emit_piece(sl, tgt_tok);
                        ++sl.n_gen;
                        if (sl.n_gen >= sl.req.max_tokens) break;
                    } else {
                        bonus_tok = tgt_tok;
                        break;
                    }
                }
                const int n_commit = 1 + accepted;
                multi_commit_sum += n_commit;
                multi_acc_sum    += accepted;
                if (sl.req.active_dspark) {
                    drafter.inject_target_hidden(model, sl.pos0, n_commit);
                }
                sl.pos0 += n_commit;
                model.truncate_history_slot(s, sl.pos0);

                if (sl.finish_reason != "stop" && sl.n_gen < sl.req.max_tokens && sl.pos0 < opts.max_ctx - 16) {
                    if (bonus_tok < 0) bonus_tok = pick_next_ooo(sl, accepted);
                    if (is_stop_tok(sl, bonus_tok)) {
                        sl.finish_reason = "stop";
                    } else {
                        emit_piece(sl, bonus_tok);
                        ++sl.n_gen;
                        sl.id_last = bonus_tok;
                    }
                }
                if (sl.finish_reason == "stop" || sl.n_gen >= sl.req.max_tokens || sl.pos0 >= opts.max_ctx - 16) {
                    finalize_slot(slots[s]);
                    return false;
                }
                return true;
            };

            if (cross_batch) {
                sd_gpu::OooSlotInput batch_in[sd_gpu::kTieqMaxOooSlots];
                for (int i = 0; i < n_dec; ++i) {
                    run_slot_draft(dec_slots[i], batch_in[i]);
                }
                const auto tb0 = std::chrono::steady_clock::now();
                model.forward_tokens_batched_nslot(dec_slots, n_dec, batch_in);
                const double batch_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tb0).count();
                for (int i = 0; i < n_dec; ++i) {
                    run_slot_verify_commit(dec_slots[i], batch_ms, 0);
                }
            } else if (cont_draft_ooo) {
                sd_gpu::OooContinuousCallbacks cb{};
                cb.on_initial_draft = [&](int s, sd_gpu::OooSlotInput& out_inp) -> bool {
                    return run_slot_draft(s, out_inp);
                };
                cb.on_verify_and_draft = [&](int s, double round_ms, bool allow_continue, sd_gpu::OooSlotInput& out_next) -> bool {
                    const bool alive = run_slot_verify_commit(s, round_ms, 0);
                    if (!alive || !allow_continue) return false;
                    return run_slot_draft(s, out_next);
                };
                cb.should_drain = [&]() -> bool {
                    if (g_stop) return true;
                    if (n_active < max_parallel) {
                        std::lock_guard<std::mutex> qlk(q_mu);
                        if (!pending_q.empty()) return true;
                    }
                    return false;
                };
                sd_gpu::OooRunStats ooo_st{};
                model.forward_tokens_interleaved_nslot(dec_slots, n_dec, nullptr, &ooo_st, &cb);
                if (use_matrix_auto && multi_commit_sum > 0 && ooo_st.total_ms > 5.0) {
                    matrix_auto.observe_round(
                        multi_act_id, multi_state, multi_commit_sum, ooo_st.total_ms,
                        multi_prop_sum, multi_acc_sum,
                        model.moe().total_hit_exps() - m_hit0,
                        model.moe().total_miss_exps() - m_miss0,
                        model.moe().total_la_hits() - m_lah0,
                        model.moe().total_la_submitted() - m_las0,
                        model.moe().stat_miss_io_ms() - m_io0);
                }
                std::printf("[OOO-CONT] slots=%d act=%s total=%.1fms sw=%d wait=%.1fms(%d) dft_ovl=%d/%d\n",
                            n_dec, sd_gpu::MatrixAutomatonPolicy::kActions[multi_act_id].name,
                            ooo_st.total_ms, ooo_st.ooo_switches,
                            ooo_st.all_waiting_ms, ooo_st.all_wait_events,
                            ooo_st.draft_overlaps, ooo_st.draft_total);
                std::fflush(stdout);
            } else {
                sd_gpu::OooSlotInput ooo_in[sd_gpu::kTieqMaxOooSlots];
                for (int i = 0; i < n_dec; ++i) {
                    run_slot_draft(dec_slots[i], ooo_in[i]);
                }
                sd_gpu::OooRunStats ooo_st{};
                model.forward_tokens_interleaved_nslot(dec_slots, n_dec, ooo_in, &ooo_st, nullptr);
                for (int i = 0; i < n_dec; ++i) {
                    run_slot_verify_commit(dec_slots[i], ooo_st.total_ms, ooo_st.ooo_switches);
                }
            }
        } else if (n_dec == 1) {
            const int s = dec_slots[0];
            ActiveSlot& sl = *slots[s];
            model.set_active_slot(s);
            if (use_dspark) drafter.set_active_slot(s);

            // ================================================================
            // 単一リクエスト遅延 OoO TXDR 検証ポール・確定・ロールバック (--corr-ooo)
            //   - NVMe 先読みが完了した層だけを非ブロッキングで GPU 実行 (~0.6ms/層) し、
            //     未完了なら通常 TIEQ1 先行生成へ戻ることで SSD 待ちを裏に隠蔽する。
            // ================================================================
            if (corr_ooo_async && corr_automaton && model.moe().has_delta() && !sl.ooo_triggers.empty()) {
                const int active_win_cap = (sl.corr_hyst > 0) ? kCorrOooHystSpecWindowTokens : kCorrOooMaxSpecWindowTokens;
                const int total_spec_gen = sl.n_gen + static_cast<int>(sl.ooo_buf.size());
                const bool can_spec_continue = !sl.ooo_buf_hit_eog &&
                                               (total_spec_gen < sl.req.max_tokens) &&
                                               (static_cast<int>(sl.ooo_buf.size()) < active_win_cap) &&
                                               (sl.pos0 < opts.max_ctx - 16) &&
                                               !sl.client_gone;
                const auto ts0 = std::chrono::steady_clock::now();
                model.step_async_txdr_verify(!can_spec_continue);
                sl.total_harq_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ts0).count();

                if (model.is_async_txdr_ready_to_finish()) {
                    const auto tf0 = std::chrono::steady_clock::now();
                    bool matched = false;
                    const int32_t txdr_tok = model.finish_async_txdr_verify(matched);
                    sl.total_harq_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tf0).count();
                    ++sl.n_harq_checked;

                    const ActiveSlot::DeferredTriggerEntry trig = std::move(sl.ooo_triggers.front());
                    sl.ooo_triggers.pop_front();

                    if (matched) {
                        // 一致 (空振り): 次の未検証発火点 (またはバッファ末尾) までを一括確定送信!
                        ++sl.n_ooo_async_matched;
                        sl.corr_hyst = 0;
                        const int n_confirm = sl.ooo_triggers.empty()
                                            ? static_cast<int>(sl.ooo_buf.size())
                                            : std::min(static_cast<int>(sl.ooo_buf.size()), sl.ooo_triggers.front().buf_idx);
                        sl.n_ooo_spec_saved_toks += std::max(0, n_confirm - 1);
                        for (int ci = 0; ci < n_confirm; ++ci) {
                            const int32_t ct = sl.ooo_buf[static_cast<size_t>(ci)];
                            if (is_stop_tok(sl, ct)) {
                                sl.finish_reason = "stop";
                                break;
                            }
                            emit_piece(sl, ct);
                            ++sl.n_gen;
                            if (sl.client_gone || sl.n_gen >= sl.req.max_tokens) break;
                        }
                        sl.ooo_buf.erase(sl.ooo_buf.begin(), sl.ooo_buf.begin() + n_confirm);
                        sl.ooo_win_pos0 += n_confirm;
                        for (auto& rem_trig : sl.ooo_triggers) {
                            rem_trig.buf_idx -= n_confirm;
                        }
                        if (sl.ooo_buf.empty()) sl.ooo_buf_hit_eog = false;

                        if (sl.finish_reason == "stop" || sl.n_gen >= sl.req.max_tokens || sl.client_gone || sl.pos0 >= opts.max_ctx - 16) {
                            finalize_slot(slots[s]);
                            continue;
                        }
                        if (!sl.ooo_triggers.empty()) {
                            const auto tb0 = std::chrono::steady_clock::now();
                            const auto& nxt = sl.ooo_triggers.front();
                            model.begin_async_txdr_verify(s, nxt.pos, nxt.in_tok, nxt.cand_tok, nxt.pass1_hints);
                            sl.total_harq_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - tb0).count();
                        }
                        continue;
                    } else {
                        // 不一致: 先行バッファを破棄し、trig.pos + 1 へ KV / DSpark を厳密ロールバック!
                        ++sl.n_harq_flipped;
                        ++sl.n_ooo_async_flipped;
                        sl.corr_hyst = 1;
                        sl.ooo_buf.clear();
                        sl.ooo_triggers.clear();
                        sl.ooo_buf_hit_eog = false;
                        sl.pos0 = trig.pos + 1;
                        model.truncate_history_slot(s, sl.pos0);
                        if (sl.req.active_dspark) {
                            drafter.inject_target_hidden(model, trig.pos, 1);
                        }
                        if (is_stop_tok(sl, txdr_tok)) {
                            sl.finish_reason = "stop";
                        } else {
                            emit_piece(sl, txdr_tok);
                            ++sl.n_gen;
                            sl.id_last = txdr_tok;
                        }
                        if (sl.finish_reason == "stop" || sl.n_gen >= sl.req.max_tokens || sl.client_gone || sl.pos0 >= opts.max_ctx - 16) {
                            finalize_slot(slots[s]);
                        }
                        continue;
                    }
                }
            }

            const auto trd0 = std::chrono::steady_clock::now();
            const uint64_t r_hit0 = model.moe().total_hit_exps();
            const uint64_t r_miss0 = model.moe().total_miss_exps();
            const uint64_t r_lah0 = model.moe().total_la_hits();
            const uint64_t r_las0 = model.moe().total_la_submitted();
            const double   r_io0  = model.moe().stat_miss_io_ms();

            const int active_win_cap_b1 = (sl.corr_hyst > 0) ? kCorrOooHystSpecWindowTokens : kCorrOooMaxSpecWindowTokens;
            const int rem_gen_budget = sl.req.max_tokens - (sl.n_gen + static_cast<int>(sl.ooo_buf.size()));
            const int rem_win_budget = sl.ooo_triggers.empty()
                                     ? rem_gen_budget
                                     : std::min(rem_gen_budget, active_win_cap_b1 - static_cast<int>(sl.ooo_buf.size()));
            std::vector<int32_t> draft_toks;
            std::vector<float> draft_confs;
            if (sl.req.active_dspark && rem_win_budget >= 2) {
                const auto td0 = std::chrono::steady_clock::now();
                const int nm = std::min(draft_n_max, rem_win_budget);
                const float dspark_floor = use_matrix_auto ? std::min(draft_p_min, 0.32f) : draft_p_min;
                drafter.draft_block(model, sl.id_last, sl.pos0, nm, draft_n_min, dspark_floor, draft_toks, &draft_confs);
                sl.total_draft_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count();
            }

            sd_gpu::MatrixAutomatonPolicy::StateVec b1_state{};
            int b1_act_id = 1;
            if (use_matrix_auto) {
                b1_state  = matrix_auto.build_state(1, draft_confs);
                b1_act_id = matrix_auto.select_action(b1_state);
                const auto& act = sd_gpu::MatrixAutomatonPolicy::kActions[b1_act_id];
                sd_gpu::MatrixAutomatonPolicy::apply_pre_verify_omit(act, draft_n_min, draft_toks, draft_confs);
                model.moe_mut().set_nonblock_la(act.nonblock_la);
                model.moe_mut().set_mid_trim_mode(act.mid_trim, act.trim_fut_ms);
            }
            sl.n_draft_proposed += static_cast<int>(draft_toks.size());

            std::vector<int32_t> verify_batch;
            verify_batch.reserve(1 + draft_toks.size());
            verify_batch.push_back(sl.id_last);
            for (int32_t d : draft_toks) verify_batch.push_back(d);

            int eff_M = static_cast<int>(verify_batch.size());
            const auto tv0 = std::chrono::steady_clock::now();
            model.forward_tokens(verify_batch, sl.pos0, true, nullptr,
                                 draft_confs.empty() ? nullptr : &draft_confs, &eff_M);
            sl.total_verify_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            ++sl.n_rounds;

            const bool harq_active = (harq_thresh > 0.0f && model.moe().has_delta());
            const bool cw_num_active = ((crossword_num || crossword_full) && model.moe().has_delta());
            const size_t n_verify_draft = std::min(draft_toks.size(),
                static_cast<size_t>(std::max(0, eff_M - 1)));

            // Numeric-Targeted Batch-Union Crossword:
            // まず Pass-1 (TIEQ1 RAM 0ms SSD) の予測列を先読み確認し、数字/数式が含まれれば
            // 最大 cw_board_max トークンの盤面を RAM で伸ばした上で TXDR-TIEQ1 完全 Lossless で 1 パス厳密採点!
            bool handled_by_cw = false;
            if (cw_num_active) {
                std::vector<int32_t> board_in;
                std::vector<int32_t> board_cand;
                board_in.reserve(static_cast<size_t>(cw_board_max));
                board_cand.reserve(static_cast<size_t>(cw_board_max));
                bool has_num = false;
                bool all_draft_matched = true;
                for (size_t i = 0; i < n_verify_draft; ++i) {
                    const int32_t pt = pick_next_b1(sl, static_cast<int>(i));
                    board_in.push_back(verify_batch[i]);
                    board_cand.push_back(pt);
                    if (is_numeric_risk_tok(pt)) has_num = true;
                    if (pt != draft_toks[i] || is_stop_tok(sl, pt)) {
                        all_draft_matched = false;
                        break;
                    }
                }
                if (all_draft_matched && (board_cand.empty() || !is_stop_tok(sl, board_cand.back()))) {
                    const int32_t bt = pick_next_b1(sl, static_cast<int>(n_verify_draft));
                    board_in.push_back(verify_batch[n_verify_draft]);
                    board_cand.push_back(bt);
                    if (is_numeric_risk_tok(bt)) has_num = true;
                } else if (board_cand.empty()) {
                    const int32_t bt = pick_next_b1(sl, 0);
                    board_in.push_back(verify_batch[0]);
                    board_cand.push_back(bt);
                    if (is_numeric_risk_tok(bt)) has_num = true;
                }
                if (crossword_full || has_num) {
                    handled_by_cw = true;
                    const auto tcw0 = std::chrono::steady_clock::now();
                    const int board_pos0 = sl.pos0;
                    // 末尾の非数字が 2 連続するまで、または最大 cw_board_max まで RAM TIEQ1 で高速盤面延長
                    int non_num_streak = 0;
                    for (int k = static_cast<int>(board_cand.size()) - 1; k >= 0; --k) {
                        if (is_numeric_risk_tok(board_cand[static_cast<size_t>(k)])) break;
                        ++non_num_streak;
                    }
                    int cur_kv_pos = board_pos0 + static_cast<int>(board_in.size());
                    model.truncate_history_slot(s, cur_kv_pos);
                    while (static_cast<int>(board_cand.size()) < cw_board_max &&
                           (crossword_full || non_num_streak < 2) &&
                           !is_stop_tok(sl, board_cand.back()) &&
                           sl.n_gen + static_cast<int>(board_cand.size()) < sl.req.max_tokens &&
                           cur_kv_pos < opts.max_ctx - 16) {
                        const int32_t prev_t = board_cand.back();
                        std::vector<int32_t> one = {prev_t};
                        model.forward_tokens(one, cur_kv_pos, true, nullptr);
                        const int32_t nxt_t = pick_next_b1(sl, 0);
                        board_in.push_back(prev_t);
                        board_cand.push_back(nxt_t);
                        ++cur_kv_pos;
                        non_num_streak = is_numeric_risk_tok(nxt_t) ? 0 : (non_num_streak + 1);
                    }
                    // 1 パス Batch-Union で盤面全トークンを TXDR-TIEQ1 完全 Lossless 採点！
                    const int B = static_cast<int>(board_in.size());
                    model.truncate_history_slot(s, board_pos0);
                    model.moe_mut().set_use_delta_pass(true);
                    model.forward_tokens(board_in, board_pos0, true, nullptr);
                    model.moe_mut().set_use_delta_pass(false);

                    int committed = 0;
                    int32_t last_emit = sl.id_last;
                    std::vector<float> lg;
                    for (int bi = 0; bi < B; ++bi) {
                        model.copy_logits_to_host(bi, lg);
                        int txdr_tok = 0;
                        float best_v = lg[0];
                        for (size_t vi = 1; vi < lg.size(); ++vi) {
                            if (lg[vi] > best_v) { best_v = lg[vi]; txdr_tok = static_cast<int>(vi); }
                        }
                        const int32_t cand_tok = board_cand[static_cast<size_t>(bi)];
                        const bool strict_tok = is_numeric_risk_tok(cand_tok) || is_numeric_risk_tok(txdr_tok) ||
                                                is_stop_tok(sl, cand_tok) || is_stop_tok(sl, txdr_tok);
                        bool pass = (cand_tok == txdr_tok);
                        int32_t emit_tok = txdr_tok;
                        const float eff_margin = crossword_full
                            ? (cw_soft_ratio > 0.0f ? -std::log(cw_soft_ratio) : 0.0f)
                            : cw_relax_margin;
                        if (!pass && !strict_tok && eff_margin > 0.0f &&
                            cand_tok >= 0 && static_cast<size_t>(cand_tok) < lg.size()) {
                            const float cv = lg[static_cast<size_t>(cand_tok)];
                            if ((best_v - cv) <= eff_margin) {
                                int rank = 1;
                                for (size_t vi = 0; vi < lg.size(); ++vi) {
                                    if (lg[vi] > cv && ++rank > 5) break;
                                }
                                if (rank <= 5) { pass = true; emit_tok = cand_tok; }
                            }
                        }
                        ++sl.n_cw_tokens;
                        if (!pass) ++sl.n_cw_flipped;
                        committed = bi + 1;
                        if (is_stop_tok(sl, emit_tok)) {
                            sl.finish_reason = "stop";
                            break;
                        }
                        emit_piece(sl, emit_tok);
                        ++sl.n_gen;
                        last_emit = emit_tok;
                        if (!pass || sl.n_gen >= sl.req.max_tokens) break;
                    }
                    ++sl.n_cw_boards;
                    sl.total_cw_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tcw0).count();
                    sl.pos0 = board_pos0 + committed;
                    sl.id_last = last_emit;
                    model.truncate_history_slot(s, sl.pos0);
                    if (sl.req.active_dspark && committed > 0) {
                        drafter.inject_target_hidden(model, board_pos0, committed);
                    }
                    if (sl.finish_reason == "stop" || sl.n_gen >= sl.req.max_tokens || sl.pos0 >= opts.max_ctx - 16) {
                        finalize_slot(slots[s]);
                    }
                }
            }
            if (handled_by_cw) continue;

            // ================================================================
            // パラメータゼロ・単一変調補正オートマトン v2 (PROBE -> ACCEPT / CORRECT)
            //   - 遷移は純粋にモデル演算結果 (argmax の一致/不一致) のみで決定する。
            //   - 浮動小数点の確率閾値 (p1 / margin / KL) を一切使わない。
            //   - DSpark 一致スキップを禁止する理由: DSpark も高頻度連想 (例: 藤原->定家) を
            //     共有するため、一致を安全根拠にすると静的量子化ミスを見逃す。
            //   - verify_batch 全体に対し L30-39 Tier-0 遮断を 1 回だけバッチ実行し、
            //     通常出力 t_q と変調出力 p1_toks[i] が割れた位置のみ TXDR-TIEQ1 で補正する。
            //   - 不変条件: forward_tail_perturb_kl は KV キャッシュを破壊せず d_spec_raw_kv_ のみを使う。
            // ================================================================
            if (corr_automaton && model.moe().has_delta()) {
                int accepted = 0;
                int32_t bonus_tok = -1;
                bool did_correct = false;
                std::vector<int32_t> p1_toks, p2_toks;
                std::vector<float> dummy_kl;

                // STATE 1 (PROBE): verify_batch 全体 (1..6 tok) を L30-39 FWHT-64 位相変調でバッチ照合する。
                //   - mode=6 (既定): R_{-theta} o MoE o R_{+theta} のユニタリ相似位相回転 (ノルム完全保存, 追加 RAM 0 GiB)
                //   - corr_pm_conjugate=true の場合は -theta の共役位相も照合し、偽アトラクタの非対称性を検波する。
                const auto tp0 = std::chrono::steady_clock::now();
                model.forward_tail_perturb_kl(
                    kl_start_layer, corr_pm_mode, corr_pm_angle_rad, dummy_kl, &p1_toks, corr_pm_sub_ff);
                if (corr_pm_conjugate && corr_pm_mode >= 4) {
                    model.forward_tail_perturb_kl(
                        kl_start_layer, corr_pm_mode, -corr_pm_angle_rad, dummy_kl, &p2_toks, corr_pm_sub_ff);
                }
                sl.total_kl_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tp0).count();
                sl.n_kl_checked += static_cast<int>(p1_toks.size());

                auto probe_disagrees = [&](size_t idx, int32_t t_q) -> bool {
                    const bool d1 = (idx < p1_toks.size() && p1_toks[idx] != t_q);
                    const bool d2 = (corr_pm_conjugate && idx < p2_toks.size() && p2_toks[idx] != t_q);
                    return (d1 || d2);
                };

                // ============================================================
                // 単一リクエスト遅延 OoO 検証パス (--corr-ooo):
                //   - 非発火時は即座に送信 (遅延ゼロ)。
                //   - 発火時は止めずに ooo_buf へ積んで裏 40 層 TXDR を開始し、
                //     先行ラウンドを回しながら空振り 65% の SSD 待ちを裏に隠蔽する。
                // ============================================================
                if (corr_ooo_async) {
                    const bool was_in_ooo = !sl.ooo_triggers.empty();
                    int n_step_added = 0;
                    int32_t last_step_tok = sl.id_last;
                    bool started_new_ooo = false;

                    for (size_t i = 0; i <= n_verify_draft; ++i) {
                        const int32_t t_q = pick_next_b1(sl, static_cast<int>(i));
                        const int32_t argmax_q = (sl.req.temperature <= 1e-4f) ? t_q : model.argmax_logit(static_cast<int>(i));
                        const bool is_flagged = probe_disagrees(i, argmax_q);
                        const bool draft_ok = (i < n_verify_draft && t_q == draft_toks[i]);

                        if (!was_in_ooo && !started_new_ooo && !is_flagged) {
                            // 通常ストリーミング経路 (未発火: 即座に確定送信)
                            sl.corr_hyst = 0;
                            ++n_step_added;
                            if (draft_ok) ++sl.n_draft_accepted;
                            if (is_stop_tok(sl, t_q)) {
                                sl.finish_reason = "stop";
                                break;
                            }
                            emit_piece(sl, t_q);
                            ++sl.n_gen;
                            last_step_tok = t_q;
                            if (sl.client_gone || sl.n_gen >= sl.req.max_tokens || !draft_ok) break;
                        } else {
                            // 遅延 OoO ウィンドウ開始または継続: 送信せず ooo_buf へ積む
                            if (!was_in_ooo && !started_new_ooo) {
                                sl.ooo_win_pos0 = sl.pos0 + static_cast<int>(i);
                                started_new_ooo = true;
                            }
                            const int buf_idx = static_cast<int>(sl.ooo_buf.size());
                            sl.ooo_buf.push_back(t_q);
                            ++n_step_added;
                            if (draft_ok) ++sl.n_draft_accepted;
                            if (is_flagged) {
                                ++sl.n_kl_triggered;
                                ActiveSlot::DeferredTriggerEntry ent{};
                                ent.pos      = sl.pos0 + static_cast<int>(i);
                                ent.in_tok   = verify_batch[i];
                                ent.cand_tok = t_q;
                                ent.buf_idx  = buf_idx;
                                model.moe().capture_pass1_top_ids_for_token(static_cast<int>(i), ent.pass1_hints);
                                sl.ooo_triggers.push_back(std::move(ent));
                            }
                            last_step_tok = t_q;
                            if (is_stop_tok(sl, t_q)) {
                                sl.ooo_buf_hit_eog = true;
                                break;
                            }
                            const int tot_gen_now = sl.n_gen + static_cast<int>(sl.ooo_buf.size());
                            if (tot_gen_now >= sl.req.max_tokens ||
                                static_cast<int>(sl.ooo_buf.size()) >= kCorrOooMaxSpecWindowTokens ||
                                !draft_ok) {
                                break;
                            }
                        }
                    }

                    if (sl.req.active_dspark && n_step_added > 0) {
                        drafter.inject_target_hidden(model, sl.pos0, n_step_added);
                    }
                    sl.pos0 += n_step_added;
                    sl.id_last = last_step_tok;
                    model.truncate_history_slot(s, sl.pos0);

                    if (started_new_ooo && !sl.ooo_triggers.empty()) {
                        const auto tb0 = std::chrono::steady_clock::now();
                        const auto& first_trig = sl.ooo_triggers.front();
                        model.begin_async_txdr_verify(s, first_trig.pos, first_trig.in_tok, first_trig.cand_tok, first_trig.pass1_hints);
                        sl.total_harq_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tb0).count();
                    }
                    if (sl.ooo_triggers.empty() &&
                        (sl.finish_reason == "stop" || sl.n_gen >= sl.req.max_tokens || sl.client_gone || sl.pos0 >= opts.max_ctx - 16)) {
                        finalize_slot(slots[s]);
                    }
                    continue;
                }

                // 複数トークン一括 TXDR (Batch-Union): 1 回の 40 層 TXDR 読込で最大 corr_batch_max トークンを厳密検証する。
                // 非反転率 ~70% の特性を活かし、単発 TXDR (M=1, 6 exp/layer で 16 I/O ワーカーが遊休) を
                // バッチ化 (M=4..8, 16..32 uniq exp/layer) することで全ワーカーを飽和させ、トークンあたり I/O を大幅削減する。
                auto run_corr_batch_txdr = [&](int trigger_idx, int32_t trigger_t_q) -> int {
                    // 先行受理済み trigger_idx トークン分の隠れ状態を DSpark KV へ同期（KV 欠損防止）
                    if (sl.req.active_dspark && trigger_idx > 0) {
                        drafter.inject_target_hidden(model, sl.pos0, trigger_idx);
                    }
                    const int b_pos0 = sl.pos0 + trigger_idx;
                    if (corr_batch_max <= 1) {
                        const int32_t rep = run_harq_2stage_single(
                            sl, s, verify_batch[static_cast<size_t>(trigger_idx)], b_pos0, trigger_t_q, trigger_idx);
                        sl.corr_hyst = (rep != trigger_t_q) ? 1 : 0;
                        if (sl.req.active_dspark) drafter.inject_target_hidden(model, b_pos0, 1);
                        sl.pos0 = b_pos0 + 1;
                        model.truncate_history_slot(s, sl.pos0);
                        if (is_stop_tok(sl, rep)) {
                            sl.finish_reason = "stop";
                        } else {
                            emit_piece(sl, rep);
                            ++sl.n_gen;
                            sl.id_last = rep;
                        }
                        return 1;
                    }

                    // 1) 現ラウンドで計算済みの verify_batch / draft_toks から 0 ms で初期盤面を構築
                    std::vector<int32_t> board_in;
                    std::vector<int32_t> board_cand;
                    board_in.reserve(static_cast<size_t>(corr_batch_max));
                    board_cand.reserve(static_cast<size_t>(corr_batch_max));
                    board_in.push_back(verify_batch[static_cast<size_t>(trigger_idx)]);
                    board_cand.push_back(trigger_t_q);

                    for (size_t k = static_cast<size_t>(trigger_idx) + 1;
                         k <= n_verify_draft && static_cast<int>(board_in.size()) < corr_batch_max; ++k) {
                        if (is_stop_tok(sl, board_cand.back())) break;
                        if (sl.n_gen + static_cast<int>(board_in.size()) >= sl.req.max_tokens) break;
                        if (board_cand.back() != draft_toks[k - 1]) break;
                        board_in.push_back(verify_batch[k]);
                        board_cand.push_back(pick_next_b1(sl, static_cast<int>(k)));
                    }

                    // 2) 不足分を 100% RAM (TIEQ1, SSD I/O 0 ms) で最大 corr_batch_max まで高速先読み延長
                    int cur_kv = b_pos0 + static_cast<int>(board_in.size());
                    model.truncate_history_slot(s, cur_kv);
                    while (static_cast<int>(board_in.size()) < corr_batch_max &&
                           !is_stop_tok(sl, board_cand.back()) &&
                           sl.n_gen + static_cast<int>(board_in.size()) < sl.req.max_tokens &&
                           cur_kv < opts.max_ctx - 16) {
                        const int32_t prev_t = board_cand.back();
                        std::vector<int32_t> one = {prev_t};
                        model.forward_tokens(one, cur_kv, true, nullptr);
                        const int32_t nxt_t = pick_next_b1(sl, 0);
                        board_in.push_back(prev_t);
                        board_cand.push_back(nxt_t);
                        ++cur_kv;
                    }

                    // 3) 全 B トークンを 1 パスの Batch-Union 厳密 Bit-Exact TXDR-TIEQ1 で一括検証！
                    const int B = static_cast<int>(board_in.size());
                    const auto th0 = std::chrono::steady_clock::now();
                    model.truncate_history_slot(s, b_pos0);
                    model.moe_mut().set_use_delta_pass(true);
                    model.forward_tokens(board_in, b_pos0, true, nullptr);
                    model.moe_mut().set_use_delta_pass(false);
                    sl.total_harq_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - th0).count();
                    ++sl.n_harq_checked;

                    // 4) 先頭から厳密一致する限り全トークンを一括確定、最初の不一致で厳密 TXDR トークンに置換して打ち切り
                    int committed = 0;
                    int32_t last_emit = sl.id_last;
                    bool any_flip = false;
                    for (int bi = 0; bi < B; ++bi) {
                        const int32_t txdr_tok = pick_next_b1(sl, bi);
                        const int32_t cand_tok = board_cand[static_cast<size_t>(bi)];
                        const bool matched = (txdr_tok == cand_tok);
                        if (!matched) {
                            ++sl.n_harq_flipped;
                            any_flip = true;
                        }
                        committed = bi + 1;
                        if (is_stop_tok(sl, txdr_tok)) {
                            sl.finish_reason = "stop";
                            break;
                        }
                        emit_piece(sl, txdr_tok);
                        ++sl.n_gen;
                        last_emit = txdr_tok;
                        if (sl.client_gone || !matched || sl.n_gen >= sl.req.max_tokens) break;
                    }
                    sl.corr_hyst = any_flip ? 1 : 0;
                    sl.pos0 = b_pos0 + committed;
                    sl.id_last = last_emit;
                    model.truncate_history_slot(s, sl.pos0);
                    if (sl.req.active_dspark && committed > 0) {
                        drafter.inject_target_hidden(model, b_pos0, committed);
                    }
                    return committed;
                };

                for (size_t i = 0; i < n_verify_draft; ++i) {
                    const int32_t t_q = pick_next_b1(sl, static_cast<int>(i));
                    const int32_t argmax_q = (sl.req.temperature <= 1e-4f) ? t_q : model.argmax_logit(static_cast<int>(i));
                    const bool dspark_agree = (t_q == draft_toks[i]);
                    if (probe_disagrees(i, argmax_q)) {
                        // STATE 2 (CORRECT): 変調結果が割れた -> Batch-Union TXDR-TIEQ1 完全ロスレス一括補正。
                        ++sl.n_kl_triggered;
                        run_corr_batch_txdr(static_cast<int>(i), t_q);
                        did_correct = true;
                        break;
                    }
                    // STATE 0 (ACCEPT): 縮退位相変調でも Top-1 不変 -> 安定トークンとして受理する。
                    sl.corr_hyst = 0;
                    if (dspark_agree) {
                        ++accepted;
                        ++sl.n_draft_accepted;
                        if (is_stop_tok(sl, t_q)) {
                            sl.finish_reason = "stop";
                            break;
                        }
                        emit_piece(sl, t_q);
                        ++sl.n_gen;
                        if (sl.client_gone || sl.n_gen >= sl.req.max_tokens) break;
                    } else {
                        bonus_tok = t_q;
                        break;
                    }
                }
                if (!did_correct && !sl.client_gone && bonus_tok < 0 && sl.finish_reason != "stop" &&
                    sl.n_gen < sl.req.max_tokens && sl.pos0 < opts.max_ctx - 16) {
                    const int32_t t_q = pick_next_b1(sl, accepted);
                    const int32_t argmax_q = (sl.req.temperature <= 1e-4f) ? t_q : model.argmax_logit(accepted);
                    // ボーナストークンも同じバッチ済み p1_toks で追加工数ゼロ照合する。
                    if (probe_disagrees(static_cast<size_t>(accepted), argmax_q)) {
                        ++sl.n_kl_triggered;
                        run_corr_batch_txdr(accepted, t_q);
                        did_correct = true;
                    } else {
                        sl.corr_hyst = 0;
                        bonus_tok = t_q;
                    }
                }

                if (!did_correct) {
                    if (sl.req.active_dspark && (1 + accepted) > 0) {
                        drafter.inject_target_hidden(model, sl.pos0, 1 + accepted);
                    }
                    sl.pos0 += (1 + accepted);
                    model.truncate_history_slot(s, sl.pos0);
                    if (sl.finish_reason != "stop" && bonus_tok >= 0) {
                        if (is_stop_tok(sl, bonus_tok)) {
                            sl.finish_reason = "stop";
                        } else {
                            emit_piece(sl, bonus_tok);
                            ++sl.n_gen;
                            sl.id_last = bonus_tok;
                        }
                    } else if (accepted > 0) {
                        sl.id_last = draft_toks[static_cast<size_t>(accepted - 1)];
                    }
                }
                if (sl.finish_reason == "stop" || sl.n_gen >= sl.req.max_tokens || sl.pos0 >= opts.max_ctx - 16) {
                    finalize_slot(slots[s]);
                }
                continue;
            }

            std::vector<float> kl_vals;
            const bool kl_active = (kl_perturb_thresh > 0.0f && model.moe().has_delta());
            if (kl_active) {
                const auto tkl0 = std::chrono::steady_clock::now();
                model.forward_tail_perturb_kl(kl_start_layer, 3, -1.0f, kl_vals);
                sl.total_kl_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tkl0).count();
                sl.n_kl_checked += static_cast<int>(kl_vals.size());
            }

            int accepted = 0;
            int32_t bonus_tok = -1;
            bool harq_did_recompute = false;
            int harq_pos = -1;
            for (size_t i = 0; i < n_verify_draft; ++i) {
                int32_t tgt_tok = -1;
                float p1 = 1.0f;
                if (harq_active || kl_active) {
                    eval_b1_top1_prob(static_cast<int>(i), tgt_tok, p1);
                    const bool kl_hit = (kl_active && i < kl_vals.size() && kl_vals[i] > kl_perturb_thresh);
                    if ((harq_active && p1 < harq_thresh) || kl_hit) {
                        if (kl_hit && !(harq_active && p1 < harq_thresh)) ++sl.n_kl_triggered;
                        harq_pos = sl.pos0 + static_cast<int>(i);
                        bonus_tok = run_harq_2stage_single(sl, s, verify_batch[i], harq_pos, tgt_tok, static_cast<int>(i));
                        harq_did_recompute = true;
                        break;
                    }
                } else {
                    tgt_tok = pick_next_b1(sl, static_cast<int>(i));
                }
                if (tgt_tok == draft_toks[i]) {
                    ++accepted;
                    ++sl.n_draft_accepted;
                    if (is_stop_tok(sl, tgt_tok)) {
                        sl.finish_reason = "stop";
                        break;
                    }
                    emit_piece(sl, tgt_tok);
                    ++sl.n_gen;
                    if (sl.n_gen >= sl.req.max_tokens) break;
                } else {
                    bonus_tok = tgt_tok;
                    break;
                }
            }
            if (!harq_did_recompute && bonus_tok < 0 && sl.finish_reason != "stop" && sl.n_gen < sl.req.max_tokens && sl.pos0 < opts.max_ctx - 16) {
                if (harq_active || kl_active) {
                    int32_t p1_tok = -1;
                    float p1 = 1.0f;
                    eval_b1_top1_prob(accepted, p1_tok, p1);
                    const bool kl_hit = (kl_active && static_cast<size_t>(accepted) < kl_vals.size() && kl_vals[static_cast<size_t>(accepted)] > kl_perturb_thresh);
                    if ((harq_active && p1 < harq_thresh) || kl_hit) {
                        if (kl_hit && !(harq_active && p1 < harq_thresh)) ++sl.n_kl_triggered;
                        harq_pos = sl.pos0 + accepted;
                        bonus_tok = run_harq_2stage_single(sl, s, verify_batch[static_cast<size_t>(accepted)], harq_pos, p1_tok, accepted);
                        harq_did_recompute = true;
                    } else {
                        bonus_tok = p1_tok;
                    }
                } else {
                    bonus_tok = pick_next_b1(sl, accepted);
                }
            }
            const int n_commit = 1 + accepted;
            if (use_matrix_auto) {
                const double rd_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - trd0).count();
                matrix_auto.observe_round(
                    b1_act_id, b1_state, n_commit, rd_ms,
                    static_cast<int>(n_verify_draft), accepted,
                    model.moe().total_hit_exps() - r_hit0,
                    model.moe().total_miss_exps() - r_miss0,
                    model.moe().total_la_hits() - r_lah0,
                    model.moe().total_la_submitted() - r_las0,
                    model.moe().stat_miss_io_ms() - r_io0);
            }
            if (harq_did_recompute) {
                if (sl.req.active_dspark) {
                    drafter.inject_target_hidden(model, harq_pos, 1);
                }
                sl.pos0 = harq_pos + 1;
                model.truncate_history_slot(s, sl.pos0);
            } else {
                if (sl.req.active_dspark) {
                    drafter.inject_target_hidden(model, sl.pos0, n_commit);
                }
                sl.pos0 += n_commit;
                model.truncate_history_slot(s, sl.pos0);
            }

            if (sl.finish_reason != "stop" && sl.n_gen < sl.req.max_tokens && sl.pos0 < opts.max_ctx - 16) {
                if (is_stop_tok(sl, bonus_tok)) {
                    sl.finish_reason = "stop";
                } else {
                    emit_piece(sl, bonus_tok);
                    ++sl.n_gen;
                    sl.id_last = bonus_tok;
                }
            }
            if (sl.finish_reason == "stop" || sl.n_gen >= sl.req.max_tokens || sl.pos0 >= opts.max_ctx - 16) {
                finalize_slot(slots[s]);
            }
        }
    }

    if (use_matrix_auto && !automaton_matrix_path.empty()) {
        matrix_auto.save_matrix(automaton_matrix_path);
    }
    ::shutdown(listen_fd, SHUT_RDWR);
    ::close(listen_fd);
    if (accept_thr.joinable()) accept_thr.join();
    return 0;
}
