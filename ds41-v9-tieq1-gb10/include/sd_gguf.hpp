// ============================================================================
// sd_gguf.hpp
//
// 責務 (Responsibility):
//   - マルチシャード GGUF v3 ファイル群のヘッダ解析、モデル設定読取、
//     および非 MoE 密テンソルの GPU メモリ直接ロードを提供する。
//
// ここでは扱わないこと (Out of Scope):
//   - TIEQ-v2 SVQ8 MoE パックの読み込み（sd_tieq_moe の責務）。
//   - Engram 巨大テーブル（32 GB × 2 層）のオンデマンド SSD 読込（別途管理）。
// ============================================================================
#pragma once

#include "sd_config.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd_gpu {

// GGUF 内の 1 テンソル記述子（ファイル位置と形状を保持）
struct GgufTensorMeta {
    std::string name;
    int shard_idx         = -1;
    uint64_t file_offset  = 0;   // ファイル先頭からの絶対バイト位置 [bytes]
    uint64_t n_bytes      = 0;   // テンソル総バイト数 [bytes]
    GgmlType type         = GgmlType::kF32;
    int n_dims            = 0;
    int64_t ne[4]         = {1, 1, 1, 1};
};

// GPU 上に常駐させた 1 テンソルの参照（所有権は GgufGpuStore が保持）
struct GpuTensorView {
    void*    d_ptr   = nullptr;  // 16B アライン済み GPU デバイスポインタ
    GgmlType type    = GgmlType::kF32;
    int64_t  ne[4]   = {1, 1, 1, 1};
    uint64_t n_bytes = 0;

    bool valid() const { return d_ptr != nullptr; }
};

// 全 40 層の密行列・正規化・mHC・ルータ重みを 1 つの連続 GPU アリーナに保持する。
// 所有権: このクラスが単一の cudaMalloc 領域を所有し、デストラクタで一括解放する。
class GgufGpuStore {
public:
    GgufGpuStore() = default;
    ~GgufGpuStore();

    GgufGpuStore(const GgufGpuStore&) = delete;
    GgufGpuStore& operator=(const GgufGpuStore&) = delete;

    // 指定ディレクトリ内の全 *.gguf シャードを走査し、ModelConfig と全テンソル索引を構築する。
    // 戻り値: 成功時 true、失敗時は stderr に理由を出力して false。
    bool index_directory(const std::string& gguf_dir);

    // 単一 GGUF ファイル（DSpark ドラフタ等）を解析する。
    bool index_file(const std::string& gguf_path);

    // 選択したテンソル群（既定: _exps と engram_embd を除く全密テンソル）を
    // 単一の 256B アライン済み GPU バッファへ並列ロードする。
    // exclude_substrings に含まれる名前のテンソルはスキップする。
    bool load_dense_to_gpu(const std::vector<std::string>& exclude_substrings,
                           int max_layers_to_load = -1);

    const ModelConfig& config() const { return config_; }
    const GpuTensorView* find_gpu(const std::string& name) const;
    const GgufTensorMeta* find_meta(const std::string& name) const;
    const std::string& shard_path(int shard_idx) const { return shard_paths_.at(static_cast<size_t>(shard_idx)); }
    size_t total_gpu_bytes() const { return arena_bytes_; }
    size_t loaded_tensor_count() const { return gpu_tensors_.size(); }

private:
    bool parse_shard_header(const std::string& path, int shard_idx, bool read_kv_config);

    ModelConfig config_;
    std::vector<std::string> shard_paths_;
    std::unordered_map<std::string, GgufTensorMeta> meta_map_;
    std::unordered_map<std::string, GpuTensorView> gpu_tensors_;
    void*  d_arena_     = nullptr;
    size_t arena_bytes_ = 0;
};

}  // namespace sd_gpu
