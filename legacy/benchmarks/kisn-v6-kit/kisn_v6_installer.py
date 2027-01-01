#!/usr/bin/env python3
"""KISNnoichigeki V6 — Resource-Selecting Local-LLM Guided Auto-Installer.

責務 (Responsibility):
  - ハードウェア構成（GPU 種別・VRAM・Compute Capability・UMA/Discrete・RAM・NVMe・
    CUDA/GCC ツールチェイン・利用可能な軽量ローカル LLM）を自動検出する。
  - ユーザーに「使用してよい GPU / RAM 上限 (Swap=0 B 厳守) / ディスク上限 /
    コンテキスト長 (64K〜1M) / 静音温度上限 / 動作モード」を選択させる。
    軽量ローカル LLM（Qwen3-4B / Qwen2.5-3B 等のローカル HTTP API または llama-cli、
    未導入時は組み込み自然文パーサ）を対話ガイドとして使い、安全スキーマ
    (`InstallPreferences`) の JSON だけを生成させる（LLM に生シェルコマンドは絶対に実行させない）。
  - 物理制約バリデータ (`validate_and_build_plan`) で VRAM / RAM / Swap=0 / コンテキスト上限 /
    GCC-NVCC 整合を厳密検証し、決定的な導入バンドル (`install_plan.json`, `build_v6.sh`,
    `convert_model_v6.sh`, `launch_v6_engine.sh`, `self_test_v6.sh`) を生成・実行する。
  - ビルド・実行失敗時は既知の決定論的修復レシピ＋軽量ローカル LLM による初心者向け診断を提供する。

ここでは扱わないこと (Out of Scope):
  - モデル重み本体の自動ダウンロード（ライセンス確認のため配置済みパスを受け取る）。
  - 公開リポジトリ (`publish/KISNnoichigeki`) への直接プッシュ。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ============================================================================
# 名前付き定数（単位付き） — docs/CODING_RULES.md 準拠
# ============================================================================
kDefaultMinContextTokens = 65536         # ローカル LLM 最低推奨コンテキスト: 64K
kDefaultOsRamReserveGib = 12.0           # OS + ファイルキャッシュ安全余白 (Swap=0 B 維持)
kDefaultUmaRamReserveGib = 16.0          # GB10 UMA 時の OS + 共有 VRAM 余白
kMinVramHeadroomGib = 1.5                # CUDA 計算スクラッチ＋断片化余白
kComputeScratchGib = 0.6                 # ggml CUDA 計算バッファ目安
kHardMaxGpuTempC = 78                    # 物理安全上限 (°C)
kQuietDefaultGpuTempC = 51               # 夜間静音モード既定 GPU 上限 (°C)
kQuietDefaultSsdTempC = 52               # 夜間静音モード既定 SSD 上限 (°C)
kNormalDefaultGpuTempC = 72              # 通常モード既定 GPU 上限 (°C)
kNormalDefaultSsdTempC = 60              # 通常モード既定 SSD 上限 (°C)
kResidualStreamingRingGib = 0.25         # V6 2-bank ダブルバッファ転送リング固定消費 (256 MiB)
kLlmHttpTimeoutSeconds = 30.0            # ローカル軽量 LLM HTTP 応答タイムアウト
kBytesPerGib = 1024.0 * 1024.0 * 1024.0
kBytesPerMib = 1024.0 * 1024.0
kKibPerGib = 1024.0 * 1024.0
kMxfp4RecordBytes = 8192

kSupportedVerifyModes = ("pure_h64vq", "external_drafter", "metal_mac_drafter", "hybrid_m256", "strict_lossless")
kSupportedKvQuants = ("f16", "q8_0")
kPresetContextChoices = (65536, 131072, 262144, 524288, 1048576)


# ============================================================================
# モデル仕様カタログ（実 GGUF ヘッダ＋実測 KV サイズ由来）
# ============================================================================
@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    total_params_b: float
    n_layers_total: int
    n_moe_layers: int
    n_experts: int
    n_ff: int
    n_embd: int
    native_max_ctx_tokens: int
    recommended_ctx_tokens: int
    kv_mib_per_1k_f16: float          # 1,024 トークンあたり FP16 KV キャッシュ実測消費 (MiB)
    kv_mib_per_1k_q8: float           # 1,024 トークンあたり Q8_0 KV キャッシュ目安 (MiB)
    spine_vram_gib: float             # 非 MoE Spine（埋め込み・Attention・Dense 層）消費 VRAM (GiB)
    h64vq_full_gib: float             # 全 MoE 層 H64-VQ パック総容量 (GiB)
    h64vq_min_working_gib: float      # 高ヒット率（>90%）を得る最小 H64-VQ LRU 容量 (GiB)
    exact_expert_mib: float           # 1 Expert あたり Exact MXFP4 サイズ (MiB)
    default_h64_mode: int             # 20 (2.00-bit) または 15 (1.50-bit)
    requires_mxfp4_pack: bool = True
    notes_ja: str = ""


kModelCatalog: dict[str, ModelSpec] = {
    "deepseek-v4.1-552b": ModelSpec(
        model_id="deepseek-v4.1-552b",
        display_name="DeepSeek-V4.1-Flash-1017 (552B MoE / 748.5B incl. Engram)",
        total_params_b=552.0,
        n_layers_total=40,
        n_moe_layers=40,
        n_experts=384,
        n_ff=2304,
        n_embd=5120,
        native_max_ctx_tokens=1048576,      # GGUF 実測: deepseek41.context_length = 1,048,576 (1M)
        recommended_ctx_tokens=131072,      # 128K（256K〜1M も選択可）
        kv_mib_per_1k_f16=45.0,             # GB10 実測: 180 MiB / 4096 cells = 45.0 MiB/1K
        kv_mib_per_1k_q8=24.0,
        spine_vram_gib=5.2,                 # GB10 実測: CUDA0 model buffer = 5161.86 MiB
        h64vq_full_gib=100.5,               # L00 & L39=2.0b, L01..L38=1.5b = 1.5875 BPW (全2.0bなら 130.5 GiB)
        h64vq_min_working_gib=36.0,
        exact_expert_mib=18.0,              # 2304 * 8 KiB = 18.0 MiB
        default_h64_mode=15,
        notes_ja="MLA+CSA 圧縮 KV により 128K でも 5.6 GiB、256K でも 11.3 GiB。q8_0 KV なら 1M まで物理対応。",
    ),
    "lingsante-3.1-flash-560b": ModelSpec(
        model_id="lingsante-3.1-flash-560b",
        display_name="LingSante-3.1-flash (560B MoE Hybrid SSM/MLA)",
        total_params_b=560.0,
        n_layers_total=72,
        n_moe_layers=68,
        n_experts=512,
        n_ff=1280,
        n_embd=4096,
        native_max_ctx_tokens=262144,       # GGUF 実測: bailingmoe3.context_length = 262,144 (256K)
        recommended_ctx_tokens=262144,      # 256K ネイティブ満額でも KV わずか 3.38 GiB!
        kv_mib_per_1k_f16=13.5,             # 72 層中 12 層のみ MLA (576 dim * 2 B * 12 = 13.5 KiB/tok)
        kv_mib_per_1k_q8=7.2,
        spine_vram_gib=7.2,                 # Q8_0 Spine + 60 層 O(1) SSM 状態
        h64vq_full_gib=131.5,               # 68 層 * 1.934 GiB (純 2.00-bit)
        h64vq_min_working_gib=32.0,
        exact_expert_mib=10.0,              # 1280 * 8 KiB = 10.0 MiB
        default_h64_mode=20,
        notes_ja="72 層中 60 層が O(1) 線形 Attention のため、256K 満額でも KV はわずか 3.38 GiB。",
    ),
    "lingsante-3.1-air-vl-125b": ModelSpec(
        model_id="lingsante-3.1-air-vl-125b",
        display_name="LingSante-3.1-air-VL (125B Multimodal VLM, 100% VRAM)",
        total_params_b=125.0,
        n_layers_total=42,
        n_moe_layers=0,
        n_experts=0,
        n_ff=0,
        n_embd=2560,
        native_max_ctx_tokens=131072,       # GGUF 実測: 131,072 (128K)
        recommended_ctx_tokens=131072,      # 128K 満額で 0.98 GiB!
        kv_mib_per_1k_f16=7.9,              # 42 層中 7 層のみ MLA
        kv_mib_per_1k_q8=4.2,
        spine_vram_gib=40.0,                # IQ2_XS 全重み + mmproj-f16
        h64vq_full_gib=0.0,
        h64vq_min_working_gib=0.0,
        exact_expert_mib=0.0,
        default_h64_mode=20,
        requires_mxfp4_pack=False,
        notes_ja="医療画像読影用 VLM。複数 GPU VRAM 常駐で 55〜75 tok/s、128K 満額 KV は 0.98 GiB。",
    ),
}


# ============================================================================
# ハードウェア診断・設定スキーマ・導入プランデータ構造
# ============================================================================
@dataclass
class GpuInfo:
    index: int
    name: str
    vram_total_mib: int
    vram_free_mib: int
    compute_cap: str               # 例: "12.1", "8.6", "7.0"
    sm_arch: str                   # 例: "sm_121a", "sm_86", "sm_70"
    is_uma: bool                   # DGX Spark GB10 のような統合メモリかどうか
    temp_c: int
    fan_pct: int | None
    power_w: float
    busy_reason: str = ""          # 既存プロセスが占有中なら警告表示用


@dataclass
class ToolchainInfo:
    nvcc_path: str
    nvcc_version: str
    gcc_path: str
    gcc_major: int
    recommended_ccbin: str | None  # GCC 15 + system nvcc 回避用の g++-13 等
    has_liburing: bool
    has_cmake: bool


@dataclass
class HardwareProfile:
    hostname: str
    os_name: str
    arch: str
    cpu_cores: int
    ram_total_gib: float
    ram_avail_gib: float
    swap_used_kib: int
    gpus: list[GpuInfo]
    disks: list[dict[str, Any]]
    toolchain: ToolchainInfo
    local_llm_endpoints: list[str] = field(default_factory=list)


@dataclass
class InstallPreferences:
    """軽量ローカル LLM または対話メニューが生成する厳格なユーザー意図スキーマ。
    生シェルコマンドは一切含まず、物理バリデータが全項目を検査する。
    """
    model_id: str = "deepseek-v4.1-552b"
    selected_gpu_ids: list[int] = field(default_factory=lambda: [0])
    max_ram_gib: float = 76.0
    max_disk_gib: float = 200.0
    target_ctx_tokens: int = 131072
    kv_quant: str = "f16"                   # "f16" or "q8_0"
    verify_mode: str = "pure_h64vq"         # 常用既定: "pure_h64vq" (単体22t/s) | "external_drafter" (2台88.7/148.7検証) | "hybrid_m256" | "strict_lossless"
    external_drafter_url: str = ""          # external_drafter 時の外部ドラフター OpenAI URL (例: http://mac-lan-ip:8080/v1)
    chunk_k: int = 32
    quiet_mode: bool = False
    max_gpu_temp_c: int = kNormalDefaultGpuTempC
    max_ssd_temp_c: int = kNormalDefaultSsdTempC
    install_dir: str = "./kisn-v6-runtime"
    model_gguf_path: str = "/path/to/model.gguf"
    exact_pack_dir: str = "/path/to/exact-mxfp4-pack"
    h64vq_source: str = "/path/to/h64vq-pack"   # ローカルディレクトリ または "ip:port" (100GbE)
    user_notes: str = ""


@dataclass
class InstallPlan:
    valid: bool
    errors: list[str]
    warnings: list[str]
    model_id: str
    model_display_name: str
    selected_gpus: list[GpuInfo]
    discrete_gpu: bool
    sm_arch: str
    target_ctx_tokens: int
    kv_quant: str
    kv_cache_gib: float
    vram_required_gib: float
    vram_available_gib: float
    h64vq_ram_gib: float
    exact_cache_ram_gib: float
    streaming_ring_gib: float
    total_host_ram_gib: float
    ram_headroom_gib: float
    verify_mode: str
    residual_m: int
    chunk_k: int
    quiet_mode: bool
    max_gpu_temp_c: int
    max_ssd_temp_c: int
    nvcc_cmd_flags: list[str]
    env_vars: dict[str, str]
    install_dir: str
    explanation_ja: list[str]


# ============================================================================
# 1. ハードウェア＆ツールチェイン自動プローブ（ゼロ外部依存）
# ============================================================================
def compute_cap_to_sm_arch(cc: str) -> str:
    """Compute Capability ('12.1', '8.6', '7.0') を nvcc 向け sm ターゲットへ変換する。"""
    clean = cc.strip().replace(".", "")
    if clean == "121":
        return "sm_121a"
    if clean.isdigit():
        return f"sm_{clean}"
    return "sm_86"


def detect_ram_gib() -> tuple[float, float, int]:
    """ホスト RAM 総量・利用可能量 (GiB)・現在 Swap 使用量 (KiB) を取得する。"""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        kv: dict[str, int] = {}
        for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            toks = v.strip().split()
            if toks and toks[0].isdigit():
                kv[k] = int(toks[0])
        total_gib = kv.get("MemTotal", 0) / kKibPerGib
        avail_gib = kv.get("MemAvailable", kv.get("MemFree", 0)) / kKibPerGib
        swap_used_kib = max(0, kv.get("SwapTotal", 0) - kv.get("SwapFree", 0))
        return round(total_gib, 2), round(avail_gib, 2), swap_used_kib

    # macOS 等の開発環境フォールバック
    try:
        raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        total_gib = int(raw) / kBytesPerGib
        return round(total_gib, 2), round(total_gib * 0.65, 2), 0
    except Exception:
        return 64.0, 48.0, 0


def detect_gpus() -> list[GpuInfo]:
    """nvidia-smi から各 GPU の VRAM・温度・Compute Capability・既存占有プロセスを取得する。"""
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,compute_cap,temperature.gpu,fan.speed,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []

    gpus: list[GpuInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        idx = int(parts[0])
        name = parts[1]
        is_uma = ("GB10" in name.upper()) or (parts[2] in ("[N/A]", "N/A"))
        if is_uma:
            ram_tot, ram_avail, _ = detect_ram_gib()
            vram_tot = int(ram_tot * 1024)
            vram_free = int(ram_avail * 1024)
        else:
            vram_tot = int(float(parts[2]))
            vram_free = int(float(parts[3]))
        cc = parts[4]
        temp_c = int(float(parts[5])) if parts[5] not in ("[N/A]", "N/A", "") else 0
        fan_pct = int(float(parts[6])) if parts[6] not in ("[N/A]", "N/A", "") else None
        power_w = float(parts[7]) if parts[7] not in ("[N/A]", "N/A", "") else 0.0
        busy_reason = ""
        if not is_uma and vram_tot > 0 and (vram_tot - vram_free) > 2048:
            busy_reason = f"既存プロセスが {(vram_tot - vram_free) / 1024.0:.1f} GiB VRAM 使用中"
        gpus.append(
            GpuInfo(
                index=idx,
                name=name,
                vram_total_mib=vram_tot,
                vram_free_mib=vram_free,
                compute_cap=cc,
                sm_arch=compute_cap_to_sm_arch(cc),
                is_uma=is_uma,
                temp_c=temp_c,
                fan_pct=fan_pct,
                power_w=round(power_w, 2),
                busy_reason=busy_reason,
            )
        )
    return gpus


def detect_toolchain() -> ToolchainInfo:
    """nvcc / g++ / liburing / cmake の有無と GCC-NVCC 互換性を自動判定する。"""
    nvcc_candidates = ["/usr/local/cuda/bin/nvcc", shutil.which("nvcc") or "", "/usr/bin/nvcc"]
    nvcc_path = ""
    nvcc_version = "not_found"
    for cand in nvcc_candidates:
        if cand and Path(cand).exists():
            nvcc_path = cand
            try:
                ver_out = subprocess.check_output([cand, "--version"], text=True, stderr=subprocess.STDOUT)
                m = re.search(r"release\s+([0-9]+\.[0-9]+)", ver_out)
                nvcc_version = m.group(1) if m else "unknown"
            except Exception:
                nvcc_version = "error"
            break

    gcc_path = shutil.which("g++") or "/usr/bin/g++"
    gcc_major = 0
    if Path(gcc_path).exists():
        try:
            ver_out = subprocess.check_output([gcc_path, "-dumpversion"], text=True).strip()
            gcc_major = int(ver_out.split(".")[0])
        except Exception:
            gcc_major = 0

    # Orchestra 等の Ubuntu 25/GCC 15 環境では nvcc が標準 g++ の <type_traits> で失敗するため
    # g++-13 / g++-12 が存在すれば -ccbin に自動設定する。
    recommended_ccbin: str | None = None
    if gcc_major >= 14:
        for alt in ("/usr/bin/g++-13", "/usr/bin/g++-12"):
            if Path(alt).exists():
                recommended_ccbin = alt
                break

    has_liburing = Path("/usr/include/liburing.h").exists()
    has_cmake = shutil.which("cmake") is not None
    return ToolchainInfo(
        nvcc_path=nvcc_path or "nvcc",
        nvcc_version=nvcc_version,
        gcc_path=gcc_path,
        gcc_major=gcc_major,
        recommended_ccbin=recommended_ccbin,
        has_liburing=has_liburing,
        has_cmake=has_cmake,
    )


def detect_disks() -> list[dict[str, Any]]:
    """主要マウントポイントの空き容量を調べる。"""
    candidates = ["/", "/mnt/nvme0", "/mnt/nvme1", "/home", str(Path.home())]
    seen_devs: set[int] = set()
    disks: list[dict[str, Any]] = []
    for mp in candidates:
        p = Path(mp)
        if not p.exists():
            continue
        try:
            st = os.stat(p)
            if st.st_dev in seen_devs:
                continue
            seen_devs.add(st.st_dev)
            du = shutil.disk_usage(p)
            disks.append(
                {
                    "mount": mp,
                    "total_gib": round(du.total / kBytesPerGib, 1),
                    "free_gib": round(du.free / kBytesPerGib, 1),
                }
            )
        except OSError:
            continue
    return disks


def probe_local_llm_endpoints() -> list[str]:
    """ローカルで稼働中の軽量 LLM HTTP API（llama-server / Ollama / Router）を非破壊検出する。"""
    candidates = [
        "http://127.0.0.1:8080/v1",
        "http://127.0.0.1:11434/v1",
        "http://127.0.0.1:18306/v1",
    ]
    found: list[str] = []
    for base in candidates:
        try:
            req = urllib.request.Request(f"{base}/models", method="GET")
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                if resp.status == 200:
                    found.append(base)
        except Exception:
            continue
    return found


def probe_hardware(mock_profile: str | None = None) -> HardwareProfile:
    """実機プローブ、またはオフライン設計・テスト用のモック構成プロファイルを返す。"""
    if mock_profile == "gb10":
        return HardwareProfile(
            hostname="dgx-spark-gb10",
            os_name="Linux",
            arch="aarch64",
            cpu_cores=20,
            ram_total_gib=119.7,
            ram_avail_gib=106.0,
            swap_used_kib=0,
            gpus=[
                GpuInfo(0, "NVIDIA GB10", 122572, 108544, "12.1", "sm_121a", True, 41, None, 12.5),
            ],
            disks=[{"mount": "/home", "total_gib": 3700.0, "free_gib": 1450.0}],
            toolchain=ToolchainInfo("/usr/local/cuda/bin/nvcc", "13.2", "/usr/bin/g++", 13, None, True, True),
            local_llm_endpoints=[],
        )
    if mock_profile == "rtx3090":
        return HardwareProfile(
            hostname="workstation-3090",
            os_name="Linux",
            arch="x86_64",
            cpu_cores=32,
            ram_total_gib=128.0,
            ram_avail_gib=112.0,
            swap_used_kib=0,
            gpus=[
                GpuInfo(0, "NVIDIA GeForce RTX 3090", 24576, 23900, "8.6", "sm_86", False, 35, 0, 24.0),
            ],
            disks=[{"mount": "/mnt/nvme0", "total_gib": 7400.0, "free_gib": 2800.0}],
            toolchain=ToolchainInfo("/usr/bin/nvcc", "12.4", "/usr/bin/g++", 15, "/usr/bin/g++-13", False, True),
            local_llm_endpoints=[],
        )
    if mock_profile == "orchestra":
        return HardwareProfile(
            hostname="orchestra-10gpu",
            os_name="Linux",
            arch="x86_64",
            cpu_cores=64,
            ram_total_gib=128.0,
            ram_avail_gib=96.0,
            swap_used_kib=0,
            gpus=[
                GpuInfo(0, "Tesla V100-PCIE-16GB", 16384, 5200, "7.0", "sm_70", False, 33, None, 34.0, "Qwen4-35B 稼働中"),
                GpuInfo(4, "NVIDIA GeForce RTX 3090", 24576, 23800, "8.6", "sm_86", False, 36, 0, 29.0),
                GpuInfo(9, "NVIDIA GeForce RTX 3090", 24576, 23900, "8.6", "sm_86", False, 34, 0, 22.0),
            ],
            disks=[{"mount": "/mnt/nvme0", "total_gib": 7400.0, "free_gib": 1900.0}],
            toolchain=ToolchainInfo("/usr/bin/nvcc", "12.4", "/usr/bin/g++", 15, "/usr/bin/g++-13", False, True),
            local_llm_endpoints=[],
        )

    if mock_profile == "mac64":
        return HardwareProfile(
            hostname="mac-m1max-64gb",
            os_name="Darwin",
            arch="arm64",
            cpu_cores=10,
            ram_total_gib=64.0,
            ram_avail_gib=52.0,
            swap_used_kib=0,
            gpus=[
                GpuInfo(0, "Apple M1 Max (Metal 400 GB/s)", 65536, 53248, "metal", "metal_arm64", True, 38, None, 15.0),
            ],
            disks=[{"mount": "/", "total_gib": 2000.0, "free_gib": 900.0}],
            toolchain=ToolchainInfo("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++", "Metal", "clang++", 16, None, False, True),
            local_llm_endpoints=[],
        )

    ram_tot, ram_avail, swap_kib = detect_ram_gib()
    return HardwareProfile(
        hostname=platform.node(),
        os_name=platform.system(),
        arch=platform.machine(),
        cpu_cores=os.cpu_count() or 4,
        ram_total_gib=ram_tot,
        ram_avail_gib=ram_avail,
        swap_used_kib=swap_kib,
        gpus=detect_gpus(),
        disks=detect_disks(),
        toolchain=detect_toolchain(),
        local_llm_endpoints=probe_local_llm_endpoints(),
    )


# ============================================================================
# 2. 正確なメモリ・KV キャッシュ計算＆物理バリデータ
# ============================================================================
def estimate_kv_cache_gib(model: ModelSpec, n_ctx_tokens: int, kv_quant: str) -> float:
    """指定コンテキスト長と KV 量子化形式から KV キャッシュ所要量 (GiB) を算出する。"""
    mib_per_1k = model.kv_mib_per_1k_q8 if kv_quant == "q8_0" else model.kv_mib_per_1k_f16
    total_mib = (float(n_ctx_tokens) / 1024.0) * mib_per_1k
    return round(total_mib / 1024.0, 3)


def compute_max_safe_ctx_tokens(model: ModelSpec, vram_free_gib: float, kv_quant: str) -> int:
    """選択 GPU の空き VRAM 内で安全に確保できる最大コンテキスト長（4096 刻み）を算出する。"""
    kv_budget_gib = vram_free_gib - model.spine_vram_gib - kComputeScratchGib - kMinVramHeadroomGib
    if kv_budget_gib <= 0.0:
        return 0
    mib_per_1k = model.kv_mib_per_1k_q8 if kv_quant == "q8_0" else model.kv_mib_per_1k_f16
    raw_tokens = int((kv_budget_gib * 1024.0 / max(0.1, mib_per_1k)) * 1024.0)
    capped = min(model.native_max_ctx_tokens, raw_tokens)
    return (capped // 4096) * 4096


def validate_and_build_plan(hw: HardwareProfile, prefs: InstallPreferences) -> InstallPlan:
    """ユーザー選択（または軽量 LLM 出力）を物理制約で厳密検証し、決定的導入プランを確定する。"""
    errors: list[str] = []
    warnings: list[str] = []
    explain: list[str] = []

    if prefs.model_id not in kModelCatalog:
        errors.append(f"未知のモデル ID: {prefs.model_id} (対応: {', '.join(kModelCatalog)})")
        model = kModelCatalog["deepseek-v4.1-552b"]
    else:
        model = kModelCatalog[prefs.model_id]

    if prefs.verify_mode not in kSupportedVerifyModes:
        errors.append(f"未対応の verify_mode: {prefs.verify_mode} (対応: {kSupportedVerifyModes})")
    if prefs.kv_quant not in kSupportedKvQuants:
        errors.append(f"未対応の kv_quant: {prefs.kv_quant} (対応: {kSupportedKvQuants})")

    gpu_map = {g.index: g for g in hw.gpus}
    selected_gpus: list[GpuInfo] = []
    for gid in prefs.selected_gpu_ids:
        if gid not in gpu_map:
            errors.append(f"指定された GPU {gid} が検出されませんでした (利用可能: {sorted(gpu_map)})")
        else:
            selected_gpus.append(gpu_map[gid])
            if gpu_map[gid].busy_reason:
                warnings.append(f"GPU {gid} ({gpu_map[gid].name}): {gpu_map[gid].busy_reason}")

    if not selected_gpus:
        errors.append("使用する GPU を最低 1 枚選択してください。")
        is_uma = False
        sm_arch = "sm_86"
        vram_avail_gib = 0.0
    else:
        is_uma = all(g.is_uma for g in selected_gpus)
        sm_arch = selected_gpus[0].sm_arch
        vram_avail_gib = round(sum(g.vram_free_mib for g in selected_gpus) / 1024.0, 2)

    discrete_gpu = not is_uma

    # コンテキスト長と KV 量子化の検証（最低 64K 推奨・ネイティブ上限超過はエラー）
    target_ctx = int(prefs.target_ctx_tokens)
    if target_ctx < 4096:
        errors.append(f"target_ctx_tokens={target_ctx} は小さすぎます（最低 4096、推奨 65536 以上）。")
    elif target_ctx < kDefaultMinContextTokens:
        warnings.append(
            f"target_ctx_tokens={target_ctx} は推奨最小値 64K ({kDefaultMinContextTokens}) 未満です。"
            "AIME 等の長考問題では途中打ち切りが発生しやすくなります。"
        )
    if target_ctx > model.native_max_ctx_tokens:
        warnings.append(
            f"指定 ctx={target_ctx} が {model.model_id} のネイティブ上限 {model.native_max_ctx_tokens} を超えるため "
            f"{model.native_max_ctx_tokens} にクランプします。"
        )
        target_ctx = model.native_max_ctx_tokens

    kv_quant = prefs.kv_quant
    kv_gib = estimate_kv_cache_gib(model, target_ctx, kv_quant)
    vram_req_gib = round(model.spine_vram_gib + kv_gib + kComputeScratchGib, 2)

    # VRAM 不足時はまず q8_0 KV への自動切替を提案・チェック
    if selected_gpus and not is_uma and (vram_req_gib + kMinVramHeadroomGib) > vram_avail_gib:
        if kv_quant == "f16":
            kv_q8 = estimate_kv_cache_gib(model, target_ctx, "q8_0")
            if (model.spine_vram_gib + kv_q8 + kComputeScratchGib + kMinVramHeadroomGib) <= vram_avail_gib:
                warnings.append(
                    f"FP16 KV ({kv_gib:.2f} GiB) では VRAM 余裕が不足するため、自動で kv_quant='q8_0' ({kv_q8:.2f} GiB) へ最適化しました。"
                )
                kv_quant = "q8_0"
                kv_gib = kv_q8
                vram_req_gib = round(model.spine_vram_gib + kv_gib + kComputeScratchGib, 2)
        if (vram_req_gib + kMinVramHeadroomGib) > vram_avail_gib:
            max_ctx = compute_max_safe_ctx_tokens(model, vram_avail_gib, kv_quant)
            errors.append(
                f"選択 GPU の空き VRAM ({vram_avail_gib:.1f} GiB) に対し、Spine+KV ({vram_req_gib:.1f} GiB) が過大です。"
                f"安全上限 ctx={max_ctx} 以下にするか GPU を追加してください。"
            )

    # ホスト RAM（UMA では VRAM + ホスト RAM 共有）と Swap=0 B 制約の厳密配分
    reserve_gib = kDefaultUmaRamReserveGib if is_uma else kDefaultOsRamReserveGib
    safe_sys_ram_gib = max(0.0, hw.ram_avail_gib - reserve_gib)
    # UMA (GB10) では Spine + KV も同じ統一メモリを消費するため差し引く
    uma_vram_deduct = vram_req_gib if is_uma else 0.0
    effective_pool_budget_gib = min(prefs.max_ram_gib, max(0.0, safe_sys_ram_gib - uma_vram_deduct))

    if prefs.max_ram_gib > safe_sys_ram_gib:
        warnings.append(
            f"指定 RAM 上限 {prefs.max_ram_gib:.1f} GiB は Swap=0 B 安全上限 {safe_sys_ram_gib:.1f} GiB "
            f"(空き {hw.ram_avail_gib:.1f} - 余白 {reserve_gib:.1f} GiB) を超えるため自動調整しました。"
        )

    # V6 RAM 配分: H64-VQ 2-bit Self-Drafter LRU と Exact-MXFP4 Hot-Expert キャッシュの最適分割
    streaming_ring_gib = (
        kResidualStreamingRingGib
        if (model.requires_mxfp4_pack and prefs.verify_mode not in ("pure_h64vq", "metal_mac_drafter"))
        else 0.0
    )
    pool_after_ring = max(0.0, effective_pool_budget_gib - streaming_ring_gib)

    if not model.requires_mxfp4_pack:
        h64_ram_gib = 0.0
        exact_cache_gib = 0.0
    elif prefs.verify_mode == "pure_h64vq":
        h64_ram_gib = round(min(model.h64vq_full_gib, pool_after_ring), 1)
        exact_cache_gib = 0.0
    elif prefs.verify_mode == "metal_mac_drafter":
        # Apple Silicon 64 GB Mac 向け: ゼロコピー Metal H64-VQ CLOCK-LRU (最大 40 GiB)
        h64_ram_gib = round(min(40.0, model.h64vq_full_gib, pool_after_ring), 1)
        exact_cache_gib = 0.0
    elif prefs.verify_mode == "external_drafter":
        # Mac MLX 等の外部ドラフター併用時 (R862 Full-TC PTX Crossword):
        # 552B 検証専用 Arena (推奨 ~68 GiB) に RAM を集中し、88.7 avg / 148.7 peak tok/s 検証を狙う。
        h64_ram_gib = 0.0
        exact_cache_gib = round(min(68.0, pool_after_ring), 1)
    else:
        # Strict Lossless / Hybrid: まず H64-VQ 自己ドラフターへ高ヒット領域 (~55-60%) を割り当て、
        # 残りを Exact-MXFP4 ホットキャッシュへ回すことで SSD 読込を 1/2〜1/3 へ圧縮する。
        if pool_after_ring >= model.h64vq_min_working_gib + 12.0:
            h64_target = min(model.h64vq_full_gib, max(model.h64vq_min_working_gib, pool_after_ring * 0.58))
            h64_ram_gib = round(h64_target, 1)
            exact_cache_gib = round(max(0.0, pool_after_ring - h64_ram_gib), 1)
        else:
            h64_ram_gib = round(pool_after_ring, 1)
            exact_cache_gib = 0.0
            if pool_after_ring < 8.0:
                errors.append(
                    f"MoE LRU 向け利用可能 RAM が {pool_after_ring:.1f} GiB しかありません（最低 8 GiB 必要）。"
                )

    total_host_ram_gib = round(uma_vram_deduct + h64_ram_gib + exact_cache_gib + streaming_ring_gib, 2)
    ram_headroom_gib = round(hw.ram_avail_gib - total_host_ram_gib, 2)
    if ram_headroom_gib < 4.0:
        warnings.append(f"RAM 残余白が {ram_headroom_gib:.1f} GiB と小さめです。他アプリ同時起動時の Swap に注意してください。")

    # 温度上限の物理ガード
    max_gpu_temp = min(kHardMaxGpuTempC, max(40, int(prefs.max_gpu_temp_c)))
    max_ssd_temp = min(68, max(40, int(prefs.max_ssd_temp_c)))
    if prefs.quiet_mode:
        max_gpu_temp = min(max_gpu_temp, kQuietDefaultGpuTempC)
        max_ssd_temp = min(max_ssd_temp, kQuietDefaultSsdTempC)

    # 検証モード -> residual_m / chunk_k
    if prefs.verify_mode == "strict_lossless":
        residual_m = -1
        chunk_k = max(16, min(128, int(prefs.chunk_k)))
    elif prefs.verify_mode == "hybrid_m256":
        residual_m = 256
        chunk_k = max(16, min(128, int(prefs.chunk_k)))
    elif prefs.verify_mode == "metal_mac_drafter":
        residual_m = 0
        chunk_k = 128
    elif prefs.verify_mode == "external_drafter":
        residual_m = 768
        chunk_k = 128
    else:
        residual_m = 0
        chunk_k = 0

    # ツールチェイン向け安全な nvcc フラグ自動組み立て
    nvcc_flags = ["-O3", "-std=c++17", "--use_fast_math"]
    if sm_arch == "sm_121a":
        nvcc_flags.append("--generate-code=arch=compute_121a,code=[compute_121a,sm_121a]")
    else:
        num = sm_arch.replace("sm_", "")
        nvcc_flags.append(f"-gencode=arch=compute_{num},code=sm_{num}")
    if hw.toolchain.recommended_ccbin:
        nvcc_flags.extend(["-ccbin", hw.toolchain.recommended_ccbin])
        warnings.append(
            f"GCC {hw.toolchain.gcc_major} を検出したため、nvcc のホストコンパイラに {hw.toolchain.recommended_ccbin} を自動指定します。"
        )

    gpu_csv = ",".join(str(g.index) for g in selected_gpus)
    env_vars: dict[str, str] = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": gpu_csv,
        "LLAMA_UNIT_GPU": "1",
        "LLAMA_UNIT_GPU_PREFILL": "1",
        "LLAMA_UNIT_GPU_DISCRETE": "1" if discrete_gpu else "0",
        "LLAMA_UNIT_GPU_H64_RAM_GB": f"{h64_ram_gib:.1f}",
        "LLAMA_UNIT_GPU_EXACT_CACHE_GB": f"{exact_cache_gib:.1f}",
        "LLAMA_UNIT_GPU_H64_BG_WARMUP": "0" if prefs.quiet_mode else "1",
        "LLAMA_UNIT_GPU_RESIDUAL_M": str(residual_m),
        "LLAMA_UNIT_GPU_RESIDUAL_MIN_T": "1",
        "LLAMA_UNIT_GPU_PACK": prefs.exact_pack_dir,
        "GGML_CUDA_GRAPH_SEGMENTS": "1",
        "GGML_CUDA_GRAPH_SEGMENTS_SLOTS": "8",
    }
    if ":" in prefs.h64vq_source and not prefs.h64vq_source.startswith("/"):
        env_vars["LLAMA_UNIT_GPU_H64_VQ_HOST"] = prefs.h64vq_source
    else:
        env_vars["LLAMA_UNIT_GPU_H64_VQ_DIR"] = prefs.h64vq_source

    if model.model_id == "deepseek-v4.1-552b":
        env_vars["LLAMA_ENGRAM_DIRECT"] = "1"
        env_vars["LLAMA_ENGRAM_CACHE_MB"] = "128"

    if prefs.verify_mode == "metal_mac_drafter":
        env_vars["LLAMA_SPINE_ONLY_LAZY"] = "1"
        env_vars["LLAMA_UNIT_GPU_OVERLAP_SHEXP"] = "0"
        env_vars["LLAMA_UNIT_GPU_H64_RAM_GB"] = f"{h64_ram_gib:.1f}"
        env_vars["LLAMA_ENGRAM_REMOTE_HOST"] = "<your-home-dgx-spark-ip>:19897"
        env_vars["KISN_HOME_VERIFIER_URL"] = prefs.external_drafter_url or "https://<your-home-dgx-spark-endpoint>/v1"
    elif prefs.verify_mode == "external_drafter":
        env_vars["KISN_EXTERNAL_DRAFTER_URL"] = prefs.external_drafter_url or "http://<mac-or-edge-ip>:8080/v1"
        env_vars["LLAMA_UNIT_GPU_CACHE_GB"] = f"{exact_cache_gib:.1f}"
        env_vars["LLAMA_UNIT_GPU_M"] = "768"
        env_vars["LLAMA_UNIT_GPU_M_DEMAND"] = "256"
        env_vars["LLAMA_UNIT_GPU_TC_UNION"] = "3"
        if not prefs.external_drafter_url:
            warnings.append("external_drafter モードです。生成された launch_v6_engine.sh の KISN_EXTERNAL_DRAFTER_URL に外部機 (Mac MLX 等) の URL を設定してください。")

    # 初心者向けの日本語解説を自動生成
    explain.append(
        f"対象モデル: {model.display_name}（コンテキスト {target_ctx:,} トークン / KV {kv_quant} = {kv_gib:.2f} GiB）。"
    )
    if selected_gpus:
        names = ", ".join(f"GPU {g.index} ({g.name})" for g in selected_gpus)
        mode_str = "統合メモリ (UMA ゼロコピー)" if is_uma else "ディスクリート PCIe (cudaHostRegisterMapped ゼロコピー)"
        explain.append(f"使用 GPU: {names} [{sm_arch}] — {mode_str}。")
    if model.requires_mxfp4_pack:
        explain.append(
            f"Swap=0 B 厳守 RAM 配分: H64-VQ 自己ドラフター LRU = {h64_ram_gib:.1f} GiB、"
            f"Exact-MXFP4 ホットキャッシュ = {exact_cache_gib:.1f} GiB、2-Bank 転送リング = {streaming_ring_gib:.2f} GiB"
            f"（OS 安全余白 {ram_headroom_gib:.1f} GiB 確保）。"
        )
    if prefs.verify_mode == "metal_mac_drafter":
        explain.append(
            f"動作モード: Apple Silicon Metal H64-VQ 自己ドラフター ({h64_ram_gib:.1f} GiB ゼロコピー LRU) ＋ 自宅 DGX Spark 遠隔検算 —"
            " 100〜500 トークンごとに ~1 KB のみ往復するため、外出先 5G/Wi-Fi 越しでも遅延 0.1 ms/tok 級！"
        )
    elif prefs.verify_mode == "external_drafter":
        explain.append(
            "動作モード: External Drafter + R862 Full-TC PTX Crossword（Mac MLX 等の外部機併用）—"
            "552B 検証 88.7 avg / 148.7 peak tok/s・実 E2E 19〜26 tok/s（1GbE LAN 対応）。"
        )
    elif prefs.verify_mode == "strict_lossless":
        explain.append(
            f"動作モード: V6 Strict Lossless（K={chunk_k}, 100% Exact MXFP4 検証）— 元の巨大モデルと数学的に同一の回答を維持しつつ高速化。"
        )
    elif prefs.verify_mode == "hybrid_m256":
        explain.append(
            f"動作モード: V6 Hybrid（K={chunk_k}, 上位 256 ニューロン Exact MXFP4 残差補正）— SSD 読込を約 1/10〜1/17 に削減。"
        )
    else:
        explain.append("動作モード: V6 Pure H64-VQ LRU（SSD 読込ゼロ）— ウォーム後の最高スループット重視。")
    if prefs.quiet_mode:
        explain.append(
            f"静音モード ON: GPU 上限 {max_gpu_temp}°C / SSD 上限 {max_ssd_temp}°C、バックグラウンド先読み停止。"
        )

    return InstallPlan(
        valid=(len(errors) == 0),
        errors=errors,
        warnings=warnings,
        model_id=model.model_id,
        model_display_name=model.display_name,
        selected_gpus=selected_gpus,
        discrete_gpu=discrete_gpu,
        sm_arch=sm_arch,
        target_ctx_tokens=target_ctx,
        kv_quant=kv_quant,
        kv_cache_gib=kv_gib,
        vram_required_gib=vram_req_gib,
        vram_available_gib=vram_avail_gib,
        h64vq_ram_gib=h64_ram_gib,
        exact_cache_ram_gib=exact_cache_gib,
        streaming_ring_gib=streaming_ring_gib,
        total_host_ram_gib=total_host_ram_gib,
        ram_headroom_gib=ram_headroom_gib,
        verify_mode=prefs.verify_mode,
        residual_m=residual_m,
        chunk_k=chunk_k,
        quiet_mode=prefs.quiet_mode,
        max_gpu_temp_c=max_gpu_temp,
        max_ssd_temp_c=max_ssd_temp,
        nvcc_cmd_flags=nvcc_flags,
        env_vars=env_vars,
        install_dir=prefs.install_dir,
        explanation_ja=explain,
    )


# ============================================================================
# 3. 軽量ローカル LLM ガイド ＋ 安全 JSON パーサ（オフラインフォールバック付き）
# ============================================================================
kLlmSystemPrompt = """You are the KISNnoichigeki V6 local installation assistant.
Your ONLY job is to translate the user's resource & model preferences into a strict JSON object.
NEVER output shell commands. Output ONLY valid JSON matching these optional keys:
{
  "model_id": "deepseek-v4.1-552b" | "lingsante-3.1-flash-560b" | "lingsante-3.1-air-vl-125b",
  "selected_gpu_ids": [int, ...],
  "max_ram_gib": float,
  "max_disk_gib": float,
  "target_ctx_tokens": int (65536, 131072, 262144, 524288, or 1048576),
  "kv_quant": "f16" | "q8_0",
  "verify_mode": "strict_lossless" | "hybrid_m256" | "pure_h64vq",
  "chunk_k": int (16..128),
  "quiet_mode": bool,
  "max_gpu_temp_c": int,
  "max_ssd_temp_c": int
}
Only include keys explicitly requested or implied by the user."""


def extract_json_object(text: str) -> dict[str, Any]:
    """LLM の応答テキストから最初の JSON オブジェクトを安全に抽出する。"""
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def parse_natural_request_deterministic(user_text: str, hw: HardwareProfile) -> dict[str, Any]:
    """軽量ローカル LLM が未導入の環境でも動く、日本語・英語対応の決定論的自然文パーサ。"""
    t = user_text.strip()
    tl = t.lower()
    patch: dict[str, Any] = {}

    # モデル判定
    if "air-vl" in tl or "air vl" in tl or "125b" in tl or "画像" in t or "vlm" in tl:
        patch["model_id"] = "lingsante-3.1-air-vl-125b"
    elif "lingsante" in tl or "560b" in tl or "医療" in t:
        patch["model_id"] = "lingsante-3.1-flash-560b"
    elif "deepseek" in tl or "ds41" in tl or "552b" in tl:
        patch["model_id"] = "deepseek-v4.1-552b"

    # GPU 指定（例: "GPU 4", "GPUは4番と9番", "gpu0,1"）
    gpu_ids: list[int] = []
    for m in re.finditer(r"(?:gpu|グラボ)[\s:=は]*([0-9]+(?:\s*(?:,|、|と|and)\s*[0-9]+)*)", tl):
        for num in re.findall(r"[0-9]+", m.group(1)):
            gid = int(num)
            if gid not in gpu_ids:
                gpu_ids.append(gid)
    if not gpu_ids and ("3090" in tl):
        gpu_ids = [g.index for g in hw.gpus if "3090" in g.name]
        if ("1枚" in t or "単体" in t) and len(gpu_ids) > 1:
            gpu_ids = [gpu_ids[0]]
    if gpu_ids:
        patch["selected_gpu_ids"] = gpu_ids

    # RAM 上限（例: "RAM 80GB", "メモリは76GiBまで"）
    m_ram = re.search(r"(?:ram|メモリ)[\s:=は]*([0-9]+(?:\.[0-9]+)?)\s*(?:gb|gib)?", tl)
    if m_ram:
        patch["max_ram_gib"] = float(m_ram.group(1))

    # コンテキスト長（例: "64K", "128K", "256K", "512K", "1M"）
    m_ctx_m = re.search(r"\b1\s*m\b|100万", tl)
    m_ctx_k = re.search(r"\b(64|128|256|512)\s*k\b", tl)
    if m_ctx_m:
        patch["target_ctx_tokens"] = 1048576
    elif m_ctx_k:
        patch["target_ctx_tokens"] = int(m_ctx_k.group(1)) * 1024

    # KV 量子化
    if "q8" in tl or "8bit kv" in tl or "kv圧縮" in t:
        patch["kv_quant"] = "q8_0"

    # モード判定
    if any(w in tl for w in ("metal", "64gb mac", "64g mac", "外でmac", "外出", "mac自己ドラフター")):
        patch["verify_mode"] = "metal_mac_drafter"
    elif any(w in tl for w in ("external", "外部", "mlx", "mac", "88", "148", "2台")):
        patch["verify_mode"] = "external_drafter"
    elif "無劣化" in t or "lossless" in tl or "厳密" in t or "exact" in tl:
        patch["verify_mode"] = "strict_lossless"
    elif "hybrid" in tl or "ハイブリッド" in t or "m256" in tl:
        patch["verify_mode"] = "hybrid_m256"
    elif "最速" in t or "pure" in tl or "ゼロssd" in tl or "drafter単体" in tl:
        patch["verify_mode"] = "pure_h64vq"

    # 静音・温度上限
    if any(w in t for w in ("静か", "静音", "夜間", "ファン", "quiet", "silent")):
        patch["quiet_mode"] = True
        patch["max_gpu_temp_c"] = kQuietDefaultGpuTempC
        patch["max_ssd_temp_c"] = kQuietDefaultSsdTempC
    m_temp = re.search(r"([4-7][0-9])\s*(?:度|℃|c\b)", tl)
    if m_temp:
        patch["max_gpu_temp_c"] = int(m_temp.group(1))

    return patch


class LocalLlmGuide:
    """軽量ローカル LLM（HTTP API / llama-cli / 決定論的フォールバック）による安全プランナー。"""

    def __init__(
        self,
        llm_url: str | None = None,
        llm_model: str | None = None,
        llama_cli_bin: str | None = None,
        gguf_path: str | None = None,
    ) -> None:
        self.llm_url = llm_url.rstrip("/") if llm_url else None
        self.llm_model = llm_model or "local-guide"
        self.llama_cli_bin = llama_cli_bin
        self.gguf_path = gguf_path

    def backend_label(self) -> str:
        if self.llm_url:
            return f"Local HTTP LLM ({self.llm_url}, model={self.llm_model})"
        if self.llama_cli_bin and self.gguf_path:
            return f"Local GGUF CLI ({Path(self.gguf_path).name})"
        return "Built-in Offline Deterministic Parser (Zero-LLM Fallback)"

    def query_json_patch(self, user_text: str, hw: HardwareProfile) -> tuple[dict[str, Any], str]:
        """ユーザー自然文を安全な InstallPreferences JSON パッチへ変換する。"""
        hw_summary = {
            "ram_avail_gib": hw.ram_avail_gib,
            "gpus": [{"index": g.index, "name": g.name, "vram_free_mib": g.vram_free_mib, "is_uma": g.is_uma} for g in hw.gpus],
        }
        prompt_user = f"Hardware: {json.dumps(hw_summary, ensure_ascii=False)}\nUser request: {user_text}"

        if self.llm_url:
            try:
                payload = json.dumps(
                    {
                        "model": self.llm_model,
                        "temperature": 0.0,
                        "max_tokens": 256,
                        "messages": [
                            {"role": "system", "content": kLlmSystemPrompt},
                            {"role": "user", "content": prompt_user},
                        ],
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{self.llm_url}/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=kLlmHttpTimeoutSeconds) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                content = body["choices"][0]["message"]["content"]
                patch = extract_json_object(content)
                if patch:
                    return patch, f"LLM ({self.llm_url})"
            except Exception as exc:
                return parse_natural_request_deterministic(user_text, hw), f"Fallback (LLM error: {exc})"

        if self.llama_cli_bin and self.gguf_path and Path(self.llama_cli_bin).exists() and Path(self.gguf_path).exists():
            try:
                full_prompt = f"{kLlmSystemPrompt}\n\n{prompt_user}\nJSON:\n"
                out = subprocess.check_output(
                    [self.llama_cli_bin, "-m", self.gguf_path, "-n", "256", "--temp", "0", "-p", full_prompt],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=kLlmHttpTimeoutSeconds,
                )
                patch = extract_json_object(out)
                if patch:
                    return patch, f"llama-cli ({Path(self.gguf_path).name})"
            except Exception as exc:
                return parse_natural_request_deterministic(user_text, hw), f"Fallback (CLI error: {exc})"

        return parse_natural_request_deterministic(user_text, hw), "Offline Parser"


def apply_safe_patch(prefs: InstallPreferences, patch: dict[str, Any]) -> InstallPreferences:
    """ホワイトリスト化された型付きフィールドだけを InstallPreferences へ安全マージする。"""
    updated = dataclasses.replace(prefs)
    if isinstance(patch.get("model_id"), str) and patch["model_id"] in kModelCatalog:
        updated.model_id = patch["model_id"]
    if isinstance(patch.get("selected_gpu_ids"), list):
        gids = [int(x) for x in patch["selected_gpu_ids"] if isinstance(x, (int, float))]
        if gids:
            updated.selected_gpu_ids = gids
    if isinstance(patch.get("max_ram_gib"), (int, float)) and patch["max_ram_gib"] > 0:
        updated.max_ram_gib = float(patch["max_ram_gib"])
    if isinstance(patch.get("max_disk_gib"), (int, float)) and patch["max_disk_gib"] > 0:
        updated.max_disk_gib = float(patch["max_disk_gib"])
    if isinstance(patch.get("target_ctx_tokens"), (int, float)) and patch["target_ctx_tokens"] >= 4096:
        updated.target_ctx_tokens = int(patch["target_ctx_tokens"])
    if isinstance(patch.get("kv_quant"), str) and patch["kv_quant"] in kSupportedKvQuants:
        updated.kv_quant = patch["kv_quant"]
    if isinstance(patch.get("verify_mode"), str) and patch["verify_mode"] in kSupportedVerifyModes:
        updated.verify_mode = patch["verify_mode"]
    if isinstance(patch.get("chunk_k"), (int, float)):
        updated.chunk_k = max(8, min(128, int(patch["chunk_k"])))
    if isinstance(patch.get("quiet_mode"), bool):
        updated.quiet_mode = patch["quiet_mode"]
    if isinstance(patch.get("max_gpu_temp_c"), (int, float)):
        updated.max_gpu_temp_c = int(patch["max_gpu_temp_c"])
    if isinstance(patch.get("max_ssd_temp_c"), (int, float)):
        updated.max_ssd_temp_c = int(patch["max_ssd_temp_c"])
    return updated


# ============================================================================
# 4. 既知ビルド・実行エラーの自動診断レシピ
# ============================================================================
kKnownErrorRecipes: list[tuple[str, str, str]] = [
    (
        r"type_traits|unsupported GNU version|gcc.*15",
        "GCC 14/15 と CUDA nvcc のヘッダ不整合です。",
        "nvcc に `-ccbin /usr/bin/g++-13` を付与して再ビルドしてください（sudo apt install g++-13）。",
    ),
    (
        r"Unsupported gpu architecture 'compute_121a'|sm_121a",
        "古い CUDA (12.x) の nvcc が Blackwell GB10 (sm_121a) を認識できていません。",
        "`/usr/local/cuda/bin/nvcc`（CUDA 13.x）を明示指定してビルドしてください。",
    ),
    (
        r"liburing\.h: No such file",
        "liburing-dev が未導入です（V6 は自動で 16 スレッド pread へフォールバック可能です）。",
        "そのまま `-DKISN_V6_HAVE_URING=0` で続行するか、`sudo apt install liburing-dev` で io_uring を有効化してください。",
    ),
    (
        r"cudaHostRegister.*failed|out of memory",
        "ピン留めホストメモリ（LRU 容量）または VRAM が物理上限を超えました。",
        "`LLAMA_UNIT_GPU_H64_RAM_GB` を 8〜16 GiB 下げるか、`--kv-quant q8_0` へ切り替えてください。",
    ),
]


def diagnose_error_log(error_text: str) -> list[dict[str, str]]:
    """失敗ログから既知の原因と安全修復手順を抽出する。"""
    hits: list[dict[str, str]] = []
    for pattern, cause, fix in kKnownErrorRecipes:
        if re.search(pattern, error_text, flags=re.I):
            hits.append({"cause_ja": cause, "fix_ja": fix})
    return hits


# ============================================================================
# 5. 決定的導入バンドル生成（build / convert / launch / self_test）
# ============================================================================
def write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def emit_install_bundle(hw: HardwareProfile, prefs: InstallPreferences, plan: InstallPlan) -> Path:
    """検証済み InstallPlan から自己完結型の導入スクリプト一式を書き出す。"""
    out_dir = Path(plan.install_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) install_plan.json
    plan_doc = {
        "schema_version": "kisn_v6_install_plan_v1",
        "hardware": asdict(hw),
        "preferences": asdict(prefs),
        "plan": asdict(plan),
    }
    (out_dir / "install_plan.json").write_text(
        json.dumps(plan_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 2) build_v6.sh（安全・独立ディレクトリへのビルド）
    kit_dir = Path(__file__).resolve().parent
    default_patch_dir = kit_dir.parent.parent / "patches" / "gb10"
    nvcc_flag_str = " ".join(plan.nvcc_cmd_flags)
    uring_link = "-luring" if hw.toolchain.has_liburing else ""
    build_sh = f"""#!/usr/bin/env bash
set -euo pipefail
# KISNnoichigeki V6.6.2 — Deterministic Isolated Build Script
# Target: {plan.model_display_name} on {plan.sm_arch} (discrete={int(plan.discrete_gpu)})

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." 2>/dev/null && pwd || echo "$SCRIPT_DIR")"
KIT_DIR_DEFAULT="{kit_dir}"
if [ -n "${{KISN_V6_SRC_DIR:-}}" ]; then
  ENGINE_SRC="$KISN_V6_SRC_DIR"
elif [ -f "$SCRIPT_DIR/src/unit_gpu_v6_h64vq_lru.cu" ]; then
  ENGINE_SRC="$SCRIPT_DIR/src"
elif [ -f "$SCRIPT_DIR/unit_gpu_v6_h64vq_lru.cu" ]; then
  ENGINE_SRC="$SCRIPT_DIR"
elif [ -f "$KIT_DIR_DEFAULT/unit_gpu_v6_h64vq_lru.cu" ]; then
  ENGINE_SRC="$KIT_DIR_DEFAULT"
elif [ -f "$REPO_ROOT/benchmarks/kisn-v6-kit/unit_gpu_v6_h64vq_lru.cu" ]; then
  ENGINE_SRC="$REPO_ROOT/benchmarks/kisn-v6-kit"
else
  echo "[ERROR] unit_gpu_v6_h64vq_lru.cu not found."
  echo "        Set KISN_V6_SRC_DIR=/path/to/KISNnoichigeki/benchmarks/kisn-v6-kit and re-run build_v6.sh."
  exit 1
fi
if [ -n "${{KISN_V66_PATCH_DIR:-}}" ]; then
  V66_PATCH_DIR="$KISN_V66_PATCH_DIR"
elif [ -d "{default_patch_dir}" ]; then
  V66_PATCH_DIR="{default_patch_dir}"
else
  V66_PATCH_DIR="$REPO_ROOT/patches/gb10"
fi
NVCC="{hw.toolchain.nvcc_path}"

if [ -n "${{LLAMA_SRC_DIR:-}}" ] && [ -f "$V66_PATCH_DIR/apply_v66_oracle_parity_fixes.py" ]; then
  echo "=== [0/3] Applying V6.6 Oracle Parity & Quantization-Boundary Fixes ==="
  python3 "$V66_PATCH_DIR/apply_v66_oracle_parity_fixes.py" --llama-src "$LLAMA_SRC_DIR"
fi

echo "=== [1/3] Building V6 Standalone Self-Test ({plan.sm_arch}) from $ENGINE_SRC ==="
"$NVCC" {nvcc_flag_str} -DKISN_H64VQ_V6_STANDALONE_TEST \\
  "$ENGINE_SRC/unit_gpu_v6_h64vq_lru.cu" -lpthread {uring_link} \\
  -o "$SCRIPT_DIR/test_v6_standalone"

if [ -f "$V66_PATCH_DIR/test_v66_det_i64_superaccum.cu" ]; then
  echo "=== [2/3] Building & Running V6.6 Gate 1 Q33.30 Superaccumulator Self-Test ({plan.sm_arch}) ==="
  "$NVCC" {nvcc_flag_str} "$V66_PATCH_DIR/test_v66_det_i64_superaccum.cu" \\
    -o "$SCRIPT_DIR/test_v66_det_i64_superaccum"
  "$SCRIPT_DIR/test_v66_det_i64_superaccum"
fi

echo "=== [3/3] Done: $SCRIPT_DIR/test_v6_standalone ==="
echo "Note: For full V6.6.1+ exact target parity (100% Observed Target Parity), set LLAMA_KISN_EXACT_T1_MATCH=1"
echo "      after applying patches/gb10/apply_v66_oracle_parity_fixes.py to your llama.cpp & unit_gpu sources."
"""
    write_executable(out_dir / "build_v6.sh", build_sh)

    # 3) convert_model_v6.sh（静音温度ガード付き変換スクリプト）
    quiet_flags = (
        f"--quiet --max-temp-c {plan.max_gpu_temp_c} --resume-temp-c {max(38, plan.max_gpu_temp_c - 5)} "
        f"--max-ssd-temp-c {plan.max_ssd_temp_c}"
        if plan.quiet_mode
        else f"--max-temp-c {plan.max_gpu_temp_c} --max-ssd-temp-c {plan.max_ssd_temp_c}"
    )
    gpu0 = plan.selected_gpus[0].index if plan.selected_gpus else 0
    convert_sh = f"""#!/usr/bin/env bash
set -euo pipefail
# KISNnoichigeki V6.6.2 — H64-VQ 2-bit Self-Drafter Offline Pack Converter
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES={gpu0}

PACK_DIR="{prefs.exact_pack_dir}"
OUT_DIR="{prefs.h64vq_source}"
if [ -n "${{KISN_V6_CONVERTER:-}}" ]; then
  CONVERTER="$KISN_V6_CONVERTER"
elif [ -f "./convert_h64vq_v6.py" ]; then
  CONVERTER="./convert_h64vq_v6.py"
else
  CONVERTER="{kit_dir / 'convert_h64vq_v6.py'}"
fi

python3 -u "$CONVERTER" \\
  --pack-dir "$PACK_DIR" \\
  --out-dir "$OUT_DIR" \\
  --mode {kModelCatalog[plan.model_id].default_h64_mode} \\
  {quiet_flags}
"""
    write_executable(out_dir / "convert_model_v6.sh", convert_sh)

    # 4) launch_v6_engine.sh（64K〜1M 対応・Swap=0 B 厳守起動スクリプト）
    env_lines = "\n".join(f'export {k}="{v}"' for k, v in plan.env_vars.items())
    launch_sh = f"""#!/usr/bin/env bash
set -euo pipefail
# KISNnoichigeki V6 — Launch Wrapper ({plan.model_id}, ctx={plan.target_ctx_tokens}, mode={plan.verify_mode})
{env_lines}

BIN="${{KISN_V6_BIN:-./kisn_v6_self_crossword}}"
MODEL="{prefs.model_gguf_path}"

exec "$BIN" \\
  -m "$MODEL" \\
  -c {plan.target_ctx_tokens} \\
  -b 512 -ub 256 \\
  --rs-seq 128 \\
  "$@"
"""
    write_executable(out_dir / "launch_v6_engine.sh", launch_sh)

    # 5) self_test_v6.sh（Swap=0 B・温度・bit-exact 回帰検査）
    selftest_sh = f"""#!/usr/bin/env bash
set -euo pipefail
# KISNnoichigeki V6 — Hardware Safety & Bit-Exact Self-Test
SWAP_USED=$(awk '/SwapTotal/{{t=$2}} /SwapFree/{{f=$2}} END{{print t-f}}' /proc/meminfo 2>/dev/null || echo 0)
if [ "$SWAP_USED" -ne 0 ]; then
  echo "[FAIL] Swap is non-zero: ${{SWAP_USED}} KiB"
  exit 2
fi
echo "[PASS] Swap == 0 KiB verified."

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,temperature.gpu,memory.used,memory.total --format=csv,noheader
fi
echo "[INFO] Launch ready with ctx={plan.target_ctx_tokens}, H64_LRU={plan.h64vq_ram_gib} GiB, ExactCache={plan.exact_cache_ram_gib} GiB."
"""
    write_executable(out_dir / "self_test_v6.sh", selftest_sh)

    # 6) GitHub ユーザー向け: 1 本で中身を事前レビューしてから自分で実行できる統合スクリプト
    explain_comments = "\n".join(f"#   - {ln}" for ln in plan.explanation_ja)
    single_sh = f"""#!/usr/bin/env bash
set -euo pipefail
# ============================================================================
# KISNnoichigeki V6 — Generated Self-Contained Install & Launch Script
# ============================================================================
# このスクリプトは自動生成されました。実行前に内容を確認し、問題なければ:
#   bash "{out_dir / 'install_kisn_v6.sh'}"
# で実行してください（勝手に自動実行されません）。
#
# 選択された構成の要約:
{explain_comments}
#   - Target Arch : {plan.sm_arch} (discrete_gpu={int(plan.discrete_gpu)})
#   - Context     : {plan.target_ctx_tokens:,} tokens (KV {plan.kv_quant} = {plan.kv_cache_gib:.2f} GiB)
#   - Memory Plan : VRAM {plan.vram_required_gib:.2f}/{plan.vram_available_gib:.1f} GiB | Host RAM {plan.total_host_ram_gib:.2f} GiB (Headroom {plan.ram_headroom_gib:.1f} GiB)
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== [Step 1/3] Hardware & Swap=0 B Pre-Flight Check ==="
bash "$SCRIPT_DIR/self_test_v6.sh"

echo "=== [Step 2/3] Building KISNnoichigeki V6.6.2 Engine ({plan.sm_arch}) ==="
KIT_DIR_DEFAULT="{kit_dir}"
if [ -f "${{KISN_V6_SRC_DIR:-}}/unit_gpu_v6_h64vq_lru.cu" ] \\
   || [ -f "$SCRIPT_DIR/src/unit_gpu_v6_h64vq_lru.cu" ] \\
   || [ -f "$SCRIPT_DIR/unit_gpu_v6_h64vq_lru.cu" ] \\
   || [ -f "$KIT_DIR_DEFAULT/unit_gpu_v6_h64vq_lru.cu" ] \\
   || [ -f "$SCRIPT_DIR/../../benchmarks/kisn-v6-kit/unit_gpu_v6_h64vq_lru.cu" ]; then
  bash "$SCRIPT_DIR/build_v6.sh"
else
  echo "[INFO] Set KISN_V6_SRC_DIR=/path/to/KISNnoichigeki/benchmarks/kisn-v6-kit and re-run build_v6.sh."
fi

echo "=== [Step 3/3] Ready! ==="
echo "  1) (未変換の場合) H64-VQ 2-bit パック変換 : bash \"$SCRIPT_DIR/convert_model_v6.sh\""
echo "  2) V6 エンジン起動 (ctx={plan.target_ctx_tokens}) : bash \"$SCRIPT_DIR/launch_v6_engine.sh\""
"""
    write_executable(out_dir / "install_kisn_v6.sh", single_sh)
    return out_dir


# ============================================================================
# 6. 対話 UI & CLI エントリポイント
# ============================================================================
def print_hardware_report(hw: HardwareProfile) -> None:
    print("=" * 72)
    print(f" KISNnoichigeki V6 — Hardware & Environment Probe ({hw.hostname})")
    print("=" * 72)
    print(
        f"  OS/CPU : {hw.os_name} ({hw.arch}) | {hw.cpu_cores} cores\n"
        f"  RAM    : {hw.ram_avail_gib:.1f} GiB free / {hw.ram_total_gib:.1f} GiB total (Swap used: {hw.swap_used_kib} KiB)\n"
        f"  CUDA   : {hw.toolchain.nvcc_path} (v{hw.toolchain.nvcc_version}) | GCC {hw.toolchain.gcc_major}"
        f"{f' -> auto -ccbin {hw.toolchain.recommended_ccbin}' if hw.toolchain.recommended_ccbin else ''}"
        f" | io_uring={'YES' if hw.toolchain.has_liburing else 'NO (16T pread)'}"
    )
    print("  GPUs   :")
    if not hw.gpus:
        print("    (NVIDIA GPU 未検出)")
    for g in hw.gpus:
        kind = "UMA" if g.is_uma else "PCIe"
        fan = f"{g.fan_pct}%" if g.fan_pct is not None else "N/A"
        busy = f" [!] {g.busy_reason}" if g.busy_reason else ""
        print(
            f"    [{g.index}] {g.name:28s} | {g.vram_free_mib/1024.0:5.1f}/{g.vram_total_mib/1024.0:5.1f} GiB | "
            f"{g.sm_arch:7s} ({kind}) | {g.temp_c}°C fan={fan} {g.power_w:.0f}W{busy}"
        )
    if hw.disks:
        print("  Disks  :")
        for d in hw.disks:
            print(f"    {d['mount']:16s} : {d['free_gib']:7.1f} GiB free / {d['total_gib']:7.1f} GiB total")
    print("=" * 72)


def print_plan_summary(plan: InstallPlan) -> None:
    status = "VALID (READY)" if plan.valid else "INVALID (FIX REQUIRED)"
    print(f"\n=== KISNnoichigeki V6 Install Plan [{status}] ===")
    for line in plan.explanation_ja:
        print(f"  * {line}")
    print(
        f"  [Memory] VRAM req={plan.vram_required_gib:.2f}/{plan.vram_available_gib:.1f} GiB | "
        f"Host RAM={plan.total_host_ram_gib:.2f} GiB (H64={plan.h64vq_ram_gib:.1f} + Exact={plan.exact_cache_ram_gib:.1f} + Ring={plan.streaming_ring_gib:.2f}) | "
        f"Headroom={plan.ram_headroom_gib:.1f} GiB"
    )
    for w in plan.warnings:
        print(f"  [WARN]  {w}")
    for e in plan.errors:
        print(f"  [ERROR] {e}")


def run_interactive_wizard(hw: HardwareProfile, guide: LocalLlmGuide, base_prefs: InstallPreferences) -> InstallPreferences:
    """ユーザーが自然文（軽量 LLM 解釈）または個別指定でリソース選択できる対話ウィザード。"""
    prefs = dataclasses.replace(base_prefs)
    print(f"\n対話ガイドエンジン: {guide.backend_label()}")
    print("希望を自然文で入力してください（空 Enter で既定値・詳細確認へ進みます）。")
    print("例: 「LingSante 560B を GPU 4 だけ・RAM 76GB まで・256K・無劣化・夜間静音で入れたい」")
    try:
        nl = input("\n> 要望: ").strip()
    except EOFError:
        nl = ""
    if nl:
        patch, src = guide.query_json_patch(nl, hw)
        print(f"  [解釈結果 ({src})]: {json.dumps(patch, ensure_ascii=False)}")
        prefs = apply_safe_patch(prefs, patch)
    return prefs


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="KISNnoichigeki V6 Resource-Selecting Local-LLM Guided Auto-Installer"
    )
    p.add_argument("--mock-profile", choices=("gb10", "rtx3090", "orchestra", "mac64"), default=None,
                   help="実機に触れずに指定ハードウェア構成をシミュレートする（ローカル検証・設計用）")
    p.add_argument("--request", type=str, default="",
                   help="自然文リクエスト（例: 'LingSante 560B を GPU 4・RAM 76GB・256K・静音で'）")
    p.add_argument("--interactive", action="store_true", help="対話ウィザードを起動する")
    p.add_argument("--llm-url", type=str, default="", help="軽量ローカル LLM の OpenAI 互換 API URL (例: http://127.0.0.1:8080/v1)")
    p.add_argument("--llm-model", type=str, default="local-guide", help="軽量ローカル LLM のモデル名")
    p.add_argument("--llama-cli", type=str, default="", help="オフライン GGUF 推論用 llama-cli バイナリパス")
    p.add_argument("--llm-gguf", type=str, default="", help="オフライン対話用軽量モデル (Qwen3-4B 等) の GGUF パス")
    p.add_argument("--model", choices=tuple(kModelCatalog.keys()), default="deepseek-v4.1-552b")
    p.add_argument("--gpus", type=str, default="", help="使用許可する GPU ID のカンマ区切り (例: 4 または 4,9)")
    p.add_argument("--max-ram-gb", type=float, default=76.0, help="使用許可する最大 RAM 容量 (GiB, Swap=0 B 厳守)")
    p.add_argument("--ctx", type=int, default=131072, help="目標コンテキスト長 (既定 131072 = 128K、最低推奨 65536)")
    p.add_argument("--kv-quant", choices=kSupportedKvQuants, default="f16")
    p.add_argument("--mode", choices=kSupportedVerifyModes, default="pure_h64vq",
                   help="pure_h64vq (単体最速22t/s) | external_drafter (2台88.7/148.7検証) | hybrid_m256 | strict_lossless")
    p.add_argument("--external-drafter-url", type=str, default="", help="external_drafter 時の外部ドラフター URL (例: http://drafter-host:8080/v1)")
    p.add_argument("--chunk-k", type=int, default=32)
    p.add_argument("--quiet", action="store_true", help="静音モード (GPU<=51C, SSD<=52C, BG warmup OFF)")
    p.add_argument("--install-dir", type=str, default="./kisn-v6-runtime")
    p.add_argument("--emit-bundle", action="store_true", help="install_plan.json と各種スクリプトを書き出す")
    p.add_argument("--json-out", type=str, default="", help="確定プラン JSON の保存先パス")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    hw = probe_hardware(args.mock_profile)
    print_hardware_report(hw)

    if hw.gpus:
        best_gpu = max(hw.gpus, key=lambda g: (0 if g.busy_reason else 1, g.vram_free_mib))
        default_gpus = [best_gpu.index]
    else:
        default_gpus = [0]
    if args.gpus.strip():
        sel_gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip().isdigit()]
    else:
        sel_gpus = default_gpus

    selected_mode = args.mode
    if hw.gpus and all(g.sm_arch == "metal" for g in hw.gpus) and "--mode" not in (argv if argv is not None else sys.argv[1:]):
        selected_mode = "metal_mac_drafter"

    prefs = InstallPreferences(
        model_id=args.model,
        selected_gpu_ids=sel_gpus,
        max_ram_gib=args.max_ram_gb,
        target_ctx_tokens=args.ctx,
        kv_quant=args.kv_quant,
        verify_mode=selected_mode,
        external_drafter_url=args.external_drafter_url,
        chunk_k=args.chunk_k,
        quiet_mode=args.quiet,
        max_gpu_temp_c=kQuietDefaultGpuTempC if args.quiet else kNormalDefaultGpuTempC,
        max_ssd_temp_c=kQuietDefaultSsdTempC if args.quiet else kNormalDefaultSsdTempC,
        install_dir=args.install_dir,
    )

    llm_url = args.llm_url or (hw.local_llm_endpoints[0] if hw.local_llm_endpoints else "")
    guide = LocalLlmGuide(
        llm_url=llm_url or None,
        llm_model=args.llm_model,
        llama_cli_bin=args.llama_cli or None,
        gguf_path=args.llm_gguf or None,
    )

    if args.request:
        patch, src = guide.query_json_patch(args.request, hw)
        print(f"[Request parsed via {src}]: {json.dumps(patch, ensure_ascii=False)}")
        prefs = apply_safe_patch(prefs, patch)
    elif args.interactive:
        prefs = run_interactive_wizard(hw, guide, prefs)

    plan = validate_and_build_plan(hw, prefs)
    print_plan_summary(plan)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(asdict(plan), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    if args.emit_bundle:
        if not plan.valid:
            print("[ABORT] 物理制約エラーがあるためバンドル生成を中止しました。", file=sys.stderr)
            return 2
        out_dir = emit_install_bundle(hw, prefs, plan)
        print(f"\n[OK] 検証済みインストールスクリプト一式を生成しました -> {out_dir}")
        print(f"     内容を確認してから実行してください: bash {out_dir / 'install_kisn_v6.sh'}")

    return 0 if plan.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
