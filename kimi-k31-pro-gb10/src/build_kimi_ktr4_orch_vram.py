#!/usr/bin/env python3
"""Isolated Builder for Kimi V8/KTR4 RDMA Bus Server + Silent V100 HBM2 Tier-2 Cache on Orchestra.

責務 (Responsibility):
  - 稼働中の `/tmp/kimi_v8_rdma_orch/kimi_v8_rdma_bus_server` を一切改変せず、
    隔離コピー `/tmp/kimi_v8_rdma_orch/kimi_v8_rdma_bus_server_vram.cpp` を生成して
    `kimi_v8_vram_tier_cache.h` (`--vram-cache-gpus 0,1,2,3,6,7 --vram-cache-mib-per-gpu 14336`)
    を組み込んだバイナリ `kimi_v8_rdma_bus_server_vram` をビルドする。
  - `--vram-cache-gpus` 未指定時は CUDA を一切初期化しない (既定 OFF オプトイン規約)。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

kOrchDir = Path("/tmp/kimi_v8_rdma_orch")


def replace_once(src: str, target: str, replacement: str, label: str) -> str:
    cnt = src.count(target)
    if cnt != 1:
        raise RuntimeError(f"Anchor '{label}' expected 1 match, found {cnt}")
    return src.replace(target, replacement, 1)


def main() -> int:
    src = (kOrchDir / "kimi_v8_rdma_bus_server.cpp").read_text(encoding="utf-8")

    # 1. Include kimi_v8_vram_tier_cache.h and add kRdmaFileKindDs41Hot = 5u (/ds41_exact_pack/hot-XX.bin)
    src = replace_once(
        src,
        '#include "kimi_v8_bus_rdma_proto.h"\n',
        '#include "kimi_v8_bus_rdma_proto.h"\n#include "kimi_v8_vram_tier_cache.h"\n#include <sstream>\n',
        "include vram_tier_cache",
    )
    src = replace_once(
        src,
        "constexpr uint32_t kV8FileKindCount       = 5u;     // SQ2, Fine, Spine, GlobalSpine, KTR3\n",
        "constexpr uint32_t kRdmaFileKindDs41Hot   = 5u;     // <store_root>/ds41_exact_pack/hot-XX.bin (0..39)\n"
        "constexpr uint32_t kV8FileKindCount       = 6u;     // SQ2, Fine, Spine, GlobalSpine, KTR3, DS41Exact\n",
        "add kRdmaFileKindDs41Hot count",
    )
    src = replace_once(
        src,
        "    if (file_kind == kRdmaFileKindKtr3) {\n"
        "        char buf[64];\n"
        "        std::snprintf(buf, sizeof(buf), \"/moe/layer_%02u_ktr3.bin\", layer_idx);\n"
        "        return store_root + buf;\n"
        "    }",
        "    if (file_kind == kRdmaFileKindKtr3) {\n"
        "        char buf[64];\n"
        "        std::snprintf(buf, sizeof(buf), \"/moe/layer_%02u_ktr3.bin\", layer_idx);\n"
        "        return store_root + buf;\n"
        "    }\n"
        "    if (file_kind == kRdmaFileKindDs41Hot) {\n"
        "        char buf[64];\n"
        "        std::snprintf(buf, sizeof(buf), \"/ds41_exact_pack/hot-%02u.bin\", layer_idx);\n"
        "        return store_root + buf;\n"
        "    }",
        "resolve_v8_file_path ds41_exact_pack",
    )
    src = replace_once(
        src,
        "            const uint32_t end_l = (kind == kRdmaFileKindGlobalSpine) ? 1u : kKimiNumLayersTotal;",
        "            const uint32_t end_l = (kind == kRdmaFileKindGlobalSpine) ? 1u : (kind == kRdmaFileKindDs41Hot ? 40u : kKimiNumLayersTotal);",
        "open_store ds41 40 layers",
    )

    # 2. Add vram_cache_gpus + vram_cache_mib_per_gpu to ServerConfig
    src = replace_once(
        src,
        "    uint32_t    dram_cache_mib = kDefaultDramCacheMib;\n",
        "    uint32_t    dram_cache_mib = kDefaultDramCacheMib;\n"
        "    std::vector<int> vram_cache_gpus;\n"
        "    uint32_t    vram_cache_mib_per_gpu = 14336u;\n",
        "ServerConfig vram fields",
    )

    # 3. Wire MultiGpuVramSlabCache into parallel_fetch_p0_items
    src = replace_once(
        src,
        "bool parallel_fetch_p0_items(\n"
        "    const PreopenedFileTableV8& files,\n"
        "    ShardedDramCache& dram_cache,",
        "bool parallel_fetch_p0_items(\n"
        "    const PreopenedFileTableV8& files,\n"
        "    ShardedDramCache& dram_cache,\n"
        "    MultiGpuVramSlabCache& vram_cache,",
        "parallel_fetch_p0_items sig",
    )
    src = replace_once(
        src,
        "        if (dram_cache.copy_if_present_p0(key, dst)) {\n"
        "            hit_b.fetch_add(it.bytes, std::memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        const OpenedFileEntry* fe = files.lookup(it.file_id);",
        "        if (dram_cache.copy_if_present_p0(key, dst)) {\n"
        "            hit_b.fetch_add(it.bytes, std::memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (vram_cache.copy_if_present(key, dst)) {\n"
        "            hit_b.fetch_add(it.bytes, std::memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        const OpenedFileEntry* fe = files.lookup(it.file_id);",
        "parallel_fetch_p0_items vram lookup",
    )
    src = replace_once(
        src,
        "        (void)dram_cache.insert_bytes(key, dst, /*is_p1=*/false);\n    };",
        "        (void)dram_cache.insert_bytes(key, dst, /*is_p1=*/false);\n"
        "        (void)vram_cache.insert_bytes(key, dst);\n    };",
        "parallel_fetch_p0_items vram insert",
    )

    # 4. Thread vram_cache through serve_client_session
    src = replace_once(
        src,
        "void serve_client_session(\n"
        "    int client_fd,\n"
        "    const ServerConfig& cfg,\n"
        "    const PreopenedFileTableV8& files,\n"
        "    ShardedDramCache& dram_cache,",
        "void serve_client_session(\n"
        "    int client_fd,\n"
        "    const ServerConfig& cfg,\n"
        "    const PreopenedFileTableV8& files,\n"
        "    ShardedDramCache& dram_cache,\n"
        "    MultiGpuVramSlabCache& vram_cache,",
        "serve_client_session sig",
    )
    src = replace_once(
        src,
        "if (!parallel_fetch_p0_items(files, dram_cache, items, staging.ptr, cfg.threads, dram_hit_b, nvme_miss_b)) {",
        "if (!parallel_fetch_p0_items(files, dram_cache, vram_cache, items, staging.ptr, cfg.threads, dram_hit_b, nvme_miss_b)) {",
        "serve_client_session call parallel_fetch",
    )

    # 5. Parse --vram-cache-gpus and --vram-cache-mib-per-gpu
    src = replace_once(
        src,
        '        } else if (a == "--dram-cache-mib") {\n'
        '            const char* v = need_val("--dram-cache-mib"); if (!v) return false; cfg.dram_cache_mib = static_cast<uint32_t>(std::max(0, std::atoi(v)));',
        '        } else if (a == "--dram-cache-mib") {\n'
        '            const char* v = need_val("--dram-cache-mib"); if (!v) return false; cfg.dram_cache_mib = static_cast<uint32_t>(std::max(0, std::atoi(v)));\n'
        '        } else if (a == "--vram-cache-gpus") {\n'
        '            const char* v = need_val("--vram-cache-gpus"); if (!v) return false;\n'
        '            cfg.vram_cache_gpus.clear();\n'
        '            std::stringstream ss(v); std::string tok;\n'
        '            while (std::getline(ss, tok, \',\')) { if (!tok.empty()) cfg.vram_cache_gpus.push_back(std::atoi(tok.c_str())); }\n'
        '        } else if (a == "--vram-cache-mib-per-gpu") {\n'
        '            const char* v = need_val("--vram-cache-mib-per-gpu"); if (!v) return false; cfg.vram_cache_mib_per_gpu = static_cast<uint32_t>(std::max(0, std::atoi(v)));',
        "parse_args vram flags",
    )

    # 6. Instantiate and pass vram_cache in main()
    src = replace_once(
        src,
        "    ShardedDramCache dram_cache(static_cast<uint64_t>(cfg.dram_cache_mib) * kBytesPerMib);\n",
        "    ::setenv(\"CUDA_DEVICE_ORDER\", \"PCI_BUS_ID\", 1);\n"
        "    ShardedDramCache dram_cache(static_cast<uint64_t>(cfg.dram_cache_mib) * kBytesPerMib);\n"
        "    MultiGpuVramSlabCache vram_cache;\n"
        "    if (!cfg.vram_cache_gpus.empty() && !vram_cache.init(cfg.vram_cache_gpus, cfg.vram_cache_mib_per_gpu)) {\n"
        "        std::fprintf(stderr, \"[V8-RDMA-SERVER][ERR] Failed to initialize V100 VRAM Tier-2 cache\\n\");\n"
        "        return 1;\n"
        "    }\n",
        "main init vram_cache",
    )
    src = replace_once(
        src,
        "serve_client_session(cli_fd, cfg, files, dram_cache, arbiter, staging);",
        "serve_client_session(cli_fd, cfg, files, dram_cache, vram_cache, arbiter, staging);",
        "main pass vram_cache",
    )

    out_cpp = kOrchDir / "kimi_v8_rdma_bus_server_vram.cpp"
    out_bin = kOrchDir / "kimi_v8_rdma_bus_server_vram"
    out_cpp.write_text(src, encoding="utf-8")

    # Find CUDA include/lib dirs on Orchestra
    cuda_inc = "/usr/local/cuda/include"
    cuda_lib = "/usr/local/cuda/lib64"
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DKIMI_V7_ENABLE_RDMA",
        "-DKIMI_V8_ENABLE_VRAM_CACHE",
        f"-I{kOrchDir}",
        f"-I{cuda_inc}",
        str(out_cpp),
        "-o",
        str(out_bin),
        f"-L{cuda_lib}",
        f"-Wl,-rpath,{cuda_lib}",
        "-lcudart",
        "-libverbs",
        "-lpthread",
    ]
    print("[BUILD] Compiling kimi_v8_rdma_bus_server_vram (-Wall -Wextra -Werror)...", flush=True)
    subprocess.run(cmd, check=True)
    print(f"[DONE] Built {out_bin} ({out_bin.stat().st_size / 1024.0:.1f} KiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
