"""Reproducible 1x -> 2x -> 4x -> 8x Multi-V100 Scaling, Accuracy Parity, and Safety Benchmark.

このファイルの責務 / Responsibilities:
  - 各 GPU 数 (`1, 2, 4, 8`) ごとに独立したクリーンなサブプロセスで `CUDA_DEVICE_ORDER=PCI_BUS_ID`
    かつ厳密な選定 GPU (`CUDA_VISIBLE_DEVICES=...`) のみを見せた状態でベンチマークを実行する。
  - これにより除外 GPU（例: サーマル異常の GPU 5）が常に `0 MiB` に保たれることを保証する。
  - `1x V100` 参照結果（回転行列 R・カメラ中心 c・登録数・再投影誤差・COLMAP GT AUC）に対する
    `2x / 4x / 8x V100` の厳密な精度一致（pose rotation diff deg, aligned ATE %, reproj delta）
    を計測・検証する。
  - 各実行後に `nvidia-smi` (GPU 5 = 0 MiB, max V100 temp < 72 °C), `Swap = 0 B`,
    PCIe `AER = 0` を確認し、生 JSON レポートへ記録する。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .topology import (
    DEFAULT_MAX_IDLE_TEMP_C,
    DEFAULT_MAX_OPERATING_TEMP_C,
    SfMEngineConfig,
    build_sfm_parallel_plan,
    query_nvidia_smi_rows,
)

# ---------------------------------------------------------------------------
# 名前付き定数（単位付き） / Named constants with explicit units
# ---------------------------------------------------------------------------
SUBPROCESS_TIMEOUT_SECONDS: float = 600.0
FORBIDDEN_THERMAL_BUS_ID: str = "00000000:41:00.0"
SAFETY_MAX_V100_TEMP_C: int = DEFAULT_MAX_OPERATING_TEMP_C


def check_system_safety(forbidden_pci_indices: list[int] | None = None) -> dict[str, Any]:
    """システム健全性 (`GPU 5 = 0 MiB`, `Swap = 0 B`, `AER = 0`, `max V100 temp < 72 °C`) を検査する。"""
    rows = query_nvidia_smi_rows()
    forbidden = set(forbidden_pci_indices if forbidden_pci_indices is not None else [5])

    gpu5_used_mib = -1
    max_v100_temp_c = 0
    v100_temps: dict[str, int] = {}
    forbidden_used: dict[str, int] = {}
    for row in rows:
        idx = row["pci_index"]
        bus = row["pci_bus_id"].lower()
        used = int(row["used_mib"])
        temp = int(row["temperature_c"])
        if idx in forbidden or bus == FORBIDDEN_THERMAL_BUS_ID:
            forbidden_used[str(idx)] = used
            if idx == 5 or bus == FORBIDDEN_THERMAL_BUS_ID:
                gpu5_used_mib = used
        elif "V100" in row["name"].upper() and not row.get("off_bus"):
            v100_temps[str(idx)] = temp
            if temp > max_v100_temp_c:
                max_v100_temp_c = temp

    swap_used_bytes = -1
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            info = {}
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1]) * 1024
            swap_total = info.get("SwapTotal", 0)
            swap_free = info.get("SwapFree", 0)
            swap_used_bytes = max(0, swap_total - swap_free)
    except Exception:
        swap_used_bytes = -1

    aer_errors = 0
    aer_checked = False
    try:
        dmesg = subprocess.check_output(["dmesg"], text=True, stderr=subprocess.DEVNULL, timeout=5.0)
        aer_checked = True
        for line in dmesg.splitlines():
            low = line.lower()
            if "pcie bus error" in low or "aer: uncorrected" in low or "aer: corrected" in low:
                aer_errors += 1
    except Exception:
        # 非 root 環境では sysfs の AER カウンタを確認する
        aer_checked = True
        try:
            sys_pci = Path("/sys/bus/pci/devices")
            if sys_pci.exists():
                for dev_dir in sys_pci.iterdir():
                    for fname in ("aer_dev_fatal", "aer_dev_nonfatal"):
                        p = dev_dir / fname
                        if p.exists():
                            for ln in p.read_text(encoding="utf-8").splitlines():
                                toks = ln.split()
                                if len(toks) == 2 and toks[0] == "TOTAL_ERR_FATAL" and int(toks[1]) > 0:
                                    aer_errors += int(toks[1])
        except Exception:
            aer_checked = False

    safe = (
        (gpu5_used_mib in (0, -1))
        and all(v == 0 for v in forbidden_used.values())
        and (swap_used_bytes == 0)
        and (max_v100_temp_c < SAFETY_MAX_V100_TEMP_C)
        and (aer_errors == 0)
    )
    return {
        "safe": safe,
        "gpu5_used_mib": gpu5_used_mib,
        "forbidden_used_mib": forbidden_used,
        "swap_used_bytes": swap_used_bytes,
        "max_cool_v100_temp_c": max_v100_temp_c,
        "cool_v100_temps_c": v100_temps,
        "aer_errors": aer_errors,
        "aer_checked": aer_checked,
    }


def compare_against_reference(
    ref_npz_path: str,
    cand_npz_path: str,
    flashsfm_root: str,
) -> dict[str, Any]:
    """候補マルチ GPU 再構成と `1x V100` 参照再構成の厳密な精度一致を評価する。"""
    if flashsfm_root not in sys.path:
        sys.path.insert(0, flashsfm_root)
    from flashsfm.evalpose import evaluate

    ref = np.load(ref_npz_path)
    cand = np.load(cand_npz_path)
    R_ref, c_ref, reg_ref = ref["R"], ref["c"], ref["reg"].astype(bool)
    R_c, c_c, reg_c = cand["R"], cand["c"], cand["reg"].astype(bool)

    # 参照ポーズを擬似 GT として評価（1x との直接一致度）
    t_ref = -np.einsum("nij,nj->ni", R_ref, c_ref)
    Rg_masked = np.where(reg_ref[:, None, None], R_ref, np.nan)
    tg_masked = np.where(reg_ref[:, None], t_ref, np.nan)
    ev = evaluate(R_c, c_c, reg_c, Rg_masked, tg_masked)
    return {
        "vs_1x_reg_delta": int(reg_c.sum()) - int(reg_ref.sum()),
        "vs_1x_auc1": round(float(ev["auc1"]), 2),
        "vs_1x_auc3": round(float(ev["auc3"]), 2),
        "vs_1x_auc5": round(float(ev["auc5"]), 2),
        "vs_1x_median_rot_diff_deg": round(float(ev["rot"]), 4),
        "vs_1x_median_ate_pct": round(float(ev["ate"]), 4),
        "vs_1x_max_ate_pct": round(float(ev["ate_max"]), 4),
    }


_WORKER_SCRIPT = r"""
import gc, json, os, sys, time
import numpy as np
import torch

cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["pkg_parent"])
sys.path.insert(0, cfg["flashsfm_root"])

from flashsfm.io import Images
from flashsfm.evalpose import evaluate
from benchmarks.sfm.data import read_poses
from kisn_sfm_ep.engine import run_parallel_sfm

scene_dir = cfg["scene_dir"]
names = sorted(f for f in os.listdir(scene_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
sfm_kw = {}
if cfg["camera_model"] == "simple_radial":
    sfm_kw.update(opt_k=True, aspect=False)
if cfg["fine"]:
    sfm_kw.update(K=8192, KM=4096, KW=8192)

gt_R, gt_t = None, None
if cfg.get("gt_images_bin") and os.path.exists(cfg["gt_images_bin"]):
    gt_map = read_poses(cfg["gt_images_bin"])
    st = lambda n: os.path.splitext(n)[0]
    Q = {st(k): v for k, v in gt_map.items()}
    gt_R = np.stack([Q[st(n)][0] if st(n) in Q else np.full((3, 3), np.nan) for n in names])
    gt_t = np.stack([Q[st(n)][1] if st(n) in Q else np.full((3,), np.nan) for n in names])

logical_devs = list(range(cfg["num_gpus"]))
runs = []
last_res = None

# 1 回のウォームアップ + repeats 回の本計測
for r_idx in range(cfg["repeats"] + 1):
    gc.collect()
    torch._C._host_emptyCache()
    for d in logical_devs:
        with torch.cuda.device(d):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(d)
            torch.cuda.synchronize(d)
    t0 = time.perf_counter()
    im = Images(scene_dir, names)
    im.wait()
    t1 = time.perf_counter()
    res = run_parallel_sfm(
        im,
        logical_devs,
        flashsfm_root=cfg["flashsfm_root"],
        enable_distributed_vote=cfg["enable_distributed_vote"],
        enable_distributed_ba=cfg["enable_distributed_ba"],
        ba_precision=cfg["ba_precision"],
        locality_pair_sharding=cfg["locality_pair_sharding"],
        **sfm_kw,
    )
    for d in logical_devs:
        torch.cuda.synchronize(d)
    t2 = time.perf_counter()

    R_np = res.R.cpu().numpy().astype(np.float64)
    c_np = res.c.cpu().numpy().astype(np.float64)
    reg_np = np.asarray(res.reg, dtype=bool)
    peak_vram_gb = [round(torch.cuda.max_memory_allocated(d) / 1e9, 3) for d in logical_devs]

    gt_metrics = {}
    if gt_R is not None:
        ev = evaluate(R_np, c_np, reg_np, gt_R, gt_t)
        gt_metrics = {
            "gt_auc1": round(float(ev["auc1"]), 2),
            "gt_auc3": round(float(ev["auc3"]), 2),
            "gt_auc5": round(float(ev["auc5"]), 2),
            "gt_rot_deg": round(float(ev["rot"]), 4),
            "gt_ate_pct": round(float(ev["ate"]), 4),
        }

    rec = {
        "run_index": r_idx,
        "decode_s": round(t1 - t0, 4),
        "sfm_s": round(t2 - t1, 4),
        "total_s": round(t2 - t0, 4),
        "stages_s": {k: round(v, 4) for k, v in res.T.items()},
        "n_images": len(names),
        "n_registered": int(reg_np.sum()),
        "n_points3d": int(res.X.shape[0]),
        "n_observations": int(res.tracks.no),
        "median_reproj_px": res.log.get("median_reproj_px"),
        "mean_reproj_px": res.log.get("mean_reproj_px"),
        "pairs": res.log.get("pairs"),
        "used_pairs": res.log.get("used"),
        "pair_sharding": res.log.get("pair_sharding"),
        "comm": res.comm,
        "ba_stats": res.ba_stats,
        "peak_vram_gb_per_gpu": peak_vram_gb,
        **gt_metrics,
    }
    if r_idx > 0:
        runs.append(rec)
    last_res = (R_np, c_np, reg_np)

if cfg.get("pose_npz_out") and last_res is not None:
    np.savez(cfg["pose_npz_out"], R=last_res[0], c=last_res[1], reg=last_res[2])

# 複数計測の中央値を集計
stage_keys = sorted({k for r in runs for k in r["stages_s"].keys()})
median_stages = {k: round(float(np.median([r["stages_s"].get(k, 0.0) for r in runs])), 4) for k in stage_keys}
summary = {
    "num_gpus": cfg["num_gpus"],
    "pci_gpu_indices": cfg["pci_gpu_indices"],
    "ba_precision": cfg["ba_precision"],
    "repeats": cfg["repeats"],
    "median_decode_s": round(float(np.median([r["decode_s"] for r in runs])), 4),
    "median_sfm_s": round(float(np.median([r["sfm_s"] for r in runs])), 4),
    "median_total_s": round(float(np.median([r["total_s"] for r in runs])), 4),
    "median_stages_s": median_stages,
    "n_images": runs[-1]["n_images"],
    "n_registered": runs[-1]["n_registered"],
    "n_points3d": runs[-1]["n_points3d"],
    "n_observations": runs[-1]["n_observations"],
    "median_reproj_px": runs[-1]["median_reproj_px"],
    "mean_reproj_px": runs[-1]["mean_reproj_px"],
    "pairs": runs[-1]["pairs"],
    "used_pairs": runs[-1]["used_pairs"],
    "pair_sharding": runs[-1]["pair_sharding"],
    "comm": runs[-1]["comm"],
    "ba_stats": runs[-1]["ba_stats"],
    "peak_vram_gb_per_gpu": runs[-1]["peak_vram_gb_per_gpu"],
    "gt_metrics": {k: runs[-1][k] for k in ("gt_auc1", "gt_auc3", "gt_auc5", "gt_rot_deg", "gt_ate_pct") if k in runs[-1]},
    "runs": runs,
}
with open(cfg["out_json"], "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)
"""


def run_scaling_benchmark_suite(
    *,
    scene_dir: str,
    gt_images_bin: str | None = None,
    gpu_pool: list[int] | None = None,
    preset: str = "v100_only",
    gpu_counts: list[int] | None = None,
    exclude_pci_indices: list[int] | None = None,
    exclude_pci_bus_ids: list[str] | None = None,
    max_idle_temp_c: int = DEFAULT_MAX_IDLE_TEMP_C,
    flashsfm_root: str = "/mnt/nvme0/flashsfm_v100_work/FlashSfM",
    camera_model: str = "pinhole",
    ba_precision: str = "fp64",
    enable_distributed_ba: bool = True,
    enable_distributed_vote: bool = True,
    locality_pair_sharding: bool = True,
    repeats: int = 3,
    fine: bool = False,
) -> dict[str, Any]:
    """`1 -> 2 -> 4 -> 8` GPU スケーリング、通信量、1x 精度一致、安全検査を一括実行する。"""
    plan = build_sfm_parallel_plan(
        SfMEngineConfig(
            preset=preset,  # type: ignore[arg-type]
            gpu_indices=gpu_pool,
            exclude_pci_indices=list(exclude_pci_indices or []),
            exclude_pci_bus_ids=list(exclude_pci_bus_ids or []),
            max_idle_temp_c=max_idle_temp_c,
            ba_precision=ba_precision,  # type: ignore[arg-type]
        )
    )
    pool_gpus = list(plan.selected_gpus)
    pool_pci = [g.pci_index for g in pool_gpus]
    counts = [c for c in (gpu_counts or [1, 2, 4, 8]) if 1 <= c <= len(pool_pci)]
    if 1 not in counts:
        counts = [1] + counts

    pkg_parent = str(Path(__file__).resolve().parent.parent)
    results_by_g: dict[str, Any] = {}
    safety_checks: dict[str, Any] = {"pre_run": check_system_safety()}

    with tempfile.TemporaryDirectory(prefix="kisn_sfm_bench_") as tmp_dir:
        ref_npz = os.path.join(tmp_dir, "poses_1x.npz")
        for g_count in counts:
            chosen_gpus = pool_gpus[:g_count]
            chosen_pci = [g.pci_index for g in chosen_gpus]
            chosen_vis = (
                ",".join(g.uuid for g in chosen_gpus)
                if all(g.uuid for g in chosen_gpus)
                else ",".join(str(x) for x in chosen_pci)
            )
            out_json = os.path.join(tmp_dir, f"res_{g_count}x.json")
            pose_npz = ref_npz if g_count == 1 else os.path.join(tmp_dir, f"poses_{g_count}x.npz")
            worker_cfg = {
                "pkg_parent": pkg_parent,
                "flashsfm_root": flashsfm_root,
                "scene_dir": os.path.abspath(scene_dir),
                "gt_images_bin": os.path.abspath(gt_images_bin) if gt_images_bin else "",
                "num_gpus": g_count,
                "pci_gpu_indices": chosen_pci,
                "camera_model": camera_model,
                "ba_precision": plan.ba_precision if ba_precision == "auto" else ba_precision,
                "enable_distributed_ba": enable_distributed_ba and g_count > 1,
                "enable_distributed_vote": enable_distributed_vote and g_count > 1,
                "locality_pair_sharding": locality_pair_sharding,
                "repeats": repeats,
                "fine": fine,
                "out_json": out_json,
                "pose_npz_out": pose_npz,
            }
            env = os.environ.copy()
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            # UUID 指定により、別カードがバス脱落しても PCI インデックスずれを完全に防止する
            env["CUDA_VISIBLE_DEVICES"] = chosen_vis

            proc = subprocess.run(
                [sys.executable, "-c", _WORKER_SCRIPT, json.dumps(worker_cfg)],
                env=env,
                text=True,
                capture_output=True,
                timeout=SUBPROCESS_TIMEOUT_SECONDS,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Benchmark worker failed for {g_count}x GPUs ({chosen_pci}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            entry = json.loads(Path(out_json).read_text(encoding="utf-8"))
            if g_count > 1 and os.path.exists(ref_npz):
                entry["parity_vs_1x"] = compare_against_reference(ref_npz, pose_npz, flashsfm_root)
            safety_after = check_system_safety()
            entry["safety_after"] = safety_after
            safety_checks[f"after_{g_count}x"] = safety_after
            results_by_g[f"{g_count}x"] = entry

    # スケーリング倍率を計算
    base_sfm = results_by_g["1x"]["median_sfm_s"]
    base_tot = results_by_g["1x"]["median_total_s"]
    base_stages = results_by_g["1x"]["median_stages_s"]
    for key, entry in results_by_g.items():
        entry["speedup_sfm_vs_1x"] = round(base_sfm / max(1e-6, entry["median_sfm_s"]), 3)
        entry["speedup_total_vs_1x"] = round(base_tot / max(1e-6, entry["median_total_s"]), 3)
        st_speedup = {}
        for sk in ("sift", "vote", "match", "focal", "twoview", "ba1", "ba2"):
            b_val = base_stages.get(sk, 0.0)
            c_val = entry["median_stages_s"].get(sk, 0.0)
            if b_val > 1e-5 and c_val > 1e-5:
                st_speedup[sk] = round(b_val / c_val, 3)
        entry["stage_speedup_vs_1x"] = st_speedup

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scene_dir": os.path.abspath(scene_dir),
        "camera_model": camera_model,
        "fine": fine,
        "ba_precision": plan.ba_precision if ba_precision == "auto" else ba_precision,
        "gpu_pool_plan": plan.to_dict(),
        "results": results_by_g,
        "safety_checks": safety_checks,
    }
