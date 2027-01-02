"""Unit tests for GPU topology safety filtering and locality pair sharding.

テスト対象 / Tested invariants:
  1. サーマル異常 GPU (例: GPU 5, 0000:41:00.0, 46°C idle) や ECC エラー GPU が
     自動除外され、どのプリセットでも選定されないこと。
  2. `v100_only` プリセットが RTX 3090 (sm_86) を除外してクール V100 (sm_70) のみ選び、
     ネイティブ FP64 Schur BA を自動選択すること。
  3. `partition_pairs_locality` が全ペアを重複・欠落なく完全分割し、ランダム分割より
     ユニーク画像複製率を抑えること。
"""

from __future__ import annotations

import numpy as np

from kisn_sfm_ep.sharding import partition_pairs_locality
from kisn_sfm_ep.topology import (
    GPUInfo,
    SfMEngineConfig,
    build_sfm_parallel_plan,
    detect_gpu_topology,
)


def _mock_orchestra_gpus() -> list[GPUInfo]:
    """Orchestra 実機構成を模したテスト専用モック GPU リスト（11 枚）。"""
    return [
        GPUInfo(0, 0, "00000000:01:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 26, 0),
        GPUInfo(1, 1, "00000000:02:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 30, 0),
        GPUInfo(2, 2, "00000000:03:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 32, 0),
        GPUInfo(3, 3, "00000000:04:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 29, 0),
        GPUInfo(4, 4, "00000000:21:00.0", "NVIDIA GeForce RTX 3090", 8, 6, 24576, 24575, 1, 33, 0),
        GPUInfo(5, 5, "00000000:41:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 46, 0),
        GPUInfo(6, 6, "00000000:42:00.0", "NVIDIA GeForce RTX 3090", 8, 6, 24576, 24575, 1, 37, 0),
        GPUInfo(7, 7, "00000000:61:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 26, 0),
        GPUInfo(8, 8, "00000000:62:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 25, 0),
        GPUInfo(9, 9, "00000000:63:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 26, 0),
        GPUInfo(10, 10, "00000000:64:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 28, 0),
    ]


def test_gpu5_thermal_guard_excludes_hot_card() -> None:
    detected = detect_gpu_topology(mock_gpus=_mock_orchestra_gpus())
    gpu5 = [g for g in detected if g.pci_index == 5][0]
    assert not gpu5.healthy
    assert "thermal_guard" in gpu5.health_reason

    plan_v100 = build_sfm_parallel_plan(SfMEngineConfig(preset="v100_only"), detected_gpus=detected)
    selected_ids = [g.pci_index for g in plan_v100.selected_gpus]
    assert selected_ids == [0, 1, 2, 3, 7, 8, 9, 10]
    assert 5 not in selected_ids
    assert plan_v100.ba_precision == "fp64"


def test_ecc_fault_excluded_automatically() -> None:
    gpus = _mock_orchestra_gpus()
    gpus[2] = GPUInfo(2, 2, "00000000:03:00.0", "Tesla V100-SXM2-16GB", 7, 0, 16384, 16384, 0, 28, 3)
    detected = detect_gpu_topology(mock_gpus=gpus)
    gpu2 = [g for g in detected if g.pci_index == 2][0]
    assert not gpu2.healthy
    assert "ecc_uncorrected=3" in gpu2.health_reason


def test_locality_pair_sharding_exact_coverage_and_locality_gain() -> None:
    # 1D 軌道上の 400 画像（近傍 +-12 ペア）をシャッフルしてテスト
    rng = np.random.default_rng(42)
    N = 400
    perm = rng.permutation(N)
    pairs_list = []
    for i in range(N):
        for d in range(1, 13):
            j = (i + d) % N
            a, b = int(perm[i]), int(perm[j])
            if a > b:
                a, b = b, a
            pairs_list.append((a, b))
    pairs_np = np.unique(np.array(pairs_list, dtype=np.int32), axis=0)

    shards_loc, diag_loc = partition_pairs_locality(pairs_np, N, 8, use_locality=True)
    shards_naive, diag_naive = partition_pairs_locality(pairs_np, N, 8, use_locality=False)

    # 全ペアが重複・欠落なく完全に 1 回ずつ含まれることを検証
    recovered = np.concatenate([sh.orig_indices for sh in shards_loc])
    assert len(recovered) == len(pairs_np)
    assert np.array_equal(np.sort(recovered), np.arange(len(pairs_np)))
    for sh in shards_loc:
        reconstructed = sh.unique_images[sh.pairs_local]
        assert np.array_equal(reconstructed, sh.pairs_global)

    # シャッフル画像でも BFS 局所性分割は単純分割より複製率を大きく削減する
    assert diag_loc["replication_factor"] < diag_naive["replication_factor"] * 0.5


if __name__ == "__main__":
    test_gpu5_thermal_guard_excludes_hot_card()
    test_ecc_fault_excluded_automatically()
    test_locality_pair_sharding_exact_coverage_and_locality_gain()
    print("ALL UNIT TESTS PASSED")
