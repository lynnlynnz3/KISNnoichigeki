"""Reconstruction Exporters: poses.json, Nerfstudio transforms.json, and COLMAP text/bin.

このファイルの責務 / Responsibilities:
  - FlashSfM の再構成結果 (`R`, `c`, `fxy`, `intr`, `pp`, `X`, `tracks`, `reg`, `names`, `size`) を
    以下 4 形式で一貫出力する:
      1. `poses.json` (軽量なカメラ姿勢・内部パラメータ JSON)
      2. `transforms.json` (Nerfstudio / Instant-NGP / 3DGS 互換の OpenGL c2w 4x4 変換行列)
      3. COLMAP テキスト形式 (`cameras.txt`, `images.txt`, `points3D.txt`)
      4. COLMAP バイナリ形式 (`sparse/0/{cameras,images,points3D}.bin`, `points3D.ply`)
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np


def _rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """回転行列配列 [N, 3, 3] を正規化クォータニオン [N, 4] (w, x, y, z) へ変換する。"""
    R = R.astype(np.float64)
    K = np.empty((len(R), 4, 4), dtype=np.float64)
    K[:, 0, 0] = R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2]
    K[:, 1, 1] = R[:, 1, 1] - R[:, 0, 0] - R[:, 2, 2]
    K[:, 2, 2] = R[:, 2, 2] - R[:, 0, 0] - R[:, 1, 1]
    K[:, 3, 3] = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    K[:, 1, 0] = R[:, 1, 0] + R[:, 0, 1]
    K[:, 2, 0] = R[:, 2, 0] + R[:, 0, 2]
    K[:, 2, 1] = R[:, 2, 1] + R[:, 1, 2]
    K[:, 3, 0] = R[:, 2, 1] - R[:, 1, 2]
    K[:, 3, 1] = R[:, 0, 2] - R[:, 2, 0]
    K[:, 3, 2] = R[:, 1, 0] - R[:, 0, 1]
    _, v = np.linalg.eigh(K / 3.0)
    q = v[:, :, 3][:, [3, 0, 1, 2]]
    return q * np.where(q[:, :1] < 0, -1.0, 1.0)


def export_all_formats(
    res: Any,
    out_dir: str,
    write_colmap_bin_fn: Any | None = None,
) -> dict[str, str]:
    """再構成結果を `out_dir` 配下へ全形式書き出し、生成ファイルパス一覧を返す。"""
    os.makedirs(out_dir, exist_ok=True)
    R = res.R.cpu().numpy().astype(np.float64)
    c = res.c.cpu().numpy().astype(np.float64)
    t = -np.einsum("nij,nj->ni", R, c)
    q = _rot_to_quat_wxyz(R)
    X = res.X.cpu().numpy().astype(np.float64)
    pp = res.pp.cpu().numpy().astype(np.float64) if hasattr(res, "pp") else res.size.astype(np.float64) / 2.0
    fxy = res.fxy.cpu().numpy().astype(np.float64)
    dk = res.intr.cpu().numpy()[:, 1].astype(np.float64)
    ci = res.ci.cpu().numpy().astype(np.int64)
    reg = np.asarray(res.reg, dtype=bool)
    sizes = np.asarray(res.size, dtype=np.int64)
    names = list(res.names)

    # 1. poses.json
    poses_payload = {
        "num_images": len(names),
        "num_registered": int(reg.sum()),
        "num_points3d": int(len(X)),
        "cameras": [],
    }
    for i, fname in enumerate(names):
        g = int(ci[i])
        poses_payload["cameras"].append(
            {
                "image_id": i + 1,
                "name": fname,
                "registered": bool(reg[i]),
                "width": int(sizes[i, 0]),
                "height": int(sizes[i, 1]),
                "fx": float(fxy[g, 0]),
                "fy": float(fxy[g, 1]),
                "cx": float(pp[i, 0]),
                "cy": float(pp[i, 1]),
                "k1": float(dk[g]),
                "R_w2c": R[i].tolist(),
                "t_w2c": t[i].tolist(),
                "camera_center": c[i].tolist(),
                "q_wxyz": q[i].tolist(),
            }
        )
    poses_path = os.path.join(out_dir, "poses.json")
    with open(poses_path, "w", encoding="utf-8") as fh:
        json.dump(poses_payload, fh, indent=2)

    # 2. transforms.json (OpenGL camera-to-world 座標系: Y, Z 軸反転)
    frames = []
    flip_yz = np.diag([1.0, -1.0, -1.0])
    for i, fname in enumerate(names):
        if not reg[i]:
            continue
        g = int(ci[i])
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R[i].T @ flip_yz
        c2w[:3, 3] = c[i]
        frames.append(
            {
                "file_path": fname,
                "w": int(sizes[i, 0]),
                "h": int(sizes[i, 1]),
                "fl_x": float(fxy[g, 0]),
                "fl_y": float(fxy[g, 1]),
                "cx": float(pp[i, 0]),
                "cy": float(pp[i, 1]),
                "k1": float(dk[g]),
                "transform_matrix": c2w.tolist(),
            }
        )
    first_reg = int(np.nonzero(reg)[0][0]) if reg.any() else 0
    g0 = int(ci[first_reg])
    transforms_payload = {
        "camera_model": "OPENCV" if abs(float(dk[g0])) > 0 else "PINHOLE",
        "fl_x": float(fxy[g0, 0]),
        "fl_y": float(fxy[g0, 1]),
        "cx": float(pp[first_reg, 0]),
        "cy": float(pp[first_reg, 1]),
        "w": int(sizes[first_reg, 0]),
        "h": int(sizes[first_reg, 1]),
        "k1": float(dk[g0]),
        "frames": frames,
    }
    transforms_path = os.path.join(out_dir, "transforms.json")
    with open(transforms_path, "w", encoding="utf-8") as fh:
        json.dump(transforms_payload, fh, indent=2)

    # 3. COLMAP text files: cameras.txt, images.txt, points3D.txt
    cam_key: dict[tuple[int, int, int, float, float], int] = {}
    cam_id_of = [
        cam_key.setdefault((int(sizes[i, 0]), int(sizes[i, 1]), int(ci[i]), float(pp[i, 0]), float(pp[i, 1])), len(cam_key) + 1)
        for i in range(len(names))
    ]
    cameras_txt = os.path.join(out_dir, "cameras.txt")
    with open(cameras_txt, "w", encoding="utf-8") as fh:
        fh.write("# Camera list with one line of data per camera:\n")
        fh.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        for (w, h, g, px, py), cid in cam_key.items():
            if abs(float(dk[g])) > 0.0:
                fh.write(f"{cid} SIMPLE_RADIAL {w} {h} {fxy[g, 0]:.6f} {px:.6f} {py:.6f} {dk[g]:.8f}\n")
            else:
                fh.write(f"{cid} PINHOLE {w} {h} {fxy[g, 0]:.6f} {fxy[g, 1]:.6f} {px:.6f} {py:.6f}\n")

    # 観測点とトラック再投影誤差を集計
    tr = res.tracks
    oi = tr.img.cpu().numpy().astype(np.int64)
    oxy = tr.xy.cpu().numpy().astype(np.float64)
    ot = np.repeat(np.arange(len(X), dtype=np.int64), tr.len.cpu().numpy().astype(np.int64))
    keep = reg[oi]
    oi, oxy, ot = oi[keep], oxy[keep], ot[keep]

    P_cam = np.einsum("nij,nj->ni", R[oi], X[ot]) + t[oi]
    proj = P_cam[:, :2] / np.maximum(P_cam[:, 2:3], 1e-12)
    err_obs = np.linalg.norm(
        proj * (1.0 + dk[ci[oi]] * (proj * proj).sum(axis=1))[:, None] * fxy[ci[oi]] + pp[oi] - oxy,
        axis=1,
    )
    cnt = np.bincount(ot, minlength=len(X))
    err_pt = np.bincount(ot, weights=err_obs, minlength=len(X)) / np.maximum(cnt, 1)

    order_img = np.argsort(oi, kind="stable")
    oi_s, oxy_s, ot_s = oi[order_img], oxy[order_img], ot[order_img]
    starts = np.searchsorted(oi_s, np.arange(len(names) + 1))

    images_txt = os.path.join(out_dir, "images.txt")
    with open(images_txt, "w", encoding="utf-8") as fh:
        fh.write("# Image list with two lines of data per image:\n")
        fh.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        fh.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for i in np.nonzero(reg)[0]:
            s_i, e_i = int(starts[i]), int(starts[i + 1])
            fh.write(
                f"{i + 1} {q[i, 0]:.9f} {q[i, 1]:.9f} {q[i, 2]:.9f} {q[i, 3]:.9f} "
                f"{t[i, 0]:.9f} {t[i, 1]:.9f} {t[i, 2]:.9f} {cam_id_of[i]} {names[i]}\n"
            )
            pts_line = " ".join(f"{oxy_s[k, 0]:.3f} {oxy_s[k, 1]:.3f} {ot_s[k] + 1}" for k in range(s_i, e_i))
            fh.write(pts_line + "\n")

    # 2D スロット番号（images.txt の並びと一致）
    slot_in_img = np.empty(len(oi), dtype=np.int64)
    slot_in_img[order_img] = np.arange(len(oi), dtype=np.int64) - starts[oi_s]
    order_pt = np.argsort(ot, kind="stable")
    ot_p = ot[order_pt]
    oi_p = oi[order_pt]
    sl_p = slot_in_img[order_pt]
    pt_starts = np.searchsorted(ot_p, np.arange(len(X) + 1))

    points_txt = os.path.join(out_dir, "points3D.txt")
    with open(points_txt, "w", encoding="utf-8") as fh:
        fh.write("# 3D point list with one line of data per point:\n")
        fh.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        for j in range(len(X)):
            s_j, e_j = int(pt_starts[j]), int(pt_starts[j + 1])
            track_str = " ".join(f"{oi_p[k] + 1} {sl_p[k]}" for k in range(s_j, e_j))
            fh.write(
                f"{j + 1} {X[j, 0]:.6f} {X[j, 1]:.6f} {X[j, 2]:.6f} 128 128 128 {err_pt[j]:.6f} {track_str}\n"
            )

    out_files = {
        "poses_json": poses_path,
        "transforms_json": transforms_path,
        "cameras_txt": cameras_txt,
        "images_txt": images_txt,
        "points3D_txt": points_txt,
    }
    if write_colmap_bin_fn is not None:
        sparse_dir = os.path.join(out_dir, "sparse", "0")
        write_colmap_bin_fn(res, sparse_dir)
        out_files["sparse_bin_dir"] = sparse_dir
    return out_files
