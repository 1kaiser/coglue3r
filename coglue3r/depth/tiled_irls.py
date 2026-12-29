"""Tiled 3x3 high-resolution metric depth fusion with 2-pass IRLS affine alignment & raised-cosine feathering.

Anchors every tile strictly to MoGe-2's global metric depth map (meters) so the stitched full-resolution
output preserves metric scale in meters while recovering fine geometric relief. Zero try/except blocks.
"""

from dataclasses import dataclass
from typing import Callable, Tuple

import cv2
import numpy as np


@dataclass
class TiledDepthResult:
    depth_metric: np.ndarray
    mask: np.ndarray
    intrinsics_px: np.ndarray
    seam_mm_median: float
    lapvar_global: float
    lapvar_tiled: float
    tile_scales: np.ndarray
    tile_shifts: np.ndarray


def compute_laplacian_variance(depth: np.ndarray, mask: np.ndarray) -> float:
    d_fill = np.where(mask & np.isfinite(depth), depth, 0.0).astype(np.float32)
    z_med = float(np.median(d_fill[mask])) if np.any(mask) else 1.0
    d_norm = d_fill / max(z_med, 1e-6)
    lap = cv2.Laplacian(d_norm, cv2.CV_32F, ksize=3)
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    if int(eroded.sum()) < 64:
        return 0.0
    return float(np.var(lap[eroded]))


def _compute_tile_boxes(h: int, w: int, grid: Tuple[int, int] = (3, 3), overlap: float = 0.25):
    gh, gw = grid
    th = int(np.ceil(h / (gh - (gh - 1) * overlap)))
    tw = int(np.ceil(w / (gw - (gw - 1) * overlap)))
    th = min(th, h)
    tw = min(tw, w)
    ys = np.round(np.linspace(0, h - th, gh)).astype(int).tolist() if gh > 1 else [0]
    xs = np.round(np.linspace(0, w - tw, gw)).astype(int).tolist() if gw > 1 else [0]
    boxes = []
    for gy, y0 in enumerate(ys):
        for gx, x0 in enumerate(xs):
            boxes.append((gy, gx, y0, y0 + th, x0, x0 + tw))
    return boxes


def _raised_cosine_weight_2d(h: int, w: int) -> np.ndarray:
    wy = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(h, dtype=np.float32) + 0.5) / h)
    wx = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(w, dtype=np.float32) + 0.5) / w)
    wt = np.outer(wy, wx)
    return np.maximum(wt, 1e-3).astype(np.float32)


def estimate_affine_irls(
    z_tile: np.ndarray,
    z_ref: np.ndarray,
    valid: np.ndarray,
    trim_quantile: float = 0.85,
) -> Tuple[float, float]:
    zt = z_tile[valid].astype(np.float64)
    zr = z_ref[valid].astype(np.float64)
    if zt.size < 64:
        return 1.0, 0.0
    if zt.size > 40000:
        idx = np.linspace(0, zt.size - 1, 40000, dtype=np.int64)
        zt, zr = zt[idx], zr[idx]

    # Pass 1: closed-form ordinary least squares
    a_mat = np.stack([zt, np.ones_like(zt)], axis=-1)
    sol, _, _, _ = np.linalg.lstsq(a_mat, zr, rcond=None)
    a, b = float(sol[0]), float(sol[1])
    if not (0.2 <= a <= 5.0):
        a = float(np.median(zr) / max(float(np.median(zt)), 1e-6))
        b = 0.0

    # Pass 2: q85 residual trimming IRLS
    resid = np.abs(a * zt + b - zr)
    thresh = float(np.quantile(resid, trim_quantile))
    keep = resid <= max(thresh, 1e-5)
    if int(keep.sum()) >= 32:
        sol2, _, _, _ = np.linalg.lstsq(a_mat[keep], zr[keep], rcond=None)
        a2, b2 = float(sol2[0]), float(sol2[1])
        if 0.2 <= a2 <= 5.0:
            a, b = a2, b2
    return a, b


def fuse_tiled_metric_depth(
    img_full_rgb: np.ndarray,
    z_global_metric: np.ndarray,
    mask_global: np.ndarray,
    k_global_norm: np.ndarray,
    predict_tile_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    grid: Tuple[int, int] = (3, 3),
    overlap: float = 0.25,
    irls_quantile: float = 0.85,
) -> TiledDepthResult:
    full_h, full_w, _ = img_full_rgb.shape
    z_ref_full = cv2.resize(z_global_metric.astype(np.float32), (full_w, full_h), interpolation=cv2.INTER_LINEAR)
    m_ref_full = cv2.resize(mask_global.astype(np.uint8), (full_w, full_h), interpolation=cv2.INTER_NEAREST) > 0

    boxes = _compute_tile_boxes(full_h, full_w, grid=grid, overlap=overlap)
    accum_z = np.zeros((full_h, full_w), dtype=np.float32)
    accum_w = np.zeros((full_h, full_w), dtype=np.float32)
    accum_sq = np.zeros((full_h, full_w), dtype=np.float32)
    overlap_cnt = np.zeros((full_h, full_w), dtype=np.uint8)
    tile_scales = []
    tile_shifts = []

    for _, _, y0, y1, x0, x1 in boxes:
        th, tw = y1 - y0, x1 - x0
        crop_rgb = img_full_rgb[y0:y1, x0:x1]
        z_tile, m_tile = predict_tile_fn(crop_rgb)
        if z_tile.shape != (th, tw):
            z_tile = cv2.resize(z_tile.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
            m_tile = cv2.resize(m_tile.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
        ref_crop = z_ref_full[y0:y1, x0:x1]
        valid = m_tile & m_ref_full[y0:y1, x0:x1] & np.isfinite(z_tile) & np.isfinite(ref_crop) & (z_tile > 0.0) & (ref_crop > 0.0)
        a, b = estimate_affine_irls(z_tile, ref_crop, valid, trim_quantile=irls_quantile)
        tile_scales.append(a)
        tile_shifts.append(b)

        z_al = np.clip(a * z_tile.astype(np.float32) + b, 1e-3, 1e4)
        w2d = _raised_cosine_weight_2d(th, tw) * valid.astype(np.float32)
        accum_z[y0:y1, x0:x1] += w2d * z_al
        accum_w[y0:y1, x0:x1] += w2d
        accum_sq[y0:y1, x0:x1] += w2d * (z_al ** 2)
        overlap_cnt[y0:y1, x0:x1] += valid.astype(np.uint8)

    has_w = accum_w > 1e-5
    depth_fused = np.where(has_w, accum_z / np.maximum(accum_w, 1e-5), z_ref_full).astype(np.float32)
    ov_mask = has_w & (overlap_cnt >= 2)
    if int(ov_mask.sum()) >= 64:
        var_ov = np.maximum(accum_sq[ov_mask] / np.maximum(accum_w[ov_mask], 1e-5) - depth_fused[ov_mask] ** 2, 0.0)
        seam_mm = float(np.median(np.sqrt(var_ov)) * 1000.0)
    else:
        seam_mm = 0.0

    fx_px = float(k_global_norm[0, 0] * full_w)
    fy_px = float(k_global_norm[1, 1] * full_h)
    cx_px = float(k_global_norm[0, 2] * full_w)
    cy_px = float(k_global_norm[1, 2] * full_h)
    k_full = np.array([[fx_px, 0.0, cx_px], [0.0, fy_px, cy_px], [0.0, 0.0, 1.0]], dtype=np.float64)

    mask_out = m_ref_full & has_w & np.isfinite(depth_fused) & (depth_fused > 0.0)
    lap_g = compute_laplacian_variance(z_ref_full, mask_out)
    lap_t = compute_laplacian_variance(depth_fused, mask_out)

    return TiledDepthResult(
        depth_metric=depth_fused,
        mask=mask_out,
        intrinsics_px=k_full,
        seam_mm_median=seam_mm,
        lapvar_global=lap_g,
        lapvar_tiled=lap_t,
        tile_scales=np.asarray(tile_scales, dtype=np.float32),
        tile_shifts=np.asarray(tile_shifts, dtype=np.float32),
    )


def voxelize_uint64(
    xyz: np.ndarray,
    rgb: np.ndarray,
    nrm: np.ndarray,
    voxel_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if xyz.shape[0] == 0:
        return xyz, rgb, nrm
    q = np.floor(xyz.astype(np.float64) / voxel_m).astype(np.int64)
    q -= q.min(axis=0, keepdims=True)
    # Offset-packed 21-bit signed axes -> lossless uint64 hash
    qx = np.clip(q[:, 0], 0, (1 << 21) - 1).astype(np.uint64)
    qy = np.clip(q[:, 1], 0, (1 << 21) - 1).astype(np.uint64)
    qz = np.clip(q[:, 2], 0, (1 << 21) - 1).astype(np.uint64)
    keys = (qx << np.uint64(42)) | (qy << np.uint64(21)) | qz
    _, uniq_idx = np.unique(keys, return_index=True)
    return xyz[uniq_idx].astype(np.float32), rgb[uniq_idx].astype(np.uint8), nrm[uniq_idx].astype(np.float32)


def unproject_and_voxelize_strips(
    img_rgb: np.ndarray,
    depth_metric: np.ndarray,
    mask: np.ndarray,
    k_px: np.ndarray,
    voxel_m: float = 0.006,
    n_strips: int = 3,
    edge_grad_max: float = 0.05,
    depth_pct_max: float = 98.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = depth_metric.shape
    fx, fy, cx, cy = float(k_px[0, 0]), float(k_px[1, 1]), float(k_px[0, 2]), float(k_px[1, 2])
    valid_all = mask & np.isfinite(depth_metric) & (depth_metric > 1e-3)
    if not np.any(valid_all):
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.float32),
        )
    z_cap = float(np.percentile(depth_metric[valid_all], depth_pct_max))
    gz_y = np.gradient(np.where(valid_all, depth_metric, z_cap).astype(np.float32), axis=0)
    gz_x = np.gradient(np.where(valid_all, depth_metric, z_cap).astype(np.float32), axis=1)
    rel_g = np.hypot(gz_x, gz_y) / np.maximum(depth_metric, 1e-3)
    keep_all = valid_all & (depth_metric <= z_cap) & (rel_g <= edge_grad_max)

    strip_edges = np.linspace(0, h, n_strips + 1, dtype=int)
    xyz_parts, rgb_parts, nrm_parts = [], [], []

    for si in range(n_strips):
        y0, y1 = int(strip_edges[si]), int(strip_edges[si + 1])
        m_s = keep_all[y0:y1]
        if not np.any(m_s):
            continue
        z_s = depth_metric[y0:y1].astype(np.float32)
        ys, xs = np.mgrid[y0:y1, 0:w].astype(np.float32)
        x_s = (xs - cx) / fx * z_s
        y_s = (ys - cy) / fy * z_s
        pts_s = np.stack([x_s, y_s, z_s], axis=-1)

        # Analytical surface normals via local finite differences, oriented toward camera (nz <= 0)
        dx_v = np.zeros_like(pts_s)
        dy_v = np.zeros_like(pts_s)
        dx_v[:, 1:-1] = pts_s[:, 2:] - pts_s[:, :-2]
        dy_v[1:-1, :] = pts_s[2:, :] - pts_s[:-2, :]
        nrm_s = np.cross(dx_v, dy_v)
        nlen = np.linalg.norm(nrm_s, axis=-1, keepdims=True)
        nrm_s = nrm_s / np.maximum(nlen, 1e-8)
        flip = nrm_s[..., 2] > 0.0
        nrm_s[flip] = -nrm_s[flip]

        vx, vr, vn = voxelize_uint64(pts_s[m_s], img_rgb[y0:y1][m_s], nrm_s[m_s], voxel_m)
        xyz_parts.append(vx)
        rgb_parts.append(vr)
        nrm_parts.append(vn)

    if not xyz_parts:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.float32),
        )
    return voxelize_uint64(
        np.concatenate(xyz_parts, axis=0),
        np.concatenate(rgb_parts, axis=0),
        np.concatenate(nrm_parts, axis=0),
        voxel_m,
    )
