"""Two-stage multi-scale Tukey point-to-plane ICP + trimmed Sim(3) polish + bounded anchor ring.

Pure NumPy/SciPy (no Open3D/PyTorch dependency, zero try/except blocks).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .sim3_ransac_jax import umeyama_sim3_np


@dataclass
class AnchorEntry:
    frame_idx: int
    transform_wc: np.ndarray
    icp_xyz: np.ndarray
    icp_nrm: np.ndarray


@dataclass
class RegistrationResult:
    accepted: bool
    frame_idx: int
    anchor_idx: int
    transform_wc: np.ndarray
    sim3_scale: float
    n_inliers: int
    inlier_ratio: float
    icp_rmse: float
    status: str


def transform_points(xyz: np.ndarray, t4: np.ndarray) -> np.ndarray:
    return (xyz.astype(np.float64) @ t4[:3, :3].T + t4[:3, 3]).astype(np.float32)


def _transform_normals(nrm: np.ndarray, t4: np.ndarray) -> np.ndarray:
    lin = t4[:3, :3]
    scale = float(np.cbrt(max(abs(np.linalg.det(lin)), 1e-12)))
    rot = lin / scale
    out = nrm.astype(np.float64) @ rot.T
    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-8)
    return out.astype(np.float32)


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v[0], v[1], v[2]
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def _exp_so3(omega: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(omega))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64) + _skew(omega)
    k = _skew(omega / theta)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def icp_point_to_plane_sim3(
    src_xyz: np.ndarray,
    tgt_xyz: np.ndarray,
    tgt_nrm: np.ndarray,
    init_t4: np.ndarray,
    voxel_m: float = 0.015,
    scale_bounds: Tuple[float, float] = (0.92, 1.08),
    stages: Tuple[Tuple[float, int], ...] = ((3.0, 8), (1.5, 8)),
    max_src_pts: int = 8000,
    max_rot_dev_deg: float = 5.0,
) -> Tuple[np.ndarray, float]:
    """Multi-scale Tukey point-to-plane SE(3) ICP followed by trimmed Sim(3) scale polish."""
    if src_xyz.shape[0] < 32 or tgt_xyz.shape[0] < 32:
        return init_t4.copy(), float("inf")

    if src_xyz.shape[0] > max_src_pts:
        sel = np.linspace(0, src_xyz.shape[0] - 1, max_src_pts, dtype=np.int64)
        s_pts = src_xyz[sel].astype(np.float64)
    else:
        s_pts = src_xyz.astype(np.float64)

    t_pts = tgt_xyz.astype(np.float64)
    t_nrm = tgt_nrm.astype(np.float64)
    t_nrm = t_nrm / np.maximum(np.linalg.norm(t_nrm, axis=-1, keepdims=True), 1e-8)
    tree = cKDTree(t_pts)

    t_cur = init_t4.astype(np.float64).copy()
    init_scale = float(np.cbrt(max(abs(np.linalg.det(t_cur[:3, :3])), 1e-12)))

    rmse = float("inf")
    for mult, iters in stages:
        dist_thr = max(voxel_m * mult, 0.01)
        for _ in range(iters):
            p_w = s_pts @ t_cur[:3, :3].T + t_cur[:3, 3]
            dists, idxs = tree.query(p_w, k=1, workers=1)
            keep = dists <= dist_thr
            if int(keep.sum()) < 24:
                break
            pk = p_w[keep]
            qk = t_pts[idxs[keep]]
            nk = t_nrm[idxs[keep]]
            res = np.sum((pk - qk) * nk, axis=-1)
            # Tukey biweight robust factor
            c_tuk = max(dist_thr, 1e-4)
            u = np.clip(np.abs(res) / c_tuk, 0.0, 1.0)
            wt = np.square(1.0 - np.square(u))
            valid_w = wt > 1e-4
            if int(valid_w.sum()) < 16:
                break
            pk, nk, res, wt = pk[valid_w], nk[valid_w], res[valid_w], wt[valid_w]

            # Point-to-plane Jacobian: [p x n | n] (damped Gauss-Newton prevents planar slide)
            jac = np.concatenate([np.cross(pk, nk), nk], axis=-1)
            h_mat = (jac * wt[:, None]).T @ jac + 1e-2 * np.eye(6, dtype=np.float64)
            g_vec = (jac * wt[:, None]).T @ (-res)
            step = np.linalg.solve(h_mat, g_vec)
            d_r = _exp_so3(step[:3])
            d_t = step[3:]
            t_delta = np.eye(4, dtype=np.float64)
            t_delta[:3, :3] = d_r
            t_delta[:3, 3] = d_t
            t_cur = t_delta @ t_cur
            rmse = float(np.sqrt(np.mean(np.square(res))))
            if float(np.linalg.norm(step)) < 1e-4:
                break

    # Trimmed Sim(3) scale polish (12 iters)
    trim_thr = max(voxel_m * 3.0, 0.02)
    for _ in range(12):
        p_w = s_pts @ t_cur[:3, :3].T + t_cur[:3, 3]
        dists, idxs = tree.query(p_w, k=1, workers=1)
        keep = dists <= trim_thr
        if int(keep.sum()) < 32:
            break
        q85 = float(np.quantile(dists[keep], 0.85))
        inl = dists <= max(q85, 1e-4)
        if int(inl.sum()) < 24:
            break
        sc, rot, _ = umeyama_sim3_np(s_pts[inl], t_pts[idxs[inl]], estimate_scale=True)
        sc_clamped = float(np.clip(sc, init_scale * scale_bounds[0], init_scale * scale_bounds[1]))
        mu_s = np.mean(s_pts[inl], axis=0)
        mu_t = np.mean(t_pts[idxs[inl]], axis=0)
        tr = mu_t - sc_clamped * (rot @ mu_s)
        t_cur[:3, :3] = sc_clamped * rot
        t_cur[:3, 3] = tr
        rmse = float(np.sqrt(np.mean(np.square(dists[inl]))))

    # Guard against planar-surface rotational slide away from the RANSAC Sim(3) lock
    r_init = init_t4[:3, :3].astype(np.float64) / max(init_scale, 1e-12)
    sc_cur = float(np.cbrt(max(abs(np.linalg.det(t_cur[:3, :3])), 1e-12)))
    r_cur = t_cur[:3, :3] / max(sc_cur, 1e-12)
    rot_dev_deg = float(np.degrees(np.arccos(np.clip((np.trace(r_init.T @ r_cur) - 1.0) * 0.5, -1.0, 1.0))))
    if not np.isfinite(rot_dev_deg) or rot_dev_deg > max_rot_dev_deg:
        return init_t4.astype(np.float64).copy(), rmse

    return t_cur, rmse


def register_sequential_frames(
    n_frames: int,
    eval_pair_fn,
    icp_clouds_xyz: List[np.ndarray],
    icp_clouds_nrm: List[np.ndarray],
    ring_size: int = 3,
    voxel_icp_m: float = 0.015,
    polish_scale_bounds: Tuple[float, float] = (0.92, 1.08),
) -> Tuple[Dict[int, RegistrationResult], int]:
    """Bounded-memory sequential registration with auto-seeding & bidirectional chaining.

    `eval_pair_fn(src_idx, dst_idx)` returns a `Sim3RansacResult` mapping src -> dst.
    Returns `(results_by_frame, seed_idx)`.
    """
    results: Dict[int, RegistrationResult] = {}

    # Choose best connected seed (prefer frame 0 if frame 0->1 passes; otherwise first passing edge)
    seed_idx = 0
    if n_frames >= 2:
        r01 = eval_pair_fn(1, 0)
        if not r01.accepted:
            for k in range(1, n_frames - 1):
                rk = eval_pair_fn(k + 1, k)
                if rk.accepted:
                    seed_idx = k
                    break

    results[seed_idx] = RegistrationResult(
        accepted=True,
        frame_idx=seed_idx,
        anchor_idx=seed_idx,
        transform_wc=np.eye(4, dtype=np.float64),
        sim3_scale=1.0,
        n_inliers=0,
        inlier_ratio=1.0,
        icp_rmse=0.0,
        status="SEED",
    )

    def _run_direction(indices: List[int], initial_ring: List[AnchorEntry]):
        ring = list(initial_ring)
        for k in indices:
            best = None
            best_anc = None
            for anc in reversed(ring):
                rr = eval_pair_fn(k, anc.frame_idx)
                if rr.accepted:
                    best = rr
                    best_anc = anc
                    break
            if best is None or best_anc is None:
                results[k] = RegistrationResult(
                    accepted=False,
                    frame_idx=k,
                    anchor_idx=-1,
                    transform_wc=np.eye(4, dtype=np.float64),
                    sim3_scale=1.0,
                    n_inliers=0,
                    inlier_ratio=0.0,
                    icp_rmse=float("inf"),
                    status="SKIPPED_LOW_OVERLAP",
                )
                continue

            # Stage 1: pairwise point-to-plane Sim(3) ICP
            t_pair, _ = icp_point_to_plane_sim3(
                icp_clouds_xyz[k],
                icp_clouds_xyz[best_anc.frame_idx],
                icp_clouds_nrm[best_anc.frame_idx],
                best.transform_4x4,
                voxel_m=voxel_icp_m,
                scale_bounds=polish_scale_bounds,
            )
            t_wc_init = best_anc.transform_wc @ t_pair

            # Stage 2: polish against bounded ring window in world frame
            win_xyz = np.concatenate([transform_points(a.icp_xyz, a.transform_wc) for a in ring], axis=0)
            win_nrm = np.concatenate([_transform_normals(a.icp_nrm, a.transform_wc) for a in ring], axis=0)
            t_wc_final, rmse_w = icp_point_to_plane_sim3(
                icp_clouds_xyz[k],
                win_xyz,
                win_nrm,
                t_wc_init,
                voxel_m=voxel_icp_m,
                scale_bounds=polish_scale_bounds,
            )
            sc_final = float(np.cbrt(max(abs(np.linalg.det(t_wc_final[:3, :3])), 1e-12)))

            results[k] = RegistrationResult(
                accepted=True,
                frame_idx=k,
                anchor_idx=best_anc.frame_idx,
                transform_wc=t_wc_final,
                sim3_scale=sc_final,
                n_inliers=best.n_inliers,
                inlier_ratio=best.inlier_ratio,
                icp_rmse=rmse_w,
                status="ANCHORED",
            )
            ring.append(AnchorEntry(k, t_wc_final, icp_clouds_xyz[k], icp_clouds_nrm[k]))
            if len(ring) > ring_size:
                ring.pop(0)

    seed_entry = AnchorEntry(seed_idx, np.eye(4, dtype=np.float64), icp_clouds_xyz[seed_idx], icp_clouds_nrm[seed_idx])
    _run_direction(list(range(seed_idx + 1, n_frames)), [seed_entry])
    if seed_idx > 0:
        _run_direction(list(range(seed_idx - 1, -1, -1)), [seed_entry])
    return results, seed_idx
