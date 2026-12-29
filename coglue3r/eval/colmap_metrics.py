"""COLMAP sparse/0 quantitative evaluation: RRE, RRA@15 deg, ATE (m), 3D Recall @5/10/20 cm & metric scale audit.

Aligns scale-free COLMAP cameras into CoGlue3R's metric frame (meters) via Umeyama Sim(3),
so ATE and 3D Recall are reported directly in physical meters / centimeters. Zero try/except blocks.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree

from coglue3r.geometry.sim3_ransac_jax import umeyama_sim3_np


@dataclass
class ColmapEvalReport:
    n_total: int
    n_anchored: int
    rre_median_deg: float
    rra15_pct: float
    ate_rmse_m: float
    recall_5cm_pct: float
    recall_10cm_pct: float
    recall_20cm_pct: float
    recall_median_cm: float
    colmap_to_metric_scale: float
    metric_bbox_span_m: float
    scale_ratio_mean: float
    scale_ratio_std: float
    skipped_frames: List[int]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_total": self.n_total,
            "n_anchored": self.n_anchored,
            "rre_median_deg": round(self.rre_median_deg, 3),
            "rra15_pct": round(self.rra15_pct, 2),
            "ate_rmse_m": round(self.ate_rmse_m, 4),
            "recall_5cm_pct": round(self.recall_5cm_pct, 2),
            "recall_10cm_pct": round(self.recall_10cm_pct, 2),
            "recall_20cm_pct": round(self.recall_20cm_pct, 2),
            "recall_median_cm": round(self.recall_median_cm, 2),
            "colmap_to_metric_scale": round(self.colmap_to_metric_scale, 4),
            "metric_bbox_span_m": round(self.metric_bbox_span_m, 3),
            "scale_ratio_mean": round(self.scale_ratio_mean, 4),
            "scale_ratio_std": round(self.scale_ratio_std, 4),
            "skipped_frames": self.skipped_frames,
        }


def _rot_err_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    rel = r_a.T @ r_b
    cv = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cv)))


def evaluate_against_colmap(
    est_poses_wc: Dict[int, np.ndarray],
    est_scales: Dict[int, float],
    colmap_poses_wc: np.ndarray,
    recon_xyz_metric: np.ndarray,
    colmap_pts_xyz: np.ndarray,
) -> ColmapEvalReport:
    n_total = int(colmap_poses_wc.shape[0])
    anchored = sorted(est_poses_wc.keys())
    skipped = [i for i in range(n_total) if i not in est_poses_wc]

    if len(anchored) < 3:
        return ColmapEvalReport(n_total, len(anchored), 180.0, 0.0, float("inf"), 0.0, 0.0, 0.0, float("inf"), 1.0, 0.0, 1.0, 0.0, skipped)

    est_centers = np.stack([est_poses_wc[i][:3, 3] for i in anchored], axis=0).astype(np.float64)
    gt_centers = np.stack([colmap_poses_wc[i][:3, 3] for i in anchored], axis=0).astype(np.float64)

    # Align COLMAP camera centers -> CoGlue3R metric frame (meters)
    s_gt2m, r_gt2m, t_gt2m = umeyama_sim3_np(gt_centers, est_centers, estimate_scale=True)
    gt_aligned = s_gt2m * (gt_centers @ r_gt2m.T) + t_gt2m
    ate_rmse = float(np.sqrt(np.mean(np.sum(np.square(est_centers - gt_aligned), axis=-1))))

    # Pairwise Relative Rotation Error across all anchored pairs
    est_rots = []
    gt_rots = []
    for i in anchored:
        lin = est_poses_wc[i][:3, :3].astype(np.float64)
        sc = float(np.cbrt(max(abs(np.linalg.det(lin)), 1e-12)))
        est_rots.append(lin / sc)
        gt_rots.append(colmap_poses_wc[i][:3, :3].astype(np.float64))

    rres = []
    for a in range(len(anchored)):
        for b in range(a + 1, len(anchored)):
            r_est_rel = est_rots[a].T @ est_rots[b]
            r_gt_rel = gt_rots[a].T @ gt_rots[b]
            rres.append(_rot_err_deg(r_est_rel, r_gt_rel))
    rre_arr = np.asarray(rres, dtype=np.float64)
    rre_med = float(np.median(rre_arr))
    rra15 = float(np.mean(rre_arr < 15.0) * 100.0)

    # 3D Recall of COLMAP sparse points (aligned to CoGlue3R metric frame) against CoGlue3R dense cloud
    if recon_xyz_metric.shape[0] > 0 and colmap_pts_xyz.shape[0] > 0:
        gt_pts_m = s_gt2m * (colmap_pts_xyz.astype(np.float64) @ r_gt2m.T) + t_gt2m
        # Focus on scene volume observed by the anchored cameras (within 3x camera orbit span of centroid)
        ctr = np.mean(gt_aligned, axis=0)
        cam_rad = float(np.max(np.linalg.norm(gt_aligned - ctr, axis=-1)))
        keep_gt = np.linalg.norm(gt_pts_m - ctr, axis=-1) <= max(cam_rad * 3.0, 2.0)
        gt_eval = gt_pts_m[keep_gt] if int(keep_gt.sum()) >= 100 else gt_pts_m
        if gt_eval.shape[0] > 20000:
            gt_eval = gt_eval[np.linspace(0, gt_eval.shape[0] - 1, 20000, dtype=np.int64)]
        tree = cKDTree(recon_xyz_metric.astype(np.float64))
        dists_m, _ = tree.query(gt_eval, k=1, workers=1)
        r5 = float(np.mean(dists_m <= 0.05) * 100.0)
        r10 = float(np.mean(dists_m <= 0.10) * 100.0)
        r20 = float(np.mean(dists_m <= 0.20) * 100.0)
        r_med_cm = float(np.median(dists_m) * 100.0)
        span_m = float(np.linalg.norm(np.percentile(recon_xyz_metric, 95, axis=0) - np.percentile(recon_xyz_metric, 5, axis=0)))
    else:
        r5 = r10 = r20 = 0.0
        r_med_cm = float("inf")
        span_m = 0.0

    sc_vals = [float(est_scales[i]) for i in anchored if i in est_scales]
    sc_mean = float(np.mean(sc_vals)) if sc_vals else 1.0
    sc_std = float(np.std(sc_vals)) if sc_vals else 0.0

    return ColmapEvalReport(
        n_total=n_total,
        n_anchored=len(anchored),
        rre_median_deg=rre_med,
        rra15_pct=rra15,
        ate_rmse_m=ate_rmse,
        recall_5cm_pct=r5,
        recall_10cm_pct=r10,
        recall_20cm_pct=r20,
        recall_median_cm=r_med_cm,
        colmap_to_metric_scale=float(s_gt2m),
        metric_bbox_span_m=span_m,
        scale_ratio_mean=sc_mean,
        scale_ratio_std=sc_std,
        skipped_frames=skipped,
    )
