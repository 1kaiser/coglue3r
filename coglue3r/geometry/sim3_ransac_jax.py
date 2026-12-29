"""Vectorized jax.vmap RANSAC Umeyama Sim(3) solver with quality gating.

Maps source 3D points `pts_src` to target 3D points `pts_tgt`:
    pts_tgt ~= s * (R @ pts_src.T).T + t
Zero PyTorch imports, zero try/except blocks.
"""

from dataclasses import dataclass
import functools
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class Sim3RansacResult:
    transform_4x4: np.ndarray
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    inlier_mask: np.ndarray
    n_inliers: int
    inlier_ratio: float
    accepted: bool
    rmse_inliers: float


def umeyama_sim3_np(
    src: np.ndarray,
    tgt: np.ndarray,
    weights: Optional[np.ndarray] = None,
    estimate_scale: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    src64 = np.asarray(src, dtype=np.float64)
    tgt64 = np.asarray(tgt, dtype=np.float64)
    n = src64.shape[0]
    if n < 3:
        return 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if weights is None:
        w = np.full((n,), 1.0 / n, dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
        w = w / np.sum(w)
    mu_s = np.sum(src64 * w[:, None], axis=0)
    mu_t = np.sum(tgt64 * w[:, None], axis=0)
    xs = src64 - mu_s
    xt = tgt64 - mu_t
    cov = (xt * w[:, None]).T @ xs
    u, d, vt = np.linalg.svd(cov)
    sign_s = np.ones((3,), dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        sign_s[2] = -1.0
    rot = u @ np.diag(sign_s) @ vt
    if estimate_scale:
        var_s = float(np.sum(w[:, None] * np.square(xs)))
        scale = float(np.sum(d * sign_s) / max(var_s, 1e-12))
    else:
        scale = 1.0
    trans = mu_t - scale * (rot @ mu_s)
    return scale, rot, trans


def _umeyama_3pt_jax(src3, tgt3):
    mu_s = jnp.mean(src3, axis=0)
    mu_t = jnp.mean(tgt3, axis=0)
    xs = src3 - mu_s
    xt = tgt3 - mu_t
    cov = xt.T @ xs / 3.0
    u, d, vt = jnp.linalg.svd(cov, full_matrices=True)
    det_uv = jnp.linalg.det(u @ vt)
    s_vec = jnp.array([1.0, 1.0, jnp.where(det_uv < 0.0, -1.0, 1.0)], dtype=src3.dtype)
    rot = (u * s_vec[None, :]) @ vt
    var_s = jnp.mean(jnp.sum(jnp.square(xs), axis=-1))
    scale = jnp.sum(d * s_vec) / jnp.maximum(var_s, 1e-9)
    trans = mu_t - scale * (rot @ mu_s)
    return scale, rot, trans


@functools.partial(jax.jit, static_argnames=("n_iters",))
def _ransac_batch_jax(
    src,
    tgt,
    idx_triplets,
    s_min: float,
    s_max: float,
    tau: float,
    n_iters: int,
):
    def _eval_one(tri):
        sc, rot, tr = _umeyama_3pt_jax(src[tri], tgt[tri])
        pred = sc * (src @ rot.T) + tr
        err = jnp.linalg.norm(pred - tgt, axis=-1)
        valid_s = (sc >= s_min) & (sc <= s_max) & jnp.isfinite(sc)
        inl = (err <= tau) & valid_s
        return jnp.sum(inl.astype(jnp.int32))

    counts = jax.vmap(_eval_one)(idx_triplets[:n_iters])
    best_i = jnp.argmax(counts)
    return idx_triplets[best_i], counts[best_i]


def ransac_umeyama_sim3_jax(
    src_pts: np.ndarray,
    tgt_pts: np.ndarray,
    weights: Optional[np.ndarray] = None,
    n_iters: int = 2500,
    scale_bounds: Tuple[float, float] = (0.80, 1.25),
    min_inliers: int = 35,
    min_inlier_ratio: float = 0.25,
    tau_floor: float = 0.05,
    seed: int = 42,
) -> Sim3RansacResult:
    n = int(src_pts.shape[0])
    if n < 6:
        eye = np.eye(4, dtype=np.float64)
        return Sim3RansacResult(eye, 1.0, eye[:3, :3], np.zeros(3), np.zeros((n,), dtype=bool), 0, 0.0, False, float("inf"))

    tgt64 = np.asarray(tgt_pts, dtype=np.float64)
    span = float(np.linalg.norm(np.percentile(tgt64, 90, axis=0) - np.percentile(tgt64, 10, axis=0)))
    tau = max(tau_floor, 0.015 * span)

    rng = np.random.default_rng(seed)
    tri = rng.integers(0, n, size=(n_iters, 3), dtype=np.int32)
    # Enforce 3 distinct indices per hypothesis deterministically
    dup1 = tri[:, 1] == tri[:, 0]
    tri[dup1, 1] = (tri[dup1, 1] + 1) % n
    dup2 = (tri[:, 2] == tri[:, 0]) | (tri[:, 2] == tri[:, 1])
    tri[dup2, 2] = (tri[dup2, 1] + 1) % n
    dup3 = tri[:, 2] == tri[:, 0]
    tri[dup3, 2] = (tri[dup3, 2] + 1) % n

    best_tri, _ = _ransac_batch_jax(
        jnp.asarray(src_pts, dtype=jnp.float32),
        jnp.asarray(tgt_pts, dtype=jnp.float32),
        jnp.asarray(tri, dtype=jnp.int32),
        float(scale_bounds[0]),
        float(scale_bounds[1]),
        float(tau),
        int(n_iters),
    )
    bt = np.asarray(best_tri, dtype=np.int64)
    sc0, r0, t0 = umeyama_sim3_np(src_pts[bt], tgt_pts[bt])
    err0 = np.linalg.norm(sc0 * (src_pts @ r0.T) + t0 - tgt_pts, axis=-1)
    inl = err0 <= tau
    if int(inl.sum()) < 3:
        eye = np.eye(4, dtype=np.float64)
        return Sim3RansacResult(eye, 1.0, eye[:3, :3], np.zeros(3), inl, int(inl.sum()), float(inl.mean()), False, float("inf"))

    # Two weighted Umeyama polish passes on all inliers
    w_all = np.ones((n,), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    sc, rot, tr = sc0, r0, t0
    for _ in range(2):
        sc, rot, tr = umeyama_sim3_np(src_pts[inl], tgt_pts[inl], weights=w_all[inl], estimate_scale=True)
        sc = float(np.clip(sc, scale_bounds[0], scale_bounds[1]))
        err = np.linalg.norm(sc * (src_pts @ rot.T) + tr - tgt_pts, axis=-1)
        new_inl = err <= tau
        if int(new_inl.sum()) >= 3:
            inl = new_inl

    n_inl = int(inl.sum())
    ratio = float(n_inl) / float(n)
    rmse = float(np.sqrt(np.mean(np.square(err[inl])))) if n_inl > 0 else float("inf")
    accepted = bool((n_inl >= min_inliers) and (ratio >= min_inlier_ratio) and (scale_bounds[0] <= sc <= scale_bounds[1]))

    t4 = np.eye(4, dtype=np.float64)
    t4[:3, :3] = sc * rot
    t4[:3, 3] = tr
    return Sim3RansacResult(t4, sc, rot, tr, inl, n_inl, ratio, accepted, rmse)
