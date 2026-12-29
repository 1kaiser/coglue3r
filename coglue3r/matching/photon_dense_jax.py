"""Pure JAX + einops coarse-to-fine dense correspondence matcher.

Reuses MoGe-2's DINOv2 encoder feature grid (e.g., 30x40x1024, zero extra backbone pass!)
for bidirectional mutual-NN + dual-softmax certainty, then refines positions with
subpixel normalized cross-correlation (NCC) on high-frequency grayscale gradient images
and assigns RaCo-style inverse-covariance structure-tensor weights. Zero try/except blocks.
"""

from dataclasses import dataclass
from typing import Tuple

import cv2
import einops
import jax
import jax.numpy as jnp
import numpy as np


@dataclass
class MatchResult:
    pts_a_px: np.ndarray
    pts_b_px: np.ndarray
    certainty: np.ndarray
    weights: np.ndarray
    coarse_mutual_count: int


@jax.jit
def _dual_softmax_mutual_nn(feat_a_hwc: jnp.ndarray, feat_b_hwc: jnp.ndarray, temp: float = 0.07):
    fa = einops.rearrange(feat_a_hwc, "h w c -> (h w) c").astype(jnp.float32)
    fb = einops.rearrange(feat_b_hwc, "h w c -> (h w) c").astype(jnp.float32)
    fa = fa / (jnp.linalg.norm(fa, axis=-1, keepdims=True) + 1e-8)
    fb = fb / (jnp.linalg.norm(fb, axis=-1, keepdims=True) + 1e-8)
    sim = einops.einsum(fa, fb, "i c, j c -> i j")
    p_ab = jax.nn.softmax(sim / temp, axis=-1)
    p_ba = jax.nn.softmax(sim / temp, axis=-2)
    prob = jnp.sqrt(jnp.maximum(p_ab * p_ba, 1e-12))
    idx_ab = jnp.argmax(prob, axis=-1)
    idx_ba = jnp.argmax(prob, axis=-2)
    ar = jnp.arange(fa.shape[0])
    mutual = idx_ba[idx_ab] == ar
    score = jnp.take_along_axis(prob, idx_ab[:, None], axis=-1)[:, 0]
    raw_cos = jnp.take_along_axis(sim, idx_ab[:, None], axis=-1)[:, 0]
    return idx_ab, mutual, score, raw_cos


def _subpixel_ncc_refine(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    xy_a: np.ndarray,
    xy_b: np.ndarray,
    patch_r: int = 6,
    search_r: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = gray_a.shape
    gx = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
    grad_energy = gx * gx + gy * gy

    ref_b = []
    ref_a = []
    ncc_scores = []
    weights = []
    pad = patch_r + search_r + 1

    for (ax, ay), (bx, by) in zip(xy_a, xy_b):
        ia, ja = int(round(ax)), int(round(ay))
        ib, jb = int(round(bx)), int(round(by))
        if ia < pad or ia >= w - pad or ja < pad or ja >= h - pad:
            continue
        if ib < pad or ib >= w - pad or jb < pad or jb >= h - pad:
            continue
        tpl = gray_a[ja - patch_r : ja + patch_r + 1, ia - patch_r : ia + patch_r + 1]
        if float(np.std(tpl)) < 3.0:
            continue
        srch = gray_b[jb - patch_r - search_r : jb + patch_r + search_r + 1, ib - patch_r - search_r : ib + patch_r + search_r + 1]
        res = cv2.matchTemplate(srch, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_loc = cv2.minMaxLoc(res)
        if not np.isfinite(max_v):
            continue
        dx, dy = float(max_loc[0] - search_r), float(max_loc[1] - search_r)
        # Parabolic subpixel refinement inside matchTemplate score surface
        lx, ly = max_loc[0], max_loc[1]
        if 0 < lx < res.shape[1] - 1:
            denom = res[ly, lx - 1] - 2.0 * res[ly, lx] + res[ly, lx + 1]
            if abs(denom) > 1e-6:
                dx += float(np.clip(0.5 * (res[ly, lx - 1] - res[ly, lx + 1]) / denom, -0.5, 0.5))
        if 0 < ly < res.shape[0] - 1:
            denom = res[ly - 1, lx] - 2.0 * res[ly, lx] + res[ly + 1, lx]
            if abs(denom) > 1e-6:
                dy += float(np.clip(0.5 * (res[ly - 1, lx] - res[ly + 1, lx]) / denom, -0.5, 0.5))

        nx, ny = float(ib) + dx, float(jb) + dy
        ge_patch = grad_energy[int(round(ny)) - 2 : int(round(ny)) + 3, int(round(nx)) - 2 : int(round(nx)) + 3]
        sharp = float(np.mean(ge_patch)) if ge_patch.size > 0 else 0.0
        # RaCo-inspired inverse-uncertainty weight combining match sharpness and texture energy
        w_i = max(0.05, float(max_v) * (sharp / (sharp + 400.0)))
        ref_a.append((float(ia), float(ja)))
        ref_b.append((nx, ny))
        ncc_scores.append(float(max_v))
        weights.append(w_i)

    if not ref_a:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.asarray(ref_a, dtype=np.float32),
        np.asarray(ref_b, dtype=np.float32),
        np.stack([np.asarray(ncc_scores, dtype=np.float32), np.asarray(weights, dtype=np.float32)], axis=-1),
    )


def match_coarse_to_fine_jax(
    enc_feat_a: np.ndarray,
    enc_feat_b: np.ndarray,
    img_a_rgb: np.ndarray,
    img_b_rgb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    coarse_top_k: int = 480,
    min_ncc: float = 0.55,
    ncc_patch_radius: int = 6,
    ncc_search_radius: int = 10,
    feat_dim_strip_uv: int = 2,
) -> MatchResult:
    """Matches frame A and frame B using MoGe-2 DINOv2 encoder grids + NCC subpixel refinement."""
    fa = enc_feat_a[..., :-feat_dim_strip_uv] if feat_dim_strip_uv > 0 else enc_feat_a
    fb = enc_feat_b[..., :-feat_dim_strip_uv] if feat_dim_strip_uv > 0 else enc_feat_b
    bh, bw, _ = fa.shape

    idx_ab, mutual, score, raw_cos = _dual_softmax_mutual_nn(jnp.asarray(fa), jnp.asarray(fb))
    idx_ab_np = np.asarray(idx_ab, dtype=np.int64)
    mutual_np = np.asarray(mutual, dtype=bool)
    score_np = np.asarray(score, dtype=np.float32)
    cos_np = np.asarray(raw_cos, dtype=np.float32)

    valid_idx = np.nonzero(mutual_np & (cos_np > 0.25))[0]
    mutual_count = int(valid_idx.size)
    if mutual_count == 0:
        return MatchResult(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            0,
        )

    order = valid_idx[np.argsort(-score_np[valid_idx])][:coarse_top_k]
    h_img, w_img = img_a_rgb.shape[:2]
    gray_a = cv2.cvtColor(img_a_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(img_b_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    ay_c = (order // bw + 0.5) * (h_img / float(bh))
    ax_c = (order % bw + 0.5) * (w_img / float(bw))
    b_ids = idx_ab_np[order]
    by_c = (b_ids // bw + 0.5) * (h_img / float(bh))
    bx_c = (b_ids % bw + 0.5) * (w_img / float(bw))

    pts_a_raw, pts_b_raw, sw = _subpixel_ncc_refine(
        gray_a,
        gray_b,
        np.stack([ax_c, ay_c], axis=-1),
        np.stack([bx_c, by_c], axis=-1),
        patch_r=ncc_patch_radius,
        search_r=ncc_search_radius,
    )
    if pts_a_raw.shape[0] == 0:
        return MatchResult(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            mutual_count,
        )

    ncc = sw[:, 0]
    w_vec = sw[:, 1]
    mh, mw = mask_a.shape
    ma_x = np.clip(np.round(pts_a_raw[:, 0] * mw / w_img).astype(int), 0, mw - 1)
    ma_y = np.clip(np.round(pts_a_raw[:, 1] * mh / h_img).astype(int), 0, mh - 1)
    mb_x = np.clip(np.round(pts_b_raw[:, 0] * mw / w_img).astype(int), 0, mw - 1)
    mb_y = np.clip(np.round(pts_b_raw[:, 1] * mh / h_img).astype(int), 0, mh - 1)
    keep = (ncc >= min_ncc) & mask_a[ma_y, ma_x] & mask_b[mb_y, mb_x]

    return MatchResult(
        pts_a_px=pts_a_raw[keep],
        pts_b_px=pts_b_raw[keep],
        certainty=ncc[keep],
        weights=w_vec[keep],
        coarse_mutual_count=mutual_count,
    )
