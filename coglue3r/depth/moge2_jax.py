"""Pure JAX + einops MoGe-2 ViT-L/14 Metric Geometry inference engine.

Loads exported safetensors checkpoints (zero PyTorch runtime imports, zero try/except blocks).
Preserves MoGe-2's metric scale MLP (`metric_scale = exp(scale_head(cls_token))`) so outputs
are in physical meters.
"""

from dataclasses import dataclass
import functools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import einops
import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as st_load_file
from scipy.optimize import least_squares


@dataclass
class MoGe2Config:
    embed_dim: int
    depth: int
    num_heads: int
    num_register_tokens: int
    use_swiglu: bool
    has_ls: bool
    intermediate_layers: List[int]
    norm_eps: float
    bb_norm_eps: float
    remap_output: str
    base_h: int
    base_w: int
    in_h: int
    in_w: int
    out_h: int
    out_w: int
    num_scale_layers: int
    cs_meta: Dict[str, Any]


@dataclass
class MoGe2Output:
    points_metric: np.ndarray
    depth_metric: np.ndarray
    normal: np.ndarray
    mask: np.ndarray
    mask_prob: np.ndarray
    metric_scale: float
    intrinsics_norm: np.ndarray
    intrinsics_px: np.ndarray
    encoder_feature: np.ndarray


def normalized_view_plane_uv_np(width: int, height: int, aspect_ratio: Optional[float] = None, dtype=np.float32) -> np.ndarray:
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    span_x = aspect_ratio / np.sqrt(1.0 + aspect_ratio ** 2)
    span_y = 1.0 / np.sqrt(1.0 + aspect_ratio ** 2)
    u = np.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=dtype)
    v = np.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=dtype)
    uu, vv = np.meshgrid(u, v, indexing="xy")
    return np.stack([uu, vv], axis=-1)


def _masked_downsample_points_uv(
    points: np.ndarray,
    uv: np.ndarray,
    mask: Optional[np.ndarray],
    size: Tuple[int, int] = (64, 64),
) -> Tuple[np.ndarray, np.ndarray]:
    dw, dh = size
    pts_lr = cv2.resize(points.astype(np.float32), (dw, dh), interpolation=cv2.INTER_NEAREST).reshape(-1, 3)
    uv_lr = cv2.resize(uv.astype(np.float32), (dw, dh), interpolation=cv2.INTER_NEAREST).reshape(-1, 2)
    if mask is not None:
        m_lr = cv2.resize(mask.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST).reshape(-1) > 0
        valid = m_lr & np.isfinite(pts_lr).all(axis=-1)
    else:
        valid = np.isfinite(pts_lr).all(axis=-1)
    return pts_lr[valid], uv_lr[valid]


def recover_focal_shift_np(
    points: np.ndarray,
    mask: Optional[np.ndarray] = None,
    focal: Optional[float] = None,
    downsample_size: Tuple[int, int] = (64, 64),
) -> Tuple[float, float]:
    h, w, _ = points.shape
    uv = normalized_view_plane_uv_np(w, h, dtype=np.float32)
    pts_lr, uv_lr = _masked_downsample_points_uv(points, uv, mask, downsample_size)
    if pts_lr.shape[0] < 16:
        return 1.0, 0.0
    xy = pts_lr[:, :2].astype(np.float64)
    z = pts_lr[:, 2].astype(np.float64)
    uv64 = uv_lr.astype(np.float64)

    if focal is None:
        def _res(shift_arr: np.ndarray) -> np.ndarray:
            denom = z + shift_arr[0]
            xy_p = xy / np.where(np.abs(denom) > 1e-6, denom, 1e-6)[:, None]
            denom_f = float(np.sum(np.square(xy_p))) + 1e-12
            f_opt = float(np.sum(xy_p * uv64)) / denom_f
            return (f_opt * xy_p - uv64).ravel()

        sol = least_squares(_res, x0=np.array([0.0]), ftol=1e-3, method="lm")
        shift = float(sol.x[0])
        denom = z + shift
        xy_p = xy / np.where(np.abs(denom) > 1e-6, denom, 1e-6)[:, None]
        f_out = float(np.sum(xy_p * uv64)) / (float(np.sum(np.square(xy_p))) + 1e-12)
        return f_out, shift

    def _res_fixed(shift_arr: np.ndarray) -> np.ndarray:
        denom = z + shift_arr[0]
        xy_p = xy / np.where(np.abs(denom) > 1e-6, denom, 1e-6)[:, None]
        return (focal * xy_p - uv64).ravel()

    sol = least_squares(_res_fixed, x0=np.array([0.0]), ftol=1e-3, method="lm")
    return float(focal), float(sol.x[0])


def _layer_norm_jax(x, w, b, eps: float):
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(xf - mu), axis=-1, keepdims=True)
    out = (xf - mu) * jax.lax.rsqrt(var + eps)
    return (out * w.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)


def _group_norm_nhwc(x, w, b, num_groups: int, eps: float = 1e-5):
    xf = x.astype(jnp.float32)
    g_x = einops.rearrange(xf, "b h w (g c) -> b g h w c", g=num_groups)
    mu = jnp.mean(g_x, axis=(2, 3, 4), keepdims=True)
    var = jnp.mean(jnp.square(g_x - mu), axis=(2, 3, 4), keepdims=True)
    normed = (g_x - mu) * jax.lax.rsqrt(var + eps)
    out = einops.rearrange(normed, "b g h w c -> b h w (g c)")
    return (out * w.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)


def _apply_norm_nhwc(x, params: Dict[str, Any], key_prefix: str, spec: Dict[str, Any]):
    kind = spec["type"]
    if kind == "none":
        return x
    w = params[key_prefix + "_w"]
    b = params[key_prefix + "_b"]
    eps = float(spec.get("eps", 1e-5))
    if kind == "group_norm":
        return _group_norm_nhwc(x, w, b, int(spec["num_groups"]), eps)
    if kind == "layer_norm":
        return _group_norm_nhwc(x, w, b, 1, eps)
    if kind == "instance_norm":
        return _group_norm_nhwc(x, w, b, int(x.shape[-1]), eps)
    raise ValueError(f"Unsupported norm type: {kind}")


def _apply_act(x, name: str):
    if name == "relu":
        return jax.nn.relu(x)
    if name == "leaky_relu":
        return jax.nn.leaky_relu(x, negative_slope=0.2)
    if name == "silu":
        return jax.nn.silu(x)
    if name == "elu":
        return jax.nn.elu(x)
    raise ValueError(f"Unsupported activation: {name}")


def _conv2d_valid(x, w_hwio, b):
    y = jax.lax.conv_general_dilated(
        x,
        w_hwio,
        window_strides=(1, 1),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + b


def _conv3_replicate(x, w_hwio, b):
    xp = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    return _conv2d_valid(xp, w_hwio, b)


def _run_convstack_jax(
    in_feats: List[Any],
    params: Dict[str, Any],
    prefix: str,
    cs_m: Dict[str, Any],
) -> List[Any]:
    outs: List[Any] = []
    x = None
    for i in range(cs_m["num_levels"]):
        feat = in_feats[i]
        in_w_key = f"{prefix}_in_{i}_w"
        if in_w_key in params:
            feat = _conv2d_valid(feat, params[in_w_key], params[f"{prefix}_in_{i}_b"])
        x = feat if i == 0 else (x + feat)

        for j, rb_info in enumerate(cs_m["res_blocks"][i]):
            res = x
            h = _apply_norm_nhwc(x, params, f"{prefix}_rb_{i}_{j}_n0", rb_info["norm0"])
            h = _apply_act(h, rb_info["act"])
            h = _conv3_replicate(h, params[f"{prefix}_rb_{i}_{j}_c0_w"], params[f"{prefix}_rb_{i}_{j}_c0_b"])
            h = _apply_norm_nhwc(h, params, f"{prefix}_rb_{i}_{j}_n1", rb_info["norm1"])
            h = _apply_act(h, rb_info["act"])
            h = _conv3_replicate(h, params[f"{prefix}_rb_{i}_{j}_c1_w"], params[f"{prefix}_rb_{i}_{j}_c1_b"])
            if rb_info["has_skip_conv"]:
                res = _conv2d_valid(res, params[f"{prefix}_rb_{i}_{j}_skip_w"], params[f"{prefix}_rb_{i}_{j}_skip_b"])
            x = res + h

        out_w_key = f"{prefix}_out_{i}_w"
        if out_w_key in params:
            outs.append(_conv2d_valid(x, params[out_w_key], params[f"{prefix}_out_{i}_b"]))
        else:
            outs.append(x)

        if i < cs_m["num_levels"] - 1:
            rs_mode = cs_m["resamplers"][i]
            if rs_mode == "conv_transpose":
                up_1x1 = _conv2d_valid(x, params[f"{prefix}_rs_{i}_up_w"], jnp.zeros((params[f"{prefix}_rs_{i}_up_w"].shape[-1],), dtype=x.dtype))
                up = einops.rearrange(up_1x1, "b h w (r1 r2 c) -> b (h r1) (w r2) c", r1=2, r2=2) + params[f"{prefix}_rs_{i}_up_b"]
                x = _conv3_replicate(up, params[f"{prefix}_rs_{i}_c3_w"], params[f"{prefix}_rs_{i}_c3_b"])
            elif rs_mode == "bilinear":
                b, cur_h, cur_w, c = x.shape
                up = jax.image.resize(x, (b, cur_h * 2, cur_w * 2, c), method="bilinear", antialias=False)
                x = _conv3_replicate(up, params[f"{prefix}_rs_{i}_c3_w"], params[f"{prefix}_rs_{i}_c3_b"])
            elif rs_mode == "nearest":
                b, cur_h, cur_w, c = x.shape
                up = jax.image.resize(x, (b, cur_h * 2, cur_w * 2, c), method="nearest")
                x = _conv3_replicate(up, params[f"{prefix}_rs_{i}_c3_w"], params[f"{prefix}_rs_{i}_c3_b"])
            else:
                raise ValueError(f"Unsupported resampler mode: {rs_mode}")
    return outs


def _remap_points_jax(raw_coord, remap_output: str):
    if remap_output == "linear":
        return raw_coord
    if remap_output == "sinh":
        return jnp.sinh(raw_coord)
    if remap_output == "exp":
        xy = raw_coord[..., :2]
        z = jnp.exp(raw_coord[..., 2:3])
        return jnp.concatenate([xy * z, z], axis=-1)
    if remap_output == "sinh_exp":
        return jnp.concatenate([jnp.sinh(raw_coord[..., :2]), jnp.exp(raw_coord[..., 2:3])], axis=-1)
    raise ValueError(f"Unsupported remap_output: {remap_output}")


def _forward_moge2_jax(image_nhwc, params: Dict[str, Any], cfg: MoGe2Config):
    # Encoder runs in checkpoint compute dtype (fp16 on GPU, fp32 on CPU); heads compute in fp32
    comp_dt = params["b0_q_w"].dtype
    img = image_nhwc.astype(comp_dt)
    img_n = (img - params["image_mean"].astype(comp_dt)) / params["image_std"].astype(comp_dt)
    x = jax.lax.conv_general_dilated(
        img_n,
        params["patch_proj_w"],
        window_strides=(14, 14),
        padding="VALID",
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    ) + params["patch_proj_b"]
    x = einops.rearrange(x, "b h w c -> b (h w) c")
    x = jnp.concatenate([params["cls_token"], x], axis=1) + params["pos_embed_fixed"]
    if cfg.num_register_tokens > 0:
        x = jnp.concatenate([x[:, :1, :], params["register_tokens"], x[:, 1:, :]], axis=1)

    take_set = set(cfg.intermediate_layers)
    inter_outs = []
    heads = cfg.num_heads
    head_dim = cfg.embed_dim // heads
    scale_qk = float(head_dim ** -0.5)

    for bi in range(cfg.depth):
        p = f"b{bi}_"
        h1 = _layer_norm_jax(x, params[p + "n1_w"], params[p + "n1_b"], cfg.norm_eps)
        q = einops.einsum(h1, params[p + "q_w"], "b n c, c d -> b n d") + params[p + "q_b"]
        k = einops.einsum(h1, params[p + "k_w"], "b n c, c d -> b n d") + params[p + "k_b"]
        v = einops.einsum(h1, params[p + "v_w"], "b n c, c d -> b n d") + params[p + "v_b"]
        q = einops.rearrange(q, "b n (h d) -> b h n d", h=heads)
        k = einops.rearrange(k, "b n (h d) -> b h n d", h=heads)
        v = einops.rearrange(v, "b n (h d) -> b h n d", h=heads)
        scores = einops.einsum(q.astype(jnp.float32) * scale_qk, k.astype(jnp.float32), "b h i d, b h j d -> b h i j")
        attn = jax.nn.softmax(scores, axis=-1).astype(comp_dt)
        aout = einops.einsum(attn, v, "b h i j, b h j d -> b h i d")
        aout = einops.rearrange(aout, "b h n d -> b n (h d)")
        aout = einops.einsum(aout, params[p + "proj_w"], "b n c, c d -> b n d") + params[p + "proj_b"]
        if cfg.has_ls:
            aout = aout * params[p + "ls1"]
        x = x + aout

        h2 = _layer_norm_jax(x, params[p + "n2_w"], params[p + "n2_b"], cfg.norm_eps)
        if cfg.use_swiglu:
            xw = einops.einsum(h2, params[p + "w12_w"], "b n c, c m -> b n m") + params[p + "w12_b"]
            x1, x2 = jnp.split(xw, 2, axis=-1)
            mout = (x1 * jax.nn.sigmoid(x1)) * x2
            mout = einops.einsum(mout, params[p + "w3_w"], "b n m, m c -> b n c") + params[p + "w3_b"]
        else:
            mout = jax.nn.gelu(einops.einsum(h2, params[p + "fc1_w"], "b n c, c m -> b n m") + params[p + "fc1_b"], approximate=False)
            mout = einops.einsum(mout, params[p + "fc2_w"], "b n m, m c -> b n c") + params[p + "fc2_b"]
        if cfg.has_ls:
            mout = mout * params[p + "ls2"]
        x = x + mout

        if bi in take_set:
            inter_outs.append(x)

    norm_outs = [_layer_norm_jax(o, params["bb_norm_w"], params["bb_norm_b"], cfg.bb_norm_eps) for o in inter_outs]
    cls_tok = norm_outs[-1][:, 0, :].astype(jnp.float32)

    proj_sum = None
    for oi, no in enumerate(norm_outs):
        pt = einops.rearrange(no[:, 1 + cfg.num_register_tokens :, :], "b (h w) c -> b h w c", h=cfg.base_h, w=cfg.base_w)
        po = _conv2d_valid(pt, params[f"out_proj_{oi}_w"], params[f"out_proj_{oi}_b"])
        proj_sum = po if proj_sum is None else (proj_sum + po)

    # Promote to float32 for neck & geometry heads (matches official MoGe-2 enable_mixed_precision)
    p32 = {
        k: (v.astype(jnp.float32) if k.startswith(("neck_", "pts_", "nrm_", "msk_", "scale_", "uv_")) else v)
        for k, v in params.items()
    }
    enc_feat = jnp.concatenate([proj_sum.astype(jnp.float32), p32["uv_0"]], axis=-1)
    neck_feats = _run_convstack_jax(
        [enc_feat, p32["uv_1"], p32["uv_2"], p32["uv_3"], p32["uv_4"]],
        p32,
        "neck",
        cfg.cs_meta["neck"],
    )
    raw_coord = _run_convstack_jax(neck_feats, p32, "pts", cfg.cs_meta["points"])[-1]
    points = _remap_points_jax(raw_coord, cfg.remap_output)
    nrm_raw = _run_convstack_jax(neck_feats, p32, "nrm", cfg.cs_meta["normal"])[-1]
    normal = nrm_raw * jax.lax.rsqrt(jnp.sum(jnp.square(nrm_raw), axis=-1, keepdims=True) + 1e-12)
    mask_raw = _run_convstack_jax(neck_feats, p32, "msk", cfg.cs_meta["mask"])[-1]
    mask_prob = jax.nn.sigmoid(mask_raw[..., 0])

    sc = cls_tok
    for li in range(cfg.num_scale_layers):
        sc = einops.einsum(sc, p32[f"scale_{li}_w"], "b c, c d -> b d") + p32[f"scale_{li}_b"]
        if li < cfg.num_scale_layers - 1:
            sc = jax.nn.relu(sc)
    metric_scale = jnp.exp(sc[:, 0])

    return {
        "raw_coord": raw_coord,
        "points": points,
        "normal": normal,
        "mask_prob": mask_prob,
        "metric_scale": metric_scale,
        "encoder_feature": enc_feat,
    }


def _load_safetensors_config(path: Path) -> MoGe2Config:
    with safe_open(str(path), framework="numpy", device="cpu") as f:
        meta = f.metadata()
    if meta is None or "coglue3r_config_json" not in meta:
        raise KeyError(f"Missing 'coglue3r_config_json' metadata header in {path}")
    raw = json.loads(meta["coglue3r_config_json"])
    return MoGe2Config(**raw)


class MoGe2JAX:
    """Pure JAX + einops metric depth & normal predictor loaded from safetensors."""

    def __init__(self, safetensors_path: Path, compute_dtype: str = "auto"):
        path = Path(safetensors_path)
        self.cfg = _load_safetensors_config(path)
        np_weights = st_load_file(str(path))
        gpu_devs = [d for d in jax.devices() if d.platform == "gpu"]
        self.device = gpu_devs[0] if gpu_devs else jax.devices("cpu")[0]
        if compute_dtype == "auto":
            dt = jnp.float16 if self.device.platform == "gpu" else jnp.float32
        elif compute_dtype == "fp16":
            dt = jnp.float16
        else:
            dt = jnp.float32
        self.params = {
            k: jax.device_put(jnp.asarray(v, dtype=dt if k.startswith(("b", "patch_", "cls_", "register_", "pos_", "out_proj_")) else jnp.float32), self.device)
            for k, v in np_weights.items()
        }
        cfg_ref = self.cfg
        self._jit_fn = jax.jit(lambda img: _forward_moge2_jax(img, self.params, cfg_ref))

    def forward_raw(self, image_rgb_u8: np.ndarray) -> Dict[str, np.ndarray]:
        im_rs = cv2.resize(image_rgb_u8, (self.cfg.in_w, self.cfg.in_h), interpolation=cv2.INTER_AREA)
        x = (im_rs.astype(np.float32) / 255.0)[None, ...]
        out = self._jit_fn(jax.device_put(jnp.asarray(x, dtype=jnp.float32), self.device))
        return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}

    def infer_metric(
        self,
        image_rgb_u8: np.ndarray,
        fov_x_deg: Optional[float] = None,
        out_hw: Optional[Tuple[int, int]] = None,
    ) -> MoGe2Output:
        raw = self.forward_raw(image_rgb_u8)
        pts = raw["points"][0].copy()
        nrm = raw["normal"][0].copy()
        m_prob = raw["mask_prob"][0].copy()
        m_scale = float(raw["metric_scale"][0])
        enc_feat = raw["encoder_feature"][0].copy()

        mask_bin = m_prob > 0.5
        h, w, _ = pts.shape
        aspect = float(w) / float(h)
        if fov_x_deg is None:
            focal, shift = recover_focal_shift_np(pts, mask_bin)
        else:
            f_fixed = aspect / np.sqrt(1.0 + aspect ** 2) / np.tan(np.deg2rad(fov_x_deg * 0.5))
            focal, shift = recover_focal_shift_np(pts, mask_bin, focal=float(f_fixed))

        diag_scale = 0.5 * np.sqrt(1.0 + aspect ** 2)
        fx_n = focal * diag_scale / aspect
        fy_n = focal * diag_scale
        k_norm = np.array([[fx_n, 0.0, 0.5], [0.0, fy_n, 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        pts[..., 2] += shift
        mask_bin = mask_bin & (pts[..., 2] > 0.0) & np.isfinite(pts[..., 2])
        depth_metric = pts[..., 2] * m_scale

        # Force exact pinhole camera-space projection in meters
        uu, vv = np.meshgrid((np.arange(w, dtype=np.float64) + 0.5) / w, (np.arange(h, dtype=np.float64) + 0.5) / h)
        x_dir = (uu - 0.5) / fx_n
        y_dir = (vv - 0.5) / fy_n
        pts_metric = np.stack([x_dir * depth_metric, y_dir * depth_metric, depth_metric], axis=-1).astype(np.float32)

        if out_hw is not None and (out_hw[0] != h or out_hw[1] != w):
            oh, ow = out_hw
            depth_metric = cv2.resize(depth_metric, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            nrm = cv2.resize(nrm, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-8)
            m_prob = cv2.resize(m_prob, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            mask_bin = m_prob > 0.5
            h, w = oh, ow
            uu, vv = np.meshgrid((np.arange(w, dtype=np.float64) + 0.5) / w, (np.arange(h, dtype=np.float64) + 0.5) / h)
            x_dir = (uu - 0.5) / fx_n
            y_dir = (vv - 0.5) / fy_n
            pts_metric = np.stack([x_dir * depth_metric, y_dir * depth_metric, depth_metric], axis=-1).astype(np.float32)

        k_px = np.array([[fx_n * w, 0.0, 0.5 * w], [0.0, fy_n * h, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float64)
        return MoGe2Output(
            points_metric=pts_metric,
            depth_metric=depth_metric.astype(np.float32),
            normal=nrm.astype(np.float32),
            mask=mask_bin,
            mask_prob=m_prob.astype(np.float32),
            metric_scale=m_scale,
            intrinsics_norm=k_norm,
            intrinsics_px=k_px,
            encoder_feature=enc_feat,
        )
