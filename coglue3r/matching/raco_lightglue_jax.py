"""Pure JAX + einops & LiteRT (.tflite) inference for RaCo + ALIKED-N16 + LightGlue+.

Models supported (all pure TFLITE_BUILTINS, 0 custom ops, 0 PyTorch at runtime, 0 try: blocks):
  1. RaCo (cvg/RaCo v1.0.0)         : dense score / ranker / Cholesky covariance maps
  2. ALIKED-N16 descriptor          : explicit bilinear-gather DeformableConv2d + SDDH
  3. LightGlue+ (raco-aliked)       : 9-layer RoPE Self + Cross Transformer + MatchAssignment

Weight layout convention inside safetensors:
  - Conv2d kernels : HWIO (kH, kW, C_in, C_out), BatchNorm already folded
  - Linear kernels : (in_dim, out_dim) for direct x @ W + b
  - ALIKED agg_w   : (n_pos, C, D)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import einops
import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import maximum_filter

from .photon_dense_jax import MatchResult

_SELU_ALPHA = 1.6732632423543772
_SELU_SCALE = 1.0507009873554805
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class RaCoFeatures:
    keypoints_xy: np.ndarray       # (N, 2) pixel coords (x, y) with +0.5 offset
    keypoint_scores: np.ndarray    # (N,) global softmax probability
    ranker_scores: np.ndarray      # (N,) ranking score
    covariances: np.ndarray        # (N, 2, 2) metric pixel covariance Sigma = L @ L^T
    raw_keypoints_xy: np.ndarray   # (N, 2) pre-(+0.5) coordinates used for sampling


# ---------------------------------------------------------------------------
# Pure JAX + einops primitives
# ---------------------------------------------------------------------------
def _selu_jax(x: jnp.ndarray) -> jnp.ndarray:
    return _SELU_SCALE * jnp.where(x > 0.0, x, _SELU_ALPHA * (jnp.exp(x) - 1.0))


def _leaky_relu_jax(x: jnp.ndarray, slope: float = 0.01) -> jnp.ndarray:
    return jnp.where(x >= 0.0, x, slope * x)


def _conv_nhwc_jax(
    x: jnp.ndarray,
    w: jnp.ndarray,
    b: jnp.ndarray | None = None,
    pad: int = 0,
    reflect: bool = False,
) -> jnp.ndarray:
    if pad > 0 and reflect:
        x = jnp.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="reflect")
        padding = "VALID"
    elif pad > 0:
        padding = ((pad, pad), (pad, pad))
    else:
        padding = "VALID"
    y = jax.lax.conv_general_dilated(
        x, w, window_strides=(1, 1), padding=padding,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    if b is not None:
        y = y + b[None, None, None, :]
    return y


def _avg_pool_nhwc_jax(x: jnp.ndarray, k: int) -> jnp.ndarray:
    return jax.lax.reduce_window(
        x, 0.0, jax.lax.add, (1, k, k, 1), (1, k, k, 1), "VALID"
    ) / float(k * k)


def _bilinear_upsample_align_corners_jax(x: jnp.ndarray, out_h: int, out_w: int) -> jnp.ndarray:
    """Exact PyTorch nn.Upsample(mode='bilinear', align_corners=True) in NHWC."""
    b, h, w, c = x.shape
    if h == out_h and w == out_w:
        return x
    ys = jnp.linspace(0.0, float(h - 1), out_h, dtype=jnp.float32)
    xs = jnp.linspace(0.0, float(w - 1), out_w, dtype=jnp.float32)
    y0 = jnp.floor(ys).astype(jnp.int32)
    x0 = jnp.floor(xs).astype(jnp.int32)
    y1 = jnp.minimum(y0 + 1, h - 1)
    x1 = jnp.minimum(x0 + 1, w - 1)
    wy = (ys - y0.astype(jnp.float32))[None, :, None, None]
    wx = (xs - x0.astype(jnp.float32))[None, None, :, None]
    top = x[:, y0, :, :][:, :, x0, :] * (1.0 - wx) + x[:, y0, :, :][:, :, x1, :] * wx
    bot = x[:, y1, :, :][:, :, x0, :] * (1.0 - wx) + x[:, y1, :, :][:, :, x1, :] * wx
    return top * (1.0 - wy) + bot * wy


def _resblock_nhwc_jax(x: jnp.ndarray, w: Dict[str, jnp.ndarray], prefix: str) -> jnp.ndarray:
    out = _selu_jax(_conv_nhwc_jax(x, w[f"{prefix}.conv1.w"], w[f"{prefix}.conv1.b"], pad=1))
    out = _conv_nhwc_jax(out, w[f"{prefix}.conv2.w"], w[f"{prefix}.conv2.b"], pad=1)
    ident = _conv_nhwc_jax(x, w[f"{prefix}.match_dims.w"], w[f"{prefix}.match_dims.b"], pad=0)
    return _selu_jax(out + ident)


def raco_forward_jax(
    img_nhwc_01: jnp.ndarray,
    weights: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Pure JAX RaCo forward pass returning (raw_score_map, ranker_map, cholesky_maps) in NHWC."""
    mean = jnp.asarray(_IMAGENET_MEAN, dtype=jnp.float32)[None, None, None, :]
    std = jnp.asarray(_IMAGENET_STD, dtype=jnp.float32)[None, None, None, :]
    x = (img_nhwc_01.astype(jnp.float32) - mean) / std
    _, h, w, _ = x.shape

    x1 = _selu_jax(_conv_nhwc_jax(x, weights["raco.block1.conv1.w"], weights["raco.block1.conv1.b"], pad=1))
    x1 = _selu_jax(_conv_nhwc_jax(x1, weights["raco.block1.conv2.w"], weights["raco.block1.conv2.b"], pad=1))
    x2 = _resblock_nhwc_jax(_avg_pool_nhwc_jax(x1, 2), weights, "raco.block2")
    x3 = _resblock_nhwc_jax(_avg_pool_nhwc_jax(x2, 4), weights, "raco.block3")
    x4 = _resblock_nhwc_jax(_avg_pool_nhwc_jax(x3, 4), weights, "raco.block4")

    a1 = _selu_jax(_conv_nhwc_jax(x1, weights["raco.conv1.w"], weights["raco.conv1.b"], pad=0))
    a2 = _selu_jax(_conv_nhwc_jax(x2, weights["raco.conv2.w"], weights["raco.conv2.b"], pad=1))
    a3 = _selu_jax(_conv_nhwc_jax(x3, weights["raco.conv3.w"], weights["raco.conv3.b"], pad=1))
    a4 = _selu_jax(_conv_nhwc_jax(x4, weights["raco.conv4.w"], weights["raco.conv4.b"], pad=1))

    a2_up = _bilinear_upsample_align_corners_jax(a2, h, w)
    a3_up = _bilinear_upsample_align_corners_jax(a3, h, w)
    a4_up = _bilinear_upsample_align_corners_jax(a4, h, w)
    feat = jnp.concatenate([a1, a2_up, a3_up, a4_up], axis=-1)

    s = _selu_jax(_conv_nhwc_jax(feat, weights["raco.score_head.0.w"], weights["raco.score_head.0.b"], pad=0))
    s = _selu_jax(_conv_nhwc_jax(s, weights["raco.score_head.2.w"], weights["raco.score_head.2.b"], pad=1))
    s = _selu_jax(_conv_nhwc_jax(s, weights["raco.score_head.4.w"], weights["raco.score_head.4.b"], pad=1))
    raw_score_map = _conv_nhwc_jax(s, weights["raco.score_head.6.w"], weights["raco.score_head.6.b"], pad=1)

    r = x
    for i in range(9):
        r = _resblock_nhwc_jax(r, weights, f"raco.ranker_head.{i}")
    ranker_map = _conv_nhwc_jax(r, weights["raco.ranker_head.9.w"], weights["raco.ranker_head.9.b"], pad=2, reflect=True)

    c = _leaky_relu_jax(_conv_nhwc_jax(feat, weights["raco.cov_head.0.w"], weights["raco.cov_head.0.b"], pad=1, reflect=True))
    c = _leaky_relu_jax(_conv_nhwc_jax(c, weights["raco.cov_head.2.w"], weights["raco.cov_head.2.b"], pad=1, reflect=True))
    c = _leaky_relu_jax(_conv_nhwc_jax(c, weights["raco.cov_head.4.w"], weights["raco.cov_head.4.b"], pad=1, reflect=True))
    c = _conv_nhwc_jax(c, weights["raco.cov_head.6.w"], weights["raco.cov_head.6.b"], pad=0)
    l11 = jax.nn.softplus(c[..., 0:1])
    l21 = c[..., 1:2]
    l22 = jax.nn.softplus(c[..., 2:3])
    cholesky_maps = jnp.concatenate([l11, l21, l22], axis=-1)
    return raw_score_map, ranker_map, cholesky_maps


def _bilinear_sample_zeros_nhwc_jax(feat: jnp.ndarray, y: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Exact bilinear sampling with zero out-of-bounds padding (matches PyTorch deform_conv2d / grid_sample)."""
    b, h, w, c = feat.shape
    y0 = jnp.floor(y).astype(jnp.int32)
    x0 = jnp.floor(x).astype(jnp.int32)
    y1 = y0 + 1
    x1 = x0 + 1
    wy1 = y - y0.astype(jnp.float32)
    wx1 = x - x0.astype(jnp.float32)
    wy0 = 1.0 - wy1
    wx0 = 1.0 - wx1

    def _gather(yy: jnp.ndarray, xx: jnp.ndarray) -> jnp.ndarray:
        valid = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        yc = jnp.clip(yy, 0, h - 1)
        xc = jnp.clip(xx, 0, w - 1)
        flat = einops.rearrange(feat, "b h w c -> b (h w) c")
        idx = yc * w + xc
        vals = jnp.take_along_axis(flat, idx[..., None], axis=1)
        return jnp.where(valid[..., None], vals, 0.0)

    shape = y.shape
    flat_y0 = y0.reshape(b, -1)
    flat_y1 = y1.reshape(b, -1)
    flat_x0 = x0.reshape(b, -1)
    flat_x1 = x1.reshape(b, -1)
    v00 = _gather(flat_y0, flat_x0).reshape(*shape, c)
    v01 = _gather(flat_y0, flat_x1).reshape(*shape, c)
    v10 = _gather(flat_y1, flat_x0).reshape(*shape, c)
    v11 = _gather(flat_y1, flat_x1).reshape(*shape, c)
    return (
        v00 * (wy0 * wx0)[..., None]
        + v01 * (wy0 * wx1)[..., None]
        + v10 * (wy1 * wx0)[..., None]
        + v11 * (wy1 * wx1)[..., None]
    )


def _deform_conv3x3_nhwc_jax(
    x: jnp.ndarray,
    w_off: jnp.ndarray,
    b_off: jnp.ndarray,
    w_reg: jnp.ndarray,
    b_reg: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Explicit bilinear-gather 3x3 DeformableConv2d matching torchvision.ops.deform_conv2d."""
    b, h, w, c_in = x.shape
    max_off = float(max(h, w)) / 4.0
    offset = jnp.clip(_conv_nhwc_jax(x, w_off, b_off, pad=1), -max_off, max_off)
    # PyTorch offset channels: (dy_0, dx_0, dy_1, dx_1, ..., dy_8, dx_8) in row-major 3x3 order
    gy, gx = jnp.meshgrid(jnp.arange(h, dtype=jnp.float32), jnp.arange(w, dtype=jnp.float32), indexing="ij")
    out = jnp.zeros((b, h, w, w_reg.shape[3]), dtype=jnp.float32)
    idx = 0
    for kh in range(3):
        for kw in range(3):
            dy = offset[..., 2 * idx]
            dx = offset[..., 2 * idx + 1]
            ys = gy[None, :, :] + float(kh - 1) + dy
            xs = gx[None, :, :] + float(kw - 1) + dx
            sampled = _bilinear_sample_zeros_nhwc_jax(x, ys, xs)  # (b, h, w, c_in)
            out = out + einops.einsum(sampled, w_reg[kh, kw], "b h w i, i o -> b h w o")
            idx += 1
    if b_reg is not None:
        out = out + b_reg[None, None, None, :]
    return out


def _aliked_resblock_jax(x: jnp.ndarray, weights: Dict[str, jnp.ndarray], prefix: str, is_dcn: bool) -> jnp.ndarray:
    if is_dcn:
        out = _deform_conv3x3_nhwc_jax(
            x,
            weights[f"{prefix}.conv1.off.w"], weights[f"{prefix}.conv1.off.b"],
            weights[f"{prefix}.conv1.reg.w"], weights[f"{prefix}.conv1.reg.b"],
        )
        out = _selu_jax(out)
        out = _deform_conv3x3_nhwc_jax(
            out,
            weights[f"{prefix}.conv2.off.w"], weights[f"{prefix}.conv2.off.b"],
            weights[f"{prefix}.conv2.reg.w"], weights[f"{prefix}.conv2.reg.b"],
        )
    else:
        out = _selu_jax(_conv_nhwc_jax(x, weights[f"{prefix}.conv1.w"], weights[f"{prefix}.conv1.b"], pad=1))
        out = _conv_nhwc_jax(out, weights[f"{prefix}.conv2.w"], weights[f"{prefix}.conv2.b"], pad=1)
    ident = _conv_nhwc_jax(x, weights[f"{prefix}.ds.w"], weights[f"{prefix}.ds.b"], pad=0)
    return _selu_jax(out + ident)


def aliked_dense_map_jax(img_nhwc_01: jnp.ndarray, weights: Dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Pure JAX ALIKED-N16 dense feature map (L2-normalized NHWC, 128 channels)."""
    x = img_nhwc_01.astype(jnp.float32)
    _, h, w, _ = x.shape
    x1 = _selu_jax(_conv_nhwc_jax(x, weights["aliked.block1.conv1.w"], weights["aliked.block1.conv1.b"], pad=1))
    x1 = _selu_jax(_conv_nhwc_jax(x1, weights["aliked.block1.conv2.w"], weights["aliked.block1.conv2.b"], pad=1))
    x2 = _aliked_resblock_jax(_avg_pool_nhwc_jax(x1, 2), weights, "aliked.block2", is_dcn=False)
    x3 = _aliked_resblock_jax(_avg_pool_nhwc_jax(x2, 4), weights, "aliked.block3", is_dcn=True)
    x4 = _aliked_resblock_jax(_avg_pool_nhwc_jax(x3, 4), weights, "aliked.block4", is_dcn=True)

    a1 = _selu_jax(_conv_nhwc_jax(x1, weights["aliked.conv1.w"], weights["aliked.conv1.b"], pad=0))
    a2 = _selu_jax(_conv_nhwc_jax(x2, weights["aliked.conv2.w"], weights["aliked.conv2.b"], pad=0))
    a3 = _selu_jax(_conv_nhwc_jax(x3, weights["aliked.conv3.w"], weights["aliked.conv3.b"], pad=0))
    a4 = _selu_jax(_conv_nhwc_jax(x4, weights["aliked.conv4.w"], weights["aliked.conv4.b"], pad=0))

    a2_up = _bilinear_upsample_align_corners_jax(a2, h, w)
    a3_up = _bilinear_upsample_align_corners_jax(a3, h, w)
    a4_up = _bilinear_upsample_align_corners_jax(a4, h, w)
    feat = jnp.concatenate([a1, a2_up, a3_up, a4_up], axis=-1)
    return feat / (jnp.linalg.norm(feat, axis=-1, keepdims=True) + 1e-12)


def aliked_describe_jax(
    img_nhwc_01: jnp.ndarray,
    kpts_xy: jnp.ndarray,
    weights: Dict[str, jnp.ndarray],
    coords_offset: float = 0.0,
) -> jnp.ndarray:
    """Pure JAX ALIKED-N16 dense encoder + SDDH descriptor head for B=1, N keypoints."""
    feat = aliked_dense_map_jax(img_nhwc_01, weights)  # (1, H, W, 128)
    _, h, w, c = feat.shape
    # kpts_xy: (1, N, 2) pixel coordinates matching RaCo's output (+coords_offset convention)
    kpts_wh = jnp.clip(kpts_xy[0] - coords_offset, jnp.array([0.0, 0.0]), jnp.array([float(w - 1), float(h - 1)]))
    kpts_long = jnp.floor(kpts_wh).astype(jnp.int32)  # PyTorch .long() for non-negative floats
    kx_i, ky_i = kpts_long[:, 0], kpts_long[:, 1]

    # Extract 3x3 patches matching upstream ALIKED get_patches (clamped corner, no zero pad)
    kx_c = jnp.clip(kx_i - 1, 0, w - 4)
    ky_c = jnp.clip(ky_i - 1, 0, h - 4)
    feat0 = feat[0]
    patch_rows = []
    for dy in range(3):
        col_list = []
        for dx in range(3):
            col_list.append(feat0[ky_c + dy, kx_c + dx, :])  # (N, C)
        patch_rows.append(jnp.stack(col_list, axis=1))  # (N, 3, C)
    patches = jnp.stack(patch_rows, axis=1)  # (N, 3, 3, C)

    # SDDH offset_conv: 3x3 valid conv -> SELU -> 1x1 conv
    off_w0 = weights["aliked.sddh.off0.w"]  # (3, 3, C, 2*n_pos)
    off_b0 = weights["aliked.sddh.off0.b"]
    off_w1 = weights["aliked.sddh.off1.w"]  # (1, 1, 2*n_pos, 2*n_pos)
    off_b1 = weights["aliked.sddh.off1.b"]
    n_pos = off_w0.shape[3] // 2
    max_off = float(max(h, w)) / 4.0

    off = _selu_jax(einops.einsum(patches, off_w0, "n y x c, y x c o -> n o") + off_b0[None, :])
    off = einops.einsum(off, off_w1[0, 0], "n i, i o -> n o") + off_b1[None, :]
    off = jnp.clip(off, -max_off, max_off)
    # PyTorch: view(N, 2, n_pos).permute(0, 2, 1) -> [dx_0..dx_{P-1}, dy_0..dy_{P-1}] stacked as (N, n_pos, 2)
    off = einops.rearrange(off, "n (two p) -> n p two", two=2, p=n_pos)

    pos_xy = kpts_wh[:, None, :] + off  # (N, n_pos, 2) in (x, y) pixel coords
    sampled = _bilinear_sample_zeros_nhwc_jax(feat, pos_xy[None, ..., 1], pos_xy[None, ..., 0])[0]  # (N, n_pos, C)

    # sf_conv (1x1) + SELU + agg_weights (n_pos, C, D) + L2 normalize
    sf_w = weights["aliked.sddh.sf.w"][0, 0]  # (C, C)
    sampled = _selu_jax(einops.einsum(sampled, sf_w, "n p c, c o -> n p o"))
    agg_w = weights["aliked.sddh.agg_w"]  # (n_pos, C, D)
    descs = einops.einsum(sampled, agg_w, "n p c, p c d -> n d")
    descs = descs / (jnp.linalg.norm(descs, axis=-1, keepdims=True) + 1e-12)
    return descs[None, :, :]  # (1, N, D)


def _layer_norm_jax(x: jnp.ndarray, gamma: jnp.ndarray, beta: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + eps) * gamma + beta


def _apply_rope_jax(cos_sin: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
    # cos_sin: (2, B, 1, N, D_h), t: (B, H, N, D_h)
    t_pair = einops.rearrange(t, "b h n (p two) -> b h n p two", two=2)
    t_rot = jnp.stack([-t_pair[..., 1], t_pair[..., 0]], axis=-1)
    t_rot = einops.rearrange(t_rot, "b h n p two -> b h n (p two)")
    return t * cos_sin[0] + t_rot * cos_sin[1]


def lightglue_forward_jax(
    kpts0_norm: jnp.ndarray,
    kpts1_norm: jnp.ndarray,
    desc0: jnp.ndarray,
    desc1: jnp.ndarray,
    weights: Dict[str, jnp.ndarray],
    n_layers: int = 9,
    num_heads: int = 4,
) -> jnp.ndarray:
    """Pure JAX LightGlue+ forward pass (static n_layers=9, returns log_assignment [B, M+1, N+1])."""
    if "lg.input_proj.w" in weights:
        x0 = desc0 @ weights["lg.input_proj.w"] + weights["lg.input_proj.b"]
        x1 = desc1 @ weights["lg.input_proj.w"] + weights["lg.input_proj.b"]
    else:
        x0, x1 = desc0, desc1

    def _fourier_pos(kp: jnp.ndarray) -> jnp.ndarray:
        proj = kp @ weights["lg.posenc.Wr.w"]  # (B, N, D_h/2)
        c = jnp.repeat(jnp.cos(proj), 2, axis=-1)[:, None, :, :]
        s = jnp.repeat(jnp.sin(proj), 2, axis=-1)[:, None, :, :]
        return jnp.stack([c, s], axis=0)  # (2, B, 1, N, D_h)

    enc0 = _fourier_pos(kpts0_norm)
    enc1 = _fourier_pos(kpts1_norm)
    d_head = x0.shape[-1] // num_heads
    inv_sqrt_dh = float(d_head) ** -0.5
    quarter_dh = float(d_head) ** -0.25

    def _ffn(x: jnp.ndarray, msg: jnp.ndarray, p: str) -> jnp.ndarray:
        cat = jnp.concatenate([x, msg], axis=-1)
        h = cat @ weights[f"{p}.ffn.0.w"] + weights[f"{p}.ffn.0.b"]
        h = _layer_norm_jax(h, weights[f"{p}.ffn.1.g"], weights[f"{p}.ffn.1.b"])
        h = jax.nn.gelu(h, approximate=False)
        return h @ weights[f"{p}.ffn.3.w"] + weights[f"{p}.ffn.3.b"]

    def _self_block(x: jnp.ndarray, enc: jnp.ndarray, p: str) -> jnp.ndarray:
        qkv = x @ weights[f"{p}.Wqkv.w"] + weights[f"{p}.Wqkv.b"]
        qkv = einops.rearrange(qkv, "b n (h d three) -> b h n d three", h=num_heads, d=d_head, three=3)
        q, k, v = qkv[..., 0], qkv[..., 1], qkv[..., 2]
        q = _apply_rope_jax(enc, q)
        k = _apply_rope_jax(enc, k)
        sim = einops.einsum(q, k, "b h i d, b h j d -> b h i j") * inv_sqrt_dh
        attn = jax.nn.softmax(sim, axis=-1)
        ctx = einops.einsum(attn, v, "b h i j, b h j d -> b h i d")
        ctx = einops.rearrange(ctx, "b h n d -> b n (h d)")
        msg = ctx @ weights[f"{p}.out_proj.w"] + weights[f"{p}.out_proj.b"]
        return x + _ffn(x, msg, p)

    def _cross_block(a: jnp.ndarray, b_: jnp.ndarray, p: str) -> Tuple[jnp.ndarray, jnp.ndarray]:
        qk0 = (a @ weights[f"{p}.to_qk.w"] + weights[f"{p}.to_qk.b"]) * quarter_dh
        qk1 = (b_ @ weights[f"{p}.to_qk.w"] + weights[f"{p}.to_qk.b"]) * quarter_dh
        v0 = a @ weights[f"{p}.to_v.w"] + weights[f"{p}.to_v.b"]
        v1 = b_ @ weights[f"{p}.to_v.w"] + weights[f"{p}.to_v.b"]
        qk0 = einops.rearrange(qk0, "b n (h d) -> b h n d", h=num_heads, d=d_head)
        qk1 = einops.rearrange(qk1, "b n (h d) -> b h n d", h=num_heads, d=d_head)
        v0 = einops.rearrange(v0, "b n (h d) -> b h n d", h=num_heads, d=d_head)
        v1 = einops.rearrange(v1, "b n (h d) -> b h n d", h=num_heads, d=d_head)
        sim = einops.einsum(qk0, qk1, "b h i d, b h j d -> b h i j")
        attn01 = jax.nn.softmax(sim, axis=-1)
        attn10 = jax.nn.softmax(einops.rearrange(sim, "b h i j -> b h j i"), axis=-1)
        m0 = einops.rearrange(einops.einsum(attn01, v1, "b h i j, b h j d -> b h i d"), "b h n d -> b n (h d)")
        m1 = einops.rearrange(einops.einsum(attn10, v0, "b h j i, b h i d -> b h j d"), "b h n d -> b n (h d)")
        m0 = m0 @ weights[f"{p}.to_out.w"] + weights[f"{p}.to_out.b"]
        m1 = m1 @ weights[f"{p}.to_out.w"] + weights[f"{p}.to_out.b"]
        return a + _ffn(a, m0, p), b_ + _ffn(b_, m1, p)

    for li in range(n_layers):
        x0 = _self_block(x0, enc0, f"lg.t.{li}.sa")
        x1 = _self_block(x1, enc1, f"lg.t.{li}.sa")
        x0, x1 = _cross_block(x0, x1, f"lg.t.{li}.ca")

    # Final MatchAssignment (layer n_layers - 1)
    ap = f"lg.assign.{n_layers - 1}"
    d_dim = x0.shape[-1]
    scale_d = float(d_dim) ** -0.25
    md0 = (x0 @ weights[f"{ap}.fp.w"] + weights[f"{ap}.fp.b"]) * scale_d
    md1 = (x1 @ weights[f"{ap}.fp.w"] + weights[f"{ap}.fp.b"]) * scale_d
    sim = einops.einsum(md0, md1, "b m d, b n d -> b m n")
    z0 = x0 @ weights[f"{ap}.m.w"] + weights[f"{ap}.m.b"]  # (B, M, 1)
    z1 = x1 @ weights[f"{ap}.m.w"] + weights[f"{ap}.m.b"]  # (B, N, 1)

    cert = jax.nn.log_sigmoid(z0) + einops.rearrange(jax.nn.log_sigmoid(z1), "b n one -> b one n")
    s0 = jax.nn.log_softmax(sim, axis=-1)
    s1 = jax.nn.log_softmax(sim, axis=-2)
    b_sz, m_sz, n_sz = sim.shape
    out = jnp.zeros((b_sz, m_sz + 1, n_sz + 1), dtype=jnp.float32)
    out = out.at[:, :m_sz, :n_sz].set(s0 + s1 + cert)
    out = out.at[:, :m_sz, n_sz].set(jax.nn.log_sigmoid(-z0[..., 0]))
    out = out.at[:, m_sz, :n_sz].set(jax.nn.log_sigmoid(-z1[..., 0]))
    return out


# ---------------------------------------------------------------------------
# Pure NumPy post-processing (exact match with upstream RaCo & LightGlue)
# ---------------------------------------------------------------------------
def _bilinear_sample_border_np(arr_hwc: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Exact match to PyTorch grid_sample(..., mode='bilinear', padding_mode='border', align_corners=True)."""
    h, w, _ = arr_hwc.shape
    xs = np.clip(xy[:, 0], 0.0, float(w - 1))
    ys = np.clip(xy[:, 1], 0.0, float(h - 1))
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (xs - x0)[:, None]
    wy = (ys - y0)[:, None]
    top = arr_hwc[y0, x0] * (1.0 - wx) + arr_hwc[y0, x1] * wx
    bot = arr_hwc[y1, x0] * (1.0 - wx) + arr_hwc[y1, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def raco_postprocess_np(
    raw_score_hw1: np.ndarray,
    ranker_hw1: np.ndarray,
    cholesky_hw3: np.ndarray,
    max_num_keypoints: int = 1024,
    nms_radius: int = 3,
    subpixel_temp: float = 0.5,
) -> RaCoFeatures:
    """NMS + top-k + local patch softmax subpixel refinement + exact 2x2 covariance Sigma = L L^T."""
    raw = np.squeeze(raw_score_hw1, axis=-1).astype(np.float32) if raw_score_hw1.ndim == 3 else raw_score_hw1.astype(np.float32)
    rank = ranker_hw1.astype(np.float32) if ranker_hw1.ndim == 3 else ranker_hw1[..., None].astype(np.float32)
    chol = cholesky_hw3.astype(np.float32)
    h, w = raw.shape

    flat_r = raw.reshape(-1)
    flat_r_shift = flat_r - float(np.max(flat_r))
    probs_flat = np.exp(flat_r_shift)
    probs_flat /= float(np.sum(probs_flat))
    probs = probs_flat.reshape(h, w)

    max_p = maximum_filter(probs, size=nms_radius, mode="constant", cval=0.0)
    nms_p = probs * (probs == max_p)
    flat_nms = nms_p.reshape(-1)
    top_inds = np.argpartition(-flat_nms, max_num_keypoints)[:max_num_keypoints]
    top_inds = top_inds[np.argsort(-flat_nms[top_inds])]
    hy = top_inds // w
    wx = top_inds % w

    # Subpixel offsets over nms_radius x nms_radius patch centered at (wx, hy)
    r = nms_radius // 2
    padded = np.pad(raw, ((r, r), (r, r)), mode="constant", constant_values=0.0)
    grid = np.arange(-r, r + 1, dtype=np.float32)
    og_y, og_x = np.meshgrid(grid, grid, indexing="ij")
    off_xy = np.stack([og_x.reshape(-1), og_y.reshape(-1)], axis=-1)  # (K*K, 2)
    patches = np.stack(
        [padded[hy + (dy + r), wx + (dx + r)] for dy in range(-r, r + 1) for dx in range(-r, r + 1)],
        axis=-1,
    )  # (N, K*K)
    scaled = patches / float(subpixel_temp)
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    pw = np.exp(scaled)
    pw /= np.sum(pw, axis=-1, keepdims=True)
    sub_off = pw @ off_xy  # (N, 2) in (dx, dy)

    raw_kpts = np.stack([wx.astype(np.float32), hy.astype(np.float32)], axis=-1) + sub_off
    kp_scores = _bilinear_sample_border_np(probs[..., None], raw_kpts)[:, 0]
    rk_scores = _bilinear_sample_border_np(rank, raw_kpts)[:, 0]
    l_vec = _bilinear_sample_border_np(chol, raw_kpts)  # (N, 3): L11, L21, L22
    l11, l21, l22 = l_vec[:, 0], l_vec[:, 1], l_vec[:, 2]
    covs = np.zeros((raw_kpts.shape[0], 2, 2), dtype=np.float32)
    covs[:, 0, 0] = l11 * l11
    covs[:, 0, 1] = l11 * l21
    covs[:, 1, 0] = l11 * l21
    covs[:, 1, 1] = l21 * l21 + l22 * l22

    return RaCoFeatures(
        keypoints_xy=raw_kpts + 0.5,
        keypoint_scores=kp_scores,
        ranker_scores=rk_scores,
        covariances=covs,
        raw_keypoints_xy=raw_kpts,
    )


def normalize_keypoints_np(kpts_xy: np.ndarray, h: int, w: int) -> np.ndarray:
    """Exact LightGlue normalize_keypoints convention (size=[W, H])."""
    size = np.array([float(w), float(h)], dtype=np.float32)
    shift = size * 0.5
    scale = float(np.max(size)) * 0.5
    return ((kpts_xy.astype(np.float32) - shift[None, :]) / scale).astype(np.float32)


def lightglue_postprocess_np(
    log_assignment: np.ndarray,
    filter_threshold: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract mutual matches and exp(score) confidences from [M+1, N+1] log_assignment."""
    scores = log_assignment[0] if log_assignment.ndim == 3 else log_assignment
    core = scores[:-1, :-1]
    m0 = np.argmax(core, axis=1)
    m1 = np.argmax(core, axis=0)
    max0_v = core[np.arange(core.shape[0]), m0]
    mutual = np.arange(core.shape[0]) == m1[m0]
    mscores = np.where(mutual, np.exp(max0_v), 0.0)
    valid = mutual & (mscores > filter_threshold)
    idx0 = np.nonzero(valid)[0].astype(np.int32)
    idx1 = m0[idx0].astype(np.int32)
    return idx0, idx1, mscores[idx0].astype(np.float32)


def _resize_image_01_nhwc(img_rgb: np.ndarray, out_h: int, out_w: int) -> Tuple[np.ndarray, float, float]:
    """Resize uint8 RGB image to (out_h, out_w) float32 [0..1] NHWC and return (sx, sy) to map back."""
    import cv2

    ih, iw = img_rgb.shape[:2]
    resized = cv2.resize(img_rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    nhwc = (resized.astype(np.float32) / 255.0)[None, :, :, :]
    return nhwc, float(iw) / float(out_w), float(ih) / float(out_h)


# ---------------------------------------------------------------------------
# Pure LiteRT (.tflite) End-to-End Matcher Drop-in (ZERO PyTorch / ZERO TF)
# ---------------------------------------------------------------------------
class RaCoLightGlueLiteRT:
    """Runs RaCo + ALIKED-N16 + LightGlue+ purely through ai_edge_litert Interpreters."""

    def __init__(
        self,
        raco_tflite: Path,
        aliked_tflite: Path,
        lightglue_tflite: Path,
        num_threads: int = 3,
        max_kpts: int = 1024,
        filter_threshold: float = 0.1,
    ) -> None:
        from ai_edge_litert.interpreter import Interpreter

        self.max_kpts = int(max_kpts)
        self.filter_threshold = float(filter_threshold)

        self.raco_itp = Interpreter(model_path=str(raco_tflite), num_threads=num_threads)
        self.raco_itp.allocate_tensors()
        self.raco_in = self.raco_itp.get_input_details()
        self.raco_out = self.raco_itp.get_output_details()
        self.in_h = int(self.raco_in[0]["shape"][1])
        self.in_w = int(self.raco_in[0]["shape"][2])

        self.aliked_itp = Interpreter(model_path=str(aliked_tflite), num_threads=num_threads)
        self.aliked_itp.allocate_tensors()
        self.aliked_in = self.aliked_itp.get_input_details()
        self.aliked_out = self.aliked_itp.get_output_details()

        self.lg_itp = Interpreter(model_path=str(lightglue_tflite), num_threads=num_threads)
        self.lg_itp.allocate_tensors()
        self.lg_in = self.lg_itp.get_input_details()
        self.lg_out = self.lg_itp.get_output_details()

    def _map_outputs_by_shape(self, itp, out_details) -> Dict[str, np.ndarray]:
        out = {}
        for d in out_details:
            out[d["name"]] = np.asarray(itp.get_tensor(d["index"]))
        return out

    def extract(self, img_rgb: np.ndarray) -> Tuple[RaCoFeatures, np.ndarray, float, float]:
        nhwc, sx, sy = _resize_image_01_nhwc(img_rgb, self.in_h, self.in_w)
        self.raco_itp.set_tensor(self.raco_in[0]["index"], nhwc)
        self.raco_itp.invoke()
        # Sort outputs deterministically: TF2 alphabetical dict keys map
        # cholesky -> Identity (C=3), ranker -> Identity_1 (C=1), raw_score -> Identity_2 (C=1).
        raw_map = None
        rank_map = None
        chol_map = None
        single_ch = []
        for d in self.raco_out:
            arr = np.asarray(self.raco_itp.get_tensor(d["index"]))
            nm = d["name"].lower()
            if arr.shape[-1] == 3 or "chol" in nm or "cov" in nm:
                chol_map = arr[0]
            elif "rank" in nm:
                rank_map = arr[0]
            elif "raw" in nm or "score" in nm:
                raw_map = arr[0]
            else:
                single_ch.append((d["name"], arr[0]))
        if rank_map is None and raw_map is None and len(single_ch) == 2:
            single_ch.sort(key=lambda kv: kv[0])
            rank_map = single_ch[0][1]
            raw_map = single_ch[1][1]
        if raw_map is None or rank_map is None or chol_map is None:
            names = [(d["name"], list(d["shape"])) for d in self.raco_out]
            raise RuntimeError(f"Could not map RaCo LiteRT outputs deterministically: {names}")
        feats = raco_postprocess_np(raw_map, rank_map, chol_map, max_num_keypoints=self.max_kpts)

        # Feed exact (1, H, W, 3) image + (1, N, 2) RaCo keypoints to ALIKED-N16 LiteRT
        kpts_in = feats.keypoints_xy[None, :, :].astype(np.float32)
        for d in self.aliked_in:
            if len(d["shape"]) == 4:
                self.aliked_itp.set_tensor(d["index"], nhwc)
            else:
                self.aliked_itp.set_tensor(d["index"], kpts_in)
        self.aliked_itp.invoke()
        descs = np.asarray(self.aliked_itp.get_tensor(self.aliked_out[0]["index"]))[0].astype(np.float32)
        return feats, descs, sx, sy

    def match_features(
        self,
        feat_a: Tuple[RaCoFeatures, np.ndarray, float, float],
        feat_b: Tuple[RaCoFeatures, np.ndarray, float, float],
        hw_a: Tuple[int, int],
        hw_b: Tuple[int, int],
        mask_a: np.ndarray,
        mask_b: np.ndarray,
    ) -> MatchResult:
        fa, da, sxa, sya = feat_a
        fb, db, sxb, syb = feat_b

        k0_n = normalize_keypoints_np(fa.keypoints_xy, self.in_h, self.in_w)[None, :, :]
        k1_n = normalize_keypoints_np(fb.keypoints_xy, self.in_h, self.in_w)[None, :, :]
        d0 = da[None, :, :].astype(np.float32)
        d1 = db[None, :, :].astype(np.float32)

        for d in self.lg_in:
            nm = d["name"].lower()
            shp = tuple(d["shape"])
            if shp[-1] == 2:
                val = k0_n if ("0" in nm or "kpts0" in nm) else k1_n
            else:
                val = d0 if ("0" in nm or "desc0" in nm) else d1
            self.lg_itp.set_tensor(d["index"], val)
        self.lg_itp.invoke()
        log_assign = np.asarray(self.lg_itp.get_tensor(self.lg_out[0]["index"]))
        idx0, idx1, mscores = lightglue_postprocess_np(log_assign, filter_threshold=self.filter_threshold)
        if idx0.size == 0:
            return MatchResult(
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0, 2), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                0,
            )

        pts_a = fa.keypoints_xy[idx0].copy()
        pts_b = fb.keypoints_xy[idx1].copy()
        pts_a[:, 0] *= sxa
        pts_a[:, 1] *= sya
        pts_b[:, 0] *= sxb
        pts_b[:, 1] *= syb

        # Exact RaCo metric covariance inverse-uncertainty weights: w_i = m_i / (tr(Sigma_a) + tr(Sigma_b) + 1)
        tr_a = (fa.covariances[idx0, 0, 0] * (sxa * sxa)) + (fa.covariances[idx0, 1, 1] * (sya * sya))
        tr_b = (fb.covariances[idx1, 0, 0] * (sxb * sxb)) + (fb.covariances[idx1, 1, 1] * (syb * syb))
        w_cov = (mscores / (tr_a + tr_b + 1.0)).astype(np.float32)

        ha, wa = hw_a
        hb, wb = hw_b
        mha, mwa = mask_a.shape
        mhb, mwb = mask_b.shape
        ax_m = np.clip(np.round(pts_a[:, 0] * mwa / wa).astype(int), 0, mwa - 1)
        ay_m = np.clip(np.round(pts_a[:, 1] * mha / ha).astype(int), 0, mha - 1)
        bx_m = np.clip(np.round(pts_b[:, 0] * mwb / wb).astype(int), 0, mwb - 1)
        by_m = np.clip(np.round(pts_b[:, 1] * mhb / hb).astype(int), 0, mhb - 1)
        keep = mask_a[ay_m, ax_m] & mask_b[by_m, bx_m]

        return MatchResult(
            pts_a_px=pts_a[keep].astype(np.float32),
            pts_b_px=pts_b[keep].astype(np.float32),
            certainty=mscores[keep].astype(np.float32),
            weights=w_cov[keep].astype(np.float32),
            coarse_mutual_count=int(idx0.size),
        )

    def match_frames(
        self,
        img_a_rgb: np.ndarray,
        img_b_rgb: np.ndarray,
        mask_a: np.ndarray,
        mask_b: np.ndarray,
    ) -> MatchResult:
        feat_a = self.extract(img_a_rgb)
        feat_b = self.extract(img_b_rgb)
        return self.match_features(
            feat_a,
            feat_b,
            img_a_rgb.shape[:2],
            img_b_rgb.shape[:2],
            mask_a,
            mask_b,
        )
