"""Pure JAX + einops Spatial PHOTON attention & cross-image hierarchical matcher.

Zero retraining, zero PyTorch imports, zero try/except blocks.
Supports both `use_scan=True` (memory-capped GPU scaling) and `use_scan=False`
(static graph ideal for pure TFLITE_BUILTINS LiteRT export).
"""

from typing import Dict

import einops
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


def layer_norm_jax(x, w, b, eps: float = 1e-6):
    xf = x.astype(jnp.float32)
    mu = jnp.mean(xf, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(xf - mu), axis=-1, keepdims=True)
    out = (xf - mu) * lax.rsqrt(var + eps)
    return (out * w.astype(jnp.float32) + b.astype(jnp.float32)).astype(x.dtype)


def _make_local_tile_mask_np(gh: int, gw: int, local_radius: int):
    rr, cc = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    coords = np.stack([rr.ravel(), cc.ravel()], axis=-1)
    cheb = np.abs(coords[:, None, :] - coords[None, :, :]).max(axis=-1)
    is_local = cheb <= local_radius
    return is_local, int(is_local.sum(axis=-1).max())


def spatial_photon_attention_jax(
    x,
    qkv_w,
    qkv_b,
    proj_w,
    proj_b,
    hp: int,
    wp: int,
    num_heads: int = 16,
    tile_size: int = 4,
    local_radius: int = 1,
    top_k_salient: int = 12,
    tile_chunk: int = 32,
    use_scan: bool = True,
):
    b, n, c = x.shape
    d = c // num_heads
    scale = d ** -0.5
    n_pre = n - hp * wp
    t = tile_size
    ta = t * t
    gh = (hp + t - 1) // t
    gw = (wp + t - 1) // t
    m_tiles = gh * gw
    pad_h, pad_w = gh * t - hp, gw * t - wp

    qkv = einops.einsum(x, qkv_w, "b n c, c three_c -> b n three_c") + qkv_b
    q, k, v = einops.rearrange(qkv, "b n (three h d) -> three b h n d", three=3, h=num_heads)

    q_pre = q[:, :, :n_pre, :]
    sc_pre = einops.einsum(q_pre, k, "b h i d, b h j d -> b h i j") * scale
    aw_pre = jax.nn.softmax(sc_pre.astype(jnp.float32), axis=-1).astype(x.dtype)
    out_pre = einops.einsum(aw_pre, v, "b h i j, b h j d -> b h i d")

    q_sp = einops.rearrange(q[:, :, n_pre:, :], "b h (hp wp) d -> b h hp wp d", hp=hp, wp=wp)
    k_sp = einops.rearrange(k[:, :, n_pre:, :], "b h (hp wp) d -> b h hp wp d", hp=hp, wp=wp)
    v_sp = einops.rearrange(v[:, :, n_pre:, :], "b h (hp wp) d -> b h hp wp d", hp=hp, wp=wp)
    valid_hw = jnp.ones((hp, wp), dtype=jnp.bool_)

    if pad_h > 0 or pad_w > 0:
        q_sp = jnp.pad(q_sp, ((0, 0), (0, 0), (0, pad_h), (0, pad_w), (0, 0)))
        k_sp = jnp.pad(k_sp, ((0, 0), (0, 0), (0, pad_h), (0, pad_w), (0, 0)))
        v_sp = jnp.pad(v_sp, ((0, 0), (0, 0), (0, pad_h), (0, pad_w), (0, 0)))
        valid_hw = jnp.pad(valid_hw, ((0, pad_h), (0, pad_w)), constant_values=False)

    q_t = einops.rearrange(q_sp, "b h (gh t1) (gw t2) d -> (b h) (gh gw) (t1 t2) d", t1=t, t2=t)
    k_t = einops.rearrange(k_sp, "b h (gh t1) (gw t2) d -> (b h) (gh gw) (t1 t2) d", t1=t, t2=t)
    v_t = einops.rearrange(v_sp, "b h (gh t1) (gw t2) d -> (b h) (gh gw) (t1 t2) d", t1=t, t2=t)
    valid_t = einops.rearrange(valid_hw, "(gh t1) (gw t2) -> (gh gw) (t1 t2)", t1=t, t2=t)
    tile_cnt = jnp.maximum(jnp.sum(valid_t.astype(jnp.float32), axis=-1), 1.0)
    log_cnt = jnp.log(tile_cnt).astype(jnp.float32)

    wt = valid_t.astype(x.dtype)[None, :, :, None]
    inv_cnt = (1.0 / tile_cnt).astype(x.dtype)[None, :, None]
    q_tm = einops.reduce(q_t * wt, "bh m ta d -> bh m d", "sum") * inv_cnt
    k_c = einops.reduce(k_t * wt, "bh m ta d -> bh m d", "sum") * inv_cnt
    v_c = einops.reduce(v_t * wt, "bh m ta d -> bh m d", "sum") * inv_cnt
    k_pre = einops.rearrange(k[:, :, :n_pre, :], "b h np d -> (b h) np d")
    v_pre = einops.rearrange(v[:, :, :n_pre, :], "b h np d -> (b h) np d")

    is_local_np, n_loc_max = _make_local_tile_mask_np(gh, gw, local_radius)
    is_local = jnp.asarray(is_local_np, dtype=jnp.bool_)
    k_total = min(m_tiles, n_loc_max + top_k_salient)

    scores_tile = einops.einsum(q_tm, k_c, "bh m1 d, bh m2 d -> bh m1 m2") * scale
    sel_scores = jnp.where(is_local[None, :, :], jnp.float32(1e4), scores_tile.astype(jnp.float32))
    _, top_idx = lax.top_k(sel_scores, k_total)
    neg_inf = jnp.float32(-1e4)

    def _attend_one_head(qh, kh_t, vh_t, kh_c, vh_c, kh_p, vh_p, th_idx):
        mc = qh.shape[0]
        kf = einops.rearrange(kh_t[th_idx], "mc kt ta d -> mc (kt ta) d")
        vf = einops.rearrange(vh_t[th_idx], "mc kt ta d -> mc (kt ta) d")
        vf_valid = einops.rearrange(valid_t[th_idx], "mc kt ta -> mc (kt ta)")
        f_bias = jnp.where(vf_valid, 0.0, neg_inf)

        is_sel = jnp.zeros((mc, m_tiles), dtype=jnp.bool_)
        row_ids = jnp.arange(mc)[:, None]
        is_sel = is_sel.at[row_ids, th_idx].set(True)
        c_bias = jnp.where(is_sel, neg_inf, log_cnt[None, :])

        sc_f = einops.einsum(qh, kf, "mc ta d, mc kf d -> mc ta kf").astype(jnp.float32) * scale + f_bias[:, None, :]
        sc_c = einops.einsum(qh, kh_c, "mc ta d, m d -> mc ta m").astype(jnp.float32) * scale + c_bias[:, None, :]
        sc_p = einops.einsum(qh, kh_p, "mc ta d, np d -> mc ta np").astype(jnp.float32) * scale

        aw = jax.nn.softmax(jnp.concatenate([sc_f, sc_c, sc_p], axis=-1), axis=-1).astype(x.dtype)
        kf_len = k_total * ta
        a_f = aw[:, :, :kf_len]
        a_c = aw[:, :, kf_len : kf_len + m_tiles]
        a_p = aw[:, :, kf_len + m_tiles :]

        return (
            einops.einsum(a_f, vf, "mc ta kf, mc kf d -> mc ta d")
            + einops.einsum(a_c, vh_c, "mc ta m, m d -> mc ta d")
            + einops.einsum(a_p, vh_p, "mc ta np, np d -> mc ta d")
        )

    vmapped_attend = jax.vmap(_attend_one_head, in_axes=(0, 0, 0, 0, 0, 0, 0, 0))
    if use_scan and m_tiles > tile_chunk:
        n_chunks = (m_tiles + tile_chunk - 1) // tile_chunk
        m_pad = n_chunks * tile_chunk - m_tiles
        q_scan = jnp.pad(q_t, ((0, 0), (0, m_pad), (0, 0), (0, 0))) if m_pad > 0 else q_t
        t_scan = jnp.pad(top_idx, ((0, 0), (0, m_pad), (0, 0))) if m_pad > 0 else top_idx
        q_scan = einops.rearrange(q_scan, "bh (nc mc) ta d -> nc bh mc ta d", nc=n_chunks)
        t_scan = einops.rearrange(t_scan, "bh (nc mc) kt -> nc bh mc kt", nc=n_chunks)

        def _scan_body(_carry, xs):
            qi, ti = xs
            return None, vmapped_attend(qi, k_t, v_t, k_c, v_c, k_pre, v_pre, ti)

        _, out_chunks = lax.scan(_scan_body, None, (q_scan, t_scan))
        out_t = einops.rearrange(out_chunks, "nc bh mc ta d -> bh (nc mc) ta d")[:, :m_tiles, :, :]
    else:
        out_t = vmapped_attend(q_t, k_t, v_t, k_c, v_c, k_pre, v_pre, top_idx)

    out_sp = einops.rearrange(out_t, "(b h) (gh gw) (t1 t2) d -> b h (gh t1) (gw t2) d", b=b, gh=gh, gw=gw, t1=t, t2=t)
    out_sp = einops.rearrange(out_sp[:, :, :hp, :wp, :], "b h hp wp d -> b h (hp wp) d")
    out_flat = einops.rearrange(jnp.concatenate([out_pre, out_sp], axis=2), "b h n d -> b n (h d)")
    return einops.einsum(out_flat, proj_w, "b n c, c o -> b n o") + proj_b


def dinov2_block_jax(
    x,
    bp: Dict[str, jnp.ndarray],
    hp: int,
    wp: int,
    num_heads: int = 16,
    tile_size: int = 4,
    local_radius: int = 1,
    top_k_salient: int = 12,
    tile_chunk: int = 32,
    use_scan: bool = False,
):
    xn1 = layer_norm_jax(x, bp["norm1_w"], bp["norm1_b"])
    attn_out = spatial_photon_attention_jax(
        xn1,
        bp["qkv_w"],
        bp["qkv_b"],
        bp["proj_w"],
        bp["proj_b"],
        hp=hp,
        wp=wp,
        num_heads=num_heads,
        tile_size=tile_size,
        local_radius=local_radius,
        top_k_salient=top_k_salient,
        tile_chunk=tile_chunk,
        use_scan=use_scan,
    )
    x = x + attn_out * bp["ls1"]
    xn2 = layer_norm_jax(x, bp["norm2_w"], bp["norm2_b"])
    h = jax.nn.gelu(einops.einsum(xn2, bp["fc1_w"], "b n c, c m -> b n m") + bp["fc1_b"], approximate=False)
    mlp_out = einops.einsum(h, bp["fc2_w"], "b n m, m c -> b n c") + bp["fc2_b"]
    return x + mlp_out * bp["ls2"]


def cross_image_photon_matcher_jax(fa_grid, fb_grid, pool_sz: int = 4, top_k_blk: int = 8):
    hp, wp, _ = fa_grid.shape
    gh, gw = hp // pool_sz, wp // pool_sz
    hc, wc = gh * pool_sz, gw * pool_sz
    fa = einops.rearrange(fa_grid[:hc, :wc, :], "h w c -> (h w) c")
    fb_t = einops.rearrange(fb_grid[:hc, :wc, :], "(gh t1) (gw t2) c -> (gh gw) (t1 t2) c", t1=pool_sz, t2=pool_sz)
    fb_coarse = einops.reduce(fb_t, "m ba c -> m c", "mean")
    fa = fa / (jnp.linalg.norm(fa, axis=-1, keepdims=True) + 1e-8)
    fb_t = fb_t / (jnp.linalg.norm(fb_t, axis=-1, keepdims=True) + 1e-8)
    fb_coarse = fb_coarse / (jnp.linalg.norm(fb_coarse, axis=-1, keepdims=True) + 1e-8)
    ba = pool_sz * pool_sz
    c_sim = einops.einsum(fa, fb_coarse, "q c, m c -> q m")
    _, top_blk = lax.top_k(c_sim, top_k_blk)
    cand_b = einops.rearrange(fb_t[top_blk], "q tk ba c -> q (tk ba) c")
    sc_f = einops.einsum(cand_b, fa, "q k c, q c -> q k")
    loc_best = jnp.argmax(sc_f, axis=-1)
    blk_id = jnp.take_along_axis(top_blk, (loc_best // ba)[:, None], axis=-1)[:, 0]
    return (blk_id * ba + (loc_best % ba)).astype(jnp.int32)
