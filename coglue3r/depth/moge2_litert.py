"""Pure LiteRT (.tflite) inference engine for compact MoGe-2 ViT-S/14 (40.70 MB INT8).

Uses the pure TFLITE_BUILTINS FlatBuffer powering https://1kaiser.github.io/moge2_solv3r/
(hosted on Hugging Face `1kaiser/solv3r-moge-depthpro2-webgpu`), zero PyTorch, zero try: blocks.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import urllib.request

import cv2
import numpy as np

from .moge2_jax import MoGe2Output, recover_focal_shift_np

MOGE2_VITS_LITERT_FILENAME = "moge2_vits_480x640_int8.tflite"
MOGE2_VITS_LITERT_URL = (
    "https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu/resolve/main/"
    "litert/moge2_480x640/moge2_vits_480x640_int8.tflite"
)


def download_moge2_vits_litert(dst_path: Path, url: str = MOGE2_VITS_LITERT_URL) -> Path:
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.stat().st_size < 1_000_000:
        urllib.request.urlretrieve(url, str(dst))
    return dst


def disambiguate_moge2_outputs_np(raw_outputs: List[np.ndarray]) -> Dict[str, np.ndarray]:
    """Map MoGe-2 LiteRT output arrays to {metric_scale, mask_prob, normal, points}.

    Handles both 4-output ViT-S graphs and 5-output ViT-L graphs independently of
    exported tensor name ordering by separating the two (1, H, W, 3) tensors via
    median distance of their vector norm from 1.0 (normals are unit-length).
    """
    metric_scale = None
    mask_prob = None
    three_ch: List[np.ndarray] = []
    for arr in raw_outputs:
        a = np.asarray(arr, dtype=np.float32)
        if a.shape == (1,) or a.size == 1:
            metric_scale = a.reshape(1)
        elif a.ndim == 3:
            mask_prob = a[0]
        elif a.ndim == 4 and a.shape[-1] == 3:
            three_ch.append(a[0])

    if metric_scale is None or mask_prob is None or len(three_ch) != 2:
        shapes = [tuple(np.asarray(x).shape) for x in raw_outputs]
        raise ValueError(f"Could not disambiguate MoGe-2 LiteRT outputs from shapes: {shapes}")

    dev0 = float(np.median(np.abs(np.linalg.norm(three_ch[0], axis=-1) - 1.0)))
    dev1 = float(np.median(np.abs(np.linalg.norm(three_ch[1], axis=-1) - 1.0)))
    if dev0 <= dev1:
        normal, points = three_ch[0], three_ch[1]
    else:
        normal, points = three_ch[1], three_ch[0]

    return {
        "metric_scale": metric_scale,
        "mask_prob": mask_prob,
        "normal": normal,
        "points": points,
    }


class MoGe2LiteRT:
    """Pure `ai_edge_litert` metric depth & normal predictor for `moge2_vits_480x640_int8.tflite`."""

    def __init__(self, tflite_path: Path, num_threads: int = 4) -> None:
        from ai_edge_litert.interpreter import Interpreter

        self.tflite_path = Path(tflite_path)
        self.interpreter = Interpreter(model_path=str(self.tflite_path), num_threads=int(num_threads))
        self.interpreter.allocate_tensors()
        self.in_details = self.interpreter.get_input_details()
        self.out_details = self.interpreter.get_output_details()
        in_shape = self.in_details[0]["shape"]
        self.in_h = int(in_shape[1])
        self.in_w = int(in_shape[2])
        self.device = f"litert-cpu({num_threads}T)"

    def forward_raw(self, image_rgb_u8: np.ndarray) -> Dict[str, np.ndarray]:
        im_rs = cv2.resize(image_rgb_u8, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
        x = (im_rs.astype(np.float32) / 255.0)[None, :, :, :]
        self.interpreter.set_tensor(self.in_details[0]["index"], x)
        self.interpreter.invoke()
        raw_list = [np.asarray(self.interpreter.get_tensor(d["index"])) for d in self.out_details]
        return disambiguate_moge2_outputs_np(raw_list)

    def infer_metric(
        self,
        image_rgb_u8: np.ndarray,
        fov_x_deg: Optional[float] = None,
        out_hw: Optional[Tuple[int, int]] = None,
    ) -> MoGe2Output:
        raw = self.forward_raw(image_rgb_u8)
        pts = raw["points"].copy()
        nrm = raw["normal"].copy()
        m_prob = raw["mask_prob"].copy()
        m_scale = float(raw["metric_scale"][0])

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

        # Match MoGe2JAX output normalization & exact pinhole camera-space projection in meters
        nrm_len = np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-12)
        nrm = (nrm / nrm_len).astype(np.float32)

        if out_hw is not None and (out_hw[0] != h or out_hw[1] != w):
            oh, ow = int(out_hw[0]), int(out_hw[1])
            depth_metric = cv2.resize(depth_metric, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            nrm = cv2.resize(nrm, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-8)
            m_prob = cv2.resize(m_prob, (ow, oh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            mask_bin = (m_prob > 0.5) & (depth_metric > 0.0) & np.isfinite(depth_metric)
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
            encoder_feature=np.zeros((1, 1, 1), dtype=np.float32),
        )
