"""Pure-NumPy COLMAP binary sparse reconstruction parser (zero external dependencies, zero try blocks)."""

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Dict, Tuple

import numpy as np


CAMERA_MODEL_IDS: Dict[int, Tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def intrinsics_matrix(self) -> np.ndarray:
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
            fx = fy = float(p[0])
            cx, cy = float(p[1]), float(p[2])
        elif self.model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
            fx, fy, cx, cy = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        else:
            fx = fy = float(p[0])
            cx, cy = self.width * 0.5, self.height * 0.5
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass
class ColmapImage:
    image_id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray
    point3d_ids: np.ndarray

    def world_from_cam(self) -> np.ndarray:
        r_cw = qvec2rotmat(self.qvec)
        t_cw = np.asarray(self.tvec, dtype=np.float64)
        r_wc = r_cw.T
        c_w = -(r_wc @ t_cw)
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = r_wc
        out[:3, 3] = c_w
        return out

    def camera_center_world(self) -> np.ndarray:
        r_cw = qvec2rotmat(self.qvec)
        return -(r_cw.T @ np.asarray(self.tvec, dtype=np.float64))


@dataclass
class ColmapReconstruction:
    cameras: Dict[int, ColmapCamera]
    images: Dict[int, ColmapImage]
    points_xyz: np.ndarray
    points_rgb: np.ndarray
    points_error: np.ndarray
    point_ids: np.ndarray

    def image_by_name(self, name: str) -> ColmapImage:
        target = Path(name).name
        for img in self.images.values():
            if Path(img.name).name == target:
                return img
        raise KeyError(f"Image '{name}' not found in COLMAP sparse reconstruction.")


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    q = np.asarray(qvec, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q[0], q[1], q[2], q[3]
    return np.array(
        [
            [1.0 - 2.0 * y * y - 2.0 * z * z, 2.0 * x * y - 2.0 * z * w, 2.0 * x * z + 2.0 * y * w],
            [2.0 * x * y + 2.0 * z * w, 1.0 - 2.0 * x * x - 2.0 * z * z, 2.0 * y * z - 2.0 * x * w],
            [2.0 * x * z - 2.0 * y * w, 2.0 * y * z + 2.0 * x * w, 1.0 - 2.0 * x * x - 2.0 * y * y],
        ],
        dtype=np.float64,
    )


def rotmat2qvec(rot: np.ndarray) -> np.ndarray:
    r = np.asarray(rot, dtype=np.float64)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (r[2, 1] - r[1, 2]) * s
        y = (r[0, 2] - r[2, 0]) * s
        z = (r[1, 0] - r[0, 1]) * s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    return q / np.linalg.norm(q)


def read_cameras_binary(path: Path) -> Dict[int, ColmapCamera]:
    cameras: Dict[int, ColmapCamera] = {}
    with path.open("rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = CAMERA_MODEL_IDS[model_id]
            params = np.array(struct.unpack("<" + "d" * num_params, f.read(8 * num_params)), dtype=np.float64)
            cameras[cam_id] = ColmapCamera(cam_id, model_name, int(width), int(height), params)
    return cameras


def read_images_binary(path: Path) -> Dict[int, ColmapImage]:
    images: Dict[int, ColmapImage] = {}
    with path.open("rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            props = struct.unpack("<idddddddi", f.read(64))
            image_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = int(props[8])
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00" or ch == b"":
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")
            num_pts2d = struct.unpack("<Q", f.read(8))[0]
            raw_pts = f.read(24 * num_pts2d)
            if num_pts2d > 0:
                dt = np.dtype([("x", "<f8"), ("y", "<f8"), ("pid", "<i8")])
                arr = np.frombuffer(raw_pts, dtype=dt, count=num_pts2d)
                xys = np.stack([arr["x"], arr["y"]], axis=-1).copy()
                pids = arr["pid"].copy()
            else:
                xys = np.zeros((0, 2), dtype=np.float64)
                pids = np.zeros((0,), dtype=np.int64)
            images[image_id] = ColmapImage(image_id, qvec, tvec, camera_id, name, xys, pids)
    return images


def read_points3d_binary(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        num_pts = struct.unpack("<Q", f.read(8))[0]
        xyz = np.zeros((num_pts, 3), dtype=np.float32)
        rgb = np.zeros((num_pts, 3), dtype=np.uint8)
        err = np.zeros((num_pts,), dtype=np.float32)
        pids = np.zeros((num_pts,), dtype=np.int64)
        for i in range(num_pts):
            pid, x, y, z, r, g, b, e = struct.unpack("<QdddBBBd", f.read(43))
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.seek(8 * track_len, 1)
            pids[i] = pid
            xyz[i] = (x, y, z)
            rgb[i] = (r, g, b)
            err[i] = e
    return xyz, rgb, err, pids


def read_colmap_sparse(sparse_dir: Path) -> ColmapReconstruction:
    sparse_dir = Path(sparse_dir)
    cameras = read_cameras_binary(sparse_dir / "cameras.bin")
    images = read_images_binary(sparse_dir / "images.bin")
    xyz, rgb, err, pids = read_points3d_binary(sparse_dir / "points3D.bin")
    return ColmapReconstruction(cameras, images, xyz, rgb, err, pids)
