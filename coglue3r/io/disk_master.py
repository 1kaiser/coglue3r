"""O(1)-RAM append-only binary disk master store & chunked uint64 GLB exporter.

Binary layout (little-endian):
  - master_xyz.f32 : float32 [N, 3] (12 B/pt, meters)
  - master_rgb.u8  : uint8   [N, 3] (3 B/pt)
  - master_nrm.f32 : float32 [N, 3] (12 B/pt)
  - frame_id.u16   : uint16  [N]    (2 B/pt)
Zero try/except blocks.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import trimesh

from coglue3r.depth.tiled_irls import voxelize_uint64


@dataclass
class DiskMasterAudit:
    total_points: int
    total_bytes: int
    expected_bytes: int
    bytes_exact_match: bool
    frame_count: int
    sha256_xyz: str


class DiskMasterStore:
    def __init__(self, store_dir: Path, reset: bool = True):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.xyz_path = self.store_dir / "master_xyz.f32"
        self.rgb_path = self.store_dir / "master_rgb.u8"
        self.nrm_path = self.store_dir / "master_nrm.f32"
        self.fid_path = self.store_dir / "frame_id.u16"
        self.frame_offsets: List[Tuple[int, int, int]] = []
        self.total_points = 0
        if reset:
            for p in (self.xyz_path, self.rgb_path, self.nrm_path, self.fid_path):
                if p.exists():
                    p.unlink()
                p.touch()

    def append_frame(self, frame_idx: int, xyz: np.ndarray, rgb: np.ndarray, nrm: np.ndarray) -> int:
        n = int(xyz.shape[0])
        if n == 0:
            return 0
        xyz_b = np.ascontiguousarray(xyz, dtype="<f4")
        rgb_b = np.ascontiguousarray(rgb, dtype="u1")
        nrm_b = np.ascontiguousarray(nrm, dtype="<f4")
        fid_b = np.full((n,), frame_idx, dtype="<u2")
        with self.xyz_path.open("ab") as fx, self.rgb_path.open("ab") as fr, self.nrm_path.open("ab") as fn, self.fid_path.open("ab") as fi:
            fx.write(xyz_b.tobytes())
            fr.write(rgb_b.tobytes())
            fn.write(nrm_b.tobytes())
            fi.write(fid_b.tobytes())
        start = self.total_points
        self.total_points += n
        self.frame_offsets.append((frame_idx, start, n))
        return n

    def read_window_frames(self, last_k: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.frame_offsets:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0, 3), dtype=np.float32),
            )
        chosen = self.frame_offsets[-last_k:]
        xs, rs, ns = [], [], []
        with self.xyz_path.open("rb") as fx, self.rgb_path.open("rb") as fr, self.nrm_path.open("rb") as fn:
            for _, start, cnt in chosen:
                fx.seek(start * 12)
                fr.seek(start * 3)
                fn.seek(start * 12)
                xs.append(np.frombuffer(fx.read(cnt * 12), dtype="<f4").reshape(cnt, 3).copy())
                rs.append(np.frombuffer(fr.read(cnt * 3), dtype="u1").reshape(cnt, 3).copy())
                ns.append(np.frombuffer(fn.read(cnt * 12), dtype="<f4").reshape(cnt, 3).copy())
        return np.concatenate(xs, axis=0), np.concatenate(rs, axis=0), np.concatenate(ns, axis=0)

    def read_all_voxelized(self, voxel_m: float = 0.006, chunk_pts: int = 400000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.total_points == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0, 3), dtype=np.float32),
            )
        xs, rs, ns = [], [], []
        with self.xyz_path.open("rb") as fx, self.rgb_path.open("rb") as fr, self.nrm_path.open("rb") as fn:
            rem = self.total_points
            while rem > 0:
                take = min(rem, chunk_pts)
                xc = np.frombuffer(fx.read(take * 12), dtype="<f4").reshape(take, 3).copy()
                rc = np.frombuffer(fr.read(take * 3), dtype="u1").reshape(take, 3).copy()
                nc = np.frombuffer(fn.read(take * 12), dtype="<f4").reshape(take, 3).copy()
                vx, vr, vn = voxelize_uint64(xc, rc, nc, voxel_m)
                xs.append(vx)
                rs.append(vr)
                ns.append(vn)
                rem -= take
        return voxelize_uint64(
            np.concatenate(xs, axis=0),
            np.concatenate(rs, axis=0),
            np.concatenate(ns, axis=0),
            voxel_m,
        )

    def total_bytes(self) -> int:
        return sum(p.stat().st_size for p in (self.xyz_path, self.rgb_path, self.nrm_path, self.fid_path))

    def audit(self) -> DiskMasterAudit:
        expected = self.total_points * (12 + 3 + 12 + 2)
        actual = self.total_bytes()
        h = hashlib.sha256()
        with self.xyz_path.open("rb") as f:
            while True:
                buf = f.read(1024 * 1024)
                if not buf:
                    break
                h.update(buf)
        return DiskMasterAudit(
            total_points=self.total_points,
            total_bytes=actual,
            expected_bytes=expected,
            bytes_exact_match=(actual == expected),
            frame_count=len(self.frame_offsets),
            sha256_xyz=h.hexdigest(),
        )


def export_glb_point_cloud(
    out_path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    metadata: Dict[str, object] = None,
) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    alpha = np.full((rgb.shape[0], 1), 255, dtype=np.uint8)
    rgba = np.concatenate([rgb.astype(np.uint8), alpha], axis=-1)
    pc = trimesh.points.PointCloud(vertices=xyz.astype(np.float32), colors=rgba)
    scene = trimesh.Scene([pc])
    if metadata is not None:
        scene.metadata.update(metadata)
    blob = scene.export(file_type="glb")
    out_path.write_bytes(blob)
    return int(out_path.stat().st_size)


def export_ply_point_cloud(
    out_path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    nrm: np.ndarray = None,
    comment: str = "CoGlue3R metric point cloud (1 unit = 1 meter)",
) -> int:
    """Write a standards-compliant binary little-endian PLY point cloud in meters."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.ascontiguousarray(xyz, dtype="<f4")
    cols = np.ascontiguousarray(rgb, dtype="u1")
    n_pts = int(pts.shape[0])
    has_nrm = nrm is not None and nrm.shape == (n_pts, 3)

    lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"comment {comment}",
        f"element vertex {n_pts}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_nrm:
        lines.extend(["property float nx", "property float ny", "property float nz"])
    lines.extend([
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "end_header",
    ])
    header_bytes = ("\n".join(lines) + "\n").encode("ascii")

    if has_nrm:
        nrms = np.ascontiguousarray(nrm, dtype="<f4")
        dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ])
        rec = np.empty((n_pts,), dtype=dtype)
        rec["nx"], rec["ny"], rec["nz"] = nrms[:, 0], nrms[:, 1], nrms[:, 2]
    else:
        dtype = np.dtype([
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ])
        rec = np.empty((n_pts,), dtype=dtype)
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]

    with out_path.open("wb") as f:
        f.write(header_bytes)
        f.write(rec.tobytes())
    return int(out_path.stat().st_size)
