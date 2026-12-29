"""Selective Hugging Face loader for 1kaiser/NERF_360 (pinecone, vasedeck) and nvs-bench/mipnerf360.

Skips redundant nested archives (e.g., pinecone/pinecone.zip) and SQLite database.db files.
Zero try/except blocks.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import zipfile

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np

from .colmap_bin import ColmapReconstruction, read_colmap_sparse


@dataclass
class SelectedSequence:
    scene_name: str
    frame_paths: List[Path]
    frame_names: List[str]
    colmap_poses_wc: np.ndarray
    colmap_intrinsics: np.ndarray
    colmap_image_hw: Tuple[int, int]
    colmap_points_xyz: np.ndarray
    colmap_points_rgb: np.ndarray
    mean_step_deg: float
    max_step_deg: float


def download_nerf360_scene(
    scene_name: str,
    cache_dir: Path,
    repo_id: str = "1kaiser/NERF_360",
    archive_filename: str = "nerf_real_360.zip",
    image_subdir: str = "images",
    sparse_subdir: str = "sparse/0",
) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    scene_dir = cache_dir / scene_name
    marker = scene_dir / ".extracted_ok"

    if marker.exists():
        return scene_dir

    if repo_id == "1kaiser/NERF_360":
        zip_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=archive_filename,
                repo_type="dataset",
                cache_dir=str(cache_dir / "hf_cache"),
            )
        )
        prefix_imgs = f"{scene_name}/{image_subdir}/"
        prefix_sparse = f"{scene_name}/{sparse_subdir}/"
        poses_entry = f"{scene_name}/poses_bounds.npy"
        extracted_count = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/") or "__MACOSX" in member:
                    continue
                if member.endswith(".zip") or member.endswith("database.db"):
                    continue
                keep_img = member.startswith(prefix_imgs) and member.lower().endswith((".jpg", ".jpeg", ".png"))
                keep_sparse = member.startswith(prefix_sparse)
                keep_poses = member == poses_entry
                if keep_img or keep_sparse or keep_poses:
                    out_file = cache_dir / member
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, out_file.open("wb") as dst:
                        dst.write(src.read())
                    extracted_count += 1
        if extracted_count == 0:
            raise FileNotFoundError(f"Scene '{scene_name}' not found inside {repo_id}/{archive_filename}.")
    else:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(cache_dir),
            allow_patterns=[
                f"{scene_name}/{image_subdir}/*",
                f"{scene_name}/{sparse_subdir}/*",
                f"{scene_name}/poses_bounds.npy",
            ],
        )

    marker.write_text(f"repo={repo_id}\nscene={scene_name}\n", encoding="utf-8")
    return scene_dir


def _relative_angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    rel = r_a.T @ r_b
    cos_v = np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_v)))


def select_ordered_sequence(
    scene_dir: Path,
    n_frames: int = 16,
    stride: int = 1,
    start_idx: int = 0,
    image_subdir: str = "images",
    sparse_subdir: str = "sparse/0",
) -> SelectedSequence:
    scene_dir = Path(scene_dir)
    img_dir = scene_dir / image_subdir
    sparse_dir = scene_dir / sparse_subdir
    recon: ColmapReconstruction = read_colmap_sparse(sparse_dir)

    name_map = {Path(im.name).name: im for im in recon.images.values()}
    disk_images = sorted(
        [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.name in name_map],
        key=lambda p: p.name,
    )
    if len(disk_images) < n_frames:
        raise ValueError(f"Only {len(disk_images)} registered images available in {img_dir}, requested {n_frames}.")

    chosen_idx = [start_idx + i * stride for i in range(n_frames)]
    if chosen_idx[-1] >= len(disk_images):
        chosen_idx = np.unique(np.round(np.linspace(0, len(disk_images) - 1, n_frames)).astype(int)).tolist()

    frame_paths = [disk_images[i] for i in chosen_idx]
    frame_names = [p.name for p in frame_paths]
    colmap_imgs = [name_map[n] for n in frame_names]
    poses_wc = np.stack([im.world_from_cam() for im in colmap_imgs], axis=0)

    cam0 = recon.cameras[colmap_imgs[0].camera_id]
    k_mat = cam0.intrinsics_matrix()
    step_angles = [
        _relative_angle_deg(poses_wc[i, :3, :3], poses_wc[i + 1, :3, :3])
        for i in range(len(poses_wc) - 1)
    ]

    return SelectedSequence(
        scene_name=scene_dir.name,
        frame_paths=frame_paths,
        frame_names=frame_names,
        colmap_poses_wc=poses_wc,
        colmap_intrinsics=k_mat,
        colmap_image_hw=(cam0.height, cam0.width),
        colmap_points_xyz=recon.points_xyz,
        colmap_points_rgb=recon.points_rgb,
        mean_step_deg=float(np.mean(step_angles)),
        max_step_deg=float(np.max(step_angles)),
    )
