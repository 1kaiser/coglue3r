# 🧊 CoGlue3R

**CoGlue3R: Covariance-Guided Matching and Decoupled Tiled Monocular Metric Depth for Bounded-Memory 3D Reconstruction**

[![Pure JAX + einops](https://img.shields.io/badge/JAX_%2B_einops-0_PyTorch-0f766e?style=flat-square)](#details)
[![LiteRT](https://img.shields.io/badge/LiteRT-0_Custom_Ops-2563eb?style=flat-square)](#releases)
[![Android APK](https://img.shields.io/badge/Android-v1.0.0_APK-16a34a?style=flat-square)](#releases)
[![Web Worker](https://img.shields.io/badge/Web_App-66.5_MB_LiteRT.js-7c3aed?style=flat-square)](#details)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-64748b?style=flat-square)](LICENSE)

Pure **`JAX + einops`** + pure **`TFLITE_BUILTINS` `LiteRT` (`.tflite`)** monocular-to-3D reconstruction pipeline with **zero PyTorch at runtime**, **zero standalone scripts**, and **zero `try:` blocks** — running identically across **Google Colab** (on Hugging Face [`1kaiser/NERF_360`](https://huggingface.co/datasets/1kaiser/NERF_360)), **native Android mobile devices** (`apps/android/`), and a **self-contained single-HTML Web Worker app** ([`apps/web/coglue3r_web.html`](apps/web/coglue3r_web.html)).

**Jump to:** [🎞️ Walkthrough GIF](#walkthrough) · [🖼️ Visual Gallery](#gallery) · [📱 Mobile App & Releases](#releases) · [🗺️ Timeline & Roadmap](#roadmap) · [📄 Article Draft](#paper) · [🧩 Details, Web App & Benchmarks](#details) · [📚 Citations](#citations)

<p align="center">
  <img src="assets/figures/overview.png" width="96%" alt="CoGlue3R decoupled metric 3D reconstruction overview with RaCo + ALIKED-N16 + LightGlue+ LiteRT FP16"/>
</p>

---

<a id="walkthrough"></a>
## 🎞️ High-Resolution Step-by-Step Walkthrough (`pinecone` ICP Appending → Metric `.ply` / `.glb`)

<p align="center">
  <img src="assets/gifs/pinecone_steps_explainer.gif" width="94%" alt="High-resolution CoGlue3R step-by-step walkthrough: metric depth relief wipe, sequential ICP appending to O(1)-RAM disk master, and metric GLB export"/>
</p>

<p align="center">
  <img src="assets/figures/pinecone_steps_keyframes.png" width="94%" alt="CoGlue3R step-by-step keyframe summary strip: global/tiled depth, RaCo+LightGlue+ correspondences, ICP registration, and metric GLB export"/>
</p>

Every stage shown above uses real outputs from `1kaiser/NERF_360` (`pinecone`, 16 DSLR frames, `1 unit = 1 meter`), zero synthetic geometry: (1) dual-resolution metric depth & `3×3` IRLS relief fusion (`5.12×` `LapVar`), (2) `RaCo + ALIKED-N16 + LightGlue+` LiteRT FP16 covariance-weighted matching (`86.7%`–`89.0%` mean RANSAC inliers), (3) `jax.vmap` `Sim(3)` + `5°`-guarded Tukey point-to-plane ICP appended sequentially to an `O(1)`-RAM binary disk master, and (4) metric `.ply` / `.glb` export audited against COLMAP `sparse/0`.

---

<a id="gallery"></a>
## 🖼️ Visual Results, Asset Figures & Explainer GIFs

<p align="center">
  <img src="assets/figures/progressive.png" width="94%" alt="CF-3DGS style 3-tier progressive 16-frame appending diagram on pinecone"/>
</p>

<p align="center">
  <img src="assets/figures/colmap_audit.png" width="94%" alt="CoGlue3R quantitative COLMAP sparse/0 audit and pure TFLITE_BUILTINS LiteRT parity"/>
</p>

### 🎞️ Explainer GIF Gallery

| `RaCo` + `LightGlue+` + `Sim(3)` ICP Explainer | Tiled 4K `RoMa` vs `RaCo` |
| :---: | :---: |
| ![RaCo ICP Explainer](assets/gifs/explainer_raco_icp.gif) | ![Tiled 4K](assets/gifs/explainer_tiled4k_roma_vs_raco.gif) |
| **Cross-Scene Generalization** | **Spatial `PHOTON` Ablation** |
| ![Cross-video](assets/gifs/explainer_cross_video.gif) | ![PHOTON](assets/gifs/explainer_photon_ablation.gif) |

<details>
<summary><strong>🌐 WebGPU 4-View Metric 3D Renders (<code>pinecone</code> &amp; <code>vasedeck</code>, Click to expand)</strong></summary>

| Scene | `CoGlue3R` Decoupled | Macro Detail | No-Tiled Baseline | COLMAP `sparse/0` |
| :---: | :---: | :---: | :---: | :---: |
| **`pinecone`** | ![pinecone decoupled](assets/figures/webgpu_pinecone_coglue3r_decoupled.png) | ![pinecone macro](assets/figures/webgpu_pinecone_macro.png) | ![pinecone notiled](assets/figures/webgpu_pinecone_notiled.png) | ![pinecone colmap](assets/figures/webgpu_pinecone_colmap_sparse.png) |
| **`vasedeck`** | ![vasedeck decoupled](assets/figures/webgpu_vasedeck_coglue3r_decoupled.png) | ![vasedeck macro](assets/figures/webgpu_vasedeck_macro.png) | ![vasedeck notiled](assets/figures/webgpu_vasedeck_notiled.png) | ![vasedeck colmap](assets/figures/webgpu_vasedeck_colmap_sparse.png) |

</details>

---

<a id="releases"></a>
## 📱 Android Mobile App & GitHub Releases `v1.0.0` (APK + LiteRT Models)

The native **Android mobile app** ([`apps/android/`](apps/android/)) captures frames via **CameraX** (or imports photos from the gallery), runs **on-device `LiteRT` 1.4.2** inference in a sequential RAM-safe pipeline (**Phase 1:** `MoGe-2` metric depth → close; **Phase 2:** `RaCo + ALIKED-N16 + LightGlue+` + `Sim(3)` RANSAC + `5°`-guarded polish → close; **Phase 3:** append-only binary `DiskMasterStore`), previews the result in an interactive **3D orbit viewer**, and exports/shares **metric `.ply` and `.glb` point clouds** (`1 unit = 1 meter`).

The exact same `.tflite` LiteRT graphs are distributed alongside the APK and **10 full-resolution dense `.glb` point clouds** (`114 MiB` total, Option B lightweight repository) in **GitHub Releases `v1.0.0`** and downloaded automatically by both the **Android app** and the **Colab notebook** ([`notebooks/coglue3r_nerf360_jax_einops_colab.ipynb`](notebooks/coglue3r_nerf360_jax_einops_colab.ipynb)) when evaluating Hugging Face [`1kaiser/NERF_360`](https://huggingface.co/datasets/1kaiser/NERF_360):

| Release Asset (`v1.0.0`) | Role | Format / Size | Custom Ops | Used By |
| :--- | :--- | :---: | :---: | :--- |
| **`coglue3r-android-v1.0.0.apk`** | On-device capture → metric `.ply` & `.glb` app | Android APK (`48.5 MiB`) | — | Android (`minSdk 26`, `arm64-v8a`+) |
| **`moge2_vits_480x640_int8.tflite`** | Compact metric depth + normals + scale (default; from [`1kaiser.github.io/moge2_solv3r`](https://1kaiser.github.io/moge2_solv3r/)) | LiteRT INT8 (`40.70 MB`) | **0** | Android, Web & Colab |
| `coglue3r_raco_480x640_fp16.tflite` | Keypoint detector, ranker & `2×2` Cholesky cov. | LiteRT FP16 (`1.05 MB`) | **0** | Android, Web & Colab |
| `coglue3r_aliked_n16_480x640_n1024_fp16.tflite` | Deformable local descriptors (`N=1024`) | LiteRT FP16 (`1.87 MB`) | **0** | Android, Web & Colab |
| `coglue3r_raco_lightglue_n1024_fp16.tflite` | Static 9-layer matcher (`99.87%` PT agreement) | LiteRT FP16 (`22.92 MB`) | **0** | Android, Web & Colab |
| `coglue3r_moge2_vitl_420x560_int8.tflite` | Optional high-accuracy ViT-L depth (`INT8`) | LiteRT INT8 (`393 MiB`) | **0** | Android (opt.) & Colab (opt.) |
| `coglue3r_moge2_vitl_420x560_fp16.tflite` | Optional high-accuracy ViT-L depth (`FP16`) | LiteRT FP16 (`666 MiB`) | **0** | Android (opt.) & Colab (opt.) |
| `pinecone_*.glb` & `vasedeck_*.glb` (10 files) | Full-resolution dense metric point clouds (`1 unit = 1 m`) | glTF 2.0 GLB (`1.4–22.1 MiB` ea.) | — | Showcase / COLMAP audit |

*(Full SHA-256 digests and upstream license notices — including `MoGe-2` `CC BY-NC-SA 4.0` — are recorded in [`CHECKPOINTS_NOTICE.md`](CHECKPOINTS_NOTICE.md). Binaries are staged locally under `release_artifacts/` and git-ignored for GitHub Release upload.)*

---

<a id="roadmap"></a>
## 🗺️ Timeline & Roadmap

| Milestone | Status | Key Deliverables |
| :--- | :---: | :--- |
| **`v1.0.0` — Metric Point Cloud Stack** | **✅ Completed** | Pure `JAX + einops` package (`0` PyTorch, `0` `try:`), 5 pure `TFLITE_BUILTINS` LiteRT models (`MoGe-2`, `RaCo`, `ALIKED-N16`, `LightGlue+`), `1kaiser/NERF_360` Colab notebook, native Android APK (`capture → metric .ply/.glb point clouds`), and arXiv manuscript draft in [`paper/`](paper/). |
| **`v1.1` — Real-Time On-Device Computation** | **⚡ Near-Term** | **Real-time mobile computation** via LiteRT GPU (Vulkan/OpenCL) & NPU (QNN/NNAPI) delegates, `MoGe-2` INT8 scale-head calibration, sharded browser-ready depth graphs (`<= 250 MB`/shard for Emscripten WASM32), 2-stage early-exit `LightGlue+`, and asynchronous streaming keyframe registration on live CameraX feeds. |
| **`v1.2` — Textured Mesh Output (`.ply` / `.glb`)** | **🔮 Planned** | **Textured 3D mesh output in `.ply` and `.glb`** in physical meters (incremental hashed TSDF / screened Poisson surface reconstruction + multi-view UV texture atlas baking), lightweight pose-graph loop closure, and native Filament PBR textured mesh preview on Android. |

---

<a id="paper"></a>
## 📄 Article Draft (`paper/`)

The full 4-page two-column LaTeX manuscript draft is included directly inside this repository:

- **Compiled PDF:** [`paper/main.pdf`](paper/main.pdf) (`4 pages`, zero warnings, zero overflows)
- **LaTeX Source:** [`paper/main.tex`](paper/main.tex)
- **Vector & Audit Figures:** [`paper/figures/fig1_overview.pdf`](paper/figures/fig1_overview.pdf), [`paper/figures/fig2_progressive.pdf`](paper/figures/fig2_progressive.pdf), [`paper/figures/fig3_colmap_audit.png`](paper/figures/fig3_colmap_audit.png)
- **Author:** Kaiser Roy, Department of Civil and Infrastructure Engineering, Indian Institute of Technology Jodhpur (`ORCID: 0000-0001-7582-3894`).

---

<a id="details"></a>
## 🧩 Folded Technical Details, Benchmarks & Guides

<details>
<summary><strong>🖼️ 1. Progressive 16-Frame Appending Diagram &amp; Ablation GIF Gallery (Click to expand)</strong></summary>

<p align="center">
  <img src="assets/figures/progressive.png" width="95%" alt="CF-3DGS style 3-tier progressive 16-frame appending diagram on pinecone"/>
</p>

| Cross-Scene Generalization | Tiled 4K `RoMa` vs `RaCo` | Spatial `PHOTON` Ablation |
| :---: | :---: | :---: |
| ![Cross-video](assets/gifs/explainer_cross_video.gif) | ![Tiled 4K](assets/gifs/explainer_tiled4k_roma_vs_raco.gif) | ![PHOTON](assets/gifs/explainer_photon_ablation.gif) |

### Compact Showcase Metric Point Clouds (`assets/glb/`, Option B)
- [`pinecone_coglue3r_preview_metric.glb`](assets/glb/pinecone_coglue3r_preview_metric.glb) (`149,682` pts, `1.69 cm` voxel, `2.28 MiB`)
- [`vasedeck_coglue3r_preview_metric.glb`](assets/glb/vasedeck_coglue3r_preview_metric.glb) (`146,971` pts, `1.50 cm` voxel, `2.24 MiB`)

*(The 10 full-resolution dense `.glb` models — `notiled`, `tiled3x3`, `decoupled`, `macro`, and `colmap_sparse` for both scenes — are staged in `release_artifacts/glb/` for GitHub Releases `v1.0.0`; see [`CHECKPOINTS_NOTICE.md`](CHECKPOINTS_NOTICE.md).)*

</details>

<details>
<summary><strong>📊 2. Full COLMAP <code>sparse/0</code> Benchmark &amp; 5-Model LiteRT Parity Tables (Click to expand)</strong></summary>

![CoGlue3R COLMAP Audit & Pure LiteRT Parity](assets/figures/colmap_audit.png)

### `1kaiser/NERF_360` vs. Official COLMAP `sparse/0` (16 Full-Res DSLR Views per Scene)

| Scene | Mode / Matcher | Anch. | RRE (°) ↓ | RRA@15° ↑ | ATE (m) ↓ | Rec@5/10/20cm ↑ | Med (cm) ↓ | GLB Pts | Mean Inliers (Ratio) | Seam (mm) | LapVar× |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pinecone` | `notiled` (`DINOv2+NCC`) | 16/16 | 11.89 | 59.2% | **0.096** | 6.9 / 13.1 / 30.2% | 33.7 | 891,889 | — | — | `1.00×` |
| `pinecone` | `tiled3x3` (`DINOv2+NCC`) | 16/16 | **11.57** | **60.0%** | 0.097 | **12.7 / 22.4 / 39.5%** | **27.0** | 1,418,457 | — | 10.09 | `4.82×` |
| `pinecone` | `decoupled` (`DINOv2+NCC`) | 16/16 | 11.89 | 59.2% | **0.096** | 9.6 / 16.9 / 33.4% | 30.8 | 1,449,388 | — | 10.09 | `4.82×` |
| `pinecone` | **`decoupled` (`RaCo+ALIKED+LG+` LiteRT)** | **16/16** | 11.96 | 58.3% | 0.108 | 10.3 / 17.6 / 32.7% | 32.6 | **1,701,429** | **659.9 (86.7%)** | 12.00 | **`5.12×`** |
| `vasedeck` | `notiled` (`DINOv2+NCC`) | 16/16 | 14.33 | **51.7%** | 0.036 | 18.4 / 26.9 / 45.0% | 22.6 | 458,555 | — | — | `1.00×` |
| `vasedeck` | `tiled3x3` (`DINOv2+NCC`) | 16/16 | 15.52 | 46.7% | 0.041 | 8.6 / 20.1 / 40.9% | 24.8 | 1,032,415 | — | 9.16 | `5.96×` |
| `vasedeck` | `decoupled` (`DINOv2+NCC`) | 16/16 | 14.33 | **51.7%** | 0.036 | 16.4 / 25.7 / 43.1% | 23.4 | **1,086,457** | — | 9.16 | `5.96×` |
| `vasedeck` | **`decoupled` (`RaCo+ALIKED+LG+` LiteRT)** | **16/16** | **13.93** | **51.7%** | **0.035** | **18.5 / 28.0 / 47.5%** | **21.0** | 1,081,574 | **506.1 (89.0%)** | 9.81 | **`6.01×`** |

### Compact Edge Stack (`moge2_vits_480x640_int8.tflite` `40.70 MB` + `RaCo+ALIKED+LG+` `25.84 MB`, 8 Views/Scene, Colab Executed)

| Scene | Mode | Anch. | RRE (°) ↓ | RRA@15° ↑ | ATE (m) ↓ | Rec@5/10/20cm ↑ | Med (cm) ↓ | GLB Pts | Mean Inliers (Ratio) | Seam (mm) | LapVar× |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pinecone` | `notiled` / `decoupled` | **8/8** | 8.70 | 96.4% | 0.213 | 0.0 / 0.0 / 0.0% | 327.0 | **2,526,810** | **547.4 (74.4%)** | 26.93 | **`6.69×`** |
| `pinecone` | `tiled3x3` | **8/8** | **6.08** | **100.0%** | **0.194** | **4.8 / 7.3 / 12.0%** | **116.7** | 2,571,098 | 384.3 (52.1%) | 26.93 | **`6.69×`** |
| `vasedeck` | `notiled` / `decoupled` | **8/8** | **3.01** | **100.0%** | **0.038** | 0.0 / 0.0 / 0.7% | 59.5 | **1,119,103** | **514.3 (86.4%)** | 23.22 | **`10.10×`** |
| `vasedeck` | `tiled3x3` | **8/8** | 8.09 | 85.7% | 0.041 | **4.2 / 7.7 / 16.6%** | **41.5** | 1,041,170 | 399.1 (66.6%) | 23.22 | **`10.10×`** |

*(Full JSON saved at [`benchmarks/moge2_vits_raco_litert_nerf360.json`](benchmarks/moge2_vits_raco_litert_nerf360.json). The compact `40.70 MB` ViT-S graph achieves `100%` RRA@15° pose lock on both scenes and runs end-to-end inside browsers & mobile phones; optional ViT-L graphs retain tighter metric scale consistency for archival dense reconstructions.)*

### Pure `TFLITE_BUILTINS` LiteRT Parity vs. PyTorch FP32 (`pinecone` Pair)

| Artifact | Size | Ops (Custom) | Key Cosine Similarity | Extra Metric |
| :--- | :---: | :---: | :---: | :---: |
| `moge2_vitl_normal_jax_fp16.safetensors` | 677 MiB | — | `1.000000` (pts & nrm) | `0.026%` scale err |
| `coglue3r_moge2_vitl_420x560_fp16.tflite` | 666 MiB | — (**0**) | `1.000000` | `0.045%` scale err |
| `coglue3r_moge2_vitl_420x560_int8.tflite` | 393 MiB | — (**0**) | `0.999989` | `3.66%` scale err |
| `coglue3r_raco_480x640_fp16.tflite` | 1.051 MB | 364 (**0**) | `0.9999993` (`chol: 0.99999994`) | 3.51 s (3T CPU) |
| `coglue3r_aliked_n16_480x640_n1024_fp16.tflite` | 1.866 MB | 3,510 (**0**) | `0.9999655` | 0.51 s (3T CPU) |
| `coglue3r_raco_lightglue_n1024_fp16.tflite` | 22.922 MB | 1,543 (**0**) | `0.9999967` | **`99.87%` (`763/764` fixed, `764` e2e)** |

</details>

<details>
<summary><strong>🤖 3. Android App Architecture, Build Commands &amp; On-Device Model Staging (Click to expand)</strong></summary>

### Package Layout (`apps/android/app/src/main/java/com/coglue3r/mobile/`)
- `models/ModelRepository.kt` — Manages the LiteRT `.tflite` models across `noBackupFilesDir/models/`, `filesDir/models/`, `getExternalFilesDir("models")`, and `Download/coglue3r_models/`; supports one-tap download from GitHub Releases `v1.0.0` or SAF file import.
- `inference/MoGe2LiteRT.kt` — LiteRT `1.4.2` runner for `MoGe-2 ViT-L/14` (`INT8`/`FP16`, optional `GpuDelegate` with CPU XNNPACK fallback) + `3×3` overlapping tiled 2-pass IRLS affine alignment.
- `inference/RaCoLightGlueLiteRT.kt` — Pure LiteRT FP16 runner for `RaCo` (`3×3` NMS, subpixel softmax `T=0.5`, SPD `2×2` covariance `Σ = L L^T`), `ALIKED-N16`, and 9-layer `LightGlue+` mutual matching with inverse-covariance weights `w_i = m_i / (tr(Σ_a) + tr(Σ_b) + 1)`.
- `geometry/Sim3IcpPipeline.kt` — Pure-Kotlin weighted Umeyama `Sim(3)` (exact `3×3` Jacobi SVD), deterministic RANSAC, and `5°`-rotation-guarded polish.
- `io/DiskMasterAndExporters.kt` — `O(1)`-RAM append-only binary `DiskMasterStore` (`master_xyz.f32`, `master_rgb.u8`, `master_nrm.f32`, `frame_id.u16`) with SHA-256 audit, binary little-endian `.ply` exporter, and glTF 2.0 `.glb` (`POINTS`, linear-sRGB `COLOR_0`, `KHR_materials_unlit`, `units: "meters"`) exporter.
- `pipeline/CoGlue3RMobileEngine.kt` — Sequential RAM-safe orchestrator closing each model between phases so 4 GB phones never hold `MoGe-2` and `RaCo+LightGlue+` simultaneously.
- `ui/PointCloudPreviewCanvas.kt` & `MainActivity.kt` — Material 3 Jetpack Compose UI with CameraX live shutter, gallery picker, interactive drag/pinch 3D orbit canvas, and `FileProvider` share intents for `.ply` and `.glb`.

### Build, Test & Offline `adb push`
```bash
cd apps/android
./gradlew testDebugUnitTest assembleDebug --no-daemon --max-workers=3

# Optional offline sideload of LiteRT models directly to the device:
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb shell mkdir -p /sdcard/Download/coglue3r_models
adb push ../../release_artifacts/coglue3r_moge2_vitl_420x560_int8.tflite \
         ../../release_artifacts/coglue3r_raco_480x640_fp16.tflite \
         ../../release_artifacts/coglue3r_aliked_n16_480x640_n1024_fp16.tflite \
         ../../release_artifacts/coglue3r_raco_lightglue_n1024_fp16.tflite \
         /sdcard/Download/coglue3r_models/
```

</details>

<details>
<summary><strong>🌐 4. Single-HTML Web App (<code>apps/web/coglue3r_web.html</code>, Web Worker + LiteRT.js) (Click to expand)</strong></summary>

A self-contained `72 KB` single-HTML browser app runs **`@litertjs/core@2.6.0`** (WebGPU with WASM fallback) and pure-JS geometry kernels inside a **classic inline Blob Web Worker** (zero build step, zero bundler, automatic main-thread fallback).

```bash
# Serve locally with COOP/COEP headers, local LiteRT models, and sample GLB point clouds:
node apps/web/server.js --port 8787
# Optional custom directories:
# node apps/web/server.js --host 127.0.0.1 --port 8787 --models-dir release_artifacts --assets-dir assets/glb
```

- **Local COOP/COEP Server ([`apps/web/server.js`](apps/web/server.js)):** Zero-dependency Node.js HTTP server setting `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: credentialless`, and `Cross-Origin-Resource-Policy: cross-origin`, exposing `/`, `/api/manifest`, `/models/*`, and `/assets/glb/*`.
- **On-Client 4-Model End-to-End Inference (`66.54 MB` total, all `< 250 MB` WASM32 ceiling):** Runs **`MoGe-2 ViT-S INT8`** (`40.70 MB`, [`1kaiser.github.io/moge2_solv3r`](https://1kaiser.github.io/moge2_solv3r/)) + **`RaCo + ALIKED-N16 + LightGlue+` FP16** (`25.84 MB`) directly in-browser with Cache API caching (`coglue3r-litert-v1`), webcam capture, multi-photo upload, optional `.png`/`.npy` depth upload, RANSAC Umeyama `Sim(3)` + `5°`-guarded polish, voxelization, interactive 3D orbit canvas (RGB/Depth + 1 m axes), 2D match overlay, `.glb` inspector, and metric **`.ply` / `.glb` export**.
- **Browser WASM32 Guardrail (`<= 250 MB`):** Explicitly rejects oversized monolithic desktop graphs (e.g., `393 MiB` `moge2_vitl_int8.tflite`) while accepting the compact `40.70 MB` `moge2_vits_480x640_int8.tflite` and `25.84 MB` matching stack smoothly.

</details>

<details>
<summary><strong>🧪 5. Executed Colab Notebook (<code>1kaiser/NERF_360</code> + Tests as Section 2) &amp; Repository Structure (Click to expand)</strong></summary>

```bash
pip install -e .
```

There are **zero standalone Python scripts** (`scripts/` and `tests/` have been consolidated away). Open the final executed notebook [`notebooks/coglue3r_nerf360_jax_einops_colab.ipynb`](notebooks/coglue3r_nerf360_jax_einops_colab.ipynb) (`140.4 KB`, `7/7` code cells executed on Colab, `0` errors) — **Section 2** runs all **11 core unit & static hygiene tests** (`11/11 PASSED`, zero `try:` blocks & zero `torch` imports across `coglue3r/` and `notebooks/`), and **Sections 3–6** run the compact **`40.70 MB` `moge2_vits_480x640_int8.tflite`** + **`25.84 MB` `RaCo+ALIKED-N16+LightGlue+` FP16** stack on `1kaiser/NERF_360` against COLMAP `sparse/0` and export metric **`.ply`** and **`.glb`** clouds.

```text
coglue3r/
├── LICENSE                         # Apache-2.0 for code (weights governed by CHECKPOINTS_NOTICE.md)
├── CHECKPOINTS_NOTICE.md           # v1.0.0 SHA-256 manifest & upstream licenses (MoGe-2 CC BY-NC-SA)
├── CITATION.cff                    # GitHub citation metadata
├── README.md
├── pyproject.toml                  # version = "1.0.0"
├── .gitignore
│
├── coglue3r/                       # 1. Core library — pure JAX + einops (0 torch, 0 try:)
│   ├── datasets/                   #    Selective HF 1kaiser/NERF_360 & COLMAP binary parsers
│   ├── depth/                      #    MoGe-2 ViT-L/14 JAX engine + 3x3 IRLS cosine tiling
│   ├── matching/                   #    LiteRT RaCo+ALIKED-N16+LightGlue+ & DINOv2+NCC ablation
│   ├── photon/                     #    Spatial PHOTON attention & cross-image matcher (JAX)
│   ├── geometry/                   #    jax.vmap RANSAC Umeyama Sim(3) & guarded Tukey ICP
│   ├── io/                         #    O(1)-RAM binary disk master + metric .ply/.glb exporters
│   └── eval/                       #    Sim(3)-aligned COLMAP sparse/0 metrics
│
├── apps/                           # 2. Deployment clients — mobile & browser LiteRT
│   ├── android/                    #    Native Jetpack Compose + CameraX + LiteRT 1.4.2 app
│   └── web/                        #    Single-HTML Web Worker LiteRT.js app + COOP/COEP server.js
│
├── configs/                        # 3. Reproducibility — configs, executed notebook, benchmarks
│   ├── datasets/                   #    hf_1kaiser_nerf360.yaml, hf_mipnerf360.yaml
│   └── pipelines/                  #    coglue3r_decoupled.yaml, tiled3x3.yaml, notiled.yaml
├── notebooks/                      #    Final executed Colab GPU notebook (tests in Section 2)
│   └── coglue3r_nerf360_jax_einops_colab.ipynb
├── benchmarks/                     #    Frozen JSON audit & LiteRT parity tables
│
├── paper/                          # 4. Manuscript & curated showcase assets
│   ├── main.tex, main.pdf          #    4-page 2-column arXiv draft (0 warnings)
│   └── figures/                    #    fig1_overview.pdf, fig2_progressive.pdf, fig3_colmap_audit.png
└── assets/                         #    Curated README/web media (Option B lightweight git)
    ├── figures/                    #    overview, progressive, colmap_audit, keyframes, 8 WebGPU renders
    ├── gifs/                       #    pinecone_steps_explainer + 4 explainer/ablation GIFs
    └── glb/                        #    2 compact showcase .glb previews (~2.2 MiB each)
```

</details>

---

<a id="citations"></a>
## 📚 References & Citations

All scholarly references below are verified via **[OpenAlex](https://openalex.org/)**. CoGlue3R builds directly on the following foundational works:
- **MoGe-2** — R. Wang, S. Xu, Y. Dong, Y. Deng, J. Xiang, Z. Lv, G. Sun, X. Tong, and J. Yang, *"MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details,"* **NeurIPS**, vol. 38, pp. 40377–40408, 2025. DOI: [`10.52202/085713-1207`](https://doi.org/10.52202/085713-1207)
- **RaCo** — A. Shenoi, P. Lindenberger, P.-E. Sarlin, and M. Pollefeys, *"RaCo: Ranking and Covariance for Practical Learned Keypoints,"* **3DV**, pp. 267–276, 2026. DOI: [`10.1109/3dv69130.2026.00033`](https://doi.org/10.1109/3dv69130.2026.00033)
- **ALIKED** — X. Zhao, X. Wu, W. Chen, P. C. Y. Chen, Q. Xu, and Z. G. Li, *"ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation,"* **IEEE Trans. Instrumentation and Measurement**, vol. 72, pp. 1–16, 2023. DOI: [`10.1109/tim.2023.3271000`](https://doi.org/10.1109/tim.2023.3271000)
- **LightGlue** — P. Lindenberger, P.-E. Sarlin, and M. Pollefeys, *"LightGlue: Local Feature Matching at Light Speed,"* **ICCV**, pp. 17581–17592, 2023. DOI: [`10.1109/iccv51070.2023.01616`](https://doi.org/10.1109/iccv51070.2023.01616)
- **PHOTON** — Y. Ichikawa, N. Takagi, T. Nakagawa, Y. Kanazawa, and A. Sakai, *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation,"* **ACL**, pp. 38365–38383, 2026. DOI: [`10.18653/v1/2026.acl-long.1778`](https://doi.org/10.18653/v1/2026.acl-long.1778)
- **RoMa** — J. Edstedt, Q. Sun, G. Bökman, M. Wadenbäck, and M. Felsberg, *"RoMa: Robust Dense Feature Matching,"* **CVPR**, pp. 19790–19800, 2024. DOI: [`10.1109/cvpr52733.2024.01871`](https://doi.org/10.1109/cvpr52733.2024.01871)
- **Mip-NeRF 360** — J. T. Barron, B. Mildenhall, D. Verbin, P. P. Srinivasan, and P. Hedman, *"Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields,"* **CVPR**, pp. 5460–5469, 2022. DOI: [`10.1109/cvpr52688.2022.00539`](https://doi.org/10.1109/cvpr52688.2022.00539)
- **COLMAP** — J. L. Schönberger and J.-M. Frahm, *"Structure-from-Motion Revisited,"* **CVPR**, pp. 4104–4113, 2016. DOI: [`10.1109/cvpr.2016.445`](https://doi.org/10.1109/cvpr.2016.445)
- **Umeyama Sim(3)** — S. Umeyama, *"Least-squares estimation of transformation parameters between two point patterns,"* **IEEE TPAMI**, vol. 13, no. 4, pp. 376–380, 1991. DOI: [`10.1109/34.88573`](https://doi.org/10.1109/34.88573)

<details>
<summary><strong>📖 Show OpenAlex-Verified BibTeX Entries (Click to expand)</strong></summary>

```bibtex
@misc{roy2026coglue3r,
  title={CoGlue3R: Covariance-Guided Matching and Decoupled Tiled Monocular Metric Depth for Bounded-Memory 3D Reconstruction},
  author={Roy, Kaiser},
  year={2026},
  howpublished={arXiv preprint},
  note={Department of Civil and Infrastructure Engineering, Indian Institute of Technology Jodhpur}
}

@inproceedings{wang2025moge2,
  title={MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details},
  author={Wang, Ruicheng and Xu, Sicheng and Dong, Yue and Deng, Yu and Xiang, Jianfeng and Lv, Zelong and Sun, Guangzhong and Tong, Xin and Yang, Jiaolong},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  volume={38},
  pages={40377--40408},
  year={2025},
  doi={10.52202/085713-1207}
}

@inproceedings{shenoi2026raco,
  title={RaCo: Ranking and Covariance for Practical Learned Keypoints},
  author={Shenoi, Abhiram and Lindenberger, Philipp and Sarlin, Paul-Edouard and Pollefeys, Marc},
  booktitle={International Conference on 3D Vision (3DV)},
  pages={267--276},
  year={2026},
  doi={10.1109/3dv69130.2026.00033}
}

@article{zhao2023aliked,
  title={ALIKED: A Lighter Keypoint and Descriptor Extraction Network via Deformable Transformation},
  author={Zhao, Xiaoming and Wu, Xingming and Chen, Weihai and Chen, Peter C. Y. and Xu, Qingsong and Li, Zhengguo G.},
  journal={IEEE Transactions on Instrumentation and Measurement},
  volume={72},
  pages={1--16},
  year={2023},
  doi={10.1109/tim.2023.3271000}
}

@inproceedings{lindenberger2023lightglue,
  title={LightGlue: Local Feature Matching at Light Speed},
  author={Lindenberger, Philipp and Sarlin, Paul-Edouard and Pollefeys, Marc},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={17581--17592},
  year={2023},
  doi={10.1109/iccv51070.2023.01616}
}

@inproceedings{ichikawa2026photon,
  title={PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation},
  author={Ichikawa, Yuma and Takagi, Naoya and Nakagawa, Takumi and Kanazawa, Yuzi and Sakai, Akira},
  booktitle={Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages={38365--38383},
  year={2026},
  doi={10.18653/v1/2026.acl-long.1778}
}

@inproceedings{edstedt2024roma,
  title={RoMa: Robust Dense Feature Matching},
  author={Edstedt, Johan and Sun, Qiyu and B{\"o}kman, Georg and Wadenb{\"a}ck, M{\aa}rten and Felsberg, Michael},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={19790--19800},
  year={2024},
  doi={10.1109/cvpr52733.2024.01871}
}

@inproceedings{barron2022mipnerf360,
  title={Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields},
  author={Barron, Jonathan T. and Mildenhall, Ben and Verbin, Dor and Srinivasan, Pratul P. and Hedman, Peter},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={5460--5469},
  year={2022},
  doi={10.1109/cvpr52688.2022.00539}
}

@inproceedings{schonberger2016colmap,
  title={Structure-from-Motion Revisited},
  author={Sch{\"o}nberger, Johannes L. and Frahm, Jan-Michael},
  booktitle={Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={4104--4113},
  year={2016},
  doi={10.1109/cvpr.2016.445}
}

@article{umeyama1991sim3,
  title={Least-squares estimation of transformation parameters between two point patterns},
  author={Umeyama, Shinji},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={13},
  number={4},
  pages={376--380},
  year={1991},
  doi={10.1109/34.88573}
}
```

</details>
