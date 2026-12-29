# Checkpoints, Android APK, LiteRT FlatBuffers & Release Artifacts Notice (`v1.0.0`)

All release binaries are staged locally under `release_artifacts/` (git-ignored) and intended for publication under **GitHub Releases `v1.0.0`** alongside the source repository.

## Upstream Licenses
- **`1kaiser/solv3r-moge-depthpro2-webgpu` (`moge2_vits_480x640_int8.tflite`)**: Compact pure-`TFLITE_BUILTINS` `MoGe-2 ViT-S/14` INT8 graph (`40.70 MB`) powering [`https://1kaiser.github.io/moge2_solv3r/`](https://1kaiser.github.io/moge2_solv3r/), derived from `Ruicheng/moge-2-vits-normal` (**CC BY-NC-SA 4.0**). Default metric depth model across Colab, Web Worker (`66.54 MB` 4-model stack, all `< 250 MB` WASM32 ceiling), and Android.
- **`microsoft/moge-2-vitl-normal`** (migrated from `Ruicheng/moge-2-vitl-normal`): Pretrained ViT-L weights are licensed under **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** (non-commercial research use only). Optional high-accuracy derived files (`moge2_vitl_normal_jax_fp16.safetensors`, `coglue3r_moge2_vitl_420x560_{fp16,int8}.tflite`, `coglue3r_spatial_photon_block_multires_fp16.tflite`) inherit this share-alike license.
- **`cvg/RaCo`, `ALIKED-N16`, `cvg/LightGlue` (`raco-aliked`)**: Upstream research/open-source licenses apply to the original weights; derived pure-`TFLITE_BUILTINS` exports (`coglue3r_raco_480x640_fp16.tflite`, `coglue3r_aliked_n16_480x640_n1024_fp16.tflite`, `coglue3r_raco_lightglue_n1024_fp16.tflite`, `raco_aliked_lightglue_jax_fp32.safetensors`) are redistributed with attribution.
- **`1kaiser/NERF_360`** (`pinecone`, `vasedeck`): Public ungated Hugging Face dataset (`nerf_real_360.zip`) with official COLMAP `sparse/0` reconstructions.
- **`CoGlue3R` source code, Android app (`apps/android/`), and web app (`apps/web/`)**: Apache-2.0 (`LICENSE`).

## SHA-256 Manifest — GitHub Release `v1.0.0` Binaries (`release_artifacts/`, git-ignored)

| Filename | Size | SHA-256 |
| :--- | :---: | :--- |
| **`coglue3r-android-v1.0.0.apk`** | **48.5 MiB** (`50,843,628 B`) | `e16497635891107a976c014f5292699bb87ebe3d29231a84d9e2bf0e6a3e6d71` |
| **`moge2_vits_480x640_int8.tflite`** *(default compact depth, HF `1kaiser/solv3r-moge-depthpro2-webgpu`)* | **38.82 MiB** (`40,703,160 B`) | `87b295e07b9bbcbffb65fb2eb51dcfcde1d31da49f4852ee2d178eb4a0d6dc52` |
| `coglue3r_moge2_vitl_420x560_fp16.tflite` *(optional ViT-L)* | 666 MiB | `5bfa34c3cb93ed6e402846965d2c59b4738d93ba07bfc36c70f1b3d71ff4c0b2` |
| `coglue3r_moge2_vitl_420x560_int8.tflite` *(optional ViT-L)* | 393 MiB | `90eede7d0184e41be02c8ea4449581ffaa961d5b0bd9bbb7c689fb378358cf27` |
| `coglue3r_raco_480x640_fp16.tflite` | 1.05 MB (`1,051,296 B`) | `ae858476f89a15d5b66393adcca4444c174bf5d9ea6e7fd1d12c909da3efd689` |
| `coglue3r_aliked_n16_480x640_n1024_fp16.tflite` | 1.87 MB (`1,866,008 B`) | `07fbcfbdb299528f3c8bc540c5abef22bf62fb00c98a870769af00316639a840` |
| `coglue3r_raco_lightglue_n1024_fp16.tflite` | 22.92 MB (`22,921,920 B`) | `2500b402eabcb725e2c2f765d186e877a803228042f307bfde48580dd6d7fb88` |
| `coglue3r_spatial_photon_block_multires_fp16.tflite` | 28 MiB | `2590e6f6fbc2c42d5d6db33e1b0b372c75a1e2edfcb8932e7c0e0463998d98bd` |
| `coglue3r_photon_matcher_multires_fp16.tflite` | 56 KiB | `f551e697d81bcf9552b879f7dcee7e3a03275399cc0b458fa8e5115353181175` |
| `moge2_vitl_normal_jax_fp16.safetensors` | 677 MiB | `71e0a573bae7fab56bddd5b13127468591653af4324823d6a460558475da35f0` |
| `raco_aliked_lightglue_jax_fp32.safetensors` | 48 MiB (`50.14 MB`) | `97b20ce554dc0e8d3981bf58f5a3315eb46e8425db72ad7aba79645e710c4353` |

## SHA-256 Manifest — Tracked Compact Showcase Point Clouds (`assets/glb/`, Option B)

| Filename | Points / Voxel | Size | SHA-256 |
| :--- | :---: | :---: | :--- |
| `pinecone_coglue3r_preview_metric.glb` | 149,682 pts (`1.69 cm`) | 2.28 MiB (`2,395,980 B`) | `4655d089839e3382a27bb55125eb2c4b4d942fb8251c42ccfe4d3253ca6d8224` |
| `vasedeck_coglue3r_preview_metric.glb` | 146,971 pts (`1.50 cm`) | 2.24 MiB (`2,352,604 B`) | `d095bfd51a48c9a9b37bd4ae9fad47f770a9a5dae273f5c3b614ae6f72db2d32` |

## SHA-256 Manifest — Full-Resolution Dense Metric 3D Point Clouds (`release_artifacts/glb/`, git-ignored)

| Filename | Size | SHA-256 |
| :--- | :---: | :--- |
| `pinecone_coglue3r_decoupled_metric.glb` | 22.12 MiB (`23,191,232 B`) | `b2e580078e82b0a6d3065a6df8931b29025643cde2ba6a1919825541df1c7bfa` |
| `pinecone_tiled3x3_metric.glb` | 21.64 MiB (`22,696,324 B`) | `cbb7f5ee534fe06eb598c4694ccca5271181e2038665f20b74ebd4d5773220f3` |
| `pinecone_notiled_metric.glb` | 13.61 MiB (`14,271,232 B`) | `3469939ee22d4e2b73b29ecec987e2a518d63fd986fd24acce44a1ddf8202bd1` |
| `pinecone_coglue3r_macro.glb` | 10.29 MiB (`10,787,756 B`) | `907d22f7865c83455a42fcbd44570ce9700a75024c78665d8696a6249fdd16d9` |
| `pinecone_colmap_sparse_metric.glb` | 1.79 MiB (`1,872,700 B`) | `8b385c1dc00a77c51805993778aba2345b3f481147ed18da68985dff07276d3e` |
| `vasedeck_coglue3r_decoupled_metric.glb` | 16.58 MiB (`17,384,336 B`) | `dc19db8bfa5c5a667009375e10be276a658b326ed8526d6b0af54b4c8a0ecccc` |
| `vasedeck_tiled3x3_metric.glb` | 15.75 MiB (`16,519,652 B`) | `5f9c176bdca46e8134e8dfaca27bee3767b0d859726a56cd70b5ac9105403a6a` |
| `vasedeck_notiled_metric.glb` | 7.00 MiB (`7,337,884 B`) | `b67ecfd704f4c1397775a3bd83bcbfaeb5c1bc88be0fa8c5ea05c37a15380c64` |
| `vasedeck_coglue3r_macro.glb` | 4.80 MiB (`5,036,312 B`) | `301959b806dbee6481c7e23282610593f27833d6491831f34c2d3960b35d3555` |
| `vasedeck_colmap_sparse_metric.glb` | 1.39 MiB (`1,453,804 B`) | `10f9c64cec39bbf246a2ad41755790429d9843b4bef87be086e8f09a8e36ca93` |

## Numerical Parity & Runtime Verification
- **Zero Custom Ops:** Every exported `.tflite` graph uses strictly pure `TFLITE_BUILTINS` (zero `Flex` / custom ops), verified via `ai_edge_litert` interpreter op inspection.
- **`MoGe-2` (`420×560 → 480×640`):** JAX `points_cos = 1.000000`, `normal_cos = 1.000000`, `scale_rel_err <= 0.000262`; LiteRT FP16 `cos = 1.000000`, `scale_rel_err <= 0.00045`; LiteRT INT8 `points_cos >= 0.999989`, `normal_cos >= 0.999870`.
- **`RaCo + ALIKED-N16 + LightGlue+` (`480×640`, `N=1024`):** JAX `raco_ranker_cos = 0.9999999999998`, `aliked_desc_cos = 0.999999999984`, `lg_log_assign_cos = 0.99999974` (`99.87%` match agreement); LiteRT FP16 `raco_raw = 0.99999932`, `raco_ranker = 0.99999938`, `raco_chol = 0.99999994`, `aliked_desc >= 0.9999655`, `lg_log_assign = 0.99999674` (`99.87%` fixed / `764` e2e matches vs. `764` PT FP32).
- **Android APK (`coglue3r-android-v1.0.0.apk`):** Built with AGP `9.0.1`, Kotlin `2.3.20`, Compose BOM `2026.03.01`, CameraX `1.3.1`, and LiteRT `1.4.2` (`libtensorflowlite_jni.so` + `libtensorflowlite_gpu_jni.so` for `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`). `4/4` JVM unit tests passing.
