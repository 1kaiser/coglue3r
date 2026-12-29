package com.coglue3r.mobile.pipeline

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import com.coglue3r.mobile.geometry.FrameRegistration
import com.coglue3r.mobile.geometry.Sim3IcpPipeline
import com.coglue3r.mobile.inference.DepthMetricResult
import com.coglue3r.mobile.inference.MoGe2LiteRT
import com.coglue3r.mobile.inference.RaCoFeatures
import com.coglue3r.mobile.inference.RaCoLightGlueLiteRT
import com.coglue3r.mobile.io.DiskMasterStore
import com.coglue3r.mobile.io.MetricGlbExporter
import com.coglue3r.mobile.io.MetricPlyExporter
import com.coglue3r.mobile.io.PointCloudData
import com.coglue3r.mobile.models.ModelRepository
import com.coglue3r.mobile.models.ModelSpec
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class ReconstructionReport(
    val plyFile: File,
    val glbFile: File,
    val plyBytes: Long,
    val glbBytes: Long,
    val diskPoints: Long,
    val voxelPoints: Int,
    val diskBytesExact: Boolean,
    val sha256Prefix: String,
    val anchoredFrames: Int,
    val totalFrames: Int,
    val meanInliers: Double,
    val elapsedMs: Long,
    val previewCloud: PointCloudData,
)

/**
 * Sequential RAM-safe on-device CoGlue3R orchestrator:
 *   Phase 1: Load MoGe-2 LiteRT -> infer metric depth (+ optional 3x3 IRLS) -> close MoGe-2
 *   Phase 2: Load RaCo+ALIKED+LightGlue+ LiteRT -> match + Sim(3) RANSAC + 5° ICP -> close matcher
 *   Phase 3: Stream into O(1)-RAM DiskMasterStore -> voxelize -> export metric .ply & .glb
 */
class CoGlue3RMobileEngine(
    private val context: Context,
    private val modelRepo: ModelRepository,
) {
    val exportsDir: File
        get() = File(context.filesDir, "exports").also { it.mkdirs() }

    private fun decodeBitmapRespectingExif(file: File, maxDim: Int = 1280): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        var sample = 1
        while (bounds.outWidth / sample > maxDim || bounds.outHeight / sample > maxDim) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        val raw = BitmapFactory.decodeFile(file.absolutePath, opts)
            ?: throw IllegalStateException("Cannot decode frame ${file.name}")
        val exif = runCatching { ExifInterface(file.absolutePath) }.getOrNull()
        val orient = exif?.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            ?: ExifInterface.ORIENTATION_NORMAL
        val m = Matrix()
        when (orient) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            else -> return raw
        }
        val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
        if (rotated !== raw) raw.recycle()
        return rotated
    }

    fun copyUriToSessionFile(uri: Uri, targetDir: File, idx: Int): File {
        targetDir.mkdirs()
        val dst = File(targetDir, "frame_%03d.jpg".format(idx))
        context.contentResolver.openInputStream(uri)?.use { input ->
            dst.outputStream().use { out -> input.copyTo(out) }
        } ?: throw IllegalStateException("Cannot read image URI: $uri")
        return dst
    }

    private fun unprojectSample(
        rgb: Bitmap,
        depth: DepthMetricResult,
        stride: Int,
    ): PointCloudData {
        val w = depth.width
        val h = depth.height
        val scaled = if (rgb.width == w && rgb.height == h) rgb
        else Bitmap.createScaledBitmap(rgb, w, h, true)
        val pixels = IntArray(w * h)
        scaled.getPixels(pixels, 0, w, 0, 0, w, h)
        if (scaled !== rgb) scaled.recycle()

        val estCap = ((w / stride) + 1) * ((h / stride) + 1)
        val xyzList = ArrayList<Float>(estCap * 3)
        val nrmList = ArrayList<Float>(estCap * 3)
        val rgbList = ArrayList<Byte>(estCap * 3)
        val invFx = 1f / depth.fxPx
        val invFy = 1f / depth.fyPx

        for (y in 0 until h step stride) {
            val row = y * w
            for (x in 0 until w step stride) {
                val idx = row + x
                if (!depth.maskValid[idx]) continue
                val z = depth.depthMeters[idx]
                if (z <= 0.05f || z >= 30f || !z.isFinite()) continue
                val px = (x + 0.5f - depth.cxPx) * invFx * z
                val py = (y + 0.5f - depth.cyPx) * invFy * z
                xyzList.add(px); xyzList.add(py); xyzList.add(z)
                val b = idx * 3
                val nx = depth.normals[b]; val ny = depth.normals[b + 1]; val nz = depth.normals[b + 2]
                val nlen = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-6f)
                nrmList.add(nx / nlen); nrmList.add(ny / nlen); nrmList.add(nz / nlen)
                val c = pixels[idx]
                rgbList.add(Color.red(c).toByte())
                rgbList.add(Color.green(c).toByte())
                rgbList.add(Color.blue(c).toByte())
            }
        }
        return PointCloudData(xyzList.toFloatArray(), rgbList.toByteArray(), nrmList.toFloatArray())
    }

    private fun backprojectKeypoints(
        ptsXy: FloatArray,
        count: Int,
        depth: DepthMetricResult,
    ): Pair<FloatArray, BooleanArray> {
        val xyz = FloatArray(count * 3)
        val valid = BooleanArray(count)
        val w = depth.width
        val h = depth.height
        val invFx = 1f / depth.fxPx
        val invFy = 1f / depth.fyPx
        for (i in 0 until count) {
            val ux = ptsXy[i * 2]
            val uy = ptsXy[i * 2 + 1]
            val ix = ux.toInt().coerceIn(0, w - 1)
            val iy = uy.toInt().coerceIn(0, h - 1)
            val idx = iy * w + ix
            if (depth.maskValid[idx]) {
                val z = depth.depthMeters[idx]
                if (z > 0.05f && z < 30f && z.isFinite()) {
                    xyz[i * 3] = (ux - depth.cxPx) * invFx * z
                    xyz[i * 3 + 1] = (uy - depth.cyPx) * invFy * z
                    xyz[i * 3 + 2] = z
                    valid[i] = true
                }
            }
        }
        return xyz to valid
    }

    suspend fun reconstructSession(
        frameFiles: List<File>,
        useMogeFp16: Boolean = false,
        useTiled3x3: Boolean = false,
        useGpuDelegate: Boolean = false,
        voxelM: Float = 0.012f,
        onProgress: (Float, String) -> Unit,
    ): ReconstructionReport = withContext(Dispatchers.Default) {
        val t0 = System.currentTimeMillis()
        require(frameFiles.isNotEmpty()) { "Capture or import at least 1 frame first." }

        val mogeSpec = if (useMogeFp16) ModelSpec.MOGE2_FP16 else ModelSpec.MOGE2_VITS_INT8
        val mogeFile = modelRepo.resolve(mogeSpec)
            ?: throw IllegalStateException("Missing ${mogeSpec.filename}. Download or import it first.")

        val n = frameFiles.size
        val depths = ArrayList<DepthMetricResult>(n)
        val fineClouds = ArrayList<PointCloudData>(n)
        val proxyClouds = ArrayList<FloatArray>(n)

        // Phase 1: MoGe-2 Metric Depth (closed immediately afterward to free mobile RAM)
        onProgress(0.04f, "Phase 1/3: Loading ${mogeSpec.displayName}...")
        MoGe2LiteRT(mogeFile, numThreads = 4, useGpu = useGpuDelegate).use { moge ->
            for (i in 0 until n) {
                val frac = 0.06f + 0.42f * (i.toFloat() / max(n, 1))
                onProgress(frac, "Phase 1/3: Metric depth frame ${i + 1}/$n" + if (useTiled3x3) " (3×3 IRLS)" else "")
                val bmp = decodeBitmapRespectingExif(frameFiles[i], maxDim = if (useTiled3x3) 1280 else 640)
                val dg = moge.inferGlobalMetric(bmp)
                val df = if (useTiled3x3) moge.inferDecoupledTiled3x3(bmp, dg) else dg
                depths.add(df)
                fineClouds.add(unprojectSample(bmp, df, stride = 3))
                proxyClouds.add(unprojectSample(bmp, dg, stride = 12).xyz)
                bmp.recycle()
            }
        }

        // Phase 2: RaCo + ALIKED-N16 + LightGlue+ LiteRT FP16 (only when n >= 2)
        val registrations = ArrayList<FrameRegistration>(n)
        registrations.add(
            FrameRegistration(0, 0, Sim3IcpPipeline.identity4(), 1.0, 0, 1.0, true),
        )
        val inlierCounts = ArrayList<Int>()

        if (n >= 2) {
            val racoFile = modelRepo.resolve(ModelSpec.RACO_FP16)
                ?: throw IllegalStateException("Missing ${ModelSpec.RACO_FP16.filename}")
            val alikedFile = modelRepo.resolve(ModelSpec.ALIKED_FP16)
                ?: throw IllegalStateException("Missing ${ModelSpec.ALIKED_FP16.filename}")
            val lgFile = modelRepo.resolve(ModelSpec.LIGHTGLUE_FP16)
                ?: throw IllegalStateException("Missing ${ModelSpec.LIGHTGLUE_FP16.filename}")

            onProgress(0.52f, "Phase 2/3: Loading RaCo + ALIKED-N16 + LightGlue+ (25.8 MB LiteRT)...")
            RaCoLightGlueLiteRT(racoFile, alikedFile, lgFile, numThreads = 4).use { matcher ->
                val feats = ArrayList<RaCoFeatures>(n)
                for (i in 0 until n) {
                    val frac = 0.54f + 0.16f * (i.toFloat() / max(n, 1))
                    onProgress(frac, "Phase 2/3: Extracting RaCo + ALIKED ${i + 1}/$n...")
                    val bmp = decodeBitmapRespectingExif(frameFiles[i], maxDim = 640)
                    feats.add(matcher.extract(bmp))
                    bmp.recycle()
                }

                // Bounded 3-frame ring sequential registration
                val ring = ArrayList<FrameRegistration>(3)
                ring.add(registrations[0])
                for (k in 1 until n) {
                    val frac = 0.72f + 0.14f * (k.toFloat() / max(n - 1, 1))
                    onProgress(frac, "Phase 2/3: LightGlue+ + Sim(3) + 5° ICP frame ${k + 1}/$n...")
                    var bestReg: FrameRegistration? = null
                    for (ri in ring.size - 1 downTo 0) {
                        val anc = ring[ri]
                        val mr = matcher.match(feats[k], feats[anc.frameIdx], filterThreshold = 0.1f)
                        if (mr.count < 18) continue
                        val (pSrc, vSrc) = backprojectKeypoints(mr.ptsA, mr.count, depths[k])
                        val (pDst, vDst) = backprojectKeypoints(mr.ptsB, mr.count, depths[anc.frameIdx])
                        val validIdx = (0 until mr.count).filter { vSrc[it] && vDst[it] }
                        if (validIdx.size < 18) continue
                        val sArr = FloatArray(validIdx.size * 3)
                        val dArr = FloatArray(validIdx.size * 3)
                        val wArr = FloatArray(validIdx.size)
                        for ((p, idx) in validIdx.withIndex()) {
                            sArr[p * 3] = pSrc[idx * 3]; sArr[p * 3 + 1] = pSrc[idx * 3 + 1]; sArr[p * 3 + 2] = pSrc[idx * 3 + 2]
                            dArr[p * 3] = pDst[idx * 3]; dArr[p * 3 + 1] = pDst[idx * 3 + 1]; dArr[p * 3 + 2] = pDst[idx * 3 + 2]
                            wArr[p] = mr.weights[idx]
                        }
                        val sim3 = Sim3IcpPipeline.ransacUmeyamaSim3(
                            sArr, dArr, wArr,
                            nIters = 1200,
                            inlierThreshM = 0.05,
                            scaleMin = 0.80,
                            scaleMax = 1.25,
                            minInliers = 16,
                            minInlierRatio = 0.20,
                            seed = 42 + k * 17 + anc.frameIdx,
                        )
                        if (!sim3.accepted) continue
                        val tPolished = Sim3IcpPipeline.guardedPointPolish(
                            proxyClouds[k], proxyClouds[anc.frameIdx], sim3.transform4x4, maxRotDevDeg = 5.0,
                        )
                        val tWc = Sim3IcpPipeline.matMul4(anc.transformWc, tPolished)
                        bestReg = FrameRegistration(
                            frameIdx = k,
                            anchorIdx = anc.frameIdx,
                            transformWc = tWc,
                            sim3Scale = sim3.scale,
                            nInliers = sim3.nInliers,
                            inlierRatio = sim3.inlierRatio,
                            accepted = true,
                        )
                        break
                    }
                    if (bestReg != null) {
                        registrations.add(bestReg)
                        inlierCounts.add(bestReg.nInliers)
                        ring.add(bestReg)
                        if (ring.size > 3) ring.removeAt(0)
                    } else {
                        registrations.add(
                            FrameRegistration(k, -1, Sim3IcpPipeline.identity4(), 1.0, 0, 0.0, false),
                        )
                    }
                }
            }
        }

        // Phase 3: Append-only O(1)-RAM DiskMasterStore + metric .ply & .glb export
        onProgress(0.88f, "Phase 3/3: Streaming into O(1)-RAM Disk Master & exporting PLY/GLB...")
        val storeDir = File(context.cacheDir, "disk_master_session")
        val store = DiskMasterStore(storeDir, reset = true)
        var anchoredCount = 0
        for (reg in registrations) {
            if (!reg.accepted) continue
            anchoredCount++
            val fc = fineClouds[reg.frameIdx]
            val cCount = fc.count
            val wXyz = FloatArray(cCount * 3)
            val wNrm = FloatArray(cCount * 3)
            val t4 = reg.transformWc
            for (i in 0 until cCount) {
                val b = i * 3
                val pw = Sim3IcpPipeline.transformPoint(t4, fc.xyz[b], fc.xyz[b + 1], fc.xyz[b + 2])
                val nw = Sim3IcpPipeline.transformNormal(t4, fc.nrm[b], fc.nrm[b + 1], fc.nrm[b + 2])
                wXyz[b] = pw[0]; wXyz[b + 1] = pw[1]; wXyz[b + 2] = pw[2]
                wNrm[b] = nw[0]; wNrm[b + 1] = nw[1]; wNrm[b + 2] = nw[2]
            }
            store.appendFrame(reg.frameIdx, wXyz, fc.rgb, wNrm)
        }
        val audit = store.audit()
        val voxelized = store.readVoxelized(voxelM = voxelM)

        val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val plyFile = File(exportsDir, "coglue3r_metric_$ts.ply")
        val glbFile = File(exportsDir, "coglue3r_metric_$ts.glb")
        val plyBytes = MetricPlyExporter.exportToFile(plyFile, voxelized)
        val glbBytes = MetricGlbExporter.exportToFile(glbFile, voxelized)

        // Compact preview subset (<= 16,000 points for smooth 60 FPS Compose canvas orbit)
        val previewMax = 16_000
        val preview = if (voxelized.count <= previewMax) {
            voxelized
        } else {
            val step = max(1, voxelized.count / previewMax)
            val pc = (voxelized.count + step - 1) / step
            val px = FloatArray(pc * 3)
            val pr = ByteArray(pc * 3)
            val pn = FloatArray(pc * 3)
            var outI = 0
            var srcI = 0
            while (srcI < voxelized.count && outI < pc) {
                px[outI * 3] = voxelized.xyz[srcI * 3]
                px[outI * 3 + 1] = voxelized.xyz[srcI * 3 + 1]
                px[outI * 3 + 2] = voxelized.xyz[srcI * 3 + 2]
                pr[outI * 3] = voxelized.rgb[srcI * 3]
                pr[outI * 3 + 1] = voxelized.rgb[srcI * 3 + 1]
                pr[outI * 3 + 2] = voxelized.rgb[srcI * 3 + 2]
                pn[outI * 3] = voxelized.nrm[srcI * 3]
                pn[outI * 3 + 1] = voxelized.nrm[srcI * 3 + 1]
                pn[outI * 3 + 2] = voxelized.nrm[srcI * 3 + 2]
                outI++
                srcI += step
            }
            PointCloudData(
                px.copyOf(outI * 3),
                pr.copyOf(outI * 3),
                pn.copyOf(outI * 3),
            )
        }

        val elapsed = System.currentTimeMillis() - t0
        onProgress(1f, "Done in ${"%.1f".format(elapsed / 1000.0)} s — ${voxelized.count} metric pts")
        ReconstructionReport(
            plyFile = plyFile,
            glbFile = glbFile,
            plyBytes = plyBytes,
            glbBytes = glbBytes,
            diskPoints = audit.totalPoints,
            voxelPoints = voxelized.count,
            diskBytesExact = audit.bytesExactMatch,
            sha256Prefix = audit.sha256XyzHex.take(12),
            anchoredFrames = anchoredCount,
            totalFrames = n,
            meanInliers = if (inlierCounts.isEmpty()) 0.0 else inlierCounts.average(),
            elapsedMs = elapsed,
            previewCloud = preview,
        )
    }
}
