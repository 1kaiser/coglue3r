package com.coglue3r.mobile.inference

import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.Closeable
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class DepthMetricResult(
    val width: Int,
    val height: Int,
    val depthMeters: FloatArray,
    val maskValid: BooleanArray,
    val normals: FloatArray,
    val metricScale: Float,
    val fxPx: Float,
    val fyPx: Float,
    val cxPx: Float,
    val cyPx: Float,
)

/**
 * Pure LiteRT runtime for `coglue3r_moge2_vitl_420x560_{int8,fp16}.tflite` (0 custom ops).
 * Supports both single global metric pass and 3x3 overlapping tiled 2-pass IRLS fusion.
 */
class MoGe2LiteRT(
    modelFile: File,
    numThreads: Int = 4,
    useGpu: Boolean = false,
) : Closeable {

    companion object {
        const val IN_H = 420
        const val IN_W = 560
        const val OUT_H = 480
        const val OUT_W = 640
        private const val OUT_PIX = OUT_H * OUT_W
    }

    private var gpuDelegate: GpuDelegate? = null
    private val interpreter: Interpreter
    private val inputBuf: ByteBuffer =
        ByteBuffer.allocateDirect(IN_H * IN_W * 3 * 4).order(ByteOrder.nativeOrder())

    private val pointsIdx: Int
    private val normalIdx: Int
    private val maskIdx: Int
    private val scaleIdx: Int

    private val pointsBuf: ByteBuffer =
        ByteBuffer.allocateDirect(OUT_PIX * 3 * 4).order(ByteOrder.nativeOrder())
    private val normalBuf: ByteBuffer =
        ByteBuffer.allocateDirect(OUT_PIX * 3 * 4).order(ByteOrder.nativeOrder())
    private val maskBuf: ByteBuffer =
        ByteBuffer.allocateDirect(OUT_PIX * 4).order(ByteOrder.nativeOrder())
    private val scaleBuf: ByteBuffer =
        ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
    private val encBuf: ByteBuffer

    init {
        val opts = Interpreter.Options().apply {
            setNumThreads(numThreads)
            if (useGpu) {
                runCatching {
                    val d = GpuDelegate()
                    addDelegate(d)
                    gpuDelegate = d
                }
            }
        }
        val interp = try {
            Interpreter(modelFile, opts)
        } catch (_: Throwable) {
            gpuDelegate?.close()
            gpuDelegate = null
            Interpreter(modelFile, Interpreter.Options().apply { setNumThreads(numThreads) })
        }
        interpreter = interp

        var pIdx = -1
        var nIdx = -1
        var mIdx = -1
        var sIdx = -1
        var eBytes = 1 * 30 * 40 * 1026 * 4
        val threeCh = mutableListOf<Pair<String, Int>>()
        for (i in 0 until interpreter.outputTensorCount) {
            val t = interpreter.getOutputTensor(i)
            val shp = t.shape()
            val nm = t.name().lowercase()
            when {
                shp.contentEquals(intArrayOf(1)) -> sIdx = i
                shp.contentEquals(intArrayOf(1, OUT_H, OUT_W)) -> mIdx = i
                shp.size == 4 && shp[3] == 3 -> {
                    if ("normal" in nm || "nrm" in nm) nIdx = i
                    else if ("point" in nm || "pts" in nm) pIdx = i
                    else threeCh.add(t.name() to i)
                }
                shp.size == 4 && shp[3] > 3 -> {
                    eBytes = shp.fold(1) { acc, v -> acc * v } * 4
                }
            }
        }
        if ((pIdx < 0 || nIdx < 0) && threeCh.size == 2) {
            // TF2 alphabetical dict output order: normal -> Identity_3, points -> Identity_4
            threeCh.sortBy { it.first }
            if (nIdx < 0) nIdx = threeCh[0].second
            if (pIdx < 0) pIdx = threeCh[1].second
        }
        check(pIdx >= 0 && nIdx >= 0 && mIdx >= 0 && sIdx >= 0) {
            "Unexpected MoGe-2 LiteRT output signature: p=$pIdx n=$nIdx m=$mIdx s=$sIdx"
        }
        pointsIdx = pIdx
        normalIdx = nIdx
        maskIdx = mIdx
        scaleIdx = sIdx
        encBuf = ByteBuffer.allocateDirect(eBytes).order(ByteOrder.nativeOrder())
    }

    private fun packBitmapToInput(bitmap: Bitmap) {
        val scaled = if (bitmap.width == IN_W && bitmap.height == IN_H) bitmap
        else Bitmap.createScaledBitmap(bitmap, IN_W, IN_H, true)
        val pixels = IntArray(IN_W * IN_H)
        scaled.getPixels(pixels, 0, IN_W, 0, 0, IN_W, IN_H)
        inputBuf.rewind()
        val inv255 = 1f / 255f
        for (px in pixels) {
            inputBuf.putFloat(Color.red(px) * inv255)
            inputBuf.putFloat(Color.green(px) * inv255)
            inputBuf.putFloat(Color.blue(px) * inv255)
        }
        inputBuf.rewind()
        if (scaled !== bitmap) scaled.recycle()
    }

    fun inferGlobalMetric(bitmap: Bitmap): DepthMetricResult {
        packBitmapToInput(bitmap)
        pointsBuf.rewind(); normalBuf.rewind(); maskBuf.rewind(); scaleBuf.rewind(); encBuf.rewind()

        val outputs = mutableMapOf<Int, Any>(
            pointsIdx to pointsBuf,
            normalIdx to normalBuf,
            maskIdx to maskBuf,
            scaleIdx to scaleBuf,
        )
        for (i in 0 until interpreter.outputTensorCount) {
            if (i !in outputs) outputs[i] = encBuf
        }
        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuf), outputs)

        pointsBuf.rewind(); normalBuf.rewind(); maskBuf.rewind(); scaleBuf.rewind()
        val metricScale = scaleBuf.float.coerceIn(0.05f, 100f)

        val ptsRaw = FloatArray(OUT_PIX * 3)
        val normals = FloatArray(OUT_PIX * 3)
        val mask = BooleanArray(OUT_PIX)
        for (i in 0 until OUT_PIX) {
            val bx = i * 3
            ptsRaw[bx] = pointsBuf.float
            ptsRaw[bx + 1] = pointsBuf.float
            ptsRaw[bx + 2] = pointsBuf.float
            normals[bx] = normalBuf.float
            normals[bx + 1] = normalBuf.float
            normals[bx + 2] = normalBuf.float
        }
        // Unit-norm disambiguation handles both 4-output ViT-S and 5-output ViT-L graphs
        val stepNorm = 257
        var devP = 0.0
        var devN = 0.0
        var nSamples = 0
        for (i in 0 until OUT_PIX step stepNorm) {
            val bx = i * 3
            val np = sqrt(ptsRaw[bx] * ptsRaw[bx] + ptsRaw[bx + 1] * ptsRaw[bx + 1] + ptsRaw[bx + 2] * ptsRaw[bx + 2])
            val nn = sqrt(normals[bx] * normals[bx] + normals[bx + 1] * normals[bx + 1] + normals[bx + 2] * normals[bx + 2])
            if (np.isFinite() && nn.isFinite()) {
                devP += kotlin.math.abs(np - 1.0)
                devN += kotlin.math.abs(nn - 1.0)
                nSamples++
            }
        }
        val activePts = if (nSamples > 0 && devP < devN) normals else ptsRaw
        val activeNrm = if (nSamples > 0 && devP < devN) ptsRaw else normals
        for (i in 0 until OUT_PIX) {
            val bx = i * 3
            mask[i] = maskBuf.float > 0.5f && activePts[bx + 2].isFinite() && activePts[bx + 2] > 0.01f
        }

        // Fast robust pinhole focal estimation from raw MoGe-2 point ratios (median over valid pixels)
        val fxSamples = ArrayList<Float>(1024)
        val fySamples = ArrayList<Float>(1024)
        val step = 13
        for (y in 20 until OUT_H - 20 step step) {
            val vn = (y + 0.5f) / OUT_H - 0.5f
            if (kotlin.math.abs(vn) < 0.08f) continue
            for (x in 20 until OUT_W - 20 step step) {
                val un = (x + 0.5f) / OUT_W - 0.5f
                val idx = y * OUT_W + x
                if (!mask[idx]) continue
                val z = activePts[idx * 3 + 2]
                val rx = activePts[idx * 3]
                val ry = activePts[idx * 3 + 1]
                if (kotlin.math.abs(un) > 0.08f && kotlin.math.abs(rx) > 1e-4f) {
                    val f = (un * z / rx)
                    if (f in 0.35f..2.5f) fxSamples.add(f)
                }
                if (kotlin.math.abs(ry) > 1e-4f) {
                    val f = (vn * z / ry)
                    if (f in 0.35f..2.5f) fySamples.add(f)
                }
            }
        }
        val fxN = medianOr(fxSamples, 0.78f)
        val fyN = medianOr(fySamples, fxN * (OUT_W.toFloat() / OUT_H.toFloat()))
        val depthM = FloatArray(OUT_PIX)
        for (i in 0 until OUT_PIX) {
            val z = activePts[i * 3 + 2] * metricScale
            if (mask[i] && z > 0.05f && z < 50f && z.isFinite()) {
                depthM[i] = z
            } else {
                mask[i] = false
                depthM[i] = 0f
            }
        }
        return DepthMetricResult(
            width = OUT_W,
            height = OUT_H,
            depthMeters = depthM,
            maskValid = mask,
            normals = activeNrm,
            metricScale = metricScale,
            fxPx = fxN * OUT_W,
            fyPx = fyN * OUT_H,
            cxPx = 0.5f * OUT_W,
            cyPx = 0.5f * OUT_H,
        )
    }

    /**
     * Optional 3x3 overlapping tiled 2-pass IRLS affine alignment (q85 trim + raised-cosine feather)
     * anchored strictly to the global shear-free metric depth map.
     */
    fun inferDecoupledTiled3x3(
        fullBitmap: Bitmap,
        global: DepthMetricResult,
        overlap: Float = 0.25f,
    ): DepthMetricResult {
        val outW = OUT_W
        val outH = OUT_H
        val gh = 3
        val gw = 3
        val bw = fullBitmap.width
        val bh = fullBitmap.height
        val tw = kotlin.math.ceil(bw / (gw - (gw - 1) * overlap)).toInt().coerceAtMost(bw)
        val th = kotlin.math.ceil(bh / (gh - (gh - 1) * overlap)).toInt().coerceAtMost(bh)

        val accumZ = FloatArray(outW * outH)
        val accumW = FloatArray(outW * outH)

        for (gy in 0 until gh) {
            val y0 = ((bh - th) * gy.toFloat() / (gh - 1)).toInt()
            for (gx in 0 until gw) {
                val x0 = ((bw - tw) * gx.toFloat() / (gw - 1)).toInt()
                val crop = Bitmap.createBitmap(fullBitmap, x0, y0, tw, th)
                val tile = inferGlobalMetric(crop)
                crop.recycle()

                val ox0 = (x0.toFloat() / bw * outW).toInt().coerceIn(0, outW - 1)
                val oy0 = (y0.toFloat() / bh * outH).toInt().coerceIn(0, outH - 1)
                val ox1 = ((x0 + tw).toFloat() / bw * outW).toInt().coerceIn(ox0 + 1, outW)
                val oy1 = ((y0 + th).toFloat() / bh * outH).toInt().coerceIn(oy0 + 1, outH)
                val cw = ox1 - ox0
                val ch = oy1 - oy0

                // Sample paired (z_tile, z_global) for 2-pass q85 trimmed affine IRLS
                val ztList = ArrayList<Double>(2048)
                val zgList = ArrayList<Double>(2048)
                val strideY = max(1, ch / 40)
                val strideX = max(1, cw / 40)
                for (yy in 0 until ch step strideY) {
                    val ty = (yy.toFloat() / ch * tile.height).toInt().coerceIn(0, tile.height - 1)
                    val gyIdx = oy0 + yy
                    for (xx in 0 until cw step strideX) {
                        val tx = (xx.toFloat() / cw * tile.width).toInt().coerceIn(0, tile.width - 1)
                        val gIdx = gyIdx * outW + (ox0 + xx)
                        val tIdx = ty * tile.width + tx
                        if (global.maskValid[gIdx] && tile.maskValid[tIdx]) {
                            ztList.add(tile.depthMeters[tIdx].toDouble())
                            zgList.add(global.depthMeters[gIdx].toDouble())
                        }
                    }
                }
                val (a, b) = estimateAffineIrls(ztList, zgList, trimQuantile = 0.85)
                val af = a.toFloat()
                val bf = b.toFloat()

                for (yy in 0 until ch) {
                    val wy = (0.5 - 0.5 * cos(2.0 * PI * (yy + 0.5) / ch)).toFloat().coerceAtLeast(1e-3f)
                    val ty = (yy.toFloat() / ch * tile.height).toInt().coerceIn(0, tile.height - 1)
                    val gyIdx = oy0 + yy
                    for (xx in 0 until cw) {
                        val wx = (0.5 - 0.5 * cos(2.0 * PI * (xx + 0.5) / cw)).toFloat().coerceAtLeast(1e-3f)
                        val tx = (xx.toFloat() / cw * tile.width).toInt().coerceIn(0, tile.width - 1)
                        val tIdx = ty * tile.width + tx
                        if (!tile.maskValid[tIdx]) continue
                        val gIdx = gyIdx * outW + (ox0 + xx)
                        val zAl = (af * tile.depthMeters[tIdx] + bf).coerceIn(0.05f, 50f)
                        val w = wy * wx
                        accumZ[gIdx] += w * zAl
                        accumW[gIdx] += w
                    }
                }
            }
        }

        val fused = FloatArray(outW * outH)
        val mask = BooleanArray(outW * outH)
        for (i in fused.indices) {
            if (accumW[i] > 1e-4f && global.maskValid[i]) {
                fused[i] = accumZ[i] / accumW[i]
                mask[i] = true
            } else if (global.maskValid[i]) {
                fused[i] = global.depthMeters[i]
                mask[i] = true
            }
        }
        return global.copy(depthMeters = fused, maskValid = mask)
    }

    private fun estimateAffineIrls(
        zt: List<Double>,
        zr: List<Double>,
        trimQuantile: Double,
    ): Pair<Double, Double> {
        val n = zt.size
        if (n < 32) return 1.0 to 0.0
        fun ols(indices: List<Int>): Pair<Double, Double> {
            var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var sy = 0.0; var sxy = 0.0
            for (i in indices) {
                val x = zt[i]; val y = zr[i]
                s0 += 1.0; s1 += x; s2 += x * x; sy += y; sxy += x * y
            }
            val det = s0 * s2 - s1 * s1
            if (kotlin.math.abs(det) < 1e-12) return 1.0 to 0.0
            val a = (s0 * sxy - s1 * sy) / det
            val b = (s2 * sy - s1 * sxy) / det
            return if (a in 0.2..5.0) a to b else 1.0 to 0.0
        }
        val all = (0 until n).toList()
        val (a1, b1) = ols(all)
        val resid = DoubleArray(n) { kotlin.math.abs(a1 * zt[it] + b1 - zr[it]) }
        val sorted = resid.copyOf().also { it.sort() }
        val thresh = sorted[((n - 1) * trimQuantile).toInt().coerceIn(0, n - 1)].coerceAtLeast(1e-5)
        val keep = all.filter { resid[it] <= thresh }
        if (keep.size < 24) return a1 to b1
        val (a2, b2) = ols(keep)
        return if (a2 in 0.2..5.0) a2 to b2 else a1 to b1
    }

    private fun medianOr(values: List<Float>, fallback: Float): Float {
        if (values.isEmpty()) return fallback
        val arr = values.toFloatArray().also { it.sort() }
        return arr[arr.size / 2]
    }

    override fun close() {
        interpreter.close()
        gpuDelegate?.close()
        gpuDelegate = null
    }
}
