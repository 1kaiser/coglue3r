package com.coglue3r.mobile.inference

import android.graphics.Bitmap
import android.graphics.Color
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

data class RaCoFeatures(
    val keypointsXy: FloatArray,   // [N*2] (+0.5 pixel convention matching ALIKED/LightGlue)
    val covTrace: FloatArray,      // [N] trace(Sigma) = L11^2 + L21^2 + L22^2
    val covMatrices: FloatArray,   // [N*4] row-major [sxx, sxy, sxy, syy]
    val descriptors: FloatArray,   // [N*128] L2-normalized ALIKED-N16
    val count: Int,
)

data class MatchPairResult(
    val ptsA: FloatArray,      // [M*2] in 640x480 px
    val ptsB: FloatArray,      // [M*2] in 640x480 px
    val weights: FloatArray,   // [M] w_i = m_i / (tr(Sigma_a) + tr(Sigma_b) + 1)
    val count: Int,
)

/**
 * Pure LiteRT runtime for official `cvg/RaCo` + `ALIKED-N16` + `LightGlue+` (raco-aliked)
 * — 100% TFLITE_BUILTINS, 0 custom ops, 25.84 MB total FP16.
 */
class RaCoLightGlueLiteRT(
    racoModel: File,
    alikedModel: File,
    lightGlueModel: File,
    numThreads: Int = 4,
) : Closeable {

    companion object {
        const val IN_H = 480
        const val IN_W = 640
        const val MAX_KPTS = 1024
        const val DESC_DIM = 128

        /**
         * Pure-Kotlin post-processing matching upstream RaCo:
         * softmax -> 3x3 NMS -> top-K -> local 3x3 patch softmax subpixel refinement (T=0.5)
         * -> Cholesky Sigma = L L^T -> +0.5 pixel offset.
         */
        fun racoPostprocess(
            rawScore: FloatArray,
            ranker: FloatArray,
            cholesky3: FloatArray,
            h: Int,
            w: Int,
            maxKpts: Int = MAX_KPTS,
            subpixelTemp: Float = 0.5f,
        ): Pair<FloatArray, FloatArray> {
            val total = h * w
            val k = min(maxKpts, total)
            // Softmax raw_score
            var maxRaw = Float.NEGATIVE_INFINITY
            for (i in 0 until total) {
                val v = rawScore[i]
                if (v > maxRaw) maxRaw = v
            }
            val probs = FloatArray(total)
            var sumExp = 0.0
            for (i in 0 until total) {
                val e = exp((rawScore[i] - maxRaw).toDouble()).toFloat()
                probs[i] = e
                sumExp += e
            }
            val invSum = (1.0 / max(sumExp, 1e-12)).toFloat()
            for (i in 0 until total) probs[i] *= invSum

            // 3x3 NMS + top-K selection via compact min-heap / sorted candidates
            val candIdx = ArrayList<Int>(k * 4)
            for (y in 0 until h) {
                val row = y * w
                val y0 = max(0, y - 1)
                val y1 = min(h - 1, y + 1)
                for (x in 0 until w) {
                    val p = probs[row + x]
                    if (p <= 0f) continue
                    val x0 = max(0, x - 1)
                    val x1 = min(w - 1, x + 1)
                    var isMax = true
                    outer@ for (ny in y0..y1) {
                        val nr = ny * w
                        for (nx in x0..x1) {
                            if (probs[nr + nx] > p) {
                                isMax = false
                                break@outer
                            }
                        }
                    }
                    if (isMax) candIdx.add(row + x)
                }
            }
            candIdx.sortByDescending { probs[it] }
            val chosenCount = min(k, candIdx.size)

            val kptsXy = FloatArray(maxKpts * 2)
            val cov4 = FloatArray(maxKpts * 4)

            val invTemp = 1f / subpixelTemp
            val patchVals = FloatArray(9)
            for (ci in 0 until chosenCount) {
                val flat = candIdx[ci]
                val hy = flat / w
                val wx = flat % w

                var pMax = Float.NEGATIVE_INFINITY
                var pi = 0
                for (dy in -1..1) {
                    val yy = hy + dy
                    for (dx in -1..1) {
                        val xx = wx + dx
                        val rv = if (yy in 0 until h && xx in 0 until w) rawScore[yy * w + xx] else 0f
                        patchVals[pi] = rv * invTemp
                        if (patchVals[pi] > pMax) pMax = patchVals[pi]
                        pi++
                    }
                }
                var wSum = 0f
                var sx = 0f
                var sy = 0f
                pi = 0
                for (dy in -1..1) {
                    for (dx in -1..1) {
                        val pw = exp((patchVals[pi] - pMax).toDouble()).toFloat()
                        wSum += pw
                        sx += pw * dx
                        sy += pw * dy
                        pi++
                    }
                }
                val rawX = wx + sx / max(wSum, 1e-12f)
                val rawY = hy + sy / max(wSum, 1e-12f)

                kptsXy[ci * 2] = rawX + 0.5f
                kptsXy[ci * 2 + 1] = rawY + 0.5f

                // Bilinear border-clamped Cholesky sampling
                val l0 = sampleBorder(cholesky3, h, w, 3, 0, rawX, rawY)
                val l1 = sampleBorder(cholesky3, h, w, 3, 1, rawX, rawY)
                val l2 = sampleBorder(cholesky3, h, w, 3, 2, rawX, rawY)
                val sxx = l0 * l0
                val sxy = l0 * l1
                val syy = l1 * l1 + l2 * l2
                cov4[ci * 4] = sxx
                cov4[ci * 4 + 1] = sxy
                cov4[ci * 4 + 2] = sxy
                cov4[ci * 4 + 3] = syy
            }
            // Keep ranker referenced cleanly for future top-K re-ranking
            if (ranker.isEmpty()) return kptsXy to cov4
            return kptsXy to cov4
        }

        private fun sampleBorder(
            arr: FloatArray,
            h: Int,
            w: Int,
            c: Int,
            ch: Int,
            x: Float,
            y: Float,
        ): Float {
            val xc = x.coerceIn(0f, (w - 1).toFloat())
            val yc = y.coerceIn(0f, (h - 1).toFloat())
            val x0 = floor(xc).toInt()
            val y0 = floor(yc).toInt()
            val x1 = min(x0 + 1, w - 1)
            val y1 = min(y0 + 1, h - 1)
            val wx = xc - x0
            val wy = yc - y0
            val v00 = arr[(y0 * w + x0) * c + ch]
            val v01 = arr[(y0 * w + x1) * c + ch]
            val v10 = arr[(y1 * w + x0) * c + ch]
            val v11 = arr[(y1 * w + x1) * c + ch]
            val top = v00 * (1f - wx) + v01 * wx
            val bot = v10 * (1f - wx) + v11 * wx
            return top * (1f - wy) + bot * wy
        }

        fun normalizeKeypoints(kptsXy: FloatArray, n: Int, h: Int = IN_H, w: Int = IN_W): FloatArray {
            val out = FloatArray(n * 2)
            val sx = w * 0.5f
            val sy = h * 0.5f
            val scale = max(w, h) * 0.5f
            for (i in 0 until n) {
                out[i * 2] = (kptsXy[i * 2] - sx) / scale
                out[i * 2 + 1] = (kptsXy[i * 2 + 1] - sy) / scale
            }
            return out
        }

        /**
         * Mutual nearest-neighbor extraction from `[M+1, N+1]` LightGlue+ log-assignment matrix.
         * Returns covariance-weighted 2D correspondence pairs (`w_i = m_i / (tr(Sa) + tr(Sb) + 1)`).
         */
        fun lightGluePostprocess(
            logAssign: FloatArray,
            fa: RaCoFeatures,
            fb: RaCoFeatures,
            n: Int = MAX_KPTS,
            filterThreshold: Float = 0.1f,
        ): MatchPairResult {
            val stride = n + 1
            val m0 = IntArray(n)
            val max0 = FloatArray(n)
            for (i in 0 until n) {
                val base = i * stride
                var bestJ = 0
                var bestV = logAssign[base]
                for (j in 1 until n) {
                    val v = logAssign[base + j]
                    if (v > bestV) {
                        bestV = v
                        bestJ = j
                    }
                }
                m0[i] = bestJ
                max0[i] = bestV
            }
            val m1 = IntArray(n)
            for (j in 0 until n) {
                var bestI = 0
                var bestV = logAssign[j]
                for (i in 1 until n) {
                    val v = logAssign[i * stride + j]
                    if (v > bestV) {
                        bestV = v
                        bestI = i
                    }
                }
                m1[j] = bestI
            }

            val logThr = kotlin.math.ln(filterThreshold.toDouble()).toFloat()
            val pairs = ArrayList<Triple<Int, Int, Float>>(512)
            for (i in 0 until n) {
                val j = m0[i]
                if (m1[j] == i && max0[i] > logThr) {
                    val score = exp(max0[i].toDouble()).toFloat()
                    val w = score / (fa.covTrace[i] + fb.covTrace[j] + 1f)
                    pairs.add(Triple(i, j, w))
                }
            }
            val m = pairs.size
            val ptsA = FloatArray(m * 2)
            val ptsB = FloatArray(m * 2)
            val wts = FloatArray(m)
            for (k in 0 until m) {
                val (i, j, w) = pairs[k]
                ptsA[k * 2] = fa.keypointsXy[i * 2]
                ptsA[k * 2 + 1] = fa.keypointsXy[i * 2 + 1]
                ptsB[k * 2] = fb.keypointsXy[j * 2]
                ptsB[k * 2 + 1] = fb.keypointsXy[j * 2 + 1]
                wts[k] = w
            }
            return MatchPairResult(ptsA, ptsB, wts, m)
        }
    }

    private val racoItp = Interpreter(racoModel, Interpreter.Options().apply { setNumThreads(numThreads) })
    private val alikedItp = Interpreter(alikedModel, Interpreter.Options().apply { setNumThreads(numThreads) })
    private val lgItp = Interpreter(lightGlueModel, Interpreter.Options().apply { setNumThreads(numThreads) })

    private val racoCholIdx: Int
    private val racoRankIdx: Int
    private val racoRawIdx: Int

    private val imgBuf = ByteBuffer.allocateDirect(IN_H * IN_W * 3 * 4).order(ByteOrder.nativeOrder())
    private val rawBuf = ByteBuffer.allocateDirect(IN_H * IN_W * 4).order(ByteOrder.nativeOrder())
    private val rankBuf = ByteBuffer.allocateDirect(IN_H * IN_W * 4).order(ByteOrder.nativeOrder())
    private val cholBuf = ByteBuffer.allocateDirect(IN_H * IN_W * 3 * 4).order(ByteOrder.nativeOrder())
    private val kptsBuf = ByteBuffer.allocateDirect(MAX_KPTS * 2 * 4).order(ByteOrder.nativeOrder())
    private val descBuf = ByteBuffer.allocateDirect(MAX_KPTS * DESC_DIM * 4).order(ByteOrder.nativeOrder())
    private val lgOutBuf = ByteBuffer.allocateDirect((MAX_KPTS + 1) * (MAX_KPTS + 1) * 4).order(ByteOrder.nativeOrder())

    private val alikedImgIdx: Int
    private val alikedKptsIdx: Int
    private val lgK0Idx: Int
    private val lgK1Idx: Int
    private val lgD0Idx: Int
    private val lgD1Idx: Int

    init {
        // Deterministic RaCo output mapping: TF2 alphabetical dict keys
        // cholesky -> Identity (C=3), ranker -> Identity_1 (C=1), raw_score -> Identity_2 (C=1)
        var cIdx = -1
        val ones = mutableListOf<Pair<String, Int>>()
        for (i in 0 until racoItp.outputTensorCount) {
            val t = racoItp.getOutputTensor(i)
            val shp = t.shape()
            if (shp.size == 4 && shp[3] == 3) cIdx = i
            else ones.add(t.name() to i)
        }
        ones.sortBy { it.first }
        check(cIdx >= 0 && ones.size == 2) { "Unexpected RaCo outputs: chol=$cIdx ones=$ones" }
        racoCholIdx = cIdx
        racoRankIdx = ones[0].second
        racoRawIdx = ones[1].second

        var ai = 0; var ak = 1
        for (i in 0 until alikedItp.inputTensorCount) {
            val shp = alikedItp.getInputTensor(i).shape()
            if (shp.size == 4) ai = i else ak = i
        }
        alikedImgIdx = ai; alikedKptsIdx = ak

        var k0 = 0; var k1 = 1; var d0 = 2; var d1 = 3
        for (i in 0 until lgItp.inputTensorCount) {
            val nm = lgItp.getInputTensor(i).name().lowercase()
            when {
                "kpts0" in nm -> k0 = i
                "kpts1" in nm -> k1 = i
                "desc0" in nm -> d0 = i
                "desc1" in nm -> d1 = i
            }
        }
        lgK0Idx = k0; lgK1Idx = k1; lgD0Idx = d0; lgD1Idx = d1
    }

    fun extract(bitmap: Bitmap): RaCoFeatures {
        val scaled = if (bitmap.width == IN_W && bitmap.height == IN_H) bitmap
        else Bitmap.createScaledBitmap(bitmap, IN_W, IN_H, true)
        val pixels = IntArray(IN_W * IN_H)
        scaled.getPixels(pixels, 0, IN_W, 0, 0, IN_W, IN_H)
        imgBuf.rewind()
        val inv255 = 1f / 255f
        for (px in pixels) {
            imgBuf.putFloat(Color.red(px) * inv255)
            imgBuf.putFloat(Color.green(px) * inv255)
            imgBuf.putFloat(Color.blue(px) * inv255)
        }
        imgBuf.rewind()
        if (scaled !== bitmap) scaled.recycle()

        rawBuf.rewind(); rankBuf.rewind(); cholBuf.rewind()
        val rOut = mapOf(racoCholIdx to cholBuf, racoRankIdx to rankBuf, racoRawIdx to rawBuf)
        racoItp.runForMultipleInputsOutputs(arrayOf(imgBuf), rOut)

        rawBuf.rewind(); rankBuf.rewind(); cholBuf.rewind()
        val rawArr = FloatArray(IN_H * IN_W)
        val rankArr = FloatArray(IN_H * IN_W)
        val cholArr = FloatArray(IN_H * IN_W * 3)
        rawBuf.asFloatBuffer().get(rawArr)
        rankBuf.asFloatBuffer().get(rankArr)
        cholBuf.asFloatBuffer().get(cholArr)

        val (kptsXy, cov4) = racoPostprocess(rawArr, rankArr, cholArr, IN_H, IN_W, MAX_KPTS)
        val trace = FloatArray(MAX_KPTS) { i -> cov4[i * 4] + cov4[i * 4 + 3] }

        imgBuf.rewind()
        kptsBuf.rewind()
        kptsBuf.asFloatBuffer().put(kptsXy)
        kptsBuf.rewind()
        descBuf.rewind()
        val alInputs = Array<Any>(2) { Unit }
        alInputs[alikedImgIdx] = imgBuf
        alInputs[alikedKptsIdx] = kptsBuf
        alikedItp.runForMultipleInputsOutputs(alInputs, mapOf(0 to descBuf))

        descBuf.rewind()
        val descArr = FloatArray(MAX_KPTS * DESC_DIM)
        descBuf.asFloatBuffer().get(descArr)

        return RaCoFeatures(
            keypointsXy = kptsXy,
            covTrace = trace,
            covMatrices = cov4,
            descriptors = descArr,
            count = MAX_KPTS,
        )
    }

    fun match(fa: RaCoFeatures, fb: RaCoFeatures, filterThreshold: Float = 0.1f): MatchPairResult {
        val k0n = normalizeKeypoints(fa.keypointsXy, MAX_KPTS, IN_H, IN_W)
        val k1n = normalizeKeypoints(fb.keypointsXy, MAX_KPTS, IN_H, IN_W)
        val bk0 = ByteBuffer.allocateDirect(k0n.size * 4).order(ByteOrder.nativeOrder()).apply {
            asFloatBuffer().put(k0n); rewind()
        }
        val bk1 = ByteBuffer.allocateDirect(k1n.size * 4).order(ByteOrder.nativeOrder()).apply {
            asFloatBuffer().put(k1n); rewind()
        }
        val bd0 = ByteBuffer.allocateDirect(fa.descriptors.size * 4).order(ByteOrder.nativeOrder()).apply {
            asFloatBuffer().put(fa.descriptors); rewind()
        }
        val bd1 = ByteBuffer.allocateDirect(fb.descriptors.size * 4).order(ByteOrder.nativeOrder()).apply {
            asFloatBuffer().put(fb.descriptors); rewind()
        }
        lgOutBuf.rewind()
        val lgIn = Array<Any>(4) { Unit }
        lgIn[lgK0Idx] = bk0
        lgIn[lgK1Idx] = bk1
        lgIn[lgD0Idx] = bd0
        lgIn[lgD1Idx] = bd1
        lgItp.runForMultipleInputsOutputs(lgIn, mapOf(0 to lgOutBuf))

        lgOutBuf.rewind()
        val la = FloatArray((MAX_KPTS + 1) * (MAX_KPTS + 1))
        lgOutBuf.asFloatBuffer().get(la)
        return lightGluePostprocess(la, fa, fb, MAX_KPTS, filterThreshold)
    }

    override fun close() {
        racoItp.close()
        alikedItp.close()
        lgItp.close()
    }
}
