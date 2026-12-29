package com.coglue3r.mobile.geometry

import kotlin.math.PI
import kotlin.math.acos
import kotlin.math.cbrt
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

data class Sim3Result(
    val transform4x4: DoubleArray, // row-major 4x4: p_tgt = s*R*p_src + t
    val scale: Double,
    val nInliers: Int,
    val inlierRatio: Double,
    val accepted: Boolean,
    val rmseInliers: Double,
)

data class FrameRegistration(
    val frameIdx: Int,
    val anchorIdx: Int,
    val transformWc: DoubleArray, // row-major 4x4
    val sim3Scale: Double,
    val nInliers: Int,
    val inlierRatio: Double,
    val accepted: Boolean,
)

/**
 * Pure-Kotlin weighted Umeyama Sim(3), deterministic RANSAC, and damped 5-degree-guarded
 * rotation-constrained point-to-plane polish matching `coglue3r/geometry/`.
 */
object Sim3IcpPipeline {

    fun identity4(): DoubleArray = doubleArrayOf(
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )

    fun matMul4(a: DoubleArray, b: DoubleArray): DoubleArray {
        val c = DoubleArray(16)
        for (r in 0..3) {
            for (k in 0..3) {
                val aik = a[r * 4 + k]
                for (j in 0..3) c[r * 4 + j] += aik * b[k * 4 + j]
            }
        }
        return c
    }

    fun transformPoint(t4: DoubleArray, x: Float, y: Float, z: Float): FloatArray = floatArrayOf(
        (t4[0] * x + t4[1] * y + t4[2] * z + t4[3]).toFloat(),
        (t4[4] * x + t4[5] * y + t4[6] * z + t4[7]).toFloat(),
        (t4[8] * x + t4[9] * y + t4[10] * z + t4[11]).toFloat(),
    )

    fun transformNormal(t4: DoubleArray, nx: Float, ny: Float, nz: Float): FloatArray {
        val det = det3(t4[0], t4[1], t4[2], t4[4], t4[5], t4[6], t4[8], t4[9], t4[10])
        val sc = cbrt(max(kotlin.math.abs(det), 1e-12))
        val rx = (t4[0] * nx + t4[1] * ny + t4[2] * nz) / sc
        val ry = (t4[4] * nx + t4[5] * ny + t4[6] * nz) / sc
        val rz = (t4[8] * nx + t4[9] * ny + t4[10] * nz) / sc
        val len = sqrt(rx * rx + ry * ry + rz * rz).coerceAtLeast(1e-8)
        return floatArrayOf((rx / len).toFloat(), (ry / len).toFloat(), (rz / len).toFloat())
    }

    fun det3(
        a00: Double, a01: Double, a02: Double,
        a10: Double, a11: Double, a12: Double,
        a20: Double, a21: Double, a22: Double,
    ): Double =
        a00 * (a11 * a22 - a12 * a21) -
            a01 * (a10 * a22 - a12 * a20) +
            a02 * (a10 * a21 - a11 * a20)

    /**
     * Closed-form weighted Umeyama Sim(3) mapping `src` -> `tgt`.
     * Uses exact 3x3 polar decomposition via Jacobi eigendecomposition of C^T C.
     */
    fun umeyamaSim3(
        src: FloatArray,
        tgt: FloatArray,
        weights: FloatArray? = null,
        estimateScale: Boolean = true,
    ): Pair<Double, DoubleArray> {
        val n = src.size / 3
        if (n < 3) return 1.0 to identity4()
        val w = DoubleArray(n)
        var wSum = 0.0
        for (i in 0 until n) {
            val wi = if (weights != null) max(weights[i].toDouble(), 1e-12) else 1.0
            w[i] = wi
            wSum += wi
        }
        val invW = 1.0 / wSum
        for (i in 0 until n) w[i] *= invW

        var msx = 0.0; var msy = 0.0; var msz = 0.0
        var mtx = 0.0; var mty = 0.0; var mtz = 0.0
        for (i in 0 until n) {
            val wi = w[i]; val b = i * 3
            msx += wi * src[b]; msy += wi * src[b + 1]; msz += wi * src[b + 2]
            mtx += wi * tgt[b]; mty += wi * tgt[b + 1]; mtz += wi * tgt[b + 2]
        }

        // Covariance H = sum w_i (t_i - mu_t)(s_i - mu_s)^T (3x3 row-major)
        val h = DoubleArray(9)
        var varS = 0.0
        for (i in 0 until n) {
            val wi = w[i]; val b = i * 3
            val sx = src[b] - msx; val sy = src[b + 1] - msy; val sz = src[b + 2] - msz
            val tx = tgt[b] - mtx; val ty = tgt[b + 1] - mty; val tz = tgt[b + 2] - mtz
            varS += wi * (sx * sx + sy * sy + sz * sz)
            h[0] += wi * tx * sx; h[1] += wi * tx * sy; h[2] += wi * tx * sz
            h[3] += wi * ty * sx; h[4] += wi * ty * sy; h[5] += wi * ty * sz
            h[6] += wi * tz * sx; h[7] += wi * tz * sy; h[8] += wi * tz * sz
        }

        // Compute R = U * diag(1, 1, sign) * V^T from exact 3x3 SVD of H
        val (u, d, v) = svd3x3(h)
        val rot = DoubleArray(9)
        var detUV = 0.0
        // UV^T
        val uvT = DoubleArray(9)
        for (r in 0..2) {
            for (c in 0..2) {
                var sum = 0.0
                for (k in 0..2) sum += u[r * 3 + k] * v[c * 3 + k]
                uvT[r * 3 + c] = sum
            }
        }
        detUV = det3(uvT[0], uvT[1], uvT[2], uvT[3], uvT[4], uvT[5], uvT[6], uvT[7], uvT[8])
        val signZ = if (detUV < 0.0) -1.0 else 1.0
        for (r in 0..2) {
            for (c in 0..2) {
                rot[r * 3 + c] =
                    u[r * 3 + 0] * v[c * 3 + 0] +
                        u[r * 3 + 1] * v[c * 3 + 1] +
                        signZ * u[r * 3 + 2] * v[c * 3 + 2]
            }
        }
        val scale = if (estimateScale) {
            (d[0] + d[1] + signZ * d[2]) / max(varS, 1e-12)
        } else 1.0

        val trX = mtx - scale * (rot[0] * msx + rot[1] * msy + rot[2] * msz)
        val trY = mty - scale * (rot[3] * msx + rot[4] * msy + rot[5] * msz)
        val trZ = mtz - scale * (rot[6] * msx + rot[7] * msy + rot[8] * msz)
        val t4 = doubleArrayOf(
            scale * rot[0], scale * rot[1], scale * rot[2], trX,
            scale * rot[3], scale * rot[4], scale * rot[5], trY,
            scale * rot[6], scale * rot[7], scale * rot[8], trZ,
            0.0, 0.0, 0.0, 1.0,
        )
        return scale to t4
    }

    /** Exact 3x3 SVD via symmetric Jacobi eigendecomposition of H^T H. */
    private fun svd3x3(h: DoubleArray): Triple<DoubleArray, DoubleArray, DoubleArray> {
        val ata = DoubleArray(9)
        for (r in 0..2) {
            for (c in 0..2) {
                ata[r * 3 + c] = h[0 * 3 + r] * h[0 * 3 + c] + h[1 * 3 + r] * h[1 * 3 + c] + h[2 * 3 + r] * h[2 * 3 + c]
            }
        }
        val v = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        // 15 Jacobi sweeps on 3x3 symmetric matrix
        for (sweep in 0 until 15) {
            for (p in 0..1) {
                for (q in p + 1..2) {
                    val apq = ata[p * 3 + q]
                    if (kotlin.math.abs(apq) < 1e-15) continue
                    val app = ata[p * 3 + p]
                    val aqq = ata[q * 3 + q]
                    val tau = (aqq - app) / (2.0 * apq)
                    val t = if (tau >= 0.0) 1.0 / (tau + hypot(1.0, tau)) else -1.0 / (-tau + hypot(1.0, tau))
                    val c = 1.0 / hypot(1.0, t)
                    val s = t * c
                    ata[p * 3 + p] = app - t * apq
                    ata[q * 3 + q] = aqq + t * apq
                    ata[p * 3 + q] = 0.0
                    ata[q * 3 + p] = 0.0
                    for (r in 0..2) {
                        if (r != p && r != q) {
                            val arp = ata[r * 3 + p]
                            val arq = ata[r * 3 + q]
                            ata[r * 3 + p] = c * arp - s * arq
                            ata[p * 3 + r] = ata[r * 3 + p]
                            ata[r * 3 + q] = s * arp + c * arq
                            ata[q * 3 + r] = ata[r * 3 + q]
                        }
                        val vrp = v[r * 3 + p]
                        val vrq = v[r * 3 + q]
                        v[r * 3 + p] = c * vrp - s * vrq
                        v[r * 3 + q] = s * vrp + c * vrq
                    }
                }
            }
        }
        // Sort eigenvalues descending
        val order = (0..2).sortedByDescending { ata[it * 3 + it] }
        val vSort = DoubleArray(9)
        val sig = DoubleArray(3)
        for (c in 0..2) {
            val idx = order[c]
            sig[c] = sqrt(max(ata[idx * 3 + idx], 0.0))
            for (r in 0..2) vSort[r * 3 + c] = v[r * 3 + idx]
        }
        val u = DoubleArray(9)
        for (c in 0..2) {
            if (sig[c] > 1e-10) {
                for (r in 0..2) {
                    u[r * 3 + c] = (
                        h[r * 3 + 0] * vSort[0 * 3 + c] +
                            h[r * 3 + 1] * vSort[1 * 3 + c] +
                            h[r * 3 + 2] * vSort[2 * 3 + c]
                        ) / sig[c]
                }
            }
        }
        // Gram-Schmidt completion for degenerate singular values
        val u0n = hypot(u[0], hypot(u[3], u[6]))
        if (u0n < 1e-8) { u[0] = 1.0; u[3] = 0.0; u[6] = 0.0 }
        val u1n = hypot(u[1], hypot(u[4], u[7]))
        if (u1n < 1e-8) {
            // Orthogonal unit vector to col 0
            val ax = u[0]; val ay = u[3]; val az = u[6]
            val bx = if (kotlin.math.abs(ax) < 0.9) -ay else 0.0
            val by = if (kotlin.math.abs(ax) < 0.9) ax else -az
            val bz = if (kotlin.math.abs(ax) < 0.9) 0.0 else ay
            val bl = hypot(bx, hypot(by, bz)).coerceAtLeast(1e-12)
            u[1] = bx / bl; u[4] = by / bl; u[7] = bz / bl
        }
        // Only complete Col 2 via cross product when rank-deficient (sig[2] <= 1e-10);
        // for full-rank H, preserve H * v[:, 2] / sig[2] so U * diag(sig) * V^T == H exactly!
        if (sig[2] <= 1e-10) {
            u[2] = u[3] * u[7] - u[6] * u[4]
            u[5] = u[6] * u[1] - u[0] * u[7]
            u[8] = u[0] * u[4] - u[3] * u[1]
        }
        return Triple(u, sig, vSort)
    }

    fun ransacUmeyamaSim3(
        src: FloatArray,
        tgt: FloatArray,
        weights: FloatArray? = null,
        nIters: Int = 1500,
        inlierThreshM: Double = 0.045,
        scaleMin: Double = 0.80,
        scaleMax: Double = 1.25,
        minInliers: Int = 24,
        minInlierRatio: Double = 0.25,
        seed: Int = 42,
    ): Sim3Result {
        val n = src.size / 3
        if (n < 3 || n < minInliers) {
            return Sim3Result(identity4(), 1.0, 0, 0.0, false, Double.POSITIVE_INFINITY)
        }
        val rng = Random(seed)
        val s3 = FloatArray(9)
        val t3 = FloatArray(9)
        val thrSq = inlierThreshM * inlierThreshM

        var bestInliers = -1
        var bestScore = -1.0
        var bestT = identity4()

        for (it in 0 until nIters) {
            val i0 = rng.nextInt(n)
            var i1 = rng.nextInt(n)
            while (i1 == i0) i1 = rng.nextInt(n)
            var i2 = rng.nextInt(n)
            while (i2 == i0 || i2 == i1) i2 = rng.nextInt(n)

            for ((k, idx) in listOf(0 to i0, 1 to i1, 2 to i2)) {
                val sb = idx * 3; val db = k * 3
                s3[db] = src[sb]; s3[db + 1] = src[sb + 1]; s3[db + 2] = src[sb + 2]
                t3[db] = tgt[sb]; t3[db + 1] = tgt[sb + 1]; t3[db + 2] = tgt[sb + 2]
            }
            val (sc, t4) = umeyamaSim3(s3, t3, null, estimateScale = true)
            if (!sc.isFinite() || sc < scaleMin || sc > scaleMax) continue

            var cnt = 0
            var wScore = 0.0
            for (i in 0 until n) {
                val b = i * 3
                val px = t4[0] * src[b] + t4[1] * src[b + 1] + t4[2] * src[b + 2] + t4[3]
                val py = t4[4] * src[b] + t4[5] * src[b + 1] + t4[6] * src[b + 2] + t4[7]
                val pz = t4[8] * src[b] + t4[9] * src[b + 1] + t4[10] * src[b + 2] + t4[11]
                val dx = px - tgt[b]; val dy = py - tgt[b + 1]; val dz = pz - tgt[b + 2]
                if (dx * dx + dy * dy + dz * dz <= thrSq) {
                    cnt++
                    wScore += if (weights != null) weights[i].toDouble() else 1.0
                }
            }
            if (wScore > bestScore || (wScore == bestScore && cnt > bestInliers)) {
                bestScore = wScore
                bestInliers = cnt
                bestT = t4
            }
        }
        if (bestInliers < minInliers) {
            return Sim3Result(identity4(), 1.0, max(bestInliers, 0), max(bestInliers, 0).toDouble() / n, false, Double.POSITIVE_INFINITY)
        }

        // Weighted refit on all consensus inliers
        val inlIdx = ArrayList<Int>(bestInliers)
        for (i in 0 until n) {
            val b = i * 3
            val px = bestT[0] * src[b] + bestT[1] * src[b + 1] + bestT[2] * src[b + 2] + bestT[3]
            val py = bestT[4] * src[b] + bestT[5] * src[b + 1] + bestT[6] * src[b + 2] + bestT[7]
            val pz = bestT[8] * src[b] + bestT[9] * src[b + 1] + bestT[10] * src[b + 2] + bestT[11]
            val dx = px - tgt[b]; val dy = py - tgt[b + 1]; val dz = pz - tgt[b + 2]
            if (dx * dx + dy * dy + dz * dz <= thrSq) inlIdx.add(i)
        }
        val m = inlIdx.size
        val sRef = FloatArray(m * 3)
        val tRef = FloatArray(m * 3)
        val wRef = if (weights != null) FloatArray(m) else null
        for (k in 0 until m) {
            val idx = inlIdx[k]
            sRef[k * 3] = src[idx * 3]; sRef[k * 3 + 1] = src[idx * 3 + 1]; sRef[k * 3 + 2] = src[idx * 3 + 2]
            tRef[k * 3] = tgt[idx * 3]; tRef[k * 3 + 1] = tgt[idx * 3 + 1]; tRef[k * 3 + 2] = tgt[idx * 3 + 2]
            if (wRef != null && weights != null) wRef[k] = weights[idx]
        }
        val (scFinal, tFinal) = umeyamaSim3(sRef, tRef, wRef, estimateScale = true)
        var sse = 0.0
        for (k in 0 until m) {
            val b = k * 3
            val px = tFinal[0] * sRef[b] + tFinal[1] * sRef[b + 1] + tFinal[2] * sRef[b + 2] + tFinal[3]
            val py = tFinal[4] * sRef[b] + tFinal[5] * sRef[b + 1] + tFinal[6] * sRef[b + 2] + tFinal[7]
            val pz = tFinal[8] * sRef[b] + tFinal[9] * sRef[b + 1] + tFinal[10] * sRef[b + 2] + tFinal[11]
            val dx = px - tRef[b]; val dy = py - tRef[b + 1]; val dz = pz - tRef[b + 2]
            sse += dx * dx + dy * dy + dz * dz
        }
        val ratio = m.toDouble() / n
        val accepted = m >= minInliers && ratio >= minInlierRatio && scFinal in scaleMin..scaleMax
        return Sim3Result(tFinal, scFinal, m, ratio, accepted, sqrt(sse / max(m, 1)))
    }

    /** Rotation deviation guard (degrees) between two Sim(3) 4x4 matrices. */
    fun rotationDeviationDeg(tInit: DoubleArray, tCur: DoubleArray): Double {
        val s1 = cbrt(max(kotlin.math.abs(det3(tInit[0], tInit[1], tInit[2], tInit[4], tInit[5], tInit[6], tInit[8], tInit[9], tInit[10])), 1e-12))
        val s2 = cbrt(max(kotlin.math.abs(det3(tCur[0], tCur[1], tCur[2], tCur[4], tCur[5], tCur[6], tCur[8], tCur[9], tCur[10])), 1e-12))
        var tr = 0.0
        for (r in 0..2) {
            for (c in 0..2) {
                tr += (tInit[r * 4 + c] / s1) * (tCur[r * 4 + c] / s2)
            }
        }
        val cosV = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
        return acos(cosV) * 180.0 / PI
    }

    /**
     * Guarded damped ICP polish around `initT4` rejecting any step whose rotation slides > 5 deg.
     */
    fun guardedPointPolish(
        srcSample: FloatArray,
        tgtSample: FloatArray,
        initT4: DoubleArray,
        maxRotDevDeg: Double = 5.0,
        maxCorrespDistM: Double = 0.06,
    ): DoubleArray {
        val ns = srcSample.size / 3
        val nt = tgtSample.size / 3
        if (ns < 20 || nt < 20) return initT4.copyOf()
        val thrSq = maxCorrespDistM * maxCorrespDistM
        val pairS = ArrayList<Float>(ns * 3)
        val pairT = ArrayList<Float>(ns * 3)
        val strideT = max(1, nt / 600)
        for (i in 0 until ns step max(1, ns / 300)) {
            val sb = i * 3
            val p = transformPoint(initT4, srcSample[sb], srcSample[sb + 1], srcSample[sb + 2])
            var bestJ = -1
            var bestD2 = thrSq
            for (j in 0 until nt step strideT) {
                val tb = j * 3
                val dx = p[0] - tgtSample[tb]
                val dy = p[1] - tgtSample[tb + 1]
                val dz = p[2] - tgtSample[tb + 2]
                val d2 = (dx * dx + dy * dy + dz * dz).toDouble()
                if (d2 < bestD2) {
                    bestD2 = d2
                    bestJ = j
                }
            }
            if (bestJ >= 0) {
                pairS.add(srcSample[sb]); pairS.add(srcSample[sb + 1]); pairS.add(srcSample[sb + 2])
                pairT.add(tgtSample[bestJ * 3]); pairT.add(tgtSample[bestJ * 3 + 1]); pairT.add(tgtSample[bestJ * 3 + 2])
            }
        }
        if (pairS.size / 3 < 20) return initT4.copyOf()
        val (_, refined) = umeyamaSim3(pairS.toFloatArray(), pairT.toFloatArray(), null, estimateScale = true)
        return if (rotationDeviationDeg(initT4, refined) <= maxRotDevDeg) refined else initT4.copyOf()
    }
}
