package com.coglue3r.mobile

import com.coglue3r.mobile.geometry.Sim3IcpPipeline
import com.coglue3r.mobile.inference.RaCoFeatures
import com.coglue3r.mobile.inference.RaCoLightGlueLiteRT
import com.coglue3r.mobile.io.DiskMasterStore
import com.coglue3r.mobile.io.MetricGlbExporter
import com.coglue3r.mobile.io.MetricPlyExporter
import com.coglue3r.mobile.io.PointCloudData
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.random.Random

class CoGlue3RCoreTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun umeyamaSim3RansacRecoversTransformWithOutliers() {
        val rng = Random(7)
        val n = 120
        val src = FloatArray(n * 3)
        val tgt = FloatArray(n * 3)
        val angle = Math.toRadians(18.0)
        val c = cos(angle); val s = sin(angle)
        val scGt = 1.12
        val tx = 0.35; val ty = -0.22; val tz = 0.48
        for (i in 0 until n) {
            val x = (rng.nextDouble() * 2.0 - 1.0).toFloat()
            val y = (rng.nextDouble() * 2.0 - 1.0).toFloat()
            val z = (rng.nextDouble() * 2.0 - 1.0).toFloat()
            src[i * 3] = x; src[i * 3 + 1] = y; src[i * 3 + 2] = z
            val ox = if (i < 24) (rng.nextDouble() * 4.0 - 2.0) else 0.0
            val oy = if (i < 24) (rng.nextDouble() * 4.0 - 2.0) else 0.0
            val oz = if (i < 24) (rng.nextDouble() * 4.0 - 2.0) else 0.0
            tgt[i * 3] = (scGt * (c * x - s * y) + tx + ox).toFloat()
            tgt[i * 3 + 1] = (scGt * (s * x + c * y) + ty + oy).toFloat()
            tgt[i * 3 + 2] = (scGt * z + tz + oz).toFloat()
        }
        val res = Sim3IcpPipeline.ransacUmeyamaSim3(
            src, tgt,
            nIters = 800,
            inlierThreshM = 0.04,
            scaleMin = 0.80,
            scaleMax = 1.25,
            minInliers = 70,
            minInlierRatio = 0.60,
            seed = 0,
        )
        assertTrue(
            "accepted=${res.accepted} inl=${res.nInliers} ratio=${res.inlierRatio} sc=${res.scale} rmse=${res.rmseInliers}",
            res.accepted,
        )
        assertEquals(scGt, res.scale, 1e-3)
        assertEquals(tx, res.transform4x4[3], 1e-3)
        assertEquals(ty, res.transform4x4[7], 1e-3)
        assertEquals(tz, res.transform4x4[11], 1e-3)
    }

    @Test
    fun racoPostprocessSpdCovarianceAndSubpixelOffset() {
        val h = 16; val w = 20
        val raw = FloatArray(h * w)
        raw[6 * w + 8] = 6.0f
        raw[6 * w + 9] = 5.5f
        val rank = FloatArray(h * w) { 0.8f }
        val chol = FloatArray(h * w * 3)
        for (i in 0 until h * w) {
            chol[i * 3] = 2.0f     // L11
            chol[i * 3 + 1] = 0.5f // L21
            chol[i * 3 + 2] = 1.5f // L22
        }
        val (kpts, cov4) = RaCoLightGlueLiteRT.racoPostprocess(raw, rank, chol, h, w, maxKpts = 4)
        // Peak at (8, 6) shifts +x toward (9, 6), plus +0.5 offset convention
        assertTrue(kpts[0] > 8.5f && kpts[0] < 9.1f)
        assertEquals(6.5f, kpts[1], 1e-4f)
        // Sigma = L L^T = [[4.0, 1.0], [1.0, 2.5]]
        assertEquals(4.0f, cov4[0], 1e-5f)
        assertEquals(1.0f, cov4[1], 1e-5f)
        assertEquals(1.0f, cov4[2], 1e-5f)
        assertEquals(2.5f, cov4[3], 1e-5f)
    }

    @Test
    fun lightGluePostprocessMutualMatchesAndCovarianceWeights() {
        val n = 4
        val stride = n + 1
        val logA = FloatArray(stride * stride) { -10f }
        logA[0 * stride + 2] = -0.2f // 0 <-> 2 strong
        logA[1 * stride + 0] = -0.1f // 1 <-> 0 strong
        logA[2 * stride + 3] = -5.0f // below threshold 0.1
        val fa = RaCoFeatures(
            keypointsXy = floatArrayOf(10f, 20f, 30f, 40f, 50f, 60f, 70f, 80f),
            covTrace = floatArrayOf(1f, 3f, 2f, 2f),
            covMatrices = FloatArray(n * 4),
            descriptors = FloatArray(n * 128),
            count = n,
        )
        val fb = RaCoFeatures(
            keypointsXy = floatArrayOf(11f, 21f, 31f, 41f, 51f, 61f, 71f, 81f),
            covTrace = floatArrayOf(1f, 2f, 3f, 2f),
            covMatrices = FloatArray(n * 4),
            descriptors = FloatArray(n * 128),
            count = n,
        )
        val mr = RaCoLightGlueLiteRT.lightGluePostprocess(logA, fa, fb, n = n, filterThreshold = 0.1f)
        assertEquals(2, mr.count)
        assertEquals(10f, mr.ptsA[0], 1e-5f)
        assertEquals(51f, mr.ptsB[0], 1e-5f)
        assertTrue(mr.weights[0] > 0f && mr.weights[1] > 0f)
    }

    @Test
    fun diskMasterPlyAndGlbBinaryExportsAreExact() {
        val store = DiskMasterStore(tmp.newFolder("master"), reset = true)
        val xyz = floatArrayOf(0f, 0f, 1f, 0.5f, -0.2f, 1.5f, -0.4f, 0.3f, 2.0f)
        val rgb = byteArrayOf(255.toByte(), 0, 0, 0, 255.toByte(), 0, 0, 0, 255.toByte())
        val nrm = floatArrayOf(0f, 0f, -1f, 0f, 0f, -1f, 0f, 0f, -1f)
        assertEquals(3, store.appendFrame(0, xyz, rgb, nrm))
        val audit = store.audit()
        assertTrue(audit.bytesExactMatch)
        assertEquals(3L * 29L, audit.totalBytes)
        assertEquals(64, audit.sha256XyzHex.length)

        val vox = store.readVoxelized(voxelM = 0.01f)
        assertEquals(3, vox.count)

        val ply = MetricPlyExporter.exportToBytes(vox)
        val plyStr = ply.toString(Charsets.US_ASCII)
        val hdrEnd = plyStr.indexOf("end_header\n") + "end_header\n".length
        assertTrue(plyStr.startsWith("ply\nformat binary_little_endian 1.0\n"))
        assertTrue("element vertex 3" in plyStr)
        assertEquals(hdrEnd + 3 * 27, ply.size)

        val glb = MetricGlbExporter.exportToBytes(vox)
        val bb = ByteBuffer.wrap(glb).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(0x46546C67, bb.getInt(0)) // "glTF"
        assertEquals(2, bb.getInt(4))
        assertEquals(glb.size, bb.getInt(8))
        val jsonLen = bb.getInt(12)
        assertEquals(0x4E4F534A, bb.getInt(16)) // "JSON"
        assertEquals(0, jsonLen % 4)
        val jsonTxt = String(glb, 20, jsonLen, Charsets.UTF_8)
        assertTrue(""""units":"meters"""" in jsonTxt)
        assertTrue(""""KHR_materials_unlit"""" in jsonTxt)
        assertEquals(0x004E4942, bb.getInt(20 + jsonLen + 4)) // "BIN\0"
        assertTrue(abs(bb.getFloat(20 + jsonLen + 8 + 8) - 1.0f) < 1e-5f || bb.getFloat(20 + jsonLen + 8 + 8) > 0.5f)
    }
}
