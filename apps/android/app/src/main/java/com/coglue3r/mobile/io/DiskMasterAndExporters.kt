package com.coglue3r.mobile.io

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.floor
import kotlin.math.pow
import kotlin.math.roundToInt

data class DiskMasterAudit(
    val totalPoints: Long,
    val totalBytes: Long,
    val expectedBytes: Long,
    val bytesExactMatch: Boolean,
    val sha256XyzHex: String,
)

data class PointCloudData(
    val xyz: FloatArray,
    val rgb: ByteArray,
    val nrm: FloatArray,
) {
    val count: Int get() = xyz.size / 3
}

/**
 * Append-only O(1)-RAM binary disk master matching `coglue3r/io/disk_master.py`:
 *   master_xyz.f32 (12 B/pt), master_rgb.u8 (3 B/pt), master_nrm.f32 (12 B/pt), frame_id.u16 (2 B/pt).
 */
class DiskMasterStore(private val storeDir: File, reset: Boolean = true) {
    val xyzFile = File(storeDir, "master_xyz.f32")
    val rgbFile = File(storeDir, "master_rgb.u8")
    val nrmFile = File(storeDir, "master_nrm.f32")
    val fidFile = File(storeDir, "frame_id.u16")
    var totalPoints: Long = 0L
        private set

    init {
        storeDir.mkdirs()
        if (reset) {
            for (f in listOf(xyzFile, rgbFile, nrmFile, fidFile)) {
                if (f.exists()) f.delete()
                f.createNewFile()
            }
            totalPoints = 0L
        }
    }

    fun appendFrame(frameIdx: Int, xyz: FloatArray, rgb: ByteArray, nrm: FloatArray): Int {
        val n = xyz.size / 3
        if (n == 0) return 0
        val xyzBuf = ByteBuffer.allocate(n * 12).order(ByteOrder.LITTLE_ENDIAN)
        for (v in xyz) xyzBuf.putFloat(v)
        val nrmBuf = ByteBuffer.allocate(n * 12).order(ByteOrder.LITTLE_ENDIAN)
        for (v in nrm) nrmBuf.putFloat(v)
        val fidBuf = ByteBuffer.allocate(n * 2).order(ByteOrder.LITTLE_ENDIAN)
        val fidShort = frameIdx.toShort()
        repeat(n) { fidBuf.putShort(fidShort) }

        FileOutputStream(xyzFile, true).use { it.write(xyzBuf.array()) }
        FileOutputStream(rgbFile, true).use { it.write(rgb, 0, n * 3) }
        FileOutputStream(nrmFile, true).use { it.write(nrmBuf.array()) }
        FileOutputStream(fidFile, true).use { it.write(fidBuf.array()) }
        totalPoints += n
        return n
    }

    fun audit(): DiskMasterAudit {
        val actual = xyzFile.length() + rgbFile.length() + nrmFile.length() + fidFile.length()
        val expected = totalPoints * 29L
        val md = MessageDigest.getInstance("SHA-256")
        FileInputStream(xyzFile).use { fis ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val r = fis.read(buf)
                if (r < 0) break
                md.update(buf, 0, r)
            }
        }
        val hex = md.digest().joinToString("") { "%02x".format(it) }
        return DiskMasterAudit(totalPoints, actual, expected, actual == expected, hex)
    }

    fun readVoxelized(voxelM: Float = 0.012f): PointCloudData {
        val n = totalPoints.toInt()
        if (n == 0) return PointCloudData(FloatArray(0), ByteArray(0), FloatArray(0))
        val xyzRaw = ByteBuffer.wrap(xyzFile.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val nrmRaw = ByteBuffer.wrap(nrmFile.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        val rgbRaw = rgbFile.readBytes()

        val invVox = 1.0 / voxelM.toDouble()
        val seen = HashSet<Long>(minOf(n, 250_000))
        val outX = ArrayList<Float>(minOf(n * 3, 750_000))
        val outR = ArrayList<Byte>(minOf(n * 3, 750_000))
        val outN = ArrayList<Float>(minOf(n * 3, 750_000))

        for (i in 0 until n) {
            val x = xyzRaw.getFloat(i * 12)
            val y = xyzRaw.getFloat(i * 12 + 4)
            val z = xyzRaw.getFloat(i * 12 + 8)
            val qx = (floor(x * invVox).toLong() + (1L shl 20)) and 0x1FFFFFL
            val qy = (floor(y * invVox).toLong() + (1L shl 20)) and 0x1FFFFFL
            val qz = (floor(z * invVox).toLong() + (1L shl 20)) and 0x1FFFFFL
            val key = (qx shl 42) or (qy shl 21) or qz
            if (seen.add(key)) {
                outX.add(x); outX.add(y); outX.add(z)
                outR.add(rgbRaw[i * 3]); outR.add(rgbRaw[i * 3 + 1]); outR.add(rgbRaw[i * 3 + 2])
                outN.add(nrmRaw.getFloat(i * 12))
                outN.add(nrmRaw.getFloat(i * 12 + 4))
                outN.add(nrmRaw.getFloat(i * 12 + 8))
            }
        }
        return PointCloudData(outX.toFloatArray(), outR.toByteArray(), outN.toFloatArray())
    }
}

/**
 * Standards-compliant binary little-endian `.ply` exporter (1 unit = 1 meter).
 */
object MetricPlyExporter {
    fun exportToBytes(
        cloud: PointCloudData,
        comment: String = "CoGlue3R metric point cloud (1 unit = 1 meter)",
    ): ByteArray {
        val n = cloud.count
        val header = buildString {
            append("ply\n")
            append("format binary_little_endian 1.0\n")
            append("comment ").append(comment).append('\n')
            append("element vertex ").append(n).append('\n')
            append("property float x\n")
            append("property float y\n")
            append("property float z\n")
            append("property float nx\n")
            append("property float ny\n")
            append("property float nz\n")
            append("property uchar red\n")
            append("property uchar green\n")
            append("property uchar blue\n")
            append("end_header\n")
        }.encodeToByteArray()

        val out = ByteArray(header.size + n * 27)
        header.copyInto(out, 0)
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        var off = header.size
        for (i in 0 until n) {
            val b3 = i * 3
            bb.putFloat(off, cloud.xyz[b3])
            bb.putFloat(off + 4, cloud.xyz[b3 + 1])
            bb.putFloat(off + 8, cloud.xyz[b3 + 2])
            bb.putFloat(off + 12, cloud.nrm[b3])
            bb.putFloat(off + 16, cloud.nrm[b3 + 1])
            bb.putFloat(off + 20, cloud.nrm[b3 + 2])
            out[off + 24] = cloud.rgb[b3]
            out[off + 25] = cloud.rgb[b3 + 1]
            out[off + 26] = cloud.rgb[b3 + 2]
            off += 27
        }
        return out
    }

    fun exportToFile(outFile: File, cloud: PointCloudData): Long {
        outFile.parentFile?.mkdirs()
        val bytes = exportToBytes(cloud)
        BufferedOutputStream(FileOutputStream(outFile)).use { it.write(bytes) }
        return bytes.size.toLong()
    }
}

/**
 * Valid glTF 2.0 binary `.glb` point cloud exporter (`mode = 0` POINTS, `1 unit = 1 meter`,
 * linear-sRGB u16 VEC4 `COLOR_0`, `KHR_materials_unlit`).
 */
object MetricGlbExporter {
    private fun pad4(n: Int): Int = (n + 3) and 3.inv()

    private fun srgbU8ToLinearU16(u8: Byte): Int {
        val c = (u8.toInt() and 0xFF) / 255.0
        val lin = if (c <= 0.04045) c / 12.92 else ((c + 0.055) / 1.055).pow(2.4)
        return (lin * 65535.0).roundToInt().coerceIn(0, 65535)
    }

    fun exportToBytes(
        cloud: PointCloudData,
        nodeName: String = "CoGlue3RMetricPointCloud",
    ): ByteArray {
        val n = cloud.count
        var minX = Float.POSITIVE_INFINITY; var minY = Float.POSITIVE_INFINITY; var minZ = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY; var maxZ = Float.NEGATIVE_INFINITY
        for (i in 0 until n) {
            val x = cloud.xyz[i * 3]; val y = cloud.xyz[i * 3 + 1]; val z = cloud.xyz[i * 3 + 2]
            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
        }
        if (n == 0) {
            minX = 0f; minY = 0f; minZ = 0f; maxX = 0f; maxY = 0f; maxZ = 0f
        }

        val posBytes = n * 3 * 4
        val nrmBytes = n * 3 * 4
        val colBytes = n * 4 * 2
        val posOff = 0
        val nrmOff = pad4(posBytes)
        val colOff = nrmOff + pad4(nrmBytes)
        val binLen = colOff + pad4(colBytes)

        val json = (
            """{"asset":{"version":"2.0","generator":"coglue3r-android-v1.0.0","extras":{"units":"meters"}},""" +
                """"extensionsUsed":["KHR_materials_unlit"],""" +
                """"scene":0,"scenes":[{"nodes":[0]}],""" +
                """"nodes":[{"name":"$nodeName","mesh":0}],""" +
                """"meshes":[{"name":"$nodeName","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2},"material":0,"mode":0}]}],""" +
                """"materials":[{"name":"CoGlue3RPoints","pbrMetallicRoughness":{"metallicFactor":0.0,"roughnessFactor":1.0},"extensions":{"KHR_materials_unlit":{}}}],""" +
                """"buffers":[{"byteLength":$binLen}],""" +
                """"bufferViews":[""" +
                """{"buffer":0,"byteOffset":$posOff,"byteLength":$posBytes,"target":34962},""" +
                """{"buffer":0,"byteOffset":$nrmOff,"byteLength":$nrmBytes,"target":34962},""" +
                """{"buffer":0,"byteOffset":$colOff,"byteLength":$colBytes,"target":34962}],""" +
                """"accessors":[""" +
                """{"bufferView":0,"componentType":5126,"count":$n,"type":"VEC3","min":[$minX,$minY,$minZ],"max":[$maxX,$maxY,$maxZ]},""" +
                """{"bufferView":1,"componentType":5126,"count":$n,"type":"VEC3"},""" +
                """{"bufferView":2,"componentType":5123,"normalized":true,"count":$n,"type":"VEC4"}]}"""
            ).encodeToByteArray()

        val jsonPad = pad4(json.size)
        val totalLen = 12 + 8 + jsonPad + 8 + binLen
        val out = ByteArray(totalLen)
        val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)

        // GLB Header
        bb.putInt(0, 0x46546C67)
        bb.putInt(4, 2)
        bb.putInt(8, totalLen)

        // JSON chunk
        bb.putInt(12, jsonPad)
        bb.putInt(16, 0x4E4F534A)
        json.copyInto(out, 20)
        for (i in json.size until jsonPad) out[20 + i] = 0x20.toByte()

        // BIN chunk
        val binHdr = 20 + jsonPad
        bb.putInt(binHdr, binLen)
        bb.putInt(binHdr + 4, 0x004E4942)
        val binStart = binHdr + 8

        var p = binStart + posOff
        for (f in cloud.xyz) { bb.putFloat(p, f); p += 4 }
        p = binStart + nrmOff
        for (f in cloud.nrm) { bb.putFloat(p, f); p += 4 }
        p = binStart + colOff
        for (i in 0 until n) {
            val r = srgbU8ToLinearU16(cloud.rgb[i * 3])
            val g = srgbU8ToLinearU16(cloud.rgb[i * 3 + 1])
            val b = srgbU8ToLinearU16(cloud.rgb[i * 3 + 2])
            bb.putShort(p, r.toShort())
            bb.putShort(p + 2, g.toShort())
            bb.putShort(p + 4, b.toShort())
            bb.putShort(p + 6, 0xFFFF.toShort())
            p += 8
        }
        return out
    }

    fun exportToFile(outFile: File, cloud: PointCloudData): Long {
        outFile.parentFile?.mkdirs()
        val bytes = exportToBytes(cloud)
        BufferedOutputStream(FileOutputStream(outFile)).use { it.write(bytes) }
        return bytes.size.toLong()
    }
}
