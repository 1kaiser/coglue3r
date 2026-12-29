package com.coglue3r.mobile.models

import android.content.Context
import android.net.Uri
import android.os.Environment
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

enum class ModelSpec(
    val id: String,
    val displayName: String,
    val filename: String,
    val approxMb: Double,
    val requiredByDefault: Boolean,
    val customUrl: String? = null,
) {
    MOGE2_VITS_INT8(
        id = "moge2_vits_int8",
        displayName = "MoGe-2 ViT-S/14 (INT8, Default)",
        filename = "moge2_vits_480x640_int8.tflite",
        approxMb = 40.70,
        requiredByDefault = true,
        customUrl = "https://huggingface.co/1kaiser/solv3r-moge-depthpro2-webgpu/resolve/main/litert/moge2_480x640/moge2_vits_480x640_int8.tflite",
    ),
    MOGE2_INT8(
        id = "moge2_int8",
        displayName = "MoGe-2 ViT-L/14 (INT8, Opt.)",
        filename = "coglue3r_moge2_vitl_420x560_int8.tflite",
        approxMb = 411.96,
        requiredByDefault = false,
    ),
    MOGE2_FP16(
        id = "moge2_fp16",
        displayName = "MoGe-2 ViT-L/14 (FP16)",
        filename = "coglue3r_moge2_vitl_420x560_fp16.tflite",
        approxMb = 698.32,
        requiredByDefault = false,
    ),
    RACO_FP16(
        id = "raco_fp16",
        displayName = "RaCo Detector + Cov (FP16)",
        filename = "coglue3r_raco_480x640_fp16.tflite",
        approxMb = 1.05,
        requiredByDefault = true,
    ),
    ALIKED_FP16(
        id = "aliked_fp16",
        displayName = "ALIKED-N16 Desc (FP16)",
        filename = "coglue3r_aliked_n16_480x640_n1024_fp16.tflite",
        approxMb = 1.87,
        requiredByDefault = true,
    ),
    LIGHTGLUE_FP16(
        id = "lightglue_fp16",
        displayName = "LightGlue+ 9-Layer (FP16)",
        filename = "coglue3r_raco_lightglue_n1024_fp16.tflite",
        approxMb = 22.92,
        requiredByDefault = true,
    ),
}

data class ModelStatus(
    val spec: ModelSpec,
    val localFile: File?,
    val sizeBytes: Long,
) {
    val isReady: Boolean get() = localFile != null && sizeBytes > 100_000L
}

class ModelRepository(private val context: Context) {

    companion object {
        const val DEFAULT_RELEASE_BASE_URL =
            "https://github.com/1kaiser/coglue3r/releases/download/v1.0.0"
    }

    val primaryModelsDir: File
        get() = File(context.noBackupFilesDir, "models").also { it.mkdirs() }

    private fun candidateDirs(): List<File> {
        val dirs = mutableListOf<File>()
        dirs.add(File(context.noBackupFilesDir, "models"))
        dirs.add(File(context.filesDir, "models"))
        context.getExternalFilesDir("models")?.let { dirs.add(it) }
        val dl = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        dirs.add(File(dl, "coglue3r_models"))
        return dirs
    }

    fun resolve(spec: ModelSpec): File? {
        for (dir in candidateDirs()) {
            val f = File(dir, spec.filename)
            if (f.isFile && f.length() > 100_000L) return f
        }
        return null
    }

    fun statusOf(spec: ModelSpec): ModelStatus {
        val f = resolve(spec)
        return ModelStatus(spec = spec, localFile = f, sizeBytes = f?.length() ?: 0L)
    }

    fun allStatuses(): List<ModelStatus> = ModelSpec.entries.map { statusOf(it) }

    fun activeSetReady(useMogeFp16: Boolean): Boolean {
        val moge = if (useMogeFp16) ModelSpec.MOGE2_FP16 else ModelSpec.MOGE2_VITS_INT8
        return listOf(moge, ModelSpec.RACO_FP16, ModelSpec.ALIKED_FP16, ModelSpec.LIGHTGLUE_FP16)
            .all { statusOf(it).isReady }
    }

    suspend fun downloadModel(
        spec: ModelSpec,
        baseUrl: String = DEFAULT_RELEASE_BASE_URL,
        onProgress: (Float, String) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        val cleanBase = baseUrl.trim().trimEnd('/')
        val url = URL(spec.customUrl ?: "$cleanBase/${spec.filename}")
        val target = File(primaryModelsDir, spec.filename)
        val tmp = File(primaryModelsDir, "${spec.filename}.part")

        onProgress(0f, "Connecting to ${spec.displayName}...")
        val conn = (url.openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 20_000
            readTimeout = 60_000
            requestMethod = "GET"
        }
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                throw IllegalStateException("HTTP $code while fetching ${spec.filename}")
            }
            val total = conn.contentLengthLong.coerceAtLeast(1L)
            var downloaded = 0L
            conn.inputStream.use { input ->
                FileOutputStream(tmp).use { output ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val read = input.read(buf)
                        if (read < 0) break
                        output.write(buf, 0, read)
                        downloaded += read
                        val frac = (downloaded.toDouble() / total.toDouble()).toFloat().coerceIn(0f, 1f)
                        onProgress(
                            frac,
                            "${spec.displayName}: ${downloaded / (1024 * 1024)} / ${total / (1024 * 1024)} MB",
                        )
                    }
                }
            }
            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
            onProgress(1f, "Ready: ${spec.filename}")
            target
        } finally {
            conn.disconnect()
        }
    }

    suspend fun importModelFromUri(spec: ModelSpec, uri: Uri): File = withContext(Dispatchers.IO) {
        val target = File(primaryModelsDir, spec.filename)
        val tmp = File(primaryModelsDir, "${spec.filename}.part")
        context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(tmp).use { output -> input.copyTo(output, bufferSize = 64 * 1024) }
        } ?: throw IllegalStateException("Cannot read selected file for ${spec.filename}")
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        target
    }
}
