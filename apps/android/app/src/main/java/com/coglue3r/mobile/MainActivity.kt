package com.coglue3r.mobile

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.CloudDownload
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.coglue3r.mobile.models.ModelRepository
import com.coglue3r.mobile.models.ModelSpec
import com.coglue3r.mobile.models.ModelStatus
import com.coglue3r.mobile.pipeline.CoGlue3RMobileEngine
import com.coglue3r.mobile.pipeline.ReconstructionReport
import com.coglue3r.mobile.ui.PointCloudPreviewCanvas
import kotlinx.coroutines.launch
import java.io.File

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val modelRepo = ModelRepository(applicationContext)
        val engine = CoGlue3RMobileEngine(applicationContext, modelRepo)
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = Color(0xFF10B981),
                    secondary = Color(0xFF0EA5E9),
                    background = Color(0xFF0B1120),
                    surface = Color(0xFF111827),
                ),
            ) {
                CoGlue3RApp(modelRepo = modelRepo, engine = engine)
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun CoGlue3RApp(
    modelRepo: ModelRepository,
    engine: CoGlue3RMobileEngine,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()

    var hasCameraPerm by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    val permLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted -> hasCameraPerm = granted }

    val sessionDir = remember { File(context.cacheDir, "captured_session").also { it.mkdirs() } }
    val capturedFrames = remember { mutableStateListOf<File>() }
    var imageCapture by remember { mutableStateOf<ImageCapture?>(null) }

    var modelStatuses by remember { mutableStateOf<List<ModelStatus>>(modelRepo.allStatuses()) }
    var pendingImportSpec by remember { mutableStateOf<ModelSpec?>(null) }

    var useMogeFp16 by remember { mutableStateOf(false) }
    var useTiled3x3 by remember { mutableStateOf(false) }
    var useGpuDelegate by remember { mutableStateOf(false) }

    var isBusy by remember { mutableStateOf(false) }
    var progress by remember { mutableStateOf(0f) }
    var statusMsg by remember { mutableStateOf("Ready — capture or import frames to reconstruct metric 3D.") }
    var report by remember { mutableStateOf<ReconstructionReport?>(null) }

    val galleryPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.GetMultipleContents(),
    ) { uris ->
        if (uris.isNotEmpty()) {
            scope.launch {
                val startIdx = capturedFrames.size
                uris.forEachIndexed { off, uri ->
                    val f = engine.copyUriToSessionFile(uri, sessionDir, startIdx + off)
                    capturedFrames.add(f)
                }
                statusMsg = "Imported ${uris.size} photo(s) — total ${capturedFrames.size} frames."
            }
        }
    }

    val modelImportPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        val spec = pendingImportSpec
        if (uri != null && spec != null) {
            scope.launch {
                isBusy = true
                statusMsg = "Importing ${spec.filename}..."
                val res = runCatching { modelRepo.importModelFromUri(spec, uri) }
                statusMsg = res.fold(
                    onSuccess = { "Imported ${spec.displayName}" },
                    onFailure = { "Import failed: ${it.message}" },
                )
                modelStatuses = modelRepo.allStatuses()
                isBusy = false
            }
        }
    }

    fun shareFile(file: File, mime: String) {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = mime
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(intent, "Share ${file.name}"))
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("CoGlue3R Mobile", fontWeight = FontWeight.Bold, fontSize = 18.sp)
                        Text(
                            "On-Device LiteRT · Metric PLY & GLB",
                            fontSize = 11.sp,
                            color = Color(0xFF94A3B8),
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(containerColor = Color(0xFF0F172A)),
            )
        },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            // 1. Live CameraX Capture or Interactive 3D Orbit Preview
            Card(
                colors = CardDefaults.cardColors(containerColor = Color(0xFF111827)),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    val activeReport = report
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(250.dp)
                            .clip(RoundedCornerShape(10.dp))
                            .border(1.dp, Color(0xFF334155), RoundedCornerShape(10.dp))
                            .background(Color(0xFF0F172A)),
                        contentAlignment = Alignment.Center,
                    ) {
                        if (activeReport != null) {
                            PointCloudPreviewCanvas(cloud = activeReport.previewCloud)
                            Text(
                                text = "Drag to orbit · Pinch to zoom · ${activeReport.voxelPoints} pts (m)",
                                fontSize = 10.sp,
                                color = Color(0xFFCBD5E1),
                                modifier = Modifier
                                    .align(Alignment.BottomStart)
                                    .padding(8.dp)
                                    .background(Color(0xAA0F172A), RoundedCornerShape(6.dp))
                                    .padding(horizontal = 8.dp, vertical = 4.dp),
                            )
                        } else if (hasCameraPerm) {
                            AndroidView(
                                factory = { ctx ->
                                    PreviewView(ctx).also { pv ->
                                        val fut = ProcessCameraProvider.getInstance(ctx)
                                        fut.addListener({
                                            val provider = fut.get()
                                            val preview = Preview.Builder().build().also {
                                                it.setSurfaceProvider(pv.surfaceProvider)
                                            }
                                            val cap = ImageCapture.Builder()
                                                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                                                .build()
                                            imageCapture = cap
                                            provider.unbindAll()
                                            provider.bindToLifecycle(
                                                lifecycleOwner,
                                                CameraSelector.DEFAULT_BACK_CAMERA,
                                                preview,
                                                cap,
                                            )
                                        }, ContextCompat.getMainExecutor(ctx))
                                    }
                                },
                                modifier = Modifier.fillMaxSize(),
                            )
                        } else {
                            Button(onClick = { permLauncher.launch(Manifest.permission.CAMERA) }) {
                                Icon(Icons.Default.CameraAlt, contentDescription = null)
                                Spacer(Modifier.width(6.dp))
                                Text("Grant Camera Permission")
                            }
                        }
                    }

                    // Capture / Gallery / Clear controls
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Button(
                            onClick = {
                                report = null
                                val cap = imageCapture ?: return@Button
                                val out = File(sessionDir, "frame_%03d.jpg".format(capturedFrames.size))
                                val outOpts = ImageCapture.OutputFileOptions.Builder(out).build()
                                cap.takePicture(
                                    outOpts,
                                    ContextCompat.getMainExecutor(context),
                                    object : ImageCapture.OnImageSavedCallback {
                                        override fun onImageSaved(res: ImageCapture.OutputFileResults) {
                                            capturedFrames.add(out)
                                            statusMsg = "Captured frame ${capturedFrames.size}."
                                        }
                                        override fun onError(exc: ImageCaptureException) {
                                            statusMsg = "Capture error: ${exc.message}"
                                        }
                                    },
                                )
                            },
                            enabled = !isBusy && hasCameraPerm,
                            modifier = Modifier.weight(1f),
                        ) {
                            Icon(Icons.Default.CameraAlt, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Snap (${capturedFrames.size})")
                        }
                        FilledTonalButton(
                            onClick = {
                                report = null
                                galleryPicker.launch("image/*")
                            },
                            enabled = !isBusy,
                        ) {
                            Icon(Icons.Default.FolderOpen, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Photos")
                        }
                        IconButton(
                            onClick = {
                                capturedFrames.clear()
                                report = null
                                sessionDir.listFiles()?.forEach { it.delete() }
                                statusMsg = "Session cleared."
                            },
                            enabled = !isBusy,
                        ) {
                            Icon(Icons.Default.DeleteOutline, contentDescription = "Clear frames")
                        }
                    }
                }
            }

            // 2. Pipeline Controls & Reconstruct Action
            Card(
                colors = CardDefaults.cardColors(containerColor = Color(0xFF111827)),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("On-Device Pipeline", fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("Use MoGe-2 FP16 (vs INT8)", fontSize = 13.sp)
                        Switch(checked = useMogeFp16, onCheckedChange = { useMogeFp16 = it }, enabled = !isBusy)
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("3×3 Tiled IRLS Fusion (sharp detail)", fontSize = 13.sp)
                        Switch(checked = useTiled3x3, onCheckedChange = { useTiled3x3 = it }, enabled = !isBusy)
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text("LiteRT GPU Delegate (fallback CPU)", fontSize = 13.sp)
                        Switch(checked = useGpuDelegate, onCheckedChange = { useGpuDelegate = it }, enabled = !isBusy)
                    }

                    Button(
                        onClick = {
                            scope.launch {
                                isBusy = true
                                progress = 0f
                                val res = runCatching {
                                    engine.reconstructSession(
                                        frameFiles = capturedFrames.toList(),
                                        useMogeFp16 = useMogeFp16,
                                        useTiled3x3 = useTiled3x3,
                                        useGpuDelegate = useGpuDelegate,
                                    ) { p, msg ->
                                        progress = p
                                        statusMsg = msg
                                    }
                                }
                                res.fold(
                                    onSuccess = { r ->
                                        report = r
                                        statusMsg = "Saved ${r.plyFile.name} & ${r.glbFile.name}"
                                    },
                                    onFailure = { e ->
                                        statusMsg = "Error: ${e.message}"
                                    },
                                )
                                isBusy = false
                            }
                        },
                        enabled = !isBusy && capturedFrames.isNotEmpty() && modelRepo.activeSetReady(useMogeFp16),
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF059669)),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Icon(Icons.Default.PlayArrow, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                        Text("Reconstruct Metric 3D (PLY + GLB)")
                    }

                    if (isBusy) {
                        LinearProgressIndicator(progress = { progress }, modifier = Modifier.fillMaxWidth())
                    }
                    Text(statusMsg, fontSize = 12.sp, color = Color(0xFFCBD5E1))
                }
            }

            // 3. Export & Share Results
            report?.let { r ->
                Card(
                    colors = CardDefaults.cardColors(containerColor = Color(0xFF064E3B)),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text(
                            "Metric Output Ready (${r.anchoredFrames}/${r.totalFrames} frames · ${"%.1f".format(r.elapsedMs / 1000.0)} s)",
                            fontWeight = FontWeight.Bold,
                            color = Color.White,
                        )
                        Text(
                            "Voxel pts: ${r.voxelPoints} | Raw disk: ${r.diskPoints} (exact=${r.diskBytesExact}) | SHA-256: ${r.sha256Prefix}\nMean RANSAC inliers: ${"%.1f".format(r.meanInliers)}",
                            fontSize = 11.sp,
                            color = Color(0xFFD1FAE5),
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                            Button(
                                onClick = { shareFile(r.plyFile, "application/octet-stream") },
                                modifier = Modifier.weight(1f),
                            ) {
                                Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Share .PLY (${r.plyBytes / 1024} KB)", fontSize = 12.sp)
                            }
                            Button(
                                onClick = { shareFile(r.glbFile, "model/gltf-binary") },
                                modifier = Modifier.weight(1f),
                                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF0284C7)),
                            ) {
                                Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(4.dp))
                                Text("Share .GLB (${r.glbBytes / 1024} KB)", fontSize = 12.sp)
                            }
                        }
                    }
                }
            }

            // 4. LiteRT Model Manager (GitHub Release v1.0.0 Download or Local Import)
            Card(
                colors = CardDefaults.cardColors(containerColor = Color(0xFF111827)),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        "LiteRT Models (v1.0.0 · 0 custom ops)",
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.sp,
                    )
                    Text(
                        "Same .tflite files used by the Colab notebook. Download from GitHub Releases or import locally.",
                        fontSize = 11.sp,
                        color = Color(0xFF94A3B8),
                    )
                    modelStatuses.forEach { st ->
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(st.spec.displayName, fontSize = 12.sp, fontWeight = FontWeight.Medium)
                                Text(
                                    if (st.isReady) "${st.sizeBytes / (1024 * 1024)} MB · ready"
                                    else "~${st.spec.approxMb} MB · missing",
                                    fontSize = 10.sp,
                                    color = if (st.isReady) Color(0xFF34D399) else Color(0xFFFBBF24),
                                )
                            }
                            if (st.isReady) {
                                Icon(
                                    Icons.Default.CheckCircle,
                                    contentDescription = "Ready",
                                    tint = Color(0xFF10B981),
                                    modifier = Modifier.size(20.dp),
                                )
                            } else {
                                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                                    OutlinedButton(
                                        onClick = {
                                            pendingImportSpec = st.spec
                                            modelImportPicker.launch(arrayOf("*/*"))
                                        },
                                        enabled = !isBusy,
                                    ) {
                                        Text("File", fontSize = 11.sp)
                                    }
                                    FilledTonalButton(
                                        onClick = {
                                            scope.launch {
                                                isBusy = true
                                                progress = 0f
                                                val res = runCatching {
                                                    modelRepo.downloadModel(st.spec) { p, msg ->
                                                        progress = p
                                                        statusMsg = msg
                                                    }
                                                }
                                                statusMsg = res.fold(
                                                    onSuccess = { "Downloaded ${st.spec.displayName}" },
                                                    onFailure = { "Download failed: ${it.message}" },
                                                )
                                                modelStatuses = modelRepo.allStatuses()
                                                isBusy = false
                                            }
                                        },
                                        enabled = !isBusy,
                                    ) {
                                        Icon(Icons.Default.CloudDownload, contentDescription = null, modifier = Modifier.size(15.dp))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
