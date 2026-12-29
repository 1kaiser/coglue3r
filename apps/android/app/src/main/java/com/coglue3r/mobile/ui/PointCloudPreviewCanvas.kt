package com.coglue3r.mobile.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import com.coglue3r.mobile.io.PointCloudData
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Interactive 60 FPS Compose Canvas 3D orbit viewer for reconstructed metric point clouds
 * (drag to orbit yaw/pitch, pinch to zoom, RGB metric axes).
 */
@Composable
fun PointCloudPreviewCanvas(
    cloud: PointCloudData,
    modifier: Modifier = Modifier,
) {
    var yaw by remember { mutableFloatStateOf(0.45f) }
    var pitch by remember { mutableFloatStateOf(-0.28f) }
    var zoom by remember { mutableFloatStateOf(1.0f) }

    val (cx, cy, cz, scaleNorm) = remember(cloud) {
        val n = cloud.count
        if (n == 0) {
            listOf(0f, 0f, 0f, 1f)
        } else {
            var sx = 0.0; var sy = 0.0; var sz = 0.0
            for (i in 0 until n) {
                sx += cloud.xyz[i * 3]
                sy += cloud.xyz[i * 3 + 1]
                sz += cloud.xyz[i * 3 + 2]
            }
            val mx = (sx / n).toFloat()
            val my = (sy / n).toFloat()
            val mz = (sz / n).toFloat()
            var maxR = 0.1f
            for (i in 0 until n) {
                val dx = cloud.xyz[i * 3] - mx
                val dy = cloud.xyz[i * 3 + 1] - my
                val dz = cloud.xyz[i * 3 + 2] - mz
                val r = sqrt(dx * dx + dy * dy + dz * dz)
                if (r > maxR && r < 25f) maxR = r
            }
            listOf(mx, my, mz, maxR)
        }
    }

    Canvas(
        modifier = modifier
            .fillMaxSize()
            .background(Color(0xFF0F172A))
            .pointerInput(Unit) {
                detectTransformGestures { _, pan, gestureZoom, _ ->
                    yaw += pan.x * 0.008f
                    pitch = (pitch + pan.y * 0.008f).coerceIn(-1.45f, 1.45f)
                    zoom = (zoom * gestureZoom).coerceIn(0.4f, 5.0f)
                }
            },
    ) {
        val w = size.width
        val h = size.height
        val focal = minOf(w, h) * 0.85f * zoom
        val cosY = cos(yaw); val sinY = sin(yaw)
        val cosP = cos(pitch); val sinP = sin(pitch)
        val camDist = 2.6f * scaleNorm

        fun project(wx: Float, wy: Float, wz: Float): Pair<Offset, Float>? {
            val x = wx - cx
            val y = -(wy - cy) // Flip Y for screen-space upright view
            val z = wz - cz
            val rx = cosY * x + sinY * z
            val rz0 = -sinY * x + cosY * z
            val ry = cosP * y - sinP * rz0
            val rz = sinP * y + cosP * rz0 + camDist
            if (rz <= 0.1f) return null
            val px = w * 0.5f + focal * (rx / rz)
            val py = h * 0.5f - focal * (ry / rz)
            return Offset(px, py) to rz
        }

        // Draw metric 0.5 m XYZ triad at centroid
        val axisLen = max(0.25f, scaleNorm * 0.35f)
        val o = project(cx, cy, cz)
        if (o != null) {
            project(cx + axisLen, cy, cz)?.let {
                drawLine(Color(0xFFEF4444), o.first, it.first, strokeWidth = 3f)
            }
            project(cx, cy + axisLen, cz)?.let {
                drawLine(Color(0xFF22C55E), o.first, it.first, strokeWidth = 3f)
            }
            project(cx, cy, cz + axisLen)?.let {
                drawLine(Color(0xFF3B82F6), o.first, it.first, strokeWidth = 3f)
            }
        }

        val n = cloud.count
        for (i in 0 until n) {
            val b = i * 3
            val p = project(cloud.xyz[b], cloud.xyz[b + 1], cloud.xyz[b + 2]) ?: continue
            val rr = cloud.rgb[b].toInt() and 0xFF
            val gg = cloud.rgb[b + 1].toInt() and 0xFF
            val bb = cloud.rgb[b + 2].toInt() and 0xFF
            drawCircle(
                color = Color(rr, gg, bb),
                radius = 2.6f,
                center = p.first,
            )
        }
    }
}
