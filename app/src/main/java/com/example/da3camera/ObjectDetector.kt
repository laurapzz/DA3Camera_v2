package com.example.da3camera

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class DetectedObject(
    val boundingBox: Rect, // In original image coordinates
    val distanceMeters: Float, // Median euclidean distance from the camera
    val heightMeters: Float, // Top of the object above the ground plane
    val pixelCount: Int,
    val nearestDistanceMeters: Float = distanceMeters, // Robust (10th percentile) closest distance from the camera
    // Robust (10th percentile) distance along the ground from the point under the phone.
    val groundDistanceMeters: Float = nearestDistanceMeters,
    // Horizontal direction of the object from the point under the phone,
    // relative to the camera's forward direction (positive = right).
    val groundBearingOffsetDeg: Float = 0f
)

/** Reference point on the ground directly below the phone. */
data class GroundOrigin(
    val cameraHeightMeters: Float,   // Distance phone -> origin, along the vertical used
    val source: String,              // "imu" (gravity) or "plane" (road normal)
    val imuPlaneAngleDeg: Float?     // Angle between IMU vertical and road normal (null without IMU)
)

data class ObjectDetectionResult(
    val objects: List<DetectedObject>,
    val origin: GroundOrigin?
)

object ObjectDetector {

    private const val TAG = "DA3_OBJECTS"
    private const val MODEL_SIZE = 504

    /** Plane in camera coordinates, normalized (|n| = 1) and oriented so the camera is on the positive side (d > 0). */
    private data class GroundPlane(val a: Float, val b: Float, val c: Float, val d: Float) {
        fun height(x: Float, y: Float, z: Float) = a * x + b * y + c * z + d
    }

    private class Candidate(
        var left: Int, var top: Int, var right: Int, var bottom: Int, // 504-space, right/bottom exclusive
        var distance: Float,
        var nearest: Float,
        var height: Float,
        var area: Int,
        var groundNearest: Float,
        var bearingOffsetDeg: Float
    )

    /**
     * Detects obstacles in 504x504 model space and scales the bounding boxes to the original resolution.
     *
     * Pipeline:
     *  1. Median-filter the metric depth to remove speckle / flying pixels.
     *  2. Back-project to 3D, refine the RANSAC ground plane with a least-squares fit on its inliers
     *     (ignoring the near field) and orient it so heights above ground are positive.
     *  3. Build a near-field exclusion zone: every pixel closer than [minDistanceMeters] (handlebar, front
     *     wheel, the rider's own bike) dilated by [nearExclusionDilatePx] to also drop the depth "halo"
     *     the network smears around those close structures.
     *  4. Obstacle pixels = inside ROI, outside the exclusion zone, range in [minDistance, maxDistance],
     *     above the ground by a distance-adaptive threshold and below [maxHeightMeters] (canopy, signs).
     *  5. Cut the mask along depth discontinuities so objects at different depths are not merged, then
     *     label with 4-connectivity.
     *  6. Per component: robust percentiles for distance / height, physical-size filtering and rejection of
     *     floating (overhead) structures.
     *  7. Merge adjacent fragments at similar depth.
     */
    fun detectObjects504(
        metricDepthValues: FloatArray,
        modelIntrinsics: CameraIntrinsics,
        plane: PlaneResult,
        roiMaskBytes: ByteArray,
        originalWidth: Int,
        originalHeight: Int,
        minDistanceMeters: Float = 1.0f,
        // Detections closer than this along the ground from the point under the phone are the
        // rider's own setup (front wheel, handlebar, feet) and are not counted.
        minGroundDistanceMeters: Float = 1.0f,
        maxDistanceMeters: Float = 15.0f,
        nearExclusionDilatePx: Int = 6,
        groundDistThresh: Float = 0.15f,
        groundDistRelThresh: Float = 0.03f,
        depthEdgeRelThresh: Float = 0.08f,
        minBlobArea: Int = 20,
        minObjectWidthMeters: Float = 0.10f,
        minHeightMeters: Float = 0.2f,
        maxHeightMeters: Float = 2.5f,
        maxBottomHeightMeters: Float = 1.0f,
        mergeGapPx: Int = 4,
        mergeDepthRel: Float = 0.12f,
        gravityDownCam: FloatArray? = null,
        maxImuPlaneAngleDeg: Float = 20f,
        // Letterbox of the DA3 input: the image occupies [padLeft, padLeft + contentWidth) x
        // [padTop, padTop + contentHeight) of the 504x504 canvas; the rest is padding.
        padLeft: Int = 0,
        padTop: Int = 0,
        contentWidth: Int = MODEL_SIZE,
        contentHeight: Int = MODEL_SIZE
    ): ObjectDetectionResult {
        val width = MODEL_SIZE
        val height = MODEL_SIZE
        val n = width * height
        if (metricDepthValues.size < n) {
            Log.w(TAG, "Depth map too small (${metricDepthValues.size} < $n), skipping detection")
            return ObjectDetectionResult(emptyList(), null)
        }

        // Padding pixels have no image behind them, so their depth is meaningless.
        fun inContent(idx: Int): Boolean {
            val u = idx % width - padLeft
            val v = idx / width - padTop
            return u in 0 until contentWidth && v in 0 until contentHeight
        }

        // ---- 1. Depth denoising -------------------------------------------------------------------
        val depth = FloatArray(n)
        run {
            val src = Mat(height, width, CvType.CV_32FC1)
            val dst = Mat()
            val clean = FloatArray(n) { i ->
                val d = metricDepthValues[i]
                // Padding is treated as invalid so it never enters the near zone, depth edges or 3D points.
                if (d.isFinite() && d > 0f && inContent(i)) d else 0f
            }
            src.put(0, 0, clean)
            Imgproc.medianBlur(src, dst, 5)
            dst.get(0, 0, depth)
            // Never resurrect invalid pixels through the median.
            for (i in 0 until n) if (clean[i] <= 0f) depth[i] = 0f
            src.release()
            dst.release()
        }

        // ---- 2. Back-projection --------------------------------------------------------------------
        val xs = FloatArray(n)
        val ys = FloatArray(n)
        val zs = FloatArray(n)
        val ranges = FloatArray(n) // 0 = invalid
        for (v in 0 until height) {
            for (u in 0 until width) {
                val idx = v * width + u
                val p = RansacUtils.backprojectPoint(u.toFloat(), v.toFloat(), depth[idx], modelIntrinsics)
                    ?: continue
                xs[idx] = p.x
                ys[idx] = p.y
                zs[idx] = p.z
                ranges[idx] = sqrt(p.x * p.x + p.y * p.y + p.z * p.z)
            }
        }

        fun inRoi(idx: Int) = idx < roiMaskBytes.size && (roiMaskBytes[idx].toInt() and 0xFF) > 0 && inContent(idx)

        val ground = refineGroundPlane(xs, ys, zs, ranges, ::inRoi, plane, minDistanceMeters, maxDistanceMeters)
        if (ground == null) {
            Log.w(TAG, "Ground plane is not plausible, skipping object detection")
            return ObjectDetectionResult(emptyList(), null)
        }
        Log.d(TAG, "Refined ground plane: ${ground.a}x + ${ground.b}y + ${ground.c}z + ${ground.d} = 0 (camera height ${ground.d} m)")

        val heights = FloatArray(n) { i -> if (ranges[i] > 0f) ground.height(xs[i], ys[i], zs[i]) else 0f }

        // ---- 2b. Origin on the ground straight below the phone ------------------------------------
        // Follow the IMU gravity ray from the camera to the road plane. If there's no IMU (gallery
        // image) or it disagrees with the plane (bad fit or bad mounting assumption), drop along
        // the plane normal.
        val gDown = gravityDownCam?.let { g ->
            val len = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
            if (len > 1e-6f) floatArrayOf(g[0] / len, g[1] / len, g[2] / len) else null
        }
        val origin = groundOrigin(ground, gDown, maxImuPlaneAngleDeg)
        val upX: Float; val upY: Float; val upZ: Float
        if (origin.source == "imu" && gDown != null) {
            upX = -gDown[0]; upY = -gDown[1]; upZ = -gDown[2]
        } else {
            upX = ground.a; upY = ground.b; upZ = ground.c
        }
        val footX = -upX * origin.cameraHeightMeters
        val footY = -upY * origin.cameraHeightMeters
        val footZ = -upZ * origin.cameraHeightMeters
        Log.d(TAG, "Ground origin: $origin, foot=($footX, $footY, $footZ)")

        // Horizontal axes at the foot point: forward = camera z flattened onto the ground,
        // left = up x forward (the frame is x left, y up, z forward, right-handed).
        var fwdX = -upZ * upX; var fwdY = -upZ * upY; var fwdZ = 1f - upZ * upZ
        val fwdLen = sqrt(fwdX * fwdX + fwdY * fwdY + fwdZ * fwdZ).coerceAtLeast(1e-6f)
        fwdX /= fwdLen; fwdY /= fwdLen; fwdZ /= fwdLen
        val leftX = upY * fwdZ - upZ * fwdY
        val leftY = upZ * fwdX - upX * fwdZ
        val leftZ = upX * fwdY - upY * fwdX

        // ---- 3. Near-field exclusion zone (handlebar, wheels, own bike) ----------------------------
        val nearZone = Mat.zeros(height, width, CvType.CV_8UC1)
        run {
            val bytes = ByteArray(n)
            for (i in 0 until n) {
                if (ranges[i] > 0f && ranges[i] < minDistanceMeters) bytes[i] = 255.toByte()
            }
            nearZone.put(0, 0, bytes)
            if (nearExclusionDilatePx > 0) {
                val k = 2 * nearExclusionDilatePx + 1
                val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(k.toDouble(), k.toDouble()))
                Imgproc.dilate(nearZone, nearZone, kernel)
                kernel.release()
            }
        }
        val nearBytes = ByteArray(n)
        nearZone.get(0, 0, nearBytes)
        nearZone.release()

        // ---- 5a. Depth discontinuities (computed before masking so they act as cut lines) ----------
        val depthEdge = BooleanArray(n)
        for (v in 0 until height) {
            for (u in 0 until width) {
                val idx = v * width + u
                val d0 = depth[idx]
                if (d0 <= 0f) continue
                if (u + 1 < width) {
                    val d1 = depth[idx + 1]
                    if (d1 > 0f && abs(d0 - d1) / min(d0, d1) > depthEdgeRelThresh) {
                        // Mark the farther pixel: the near object keeps its silhouette.
                        if (d0 > d1) depthEdge[idx] = true else depthEdge[idx + 1] = true
                    }
                }
                if (v + 1 < height) {
                    val d1 = depth[idx + width]
                    if (d1 > 0f && abs(d0 - d1) / min(d0, d1) > depthEdgeRelThresh) {
                        if (d0 > d1) depthEdge[idx] = true else depthEdge[idx + width] = true
                    }
                }
            }
        }

        // ---- 4. Obstacle mask -----------------------------------------------------------------------
        val allowedBytes = ByteArray(n)
        val obstacleBytes = ByteArray(n)
        var allowedCount = 0
        for (i in 0 until n) {
            val r = ranges[i]
            if (r <= 0f || !inRoi(i)) continue
            if (r < minDistanceMeters || r > maxDistanceMeters) continue
            if (nearBytes[i] != 0.toByte()) continue
            if (depthEdge[i]) continue
            allowedBytes[i] = 255.toByte()
            allowedCount++
            val h = heights[i]
            val thresh = max(groundDistThresh, groundDistRelThresh * r)
            if (h > thresh && h < maxHeightMeters) obstacleBytes[i] = 255.toByte()
        }
        Log.d(TAG, "Allowed pixels: $allowedCount")

        val obstacleMask = Mat(height, width, CvType.CV_8UC1)
        obstacleMask.put(0, 0, obstacleBytes)
        val allowedMask = Mat(height, width, CvType.CV_8UC1)
        allowedMask.put(0, 0, allowedBytes)

        val kernel3 = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(3.0, 3.0))
        Imgproc.morphologyEx(obstacleMask, obstacleMask, Imgproc.MORPH_OPEN, kernel3)
        Imgproc.morphologyEx(obstacleMask, obstacleMask, Imgproc.MORPH_CLOSE, kernel3)
        // Closing may bridge into the near zone, depth edges or outside the ROI: clip back.
        Core.bitwise_and(obstacleMask, allowedMask, obstacleMask)

        // ---- 5b. Connected components (4-connectivity so diagonal cuts are respected) --------------
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        val numLabels = Imgproc.connectedComponentsWithStats(obstacleMask, labels, stats, centroids, 4, CvType.CV_32S)
        val labelsData = IntArray(n)
        labels.get(0, 0, labelsData)

        // Group pixel indices per label in a single pass.
        val counts = IntArray(numLabels)
        for (l in labelsData) if (l > 0) counts[l]++
        val offsets = IntArray(numLabels + 1)
        for (l in 0 until numLabels) offsets[l + 1] = offsets[l] + counts[l]
        val cursor = offsets.copyOf()
        val pixelIdx = IntArray(offsets[numLabels])
        for (i in 0 until n) {
            val l = labelsData[i]
            if (l > 0) pixelIdx[cursor[l]++] = i
        }

        // ---- 6. Per-component analysis --------------------------------------------------------------
        val candidates = mutableListOf<Candidate>()
        for (i in 1 until numLabels) {
            val area = counts[i]
            if (area < minBlobArea) continue

            val left = stats.get(i, Imgproc.CC_STAT_LEFT)[0].toInt()
            val top = stats.get(i, Imgproc.CC_STAT_TOP)[0].toInt()
            val w = stats.get(i, Imgproc.CC_STAT_WIDTH)[0].toInt()
            val h = stats.get(i, Imgproc.CC_STAT_HEIGHT)[0].toInt()

            val compRanges = FloatArray(area)
            val compHeights = FloatArray(area)
            val compGround = FloatArray(area)
            val compBearing = FloatArray(area)
            for (k in 0 until area) {
                val idx = pixelIdx[offsets[i] + k]
                compRanges[k] = ranges[idx]
                compHeights[k] = heights[idx]
                // Drop the point onto the road plane, then measure it from the foot point.
                val h = heights[idx]
                val gx = xs[idx] - h * ground.a - footX
                val gy = ys[idx] - h * ground.b - footY
                val gz = zs[idx] - h * ground.c - footZ
                compGround[k] = sqrt(gx * gx + gy * gy + gz * gz)
                val f = gx * fwdX + gy * fwdY + gz * fwdZ
                val l = gx * leftX + gy * leftY + gz * leftZ
                compBearing[k] = Math.toDegrees(atan2(-l, f).toDouble()).toFloat()
            }
            compRanges.sort()
            compHeights.sort()
            compGround.sort()
            compBearing.sort()

            val medianRange = percentile(compRanges, 0.5f)
            val nearRange = percentile(compRanges, 0.1f)
            val topHeight = percentile(compHeights, 0.95f)
            val bottomHeight = percentile(compHeights, 0.05f)

            val reason = when {
                nearRange < minDistanceMeters -> "too close (${"%.2f".format(nearRange)} m)"
                topHeight < minHeightMeters -> "too low (${"%.2f".format(topHeight)} m)"
                bottomHeight > maxBottomHeightMeters -> "overhead structure (bottom ${"%.2f".format(bottomHeight)} m)"
                w * medianRange / modelIntrinsics.fx < minObjectWidthMeters -> "too narrow"
                else -> null
            }
            if (reason != null) {
                Log.v(TAG, "Rejected component $i (area=$area, dist=${"%.2f".format(medianRange)} m): $reason")
                continue
            }

            candidates.add(
                Candidate(
                    left, top, left + w, top + h, medianRange, nearRange, topHeight, area,
                    groundNearest = percentile(compGround, 0.1f),
                    bearingOffsetDeg = percentile(compBearing, 0.5f)
                )
            )
        }

        obstacleMask.release()
        allowedMask.release()
        labels.release()
        stats.release()
        centroids.release()
        kernel3.release()

        // ---- 7. Merge fragments of the same object --------------------------------------------------
        // Filter after merging: a merged object keeps its closest fragment's distance.
        val merged = mergeCandidates(candidates, mergeGapPx, mergeDepthRel).filter { c ->
            val keep = c.groundNearest >= minGroundDistanceMeters
            if (!keep) {
                Log.d(TAG, "Rejected object at ${"%.2f".format(c.groundNearest)} m from base " +
                    "(< ${minGroundDistanceMeters} m, own setup)")
            }
            keep
        }

        // Undo the letterbox: remove the padding offset, then scale content -> original image.
        val scaleX = originalWidth.toFloat() / contentWidth.toFloat()
        val scaleY = originalHeight.toFloat() / contentHeight.toFloat()
        val result = mutableListOf<DetectedObject>()
        for (c in merged) {
            val origLeft = ((c.left - padLeft) * scaleX).toInt().coerceIn(0, originalWidth - 1)
            val origTop = ((c.top - padTop) * scaleY).toInt().coerceIn(0, originalHeight - 1)
            val origRight = ((c.right - padLeft) * scaleX).toInt().coerceIn(0, originalWidth)
            val origBottom = ((c.bottom - padTop) * scaleY).toInt().coerceIn(0, originalHeight)
            if (origRight <= origLeft || origBottom <= origTop) continue
            result.add(
                DetectedObject(
                    boundingBox = Rect(origLeft, origTop, origRight, origBottom),
                    distanceMeters = c.distance,
                    heightMeters = c.height,
                    pixelCount = c.area,
                    nearestDistanceMeters = c.nearest,
                    groundDistanceMeters = c.groundNearest,
                    groundBearingOffsetDeg = c.bearingOffsetDeg
                )
            )
        }
        return ObjectDetectionResult(result.sortedBy { it.groundDistanceMeters }, origin)
    }

    /** [g] must be a unit vector (or null). */
    private fun groundOrigin(ground: GroundPlane, g: FloatArray?, maxAngleDeg: Float): GroundOrigin {
        val planeOrigin = GroundOrigin(ground.d, "plane", null)
        if (g == null) return planeOrigin

        // The plane normal points up, so n·g is close to -1 when the IMU and the plane agree.
        val dot = ground.a * g[0] + ground.b * g[1] + ground.c * g[2]
        val angle = Math.toDegrees(acos((-dot).coerceIn(-1f, 1f).toDouble())).toFloat()
        if (angle > maxAngleDeg) {
            Log.w(TAG, "IMU vertical is ${"%.1f".format(angle)}° from road normal; using plane normal")
            return planeOrigin.copy(imuPlaneAngleDeg = angle)
        }
        // Gravity ray from the camera: t·g, hitting n·(t·g) + d = 0.
        return GroundOrigin(ground.d / -dot, "imu", angle)
    }

    /**
     * Least-squares refinement of the RANSAC plane on ROI inliers beyond the near field, then orientation
     * (camera on the positive side) and plausibility checks. Returns null if the plane makes no sense as
     * a road surface.
     */
    private fun refineGroundPlane(
        xs: FloatArray, ys: FloatArray, zs: FloatArray, ranges: FloatArray,
        inRoi: (Int) -> Boolean,
        ransac: PlaneResult,
        minRange: Float, maxRange: Float
    ): GroundPlane? {
        val len = sqrt(ransac.a * ransac.a + ransac.b * ransac.b + ransac.c * ransac.c)
        if (len < 1e-6f) return null
        var a = (ransac.a / len).toDouble()
        var b = (ransac.b / len).toDouble()
        var c = (ransac.c / len).toDouble()
        var d = (ransac.d / len).toDouble()

        val n = ranges.size
        val step = max(1, n / 40000)
        val inlierThresholds = doubleArrayOf(0.10, 0.06)
        for (thr in inlierThresholds) {
            var cnt = 0
            var sx = 0.0; var sy = 0.0; var sz = 0.0
            var sxx = 0.0; var sxy = 0.0; var sxz = 0.0; var syy = 0.0; var syz = 0.0; var szz = 0.0
            var i = 0
            while (i < n) {
                val r = ranges[i]
                if (r >= minRange && r <= maxRange && inRoi(i)) {
                    val x = xs[i].toDouble(); val y = ys[i].toDouble(); val z = zs[i].toDouble()
                    if (abs(a * x + b * y + c * z + d) < thr) {
                        cnt++
                        sx += x; sy += y; sz += z
                        sxx += x * x; sxy += x * y; sxz += x * z
                        syy += y * y; syz += y * z; szz += z * z
                    }
                }
                i += step
            }
            if (cnt < 100) break // Not enough support: keep the current estimate.

            val mx = sx / cnt; val my = sy / cnt; val mz = sz / cnt
            val cov = Mat(3, 3, CvType.CV_64FC1)
            cov.put(
                0, 0,
                sxx / cnt - mx * mx, sxy / cnt - mx * my, sxz / cnt - mx * mz,
                sxy / cnt - mx * my, syy / cnt - my * my, syz / cnt - my * mz,
                sxz / cnt - mx * mz, syz / cnt - my * mz, szz / cnt - mz * mz
            )
            val evals = Mat()
            val evecs = Mat()
            val ok = Core.eigen(cov, evals, evecs)
            if (ok) {
                // Eigenvalues are sorted descending: the last row is the plane normal.
                val na = evecs.get(2, 0)[0]
                val nb = evecs.get(2, 1)[0]
                val nc = evecs.get(2, 2)[0]
                val nl = sqrt(na * na + nb * nb + nc * nc)
                if (nl > 1e-9) {
                    a = na / nl; b = nb / nl; c = nc / nl
                    d = -(a * mx + b * my + c * mz)
                }
            }
            cov.release(); evals.release(); evecs.release()
        }

        // Orient so the camera (origin) lies above the ground: height(origin) = d > 0.
        if (d < 0) { a = -a; b = -b; c = -c; d = -d }

        // Camera frame has +y pointing up: the ground normal must be mostly vertical (< ~60° tilt)
        // and the camera at a plausible height for a bike-mounted phone.
        if (b < 0.5) {
            Log.w(TAG, "Ground normal not vertical enough (b=$b)")
            return null
        }
        if (d < 0.2 || d > 3.0) {
            Log.w(TAG, "Implausible camera height above ground: $d m")
            return null
        }
        return GroundPlane(a.toFloat(), b.toFloat(), c.toFloat(), d.toFloat())
    }

    private fun mergeCandidates(input: List<Candidate>, gapPx: Int, depthRel: Float): List<Candidate> {
        val list = input.toMutableList()
        var changed = true
        while (changed) {
            changed = false
            outer@ for (i in list.indices) {
                for (j in i + 1 until list.size) {
                    val p = list[i]
                    val q = list[j]
                    val gapX = max(p.left, q.left) - min(p.right, q.right)
                    val gapY = max(p.top, q.top) - min(p.bottom, q.bottom)
                    if (gapX > gapPx || gapY > gapPx) continue
                    val depthTol = max(0.3f, depthRel * min(p.distance, q.distance))
                    if (abs(p.distance - q.distance) > depthTol) continue

                    val total = p.area + q.area
                    p.distance = (p.distance * p.area + q.distance * q.area) / total
                    p.bearingOffsetDeg = (p.bearingOffsetDeg * p.area + q.bearingOffsetDeg * q.area) / total
                    p.nearest = min(p.nearest, q.nearest)
                    p.groundNearest = min(p.groundNearest, q.groundNearest)
                    p.height = max(p.height, q.height)
                    p.left = min(p.left, q.left)
                    p.top = min(p.top, q.top)
                    p.right = max(p.right, q.right)
                    p.bottom = max(p.bottom, q.bottom)
                    p.area = total
                    list.removeAt(j)
                    changed = true
                    break@outer
                }
            }
        }
        return list
    }

    /** [sorted] must be sorted ascending and non-empty. */
    private fun percentile(sorted: FloatArray, q: Float): Float {
        val idx = ((sorted.size - 1) * q).toInt().coerceIn(0, sorted.size - 1)
        return sorted[idx]
    }

    fun drawObjectsOverlay(
        bitmap: Bitmap,
        objects: List<DetectedObject>
    ): Bitmap {
        val resultBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(resultBitmap)

        val paintRect = Paint().apply {
            color = Color.RED
            style = Paint.Style.STROKE
            strokeWidth = 6f
            isAntiAlias = true
        }

        val paintTextBg = Paint().apply {
            color = Color.argb(220, 0, 0, 0)
            style = Paint.Style.FILL
            isAntiAlias = true
        }

        val paintText = Paint().apply {
            color = Color.WHITE
            textSize = 32f
            isAntiAlias = true
            isFakeBoldText = true
        }

        for (obj in objects) {
            val rect = obj.boundingBox
            canvas.drawRect(rect.left.toFloat(), rect.top.toFloat(), rect.right.toFloat(), rect.bottom.toFloat(), paintRect)

            val heightCm = Math.round(obj.heightMeters * 100f)
            val severity = PerceptionOutputs.severityLabel(PerceptionOutputs.severityForHeight(heightCm))
            val infoText = "%d cm | %.1f m | %s".format(heightCm, obj.groundDistanceMeters, severity)
            val textX = rect.left.toFloat().coerceAtLeast(10f)
            val textY = (rect.top - 12f).coerceAtLeast(40f)
            val textWidth = paintText.measureText(infoText)

            canvas.drawRect(textX - 6f, textY - 32f, textX + textWidth + 6f, textY + 10f, paintTextBg)
            canvas.drawText(infoText, textX, textY, paintText)
        }

        return resultBitmap
    }
}
