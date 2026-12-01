package com.example.da3camera

import androidx.exifinterface.media.ExifInterface
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Locale
import kotlin.math.roundToInt

/** Builds the per-frame outputs in the agreed JSON schemas (synchronous + hazards). */
object PerceptionOutputs {

    /** lane_id is the classifier's output index; these labels follow the model's output order. */
    val LANE_LABELS = arrayOf(
        "bidirectional bicycle lane",
        "unidirectional bicycle lane",
        "roadway",
        "shared streets",
        "sidewalk"
    )

    // Obstacle severity by height above the ground plane. These are provisional values to tune.
    private const val SEVERITY_MEDIUM_CM = 25
    private const val SEVERITY_HIGH_CM = 100

    data class Hazard(
        val type: String,        // "pothole", "crack", "obstacle"
        val severity: Int,       // 1 low, 2 medium, 3 high
        val lat: Double?,
        val lon: Double?,
        val heightCm: Int?,
        val distanceM: Float
    )

    fun severityForHeight(heightCm: Int): Int = when {
        heightCm >= SEVERITY_HIGH_CM -> 3
        heightCm >= SEVERITY_MEDIUM_CM -> 2
        else -> 1
    }

    fun severityLabel(severity: Int) = when (severity) {
        3 -> "HIGH"
        2 -> "MED"
        else -> "LOW"
    }

    /**
     * Turns detected objects into obstacle hazards located with the pose at T_exp.
     * Distances are along the ground from the point directly below the phone. Each obstacle is
     * placed from the GNSS position along camera heading + the object's ground bearing.
     * Without a heading it gets the GNSS position.
     */
    fun obstacleHazards(
        objects: List<DetectedObject>,
        pose: FusedPose?
    ): List<Hazard> = objects.map { obj ->
        val heightCm = (obj.heightMeters * 100f).roundToInt()
        val distance = obj.groundDistanceMeters

        var lat = pose?.lat
        var lon = pose?.lon
        if (lat != null && lon != null && pose?.yawDeg != null) {
            val bearing = pose.yawDeg + obj.groundBearingOffsetDeg.toDouble()
            val geo = GeoUtils.offset(lat, lon, bearing, distance.toDouble())
            lat = geo.first
            lon = geo.second
        }

        Hazard(
            type = "obstacle",
            severity = severityForHeight(heightCm),
            lat = lat,
            lon = lon,
            heightCm = heightCm,
            distanceM = distance
        )
    }

    fun synchronousJson(
        laneId: Int,
        pose: FusedPose?,
        origin: GroundOrigin?,
        captureUnixMillis: Long
    ): JSONObject =
        JSONObject().apply {
            put("timestamp", captureUnixMillis / 1000L)
            put("lane_id", laneId)
            put("lane_name", LANE_LABELS.getOrNull(laneId))
            // Densities wait for the new segmentation model.
            put("metrics", JSONObject().apply {
                put("person_density", JSONObject.NULL)
                put("motorized_density", JSONObject.NULL)
                put("pmv_density", JSONObject.NULL)
            })
            // Pose interpolated to the exposure time, for checking the synchronisation.
            put("pose", poseJson(pose))
            // Reference point for distance_m: on the ground straight below the phone.
            put("distance_origin", origin?.let {
                JSONObject().apply {
                    put("source", it.source)
                    put("camera_height_m", (it.cameraHeightMeters * 100f).roundToInt() / 100.0)
                    put("imu_plane_angle_deg", it.imuPlaneAngleDeg?.let { a -> (a * 10f).roundToInt() / 10.0 } ?: JSONObject.NULL)
                }
            } ?: JSONObject.NULL)
        }

    fun hazardsJson(hazards: List<Hazard>): JSONArray = JSONArray().apply {
        for (h in hazards) {
            put(JSONObject().apply {
                put("hazard_type", h.type)
                put("severity", h.severity)
                put("spatial", JSONObject().apply {
                    put("lat", h.lat ?: JSONObject.NULL)
                    put("lon", h.lon ?: JSONObject.NULL)
                    put("height_cm", h.heightCm ?: JSONObject.NULL)
                    put("distance_m", (h.distanceM * 10f).roundToInt() / 10.0)
                })
            })
        }
    }

    private fun poseJson(pose: FusedPose?): Any {
        if (pose == null) return JSONObject.NULL
        return JSONObject().apply {
            put("t_exp_ns", if (pose.tExpNanos > 0) pose.tExpNanos else JSONObject.NULL)
            put("lat", pose.lat ?: JSONObject.NULL)
            put("lon", pose.lon ?: JSONObject.NULL)
            put("gnss_accuracy_m", pose.gnssAccuracyM?.toDouble() ?: JSONObject.NULL)
            put("gnss_age_ms", pose.gnssAgeMs ?: JSONObject.NULL)
            put("pitch_deg", pose.pitchDeg?.toDouble() ?: JSONObject.NULL)
            put("roll_deg", pose.rollDeg?.toDouble() ?: JSONObject.NULL)
            put("yaw_deg", pose.yawDeg?.toDouble() ?: JSONObject.NULL)
            put("heading_source", pose.headingSource ?: JSONObject.NULL)
        }
    }

    /** Text for the results card under the image preview. */
    fun summaryText(laneId: Int, pose: FusedPose?, origin: GroundOrigin?, hazards: List<Hazard>): String = buildString {
        appendLine("Lane: $laneId · ${LANE_LABELS.getOrNull(laneId) ?: "unknown"}")
        appendLine("Densities: pending new segmentation model")

        if (pose?.lat != null && pose.lon != null) {
            val acc = pose.gnssAccuracyM?.let { " ±%.0f m".format(it) } ?: ""
            appendLine("Position: %.6f, %.6f%s".format(pose.lat, pose.lon, acc))
        } else {
            appendLine("Position: no GNSS")
        }
        if (pose?.pitchDeg != null && pose.rollDeg != null) {
            appendLine("Pitch %.1f° · Roll %.1f°".format(pose.pitchDeg, pose.rollDeg))
        }
        if (pose?.yawDeg != null) {
            appendLine("Heading %.0f° (%s)".format(pose.yawDeg, pose.headingSource ?: "?"))
        } else if (pose?.lat != null) {
            appendLine("Heading: unknown, so hazards use the camera position")
        }

        if (origin != null) {
            val vertical = if (origin.source == "imu") "IMU vertical" else "road normal"
            val angle = origin.imuPlaneAngleDeg?.let { " (IMU vs road %.1f°)".format(it) } ?: ""
            appendLine("Distance origin: ground below phone, %.2f m down via %s%s".format(
                origin.cameraHeightMeters, vertical, angle
            ))
        }

        if (hazards.isEmpty()) {
            append("Hazards: none")
        } else {
            appendLine("Hazards: ${hazards.size}")
            hazards.forEachIndexed { i, h ->
                val where = if (h.lat != null && h.lon != null) " @ %.6f, %.6f".format(h.lat, h.lon) else ""
                append("  #${i + 1} ${h.type} ${h.heightCm} cm · %.1f m · %s%s".format(
                    h.distanceM, severityLabel(h.severity), where
                ))
                if (i < hazards.lastIndex) appendLine()
            }
        }
    }

    /**
     * For gallery images, reads the capture time, GPS position and (if the camera app wrote it)
     * the compass direction the camera faced (GPSImgDirection) from EXIF. EXIF has no
     * pitch/roll.
     */
    fun poseFromExif(exif: ExifInterface): FusedPose? {
        val latLong = exif.latLong
        val dateStr = exif.getAttribute(ExifInterface.TAG_DATETIME_ORIGINAL)
            ?: exif.getAttribute(ExifInterface.TAG_DATETIME)
        val unixMs = dateStr?.let {
            try {
                SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US).parse(it)?.time
            } catch (_: Exception) {
                null
            }
        }
        if (latLong == null && unixMs == null) return null
        val direction = exif.getAttributeDouble(ExifInterface.TAG_GPS_IMG_DIRECTION, Double.NaN)
            .takeIf { it.isFinite() }
            ?.let { (((it % 360.0) + 360.0) % 360.0).toFloat() }
        return FusedPose(
            tExpNanos = -1L,
            unixTimeMillis = unixMs ?: System.currentTimeMillis(),
            lat = latLong?.get(0),
            lon = latLong?.get(1),
            gnssAccuracyM = null,
            gnssAgeMs = null,
            pitchDeg = null,
            rollDeg = null,
            yawDeg = direction,
            headingSource = if (direction != null) "exif" else null
        )
    }
}
