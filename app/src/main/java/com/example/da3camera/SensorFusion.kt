package com.example.da3camera

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import androidx.core.content.ContextCompat
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import android.view.Surface

/** GNSS fix, timestamped on the SystemClock.elapsedRealtimeNanos() clock. */
data class GnssSample(
    val tNanos: Long,
    val lat: Double,
    val lon: Double,
    val accuracyM: Float?,
    val speedMps: Float?,
    val bearingDeg: Float?
)

/** Camera orientation in degrees, timestamped on the elapsedRealtimeNanos() clock. */
data class ImuSample(
    val tNanos: Long,
    val pitchDeg: Float,
    val rollDeg: Float,
    val yawDeg: Float, // Compass heading of the camera's optical axis (0 = north, clockwise)
    val downDevice: FloatArray // Unit gravity ("down") vector in Android device axes
)

/** GNSS + IMU values interpolated to a frame's exposure time (T_exp). */
data class FusedPose(
    val tExpNanos: Long,          // elapsedRealtimeNanos clock
    val unixTimeMillis: Long,     // Wall-clock time of the exposure
    val lat: Double?,
    val lon: Double?,
    val gnssAccuracyM: Float?,
    val gnssAgeMs: Long?,         // |T_exp - nearest fix|; large values mean a stale position
    val pitchDeg: Float?,
    val rollDeg: Float?,
    val yawDeg: Float?,                     // Heading used to place hazards (see headingSource)
    val downDevice: FloatArray? = null,     // Gravity in Android device axes (from the IMU)
    val gravityDownCam: FloatArray? = null, // Gravity in the DA3 camera frame (x left, y up, z forward)
    val headingSource: String? = null       // "imu", "gnss_course" or "exif"; null = no heading
)

/** Fixed-capacity ring buffer: keeps only the newest [capacity] items. */
class RingBuffer<T>(private val capacity: Int) {
    private val items = ArrayDeque<T>(capacity)

    @Synchronized
    fun add(item: T) {
        if (items.size == capacity) items.removeFirst()
        items.addLast(item)
    }

    @Synchronized
    fun snapshot(): List<T> = items.toList()
}

/**
 * Keeps the last [BUFFER_SIZE] GNSS fixes and IMU orientation samples, and interpolates them
 * to a camera exposure timestamp. This lets the outputs use the position from when the photo
 * was exposed, not from when processing finished.
 */
class SensorFusionBuffer(private val context: Context) : SensorEventListener, LocationListener {

    companion object {
        private const val TAG = "DA3_FUSION"
        const val BUFFER_SIZE = 5

        // The rotation-vector sensor runs at ~50 Hz. Only one sample per interval is kept, so
        // the 5-slot buffer covers ~1 s, which is more than the photo capture latency.
        private const val IMU_MIN_SPACING_NS = 200_000_000L

        // A fix older than this is only extrapolated along speed/bearing, never further.
        private const val MAX_GNSS_EXTRAPOLATION_NS = 2_000_000_000L
    }

    private val gnss = RingBuffer<GnssSample>(BUFFER_SIZE)
    private val imu = RingBuffer<ImuSample>(BUFFER_SIZE)
    private var lastImuNs = 0L

    private val sensorManager = context.getSystemService(SensorManager::class.java)
    private val locationManager = context.getSystemService(LocationManager::class.java)

    private val rotation = FloatArray(9)
    private val remapped = FloatArray(9)
    private val orientation = FloatArray(3)

    fun hasLocationPermission(): Boolean =
        ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) ==
            PackageManager.PERMISSION_GRANTED

    @SuppressLint("MissingPermission")
    fun start() {
        sensorManager?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        } ?: Log.w(TAG, "No rotation-vector sensor available")

        if (!hasLocationPermission()) {
            Log.w(TAG, "Fine location permission not granted; GNSS disabled")
            return
        }
        val lm = locationManager ?: return
        for (provider in listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER)) {
            if (lm.isProviderEnabled(provider)) {
                lm.requestLocationUpdates(provider, 200L, 0f, this, Looper.getMainLooper())
            }
        }
        // Seed the buffer so a photo taken before the first fresh fix still gets a position.
        lm.getLastKnownLocation(LocationManager.GPS_PROVIDER)?.let { onLocationChanged(it) }
    }

    fun stop() {
        sensorManager?.unregisterListener(this)
        locationManager?.removeUpdates(this)
    }

    override fun onLocationChanged(location: Location) {
        // Network fixes are only used when no GNSS fix is buffered.
        if (location.provider == LocationManager.NETWORK_PROVIDER &&
            gnss.snapshot().any { it.accuracyM != null && it.accuracyM < 50f }
        ) return

        gnss.add(
            GnssSample(
                tNanos = location.elapsedRealtimeNanos,
                lat = location.latitude,
                lon = location.longitude,
                accuracyM = if (location.hasAccuracy()) location.accuracy else null,
                speedMps = if (location.hasSpeed()) location.speed else null,
                bearingDeg = if (location.hasBearing()) location.bearing else null
            )
        )
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type != Sensor.TYPE_ROTATION_VECTOR) return
        if (event.timestamp - lastImuNs < IMU_MIN_SPACING_NS) return
        lastImuNs = event.timestamp

        SensorManager.getRotationMatrixFromVector(rotation, event.values)
        // rotation maps device to world (z up), so world "down" in device axes is -(third row).
        val down = floatArrayOf(-rotation[6], -rotation[7], -rotation[8])

        // The phone is upright with the rear camera facing forward. Remap so that azimuth
        // is the heading of the optical axis and pitch is the camera's tilt.
        SensorManager.remapCoordinateSystem(rotation, SensorManager.AXIS_X, SensorManager.AXIS_Z, remapped)
        SensorManager.getOrientation(remapped, orientation)

        imu.add(
            ImuSample(
                tNanos = event.timestamp,
                yawDeg = normalizeDeg(Math.toDegrees(orientation[0].toDouble()).toFloat()),
                pitchDeg = Math.toDegrees(orientation[1].toDouble()).toFloat(),
                rollDeg = Math.toDegrees(orientation[2].toDouble()).toFloat(),
                downDevice = down
            )
        )
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    /** Interpolates the buffered GNSS/IMU values to [tExpNanos] (elapsedRealtimeNanos clock). */
    fun poseAt(tExpNanos: Long): FusedPose {
        val nowNs = SystemClock.elapsedRealtimeNanos()
        val unixMs = System.currentTimeMillis() - (nowNs - tExpNanos) / 1_000_000L

        val g = interpolateGnss(gnss.snapshot(), tExpNanos)
        val i = interpolateImu(imu.snapshot(), tExpNanos)

        // Heading: IMU compass first. Without it, use the GNSS course while moving
        // (below ~1 m/s the GNSS bearing is noise).
        val gnssCourse = g?.takeIf { (it.speedMps ?: 0f) > 1f }?.bearingDeg
        val heading = i?.yawDeg ?: gnssCourse
        val headingSource = when {
            i?.yawDeg != null -> "imu"
            gnssCourse != null -> "gnss_course"
            else -> null
        }
        if (headingSource == null) Log.w(TAG, "No heading at T_exp: hazards will use the camera position")

        return FusedPose(
            tExpNanos = tExpNanos,
            unixTimeMillis = unixMs,
            lat = g?.lat,
            lon = g?.lon,
            gnssAccuracyM = g?.accuracyM,
            gnssAgeMs = g?.let { abs(tExpNanos - it.tNanos) / 1_000_000L },
            pitchDeg = i?.pitchDeg,
            rollDeg = i?.rollDeg,
            yawDeg = heading,
            downDevice = i?.downDevice,
            headingSource = headingSource
        )
    }

    private fun interpolateGnss(samples: List<GnssSample>, t: Long): GnssSample? {
        if (samples.isEmpty()) return null
        val sorted = samples.sortedBy { it.tNanos }

        val after = sorted.firstOrNull { it.tNanos >= t }
        val before = sorted.lastOrNull { it.tNanos <= t }

        if (before != null && after != null && after.tNanos != before.tNanos) {
            val f = (t - before.tNanos).toDouble() / (after.tNanos - before.tNanos)
            return before.copy(
                tNanos = t,
                lat = before.lat + (after.lat - before.lat) * f,
                lon = before.lon + (after.lon - before.lon) * f
            )
        }

        // T_exp is newer than every fix (GNSS usually runs at 1 Hz): dead-reckon with speed/bearing.
        val ref = before ?: after!!
        val dt = (t - ref.tNanos).coerceIn(-MAX_GNSS_EXTRAPOLATION_NS, MAX_GNSS_EXTRAPOLATION_NS)
        if (dt > 0 && ref.speedMps != null && ref.bearingDeg != null) {
            val distM = ref.speedMps * dt / 1e9
            val (lat, lon) = GeoUtils.offset(ref.lat, ref.lon, ref.bearingDeg.toDouble(), distM)
            return ref.copy(tNanos = ref.tNanos, lat = lat, lon = lon)
        }
        return ref
    }

    private fun interpolateImu(samples: List<ImuSample>, t: Long): ImuSample? {
        if (samples.isEmpty()) return null
        val sorted = samples.sortedBy { it.tNanos }
        val after = sorted.firstOrNull { it.tNanos >= t }
        val before = sorted.lastOrNull { it.tNanos <= t }
        if (before == null || after == null || after.tNanos == before.tNanos) return before ?: after

        val f = (t - before.tNanos).toFloat() / (after.tNanos - before.tNanos)
        fun lerp(a: Float, b: Float) = a + (b - a) * f
        // Yaw wraps at 360°, so interpolate along the shortest arc.
        val dYaw = ((after.yawDeg - before.yawDeg + 540f) % 360f) - 180f
        val down = FloatArray(3) { k -> lerp(before.downDevice[k], after.downDevice[k]) }
        val len = sqrt(down[0] * down[0] + down[1] * down[1] + down[2] * down[2])
        if (len > 1e-6f) for (k in 0..2) down[k] /= len
        return ImuSample(
            tNanos = t,
            pitchDeg = lerp(before.pitchDeg, after.pitchDeg),
            rollDeg = lerp(before.rollDeg, after.rollDeg),
            yawDeg = normalizeDeg(before.yawDeg + dYaw * f),
            downDevice = down
        )
    }

    private fun normalizeDeg(d: Float) = ((d % 360f) + 360f) % 360f
}

object GeoUtils {
    private const val EARTH_RADIUS_M = 6_371_000.0

    /** Moves a point [distanceM] metres along [bearingDeg] (small-distance approximation). */
    fun offset(lat: Double, lon: Double, bearingDeg: Double, distanceM: Double): Pair<Double, Double> {
        val b = Math.toRadians(bearingDeg)
        val dLat = distanceM * cos(b) / EARTH_RADIUS_M
        val dLon = distanceM * sin(b) / (EARTH_RADIUS_M * cos(Math.toRadians(lat)))
        return Pair(lat + Math.toDegrees(dLat), lon + Math.toDegrees(dLon))
    }

    /**
     * Converts a Camera2 SENSOR_TIMESTAMP to the elapsedRealtimeNanos clock. Location and
     * SensorEvent timestamps use that clock. On TIMESTAMP_SOURCE_UNKNOWN devices the
     * camera uses uptimeNanos, which stops while the device is in deep sleep.
     */
    fun cameraTimestampToElapsedRealtime(context: Context, cameraId: String?, sensorTimestamp: Long): Long {
        val source = try {
            cameraId?.let {
                context.getSystemService(CameraManager::class.java)
                    .getCameraCharacteristics(it)
                    .get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
            }
        } catch (_: Exception) {
            null
        }
        if (source == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME) return sensorTimestamp
        val offset = SystemClock.elapsedRealtimeNanos() - System.nanoTime() // nanoTime == uptime base
        return sensorTimestamp + offset
    }

    /**
     * Converts a vector from Android device axes (X right, Y top, Z out of the screen) to the
     * frame RansacUtils.backprojectPoint uses for the upright rear-camera image: x left,
     * y up, z forward. CameraX orients the JPEG to [displayRotation], so the image axes
     * follow the screen axes for that rotation.
     */
    fun deviceToCameraFrame(v: FloatArray, displayRotation: Int): FloatArray {
        val (screenRight, screenUp) = when (displayRotation) {
            Surface.ROTATION_90 -> Pair(-v[1], v[0])
            Surface.ROTATION_180 -> Pair(-v[0], -v[1])
            Surface.ROTATION_270 -> Pair(v[1], -v[0])
            else -> Pair(v[0], v[1])
        }
        return floatArrayOf(-screenRight, screenUp, -v[2])
    }
}
