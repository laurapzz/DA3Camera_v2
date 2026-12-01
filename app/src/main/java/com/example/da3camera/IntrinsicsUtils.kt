package com.example.da3camera

import androidx.exifinterface.media.ExifInterface
import kotlin.math.max

/**
 * Converts Camera2 LENS_INTRINSIC_CALIBRATION into the pixel coordinates of the saved photo
 * after EXIF rotation, which is the bitmap DA3 sees.
 *
 * Camera2 reports the intrinsics in sensor-array pixels: the pre-correction active array when
 * distortion correction is OFF, the active array otherwise. SCALER_CROP_REGION uses the same
 * array. The JPEG is that crop region, center-cropped to the output aspect ratio and scaled
 * to the output resolution. So the steps are:
 *   1. map the crop region out of the zoom-ratio coordinate system (API 30+),
 *   2. take the output-aspect center crop of it,
 *   3. shift by the crop offset and scale to the JPEG resolution,
 *   4. rotate by the EXIF orientation.
 *
 * If the JPEG is the full array at full resolution (no crop, no zoom, same size), steps 1–3
 * leave the values unchanged.
 */
object IntrinsicsUtils {

    data class Conversion(
        val intrinsics: CameraIntrinsics,
        val description: String
    )

    fun cameraToImageIntrinsics(
        fx: Float, fy: Float, cx: Float, cy: Float,
        arrayWidth: Int, arrayHeight: Int,
        cropLeft: Int, cropTop: Int, cropRight: Int, cropBottom: Int, // -1 if unknown
        zoomRatio: Float,                                              // NaN if unknown
        jpegWidth: Int, jpegHeight: Int,                               // As stored (before EXIF rotation)
        exifOrientation: Int
    ): Conversion {
        // ---- 1. Crop region in array pixels ------------------------------------------------------
        var cL = 0f; var cT = 0f; var cW = arrayWidth.toFloat(); var cH = arrayHeight.toFloat()
        if (cropLeft >= 0 && cropTop >= 0 && cropRight > cropLeft && cropBottom > cropTop) {
            cL = cropLeft.toFloat(); cT = cropTop.toFloat()
            cW = (cropRight - cropLeft).toFloat(); cH = (cropBottom - cropTop).toFloat()
        }
        // With CONTROL_ZOOM_RATIO, the crop region uses a coordinate system where the full array
        // is the zoomed field of view. Map it back around the array center.
        val z = if (zoomRatio.isFinite() && zoomRatio > 0f) zoomRatio else 1f
        if (z != 1f) {
            cL = cL / z + arrayWidth * (1f - 1f / z) / 2f
            cT = cT / z + arrayHeight * (1f - 1f / z) / 2f
            cW /= z
            cH /= z
        }

        // ---- 2–3. Output-aspect center crop, then scale to JPEG pixels ---------------------------
        // The stream keeps the largest centered region of the crop with the JPEG's aspect ratio.
        val s = max(jpegWidth / cW, jpegHeight / cH)
        val offX = cL + (cW - jpegWidth / s) / 2f
        val offY = cT + (cH - jpegHeight / s) / 2f

        val sFx = fx * s
        val sFy = fy * s
        val sCx = (cx - offX) * s
        val sCy = (cy - offY) * s

        // ---- 4. EXIF rotation into the upright bitmap ---------------------------------------------
        val w = jpegWidth.toFloat()
        val h = jpegHeight.toFloat()
        val rotated = when (exifOrientation) {
            // 90° clockwise: x' = (H-1) - y, y' = x
            ExifInterface.ORIENTATION_ROTATE_90 -> CameraIntrinsics(sFy, sFx, (h - 1f) - sCy, sCx)
            ExifInterface.ORIENTATION_ROTATE_180 -> CameraIntrinsics(sFx, sFy, (w - 1f) - sCx, (h - 1f) - sCy)
            // 90° counter-clockwise: x' = y, y' = (W-1) - x
            ExifInterface.ORIENTATION_ROTATE_270 -> CameraIntrinsics(sFy, sFx, sCy, (w - 1f) - sCx)
            else -> CameraIntrinsics(sFx, sFy, sCx, sCy)
        }

        val description = "array=${arrayWidth}x$arrayHeight, crop=(%.0f,%.0f %.0fx%.0f), zoom=$z, ".format(cL, cT, cW, cH) +
            "jpeg=${jpegWidth}x$jpegHeight, scale=%.4f, offset=(%.1f,%.1f), exif=$exifOrientation | ".format(s, offX, offY) +
            "raw fx=$fx fy=$fy cx=$cx cy=$cy -> fx=${rotated.fx} fy=${rotated.fy} cx=${rotated.cx} cy=${rotated.cy}"
        return Conversion(rotated, description)
    }
}
