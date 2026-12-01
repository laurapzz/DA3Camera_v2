package com.example.da3camera

import androidx.exifinterface.media.ExifInterface
import org.junit.Assert.assertEquals
import org.junit.Test

class IntrinsicsUtilsTest {

    private val eps = 1e-3f

    @Test
    fun fullArrayFullResolution_isUnchanged() {
        val k = IntrinsicsUtils.cameraToImageIntrinsics(
            fx = 3000f, fy = 3001f, cx = 2010f, cy = 1495f,
            arrayWidth = 4000, arrayHeight = 3000,
            cropLeft = 0, cropTop = 0, cropRight = 4000, cropBottom = 3000,
            zoomRatio = 1f,
            jpegWidth = 4000, jpegHeight = 3000,
            exifOrientation = ExifInterface.ORIENTATION_NORMAL
        ).intrinsics
        assertEquals(3000f, k.fx, eps); assertEquals(3001f, k.fy, eps)
        assertEquals(2010f, k.cx, eps); assertEquals(1495f, k.cy, eps)
    }

    @Test
    fun unknownCropAndZoom_isUnchanged() {
        val k = IntrinsicsUtils.cameraToImageIntrinsics(
            fx = 3000f, fy = 3000f, cx = 2000f, cy = 1500f,
            arrayWidth = 4000, arrayHeight = 3000,
            cropLeft = -1, cropTop = -1, cropRight = -1, cropBottom = -1,
            zoomRatio = Float.NaN,
            jpegWidth = 4000, jpegHeight = 3000,
            exifOrientation = ExifInterface.ORIENTATION_UNDEFINED
        ).intrinsics
        assertEquals(3000f, k.fx, eps); assertEquals(2000f, k.cx, eps); assertEquals(1500f, k.cy, eps)
    }

    @Test
    fun binned50MpSensor_halvesIntrinsics() {
        val k = IntrinsicsUtils.cameraToImageIntrinsics(
            fx = 6000f, fy = 6000f, cx = 4080f, cy = 3060f,
            arrayWidth = 8160, arrayHeight = 6120,
            cropLeft = 0, cropTop = 0, cropRight = 8160, cropBottom = 6120,
            zoomRatio = 1f,
            jpegWidth = 4080, jpegHeight = 3060,
            exifOrientation = ExifInterface.ORIENTATION_NORMAL
        ).intrinsics
        assertEquals(3000f, k.fx, eps); assertEquals(2040f, k.cx, eps); assertEquals(1530f, k.cy, eps)
    }

    @Test
    fun sixteenByNineOutput_shiftsCy() {
        // 4:3 array, 16:9 JPEG at full width: 375 rows are cut from top and bottom.
        val k = IntrinsicsUtils.cameraToImageIntrinsics(
            fx = 3000f, fy = 3000f, cx = 2000f, cy = 1500f,
            arrayWidth = 4000, arrayHeight = 3000,
            cropLeft = 0, cropTop = 0, cropRight = 4000, cropBottom = 3000,
            zoomRatio = 1f,
            jpegWidth = 4000, jpegHeight = 2250,
            exifOrientation = ExifInterface.ORIENTATION_NORMAL
        ).intrinsics
        assertEquals(3000f, k.fx, eps); assertEquals(2000f, k.cx, eps); assertEquals(1125f, k.cy, eps)
    }

    @Test
    fun rotate90_matchesPreviousBehaviour() {
        val k = IntrinsicsUtils.cameraToImageIntrinsics(
            fx = 3000f, fy = 3100f, cx = 2010f, cy = 1495f,
            arrayWidth = 4000, arrayHeight = 3000,
            cropLeft = 0, cropTop = 0, cropRight = 4000, cropBottom = 3000,
            zoomRatio = 1f,
            jpegWidth = 4000, jpegHeight = 3000,
            exifOrientation = ExifInterface.ORIENTATION_ROTATE_90
        ).intrinsics
        assertEquals(3100f, k.fx, eps); assertEquals(3000f, k.fy, eps)
        assertEquals(2999f - 1495f, k.cx, eps); assertEquals(2010f, k.cy, eps)
    }
}
