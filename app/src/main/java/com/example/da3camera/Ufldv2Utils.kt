package com.example.da3camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.PointF
import android.util.Log

object Ufldv2Utils {
    private const val TAG = "UFLDV2"
    private const val DETECTION_LINE_POINT = 3222
    private var laneDetector: LaneDetector? = null

    fun initialize(context: Context) {
        if (laneDetector != null) return
        try {
            laneDetector = LaneDetector(context)
            Log.d(TAG, "LaneDetector initialized successfully")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize LaneDetector", e)
        }
    }

    data class LaneResult(
        val maskBytes: ByteArray,
        val leftLane: ArrayList<PointF>,
        val rightLane: ArrayList<PointF>,
        val leftBottomX: Float,
        val rightBottomX: Float,
        val detectedLeftLane: List<PointF> = leftLane,
        val detectedRightLane: List<PointF> = rightLane
    )

    fun generateLaneResult(bitmap: Bitmap, targetWidth: Int, targetHeight: Int): LaneResult {
        val detector = laneDetector ?: run {
            Log.w(TAG, "LaneDetector was null during generateLaneResult, attempting lazy init")
            return LaneResult(
                ByteArray(targetWidth * targetHeight),
                ArrayList(),
                ArrayList(),
                0f,
                0f,
                emptyList(),
                emptyList()
            )
        }

        val argbBitmap = if (bitmap.config != Bitmap.Config.ARGB_8888) {
            bitmap.copy(Bitmap.Config.ARGB_8888, true)
        } else {
            bitmap
        }

        var detectionCrop: Bitmap? = null
        try {
            val cropHeight = minOf(DETECTION_LINE_POINT, argbBitmap.height)
            detectionCrop = Bitmap.createBitmap(
                argbBitmap,
                0,
                0,
                argbBitmap.width,
                cropHeight
            )

            val detectionResult = detector.detectLanes(detectionCrop)
            val leftPts = detectionResult.leftLane
            val rightPts = detectionResult.rightLane
            val rawLeft = detectionResult.rawLeftLane
            val rawRight = detectionResult.rawRightLane

            if (leftPts.isEmpty() || rightPts.isEmpty()) {
                val emptyList = ArrayList<PointF>()
                return LaneResult(
                    ByteArray(targetWidth * targetHeight),
                    emptyList,
                    emptyList,
                    0f,
                    0f,
                    rawLeft,
                    rawRight
                )
            }

            val roiResult = RoiMaskGenerator.generateLaneRoi(argbBitmap, leftPts, rightPts)
            val maskBytes = if (roiResult != null) {
                bitmapToByteArray(roiResult.binaryMask, targetWidth, targetHeight, 0, 0, targetWidth, targetHeight)
            } else {
                ByteArray(targetWidth * targetHeight)
            }

            val leftArrayList = ArrayList(leftPts)
            val rightArrayList = ArrayList(rightPts)
            val leftBottomX = leftPts.maxByOrNull { it.y }?.x ?: 0f
            val rightBottomX = rightPts.maxByOrNull { it.y }?.x ?: 0f

            return LaneResult(
                maskBytes = maskBytes,
                leftLane = leftArrayList,
                rightLane = rightArrayList,
                leftBottomX = leftBottomX,
                rightBottomX = rightBottomX,
                detectedLeftLane = rawLeft,
                detectedRightLane = rawRight
            )
        } catch (e: Exception) {
            Log.e(TAG, "Error in generateLaneResult using LaneDetector", e)
            val emptyList = ArrayList<PointF>()
            return LaneResult(
                ByteArray(targetWidth * targetHeight),
                emptyList,
                emptyList,
                0f,
                0f,
                emptyList,
                emptyList
            )
        } finally {
            if (detectionCrop !== argbBitmap && detectionCrop != null) {
                detectionCrop.recycle()
            }
        }
    }

    fun generateRoiMask(bitmap: Bitmap, targetWidth: Int, targetHeight: Int): ByteArray {
        return generateLaneResult(bitmap, targetWidth, targetHeight).maskBytes
    }

    /**
     * Builds the bike-lane ROI mask on a [targetWidth] x [targetHeight] canvas. When the canvas is
     * the letterboxed DA3 input, pass the padding and the content size so the mask lines up with
     * the depth map. Padding stays 0 (outside the ROI).
     */
    fun generateRoiMaskFromLanes(
        bitmap: Bitmap,
        leftPts: List<PointF>,
        rightPts: List<PointF>,
        targetWidth: Int,
        targetHeight: Int,
        padLeft: Int = 0,
        padTop: Int = 0,
        contentWidth: Int = targetWidth,
        contentHeight: Int = targetHeight
    ): ByteArray {
        if (leftPts.isEmpty() || rightPts.isEmpty()) {
            return ByteArray(targetWidth * targetHeight)
        }
        val roiResult = RoiMaskGenerator.generateLaneRoi(bitmap, leftPts, rightPts)
        return if (roiResult != null) {
            bitmapToByteArray(
                roiResult.binaryMask, targetWidth, targetHeight,
                padLeft, padTop, contentWidth, contentHeight
            )
        } else {
            ByteArray(targetWidth * targetHeight)
        }
    }

    private fun bitmapToByteArray(
        maskBitmap: Bitmap,
        targetWidth: Int,
        targetHeight: Int,
        padLeft: Int,
        padTop: Int,
        contentWidth: Int,
        contentHeight: Int
    ): ByteArray {
        val scaled = if (maskBitmap.width != contentWidth || maskBitmap.height != contentHeight) {
            Bitmap.createScaledBitmap(maskBitmap, contentWidth, contentHeight, false)
        } else {
            maskBitmap
        }

        val bytes = ByteArray(targetWidth * targetHeight)
        val pixels = IntArray(contentWidth * contentHeight)
        scaled.getPixels(pixels, 0, contentWidth, 0, 0, contentWidth, contentHeight)

        for (y in 0 until contentHeight) {
            val ty = y + padTop
            if (ty !in 0 until targetHeight) continue
            for (x in 0 until contentWidth) {
                val tx = x + padLeft
                if (tx !in 0 until targetWidth) continue
                val r = (pixels[y * contentWidth + x] shr 16) and 0xFF
                bytes[ty * targetWidth + tx] = if (r > 128) 0xFF.toByte() else 0
            }
        }

        if (scaled !== maskBitmap) {
            scaled.recycle()
        }
        return bytes
    }
}
