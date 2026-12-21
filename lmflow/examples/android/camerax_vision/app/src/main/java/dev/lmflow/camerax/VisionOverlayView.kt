package dev.lmflow.camerax

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import kotlin.math.max

/**
 * Draws the 320x240 RGBA edge + ROI overlay bitmap returned by CameraVisionKernel
 * on top of PreviewView without per-frame allocations.
 */
class VisionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private var overlayBitmap: Bitmap? = null
    private var rotationDegrees: Int = 0
    private var mirrorHorizontal: Boolean = false
    private var overlayEnabled: Boolean = true

    private val drawMatrix = Matrix()
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG)

    fun setOverlayBitmap(bitmap: Bitmap) {
        overlayBitmap = bitmap
        invalidate()
    }

    fun setTransform(rotationDegrees: Int, mirrorHorizontal: Boolean) {
        if (this.rotationDegrees != rotationDegrees || this.mirrorHorizontal != mirrorHorizontal) {
            this.rotationDegrees = rotationDegrees
            this.mirrorHorizontal = mirrorHorizontal
            invalidate()
        }
    }

    fun setOverlayEnabled(enabled: Boolean) {
        if (overlayEnabled != enabled) {
            overlayEnabled = enabled
            invalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (!overlayEnabled) return
        val bmp = overlayBitmap ?: return
        if (width <= 0 || height <= 0 || bmp.width <= 0 || bmp.height <= 0) return

        val rotated = (rotationDegrees % 180) != 0
        val srcW = if (rotated) bmp.height.toFloat() else bmp.width.toFloat()
        val srcH = if (rotated) bmp.width.toFloat() else bmp.height.toFloat()
        // Match PreviewView's default FILL_CENTER scaling.
        val scale = max(width / srcW, height / srcH)

        drawMatrix.reset()
        drawMatrix.postTranslate(-bmp.width / 2f, -bmp.height / 2f)
        drawMatrix.postRotate(rotationDegrees.toFloat())
        if (mirrorHorizontal) {
            drawMatrix.postScale(-scale, scale)
        } else {
            drawMatrix.postScale(scale, scale)
        }
        drawMatrix.postTranslate(width / 2f, height / 2f)

        canvas.drawBitmap(bmp, drawMatrix, bitmapPaint)
    }
}
