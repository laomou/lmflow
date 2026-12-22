package dev.lmflow.camerax

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Size
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import dev.lmflow.camerax.databinding.ActivityCameraPipelineBinding
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

class CameraPipelineActivity : AppCompatActivity() {

    private lateinit var binding: ActivityCameraPipelineBinding
    private val viewModel: CameraPipelineViewModel by viewModels()

    private lateinit var cameraExecutor: ExecutorService
    private lateinit var overlayBitmap: Bitmap
    private var visionEngine: LmFlowVisionEngine? = null

    private var lensFacing: Int = CameraSelector.LENS_FACING_BACK
    private var overlayVisible: Boolean = true
    @Volatile
    private var lastFrameRotationDeg: Int = 0

    private val uiHandler = Handler(Looper.getMainLooper())
    private val cameraFrameCounter = AtomicInteger(0)
    private var outputFrameCounter = 0
    private var fpsWindowStartMs = 0L
    private var measuredCameraFps = 0.0
    private var measuredOutputFps = 0.0

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                bindCameraUseCases()
            } else {
                binding.hudText.text = getString(R.string.camera_permission_denied)
            }
        }

    private val pollRunnable = object : Runnable {
        override fun run() {
            val engine = visionEngine
            if (engine != null) {
                val snap = engine.pollLatest(overlayBitmap)
                if (snap != null) {
                    if (snap.hasOverlay) {
                        outputFrameCounter++
                        binding.overlayView.setTransform(
                            rotationDegrees = lastFrameRotationDeg,
                            mirrorHorizontal = (lensFacing == CameraSelector.LENS_FACING_FRONT),
                        )
                        binding.overlayView.invalidate()
                    }
                    updateFpsWindow()
                    renderHud(snap)
                }
            }
            uiHandler.postDelayed(this, 33L)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityCameraPipelineBinding.inflate(layoutInflater)
        setContentView(binding.root)

        cameraExecutor = Executors.newSingleThreadExecutor()
        // Reusable 320x240 RGBA bitmap written directly via AndroidBitmap_lockPixels() in JNI.
        overlayBitmap = Bitmap.createBitmap(320, 240, Bitmap.Config.ARGB_8888)
        binding.overlayView.setOverlayBitmap(overlayBitmap)

        binding.btnToggleOverlay.setOnClickListener {
            overlayVisible = !overlayVisible
            binding.overlayView.setOverlayEnabled(overlayVisible)
            binding.btnToggleOverlay.text =
                getString(if (overlayVisible) R.string.overlay_on else R.string.overlay_off)
        }

        binding.btnFlipCamera.setOnClickListener {
            lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
                CameraSelector.LENS_FACING_FRONT
            } else {
                CameraSelector.LENS_FACING_BACK
            }
            if (hasCameraPermission()) {
                bindCameraUseCases()
            }
        }

        binding.btnResetGraph.setOnClickListener {
            val ok = viewModel.resetSession()
            Toast.makeText(
                this,
                if (ok) R.string.graph_reset_ok else R.string.graph_reset_failed,
                Toast.LENGTH_SHORT,
            ).show()
        }
    }

    override fun onResume() {
        super.onResume()
        visionEngine = viewModel.ensureStarted()
        fpsWindowStartMs = SystemClock.elapsedRealtime()
        cameraFrameCounter.set(0)
        outputFrameCounter = 0

        if (hasCameraPermission()) {
            bindCameraUseCases()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
        uiHandler.removeCallbacks(pollRunnable)
        uiHandler.post(pollRunnable)
    }

    override fun onPause() {
        uiHandler.removeCallbacks(pollRunnable)
        // Drains all in-flight ImageProxy zero-copy leases before leaving foreground;
        // onResume() calls lmflow_graph_reset() to restart cleanly without rebuilding the graph.
        viewModel.pausePipeline()
        super.onPause()
    }

    override fun onDestroy() {
        uiHandler.removeCallbacks(pollRunnable)
        cameraExecutor.shutdown()
        super.onDestroy()
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED

    private fun bindCameraUseCases() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder()
                .build()
                .also { it.surfaceProvider = binding.previewView.surfaceProvider }

            val resolutionSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(640, 480),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                    ),
                )
                .build()

            val imageAnalysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setImageQueueDepth(6)
                .build()

            imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
                lastFrameRotationDeg = imageProxy.imageInfo.rotationDegrees
                cameraFrameCounter.incrementAndGet()
                val engine = visionEngine
                if (engine != null) {
                    engine.submitImageProxy(imageProxy)
                } else {
                    imageProxy.close()
                }
            }

            val selector = CameraSelector.Builder()
                .requireLensFacing(lensFacing)
                .build()

            try {
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, selector, preview, imageAnalysis)
            } catch (exc: Exception) {
                binding.hudText.text = getString(R.string.camera_bind_error, exc.message)
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun updateFpsWindow() {
        val now = SystemClock.elapsedRealtime()
        val elapsedMs = now - fpsWindowStartMs
        if (elapsedMs >= 1000L) {
            val sec = elapsedMs / 1000.0
            measuredCameraFps = cameraFrameCounter.getAndSet(0) / sec
            measuredOutputFps = outputFrameCounter / sec
            outputFrameCounter = 0
            fpsWindowStartMs = now
        }
    }

    private fun renderHud(s: TelemetrySnapshot) {
        val metricsLine = s.metrics?.let { m ->
            String.format(
                Locale.US,
                "Scene: luma=%.0f  edges=%.1f%%  motion=%.1f  kernel=%dus",
                m.luma, m.edgeDensity * 100.0, m.motion, m.kernelUs,
            )
        } ?: "Scene: waiting for frames..."

        binding.hudText.text = String.format(
            Locale.US,
            "LMFlow v0.7.0 · Session #%d (Graph::reset)\n" +
                "FPS: cam=%.1f  out=%.1f  |  leases=%d  queued=%d\n" +
                "Resize: %.0fus avg (max %dus)  |  Vision: %.0fus avg (max %dus)\n" +
                "Drops: ingress=%d  poller=%d  |  processed=%d\n%s",
            s.session,
            measuredCameraFps,
            measuredOutputFps,
            s.activeLeases,
            s.queued,
            s.preprocessAvgUs,
            s.preprocessMaxUs,
            s.analyzeAvgUs,
            s.analyzeMaxUs,
            s.ingressDrops,
            s.pollerDrops,
            s.processed,
            metricsLine,
        )
    }
}
