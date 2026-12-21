package dev.lmflow.camerax

import android.app.Application
import androidx.lifecycle.AndroidViewModel

/**
 * Retains the native LMFlow Graph across Activity configuration changes (e.g. screen rotation)
 * so pause/resume cycles exercise lmflow_graph_reset() instead of rebuilding the graph from YAML.
 */
class CameraPipelineViewModel(application: Application) : AndroidViewModel(application) {

    private var engine: LmFlowVisionEngine? = null
    private var paused = false

    @Synchronized
    fun ensureStarted(): LmFlowVisionEngine {
        val existing = engine
        if (existing != null) {
            if (paused) {
                check(existing.resume()) { "lmflow_graph_reset() / start() failed on resume" }
                paused = false
            }
            return existing
        }
        val yaml = getApplication<Application>().assets
            .open("vision_pipeline.yaml")
            .bufferedReader()
            .use { it.readText() }
        val created = LmFlowVisionEngine.create(yaml)
        engine = created
        paused = false
        return created
    }

    @Synchronized
    fun pausePipeline() {
        val existing = engine ?: return
        if (!paused) {
            existing.pause()
            paused = true
        }
    }

    @Synchronized
    fun resetSession(): Boolean {
        val existing = engine ?: return false
        if (!existing.pause()) return false
        val ok = existing.resume()
        paused = !ok
        return ok
    }

    @Synchronized
    override fun onCleared() {
        engine?.close()
        engine = null
        paused = false
    }
}
