# Keep JNI native bridge methods and CameraX ImageProxy.close() invoked from native release callbacks.
-keep class dev.lmflow.camerax.LmFlowVisionEngine {
    native <methods>;
}
-keep interface androidx.camera.core.ImageProxy {
    public void close();
}
