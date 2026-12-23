# Keep JNI entry points invoked from liblmflow_jni.so
-keep class dev.lmflow.NativeBridge { *; }
-keep class dev.lmflow.LmFlowException {
    public <init>(int, java.lang.String);
}
-keep class dev.lmflow.NodeStats {
    public <init>(java.lang.String, java.lang.String, boolean, long, long, long, long, long, long, long, long, long);
}
-keep class dev.lmflow.BufferData {
    public <init>(byte[], long[], int);
}
-keep class dev.lmflow.NodeOptions {
    public <init>(java.lang.String, long);
}
-keep class dev.lmflow.PluginInfo {
    public <init>(int, int);
}
-keep interface dev.lmflow.PacketObserver { *; }
-keep interface dev.lmflow.LogCallback { *; }
