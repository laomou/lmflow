package dev.lmflow

internal object NativeBridge {
    init {
        System.loadLibrary("lmflow_jni")
    }

    external fun abiVersion(): Int
    external fun installPlatformLogSink()
    external fun setLogCallback(callback: LogCallback?)
    external fun typeId(stableName: String): Long
    external fun typeName(typeId: Long): String
    external fun loadPlugin(path: String)
    external fun verifyPlugin(path: String): PluginInfo

    external fun packetFromI64(value: Long, timestamp: Long): Long
    external fun packetFromF64(value: Double, timestamp: Long): Long
    external fun packetFromBool(value: Boolean, timestamp: Long): Long
    external fun packetFromString(value: String, timestamp: Long): Long
    external fun packetFromBytes(data: ByteArray, timestamp: Long): Long
    external fun packetFromBuffer(data: ByteArray, shape: LongArray, dtype: Int, timestamp: Long): Long
    external fun packetClone(handle: Long): Long
    external fun packetDrop(handle: Long)
    external fun packetTimestamp(handle: Long): Long
    external fun packetTypeId(handle: Long): Long
    external fun packetAsI64(handle: Long): Long
    external fun packetAsF64(handle: Long): Double
    external fun packetAsBool(handle: Long): Boolean
    external fun packetAsString(handle: Long): String
    external fun packetAsBytes(handle: Long): ByteArray
    external fun packetAsBuffer(handle: Long): BufferData
    external fun packetSetMetadataStr(handle: Long, key: String, value: String)
    external fun packetSetMetadataI64(handle: Long, key: String, value: Long)
    external fun packetSetMetadataF64(handle: Long, key: String, value: Double)
    external fun packetSetMetadataBool(handle: Long, key: String, value: Boolean)
    external fun packetMetadataStr(handle: Long, key: String): String?
    external fun packetMetadataI64(handle: Long, key: String): Long?
    external fun packetMetadataF64(handle: Long, key: String): Double?
    external fun packetMetadataBool(handle: Long, key: String): Boolean?
    external fun packetDebugString(handle: Long): String

    external fun graphFromYaml(yaml: String): Long
    external fun graphFromYamlFile(path: String): Long
    external fun graphFree(handle: Long)
    external fun graphStart(handle: Long)
    external fun graphReset(handle: Long)
    external fun graphUpdateNodeOptions(
        handle: Long,
        node: String,
        optionsJson: String,
        mode: Int,
        effectiveTs: Long,
    ): Long
    external fun graphNodeOptions(handle: Long, node: String): NodeOptions
    external fun graphPause(handle: Long)
    external fun graphResume(handle: Long)
    external fun graphCancel(handle: Long)
    external fun graphShutdown(handle: Long)
    external fun graphWaitDone(handle: Long)
    external fun graphWaitDoneTimeout(handle: Long, timeoutMs: Long): Boolean
    external fun graphWaitIdle(handle: Long)
    external fun graphWaitIdleTimeout(handle: Long, timeoutMs: Long): Boolean
    external fun graphCloseInput(handle: Long, port: String)
    external fun graphCloseAllInputs(handle: Long)
    external fun graphSetSidePacket(handle: Long, name: String, packetHandle: Long)
    external fun graphState(handle: Long): Int
    external fun graphTotalQueued(handle: Long): Long
    external fun graphInputPorts(handle: Long): Array<String>
    external fun graphOutputPorts(handle: Long): Array<String>
    external fun graphNodeNames(handle: Long): Array<String>
    external fun graphNodeStats(handle: Long, nodeIndex: Int): NodeStats
    external fun graphCounterValue(handle: Long, name: String): Long
    external fun graphCounterNames(handle: Long): Array<String>
    external fun graphDump(handle: Long): String
    external fun graphToDot(handle: Long, view: Int): String
    external fun graphToChromeTrace(handle: Long): String
    external fun graphObserve(handle: Long, port: String, observer: PacketObserver)

    external fun graphInputOpen(handle: Long, port: String): Long
    external fun inputSend(inputHandle: Long, packetHandle: Long)
    external fun inputTrySend(inputHandle: Long, packetHandle: Long): Boolean
    external fun inputClose(inputHandle: Long)
    external fun inputFree(inputHandle: Long)

    external fun graphAddPoller(handle: Long, port: String, capacity: Int, overflowPolicy: Int): Long
    external fun pollerNext(pollerHandle: Long): Long
    external fun pollerTryNext(pollerHandle: Long): Long
    external fun pollerNextTimeout(pollerHandle: Long, timeoutMs: Long): Long
    external fun pollerDroppedCount(pollerHandle: Long): Long
    external fun pollerFree(pollerHandle: Long)
}
