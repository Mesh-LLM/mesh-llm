package ai.meshllm

data class SharedKvPool(
    val usedCells: ULong,
    val totalCells: ULong,
    val capturedAtUnixMs: ULong,
)

data class RuntimeMetrics(
    val instanceId: String,
    val capturedAtUnixMs: ULong,
    val sharedKvPool: SharedKvPool?,
    val activeRequests: ULong?,
    val waitingRequests: ULong?,
    val decodeTokensPerSecond: Double?,
    val decodeCapturedAtUnixMs: ULong? = null,
)
