package ai.meshllm

import uniffi.mesh_ffi.CacheTierNative

data class SharedKvPool(
    val usedCells: ULong,
    val totalCells: ULong,
    val capturedAtUnixMs: ULong,
)

data class CacheTier(
    val usedBytes: ULong?,
    val budgetBytes: ULong,
    val hits: ULong,
    val misses: ULong,
    val bytesRead: ULong?,
    val bytesWritten: ULong?,
) {
    internal constructor(value: CacheTierNative) : this(
        value.usedBytes, value.budgetBytes, value.hits, value.misses, value.bytesRead, value.bytesWritten,
    )
}

data class RuntimeMetrics(
    val instanceId: String,
    val capturedAtUnixMs: ULong,
    val sharedKvPool: SharedKvPool?,
    val activeRequests: ULong?,
    val waitingRequests: ULong?,
    val decodeTokensPerSecond: Double?,
    val decodeCapturedAtUnixMs: ULong? = null,
    val l2: CacheTier? = null,
    val l3: CacheTier? = null,
)
