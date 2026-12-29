public struct SharedKvPool: Sendable, Equatable {
    public let usedCells: UInt64
    public let totalCells: UInt64
    public let capturedAtUnixMs: UInt64

    internal init(_ value: SharedKvPoolNative) {
        usedCells = value.usedCells
        totalCells = value.totalCells
        capturedAtUnixMs = value.capturedAtUnixMs
    }
}

public struct CacheTier: Sendable, Equatable {
    public let usedBytes: UInt64?
    public let budgetBytes: UInt64
    public let hits: UInt64
    public let misses: UInt64
    public let bytesRead: UInt64?
    public let bytesWritten: UInt64?

    internal init(_ value: CacheTierNative) {
        usedBytes = value.usedBytes
        budgetBytes = value.budgetBytes
        hits = value.hits
        misses = value.misses
        bytesRead = value.bytesRead
        bytesWritten = value.bytesWritten
    }
}

public struct RuntimeMetrics: Sendable, Equatable {
    public let instanceId: String
    public let capturedAtUnixMs: UInt64
    public let sharedKvPool: SharedKvPool?
    public let l2: CacheTier?
    public let l3: CacheTier?
    public let activeRequests: UInt64?
    public let waitingRequests: UInt64?
    public let decodeTokensPerSecond: Double?
    public let decodeCapturedAtUnixMs: UInt64?

    internal init(_ value: RuntimeMetricsNative) {
        instanceId = value.instanceId
        capturedAtUnixMs = value.capturedAtUnixMs
        sharedKvPool = value.sharedKvPool.map(SharedKvPool.init)
        l2 = value.l2.map(CacheTier.init)
        l3 = value.l3.map(CacheTier.init)
        activeRequests = value.activeRequests
        waitingRequests = value.waitingRequests
        decodeTokensPerSecond = value.decodeTokensPerSecond
        decodeCapturedAtUnixMs = value.decodeCapturedAtUnixMs
    }
}
