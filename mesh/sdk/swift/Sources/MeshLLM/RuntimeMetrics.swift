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

public struct RuntimeMetrics: Sendable, Equatable {
    public let instanceId: String
    public let capturedAtUnixMs: UInt64
    public let sharedKvPool: SharedKvPool?
    public let activeRequests: UInt64?
    public let waitingRequests: UInt64?
    public let decodeTokensPerSecond: Double?
    public let decodeCapturedAtUnixMs: UInt64?

    internal init(_ value: RuntimeMetricsNative) {
        instanceId = value.instanceId
        capturedAtUnixMs = value.capturedAtUnixMs
        sharedKvPool = value.sharedKvPool.map(SharedKvPool.init)
        activeRequests = value.activeRequests
        waitingRequests = value.waitingRequests
        decodeTokensPerSecond = value.decodeTokensPerSecond
        decodeCapturedAtUnixMs = value.decodeCapturedAtUnixMs
    }
}
