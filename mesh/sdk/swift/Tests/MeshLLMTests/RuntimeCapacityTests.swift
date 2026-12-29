import Foundation
import XCTest
@testable import MeshLLM

final class RuntimeCapacityTests: XCTestCase {
    func testRuntimeMetricsPreserveAbsentAndIdleValues() async throws {
        let node = Node(handle: CapacityHandle())
        let samples = try await node.runtimeMetrics("exact-serving-id")
        let sample = try XCTUnwrap(samples.first)
        XCTAssertNil(sample.sharedKvPool)
        XCTAssertNil(sample.l2)
        XCTAssertEqual(sample.l3?.usedBytes, 0)
        XCTAssertEqual(sample.l3?.bytesWritten, 23)
        XCTAssertNil(sample.activeRequests)
        XCTAssertEqual(sample.waitingRequests, 0)
        XCTAssertEqual(sample.decodeTokensPerSecond, 0.0)
        XCTAssertEqual(sample.decodeCapturedAtUnixMs, 7)
    }

    func testCapacityPreservesUnsignedValuesChangesUnavailabilityAndErrors() async throws {
        let node = Node(handle: CapacityHandle())
        let firstValue = try await node.runtimeCapacity("org/model@revision#profile")
        let first = try XCTUnwrap(firstValue)
        XCTAssertEqual(first.executionLanes, 2)
        XCTAssertEqual(first.contextTokensPerLane, UInt64.max / 2)
        XCTAssertEqual(first.contextPoolTokens, UInt64.max - 1)
        XCTAssertEqual(first.capturedAtUnixMs, UInt64.max)
        let smallerValue = try await node.runtimeCapacity("org/model@revision#profile")
        let smaller = try XCTUnwrap(smallerValue)
        XCTAssertEqual(smaller.executionLanes, 1)
        XCTAssertEqual(smaller.contextTokensPerLane, 4096)
        XCTAssertEqual(smaller.contextPoolTokens, 4096)
        XCTAssertEqual(smaller.capturedAtUnixMs, 123)
        let unavailable = try await node.runtimeCapacity("org/model@revision#profile")
        XCTAssertNil(unavailable)
        do {
            _ = try await node.runtimeCapacity("org/model@revision#profile")
            XCTFail("stopped nodes must fail")
        } catch FfiError.HostUnavailable { }
    }
}

private final class CapacityHandle: MeshNodeHandle, @unchecked Sendable {
    private let lock = NSLock()
    private var reads = 0

    init() { super.init(noHandle: MeshNodeHandle.NoHandle()) }
    required init(unsafeFromHandle handle: UInt64) { super.init(unsafeFromHandle: handle) }

    override func runtimeMetrics(model: String) throws -> [RuntimeMetricsNative] {
        XCTAssertEqual(model, "exact-serving-id")
        return [RuntimeMetricsNative(instanceId: "instance", capturedAtUnixMs: 123,
            sharedKvPool: nil, l2: nil, l3: CacheTierNative(usedBytes: 0, budgetBytes: 4096,
                hits: 0, misses: 1, bytesRead: nil, bytesWritten: 23),
            activeRequests: nil, waitingRequests: 0,
            decodeTokensPerSecond: 0.0, decodeCapturedAtUnixMs: 7)]
    }

    override func runtimeCapacity(model: String) throws -> RuntimeCapacityNative? {
        lock.lock()
        defer { lock.unlock() }
        XCTAssertEqual(model, "org/model@revision#profile")
        reads += 1
        switch reads {
        case 1:
            return RuntimeCapacityNative(executionLanes: 2, contextTokensPerLane: UInt64.max / 2,
                contextPoolTokens: UInt64.max - 1, capturedAtUnixMs: UInt64.max)
        case 2:
            return RuntimeCapacityNative(executionLanes: 1, contextTokensPerLane: 4096,
                contextPoolTokens: 4096, capturedAtUnixMs: 123)
        case 3: return nil
        default: throw FfiError.HostUnavailable("node is not running")
        }
    }
}
