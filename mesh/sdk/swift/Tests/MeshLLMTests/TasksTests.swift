import XCTest
@testable import MeshLLM

final class TasksTests: XCTestCase {
    func testStoppedNodeReturnsTypedTaskError() async throws {
        let node = try Node(mode: .combined, apiPort: 0, consolePort: 0)
        do {
            _ = try await node.runTask(
                model: "test-embedder", request: .embed(input: ["query"]), routing: .localOnly
            )
            XCTFail("a stopped node must fail native inference")
        } catch let TaskErrorNative.Failed(kind, _, _, message) {
            XCTAssertEqual(kind, .modelUnavailable)
            XCTAssertTrue(message.contains("node is not running"))
        }
    }
}
