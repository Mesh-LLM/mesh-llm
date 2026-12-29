package ai.meshllm

import io.mockk.every
import io.mockk.mockk
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.fail
import org.junit.Test
import uniffi.mesh_ffi.CacheTierNative
import uniffi.mesh_ffi.FfiException
import uniffi.mesh_ffi.MeshNodeHandleInterface
import uniffi.mesh_ffi.RuntimeCapacityNative
import uniffi.mesh_ffi.RuntimeMetricsNative

class RuntimeCapacityTest {
    @Test
    fun runtimeMetricsPreserveAbsentAndIdleValues() = runTest {
        val handle = mockk<MeshNodeHandleInterface>()
        val id = "exact-serving-id"
        every { handle.runtimeMetrics(id) } returns listOf(
            RuntimeMetricsNative(
                "instance", 123uL, null, null, CacheTierNative(0uL, 4096uL, 0uL, 1uL, null, 23uL),
                null, 0uL, 0.0, 7uL,
            ),
        )
        assertEquals(
            listOf(
                RuntimeMetrics("instance", 123uL, null, null, 0uL, 0.0, 7uL,
                    l3 = CacheTier(0uL, 4096uL, 0uL, 1uL, null, 23uL)),
            ),
            Node(handle).runtimeMetrics(id),
        )
    }

    @Test
    fun capacityPreservesUnsignedValuesChangesUnavailabilityAndErrors() = runTest {
        val handle = mockk<MeshNodeHandleInterface>()
        val id = "org/model@revision#profile"
        val failure = FfiException.HostUnavailable("node is not running")
        every { handle.runtimeCapacity(id) } returnsMany listOf(
            RuntimeCapacityNative(2uL, ULong.MAX_VALUE / 2uL, ULong.MAX_VALUE - 1uL, ULong.MAX_VALUE),
            RuntimeCapacityNative(1uL, 4096uL, 4096uL, 123uL),
            null,
        ) andThenThrows failure
        val node = Node(handle)
        assertEquals(LaneCapacity(2uL, ULong.MAX_VALUE / 2uL, ULong.MAX_VALUE - 1uL, ULong.MAX_VALUE), node.runtimeCapacity(id))
        assertEquals(LaneCapacity(1uL, 4096uL, 4096uL, 123uL), node.runtimeCapacity(id))
        assertNull(node.runtimeCapacity(id))
        try {
            node.runtimeCapacity(id)
            fail("stopped nodes must fail")
        } catch (error: FfiException.HostUnavailable) {
            assertEquals(failure.javaClass, error.javaClass)
            assertEquals(failure.message, error.message)
        }
    }
}
