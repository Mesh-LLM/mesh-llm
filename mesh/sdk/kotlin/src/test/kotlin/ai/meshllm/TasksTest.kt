package ai.meshllm

import io.mockk.coEvery
import io.mockk.every
import io.mockk.mockk
import io.mockk.verify
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Test
import uniffi.mesh_ffi.MeshNodeHandleInterface
import uniffi.mesh_ffi.TaskCancellationNative
import uniffi.mesh_ffi.TaskRequestNative
import uniffi.mesh_ffi.TaskResponseNative
import uniffi.mesh_ffi.TaskRoutingNative

class TasksTest {
    @Test
    fun forwardsTypedEmbeddingAndLocalRouting() = runTest {
        val handle = mockk<MeshNodeHandleInterface>()
        val cancellation = mockk<TaskCancellationNative>(relaxUnitFun = true)
        val request = TaskRequestNative.Embed(listOf("query"))
        val response = TaskResponseNative.Embed(listOf(listOf(0.5f)), null)
        coEvery {
            handle.runTaskNative("embedder", request, TaskRoutingNative.LOCAL_ONLY, cancellation)
        } returns response

        assertEquals(response, Node(handle).runTask("embedder", request, TaskRoutingNative.LOCAL_ONLY) { cancellation })
        verify(exactly = 1) { cancellation.destroy() }
    }

    @Test
    fun coroutineCancellationSignalsTheNativeRequest() = runTest {
        val handle = mockk<MeshNodeHandleInterface>()
        val cancellation = mockk<TaskCancellationNative>(relaxUnitFun = true)
        val started = CompletableDeferred<Unit>()
        every { cancellation.cancel() } answers { check(started.isCompleted) }
        coEvery { handle.runTaskNative(any(), any(), any(), cancellation) } coAnswers {
            started.complete(Unit)
            awaitCancellation()
        }

        val job = launch {
            Node(handle).runTask("embedder", TaskRequestNative.Embed(listOf("query")), TaskRoutingNative.LOCAL_FIRST) {
                cancellation
            }
        }
        started.await()
        job.cancelAndJoin()
        verify(exactly = 1) { cancellation.cancel() }
        verify(exactly = 1) { cancellation.destroy() }
    }
}
