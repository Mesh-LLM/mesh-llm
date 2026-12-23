from __future__ import annotations

import asyncio
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from meshllm import Node, TaskError, TaskErrorKind, TaskRequest, TaskRouting, TaskUpload, _binding


class BindingAdmissionTests(unittest.TestCase):
    def tearDown(self) -> None:
        _binding._set_native_for_testing(None)

    def test_actual_generated_guard_and_version(self) -> None:
        _binding._set_native_for_testing(None)
        module = _binding.native()
        module._uniffi_check_api_checksums(module._UniffiLib)
        version = module.current_mesh_version()
        self.assertTrue(version)
        print("native_mesh_version=" + version)
        self.assertIs(module, _binding.native())

    def test_actual_checksum_mismatch_is_not_cached(self) -> None:
        _binding._set_native_for_testing(None)
        from meshllm._generated import mesh_ffi as generated

        class WrongChecksumLibrary:
            def uniffi_meshllm_ffi_checksum_func_create_node(self) -> int:
                return generated._UniffiLib.uniffi_meshllm_ffi_checksum_func_create_node() ^ 1

            def __getattr__(self, name: str) -> object:
                return getattr(generated._UniffiLib, name)

        bad = SimpleNamespace(
            _UniffiLib=WrongChecksumLibrary(),
            _uniffi_check_api_checksums=generated._uniffi_check_api_checksums,
        )
        with patch.object(_binding, "import_module", side_effect=[bad, generated]) as load:
            with self.assertRaisesRegex(generated.InternalError, "API checksum mismatch"):
                _binding.native()
            self.assertIsNone(_binding._native_module)
            self.assertIs(_binding.native(), generated)
            self.assertEqual(load.call_count, 2)

    def test_actual_invalid_mode_has_typed_error_payload(self) -> None:
        _binding._set_native_for_testing(None)
        module = _binding.native()
        mode = "invalid-sdk-binding-fixture"
        with self.assertRaises(module.FfiError.BuildFailed) as caught:
            module.create_node(mode, [], [], False, None, 0, 0)
        self.assertEqual(caught.exception[0], "unknown node mode: " + mode)

    def test_actual_in_memory_configuration_and_field_errors(self) -> None:
        default_node = Node.from_config()
        self.assertEqual(default_node._handle.status().mode, "combined")
        node = Node.from_config({
            "mode": "client",
            "mesh": {"plugin": [{"name": "telemetry", "enabled": False}]},
        })
        self.assertEqual(node._handle.status().mode, "client")
        self.assertFalse(node._handle.status().running)
        module = _binding.native()
        with self.assertRaisesRegex(module.FfiError.BuildFailed, r"http\.api_port"):
            Node.from_config({"http": {"api_port": "invalid"}})

    def test_actual_runtime_capacity_refuses_stopped_node(self) -> None:
        _binding._set_native_for_testing(None)
        module = _binding.native()
        node = module.create_node("client", [], [], False, None, 0, 0)
        with self.assertRaises(module.FfiError.HostUnavailable) as caught:
            node.runtime_capacity("model")
        self.assertEqual(caught.exception[0], "node is not running")

    def test_actual_native_task_reports_stopped_node(self) -> None:
        async def run() -> None:
            node = Node.create(mode="combined", api_port=0, console_port=0)
            with self.assertRaises(TaskError) as caught:
                await node.run_task("embedder", TaskRequest.embed(["query"]), routing=TaskRouting.LOCAL_ONLY)
            self.assertEqual(caught.exception.kind, TaskErrorKind.MODEL_UNAVAILABLE)
            self.assertEqual(caught.exception.model, "embedder")
            self.assertEqual(str(caught.exception), "node is not running")

        asyncio.run(run())

    def test_actual_native_upload_reaches_the_node(self) -> None:
        async def run() -> None:
            node = Node.create(mode="combined", api_port=0, console_port=0)
            request = TaskRequest.ocr(TaskUpload(b"fixture", "scan.pdf", "application/pdf"))
            with self.assertRaises(TaskError) as caught:
                await node.run_task("ocr-model", request, routing=TaskRouting.LOCAL_ONLY)
            self.assertEqual(caught.exception.kind, TaskErrorKind.MODEL_UNAVAILABLE)
            self.assertEqual(caught.exception.model, "ocr-model")

        asyncio.run(run())

    def test_actual_native_upload_out_of_range_count_is_a_task_error(self) -> None:
        async def run() -> None:
            node = Node.create(mode="combined", api_port=0, console_port=0)
            request = TaskRequest.ocr(TaskUpload(b"fixture", "scan.pdf"), max_pages=-1)
            with self.assertRaises(TaskError) as caught:
                await node.run_task("ocr-model", request)
            self.assertEqual(caught.exception.kind, TaskErrorKind.INVALID_REQUEST)
            self.assertEqual(caught.exception.model, "ocr-model")

        asyncio.run(run())

    def test_missing_guard_is_not_cached(self) -> None:
        _binding._set_native_for_testing(None)
        with patch.object(_binding, "import_module", return_value=SimpleNamespace()):
            with self.assertRaises(AttributeError):
                _binding.native()
        self.assertIsNone(_binding._native_module)


if __name__ == "__main__":
    unittest.main()
