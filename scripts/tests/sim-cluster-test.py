#!/usr/bin/env python3
"""Unit tests for scripts/sim-cluster.py argument parsing and env isolation."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "sim-cluster.py"
SPEC = importlib.util.spec_from_file_location("sim_cluster", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
sim_cluster = importlib.util.module_from_spec(SPEC)
import sys
sys.modules[SPEC.name] = sim_cluster
SPEC.loader.exec_module(sim_cluster)


class SimClusterUnitTests(unittest.TestCase):
    def test_presets_cover_expected_topologies(self) -> None:
        for name in ("single", "host-client", "hetero-2node", "failover-2host"):
            nodes = sim_cluster.preset_nodes(name)
            self.assertGreaterEqual(len(nodes), 1)
            self.assertEqual(nodes[0].role, "serve")
            self.assertIsNone(nodes[0].join)

    def test_parse_node_flag_parses_serve_and_client(self) -> None:
        serve = sim_cluster.parse_node_flag(
            "name=a,role=serve,persona=8gb-rtx4060,model=sim://small-1b,max_vram=8"
        )
        self.assertEqual(serve.name, "a")
        self.assertEqual(serve.role, "serve")
        self.assertEqual(serve.persona, "8gb-rtx4060")
        self.assertEqual(serve.model, "sim://small-1b")
        self.assertEqual(serve.max_vram, "8")

        client = sim_cluster.parse_node_flag("name=c,role=client,persona=cpu-only-16gb,join=a")
        self.assertEqual(client.role, "client")
        self.assertIsNone(client.model)
        self.assertEqual(client.join, "a")

        with self.assertRaises(ValueError):
            sim_cluster.parse_node_flag("name=a/../escape,role=serve")

    def test_clean_node_env_strips_inherited_mesh_and_skippy_vars(self) -> None:
        old_mesh = os.environ.get("MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR")
        old_skippy = os.environ.get("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR")
        os.environ["MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR"] = "/leaked/bundle"
        os.environ["SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR"] = "/leaked/skippy"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env = sim_cluster.clean_node_env(Path(tmp), "mac-64gb-unified")
                self.assertNotIn("MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR", env)
                self.assertNotIn("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR", env)
                self.assertEqual(env["MESH_LLM_SIM_HARDWARE"], "mac-64gb-unified")
                self.assertEqual(env["MESH_LLM_SIM_RUNTIME"], "1")
                self.assertEqual(env["DO_NOT_TRACK"], "1")
                self.assertTrue(Path(env["MESH_LLM_CONFIG"]).is_file())
        finally:
            if old_mesh is None:
                os.environ.pop("MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR", None)
            else:
                os.environ["MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR"] = old_mesh
            if old_skippy is None:
                os.environ.pop("SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR", None)
            else:
                os.environ["SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR"] = old_skippy

    def test_start_rejects_case_insensitive_node_name_collision_before_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            specs = [
                sim_cluster.NodeSpec(name="Alpha", role="serve"),
                sim_cluster.NodeSpec(name="alpha", role="serve"),
            ]
            cluster = sim_cluster.SimCluster(Path("/nonexistent/mesh-llm"), specs, Path(tmp))
            with self.assertRaisesRegex(RuntimeError, "collides"):
                cluster.start(timeout_secs=1.0)
            self.assertEqual(cluster.ordered, [])

    def test_convergence_requires_fresh_model_refresh(self) -> None:
        class AliveProc:
            returncode = None

            def poll(self) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmp:
            cluster = sim_cluster.SimCluster(Path("/nonexistent/mesh-llm"), [], Path(tmp))
            node = sim_cluster.RunningNode(
                spec=sim_cluster.NodeSpec(name="gpu8", role="serve"),
                api_port=1,
                console_port=2,
                bind_port=3,
                home_dir=Path(tmp),
                log_path=Path(tmp) / "node.log",
                proc=AliveProc(),  # type: ignore[arg-type]
                models=["sim-small-1b"],
            )
            cluster.ordered.append(node)
            cluster._refresh_models = lambda _n: False  # type: ignore[method-assign]
            with self.assertRaisesRegex(RuntimeError, "did not converge"):
                cluster._wait_cluster_converged(timeout_secs=0.05)

    @unittest.skipIf(os.name == "nt", "Unix process-group cleanup check")
    def test_stop_node_kills_surviving_process_group_after_leader_exit(self) -> None:
        import select
        import subprocess

        # Hold an open pipe write-end exclusively inside the grandchild so EOF
        # on r_fd proves kernel-level termination even if an outer init delays
        # reaping the orphaned zombie.
        r_fd, w_fd = os.pipe()
        try:
            leader_script = (
                "import os, subprocess, sys; "
                "w_fd = int(sys.argv[1]); "
                "child = subprocess.Popen("
                "[sys.executable, '-c', "
                "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'], "
                "pass_fds=(w_fd,)); "
                "os.close(w_fd); "
                "print(child.pid, flush=True)"
            )
            with subprocess.Popen(
                [sys.executable, "-c", leader_script, str(w_fd)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                pass_fds=(w_fd,),
                start_new_session=True,
            ) as proc:
                os.close(w_fd)
                w_fd = -1
                assert proc.stdout is not None
                child_pid = int(proc.stdout.readline().strip())
                proc.wait(timeout=5.0)
                # Confirm the grandchild is still running after the leader exited.
                ready, _, _ = select.select([r_fd], [], [], 0.05)
                self.assertEqual(
                    ready,
                    [],
                    f"expected surviving grandchild {child_pid} to stay alive after leader exit",
                )

                with tempfile.TemporaryDirectory() as tmp:
                    node = sim_cluster.RunningNode(
                        spec=sim_cluster.NodeSpec(name="pg-test", role="serve"),
                        api_port=1,
                        console_port=2,
                        bind_port=3,
                        home_dir=Path(tmp),
                        log_path=Path(tmp) / "node.log",
                        proc=proc,
                    )
                    sim_cluster.stop_node(node, grace_secs=0.15)

                ready, _, _ = select.select([r_fd], [], [], 2.0)
                self.assertTrue(
                    bool(ready) and os.read(r_fd, 1) == b"",
                    f"surviving child {child_pid} in process group {proc.pid} was not terminated",
                )
        finally:
            os.close(r_fd)
            if w_fd >= 0:
                os.close(w_fd)


if __name__ == "__main__":
    unittest.main()
