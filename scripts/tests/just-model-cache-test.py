#!/usr/bin/env python3
"""Empty cache overrides retain the same model path as an unset override."""
import os
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
MODEL = "GLM-4.7-Flash-Q4_K_M.gguf"
KEYS = ("XDG_CACHE_HOME", "HF_HOME", "HF_HUB_CACHE")
JUST = shutil.which("just")
if JUST is None:
    raise SystemExit("just is required to check the model-cache recipes")


def model_path(home, overrides):
    env = os.environ.copy()
    for key in KEYS:
        env.pop(key, None)
    env.update(overrides)
    result = subprocess.run(
        [JUST, "--justfile", str(ROOT / "Justfile"), "--set", "home_dir", str(home),
         "--evaluate", "model"],
        cwd=ROOT, env=env, check=True, capture_output=True, text=True, timeout=30,
    )
    return Path(result.stdout.strip())


class ModelCacheTests(unittest.TestCase):
    def test_defaults_and_override_precedence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            home = root / "home"
            default = home / ".cache" / "huggingface" / "hub" / MODEL
            xdg, hf, hub = (root / name for name in ("cache with spaces", "hf home", "hub"))
            cases = [({}, default), *[({key: ""}, default) for key in KEYS],
                     (dict.fromkeys(KEYS, ""), default),
                     ({"XDG_CACHE_HOME": str(xdg), "HF_HOME": "", "HF_HUB_CACHE": ""},
                      xdg / "huggingface" / "hub" / MODEL),
                     ({"XDG_CACHE_HOME": str(xdg), "HF_HOME": str(hf), "HF_HUB_CACHE": ""},
                      hf / "hub" / MODEL),
                     ({"XDG_CACHE_HOME": str(xdg), "HF_HOME": str(hf), "HF_HUB_CACHE": str(hub)},
                      hub / MODEL)]
            # Read the actual Justfile, without downloading or creating any model.
            for overrides, expected in cases:
                with self.subTest(overrides=overrides):
                    self.assertEqual(model_path(home, overrides), expected)

    def test_launch_recipes_preserve_model_paths_and_optional_arguments(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            home = root / "home with spaces"
            expected = str(home / ".cache" / "huggingface" / "hub" / MODEL)
            stub = root / "capture-argv"
            stub.write_text(
                "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
            )
            stub.chmod(0o700)
            cases = [
                ("mesh-worker", [str(root / "ordinary.gguf")],
                 ["--model", str(root / "ordinary.gguf")]),
                ("mesh-join", ["", "9337", str(root / "ordinary.gguf")],
                 ["--model", str(root / "ordinary.gguf"), "--port", "9337"]),
                ("mesh-worker", [], ["--model", expected]),
                ("mesh-join", [], ["--model", expected, "--port", "9337"]),
                ("mesh-join", ["invite token", "9444", expected, "1,2"],
                 ["--model", expected, "--port", "9444", "--join", "invite token",
                  "--tensor-split", "1,2"]),
                ("mesh-worker", [str(root / "explicit model.gguf")],
                 ["--model", str(root / "explicit model.gguf")]),
                ("mesh-join", ["", "9337", str(root / "explicit model.gguf")],
                 ["--model", str(root / "explicit model.gguf"), "--port", "9337"]),
            ]
            for overrides in ({}, dict.fromkeys(KEYS, "")):
                env = os.environ.copy()
                for key in KEYS:
                    env.pop(key, None)
                env.update(overrides)
                for recipe, arguments, expected_argv in cases:
                    with self.subTest(overrides=overrides, recipe=recipe, arguments=arguments):
                        result = subprocess.run(
                            [JUST, "--justfile", str(ROOT / "Justfile"), "--set", "home_dir",
                             str(home), "--set", "mesh_bin", str(stub), recipe, *arguments],
                            cwd=ROOT, env=env, check=True, capture_output=True, text=True,
                            timeout=30,
                        )
                        self.assertEqual(json.loads(result.stdout), expected_argv)


if __name__ == "__main__":
    unittest.main()
