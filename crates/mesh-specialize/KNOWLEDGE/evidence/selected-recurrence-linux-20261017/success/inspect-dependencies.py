import hashlib
import pathlib
import tomllib

root = pathlib.Path(__file__).parent
lock = root / "runner/Cargo.lock"
assert hashlib.sha256(lock.read_bytes()).hexdigest() == "a7c82af1224d14d921cfac909783bd635dda102c8e18ae6cfeaaa014822a8914"
packages = tomllib.loads(lock.read_text())["package"]
receipt = []
for package in packages:
    if "checksum" in package:
        paths = list((root / "cargo-home/registry").glob("cache/*/" + package["name"] + "-" + package["version"] + ".crate"))
        assert paths
        assert all(hashlib.sha256(path.read_bytes()).hexdigest() == package["checksum"] for path in paths)
        receipt.append(package["name"] + " " + package["version"] + " " + package["checksum"] + " VERIFIED")
    else:
        receipt.append(package["name"] + " " + package["version"] + " PATH")
assert len(packages) == 55
(root / "dependency-repair-receipt.txt").write_text("\n".join(receipt) + "\n52 registry packages checksum-verified; 3 path packages. Exact local cache transfer plus existing remote cache copied into owned Cargo home. No fetch, downgrade, or lock regeneration.\n")
print(len(packages), "packages inspected")
