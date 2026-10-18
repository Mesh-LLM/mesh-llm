import hashlib
import pathlib
import re
import tarfile

root = pathlib.Path(__file__).parent
original = root.parent / "selected-cpu-qualification-20261017.UdJqjc"
registry = pathlib.Path.home() / ".cargo/registry"
packages = re.findall(
    r'name = "([^"]+)"\nversion = "([^"]+)"\nsource = [^\n]+\nchecksum = "([^"]+)"',
    (original / "Cargo.lock").read_text(),
)
assert len(packages) == 52
with tarfile.open(root / "locked-cache.tar.gz", "w:gz") as archive, (root / "locked-packages.tsv").open("w") as receipt:
    added = set()
    for name, version, checksum in packages:
        crate = next(registry.glob(f"cache/*/{name}-{version}.crate"))
        assert hashlib.sha256(crate.read_bytes()).hexdigest() == checksum
        index_path = name[:2] + "/" + name[2:4] + "/" + name
        if len(name) == 3:
            index_path = "3/" + name[0] + "/" + name
        index = next(registry.glob("index/*/.cache/" + index_path))
        assert ('"vers":"' + version + '"').encode() in index.read_bytes()
        for path in (crate, index, index.parents[len(pathlib.Path(index_path).parts)] / "config.json"):
            relative = path.relative_to(registry)
            if relative not in added:
                archive.add(path, arcname=str(relative))
                added.add(relative)
        receipt.write(f"{name}\t{version}\t{checksum}\t{crate}\n")
