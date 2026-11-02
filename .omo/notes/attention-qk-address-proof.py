#!/usr/bin/env python3
"""CPU-only integer proof and in-memory apply_patch context check. Writes no files."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / ".omo/notes/attention-qk-bases.apply_patch"
PREFIX = "crates/mesh-specialize/"
ALLOWED = {
    PREFIX + "kernels/nvptx/attention_prompt_fp8_mma_v2_ops.rs",
    PREFIX + "kernels/nvptx/attention_prompt_fp8_mma_v2.rs",
    PREFIX + "kernels/nvptx/attention_prompt_fp8_mma_v3.rs",
    PREFIX + "kernels/nvptx/attention_prompt_fp8_mma_vio.rs",
    PREFIX + "KNOWLEDGE/findings/attention-qk-bases-20261102.md",
    PREFIX + "KNOWLEDGE/asm-inventory.md",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_patch():
    """Resolve every hunk against source in memory, without applying product edits."""
    text = PATCH.read_text()
    lines = text.splitlines(keepends=True)
    require(lines[0] == "*** Begin Patch\n", "missing patch start")
    require(lines[-1] == "*** End Patch\n", "missing patch end")
    seen = set()
    i = 1
    while i < len(lines) - 1:
        header = lines[i].rstrip("\n")
        add = header.startswith("*** Add File: ")
        require(add or header.startswith("*** Update File: "), "unexpected file header")
        name = header.split(": ", 1)[1]
        require(name in ALLOWED and name not in seen, "unexpected or duplicate patch path")
        seen.add(name)
        source_path = ROOT / name
        i += 1
        if add:
            require(not source_path.exists(), "new finding already exists")
            count = 0
            while not lines[i].startswith("*** "):
                require(lines[i].startswith("+"), "invalid new file line")
                count += 1
                i += 1
            require(count > 0, "empty new finding")
            continue
        original = source_path.read_bytes()
        source = original.decode().splitlines(keepends=True)
        cursor = 0
        result = []
        while i < len(lines) and not lines[i].startswith("*** "):
            require(lines[i] == "@@\n", "expected context hunk")
            i += 1
            old, new = [], []
            while i < len(lines) and not lines[i].startswith(("@@", "*** ")):
                mark, value = lines[i][0], lines[i][1:]
                require(mark in " +-", "invalid hunk line")
                if mark != "+":
                    old.append(value)
                if mark != "-":
                    new.append(value)
                i += 1
            require(bool(old), "update hunk lacks old context")
            matches = [j for j in range(cursor, len(source) - len(old) + 1)
                       if source[j:j + len(old)] == old]
            require(len(matches) == 1, f"nonunique or missing hunk context: {name}")
            at = matches[0]
            result.extend(source[cursor:at])
            result.extend(new)
            cursor = at + len(old)
        result.extend(source[cursor:])
        updated = "".join(result)
        require(updated != original.decode(), "no-op update")
        if name.endswith(("_v2.rs", "_v3.rs", "_vio.rs")):
            require(updated.count("let qk_bases = v2::QkBases::new(shared, lane, warp);") == 1,
                    "caller must compute exactly one eight-base set")
            require(updated.index("let qk_bases =") < updated.index("while kb < stop"),
                    "caller bases must precede key loop")
            require("v2::scores(shared, lane, warp, qs)" not in updated, "stale caller")
        require(source_path.read_bytes() == original, "product source changed")
        print(f"CONTEXT PASS {name} source_sha256={hashlib.sha256(original).hexdigest()}")
    require(seen == ALLOWED, "patch path set incomplete")
    print(f"PATCH PASS files={len(seen)} sha256={hashlib.sha256(text.encode()).hexdigest()}")


def literal_old_swizzle(row, byte):
    # Deliberately not factored through the candidate base computation.
    return row * 256 + (((byte >> 4) ^ (row & 7)) << 4) + (byte & 15)


def candidate_bases(shared, lane, warp):
    qr = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8
    kr = (lane & 7) + (lane >> 4) * 8
    qb = (lane >> 4) * 16
    kb = ((lane >> 3) & 1) * 16
    return (
        [shared + qr * 256 + (((lo * 32) | qb) ^ ((qr & 7) << 4)) for lo in range(4)],
        [shared + 32768 + kr * 256 + (((lo * 32) | kb) ^ ((kr & 7) << 4)) for lo in range(4)],
    )


def prove(malformed=False):
    q_count = k_count = 0
    # Translation invariance covers other arena origins; include nonzero aligned bases.
    for shared in (0, 16, 4096):
        for warp in range(8):
            for lane in range(32):
                qbase, kbase = candidate_bases(shared, lane, warp)
                for step in range(8):
                    # Independent old row/byte expressions from the old scores body.
                    qr = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8
                    old_q = shared + literal_old_swizzle(qr, step * 32 + (lane >> 4) * 16)
                    high = (step >> 2) * (64 if malformed else 128)
                    new_q = qbase[step & 3] + high
                    require(new_q == old_q, f"Q equality failed: {shared=} {warp=} {lane=} {step=}")
                    require(new_q % 16 == 0, "Q alignment failed")
                    require(shared <= new_q and new_q + 16 <= shared + 32768, "Q bounds failed")
                    q_count += 1
                    for n in (0, 2, 4, 6):
                        kr = (lane & 7) + (lane >> 4) * 8 + n * 8
                        old_k = shared + 32768 + literal_old_swizzle(
                            kr, step * 32 + ((lane >> 3) & 1) * 16)
                        new_k = kbase[step & 3] + high + n * 2048
                        require(new_k == old_k, f"K equality failed: {shared=} {warp=} {lane=} {step=} {n=}")
                        require(new_k % 16 == 0, "K alignment failed")
                        require(shared + 32768 <= new_k and new_k + 16 <= shared + 49152,
                                "K bounds failed")
                        k_count += 1
    return q_count, k_count


def main():
    require(sys.argv[1:] in ([], ["--malformed"]), "usage: attention-qk-address-proof.py [--malformed]")
    if sys.argv[1:]:
        prove(malformed=True)
        raise ValueError("malformed variant was unexpectedly accepted")
    check_patch()
    q_count, k_count = prove()
    print(f"ADDRESS PASS Q={q_count} K={k_count}; 3 arena origins x 8 warps x 32 lanes x 8 steps; paired N=0,2,4,6")
    try:
        prove(malformed=True)
    except ValueError as error:
        print(f"NEGATIVE PASS malformed high-offset multiplier 64 rejected: {error}")
    else:
        raise ValueError("malformed variant was unexpectedly accepted")
    print("CPU PROOF PASS; no device arithmetic, compilation, safety, or performance qualification")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
