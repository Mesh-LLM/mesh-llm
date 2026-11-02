"""Read actual tokenization returns in GDB Python 3; never call inferior functions.

Parent must review x86_64 Linux sret/string_view/vector ABI disassembly first.
Run only through reference-token-observe.sh on the parent GPU queue.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import traceback

import gdb

SYMBOL = "_ZNK6ninfer6Engine13tokenize_textESt17basic_string_viewIcSt11char_traitsIcEE"
DOMAINS = {
    "wikitext-00": "english_reference",
    "pg19-00": "english_long_form",
    "ninfer-00": "ninfer_code",
    "zhwiki-00": "chinese_reference",
}
OUT = Path(os.environ["TOKEN_OBSERVE_OUT"])
rows = []
entered = 0
active = False
error = None
ending = False
owned = None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(name, value):
    with (OUT / name).open("x") as target:
        json.dump(value, target, indent=2)
        target.write("\n")


def pointer(value):
    # Conservative low-half canonical userspace range for this x86_64 process.
    if not 4096 <= value < (1 << 47):
        raise ValueError("invalid userspace pointer: %s" % hex(value))
    return value


def vector_bytes(inferior, result, max_tokens):
    start, end, capacity = struct.unpack("<QQQ", bytes(inferior.read_memory(pointer(result), 24)))
    pointer(start)
    pointer(end)
    pointer(capacity)
    if start % 4 or end % 4 or capacity % 4 or not start < end <= capacity:
        raise ValueError("invalid vector bounds/alignment")
    if end - start > max_tokens * 4 or capacity - start > max_tokens * 16:
        raise ValueError("vector exceeds bounded corpus allocation")
    return bytes(inferior.read_memory(start, end - start)), [start, end, capacity]


def finish_run():
    global ending, error
    if ending:
        return
    ending = True
    try:
        inferior = gdb.selected_inferior()
        if inferior.pid:
            if owned is None or inferior.num != owned:
                raise RuntimeError("refusing to kill an unowned inferior")
            gdb.execute("kill", to_string=True)
            if inferior.pid:
                raise RuntimeError("owned inferior remains alive after kill")
        complete = error is None and entered == 4 and len(rows) == 4 and not active
        if not complete and error is None:
            error = "inferior stopped/exited before exactly four completed calls"
        write_json("observation.json", {
            "schema": "ninfer-token-observation-v1",
            "observer_complete": complete,
            "tokens_match_candidate": complete and all(r["matches_candidate"] for r in rows),
            "entered_calls": entered, "completed_calls": len(rows), "streams": rows,
            "error": error, "inferior_terminated": True,
            "scoring_completed": False,
            "exit_scope": "GDB observer receipt only; owned scorer intentionally killed before scoring",
        })
        code = 0 if complete and all(r["matches_candidate"] for r in rows) else 2
    except BaseException:
        gdb.write(traceback.format_exc(), gdb.STDERR)
        code = 2
    gdb.execute("quit %d" % code)


def fail():
    global error
    error = traceback.format_exc()
    gdb.write(error, gdb.STDERR)
    gdb.post_event(finish_run)
    return True


class Returned(gdb.FinishBreakpoint):
    def __init__(self, result, source, text, index):
        super().__init__(gdb.newest_frame(), internal=True)
        self.result = result
        self.source = source
        self.text = text
        self.index = index

    def stop(self):
        global active
        try:
            if int(gdb.parse_and_eval("$rax")) != self.result:
                raise ValueError("sret return register does not match result object")
            raw, bounds = vector_bytes(gdb.selected_inferior(), self.result, 4 * len(self.text) + 1024)
            ids = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
            expected = candidate[self.source["id"]]
            name = "%02d-%s" % (self.index, self.source["id"])
            (OUT / (name + ".u32le")).write_bytes(raw)
            write_json(name + ".tokens.json", ids)
            rows.append({"id": self.source["id"], "domain": self.source["domain"],
                         "text_bytes": len(self.text), "text_sha256": sha(self.text),
                         "tokens": len(ids), "sha256_le_u32": sha(raw),
                         "candidate_tokens": expected["tokens"],
                         "candidate_sha256_le_u32": expected["sha256_le_u32"],
                         "matches_candidate": len(ids) == expected["tokens"] and sha(raw) == expected["sha256_le_u32"],
                         "vector_object": self.result, "vector_bounds": bounds,
                         "raw_artifact": name + ".u32le", "ids_artifact": name + ".tokens.json"})
            active = False
            if len(rows) == 4:
                gdb.post_event(finish_run)
                return True
            return False
        except BaseException:
            return fail()

    def out_of_scope(self):
        global error
        error = "tokenize_text frame unwound without a normal return"
        gdb.post_event(finish_run)


class Entered(gdb.Breakpoint):
    def stop(self):
        global entered, active, owned
        try:
            inferior = gdb.selected_inferior()
            owned = inferior.num
            if active or entered >= 4:
                raise ValueError("nested or excess tokenize_text invocation")
            if gdb.newest_frame().architecture().name() != "i386:x86-64":
                raise ValueError("requires reviewed x86_64 ABI")
            length = int(gdb.parse_and_eval("$rdx"))
            # Check the known lengths before dereferencing any text pointer.
            if length not in {len(text) for _, text in sources}:
                raise ValueError("rdx is not one of the four captured byte lengths")
            source, expected_text = sources[entered]
            if length != len(expected_text):
                raise ValueError("call order/text length differs from full-mode manifest")
            address = pointer(int(gdb.parse_and_eval("$rcx")))
            if address + length >= (1 << 47):
                raise ValueError("text range exceeds userspace")
            text = bytes(inferior.read_memory(address, length))
            if sha(text) != sha(expected_text) or text != expected_text:
                raise ValueError("actual tokenize_text input differs from captured corpus bytes")
            result = pointer(int(gdb.parse_and_eval("$rdi")))
            entered += 1
            active = True
            (OUT / ("%02d-%s.input.bin" % (entered, source["id"]))).write_bytes(text)
            write_json("%02d-entry.json" % entered, {
                "id": source["id"], "text_bytes": length, "text_sha256": sha(text),
                "rdi_sret": result, "rsi_this": int(gdb.parse_and_eval("$rsi")),
                "rdx_length": length, "rcx_pointer": address})
            Returned(result, source, text, entered)
            return False
        except BaseException:
            return fail()


try:
    manifest = Path(os.environ["TOKEN_OBSERVE_MANIFEST"]).resolve(strict=True)
    root = json.loads(manifest.read_bytes())
    contract = json.loads(Path(os.environ["TOKEN_OBSERVE_CANDIDATE"]).read_bytes())
    candidate = {s["id"]: s for s in contract["streams"]}
    metadata = {s["id"]: s for s in root["streams"]}
    if root["corpus_id"] != "ninfer-ppl-1m-v1-slice12k" or contract["corpus_id"] != root["corpus_id"]:
        raise ValueError("unexpected corpus identity")
    ids = root["modes"]["full"]
    if len(ids) != 4 or len(metadata) != 4 or len(root["streams"]) != 4 or set(ids) != set(DOMAINS):
        raise ValueError("manifest must select exactly the four distinct domains")
    if len(contract["streams"]) != 4 or set(candidate) != set(DOMAINS):
        raise ValueError("candidate must contain exactly the four distinct streams")
    sources = []
    for stream_id in ids:
        source = metadata[stream_id]
        expected = candidate[stream_id]
        if source["domain"] != DOMAINS[stream_id] or expected["domain"] != source["domain"]:
            raise ValueError("stream/domain mismatch")
        if type(expected["tokens"]) is not int or expected["tokens"] <= 0:
            raise ValueError("invalid candidate token count")
        digest = expected["sha256_le_u32"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid candidate digest")
        relative = Path(source["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe corpus path")
        path = (manifest.parent / relative).resolve(strict=True)
        if not path.is_relative_to(manifest.parent):
            raise ValueError("corpus path escapes manifest root")
        text = path.read_bytes()
        text.decode("utf-8", errors="strict")
        if not text or b"\0" in text:
            raise ValueError("corpus must be nonempty NUL-free UTF-8")
        sources.append((source, text))
    write_json("preflight.json", {"symbol": SYMBOL, "gdb_python": __import__("sys").version,
                                 "abi": "rdi=sret,rsi=this,rdx=byte_length,rcx=text_pointer; vector=3 LE u64",
                                 "manifest_sha256": sha(manifest.read_bytes()),
                                 "candidate_sha256": sha(Path(os.environ["TOKEN_OBSERVE_CANDIDATE"]).read_bytes())})
    gdb.execute("set pagination off")
    gdb.execute("set confirm off")
    gdb.execute("set startup-with-shell off")
    gdb.execute("set non-stop off")
    gdb.execute("set breakpoint pending off")
    gdb.execute("set detach-on-fork on")
    gdb.execute("set follow-fork-mode parent")
    gdb.write(gdb.execute("info functions " + SYMBOL, to_string=True))
    # '*' stops at function entry, before the prologue can overwrite ABI registers.
    breakpoint = Entered("*" + SYMBOL, internal=False)
    if not breakpoint.locations:
        raise RuntimeError("exact entry symbol did not resolve")
    owned = gdb.selected_inferior().num
    gdb.execute("run")
    # This runs outside the breakpoint callback; never resume after call four.
    finish_run()
except BaseException:
    error = traceback.format_exc()
    gdb.write(error, gdb.STDERR)
    finish_run()
