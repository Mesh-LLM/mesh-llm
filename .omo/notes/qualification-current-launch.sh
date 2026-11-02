#!/usr/bin/env bash
# Read-only Carrack preflight; prints, but never executes, a proposed full launch.
set -euo pipefail

RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OVERLAY=$RT/inputs/qualification-admission-a4f1377cf7
BUNDLE=$RT/attention-bundle-d712954489
SOURCE=$RT/attention-source-d712954489
STREAMS=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json
REFS=/data/parity4-evidence-20261025/pinned-reference-quality
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
COMPARATOR=$SOURCE/crates/mesh-specialize/validation/scripts/compare_scores.py
SANITIZER=/opt/cuda/bin/compute-sanitizer
missing=0
fail() { printf 'MISSING/INVALID: %s\n' "$*"; missing=1; }
file() { [[ $2 == /* && -f $2 && -r $2 && -s $2 ]] || fail "$1: absolute, readable, nonempty file required: $2"; }
executable() { file "$1" "$2"; [[ -x $2 ]] || fail "$1: not executable: $2"; }

for tool in jq python3 sha256sum df date awk; do
    command -v "$tool" >/dev/null || fail "command $tool"
done
launch_path=/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin
for tool in jq timeout sha256sum flock docker systemctl nvidia-smi python3; do
    PATH=$launch_path command -v "$tool" >/dev/null || fail "launch PATH missing command $tool"
done
for name in XDG_RUNTIME_DIR DBUS_SESSION_BUS_ADDRESS; do
    [[ -n ${!name:-} ]] || fail "$name must be supplied for runner user-service preflight"
done
for path in "$RT" "$RT/evidence" "$REFS"; do [[ -d $path ]] || fail "directory $path"; done
executable xtask "$BUNDLE/xtask"
file ptx "$BUNDLE/probes.ptx"
file model "$MODEL"
file runner "$OVERLAY/run-qualification.sh"
file checker "$OVERLAY/racecheck-validation/check.py"
file rejection_checker "$OVERLAY/rejection-validation/check.sh"
file score_dispatch "$OVERLAY/score-dispatch.jq"
file coverage_inventory "$OVERLAY/racecheck-family-coverage.json"
file control "$OVERLAY/exact-control-env.json"
file streams "$STREAMS"
file comparator "$COMPARATOR"
executable sanitizer "$SANITIZER"
for name in wiki-32k.txt pg19-8k.txt story-128.txt pg19-512.txt short-eos-fixtures/manifest.json short-eos-fixtures/ok.txt; do
    file "prompt $name" "$RT/inputs/$name"
done
for name in RACECHECK_PROFILER RACECHECK_DISASSEMBLER RACECHECK_REPLAY; do
    value=${!name:-}
    executable "$name" "$value"
done
for suffix in BF16_OFF BF16_AUTO FP8_OFF FP8_AUTO; do
    name=RACECHECK_FAMILIES_$suffix; value=${!name:-}
    file "$name" "$value"
done

[[ ${QUALIFICATION_RUNNER_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || fail 'QUALIFICATION_RUNNER_SHA256 must be the reviewed updated runner digest'
if command -v sha256sum >/dev/null; then
    for entry in \
        "${QUALIFICATION_RUNNER_SHA256:-} $OVERLAY/run-qualification.sh" \
        "0f00f70eb7638c9d7ccf6f23a78c06e9bcd14e34fe632c06daa9c94a34b79995 $OVERLAY/racecheck-validation/check.py"; do
        expected=${entry%% *}; path=${entry#* }
        if [[ -r $path ]]; then
            actual=$(sha256sum "$path"); actual=${actual%% *}
            [[ $actual == "$expected" ]] || fail "overlay digest mismatch: $path"
        fi
    done
fi

if command -v jq >/dev/null; then
    if [[ -s $OVERLAY/exact-control-env.json ]]; then
        jq -e 'type == "object" and ([keys[]]|sort) == ["bf16","fp8"] and
          all(.[]; type == "object" and length > 0 and
          all(to_entries[]; (.key|test("^MESH_SPECIALIZE_[A-Z0-9_]+$")) and (.value|type == "string")) and
          (has("MESH_SPECIALIZE_KV_DTYPE")|not) and (has("MESH_SPECIALIZE_SCORE_LOGITS_HASH")|not))' \
          "$OVERLAY/exact-control-env.json" >/dev/null || fail 'invalid exact control selectors'
    fi
    if [[ -s $STREAMS ]]; then
        jq -e '.corpus_id == "ninfer-ppl-1m-v1-slice12k" and
          ([.streams[].id]|sort) == ["ninfer-00","pg19-00","wikitext-00","zhwiki-00"] and
          all(.streams[]; (.domain|type == "string") and (.tokens|length) == 12288 and
          all(.tokens[]; type == "number" and floor == . and . >= 0 and . <= 4294967295))' \
          "$STREAMS" >/dev/null || fail 'invalid quality streams'
    fi
    for kv in bf16 fp8; do for window in 512 4096 8192; do
        ref="$REFS/ppl-$kv-c$window-s$((window / 2))/report.json"
        file "reference $kv $window" "$ref"
        if [[ -s $ref ]]; then
            jq -e --arg kv "$kv" --argjson c "$window" '(.execution.kv_dtype == $kv or
              ($kv == "fp8" and .execution.kv_dtype == "fp8-e4m3-r256")) and
              .execution.context_tokens == $c and .execution.stride_tokens == ($c/2)' "$ref" >/dev/null || fail "invalid reference: $ref"
        fi
    done; done
    eos_manifest=$RT/inputs/short-eos-fixtures/manifest.json
    eos_file=$RT/inputs/short-eos-fixtures/ok.txt
    if [[ -s $eos_manifest && -s $eos_file ]] && command -v sha256sum >/dev/null; then
        expected=$(jq -er 'select(.stop_tokens==[248044,248046]) | .prompts[] | select(.name=="ok") | .file_sha256' "$eos_manifest") || expected=''
        actual=$(sha256sum "$eos_file"); actual=${actual%% *}
        [[ $expected =~ ^[0-9a-f]{64}$ && $actual == "$expected" ]] || fail 'short EOS prompt digest or stop tokens mismatch'
    fi
fi

for suffix in BF16_OFF BF16_AUTO FP8_OFF FP8_AUTO; do
    for kind in CONFIG MANIFEST RECEIPTS; do
        name=RACECHECK_${kind}_${suffix}; value=${!name:-}; file "$name" "$value"
    done
    name=RACECHECK_REUSE_${suffix}; value=${!name:-}
    [[ $value == /* && -d $value && -r $value ]] || fail "$name: absolute readable directory required: $value"
done

# Compare each list with its own receipt; this does not validate trace/SASS truth or replay.
if command -v python3 >/dev/null; then
    PREFLIGHT_XTASK="$BUNDLE/xtask" PREFLIGHT_PTX="$BUNDLE/probes.ptx" python3 - <<'PY' || missing=1
import json, os, re, sys
from pathlib import Path

try:
    for suffix in ('BF16_OFF', 'BF16_AUTO', 'FP8_OFF', 'FP8_AUTO'):
        lines = Path(os.environ['RACECHECK_FAMILIES_' + suffix]).read_text().splitlines()
        tags = []
        for line in lines:
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 1:
                raise ValueError("family line must contain one token")
            parts = fields[0].split(':')
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', parts[0]) or len(parts) > 3:
                raise ValueError("invalid family token: " + fields[0])
            if len(parts) > 1 and (not all(p.isdecimal() for p in parts[1:]) or int(parts[-1]) <= 0):
                raise ValueError("invalid family window: " + fields[0])
            tags.append(parts[0] if len(parts) == 1 else parts[0] + ('-c' + parts[1] if len(parts) == 2 else '-s' + parts[1] + '-c' + parts[2]))
        if not tags or len(tags) != len(set(tags)):
            raise ValueError(suffix + ": empty or duplicate family tags")
        kv, graph = suffix.lower().split('_')
        config = json.loads(Path(os.environ['RACECHECK_CONFIG_' + suffix]).read_text())
        manifest = json.loads(Path(os.environ['RACECHECK_MANIFEST_' + suffix]).read_text())
        receipts = json.loads(Path(os.environ['RACECHECK_RECEIPTS_' + suffix]).read_text())
        if (config.get('schema') != 'racecheck-config-v1' or config.get('kv') != kv or
            config.get('graph') != graph or config.get('selectors') != {} or
            config.get('environment') != dict(execution='stream', stream_max_rows=2048,
                canonical_target='off', decode_graph=graph, verify_graph=graph) or
            manifest.get('schema') != 'racecheck-coverage-v1' or manifest.get('config') != config or
            receipts.get('schema') != 'racecheck-families-v1' or receipts.get('config') != config):
            raise ValueError(suffix + ': incompatible sidecar config')
        actual = [row['tag'] for row in receipts['families']]
        if len(actual) != len(set(actual)) or set(actual) != set(tags):
            raise ValueError(suffix + ': reviewed family tags do not match receipts')
        reuse = Path(os.environ['RACECHECK_REUSE_' + suffix])
        required = [reuse / 'bundle.sha256']
        for tag in tags:
            required += [reuse / ('out-' + tag) / 'case-0000.json']
            required += [reuse / (tag + extension) for extension in
                         ('.log', '.coverage', '.command', '.coverage.command', '.dump', '.done')]
        absent = [str(p) for p in required if not p.is_file() or p.stat().st_size == 0]
        if absent:
            raise ValueError(suffix + ': missing reuse files: ' + ', '.join(absent))
        import hashlib
        def digest(path):
            h = hashlib.sha256()
            with open(path, 'rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(block)
            return h.hexdigest()
        expected = digest(os.environ['PREFLIGHT_XTASK']) + ' ' + digest(os.environ['PREFLIGHT_PTX']) + ' '
        if (reuse / 'bundle.sha256').read_text().rstrip('\n') != expected:
            raise ValueError(suffix + ': reuse bundle digest mismatch')
    print('Family tags match all four sidecars; semantic coverage and authenticity still require parent review.')
except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
    print('MISSING/INVALID: racecheck family/sidecar/reuse check: ' + str(exc))
    sys.exit(1)
PY
fi

if [[ -d $RT/evidence ]] && command -v df >/dev/null; then
    available=$(df -Pk "$RT/evidence" | awk 'NR==2 {print $4}')
    if [[ $available =~ ^[0-9]+$ ]] && (( available >= 104857600 )); then
        printf 'Available at evidence filesystem: %s KiB (100 GiB floor met; not a fit guarantee).\n' "$available"
    else
        fail "evidence filesystem needs at least 100 GiB available; reported KiB: $available"
    fi
fi

if (( missing )); then
    printf 'Preflight incomplete. No launch printed or executed.\n'
    exit 2
fi
out="$RT/evidence/qualification-current-d712-$(date -u +%Y%m%dT%H%M%SZ)-$$"
[[ ! -e $out && ! -L $out ]] || { fail "proposed evidence root exists: $out"; exit 2; }
printf 'Preflight inputs present. This is not identity, coverage, GPU readiness, or storage-fit proof.\n'
printf 'Do not launch until the parent confirms current identity diagnostics and independently reviewed four-partition coverage.\n'
printf 'Proposed launch (serial runner; 86400-second GPU lock wait; no waiver; full inventory):\n'
printf '%q ' /usr/bin/env -i "HOME=/home/ndizazzo" "USER=ndizazzo" \
    "PATH=$launch_path" "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR" "DBUS_SESSION_BUS_ADDRESS=$DBUS_SESSION_BUS_ADDRESS" \
    "OURS_XTASK=$BUNDLE/xtask" "PTX=$BUNDLE/probes.ptx" "ARTIFACT=$MODEL" \
    "SOURCECONTROL_ENV=$OVERLAY/exact-control-env.json" "QUALITY_STREAMS=$STREAMS" \
    "NINFER_QUALITY_ROOT=$REFS" "SCORE_COMPARATOR=$COMPARATOR" "COMPUTE_SANITIZER=$SANITIZER" \
    "RACECHECK_PROFILER=$RACECHECK_PROFILER" \
    "RACECHECK_DISASSEMBLER=$RACECHECK_DISASSEMBLER" "RACECHECK_REPLAY=$RACECHECK_REPLAY" \
    "GPU_LOCK_WAIT=86400" "BOUNDARY_TARGET_ARITHMETIC=off" "EVIDENCE_ROOT=$out"
for suffix in BF16_OFF BF16_AUTO FP8_OFF FP8_AUTO; do
    for kind in FAMILIES CONFIG MANIFEST RECEIPTS REUSE; do
        name=RACECHECK_${kind}_${suffix}; printf '%q ' "$name=${!name}"
    done
done
printf '%q ' /bin/bash "$OVERLAY/run-qualification.sh" "$RT"
printf '\n'
