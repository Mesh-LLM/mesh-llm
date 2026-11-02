# Boundary racecheck validation v1

This checker checks supplied, reviewed evidence. It does not collect evidence,
prove that derived inventories truthfully represent raw profiler or sanitizer
outputs, establish chain of custody, or certify other cases. In particular, a
2049-token boundary result does not certify 6..11-row dispatches. It does not
auto-migrate old bundle-only receipts. The parent must review this schema and
integrate its result before relying on it.

```
python3 check.py CURRENT_CONFIG_JSON COVERAGE_MANIFEST_JSON FAMILY_RECEIPTS_JSON OUTPUT_JSON
```

Exit 0 means supplied evidence satisfies the bounded contract; 1 means evidence
is invalid or missing, and 2 means usage/output failure. Output is JSON with schema
`racecheck-validation-v1`, `passed`, and on success `scope`, `coverage`, and
`excluded_scope`; failure has `error`. Output must be a new path; exclusive
creation rejects existing files, symlinks, hard links, and artifact aliases.
No live result is provided here.

## Encoding

JSON objects have exactly the keys specified below. Artifact references are
`{"path":"relative-or-absolute-path","sha256":"lowercase-64-hex"}`. They must
point to nonempty bytes matching the digest. Config artifact paths in all three
inputs resolve relative to CURRENT_CONFIG_JSON. All other artifact paths resolve
relative to the document containing the reference. Duplicate JSON keys fail.
Keep artifacts immutable while running the checker. Hashes establish byte
identity, not authorship or contemporaneity. Capture and review the provenance
at collection time; do not manufacture sidecars for legacy results.

`CURRENT_CONFIG_JSON` fields:

* `schema`: `racecheck-config-v1`; `scope`: `boundary-2049`.
* `case`: exact fixed case object: `prompt_tokens:2049, chunk_rows:2048,
  capacity:40960, output_tokens:16, path:"fresh", depth:4, graph, kv,
  stop_tokens:[], failure:"none"`. `kv` is `bf16` or `fp8`; `graph` is
  `auto` or `off`, matching the top-level values.
* `selectors`: object mapping explicit selector names to their nonempty values.
  Missing selectors mean executable defaults, not unknown defaults.
* `environment`: `execution:"stream", stream_max_rows:2048,
  canonical_target:"off"` or `"on"`, `decode_graph`, and `verify_graph` (both
  equal to top-level `graph`). Record other dispatch-affecting options as
  selectors; collection must clear unrecorded inherited overrides.
* `gpu`: strings `device`, `architecture`, `driver`, `cuda`. Record stable
  GPU identity and actual JIT/runtime versions.
* `tools`: exactly `sanitizer`, `profiler`, `disassembler`, `replay`; each has `version`
  string and `binary` artifact reference.
* `inputs`: exactly artifact references `xtask`, `ptx`, `model`, `prompt`.

* Optional `ordinary_verify_policy_expectation`: absent or null retains legacy
  admission; only string `ordinary-exact-default-v1` selects the new contract.
  Other values/types and unknown config fields reject. New policy requires
  `selectors:{}` and canonical target off. Config copies remain exactly equal:
  absence and null are not silently normalized across documents.
  Every family native receipt must contain
  `execution.gdn_fusion_schedule.canonical_input.ordinary_verify_policy` with
  schema `ordinary-verify-policy-v1`, selection `ordinary-exact`, source
  `binary-default`, and exactly input/output/mlp/attention boolean true.
  Full canonical must be false; input/output/MLP/attention requested/resolved
  fields must be true, and QKV/Z/recorded-convolution/output/MLP/attention
  application counters must be positive integers for this 2049/depth4 case.
  Native replay, artifacts, trace/SASS union and tool/device checks still apply.
  This validator extension does not unblock the runner's new-policy racecheck
  prohibition: fresh postcollection sidecar admission and four native partitions
  remain separate work. Fake-replay unit positives are not qualification evidence.

`COVERAGE_MANIFEST_JSON` fields: `schema:"racecheck-coverage-v1"`, exact
`config` copy, artifact references `trace`, `sass`, `trace_inventory`, and
`sass_inventory`, and nonempty `symbols` list. `trace` is the raw exact-case
node-level trace; `sass` is its frozen-PTX architecture-specific disassembly.
Derived `trace_inventory` is a JSON object mapping each launched symbol to its
launches list, and `sass_inventory` maps each launched symbol to its boolean
shared-memory classification. Both must exactly match `symbols`. An independent
review must verify these derived files against the raw inputs, including all
launched symbols and shared-memory instruction classification.

Each `symbols` entry has `name`, boolean `shared`, `mode` (`full` or `capped`),
`launches`, and `witnesses`. Each launch has a globally unique, one-based
`ordinal`, nonempty `shape` string, and nonempty unique `classes` strings.
The capture/review must use meaningful shapes and path classes (for example,
chunk, flags and Run/Skip) and ensure that they are complete for this case.
For `full`, `witnesses` is empty. For `capped`, it lists unique launch ordinals
whose union of classes and shapes equals all observed classes and shapes of the
symbol. Review must justify that these witnesses cover the shared-memory paths;
this checker cannot infer that from labels. Non-shared symbols use `full` and
require no racecheck. A capped result is explicitly a reviewed subset, never a
full-launch-count claim.

Conservative alternative: `racecheck-coverage-v2` has exactly the v1 manifest
fields plus required `obligation_rule:"all-launched-full-v1"`. Only v2 permits
`shared:null` (unresolved); true/false remain factual reviewed classifications,
and the SASS inventory must match those exact boolean/null values. All v2
symbols require `mode:"full"`, empty witnesses, and every launch in the observed
union, including shared:false/null. No shared:true symbol is required in v2.
V1 remains boolean-only and shared-only coverage with existing capped rules.
V2 results retain passed for obligation validation and explicitly report
obligation_coverage:full-launches, address_space_classification:unresolved if any
null (otherwise reviewed), and isa_proof:false. This is not an ISA, driver-image,
sanitizer-support, native-qualification or full406 claim. Exact config copies,
artifact hashes, original zero statuses, windows and native replay remain required.
Legacy selector-reuse rejects v2; fresh independent review/postcollection admission
and complete launched-symbol/ordinal evidence remain separate prerequisites.

`FAMILY_RECEIPTS_JSON` fields: `schema:"racecheck-families-v1"`, exact
`config` copy, and nonempty `families`. Each family entry has a unique `tag`,
nonempty substring `filter`, integer `skip` (zero or greater), `count` (positive
integer or null for unbounded), integer zero `race_exit` and `coverage_exit`,
artifact references `race_command`, `coverage_command`, `log`, `receipt`,
`raw_dump`, and `dump`, and nonempty `observed` object. The command artifacts
must be the actual recorded invocations and include effective environment and
sanitizer options; `raw_dump` is the contemporaneous coverage dump. `dump` is a
reviewed JSON transcription with exactly `filter`, `skip`, `count`, `observed`,
matching the family. `observed` maps symbol names to nonempty arrays of
one-based global instrumented ordinals. Review must verify the transcription
against the raw dump, and the sanitized and coverage invocations against the
listed config, selector, filter, and window. The checker validates these declared
values but does not parse CUDA's version-dependent raw dump or command syntax.

An ordinal is in the window if `skip < ordinal <= skip + count`; null count has
no upper bound. A symbol must contain its family filter. Each family observation must exactly match the trace symbols and ordinals selected
by its filter and window. No observation may be unknown, repeated, or outside
its window. Every shared `full` symbol requires
all inventory ordinals in the union; every shared `capped` symbol requires all
witness ordinals. The race log needs a clean summary and no contradictory
nonzero summary. `receipt` is the actual `prefill-boundary-v2` native result: it
is checked against the hashed comma-delimited prompt, the runner boundary
predicate, and matching Run/Skip token IDs. The SHA-256-bound `replay` executable
must support `specialize qwen-prefill-boundary-check replay --report PATH
--output NEW_JSON`. It runs offline native `request.validate` and
`compare::trials`, reopening the original immutable snapshot paths. The checker
requires exit 0 and the exact replay verdict schema, report hash, success, null
error, claim, and comparator. Inputs and executable must remain immutable during
validation. Trust requires an independently authenticated executable digest; a
self-declared hash alone does not establish its identity.

Unit tests use a fake executable only to test verdict handling; their positive
result is not native acceptance. `RACECHECK_TEST_REPLAY=/absolute/path/to/xtask`
enables a genuine local replay test of rejection for an incomplete report. The
full positive integration needs a real report and all retained snapshot sidecars.
Supply `RACECHECK_TEST_CONFIG`, `RACECHECK_TEST_MANIFEST`, and
`RACECHECK_TEST_FAMILIES` to run the real full checker acceptance test.

Parent validation: both Python modules compile, six local contract tests pass,
and the real replay rejection test passes on Carrack using the supported
`replay-linux-target/release/xtask` build. Missing round/state evidence and an
invalid cursor are rejected by the native comparator, not a mocked result.
The positive full-checker integration remains unrun: no frozen current-bundle
configuration, trace/SASS inventory, and family evidence set has been supplied.
These results do not establish current-stack racecheck coverage.

## Explicit retained-native admission (runner still blocked)

`fresh_admission.py ABS_REQUEST_JSON NEW_OUTPUT_JSON` executes CPU replay only.
Request schema `fresh-default-racecheck-admission-request-v1` has exactly collection
(absolute directory), input_digest_manifest/config/manifest/families/review/
product_identity/product_source_archive/product_build_receipt (absolute path+sha256
references), and current. Current has inputs:{xtask,ptx,model,prompt},
tools:{sanitizer,profiler,disassembler,replay}, gpu_identity XML reference,
kv/graph/case/selectors:{}/ordinary_verify_policy_expectation:ordinary-exact-default-v1.
Nested refs are absolute/hash-bound; config copies and v2/full obligation stay strict.
Product identity is the actual freeze-current-product::build MERGED
BUILD_ROOT/product/build-identity.json, not source-identity.json alone. Both use
schema new-current-product-source-v1; the merged document additionally requires
the builder's executable/PTX digests, PTX input, freeze receipt digest, product/target
roots, host/PTX build descriptions and external gaps. Exact fields/types are
checked without pinning a run, revision or product digest. A different builder
schema needs a separate reviewed contract; no fabricated field fallback exists.
Use product_source_archive at BUILD_ROOT/freeze-provenance/source.tar: the
builder COPIES this archive and lists that path in BUILD_ROOT/product/SHA256SUMS.
The external original freeze/source.tar is not implicitly a member of this
checksum receipt even if byte-identical. Parent pins the merged identity, copied
archive and product/SHA256SUMS in the request; that receipt must bind those bytes,
current X/PTX and zero build/postcheck/wrapper statuses. External build/toolchain/
PTX gaps remain binding, not authentication.
Review schema fresh-default-racecheck-review-v1 has exactly decision:
approve-all-launched-full-v1, reviewer, bindings (collection_checksums plus the
seven request artifact references except review), derivers, evidence and limitations.
Derivers include admission/checker/reuse/family_inventory/collector_script/
collector_support/supervisor/runner/product_builder refs; collector code must match
the fourteen-input manifest. Evidence has exactly trace_global_ordinal_alignment/
driver_image_binding/sanitizer_support refs. Evidence and deriver files must be
nonempty. Review limitations is nonempty. Parent-provided expected review/product
digests are trust inputs; document presence/hashes do not prove their judgments.
The collection GPU XML is frozen before parsing; both Comfy snapshots must be
literal false. The validator recomputes raw joins, executes CPU replay on race
and coverage reports, then rechecks references, snapshots and collection membership.
Snapshot Blob references name immutable JSON chunk manifests; their `bytes` and
`sha256` describe the concatenated payload, not the manifest file. Admission
freezes the manifest and each readonly chunk, verifies chunk layout and digests,
and checks the aggregate byte count, hash and readonly metadata before replay
and during final rechecks. Blob paths must be canonical absolute paths, matching
the collector's absolute output contract rather than an implicit replay CWD.
Success says evidence_origin:precollected-native and execution_in_this_run:false;
there is no full406/native-collection claim. Synthetic tests use fake replay.
No runner block or legacy reuse contract changes in this separate unit.

## Read-only raw inventories

`nsys_node_inventory.py ABS_SQLITE NEW_JSON` reads a closed SQLite export in
read-only/query-only mode, checks integrity and unchanged database bindings,
and preserves kernel row IDs, names and launch dimensions. Graph table samples
are bounded and labeled incomplete. Timestamp order is not a sanitizer global
ordinal; this tool performs no cross-process launch alignment or coverage approval.
Unused empty StringIds are valid, but duplicate IDs and missing or empty names
referenced by launched kernels reject. Seven CPU tests and an actual retained
1,342-kernel capture pass. That historical capture does not certify current
boundary or graph coverage.

`fresh_family_inventory.py ABS_COLLECTION ABS_INPUT_DIGEST_MANIFEST NEW_JSON`
checks a completed family collection's exact 14 ordered inputs, including the
policy expectation and supervisor, original command/status/environment files,
native policy markers, retained replay outputs and raw launch/count consistency.
It emits observations and hash references with `independently_reviewed:false`
and `native_qualification:false`, never an approval field. Seven CPU tests pass;
an authentic new-policy family collection has not yet been supplied. Checking a
retained replay verdict is not executing replay. Trace alignment, SASS classes,
witness derivation and independent review remain separate requirements.
