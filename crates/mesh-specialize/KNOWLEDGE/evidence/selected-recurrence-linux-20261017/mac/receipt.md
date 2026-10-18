# One retained CPU qualification

PASS. One call to the actual path-dependent mesh-specialize
gdn_selected_recurrent_reference::run, one history_prefixes call, one final
qualification execution. No GPU calls, contexts, new captures, or remote writes.

HEAD read directly from worktree git metadata:
372ec24ad3c4987a4c21d75ec926800b94c8d45f.

Input copied read-only with scp from carrack.patio51.com:
/home/ndizazzo/dev/mesh/worktrees/same-operand-observation-20261017.2blOQe/depth1-off.json
Local wc/shasum before parsing, independent remote wc/sha256sum after copy, and
final remote wc/sha256sum all return 54350651 bytes and
fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e.
The driver also requires that exact local length and hash before JSON parsing.
Final remote output is remote-after.txt; the original input snapshot is retained.
scp, local identity check, initial remote identity check, final remote identity
check, and source-before/source-after cmp all exited 0.

Admission required all_passed=false, verify_rows=2, same_operand_control PASS
with no failures, exactly four true endpoint equal guards, recurrent dimensions
[48,128,128], history dimensions [3,10240], and every independently decoded raw
array's exact extent, little-endian encoding, SHA256 and finite FP32/BF16 words.
Key heads 16 follows from the exact 4096-word Q/K two-row extents and width128.
All 26 arrays admitted. observed-manifest.json binds every observed binary.

Reference inputs were Q, K, full stride10240 convolution, beta, decay and S0 only.
No retained output, delta, fold state, or production helper constructed an
expectation. History inputs were H0 and prepared-history rows1,2 as projected
rows p0,p1, never convolution values. The old2 binding was also checked.
expected-manifest.json binds all independently constructed lossless binaries.

result.json retains the complete ordered comparison plan and all expected and
observed hashes. Twenty components passed, 6481920 words and 25657344 bytes.
No mismatch, numerical tolerance, skipped component, or unexecuted component.
The comparisons cover eight complete states, eight complete FP32/BF16 row-output
arrays, one complete delta array and three complete history arrays.

Negative checks ran first against owned copies of Q. Valid input and identical
comparison passed. Wrong count, wrong hash, malformed hex and nonfinite words
were rejected. One flipped bit was detected at byte29, word7, coordinates
[0,0,7], expected bits3a0a106f versus observed bits3a0a116f. Both hashes and five
bounded neighboring values are retained in negative-checks.json.

All Cargo commands ran serially with no other observed cargo/rustc process,
through MACOSX_DEPLOYMENT_TARGET=26.0 just with-lld cargo ... --offline
--manifest-path <this-root>/Cargo.toml and an owned CARGO_TARGET_DIR.
An initial driver build exited101 for a missing BTreeMap value annotation and
unused import. Only the temporary driver was corrected before qualification.
build.log preserves that failure. Final build, negative checks and qualification
each exited0. Commands and final logs are retained, as is Cargo.lock.

No workspace file was edited. source-before.sha256 and source-after.sha256 are
identical for the reference and all reference submodules/tests, registration,
crate/root manifests, workspace lockfile and Cargo configuration. The reviewed
reference source hash is
5d7e1a37577c86350ee623ff6c6f3c1691e040c40af4685a7a2ec6c031336ddf.
Only temporary Rust driver files received LSP checks, with no diagnostics.
No claim is made about existing reference-test analyzer errors.

Driver modules own admission, exact comparison, and qualification execution.
Typed operands enter the reference after boundary decoding. No unsafe code,
numeric casts, production source edits, or tolerance comparisons were added.
The temporary main.rs is 310 nonblank lines and is retained exactly as executed
rather than reorganized after qualification.

This evidence qualifies only this host against this immutable layer00 two-row
fixture. Original legacy serial-M1 byte failures, strict failed oracle/receipt,
all_passed=false, and native admission remain unchanged. Cross-platform/math,
model quality, native recovery and all-layer capture remain unqualified.
kb: none, by explicit instruction not to edit workspace knowledge or evidence.
