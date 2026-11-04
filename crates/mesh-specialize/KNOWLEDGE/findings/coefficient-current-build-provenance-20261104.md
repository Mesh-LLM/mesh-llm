# Current coefficient device build provenance

The coherent policy, physical quota, diagnostic rewind and coefficient candidate
now has a fresh exact PTX rebuild with complete resolved compiler-input coverage.
This establishes current build provenance only. Native correctness, full quality,
affected-stack sanitizers and matched NInfer performance remain unqualified.

## Source and host

The isolated source archive is
`3d9d01b8a07d1f4f40d9871cdaa85646ade6a3d243ae9bb3e03214411cb0391a`.
Against the coherent policy/quota base, exactly three reviewed source owners
change: the baseline coefficient specialization, its independent old-arithmetic
operator control, and the reference specialization/ABI test. One generated
165-byte device Cargo.lock matches the donor. All 227 nested device files have
the same bytes and modes as the original coefficient candidate.

The isolated host tools build passed every original formatting, check, test,
warning-denying Clippy and supported Just gate. There were 2,003 passing host tests
and 238 passing xtask tests, each with one pre-existing ignored test. Source and
archive immutability checks passed. The separate console-output gate also passed;
the pre-existing mold-unavailable linker fallback remains documented.

Host SHA256:
`e637d1d8e25c2b659f630c79ba66f7bfa4d85444d2db0001c326f4b93d85edca`.
Host product manifest SHA256:
`84532980bc08ea515b47c33779a2308cfef030c88be83ec9def8d2a2803367e2`.
Source-after manifest SHA256:
`143c15ce99d525d31d5e3b159cbc5e62cf492f41aa1716af54eb5aafd7950aec`.

## Fresh compiler-input proof

Review of the older successful donor build found 36 consumed rust-src files
outside its external-input inventory: 29 portable-simd and 7 stdarch files.
Those historical receipts remain unchanged. Present-day hashes do not prove
historical build-time content, so a fresh isolated build captured the complete
installed rust-src tree before compilation and checked every actual compiler
depfile against that earlier inventory.

The new build uses pinned nightly 2026-09-25, Rust NVPTX, the supported Just recipe,
unchanged sm_120a flags and the same three launch-bound transformations. It adds
no C/C++, nvcc, CMake, dependency fetch or compute library. Five actual compiler
depfiles bind all 748 consumed file inputs, including the 36 prior omissions.
Declared tool binaries and their recursive public-ldd file dependencies are
recorded before and after. Both source and external inventories are identical.
All 159 original commands and original/postcheck/final statuses are 0. Every final
receipt hash independently verifies.

Raw compiler PTX SHA256:
`e0a40eaafd9f8af5498252e2aa2a05a3dbfa22f80ac6596c7d416245191f9381`.
Transformed PTX SHA256:
`90182bee141afdd787fa4a583b2236b4d33196b6f1aed4c95438aca2de896e1b`.
Consumed-input closure SHA256:
`fc5bb242f1729fd50606e70cdca97ef257a309c1d40eda32c9bdd4981018275d`.
Final receipt inventory SHA256:
`ef42292fa79eef571c9078e7aa766b6e04dcfc1f0bf98f2120e6be4d68968cf1`.

The actual build root is `coherent-coefficient-ptx-closure-build-v3` beneath the
owned Carrack run root recorded in the task evidence. Two prior attempts failed
before compilation on observed ldd output formats. Their roots and statuses are
preserved. Narrow parser corrections retain all dependency hash checks; nine
deterministic closure fixtures pass on Darwin and Linux, with shell syntax,
local ShellCheck and Python compilation clean.

This proves the declared tooling and resolved rustc depfile input chain, not a
hermetic OS, kernel, all file access or dlopen trace. Exact reproduced PTX bytes
do not qualify the combined host's model behavior. Its native identity, quota,
edge, score and sanitizer gates remain separate, with no default promotion or
full 406-row, 35-cell or 15-mechanism parity claim.
