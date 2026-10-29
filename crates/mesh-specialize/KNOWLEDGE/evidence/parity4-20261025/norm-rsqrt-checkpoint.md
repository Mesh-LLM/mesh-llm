# Isolated prefill rsqrt checkpoint

Status: operator PASS, CHANGED, default exact. No promotion or speed claim.

The candidate changes only the inverse epilogue from rounded sqrt plus division
to `rsqrt.approx.f32`, after the same rounded mean and epsilon addition. Both
instantiations retain the virtual-512 reduction, BF16 residual-sum rounding,
weight arithmetic, geometry and copy behavior. Explicit
`MESH_SPECIALIZE_PREFILL_NORM_ARITHMETIC=exact|rsqrt` keeps exact as the default;
rsqrt requires the existing prefill norm parent. Decode and verify do not select it.

Parent read the implementation, independent reference, selector, dispatch and
operator trial. Host reference/selector tests and cross-Linux/xtask Clippy passed.
The pinned device build could not run on Carrack because its installed toolchain
has no `rustup` launcher. Parent used the same supported `just specialize-ptx`
recipe on the workstation with the pinned nightly, then built the matching native
host in the owned Carrack root. The build checked 742 source hashes unchanged.

Actual Carrack `run-norm-operators.sh` exited 0. The existing exact-prefill check
passed. All 84 new cases passed: seven row counts, three input families and four
copy/alias modes, with exact residual bytes, guards and unchanged input/ignored
buffers. Both exact and candidate results met the independent observable BF16
bound; their normalized BF16 outputs happened to have zero bit differences on
these fixtures. That is not a general EXACT arithmetic claim.

Both residual and embedding entries reported 48 registers, zero local bytes and
1024 static shared bytes under the actual driver JIT, unchanged by rsqrt. The
embedding exact PTX entry is byte-identical to the immutable control. The residual
exact entry differs only at four local branch labels renumbered 267 to 268; after
consistent label renaming its instructions are identical. The new entry contains
one explicit `rsqrt.approx.f32` site. This is emitted PTX proof, not SASS identity.

Operator binary SHA256:
`aa021b33b24dc2ecaca7233b870c79859a6c58237db8e7997c36e315a287853f`.
PTX SHA256:
`f37556136cfd7e57a4013dee702cb9763bd9265b68f40c66046c640f25545028`.
Raw reports remain under the owned `norm-operators` root and the parent evidence
root. Sanitizers, fresh-process model selector checks, paired model performance
and established long NLL/determinism/generation gates are still pending.

The subsequent early performance test completed three alternating exact/rsqrt
pairs at 8192 inputs, two outputs, capacity 40960, FP8 plain decode and raw-v2
timing. Candidate/control target-prefill ratios were 1.000771, 1.000887 and
0.999914; median 1.000771. Request-wall ratios were 1.000882, 1.001965 and
1.000656. Both output IDs matched in every pair. This is no demonstrated gain,
so rsqrt is not recommended for promotion. These short trials do not establish
NLL, long generation quality, sanitizer completion or final seven-pair parity.
Retain the default exact path and this negative early result.

The operator observes BF16 outputs, not hidden FP32 intermediates. The preserved
FP32 tolerance and one-ULP bound are applied as a rounding-cell observation check;
this does not establish the unobservable intermediate's error. Final qualification
must retain that limitation rather than silently treating the operator as full
quality certification.
