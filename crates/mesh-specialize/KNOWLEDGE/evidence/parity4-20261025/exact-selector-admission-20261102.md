# Explicit ordinary-exact candidate admission

The qualification runner now admits an optional coherent profile containing
`MESH_SPECIALIZE_GDN_CANONICAL_INPUT`,
`MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT`,
`MESH_SPECIALIZE_GDN_VERIFY_MLP`, and
`MESH_SPECIALIZE_GDN_VERIFY_ATTENTION`, all set to `on`, only when the global
canonical target is off. The existing sliced-prefill selector remains supported.
Partial profiles, off or boolean values in this profile, unknown keys, and
multiple JSON documents are rejected before execution. The frozen input and its
digest bind subsequent candidate launches; controls do not receive the profile.

Score admission first checks that the actual report environment matches the
frozen profile. This explicit branch requires resolved, requested ordinary-exact
handles and actual GDN input/output, MLP, and attention enqueue counts. Verify
requires positive counts; decode requires zero verify application. Legacy verify
counter requirements remain mandatory for the legacy branch. FP8 ordinary direct
and grouped attention requirements remain mandatory in both branches. No count
is fabricated to describe an intentionally bypassed implementation.

The literal 406-row inventory, quality thresholds, model inputs, rejection rules,
and sanitizer obligations are unchanged. This is candidate admission, not a
default promotion or a completed qualification result. Shared SwiGLU is not
admitted by this profile.

Parent validation passed the full `test-qualification.sh`, including exact-score
negative fixtures, and `qualification-selector-contract-tests.sh`. Missing,
zero, wrong-path, mismatched environment, unresolved handles, global canonical,
false decode-application, and missing legacy-counter mutations reject. All four
profile keys retain missing/off/boolean negative coverage. `bash -n` and
`shellcheck -x -P SCRIPTDIR` pass for all changed shell files. Successful selector
fixture evidence is retained at
`/tmp/ulw-ninfer-resume-20261102.lvBlne/selector-after-lint/qualification-selectors.vnhOZS`.
The full reducer fixture evidence is retained at
`/tmp/ulw-ninfer-resume-20261102.lvBlne/qualification-after-binding/script-tests.3y1iV3`.
