# Owned native diagnostic process supervision

The fresh-default identity and boundary launchers use an owned Python supervisor
instead of killing a timeout process and its native child simultaneously. The
supervisor creates a session, acknowledges readiness, and waits for the wrapper's
ownership acknowledgment before launching work in a separate process group.
The wrapper therefore knows which process it owns before native execution starts.

On interruption the supervisor kills the work group, waits for the direct child,
and, on Linux, reaps adopted descendants as a child subreaper. It returns 137
only after the work group is absent. Wrapper HUP, INT and TERM statuses remain
129, 130 and 143. A command deadline returns 124 after reaping. Normal command
exits, including 0 and 7, remain unchanged. A bounded wrapper fallback treats
uncertain retirement as a failed postcheck and retains caches.

This fixes two failures found during actual CPU integration tests: native work
could start before the parent consumed its readiness acknowledgment, and Linux
could retain an orphaned child after a simultaneous group kill. The failed
Linux test root and earlier launcher versions remain retained. No child-absence
assertion was weakened.

The parent ran syntax, ShellCheck, Python compilation and all six lifecycle tests
on both Darwin and Carrack Linux. Tests cover normal exits, setup failure,
pre-acknowledgment execution gating, inherited ignored SIGINT, HUP/INT/TERM
cleanup with child absence before postchecks, and deadline cleanup. Linux test
evidence is retained under `tmp/ulw-resume-20261102.sg9xp3/launcher-lifecycle-tests-v2`
in the parity worktree; the test log SHA256 is
`e82b8d540034aa299d80a821117de27f951a05425baedc40f19a0c9866bb20c6`.

```text
supervisor 90b7579fbc9783debe293b60764fb8a7fce056252d0fc0c26d8ca6abe9806653
boundary launcher 62fa2ed9785de70a672cfc7c65ede53a22ae8bb2561bc1600944f274adc260e0
identity launcher 50bea9951be296a6b044e5f685cd61a72d08d0950906e47ce924abc8c8a8208f
test c00e7a6f8742b75ede3f7a303ba4909db5ff86656e895ea75fcae8f7e9a35b6d
```

The tested set is staged together under `inputs/default-policy-launchers-v4`.
Both launchers reject a busy GPU lock before creating an output root. The
identity launcher subsequently passed authentic BF16 and FP8 no-selector native
identity checks with input and service postchecks; BF16 ordinary token 20438 at
index 14 remains unchanged. The fresh 224-case default-policy matrix is still
running. Process supervision does not itself qualify runtime arithmetic, safety,
quality, performance or the complete acceptance matrix.
