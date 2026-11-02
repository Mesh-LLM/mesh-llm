# Rejection witness receipt binding

The parent reproduced `Cannot index boolean with string ("schema")` in the
unchanged positive rejection-witness contract fixture with jq 1.8.2. The jq
pipeline bound `$receipt` after a boolean chain, so it received the chain's
boolean result instead of the slurped report. Bind `.[0]` before the chain.
Every report, expected-case, cursor, round, and rejection-witness requirement
remains required.

The real contract test now passes. Additional negative fixtures reject multiple
report documents, empty or multiple expected cases, multiple expected documents,
an incorrect target cursor, and unequal run/skip rounds. Parent execution of
`bash rejection-validation/contract-tests.sh` and the full `test-qualification.sh`
passed after the fix. Syntax and source-aware ShellCheck passed for both files.
These CPU fixtures validate admission, not native state or rejection behavior.

The successful full reducer fixture evidence is retained at
`/tmp/ulw-ninfer-resume-20261102.lvBlne/qualification-after-binding/script-tests.3y1iV3`.
