# Seal timing correction

`results.sha256` was emitted inside `finish.sh` before its final success line.
Its later verification therefore found exactly one mismatch, `finish.log`.
No source, binary, PTX, or test-result receipt mismatch was found.
The initial seal and failed verification are preserved without alteration.
`final-receipts.sha256` was emitted after all scripts exited; its complete
verification passed, exit 0, in `final-verification.log`.
