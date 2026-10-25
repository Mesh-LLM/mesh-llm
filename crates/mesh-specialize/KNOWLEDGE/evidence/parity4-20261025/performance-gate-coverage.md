# Required performance metrics gate parity

The final parity contract requires target prefill, matched decode and full-request
performance, not only request wall and peak memory. A parent source audit found
that the first gate implementation recorded those three attribution metrics as
informational. A complete receipt set could therefore have passed despite slower
prefill or decode, or without those measurements at all.

`validate.rs` now gates `target_prefill_ms`, `decode_tok_s` and `full_request_ms`
and marks missing pairs INCOMPLETE. Existing cost orientation, median point
requirement at most 1.0, bootstrap/t interval algorithm and RNG consumption order
are unchanged. Higher-is-better decode is still inverted into cost before its
verdict. New primary wall/memory metrics retain their separate RNG stream.

The regression uses complete otherwise-passing evidence. Removing one required
measurement must prevent PASS; making each metric slower across all pairs must
produce FAIL. Complete fixture coverage now reports 175 metrics instead of 70.
The independent Python traversal test still compares all 12 archived metrics in
the same cell order and exact numeric fixtures remain unchanged.

Parent executed 21 focused gate tests and warning-denying xtask Clippy, both
successfully. This repair strengthens coverage of the user's existing requirement;
it does not change the statistical contract, certify missing samples or establish
performance parity.
