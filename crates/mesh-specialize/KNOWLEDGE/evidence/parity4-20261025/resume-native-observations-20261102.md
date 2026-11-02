# Native observations after checkpoint resume

These results are bounded evidence, not C1-C4 completion. Runtime bundle d712
and the pinned NInfer scorer remain unchanged.

## Reference input-token equivalence

The existing NInfer scorer's four actual `Engine::tokenize_text` return vectors
were observed through GDB, without calling replacement tokenization code or
modifying its source/binary. Each vector has 12,288 IDs and matches the frozen
candidate LE-u32 digest:

| Stream | SHA-256 of actual LE-u32 IDs |
| --- | --- |
| wikitext-00 | `06276cdf972fd597b2ea3380e0b8cfabb722eaf477838f14daf542da9520ee06` |
| pg19-00 | `ebb21937d9882fb375e8bd23c43b2fd56a5b2b744a9fe4f2028b640f0b04ec32` |
| ninfer-00 | `136e31b77f5ed3098709355f973a72dd02d78c68573b81ed5c1692cfa0acd6a3` |
| zhwiki-00 | `924921ef6c03d519c378f33529b7f42b7dbc5b0709e068a668854f41a550b544` |

Evidence: `RT/evidence/reference-token-observation-resume-20261102`, where RT is
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`. The observer verifies actual
UTF-8 call inputs against captured corpus bytes, reads bounded returned vectors,
and retains raw IDs and vector bounds. Its exit is 0, observer_complete and
tokens_match_candidate are true, and error is null. It intentionally terminates
only its owned scorer after return four, before scoring; scoring_completed is
false. This proves the named corpus input-ID equivalence, not NLL quality,
original build causality, or speculative output identity.
The original input checksum inventory and service/container postchecks also
pass. `observation.json` SHA-256 is
`d31c8b63c56b170c21bc163dcf819d79f46d091f19898ea4852648d586f2f239`.

## Default ordinary/speculative identity still fails

The native d712 BF16 eager fresh 2047-token/depth4 diagnostic exits 1 with
`ordinary/speculative continuation mismatch`. Output index 14 is `20438` in
ordinary decoding and `1248` in speculative decoding. Run and Skip report no
injected failure. Both native vectors remain in
`RT/evidence/default-identity-2047-d712-resume-20261102/native/case-0000.json`.

Same-pre-verify-state serial and batched diagnostic IDs agree within all four
recorded verify comparisons. Their accepted-prefix state differs from round 0,
first at `layers.00.gdn.history/byte 1718: 229 != 228`; subsequent rounds first
report GDN recurrent-state differences. At round 3 both same-state paths report
BF16 logits tied for IDs 1248 and 20438. This establishes accumulated state drift
before the final output divergence; it does not isolate the responsible
projection, convolution, recurrence, or fold operation. The literal C1 gate
remains failed and is not waived.

The first existing-selector isolation, `MESH_SPECIALIZE_GDN_FUSION_SCHEDULE=separate`,
passes this bounded native case. Its same-state diagnostic still records small
accepted-prefix differences, so this does not establish byte-identical serial
state or isolate one operation. It shows this prompt's final token identity is
sensitive to the GDN fusion family. Verify-fusion-off and five-row-off controls
remain pending. The separate schedule is not promoted from one passing case.
Its ordinary vector also changes at index 14 from default ordinary `20438` to
`1248`, matching the default speculative vector. The passing case therefore
redefines ordinary arithmetic rather than proving an exact repair of the
default target. The verify-only control is the narrower pending experiment.

## Sanitizer report-schema correction

The first separated nine-row GDN memcheck completes and reports
`ERROR SUMMARY: 0 errors`, but the route validator rejects it because it looked
under `execution.fp8_prefill_sliced`. Actual qwen-model-bench reports place the
counter under `execution.stream_forward.fp8_prefill_sliced`, with 192 selected
`fp8_a16_sliced_t16_w4s1` launches. The owning stream execution-report source
confirms that nesting. The same incorrect assumption affected the producer
validator and its synthetic fixtures.

The sanitizer and producer validators now require the actual nested path;
fixtures model it and reject the former misplaced path. The separated sanitizer
contract has 121 passing cases and producer/timing fixtures pass. A fresh
schema-correct GPU run is pending. The clean nine-row memcheck alone does not
certify all tools, rows, or coverage. Retain the earlier rejected attempt at
`RT/evidence/gdn-separate-sanitizers-61d5e2a4f1-resume-20261102` unchanged.

The schema-correct nine-row run has clean memcheck, synccheck, and racecheck
verdicts. Its final inventory join rejected whole execution-report equality:
graph captures/replays and unrelated decode enqueue counters vary across tool
processes. The target sliced-K route counters match. Coverage admission now
compares that route plus exact selectors, prompt, capacity/output count,
executable/PTX hashes, and device identity. It does not compare incidental
graph-capture counts. Fixtures explicitly accept changed capture counters and
reject changed prompt identity; all 125 sanitizer fixtures pass. The fresh
target-bound run is pending; this change is not a retroactive full safety pass.
