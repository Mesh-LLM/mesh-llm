# Offline generation exporter validation

Command: `python3.12 .omo/notes/current-generation-quality-rows-test.py`
Exit code: 0.
Observed output:

```text
...
----------------------------------------------------------------------
Ran 3 tests in 2.261s

OK
```

This is synthetic CPU fixture validation, not inference QA. The fixture has 56 ours processes (four profiles, two prompt lengths, seven repeats), genuine 256-element generated ID arrays, 106/512-element prompt arrays, inline raw timing, original-shaped launch/process/command receipts, and inert executable/PTX/model bytes. No inference executable is launched.

The initial `python3` invocation failed because the workstation default Python lacks `hashlib.file_digest`; the imported current NLL Inputs implementation requires Python >=3.11. Python 3.12 is installed and passed. Language-server error diagnostics for both new files were clean after correcting fixture annotations.

## manualQa

### surfaceEvidence

| Scenario ID | Criterion reference | Surface | Exact invocation | Verdict | artifactRefs |
|---|---|---|---|---|---|
| offline-export | bounded generation export | Python CLI-shaped synthetic fixtures | `python3.12 .omo/notes/current-generation-quality-rows-test.py` | PASS, synthetic only | test-source, run |
| retained-matrix | real current generation evidence | Existing matrix receipts | Not run: no local retained matrix or authenticated provenance was supplied | FAIL, missing prerequisite | contract |

### adversarialCases

| Scenario ID | Criterion reference | Adversarial class | Expected behavior | Verdict | artifactRefs |
|---|---|---|---|---|---|
| wrong-build | frozen build join | identity mismatch | reject, empty completed rows | PASS, fixture | test-source, run |
| missing | original receipt presence | missing evidence | reject, empty completed rows | PASS, fixture | test-source, run |
| nonzero | original exits | process failure | reject, empty completed rows | PASS, fixture | test-source, run |
| length | 256 IDs | truncated output | reject, empty completed rows | PASS, fixture | test-source, run |
| repeat | seven repeats | incomplete matrix | reject, empty completed rows | PASS, fixture | test-source, run |
| divergence | active C1 | unequal ordinary/MTP IDs | reject, retain diagnostics | PASS, fixture | test-source, run |
| runaway | existing generation predicate | special-token runaway | reject | PASS, fixture | test-source, run |
| loop | existing generation predicate | novel triple eightgram | reject | PASS, fixture | test-source, run |
| first-difference | divergence boundary | length-only boundary | index equals shorter length | PASS, fixture | test-source, run |

### artifactRefs

| ID | Kind | Description | Path |
|---|---|---|---|
| test-source | Python test | Executed synthetic fixture scenarios | `.omo/notes/current-generation-quality-rows-test.py` |
| run | captured tool output | Exact command, exit code, and output transcribed above | `.omo/notes/current-generation-quality-rows-validation.md` |
| contract | source contract | Required real collection and provenance prerequisites | `.omo/notes/current-quality-join-contract.md` |

No SSH, GPU, Cargo, git, service, installation, or product commands ran. Real generation correctness remains unverified.
