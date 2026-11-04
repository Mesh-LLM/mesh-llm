# Racecheck admission for a separate current host and PTX build

The full acceptance runner can now authenticate the coherent product's actual
separate host and PTX receipts. The legacy merged freeze identity remains a
distinct strict schema. The new coherent-separate-product-v1 identity references
the original build roots and versioned eleven-gate host attestation; it does not
fabricate old freeze fields or relabel the fresh PTX build as unrun.

The product-only validator checks the original source archive against every host
and device source file and mode, all eleven host build statuses, the exact host
product manifest, and the independent PTX build's original commands and exits.
It reopens the five compiler depfiles and verifies all 748 consumed inputs against
the recorded BEFORE inventory. Source, dependency membership, aliases, metadata
and signals are rechecked after family validation. It retains the bounded tooling
limitations and does not claim a hermetic operating system or historical proof.

Both runner preflight and final admission require the new validator module's
canonical path and SHA256 in the independent review's derivers. The complete
staged executable module tree must be authenticated before import. Merely
recording a module's own hash cannot substitute for this external binding.
Legacy reviews require no new key. Every native family, complete launch coverage,
tool/GPU/configuration, ordinary-default policy and production replay predicate
remains unchanged.

Validation passed shell syntax, ShellCheck and explicit Python compilation.
Thirteen new product tests and twelve legacy admission tests pass on Darwin and
Linux. The complete related validator suite passes 68 tests, with two existing
platform skips. The full acceptance reducer, selector isolation and rejection
contract tests also pass on both hosts using a complete staged runner tree.
An initially incomplete Linux test overlay omitted score-dispatch-fixture.json;
staging the existing file fixed that dependency failure without changing tests.

Actual CPU-only product admission authenticated 11,523 inputs, all 3,533 source
members, eleven zero host statuses, 159 zero PTX commands and all 748 consumed
compiler inputs. Result SHA256:
`46f5558dafb079b59ba4a69aac74f2eccb899a60afb619c54b8567e0cbed1024`.
The original output is
`RT/evidence/coherent-product-input-binding-20261104-v1.json` under the owned
Carrack evidence root. Its qualification, native execution and family coverage
flags remain false.

The tested source hashes are:

```text
coherent_product.py acd44ddf72c83c0ede8f1d8577bee3677e870b213482ae19d9900306d9eeed74
fresh_admission.py 745d86ddc5e3790694f69c98a8743381f4c29f9f502fef08c1d237aaf393cad6
fresh_racecheck.sh f385c58801487850b48cb8b91b66ed8a90f9b24353496cdb4795db134d2d6622
```

Four genuine current-product family collections and independently reviewed
request envelopes are still required before full 406-row acceptance. Passing
product admission establishes no native sanitizer, quality, timing or C1-C4
verdict. Existing failed and interrupted evidence and frozen V7 inputs remain
untouched. Current build provenance is documented separately in
[coefficient build provenance](coefficient-current-build-provenance-20261104.md).
