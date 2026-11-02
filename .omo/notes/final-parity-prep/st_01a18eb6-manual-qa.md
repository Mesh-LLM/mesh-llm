# manualQa: final parity prep (st_01a18eb6)

No ulw-loop plan exists (`agentToolkit.status()` returned ULW_LOOP_PLAN_MISSING), so the evidence lives in the caller's notes dir: `.omo/notes/final-parity-prep/`. HEAD is 42800f6278.

## surfaceEvidence

| id | criterion | surface | invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| S1 | ours bundle from fresh archive of HEAD | CLI (Carrack, systemd unit) | `systemd-run --user --unit=parity-finalbuild2 … bash inputs/final-bundle-build.sh` | PASS (build=0 ptx=0, sha256sum -c OK) | A1, A2 |
| S2 | NInfer adapter + receipt, pin untouched | CLI | `NINFER_ADAPTER_OUTPUT_DIR=$RT/final-ninfer-adapter bash <archive>/…/ninfer-adapter/build-adapter.sh` | PASS (NINFER_ADAPTER_BUILD_OK b02e7e89…, pin porcelain 0) | A3, A4 |
| S3 | ROOT generation (manifest/commands/quality) | CLI | `bash $RT/inputs/final-parity-gen.sh` | PASS (490 jobs, 60 NLL rows, FINAL_PARITY_GEN_OK) | A5, A6, A7, A8 |
| S4 | run-parity.sh CPU prechecks up to GPU lock | CLI | `PRECHECK_ONLY=1 bash $RT/inputs/final-parity-run.sh` | PASS (RUN_PARITY_PREFLIGHT_PASS, ADMISSION_DRY_RUN_OK, gate failures=0) | A9 |

## adversarialCases

| id | criterion | class | expected | verdict | artifactRefs |
|---|---|---|---|---|---|
| X1 | manifest hash binding | tampered input (ptx hash) | preflight rejects | PASS (rc=2 manifest build/matrix precheck failed) | A10 |
| X2 | PTX env binding | swapped artifact | preflight rejects | PASS (rc=2) | A10 |
| X3 | NInfer pin | wrong pin env | preflight rejects | PASS (rc=2 pin differs) | A10 |
| X4 | no overwrite | pre-existing output | preflight rejects | PASS (parity output already exists) | A10 |
| X5 | GPU isolation | precheck must not take GPU lock | lock file mtime unchanged, no parity.json in ROOT | PASS (mtime 17:17:32; ROOT holds only the 5 inputs) | A9, A10 |
| X6 | quality completeness | missing required rows | gate reports them | PASS as detection; **open risk**: 8 rows unproduced, so the final verdict will be INCOMPLETE | A9 |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| A1 | log | ours build output | .omo/notes/final-parity-prep/tmp_finalbuild.out |
| A2 | checksum | ours bundle SHA256SUMS | .omo/notes/final-parity-prep/final-bundle-42800f6278_SHA256SUMS |
| A3 | log | adapter build | .omo/notes/final-parity-prep/tmp_final-adapter-build.log |
| A4 | checksum | adapter receipt | .omo/notes/final-parity-prep/final-ninfer-adapter_SHA256SUMS |
| A5 | json | manifest copy | .omo/notes/final-parity-prep/root_manifest.json |
| A6 | json | quality.json copy | .omo/notes/final-parity-prep/root_quality.json |
| A7 | json | quality provenance | .omo/notes/final-parity-prep/root_quality-provenance.json |
| A8 | checksum | ROOT inputs | .omo/notes/final-parity-prep/root_INPUTS.sha256 |
| A9 | log | precheck output | .omo/notes/final-parity-prep/tmp_final-parity-precheck.out |
| A10 | log | adversarial preflight | .omo/notes/final-parity-prep/adversarial-preflight.out |
