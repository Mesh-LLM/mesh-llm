# manualQa

No ULW plan or caller evidence directory was provided; artifacts are in the owned notes namespace. `apply_patch` is unavailable, so fixture execution is unrun. The parent must apply and run the patch.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
|---|---|---|---|---|---|
| syntax | Python fixture syntax | CLI | `python3 -c 'import pathlib; p=pathlib.Path(".omo/notes/qualification-storage-measure-contract-tests.apply_patch").read_text().splitlines(); source="\n".join(x[1:] for x in p[2:-1])+"\n"; compile(source,"contract-tests.py","exec"); print("Python syntax: PASS")'` | PASS | patch, qa |
| patch | Complete apply_patch artifact | CLI | `python3 -c 'import pathlib; p=pathlib.Path(".omo/notes/qualification-storage-measure-contract-tests.apply_patch").read_text().splitlines(); print("--- /dev/null\n+++ .omo/notes/qualification-storage-measure-contract-tests.py\n@@ -0,0 +1,%d @@" % (len(p)-3)); print("\n".join(p[2:-1]))' \| patch --dry-run -p0` | PASS | patch, qa |
| valid | Actual schema, hashes, case totals, inode deduplication | CLI | `python3 .omo/notes/qualification-storage-measure-contract-tests.py` | FAIL: unrun, `apply_patch` unavailable; fixture script not installed | patch, qa |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
|---|---|---|---|---|---|
| hardlinks | Physical totals | shared inode across stores | Count once globally and once per case | FAIL: unrun, `apply_patch` unavailable | patch, qa |
| malformed | Manifest validation | zero-length chunk descriptor | Incomplete with invalid descriptor warning | FAIL: unrun, `apply_patch` unavailable | patch, qa |
| missing | Manifest validation | missing referenced chunk | Incomplete with missing chunk warning | FAIL: unrun, `apply_patch` unavailable | patch, qa |
| unfinished | Completion detection | state store without case report | Incomplete, no measurable cases | FAIL: unrun, `apply_patch` unavailable | patch, qa |
| symlink | Path boundary | symlink evidence directory | Reject with incomplete status | FAIL: unrun, `apply_patch` unavailable | patch, qa |

## artifactRefs

| id | kind | description | path |
|---|---|---|---|
| patch | apply_patch | Five focused synthetic contract tests | `.omo/notes/qualification-storage-measure-contract-tests.apply_patch` |
| qa | manual QA | Matrix and exact static validation invocations | `.omo/notes/qualification-storage-measure-contract-tests-manual-qa.md` |
