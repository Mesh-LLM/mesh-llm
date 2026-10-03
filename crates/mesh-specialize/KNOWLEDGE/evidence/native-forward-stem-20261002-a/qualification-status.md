# Bounded stem diagnostic qualification status

Overall native forward qualification: BLOCKED. This record does not approve native
MTP admission, source arithmetic, quality, timing or whole-model throughput.

| Scenario | Evidence | Result |
| --- | --- | --- |
| T1/T5 mixed and actual target-hidden stem | `report.json`, `stem_diagnostic.cases` | Four cases, five exact finite-word comparisons each pass. Inputnorm is conditional on captured FC. |
| Wrong gain, wrong packing, interior corruption, nonfinite/overflow and incomplete cases | `stem-linux-tests.log` | Native Linux tests pass; mutation and report-completeness regressions exercised. |
| Adjacent native forward consistency | Control and candidate `report.json`, N5 partition phases | FAIL before and after change, identical K-state byte 71156/81920 and hashes. No weakened comparison. |
| Memcheck | `../native-forward-stem-memcheck-20261002-a/run.log` and `report.json` | Zero sanitizer errors; diagnostic cases pass; complete checker still exits 1. |
| Synccheck | `../native-forward-stem-synccheck-20261002-a/run.log` and `report.json` | Zero sanitizer errors; diagnostic cases pass; complete checker still exits 1. |
| Racecheck | `../native-forward-stem-racecheck-20261002-a/exit-status.txt`, `run.log`, empty `report.json` | INCOMPLETE, timeout exit 124 after 2400 seconds. No sanitizer summary, not a pass. |
| FC independent arithmetic | `report.json`, `stem_diagnostic.fc` | UNRESOLVED, zero certified words, no scalar CPU FC calculation substituted for MMA. |
| CUDA source correspondence | `source-files.sha256` checked against local source, `source.patch`, `hashes-before.txt`, `hashes-after.txt` | Source files match the tested tree; executable/PTX/artifact/fixture hashes unchanged during each trial. |
| GPU trial cleanup | Each trial's `units-before.txt`, `units-after.txt`, `ninfer-health-restored.txt` | Both initially active authorized units restored to active; Ninfer health succeeds. |

The next bounded increment is to isolate the N5 K-state divergence with exact
comparisons intact, then obtain completed racecheck coverage. Independent
source-faithful FC/norm arithmetic and accepted-output equivalence remain open.
