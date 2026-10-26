# BF16 context512 decode scoring observation

The optimized default decode scorer completed all 49,148 targets across four
domains. Mean NLL is 1.6140329006201761, a control-relative difference of
-0.45545%, with all domain means improved. The unchanged decode dispatch
predicate passed; canonical arithmetic remained off.

The parent downloaded and checked every candidate score record against control:
target IDs match exactly; log probability/logsumexp and top probabilities are
finite; top IDs are unique and in vocabulary; probabilities are ordered and
their top-64 mass is bounded. Per-domain NLL reconstructs the manifest.
Ten targets lost more than two nats, a fraction of 0.0002034671. The JSON
observation retains all four score-file hashes and numerical summaries.

Fresh-process decode repeat subsequently matched all four score files byte for
byte and all full-vocabulary logit hashes exactly. The independent comparator
completed on Carrack with all nine gates passing, including decode-mode scoring,
and the additional +0.1% control-relative ceiling passed. Parent checked the
actual repeat dispatch and comparison bindings. The summary and comparison JSON
retain that bounded quality result.

This closes only the BF16 context512 decode slice. It does not qualify canonical
arithmetic, other windows, performance or promotion. The separately completed
verify slice was not substituted for decode repeatability.
