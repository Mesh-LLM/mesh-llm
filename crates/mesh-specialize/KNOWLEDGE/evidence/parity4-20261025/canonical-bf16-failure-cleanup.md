# Canonical BF16 failure cleanup

All ten BF16 failure scenarios passed with canonical target arithmetic, in
eager and graph-auto modes. The five sites were capacity admission, injected
forward failure, injected hidden export failure, final drain, and wrong-extent
reuse. Parent checked both Run and Skip receipts at every site.

Each receipt observed drained streams, zero live readers, no retained owner,
no readable stale hidden export, and a successful next request. Capacity failure
was rejected before mutation; forward/export failures poisoned the affected
sessions. The report's actual injected site was checked rather than inferred
from its filename. The two partition JSON files bind all ten raw reports.

These observations cover only BF16 failure cleanup. FP8 failure rows are still
running, and the canonical midround EOS fixture is separately unqualified.
Successful cleanup does not establish quality, performance, or full lifecycle
parity. The active batch retains every row verdict and its full 406-row inventory.
