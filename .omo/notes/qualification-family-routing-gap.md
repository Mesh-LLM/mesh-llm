# Qualification family-routing status

The parent reports that partition-specific family routing was integrated, tested, and committed as `a4f1377cf7`. The new immutable Carrack overlay is `inputs/qualification-admission-a4f1377cf7`; the parent reports runner SHA-256 `85ac2643c592302efdf26e12b0f718eb27f38077df8c2112b7ee2dd778ebdba3`. This report has not independently inspected the remote overlay. Existing jobs using `inputs/qualification-admission-8bb15bd613` must keep their original overlay unchanged.

The current launch preflight requires separate family lists for BF16/off, BF16/auto, FP8/off, and FP8/auto, and compares each list with its own receipt sidecar. Byte equality with an old default list is not grounds for rejection: a newly reviewed list can have identical bytes. The parent still must establish authentic current trace/SASS review, sidecars, native replay, and nonzero instrumentation for each partition. A synthetic union or a missing/zero-instrumentation waiver is not sufficient.

Partition routing is resolved according to the parent's integration report, but native coverage and the current identity diagnostic remain pending. The launcher is not ready for a full run until those gates pass. No remote inspection, GPU, SSH, Cargo, git, or service operation was performed for this update.
