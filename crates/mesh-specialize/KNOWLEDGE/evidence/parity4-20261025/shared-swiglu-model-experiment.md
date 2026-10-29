# Shared SwiGLU model experiment

`MESH_SPECIALIZE_CANONICAL_SHARED_SWIGLU=on` enables the shared-weight ordinary
SwiGLU kernel only inside explicit canonical verification. It requires
`MESH_SPECIALIZE_CANONICAL_TARGET=on`; missing/off values retain the token-row
control, and unknown values fail parsing. Ordinary M1 and prompt dispatch do not
use this selector. Each supported row count resolves its named T1..T5 function.
The grid remains one CTA per eight output channels, with token chains inside
the CTA rather than a token grid dimension. Enabling the selector alone cannot
activate canonical arithmetic or change ordinary request behavior.

The actual standalone operator passed all 75 cases against independent FP64
arithmetic and ordinary GPU controls. T2..T5 median event costs relative to the
ordinary token-row control were 0.7823, 0.6956, 0.8953, and 0.9077. T1 was slower
at 1.0350, so ordinary decode is deliberately excluded. All five CUDA function
resources reported zero local and shared bytes. This is operator evidence, not
a model speedup or complete safety qualification.

The new model selection reports successful shared-SwiGLU host enqueues separately
from total canonical work. Handle resolution occurs only on explicit opt-in;
the selector and geometry have pure tests. Host validation passed 46 canonical
tests, Linux check, and warning-denying engine/xtask Clippy. Native validation
passed 58 canonical tests, both Clippy checks, and `just specialize-tools-build`.
All 925 source checksum checks passed across the immutable bundle build; the
five owning local source files match that manifest exactly. The bundle bindings
are in `shared-swiglu-model-build.json`.

Model application, exact off/on state and token comparisons, affected-stack
sanitizers, quality, and alternating paired request timings remain unrun. The
candidate is not promoted. The prepared GPU script checks its winning standalone
operator prerequisite, then three bounded sanitizers before any model request.
