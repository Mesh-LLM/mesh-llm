# Committed-prefix stochastic draft reuse

Default-off `MESH_SPECIALIZE_STOCHASTIC_REUSE=on` retains the native draft owner
between stochastic rounds. The control remains a full true-hidden rebuild.

Native draft state contains only K/V. Recursive proposals cannot modify rows
below the round base. After actual target verification, the candidate drains,
rewinds the draft frontier to that base, and overwrites every newly retained row
using true target hidden and the shifted committed token sequence, including the
replacement or bonus. Only after this teaching completes does it retain the new
draft owner/output for another round. It does not rewind or approximate target
GDN state. Rejected proposal suffixes are never exposed past the committed cursor.

The random draw schedule and p/q filtering are unchanged. A qualification must
compare all generated IDs and verification traces with the rebuild control and
require positive teacher/reused-round counters plus fewer reconstruction rows.
The new path still reads actual proposal logits and uses ordinary serial M1
target arithmetic. It is not a claim of fast batched stochastic decoding.

Cross-Linux and native warning-denying Clippy and native release build passed.
Exact live replay, memory ownership, safety, and cost evidence remain pending.
No default changes.
