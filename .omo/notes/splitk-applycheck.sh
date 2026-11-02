#!/usr/bin/env bash
# CPU-only: splitk.patch applies to a fresh HEAD archive alone and on top of the candidate
# stack. Stack patches that HEAD already contains (vattn-fixed, mtpfc committed as 88e269f4eb,
# 2094d80696) are recorded as "in HEAD" when they reverse-apply, instead of being re-applied.
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
OUT=$RT/helper-splitk-gates
SRC=${SRC:-$RT/helper-splitk}
SCRATCH=$RT/tmp/splitk-applycheck
INV=crates/mesh-specialize/KNOWLEDGE/asm-inventory.md
LOG=$OUT/apply-check.log
rm -rf "$SCRATCH"; mkdir -p "$SCRATCH"
: > "$LOG"
say() { echo "$*" | tee -a "$LOG"; }
copy() {
    rm -rf "$SCRATCH/tree"; mkdir "$SCRATCH/tree"
    (cd "$SRC" && tar -cf - crates/mesh-specialize tools/xtask) | tar -xf - -C "$SCRATCH/tree"
}
git_apply() { (cd "$SCRATCH/tree" && git apply "$@") >> "$LOG" 2>&1; }

say "source $(cat "$SRC/SOURCE_REVISION")"
say "== HEAD alone"
copy
if git_apply --check -v "$OUT/splitk.patch"; then head=0; say "APPLY_PASS head"; else head=1; say "APPLY_FAIL head"; fi

say "== HEAD + stack"
copy
stack=0
for p in vattn-fixed mtpfc gdn pdl fquant; do
    patch=$OUT/$p.patch
    if git_apply --check "$patch"; then git_apply "$patch"; say "STACK_APPLIED $p"
    elif git_apply --check --exclude="$INV" "$patch"; then
        git_apply --exclude="$INV" "$patch"; say "STACK_APPLIED $p exclude=$INV"
    elif git_apply --check -R --exclude="$INV" "$patch"; then say "STACK_IN_HEAD $p (reverse-applies)"
    else stack=1; say "STACK_FAIL $p"; fi
done
if git_apply --check -v "$OUT/splitk.patch"; then splitk=0; say "APPLY_PASS stack+splitk"
elif git_apply --check -v --exclude="$INV" "$OUT/splitk.patch"; then splitk=2; say "APPLY_PASS stack+splitk exclude=$INV"
else splitk=1; say "APPLY_FAIL stack+splitk"; fi
say "APPLY_SUMMARY head=$head stack=$stack splitk_on_stack=$splitk"
[[ $head == 0 && $stack == 0 && $splitk != 1 ]]
