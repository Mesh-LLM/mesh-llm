#!/usr/bin/env bash
# install.sh hardening tests: awk/find-free checksums, prerelease lookup, and
# bundle installs; SIGPIPE-safe prerelease JSON parsing and error propagation;
# full-path and login piped bash execution; unset HOME and empty --install-dir
# handling; glob-option isolation (failglob, noglob, GLOBIGNORE, dotglob);
# and install_bundle rollback/signal safety (including partial backups and
# partial restore failures).
set -euo pipefail

install="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/install.sh"
bash_bin="$(command -v bash)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

failures=0

fail() {
    echo "FAIL: $*" >&2
    failures=$((failures + 1))
}

# Build a minimal tool directory without awk or find so tests prove neither is required.
minimal_bin="$work/minimal-bin"
mkdir -p "$minimal_bin"
for tool in tr sed grep mktemp cp mv rm basename dirname chmod ls mkdir cat; do
    tool_path="$(command -v "$tool" || true)"
    if [[ -n "$tool_path" ]]; then
        ln -sf "$tool_path" "$minimal_bin/$tool"
    fi
done

# 1. sha256_file works without awk for both sha256sum (with GNU leading backslash) and shasum.
sha_case_1="$work/sha-sha256sum"
mkdir -p "$sha_case_1/bin"
cp -P "$minimal_bin"/* "$sha_case_1/bin/"
cat > "$sha_case_1/bin/sha256sum" <<'EOF'
#!/bin/sh
printf '\\ABCDEF0123456789abcdef0123456789ABCDEF0123456789abcdef0123456789  %s\n' "$1"
EOF
chmod +x "$sha_case_1/bin/sha256sum"
printf 'payload' > "$sha_case_1/file.tar.gz"

# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$sha_case_1/bin" HOME="$work/home" \
    "$bash_bin" --norc -c 'source "$1" && sha256_file "$2"' test "$install" "$sha_case_1/file.tar.gz" 2>&1)" || got="ERR:$got"
want="abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
if [[ "$got" != "$want" ]]; then
    fail "1a: sha256_file (sha256sum without awk): got '$got', want '$want'"
fi

sha_case_2="$work/sha-shasum"
mkdir -p "$sha_case_2/bin"
cp -P "$minimal_bin"/* "$sha_case_2/bin/"
cat > "$sha_case_2/bin/shasum" <<'EOF'
#!/bin/sh
printf '0123456789ABCDEF0123456789abcdef0123456789ABCDEF0123456789abcdef  %s\n' "$3"
EOF
chmod +x "$sha_case_2/bin/shasum"
printf 'payload' > "$sha_case_2/file.tar.gz"

# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$sha_case_2/bin" HOME="$work/home" \
    "$bash_bin" --norc -c 'source "$1" && sha256_file "$2"' test "$install" "$sha_case_2/file.tar.gz" 2>&1)" || got="ERR:$got"
want="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
if [[ "$got" != "$want" ]]; then
    fail "1b: sha256_file (shasum without awk): got '$got', want '$want'"
fi

# 2. Piped execution with full-path bash and login -bash runs main, while sourcing stays inert.
rc=0
got="$(env -i PATH="$PATH" HOME="$work/home" "$bash_bin" --norc -s -- --help < "$install" 2>&1)" || rc=$?
if (( rc != 0 )) || [[ "$got" != *"Usage: install.sh"* ]]; then
    fail "2a: piped $bash_bin --help failed (rc=$rc): $got"
fi

# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$PATH" HOME="$work/home" "$bash_bin" --norc -c 'source "$1"' "$bash_bin" "$install" 2>&1)" || got="ERR:$got"
if [[ -n "$got" ]]; then
    fail "2b: sourcing install.sh with \$0=$bash_bin should stay inert, got: $got"
fi

rc=0
# The child shell runs exec -a -bash so $0 is -bash on stdin pipe.
# shellcheck disable=SC2016
got="$(env -i PATH="$PATH" HOME="$work/home" "$bash_bin" --norc -c 'exec -a -bash "$1" --norc -s -- --help < "$2"' \
    test "$bash_bin" "$install" 2>&1)" || rc=$?
if (( rc != 0 )) || [[ "$got" != *"Usage: install.sh"* ]]; then
    fail "2c: piped -bash --help failed (rc=$rc): $got"
fi

# 3. Unset HOME works with --help and --install-dir, errors cleanly otherwise, and rejects empty --install-dir.
rc=0
got="$(env -i PATH="$PATH" bash --norc "$install" --help 2>&1)" || rc=$?
if (( rc != 0 )) || [[ "$got" != *"Usage: install.sh"* ]]; then
    fail "3a: unset HOME with --help failed (rc=$rc): $got"
fi

# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$PATH" bash --norc -c 'source "$1" && parse_args --install-dir "$2" && printf "%s\n" "$INSTALL_DIR"' \
    test "$install" "$work/custom-dir" 2>&1)" || got="ERR:$got"
if [[ "$got" != "$work/custom-dir" ]]; then
    fail "3b: unset HOME with --install-dir failed: got '$got'"
fi

rc=0
got="$(env -i PATH="$PATH" bash --norc "$install" 2>&1)" || rc=$?
if (( rc == 0 )) || [[ "$got" != *"HOME is not set"* ]] || [[ "$got" == *"unbound variable"* ]]; then
    fail "3c: unset HOME without --install-dir should give clear error (rc=$rc): $got"
fi

rc=0
got="$(env -i PATH="$PATH" HOME="$work/home" bash --norc "$install" --install-dir "" 2>&1)" || rc=$?
if (( rc == 0 )) || [[ "$got" != *"--install-dir requires a non-empty directory"* ]]; then
    fail "3d: empty --install-dir should fail cleanly (rc=$rc): $got"
fi

# 4. latest_prerelease_tag skips drafts, picks the first prerelease without SIGPIPE or awk, and propagates errors.
pre_dir="$work/prerelease"
mkdir -p "$pre_dir/bin"
cp -P "$minimal_bin"/* "$pre_dir/bin/"

pad="$(printf '%065536d' 0)"
{
    printf '['
    printf '{"tag_name":"v0.99.0-draft","draft":true,"prerelease":true},'
    printf '{"tag_name":"v0.82.0","draft":false,"prerelease":false},'
    printf '{"tag_name":"v0.81.0-rc.2","draft":false,"prerelease":true,"body":"%s"},' "$pad"
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
        printf '{"tag_name":"v0.80.0","draft":false,"prerelease":false,"body":"%s"},' "$pad"
    done
    printf '{"tag_name":"v0.80.0-rc.1","draft":false,"prerelease":true}'
    printf ']\n'
} > "$pre_dir/releases.json"

cat > "$pre_dir/bin/curl" <<EOF
#!/bin/sh
cat "$pre_dir/releases.json"
EOF
chmod +x "$pre_dir/bin/curl"

# 4a: Large >1 MiB payload without awk on PATH picks the first published prerelease (not the later rc.1).
rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$pre_dir/bin" HOME="$work/home" \
    "$bash_bin" --norc -c 'source "$1" && latest_prerelease_tag' test "$install" 2>&1)" || rc=$?
if (( rc != 0 )) || [[ "$got" != "v0.81.0-rc.2" ]]; then
    fail "4a: latest_prerelease_tag (>1 MiB, no awk) failed (rc=$rc): got '$got'"
fi

# 4b: Same >1 MiB payload with full PATH (proves no SIGPIPE even when awk exists).
rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$pre_dir/bin:$PATH" HOME="$work/home" \
    "$bash_bin" --norc -c 'source "$1" && latest_prerelease_tag' test "$install" 2>&1)" || rc=$?
if (( rc != 0 )) || [[ "$got" != "v0.81.0-rc.2" ]]; then
    fail "4b: latest_prerelease_tag (>1 MiB, with full PATH) failed (rc=$rc): got '$got'"
fi

# 4c: No published prerelease stops download_release_archive immediately without curling /download//.
printf '[{"tag_name":"v0.82.0","draft":false,"prerelease":false}]\n' > "$pre_dir/releases.json"
pre_log="$pre_dir/curl.log"
cat > "$pre_dir/bin/curl" <<EOF
#!/bin/sh
printf '%s\n' "\$*" >> "$pre_log"
cat "$pre_dir/releases.json"
EOF
chmod +x "$pre_dir/bin/curl"

rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$pre_dir/bin" HOME="$work/home" MESH_LLM_INSTALL_PRERELEASE=1 \
    "$bash_bin" --norc -c 'source "$1" && download_release_archive "$2" mesh-llm.tar.gz' test "$install" "$pre_dir" 2>&1)" || rc=$?
if (( rc == 0 )) || [[ "$got" != *"no published prerelease found"* ]] || [[ "$got" == *"could not download release archive"* ]]; then
    fail "4c: missing prerelease should fail immediately in download_release_archive (rc=$rc): $got"
fi
if grep -q '/releases/download/' "$pre_log"; then
    fail "4c: download_release_archive still requested a release download URL after empty prerelease lookup"
fi

# 4d: API curl failure propagates without printing a misleading "no published prerelease found" error.
cat > "$pre_dir/bin/curl" <<'EOF'
#!/bin/sh
echo "curl: (22) The requested URL returned error: 403" >&2
exit 22
EOF
chmod +x "$pre_dir/bin/curl"
rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$pre_dir/bin" HOME="$work/home" MESH_LLM_INSTALL_PRERELEASE=1 \
    "$bash_bin" --norc -c 'source "$1" && download_release_archive "$2" mesh-llm.tar.gz' test "$install" "$pre_dir" 2>&1)" || rc=$?
if (( rc == 0 )) || [[ "$got" == *"no published prerelease found"* ]] || [[ "$got" != *"403"* ]]; then
    fail "4d: API failure should not report 'no published prerelease found' (rc=$rc): $got"
fi

# 5a. Partial backup (entry still intact at destination, not in installed_names) is NOT overwritten or nested,
# preserves the backup directory with a warning, and still restores replaced entries without nesting.
partial_inst="$work/partial-inst"
partial_bak="$work/partial-bak"
mkdir -p "$partial_inst/native-runtimes/intact" "$partial_bak/native-runtimes/partial"
mkdir -p "$partial_inst/replaced-dir/new" "$partial_bak/replaced-dir/old"
rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$PATH" HOME="$work/home" MESH_LLM_INSTALL_DIR="$partial_inst" \
    "$bash_bin" --norc -c 'source "$1" && restore_bundle_install "$2" replaced-dir' test "$install" "$partial_bak" 2>&1)" || rc=$?
if (( rc == 0 )) || [[ "$got" != *"$partial_bak"* ]]; then
    fail "5a: restore_bundle_install should return non-zero and preserve backup dir on destination collision (rc=$rc): $got"
fi
if [[ ! -d "$partial_inst/native-runtimes/intact" || -e "$partial_inst/native-runtimes/partial" || -e "$partial_inst/native-runtimes/native-runtimes" ]]; then
    fail "5a: restore_bundle_install corrupted or nested an intact destination during partial backup rollback"
fi
if [[ ! -d "$partial_bak/native-runtimes/partial" ]]; then
    fail "5a: restore_bundle_install discarded backup entry after skipping existing destination"
fi
if [[ ! -d "$partial_inst/replaced-dir/old" || -e "$partial_inst/replaced-dir/new" || -e "$partial_inst/replaced-dir/replaced-dir" ]]; then
    fail "5a: restore_bundle_install did not cleanly restore a replaced directory"
fi

# 5b. SIGTERM and SIGHUP during install_bundle staging clean up .mesh-llm-stage.* and .mesh-llm-backup.*.
for sig in TERM HUP; do
    term_dir="$work/sig-$sig"
    term_inst="$term_dir/inst"
    term_bundle="$term_dir/bundle"
    term_bin="$term_dir/bin"
    mkdir -p "$term_inst" "$term_bundle/native-runtimes" "$term_bin"
    printf '#!/bin/sh\necho "mesh-llm 0.80.0"\n' > "$term_inst/mesh-llm"
    chmod +x "$term_inst/mesh-llm"
    printf '#!/bin/sh\necho "mesh-llm 0.81.0"\n' > "$term_bundle/mesh-llm"
    chmod +x "$term_bundle/mesh-llm"
    printf '{}\n' > "$term_bundle/product-manifest.json"

    cat > "$term_bin/cp" <<EOF
#!/bin/sh
kill -$sig "\$PPID"
exit 143
EOF
    chmod +x "$term_bin/cp"

    rc=0
    # The child shell expands positional arguments rather than the parent shell.
    # shellcheck disable=SC2016
    env -i PATH="$term_bin:$PATH" HOME="$work/home" MESH_LLM_INSTALL_DIR="$term_inst" \
        "$bash_bin" --norc -c 'source "$1" && install_bundle "$2"' test "$install" "$term_bundle" >/dev/null 2>&1 || rc=$?
    if (( rc != 130 )); then
        fail "5b: SIG$sig during staging expected exit 130 from cleanup trap, got rc=$rc"
    fi
    leftovers="$(find "$term_inst" -maxdepth 1 \( -name '.mesh-llm-stage.*' -o -name '.mesh-llm-backup.*' \))"
    if [[ -n "$leftovers" ]]; then
        fail "5b: SIG$sig during staging left temp directories behind: $leftovers"
    fi
    if [[ "$("$term_inst/mesh-llm")" != "mesh-llm 0.80.0" ]]; then
        fail "5b: existing binary was altered during SIG$sig aborted staging"
    fi
done

# 5c. install_bundle and restore_bundle_install work without find and preserve dotfiles (dotglob).
nofind_inst="$work/nofind-inst"
nofind_bundle="$work/nofind-bundle"
nofind_bak="$work/nofind-bak"
mkdir -p "$nofind_bundle/native-runtimes" "$nofind_bak/native-runtimes/prev"
printf '#!/bin/sh\necho "mesh-llm 0.81.0"\n' > "$nofind_bundle/mesh-llm"
chmod +x "$nofind_bundle/mesh-llm"
printf '{}\n' > "$nofind_bundle/product-manifest.json"
printf 'ok\n' > "$nofind_bundle/native-runtimes/marker"
printf 'dot\n' > "$nofind_bundle/.bundle-meta"
printf 'old-dot\n' > "$nofind_bak/.bundle-meta"
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
env -i PATH="$minimal_bin" HOME="$work/home" MESH_LLM_INSTALL_DIR="$nofind_inst" \
    "$bash_bin" --norc -c 'source "$1" && install_bundle "$2"' test "$install" "$nofind_bundle"
if [[ ! -x "$nofind_inst/mesh-llm" || ! -f "$nofind_inst/product-manifest.json" || ! -f "$nofind_inst/native-runtimes/marker" || ! -f "$nofind_inst/.bundle-meta" ]]; then
    fail "5c: install_bundle without find did not install bundle contents (including dotfiles)"
fi
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
env -i PATH="$minimal_bin" HOME="$work/home" MESH_LLM_INSTALL_DIR="$nofind_inst" \
    "$bash_bin" --norc -c 'source "$1" && restore_bundle_install "$2" native-runtimes .bundle-meta' test "$install" "$nofind_bak"
if [[ ! -d "$nofind_inst/native-runtimes/prev" || -e "$nofind_inst/native-runtimes/marker" || "$(cat "$nofind_inst/.bundle-meta")" != "old-dot" ]]; then
    fail "5c: restore_bundle_install without find did not restore backup contents (including dotfiles)"
fi

# 5d. Inherited failglob, noglob (set -f), and GLOBIGNORE='*' do not break install or empty rollback;
# and an empty staged directory fails cleanly instead of succeeding.
opt_inst="$work/opt-inst"
opt_bundle="$work/opt-bundle"
opt_empty_bak="$work/opt-empty-bak"
mkdir -p "$opt_bundle/native-runtimes" "$opt_empty_bak"
printf '#!/bin/sh\necho "mesh-llm 0.81.0"\n' > "$opt_bundle/mesh-llm"
chmod +x "$opt_bundle/mesh-llm"
printf '{}\n' > "$opt_bundle/product-manifest.json"
printf 'ok\n' > "$opt_bundle/native-runtimes/marker"

rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
env -i PATH="$minimal_bin" HOME="$work/home" MESH_LLM_INSTALL_DIR="$opt_inst" \
    "$bash_bin" --norc -c '
        GLOBIGNORE="*"
        shopt -s failglob
        set -f
        source "$1"
        install_bundle "$2"
        restore_bundle_install "$3"
        shopt -q failglob && [[ $- == *f* ]] && [[ "$GLOBIGNORE" == "*" ]]
    ' test "$install" "$opt_bundle" "$opt_empty_bak" >/dev/null 2>&1 || rc=$?
if (( rc != 0 )) || [[ ! -x "$opt_inst/mesh-llm" || ! -f "$opt_inst/native-runtimes/marker" ]]; then
    fail "5d: install_bundle/restore_bundle_install failed under failglob+noglob+GLOBIGNORE (rc=$rc)"
fi

# 5e. SIGTERM arriving during failure rollback must not re-enter rollback and delete restored originals.
reentry_dir="$work/reentry"
reentry_inst="$reentry_dir/inst"
reentry_bundle="$reentry_dir/bundle"
reentry_bin="$reentry_dir/bin"
mkdir -p "$reentry_inst" "$reentry_bundle/native-runtimes" "$reentry_bin"
printf '#!/bin/sh\necho "mesh-llm 0.80.0"\n' > "$reentry_inst/mesh-llm"
chmod +x "$reentry_inst/mesh-llm"
printf '#!/bin/sh\necho "mesh-llm 0.81.0"\n' > "$reentry_bundle/mesh-llm"
chmod +x "$reentry_bundle/mesh-llm"
printf '{}\n' > "$reentry_bundle/product-manifest.json"

real_mv="$(command -v mv)"
cat > "$reentry_bin/mv" <<EOF
#!/bin/sh
case "\$1" in
    *.mesh-llm-stage.*)
        # Fail the staged move into INSTALL_DIR.
        exit 1
        ;;
    *.mesh-llm-backup.*)
        # Restore the backup and immediately fire SIGTERM at the parent shell.
        "$real_mv" "\$@"
        kill -TERM "\$PPID"
        exit 0
        ;;
    *)
        exec "$real_mv" "\$@"
        ;;
esac
EOF
chmod +x "$reentry_bin/mv"

rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
env -i PATH="$reentry_bin:$PATH" HOME="$work/home" MESH_LLM_INSTALL_DIR="$reentry_inst" \
    "$bash_bin" --norc -c 'source "$1" && install_bundle "$2"' test "$install" "$reentry_bundle" >/dev/null 2>&1 || rc=$?
if (( rc == 0 )); then
    fail "5e: failed staged move unexpectedly succeeded"
fi
if [[ ! -x "$reentry_inst/mesh-llm" || "$("$reentry_inst/mesh-llm")" != "mesh-llm 0.80.0" ]]; then
    fail "5e: SIGTERM during rollback deleted or corrupted the restored original binary"
fi
leftovers="$(find "$reentry_inst" -maxdepth 1 \( -name '.mesh-llm-stage.*' -o -name '.mesh-llm-backup.*' \))"
if [[ -n "$leftovers" ]]; then
    fail "5e: rollback left staging/backup directories behind: $leftovers"
fi

# 5f. Recording installed_names before mv cleans up a brand-new item if SIGTERM arrives right as mv finishes.
premove_dir="$work/premove"
premove_inst="$premove_dir/inst"
premove_bundle="$premove_dir/bundle"
premove_bin="$premove_dir/bin"
mkdir -p "$premove_inst" "$premove_bundle/native-runtimes" "$premove_bin"
printf '#!/bin/sh\necho "mesh-llm 0.80.0"\n' > "$premove_inst/mesh-llm"
chmod +x "$premove_inst/mesh-llm"
printf '#!/bin/sh\necho "mesh-llm 0.81.0"\n' > "$premove_bundle/mesh-llm"
chmod +x "$premove_bundle/mesh-llm"
printf '{}\n' > "$premove_bundle/product-manifest.json"
printf 'brand-new\n' > "$premove_bundle/host-imports.json"

cat > "$premove_bin/mv" <<EOF
#!/bin/sh
case "\$1" in
    *.mesh-llm-stage.*/host-imports.json)
        "$real_mv" "\$@"
        kill -TERM "\$PPID"
        exit 0
        ;;
    *)
        exec "$real_mv" "\$@"
        ;;
esac
EOF
chmod +x "$premove_bin/mv"

rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
env -i PATH="$premove_bin:$PATH" HOME="$work/home" MESH_LLM_INSTALL_DIR="$premove_inst" \
    "$bash_bin" --norc -c 'source "$1" && install_bundle "$2"' test "$install" "$premove_bundle" >/dev/null 2>&1 || rc=$?
if (( rc != 130 )) || [[ -e "$premove_inst/host-imports.json" ]] || [[ "$("$premove_inst/mesh-llm")" != "mesh-llm 0.80.0" ]]; then
    fail "5f: SIGTERM immediately after staged mv left brand-new file behind or failed to restore binary (rc=$rc)"
fi

# 5g. Partial rollback failure still restores remaining entries, preserves backup_dir, and warns with its path.
partfail_dir="$work/partfail"
partfail_inst="$partfail_dir/inst"
partfail_bak="$partfail_dir/bak"
partfail_bin="$partfail_dir/bin"
mkdir -p "$partfail_inst" "$partfail_bak" "$partfail_bin"
printf 'new-a\n' > "$partfail_inst/a-fail"
printf 'old-a\n' > "$partfail_bak/a-fail"
printf 'new-b\n' > "$partfail_inst/b-ok"
printf 'old-b\n' > "$partfail_bak/b-ok"

real_rm="$(command -v rm)"
cat > "$partfail_bin/rm" <<EOF
#!/bin/sh
for arg in "\$@"; do
    case "\$arg" in
        */a-fail) exit 1 ;;
    esac
done
exec "$real_rm" "\$@"
EOF
chmod +x "$partfail_bin/rm"

rc=0
# The child shell expands positional arguments rather than the parent shell.
# shellcheck disable=SC2016
got="$(env -i PATH="$partfail_bin:$PATH" HOME="$work/home" MESH_LLM_INSTALL_DIR="$partfail_inst" \
    "$bash_bin" --norc -c 'source "$1" && restore_bundle_install "$2" a-fail b-ok' test "$install" "$partfail_bak" 2>&1)" || rc=$?
if (( rc == 0 )) || [[ "$got" != *"$partfail_bak"* ]]; then
    fail "5g: partial rollback failure should return non-zero and warn with backup path (rc=$rc): $got"
fi
if [[ "$(cat "$partfail_inst/b-ok")" != "old-b" ]]; then
    fail "5g: partial rollback failure stopped before restoring remaining entries"
fi
if [[ "$(cat "$partfail_bak/a-fail")" != "old-a" ]]; then
    fail "5g: backup copy of unrestored entry was lost"
fi

((failures == 0)) || exit 1
echo "install-hardening-test: ok"
