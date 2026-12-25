#!/usr/bin/env bash
# install.sh runs the unpacked mesh-llm binary before replacing an existing
# install, and explains Linux glibc/musl incompatibilities instead of claiming
# success on an unrunnable binary.
set -euo pipefail

install="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/install.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

failures=0
docs_url="https://meshllm.cloud/docs/getting-started/installing-linux/#native-packages-and-containers"

fail() {
    echo "FAIL: $*" >&2
    failures=$((failures + 1))
}

make_composed_bundle() {
    local dir="$1"
    local body="$2"
    rm -rf "$dir"
    mkdir -p "$dir/native-runtimes/linux-x86_64-cpu"
    printf '{"schema":2}\n' > "$dir/product-manifest.json"
    printf '#!/usr/bin/env sh\n%s\n' "$body" > "$dir/mesh-llm"
    chmod +x "$dir/mesh-llm"
}

make_legacy_bundle() {
    local dir="$1"
    local body="$2"
    rm -rf "$dir"
    mkdir -p "$dir"
    printf '#!/usr/bin/env sh\n%s\n' "$body" > "$dir/mesh-llm"
    chmod +x "$dir/mesh-llm"
}

run_install_bundle() {
    local install_dir="$1"
    local bundle_dir="$2"
    local host_libc="$3"
    local uname_s="${4:-Linux}"
    local locale="${5:-C}"
    # The child shell, not this one, expands its positional arguments.
    # shellcheck disable=SC2016
    env -i PATH="$PATH" HOME="$work/home" LC_ALL="$locale" \
        MESH_LLM_INSTALL_DIR="$install_dir" \
        MESH_LLM_TEST_UNAME_S="$uname_s" \
        MESH_LLM_TEST_HOST_LIBC="$host_libc" \
        bash --norc -c 'source "$1" && install_bundle "$2"' \
        validate-test "$install" "$bundle_dir" 2>&1
}

mkdir -p "$work/home"

# 1. Composed bundle failing with missing GLIBC_2.38, GLIBC_2.39, GLIBC_2.38
#    (the real Ubuntu 22.04 order, proving max-selection over first and last)
#    aborts before replacing an existing install and reports the highest version.
bin_glibc="$work/bin-glibc"
mkdir -p "$bin_glibc"
printf '#!/usr/bin/env sh\necho "mesh-llm 0.80.0"\n' > "$bin_glibc/mesh-llm"
chmod +x "$bin_glibc/mesh-llm"

make_composed_bundle "$work/bundle-glibc" \
    'printf "%s\n" "mesh-llm: /lib/x86_64-linux-gnu/libc.so.6: version \`GLIBC_2.38'\'' not found (required by mesh-llm)" >&2
printf "%s\n" "mesh-llm: /lib/x86_64-linux-gnu/libc.so.6: version \`GLIBC_2.39'\'' not found (required by mesh-llm)" >&2
printf "%s\n" "mesh-llm: /lib/x86_64-linux-gnu/libm.so.6: version \`GLIBC_2.38'\'' not found (required by mesh-llm)" >&2
exit 127'

out=""
if out="$(run_install_bundle "$bin_glibc" "$work/bundle-glibc" "2.35" "Linux" "de_DE.UTF-8")"; then
    fail "glibc-incompatible composed bundle was installed"
else
    [[ "$out" == *"requires glibc 2.39 or newer, but this system has glibc 2.35"* ]] || fail "missing glibc version diagnostic, got: $out"
    [[ "$out" == *"$docs_url"* ]] || fail "missing Linux install docs hint, got: $out"
fi
[[ "$("$bin_glibc/mesh-llm" --version)" == "mesh-llm 0.80.0" ]] || fail "existing working binary was modified after failed glibc check"

# 2. Newer host glibc (2.44), unknown host libc (""), or Darwin (even with an
#    older version string) with a GLIBC_ error must keep raw stderr without
#    blaming host glibc; missing-loader on Linux with unknown libc still prints
#    the Linux docs link.
out=""
if out="$(run_install_bundle "$work/bin-glibc-newer" "$work/bundle-glibc" "2.44")"; then
    fail "glibc-failing bundle on newer host was installed"
else
    [[ "$out" != *"but this system has glibc 2.44"* ]] || fail "self-contradicting glibc message on newer host, got: $out"
    [[ "$out" == *"GLIBC_2.39"* && "$out" == *"$docs_url"* ]] || fail "missing raw GLIBC error or docs hint on newer host, got: $out"
fi

out=""
if out="$(run_install_bundle "$work/bin-glibc-unknown" "$work/bundle-glibc" "")"; then
    fail "glibc-failing bundle with unknown host libc was installed"
else
    [[ "$out" != *"requires glibc"* ]] || fail "blamed host glibc when unknown, got: $out"
    [[ "$out" == *"GLIBC_2.39"* && "$out" == *"$docs_url"* ]] || fail "missing raw GLIBC error or docs hint when host libc unknown, got: $out"
fi

out=""
if out="$(run_install_bundle "$work/bin-glibc-darwin" "$work/bundle-glibc" "2.35" "Darwin")"; then
    fail "glibc-failing bundle on Darwin was installed"
else
    [[ "$out" != *"requires glibc"* && "$out" == *"GLIBC_2.39"* && "$out" != *"$docs_url"* ]] || fail "Darwin GLIBC error triggered Linux path or dropped stderr, got: $out"
fi

make_composed_bundle "$work/bundle-no-loader" \
    'echo "bash: mesh-llm: No such file or directory" >&2; exit 127'

out=""
if out="$(run_install_bundle "$work/bin-no-loader" "$work/bundle-no-loader" "")"; then
    fail "missing-loader bundle was installed"
else
    [[ "$out" == *"No such file or directory"* && "$out" == *"$docs_url"* ]] || fail "missing-loader on Linux lost error or docs hint, got: $out"
fi

# 3. Musl host failing with either missing loader or gcompat relocation error
#    gets the musl diagnostic and leaves no binary behind.
bin_musl="$work/bin-musl"
make_composed_bundle "$work/bundle-musl" \
    'echo "sh: mesh-llm: not found" >&2; exit 127'

out=""
if out="$(run_install_bundle "$bin_musl" "$work/bundle-musl" "musl")"; then
    fail "musl-incompatible bundle was installed"
else
    [[ "$out" == *"musl-based Linux"* && "$out" == *"$docs_url"* ]] || fail "missing musl diagnostic, got: $out"
fi
[[ ! -e "$bin_musl/mesh-llm" ]] || fail "broken binary was left in install dir on musl failure"

make_composed_bundle "$work/bundle-gcompat" \
    'echo "Error relocating /tmp/mesh-llm: __isoc23_sscanf: symbol not found" >&2; exit 127'

out=""
if out="$(run_install_bundle "$work/bin-musl-gcompat" "$work/bundle-gcompat" "musl")"; then
    fail "musl+gcompat bundle was installed"
else
    [[ "$out" == *"musl-based Linux"* && "$out" == *"$docs_url"* ]] || fail "musl+gcompat did not produce musl diagnostic, got: $out"
fi

# 4. Unrelated execution failure surfaces raw error without blaming glibc or
#    steering away to containers.
make_composed_bundle "$work/bundle-other" \
    'echo "cannot execute binary file: Exec format error" >&2; exit 126'

out=""
if out="$(run_install_bundle "$work/bin-other" "$work/bundle-other" "2.39")"; then
    fail "unrunnable composed bundle was installed"
else
    [[ "$out" == *"Exec format error"* ]] || fail "raw execution error was lost, got: $out"
    [[ "$out" != *"requires glibc"* && "$out" != *"$docs_url"* ]] || fail "unrelated failure printed glibc or container hint, got: $out"
fi

# 5. Silent crash / signal exit reports the exit status instead of an empty tail.
make_composed_bundle "$work/bundle-silent" 'exit 3'

out=""
if out="$(run_install_bundle "$work/bin-silent" "$work/bundle-silent" "2.39")"; then
    fail "silently exiting bundle was installed"
else
    [[ "$out" == *"(exit status 3)"* ]] || fail "missing exit status on silent failure, got: $out"
    [[ "$out" != *"$docs_url"* ]] || fail "silent crash printed container hint, got: $out"
fi

# 6. Non-Linux execution failure surfaces raw error without a Linux hint.
make_composed_bundle "$work/bundle-darwin" \
    'echo "Bad CPU type in executable" >&2; exit 126'

out=""
if out="$(run_install_bundle "$work/bin-darwin" "$work/bundle-darwin" "" "Darwin")"; then
    fail "unrunnable macOS bundle was installed"
else
    [[ "$out" == *"Bad CPU type"* ]] || fail "macOS raw error was lost, got: $out"
    [[ "$out" != *"$docs_url"* ]] || fail "macOS failure printed Linux hint, got: $out"
fi

# 7. Working composed bundle passes validation and replaces the existing binary.
bin_ok="$work/bin-ok"
mkdir -p "$bin_ok"
printf '#!/usr/bin/env sh\necho "mesh-llm 0.80.0"\n' > "$bin_ok/mesh-llm"
chmod +x "$bin_ok/mesh-llm"

make_composed_bundle "$work/bundle-ok" 'echo "mesh-llm 0.81.0"'

if ! out="$(run_install_bundle "$bin_ok" "$work/bundle-ok" "2.39")"; then
    fail "working composed bundle was rejected: $out"
elif [[ "$("$bin_ok/mesh-llm" --version)" != "mesh-llm 0.81.0" ]]; then
    fail "working composed bundle did not replace binary"
fi

# 8. Two-component glibc version comparisons work without arithmetic errors.
# The child shell, not this one, expands its positional argument.
# shellcheck disable=SC2016
if ! env -i PATH="$PATH" HOME="$work/home" bash --norc -c '
    source "$1"
    if version_at_least "2.35" "2.39"; then exit 1; fi
    version_at_least "2.39" "2.39"
    version_at_least "2.40" "2.39"
    version_at_least "2.10" "2.9"
' ver-test "$install"; then
    fail "version_at_least failed on two-component glibc versions"
fi

# 9. Probe exports LC_ALL=C and MESH_LLM_INTERNAL_HELPER=1 inside the command
#    substitution so both bash's own exec errors and child linker errors are
#    normalized and analytics stays off during pre-install validation.
# The fake binary script, not this shell, expands LC_ALL and
# MESH_LLM_INTERNAL_HELPER when executed.
# shellcheck disable=SC2016
make_composed_bundle "$work/bundle-locale" \
    'printf "LC_ALL=%s\nHELPER=%s\n" "${LC_ALL:-unset}" "${MESH_LLM_INTERNAL_HELPER:-unset}" >&2; exit 1'

out=""
if out="$(run_install_bundle "$work/bin-locale" "$work/bundle-locale" "2.39" "Linux" "de_DE.UTF-8")"; then
    fail "locale probe bundle should have failed"
else
    grep -qE 'LC_ALL=C$' <<< "$out" || fail "binary probe did not force LC_ALL=C, got: $out"
    grep -qE 'HELPER=1$' <<< "$out" || fail "binary probe did not set MESH_LLM_INTERNAL_HELPER=1, got: $out"
fi

# 10. host_libc_info parses real getconf and multi-line ldd outputs when unmocked.
run_host_libc_probe() {
    local fake_bin="$1"
    # The child shell, not this one, expands its positional argument.
    # shellcheck disable=SC2016
    env -i PATH="$fake_bin:$PATH" HOME="$work/home" MESH_LLM_TEST_UNAME_S="Linux" \
        bash --norc -c 'source "$1" && host_libc_info' libc-test "$install"
}

fake_getconf="$work/fake-getconf"
mkdir -p "$fake_getconf"
printf '#!/usr/bin/env sh\necho "glibc 2.35"\n' > "$fake_getconf/getconf"
chmod +x "$fake_getconf/getconf"
[[ "$(run_host_libc_probe "$fake_getconf")" == "2.35" ]] || fail "host_libc_info did not parse getconf output"

fake_ldd_glibc="$work/fake-ldd-glibc"
mkdir -p "$fake_ldd_glibc"
printf '#!/usr/bin/env sh\nexit 1\n' > "$fake_ldd_glibc/getconf"
cat > "$fake_ldd_glibc/ldd" <<'EOF'
#!/usr/bin/env sh
echo "ldd (Debian GLIBC 2.36-9+deb12u7) 2.36"
echo "Copyright (C) 2022 Free Software Foundation, Inc."
EOF
chmod +x "$fake_ldd_glibc/getconf" "$fake_ldd_glibc/ldd"
[[ "$(run_host_libc_probe "$fake_ldd_glibc")" == "2.36" ]] || fail "host_libc_info did not parse multi-line glibc ldd output"

fake_ldd_musl="$work/fake-ldd-musl"
mkdir -p "$fake_ldd_musl"
printf '#!/usr/bin/env sh\nexit 1\n' > "$fake_ldd_musl/getconf"
cat > "$fake_ldd_musl/ldd" <<'EOF'
#!/usr/bin/env sh
echo "musl libc (x86_64)" >&2
echo "Version 1.2.5" >&2
exit 1
EOF
chmod +x "$fake_ldd_musl/getconf" "$fake_ldd_musl/ldd"
[[ "$(run_host_libc_probe "$fake_ldd_musl")" == "musl" ]] || fail "host_libc_info did not parse multi-line musl ldd output"

# 11. Legacy pre-0.75.0 bundle still installs via the shared probe, while 0.75.0
#     without product-manifest.json is still rejected.
bin_leg74="$work/bin-leg74"
make_legacy_bundle "$work/bundle-leg74" 'echo "mesh-llm 0.74.0"'
if ! out="$(run_install_bundle "$bin_leg74" "$work/bundle-leg74" "2.39")"; then
    fail "legacy 0.74.0 bundle was rejected: $out"
elif [[ "$("$bin_leg74/mesh-llm" --version)" != "mesh-llm 0.74.0" ]]; then
    fail "legacy 0.74.0 bundle did not install"
fi

make_legacy_bundle "$work/bundle-leg75" 'echo "mesh-llm 0.75.0"'
if out="$(run_install_bundle "$work/bin-leg75" "$work/bundle-leg75" "2.39")"; then
    fail "legacy 0.75.0 bundle without manifest was installed"
elif [[ "$out" != *"requires product-manifest.json"* ]]; then
    fail "unexpected error for legacy 0.75.0 bundle, got: $out"
fi

# 12. Large (1 MiB) GLIBC_ and musl error outputs do not trip SIGPIPE under pipefail.
# The child shell, not this one, expands its positional argument.
# shellcheck disable=SC2016
out="$(env -i PATH="$PATH" HOME="$work/home" MESH_LLM_TEST_UNAME_S="Linux" \
    MESH_LLM_TEST_HOST_LIBC="2.35" bash --norc -c '
    source "$1"
    big="mesh-llm: version \`GLIBC_2.39'\'' not found"$'\''\n'\''
    pad="$(printf "%01048576d" 0)"
    report_binary_run_failure "${big}${pad}" 127
' sigpipe-test "$install" 2>&1 || true)"
[[ "$out" == *"requires glibc 2.39 or newer, but this system has glibc 2.35"* ]] || fail "large GLIBC error failed under pipefail, got: ${out:0:200}"

# The child shell, not this one, expands its positional argument.
# shellcheck disable=SC2016
out="$(env -i PATH="$PATH" HOME="$work/home" MESH_LLM_TEST_UNAME_S="Linux" \
    MESH_LLM_TEST_HOST_LIBC="musl" bash --norc -c '
    source "$1"
    big="sh: mesh-llm: not found"$'\''\n'\''
    pad="$(printf "%01048576d" 0)"
    report_binary_run_failure "${big}${pad}" 127
' sigpipe-musl-test "$install" 2>&1 || true)"
[[ "$out" == *"musl-based Linux"* ]] || fail "large musl error failed under pipefail, got: ${out:0:200}"

((failures == 0)) || exit 1
echo "install-validate-test: ok"
