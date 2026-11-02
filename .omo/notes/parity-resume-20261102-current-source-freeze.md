# Actual current source snapshot, not old product provenance

Parent executed the reviewed source-only freeze against local Git HEAD
`c860ec41205312d0254a2fcd90e2e774071018c2`, including actual dirty owned Rust.
The freeze completed0 and verified3508 listed regular files and exact archive
membership, bytes and modes. No source generation, Cargo or GPU work ran.
The first invocation rejected macOS `/tmp` as a symlink alias before creating
output; the successful invocation used its physical `/private/tmp` path.

The46MiB snapshot is retained locally under
`/private/tmp/ulw-ninfer-resume-20261102.lvBlne/current-product-source-v1` and
transferred unchanged to `R/current-product-source-v1` on Carrack.

```text
source.tar 3ee690a53ccc41b50402e73a4910daafbcbe68f3ed41d7a7eb8445dc2214db18
source tree 327f293a51c2d71c5d339437b360cb6d8fa668d0593d6664d93cd4d368e51ac8
file listing 8b40ceb7e8420bcff6d0597368f48b76a78154c0e814fa2580c7eec185c68417
FREEZE-checksums.json 56c3d556780872541c546d6729dd1dbacc1b66d065566ef38c169322443961af
```

The identity explicitly records dirty_selected_bytes=true and no historical
v7/v8 build claim. A future product must bind this snapshot and its own actual
build receipt. The old inference products remain untouched and separately
identified. Supplied PTX still needs its original source/build linkage; a new
host build does not create that proof.

The first Linux build attempt rejected a missing `rustup` executable before
creating its new build root. Parent checked actual Carrack tools: the successful
existing build uses `/usr/bin/cargo` and `/usr/bin/rustc`, Arch Linux1.99.1,
with `/usr/bin/sccache`. Requiring rustup was an unsupported capture assumption.
The wrapper is being corrected to capture the actual distro compiler and
sysroot instead. No build pass is claimed yet; the source snapshot is unchanged.

The distro-toolchain correction passed static checks and the next actual build
passed Cargo metadata, then failed101 because sccache's owned Unix socket path
exceeded SUN_LEN. This failed root and its original logs/statuses are retained
at `R/current-product-build-v11`. Disabling cache storage alone did not prevent
the wrapper invocation. Parent therefore sets the explicit empty
`RUSTC_WRAPPER` build override while retaining the supported Just recipe and
sccache prerequisite. This avoids the optional cache process, not a compiler
check or error suppression. The recorded build environment captures it.

A fresh attempt is active at `R/current-product-build-v12` under persistent
monitor `mon_9GWB69JMWMETHSMC` / `bash_86`, using the same verified source
snapshot and PTX input. The corrected wrapper SHA256 is
`4050fca3a6ec2ef2f227a4946adaf83903f5263e044d05b36a42a3d7dcbaa539`.
No successful product build is claimed until actual build and postchecks exit0.

Attempt v12 compiled successfully: Cargo metadata0 and host build0. Its source
postcheck correctly failed because the repository linker generated four
`.deps/linker-probes` log/status files inside the extracted source. No original
source file was removed. Parent inspected the actual linker script and found
its supported `MESH_LLM_LINKER_PROBE_CACHE_DIR` override. The next attempt puts
that cache under the owned build cache directory instead of excluding new
files from verification. The v12 failed postcheck and original build0 receipt
remain retained; its executable is not admitted as the new verified product.

Attempt `R/current-product-build-v13` is active under
`mon_4J6V5WK4FKDVBCD0` / `bash_89`, with the same frozen source and PTX. Wrapper
SHA256 is `2be3bea236076b8e1c469b6140df563cc56f72f19e66db4dbfd15770b4c1c7e6`.
The source membership and byte/mode checks remain unchanged.

Attempt v13 completed successfully. Parent read original Cargo metadata, build,
postcheck and wrapper exits, all0, and rechecked every product receipt checksum.
The extracted source membership, bytes and modes match the actual frozen
listing. The new identity retains dirty_selected_bytes=true and the exact base,
archive/tree/listing digests above, without a historical v7/v8 claim.

```text
new host 09fcb5baadf7fe2783ba8036ca5dc8e1224982622c981978db74a27acbbbd83e
reused PTX 11ec23f17c0ba71b1aa34a0f3e9894d02cbddec639d29bf662f18afa5d0f0d8a
product receipt a144885569af37c5f59df0b12ce33272b7da693f1041d83d5200f6a6819961bb
```

The new product is under `R/current-product-build-v13/product`. Original build
receipts, identity and source-recheck record are copied locally under
`/tmp/ulw-ninfer-resume-20261102.lvBlne/current-product-build-v13-evidence`.
The new host is not yet GPU-qualified. A CPU replay smoke against untouched
v7 native evidence is active under `mon_799P445BGEYY5Y43` / `bash_92`.
Supplied PTX source/build provenance, target/registry cache reuse and external
toolchain/system limits remain explicit; host build success does not close them.

The new host CPU replay smoke completed0. Parent read the returned production
comparator verdict: all_passed=true,error=null, original case0003 input digest
`54f974c1a2f89881ed101cfae124b48c6a2fbac196f1798d7d36a5e7c1fb452e`.
This validates the new host's offline evidence reader against that real saved
case, not its live GPU inference, performance or the remaining qualification.
