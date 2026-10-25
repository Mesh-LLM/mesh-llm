# Shared PTX export verification

The offline `parity-ptx` command now uses exactly the four entry transformations
used by the CUDA loader, in their existing order. The capability-owned policy
modules keep their selectors and geometry; only their pure entry-text transforms
move into the unconditional `ptx_launch_bounds` module. No register budget or
accepted-directive behavior changes.

Parent read each moved body and its original diff, including v3's existing early
return for any `.maxnreg`. The loader still validates the global register limit
before transforming and rejects interior NUL afterward at CString conversion.
Exporter tests retain option order, hashes, create-new refusal and missing-versus-
measured ledger observations. An empty offline ledger does not claim a CUDA load,
measured resources, event timing, occupancy or kernel-performance qualification.

Parent executed seven pure transform tests and seven exporter tests. The actual
host command exported the 15,072,480-byte Rust PTX to 15,072,756 prepared bytes,
with 272 entry headers and `cuda_loaded=false`. A repeat against the existing
directory failed with `File exists`, exit 1. The same composed loader subsequently
loaded that PTX on Carrack and completed the two head-state smoke cases plus plain
and MTP4 raw timing operations. These are actual loader execution, not a claim
that an offline ptxas resource report equals the driver's JIT decisions.

The isolated staged increment must pass the same pure/export tests and Clippy
before commit. Hardware fault and long-state qualification remain separate from
this behavior-preserving extraction.
