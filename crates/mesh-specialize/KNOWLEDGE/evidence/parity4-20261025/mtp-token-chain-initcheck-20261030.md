# MTP token-chain padding: initcheck clean, 2026-10-30

compute-sanitizer initcheck reported 26 "Uninitialized access ... by cudaMemcpy source" errors on
the boundary case (prompt 2049, chunk 2048, capacity 40960, fresh, MTP depth 4, BF16), identical
with the draft FC on or off. All came from `TokenChain::read` (`Buffer::download_at`) in each
speculation round. Each 32-byte chain slot has bytes 24..32 as alignment padding that no kernel
writes; the host downloads `count * 32` bytes. `decode_proposals` reads only the record, flag and
id, so outputs were never affected (existing unit test covers junk padding).

Fix: `TokenChain::new` zeroes the buffer once (outside graph capture; `zero_at` refuses capture).

GPU proof (`/data/parity4-evidence-20261025/readchain-20261030`): fixed initcheck 0 errors with
graph auto and off (0 read_chain frames); HEAD control 26 errors, all read_chain; two HEAD/fixed
MTP4 BF16 pg19-8k pairs with identical generated IDs, rounds and acceptance.
Host gates: fmt, 1832 lib tests, clippy.
