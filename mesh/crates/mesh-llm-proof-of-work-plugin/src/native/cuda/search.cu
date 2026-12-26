// The search of ../metal/search.metal for CUDA: SHA-256 of the nonce block on
// top of the midstate of (tag, node ID). Each thread hashes PER_THREAD
// consecutive nonces, and each block writes its lowest 64-bit hash prefix and
// that nonce; the host picks the best and rechecks it on the CPU.
//
// The plugin ships search.ptx, which the CUDA driver compiles for the GPU it
// runs on, so neither building nor running needs the CUDA toolkit. This
// source uses clang's CUDA attributes and NVPTX builtins instead of the
// toolkit's headers. Regenerate the PTX from this directory with:
//
//   clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_52 -nocudainc \
//     -nocudalib -O3 -S search.cu -o search.ptx
//
// sm_52 is the oldest target the driver accepts for current GPUs, and PTX
// for it runs on every later architecture.

typedef unsigned int u32;
typedef unsigned long long u64;

// Must match the host's threads per block and nonces per thread.
#define GROUP 256
#define PER_THREAD 32

__attribute__((constant)) static const u32 K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

struct Params {
    u32 midstate[8];
    u64 start;
};

__attribute__((device)) static inline u32 rotr(u32 x, u32 n) {
    return __builtin_rotateright32(x, n);
}

// The first 64 bits of the hash of `nonce`.
__attribute__((device)) static u64 hash_top(const u32 *midstate, u64 nonce) {
    u32 w[64];
    w[0] = __builtin_bswap32((u32)nonce);
    w[1] = __builtin_bswap32((u32)(nonce >> 32));
    w[2] = 0x80000000;
#pragma unroll
    for (int i = 3; i < 15; i++) w[i] = 0;
    w[15] = 576; // 72 bytes, in bits
#pragma unroll
    for (int i = 16; i < 64; i++) {
        u32 s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        u32 s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    u32 a = midstate[0], b = midstate[1], c = midstate[2], d = midstate[3];
    u32 e = midstate[4], f = midstate[5], g = midstate[6], h = midstate[7];
#pragma unroll
    for (int i = 0; i < 64; i++) {
        u32 t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
        u32 t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    return ((u64)(midstate[0] + a) << 32) | (u64)(midstate[1] + b);
}

// The lowest prefix among `count` nonces from `first`, and its nonce; the
// lower nonce wins a tie, as on the CPU.
__attribute__((device)) static void thread_best(const u32 *midstate, u64 first, int count,
                                                u64 *top, u64 *nonce) {
    u64 best_top = ~0ull, best_nonce = first;
    for (int i = 0; i < count; i++) {
        u64 candidate = hash_top(midstate, first + i);
        if (candidate < best_top) {
            best_top = candidate;
            best_nonce = first + i;
        }
    }
    *top = best_top;
    *nonce = best_nonce;
}

extern "C" __attribute__((global)) void search(struct Params params, u64 *best) {
    u32 lid = __nvvm_read_ptx_sreg_tid_x();
    u32 group = __nvvm_read_ptx_sreg_ctaid_x();
    __attribute__((shared)) static u64 tops[GROUP];
    __attribute__((shared)) static u64 nonces[GROUP];
    u64 first = params.start + ((u64)group * GROUP + lid) * PER_THREAD;
    thread_best(params.midstate, first, PER_THREAD, &tops[lid], &nonces[lid]);
    __syncthreads();
    for (u32 stride = GROUP / 2; stride > 0; stride /= 2) {
        if (lid < stride && tops[lid + stride] < tops[lid]) {
            tops[lid] = tops[lid + stride];
            nonces[lid] = nonces[lid + stride];
        }
        __syncthreads();
    }
    if (lid == 0) {
        best[2 * group] = tops[0];
        best[2 * group + 1] = nonces[0];
    }
}
