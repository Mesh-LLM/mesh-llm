// One SHA-256 compression per thread: the nonce block on top of the midstate
// of (tag, node ID). Each threadgroup writes its lowest 64-bit hash prefix and
// that nonce; the host picks the best and rechecks it on the CPU.

#include <metal_stdlib>
using namespace metal;

constant uint K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

// Must match the host's threads per threadgroup.
#define GROUP 256

static inline uint rotr(uint x, uint n) { return (x >> n) | (x << (32 - n)); }
static inline uint bswap(uint x) {
    return (x << 24) | ((x & 0xff00) << 8) | ((x >> 8) & 0xff00) | (x >> 24);
}

struct Params {
    uint midstate[8];
    ulong start;
};

kernel void search(
    constant Params &params [[buffer(0)]],
    device ulong2 *best [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    ulong nonce = params.start + gid;
    uint w[64];
    w[0] = bswap(uint(nonce));
    w[1] = bswap(uint(nonce >> 32));
    w[2] = 0x80000000;
    for (int i = 3; i < 15; i++) w[i] = 0;
    w[15] = 576; // 72 bytes, in bits
    for (int i = 16; i < 64; i++) {
        uint s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint a = params.midstate[0], b = params.midstate[1], c = params.midstate[2], d = params.midstate[3];
    uint e = params.midstate[4], f = params.midstate[5], g = params.midstate[6], h = params.midstate[7];
    for (int i = 0; i < 64; i++) {
        uint t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
        uint t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    ulong top = (ulong(params.midstate[0] + a) << 32) | ulong(params.midstate[1] + b);

    threadgroup ulong tops[GROUP];
    threadgroup ulong nonces[GROUP];
    tops[lid] = top;
    nonces[lid] = nonce;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = GROUP / 2; stride > 0; stride /= 2) {
        if (lid < stride && tops[lid + stride] < tops[lid]) {
            tops[lid] = tops[lid + stride];
            nonces[lid] = nonces[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) {
        best[group] = ulong2(tops[0], nonces[0]);
    }
}
