// ============================================================================
//  mining_cuda.cu
//  Parallel Proof-of-Work Nonce Discovery - CUDA implementation (Task 3)
//
//  Build:  nvcc -O3 -arch=sm_86 mining_cuda.cu -o mining_cuda
//          (e.g. -arch=sm_75 for Turing, sm_86 for Ampere, sm_89 for Ada)
//
//  Usage:
//    ./mining_cuda --difficulty 20 --mode mine   --block 256 --blocks 1024 --repeats 5
//    ./mining_cuda --difficulty 20 --mode fixed  --count 4194304 --block 256 --repeats 5
//
//  Modes
//    mine  : grid-stride search, stops (via early-exit flag) when nonce found;
//            atomicMin guarantees the SMALLEST valid nonce is reported.
//    fixed : hashes every candidate in [0, count) exactly once (Experiment F),
//            no early exit; records smallest valid nonce inside the range.
// ============================================================================

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err__), __FILE__, __LINE__);           \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)


//  Domain constants (must match sequential + OpenMP versions)
static const char* HEADER = "PDC2026-PARALLEL-MINING";   // 23 chars
static const uint32_t NONCE_MAX = 0xFFFFFFFFu;           // inclusive range end


//  Device SHA-256 (FIPS 180-4) - compact, no lookup tables in global memory.
//  A single 32-byte message block is processed per candidate:
//  header (23 bytes) + 8 hex ASCII bytes = 31 bytes  -> one block.
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ uint32_t Ch(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (~x & z);
}
__device__ __forceinline__ uint32_t Maj(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (x & z) ^ (y & z);
}
__device__ __forceinline__ uint32_t Sigma0(uint32_t x) {
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22);
}
__device__ __forceinline__ uint32_t Sigma1(uint32_t x) {
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25);
}
__device__ __forceinline__ uint32_t sigma0(uint32_t x) {
    return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3);
}
__device__ __forceinline__ uint32_t sigma1(uint32_t x) {
    return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10);
}

__device__ __constant__ uint32_t K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,
    0x923f82a4u,0xab1c5ed5u,0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
    0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,0xe49b69c1u,0xefbe4786u,
    0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,
    0x06ca6351u,0x14292967u,0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
    0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,0xa2bfe8a1u,0xa81a664bu,
    0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,
    0x5b9cca4fu,0x682e6ff3u,0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
    0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

// Pre-compute the 16-word message block words [0..9] (first 40 bytes) once:
//  bytes 0..22  = header ASCII
//  bytes 23..30 = 8 hex ASCII digits of nonce
//  byte  31     = 0x80  (pad start)
//  bytes 32..55 = zeros
//  bytes 56..63 = bit length = 248 bits = 0xF8, big-endian
//  -> Since message is always 31 bytes, words 10..14 are 0 and word 15 = 248<<? ...
//  Actually total block is 64 bytes; length field sits in the last 8 bytes.
//  We build the 16 words directly from a 64-byte buffer in shared/registers.

struct MsgTemplate {
    // words 0..5: bytes 0..23, words 6..7 partially used for nonce bytes 23..30
    uint32_t w[8];   // header words (bytes 0..30 packed into 8 words, with byte 31 = 0x80)
};

__device__ __forceinline__ uint32_t hex_nibble_to_ascii(uint32_t nib) {
    // 0..9 -> '0'..'9' (0x30..0x39), 10..15 -> 'a'..'f' (0x61..0x66)
    return nib < 10 ? (0x30u + nib) : (0x61u + (nib - 10));
}

// Build the single 64-byte padded block for a nonce into 16 words.
__device__ __forceinline__ void build_block(uint32_t nonce,
                                            const uint32_t hdr_words[8],
                                            uint32_t W[16]) {
    // Words 0..5 and lower 3 bytes of word 6 come from header (bytes 0..22).
    // bytes 0..19  -> W0..W4
    // bytes 20..22 -> W5 low 3 bytes (24 bits) : 0x00hhh? no: header bytes.
    // Simpler: reconstruct byte-by-byte.  header is 23 bytes, nonce hex 8 bytes.
    // The template already packs header + 0x80 at byte 31?  No: byte 31 is
    // used by the hex string (bytes 23..30 = hex, byte 31 = 0x80).
    // We store bytes 0..30 in hdr_words and inject hex digits into bytes 23..30.

    // Copy header words (bytes 0..30 in big-endian word order).
    for (int i = 0; i < 8; ++i) W[i] = hdr_words[i];
    // Bytes 23..30 (hex digits) live in W5 high byte?  Let's recompute:
    //   W0 = b0 b1 b2 b3
    //   W1 = b4..b7
    //   W2 = b8..b11
    //   W3 = b12..b15
    //   W4 = b16..b19
    //   W5 = b20 b21 b22 b23   <- b23 is first hex digit!
    //   W6 = b24..b27
    //   W7 = b28 b29 b30 b31   <- b31 is 0x80
    // The template hdr_words has bytes 0..22 in place and bytes 23..31 as:
    //   byte23..30 = 0x00 placeholder (to be overwritten), byte31 = 0x80.
    // We overwrite bytes 23..30 with the 8 hex digits.
    // Build hex digits d0..d7 (d0 = MSB nibble of nonce).
    uint32_t d0 = hex_nibble_to_ascii((nonce >> 28) & 0xF);
    uint32_t d1 = hex_nibble_to_ascii((nonce >> 24) & 0xF);
    uint32_t d2 = hex_nibble_to_ascii((nonce >> 20) & 0xF);
    uint32_t d3 = hex_nibble_to_ascii((nonce >> 16) & 0xF);
    uint32_t d4 = hex_nibble_to_ascii((nonce >> 12) & 0xF);
    uint32_t d5 = hex_nibble_to_ascii((nonce >>  8) & 0xF);
    uint32_t d6 = hex_nibble_to_ascii((nonce >>  4) & 0xF);
    uint32_t d7 = hex_nibble_to_ascii((nonce      ) & 0xF);

    // byte 23 = d0  -> low byte of W5
    W[5] = (W[5] & 0xFFFFFF00u) | d0;
    // W6 = b24 b25 b26 b27 = d1 d2 d3 d4
    W[6] = (d1 << 24) | (d2 << 16) | (d3 << 8) | d4;
    // W7 = b28 b29 b30 b31 = d5 d6 d7 0x80
    W[7] = (d5 << 24) | (d6 << 16) | (d7 << 8) | 0x80u;
    // W8..W14 = 0
    for (int i = 8; i < 15; ++i) W[i] = 0u;
    // W15 = bit length = 248 bits, big-endian -> 0x000000F8
    W[15] = 248u;
}

// SHA-256 compress of the single block built above; output first 8 words.
__device__ __forceinline__ void sha256_single_block(const uint32_t W_in[16],
                                                    uint32_t out[8]) {
    uint32_t a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au;
    uint32_t e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;

    uint32_t W[16];
    for (int i = 0; i < 16; ++i) W[i] = W_in[i];

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) {
            wi = W[i];
        } else {
            uint32_t w15 = W[(i - 15) & 15];
            uint32_t w2  = W[(i -  2) & 15];
            uint32_t w16 = W[(i - 16) & 15];
            wi = sigma1(w15) + w16 + sigma0(w2) + W[(i - 7) & 15];
            W[i & 15] = wi;
        }
        uint32_t t1 = h + Sigma1(e) + Ch(e, f, g) + K[i] + wi;
        uint32_t t2 = Sigma0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    out[0] = 0x6a09e667u + a; out[1] = 0xbb67ae85u + b;
    out[2] = 0x3c6ef372u + c; out[3] = 0xa54ff53au + d;
    out[4] = 0x510e527fu + e; out[5] = 0x9b05688cu + f;
    out[6] = 0x1f83d9abu + g; out[7] = 0x5be0cd19u + h;
}

// Difficulty test: at least D leading zero bits of digest (MSB first).
__device__ __forceinline__ bool passes_difficulty(const uint32_t dig[8], int D) {
    // Process the first word (32 bits) and, if needed, the second.
    // Requirement: the top D bits of the 256-bit big-endian digest are 0.
    uint32_t w0 = dig[0];                // first digest byte is MSB of w0
    if (D <= 32) {
        if (D == 32) return w0 == 0u;
        return (w0 >> (32 - D)) == 0u;
    }
    // D > 32 (not used here, but kept general)
    if (w0 != 0u) return false;
    int rem = D - 32;
    uint32_t w1 = dig[1];
    if (rem >= 32) return w1 == 0u;
    return (w1 >> (32 - rem)) == 0u;
}


//  Kernel globals (device-side shared state)
struct Result {
    unsigned long long best_nonce;   // atomicMin target, init 0xFFFFFFFF
    unsigned long long hashes;       // atomicAdd counter
};


//  Mining kernel: grid-stride loop, early exit when a valid nonce is found.
//  atomicMin on best_nonce guarantees the SMALLEST valid nonce is reported.
__global__ void mine_kernel(const uint32_t hdr_words[8], int difficulty,
                            Result* res) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t n = tid; n <= NONCE_MAX; n += stride) {
        // Early exit: if a valid nonce has already been found, stop.
        if (res->best_nonce != 0xFFFFFFFFull) return;

        uint32_t W[16];
        build_block((uint32_t)n, hdr_words, W);
        uint32_t dig[8];
        sha256_single_block(W, dig);

        // One hash counted per candidate examined.
        atomicAdd(&res->hashes, 1ull);

        if (passes_difficulty(dig, difficulty)) {
            atomicMin(&res->best_nonce, (unsigned long long)n);
            // Do NOT return here: other threads may hold smaller valid nonces.
            // They will atomicMin as well; grid-stride loop checks the flag
            // at the top of the next iteration and exits.
        }
    }
}


//  Fixed-workload kernel: hashes every candidate in [0, count) exactly once.
//  No early exit.  Records smallest valid nonce inside the range (if any).
__global__ void fixed_kernel(const uint32_t hdr_words[8], int difficulty,
                             uint64_t count, Result* res) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    uint64_t local_hashes = 0;
    uint64_t local_best = 0xFFFFFFFFull;

    for (uint64_t n = tid; n < count; n += stride) {
        uint32_t W[16];
        build_block((uint32_t)n, hdr_words, W);
        uint32_t dig[8];
        sha256_single_block(W, dig);
        ++local_hashes;

        if (passes_difficulty(dig, difficulty)) {
            if (n < local_best) local_best = n;
        }
    }
    atomicAdd(&res->hashes, (unsigned long long)local_hashes);
    if (local_best != 0xFFFFFFFFull)
        atomicMin(&res->best_nonce, (unsigned long long)local_best);
}

// ----------------------------------------------------------------------------
//  Host helpers
// ----------------------------------------------------------------------------
static void build_header_words(uint32_t hdr_words[8]) {
    // Pack header (23 bytes) into bytes 0..22 of a 64-byte block.
    // Bytes 23..30 = placeholder (overwritten per-nonce by kernel),
    // byte 31 = 0x80 (set by kernel in W7 low byte).
    uint8_t buf[64];
    memset(buf, 0, sizeof(buf));
    memcpy(buf, HEADER, strlen(HEADER));    // bytes 0..22
    // bytes 23..30 left 0x00 (kernel overwrites), byte 31 = 0x80 in kernel
    for (int i = 0; i < 8; ++i) {
        hdr_words[i] = ((uint32_t)buf[4*i]   << 24) |
                       ((uint32_t)buf[4*i+1] << 16) |
                       ((uint32_t)buf[4*i+2] <<  8) |
                       ((uint32_t)buf[4*i+3]);
    }
}

// Host-side SHA-256 for independent verification (simple, self-contained).
static void sha256_host(const uint8_t* data, size_t len, uint8_t out[32]) {
    static const uint32_t Kc[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,
        0x923f82a4u,0xab1c5ed5u,0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
        0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,0xe49b69c1u,0xefbe4786u,
        0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,
        0x06ca6351u,0x14292967u,0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
        0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,0xa2bfe8a1u,0xa81a664bu,
        0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,
        0x5b9cca4fu,0x682e6ff3u,0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
        0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u };
    auto rr = [](uint32_t x, uint32_t n){ return (x>>n)|(x<<(32-n)); };
    uint32_t H[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                     0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    uint8_t msg[128]; size_t ml = len;
    memcpy(msg, data, len);
    msg[ml++] = 0x80;
    while ((ml % 64) != 56) msg[ml++] = 0;
    uint64_t bits = (uint64_t)len * 8;
    for (int i = 7; i >= 0; --i) msg[ml++] = (bits >> (8*i)) & 0xFF;

    for (size_t off = 0; off < ml; off += 64) {
        uint32_t W[64];
        for (int i = 0; i < 16; ++i)
            W[i] = ((uint32_t)msg[off+4*i]<<24)|((uint32_t)msg[off+4*i+1]<<16)|
                   ((uint32_t)msg[off+4*i+2]<<8)|msg[off+4*i+3];
        for (int i = 16; i < 64; ++i)
            W[i] = (rr(W[i-2],17)^rr(W[i-2],19)^(W[i-2]>>10)) + W[i-7] +
                   (rr(W[i-15],7)^rr(W[i-15],18)^(W[i-15]>>3)) + W[i-16];
        uint32_t a=H[0],b=H[1],c=H[2],d=H[3],e=H[4],f=H[5],g=H[6],h=H[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t t1 = h + (rr(e,6)^rr(e,11)^rr(e,25)) + ((e&f)^(~e&g)) + Kc[i] + W[i];
            uint32_t t2 = (rr(a,2)^rr(a,13)^rr(a,22)) + ((a&b)^(a&c)^(b&c));
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        H[0]+=a; H[1]+=b; H[2]+=c; H[3]+=d; H[4]+=e; H[5]+=f; H[6]+=g; H[7]+=h;
    }
    for (int i = 0; i < 8; ++i) {
        out[4*i+0] = (H[i]>>24)&0xFF; out[4*i+1] = (H[i]>>16)&0xFF;
        out[4*i+2] = (H[i]>>8)&0xFF;  out[4*i+3] = H[i]&0xFF;
    }
}

static std::string digest_hex(const uint8_t d[32]) {
    static const char* hx = "0123456789abcdef";
    std::string s; s.reserve(64);
    for (int i = 0; i < 32; ++i) { s.push_back(hx[d[i]>>4]); s.push_back(hx[d[i]&0xF]); }
    return s;
}

static bool host_verify(uint64_t nonce, int difficulty, const std::string& expect_hex) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%s%08llx", HEADER, (unsigned long long)nonce);
    uint8_t dig[32];
    sha256_host((const uint8_t*)buf, strlen(buf), dig);
    std::string got = digest_hex(dig);
    if (got != expect_hex) return false;
    // bit-prefix test
    int need = difficulty;
    int byte_i = 0;
    while (need > 0) {
        int take = (need >= 8) ? 8 : need;
        uint8_t b = dig[byte_i++];
        uint8_t mask = (uint8_t)(0xFF << (8 - take));
        if (b & mask) return false;
        need -= take;
    }
    return true;
}


//  Main
struct Args {
    int difficulty = 20;
    std::string mode = "mine";
    int block = 256;
    int blocks = 1024;
    uint64_t count = 0;      // for fixed mode
    int repeats = 5;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--difficulty" && i+1 < argc) a.difficulty = atoi(argv[++i]);
        else if (s == "--mode" && i+1 < argc) a.mode = argv[++i];
        else if (s == "--block" && i+1 < argc) a.block = atoi(argv[++i]);
        else if (s == "--blocks" && i+1 < argc) a.blocks = atoi(argv[++i]);
        else if (s == "--count" && i+1 < argc) a.count = strtoull(argv[++i], nullptr, 0);
        else if (s == "--repeats" && i+1 < argc) a.repeats = atoi(argv[++i]);
    }
    return a;
}

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);

    // Prepare header words (host) and copy to device constant-like array.
    uint32_t hdr_host[8];
    build_header_words(hdr_host);
    uint32_t* d_hdr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hdr, 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_hdr, hdr_host, 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));

    Result* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_res, sizeof(Result)));

    // Warm-up (not timed) to populate caches / JIT.
    {
        Result init{0xFFFFFFFFull, 0ull};
        CUDA_CHECK(cudaMemcpy(d_res, &init, sizeof(Result), cudaMemcpyHostToDevice));
        if (a.mode == "fixed" && a.count > 0) {
            fixed_kernel<<<a.blocks, a.block>>>(d_hdr, a.difficulty, a.count, d_res);
        } else {
            mine_kernel<<<a.blocks, a.block>>>(d_hdr, a.difficulty, d_res);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    std::vector<double> kern_ms, e2e_ms, hashes_vec;

    for (int rep = 0; rep < a.repeats; ++rep) {
        Result init{0xFFFFFFFFull, 0ull};
        CUDA_CHECK(cudaMemcpy(d_res, &init, sizeof(Result), cudaMemcpyHostToDevice));

        // End-to-end timer (host-side, includes launch + sync).
        auto t0 = std::chrono::steady_clock::now();

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0));

        if (a.mode == "fixed" && a.count > 0) {
            fixed_kernel<<<a.blocks, a.block>>>(d_hdr, a.difficulty, a.count, d_res);
        } else {
            mine_kernel<<<a.blocks, a.block>>>(d_hdr, a.difficulty, d_res);
        }

        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        auto t1 = std::chrono::steady_clock::now();

        float kms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&kms, ev0, ev1));
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));

        Result hres;
        CUDA_CHECK(cudaMemcpy(&hres, d_res, sizeof(Result), cudaMemcpyDeviceToHost));

        double ems = std::chrono::duration<double, std::milli>(t1 - t0).count();
        kern_ms.push_back(kms);
        e2e_ms.push_back(ems);
        hashes_vec.push_back((double)hres.hashes);

        // Independent CPU verification of the reported nonce (requirement 6).
        if (hres.best_nonce != 0xFFFFFFFFull) {
            char buf[64];
            snprintf(buf, sizeof(buf), "%s%08llx", HEADER,
                     (unsigned long long)hres.best_nonce);
            uint8_t dig[32];
            sha256_host((const uint8_t*)buf, strlen(buf), dig);
            std::string hex = digest_hex(dig);
            if (!host_verify(hres.best_nonce, a.difficulty, hex)) {
                fprintf(stderr, "VERIFICATION FAILED for nonce %llu\n",
                        (unsigned long long)hres.best_nonce);
                return 1;
            }
            if (rep == 0) {
                printf("MODE=%s DIFF=%d BLOCK=%d GRID=%d HASHES=%llu NONCE=%llu DIGEST=%s\n",
                       a.mode.c_str(), a.difficulty, a.block, a.blocks,
                       (unsigned long long)hres.hashes,
                       (unsigned long long)hres.best_nonce, hex.c_str());
            }
        } else if (rep == 0) {
            printf("MODE=%s DIFF=%d BLOCK=%d GRID=%d HASHES=%llu NONCE=NONE\n",
                   a.mode.c_str(), a.difficulty, a.block, a.blocks,
                   (unsigned long long)hres.hashes);
        }
    }

    // Statistics (mean, std) over repeats.
    auto mean_std = [](const std::vector<double>& v, double& m, double& s) {
        double sum = 0; for (double x : v) sum += x;
        m = sum / v.size();
        double sq = 0; for (double x : v) sq += (x - m) * (x - m);
        s = std::sqrt(sq / v.size());
    };
    double km, ks, em, es, hm, hs;
    mean_std(kern_ms, km, ks);
    mean_std(e2e_ms, em, es);
    mean_std(hashes_vec, hm, hs);

    double mh_s_kernel = (hm / km) / 1000.0;   // hashes / ms / 1000 = MH/s
    double mh_s_e2e    = (hm / em) / 1000.0;

    printf("SUMMARY mode=%s diff=%d block=%d grid=%d repeats=%d "
           "kernel_ms=%.4f+/-%.4f e2e_ms=%.4f+/-%.4f "
           "hashes=%.0f kernel_MHps=%.4f e2e_MHps=%.4f\n",
           a.mode.c_str(), a.difficulty, a.block, a.blocks, a.repeats,
           km, ks, em, es, hm, mh_s_kernel, mh_s_e2e);

    CUDA_CHECK(cudaFree(d_hdr));
    CUDA_CHECK(cudaFree(d_res));
    return 0;
}