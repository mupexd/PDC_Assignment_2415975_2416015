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

__device__ __forceinline__ uint32_t hex_nibble_to_ascii(uint32_t nib) {
    // 0..9 -> '0'..'9' (0x30..0x39), 10..15 -> 'a'..'f' (0x61..0x66)
    return nib < 10 ? (0x30u + nib) : (0x61u + (nib - 10));
}

// Build the single 64-byte padded block for a nonce into 16 words.
__device__ __forceinline__ void build_block(uint32_t nonce,
                                            const uint32_t hdr_words[8],
                                            uint32_t W[16]) {
    // Header = bytes 0..22, nonce hex = bytes 23..30, padding 0x80 = byte 31.
    for (int i = 0; i < 8; ++i) W[i] = hdr_words[i];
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
            wi = sigma1(w2) + w16 + sigma0(w15) + W[(i - 7) & 15];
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


//  Kernel shared state
static const unsigned long long NOT_FOUND = ~0ull;   // outside the nonce range

struct Result {
    unsigned long long best_nonce;   // atomicMin target
    unsigned long long hashes;       // atomicAdd counter
};

// Hashes every nonce in [start, end) exactly once using a grid-stride loop.
__global__ void search_kernel(const uint32_t* hdr_words, int difficulty,
                              uint64_t start, uint64_t end, Result* res) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    unsigned long long local_hashes = 0;
    unsigned long long local_best = NOT_FOUND;

    for (uint64_t n = start + tid; n < end; n += stride) {
        uint32_t W[16], dig[8];
        build_block((uint32_t)n, hdr_words, W);
        sha256_single_block(W, dig);
        ++local_hashes;
        if (passes_difficulty(dig, difficulty) && n < local_best) local_best = n;
    }
    atomicAdd(&res->hashes, local_hashes);
    if (local_best != NOT_FOUND) atomicMin(&res->best_nonce, local_best);
}

// Returns the GPU's digest of the winning nonce so the CPU can check it.
__global__ void digest_kernel(const uint32_t* hdr_words, uint32_t nonce,
                              uint32_t* out) {
    uint32_t W[16];
    build_block(nonce, hdr_words, W);
    sha256_single_block(W, out);
}

//  Host helpers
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

static bool passes_host(const uint8_t d[32], int bits) {
    for (int i = 0; i < bits; ++i)
        if (d[i / 8] & (0x80 >> (i % 8))) return false;
    return true;
}

//  Main
int main(int argc, char** argv) {
    std::string mode = "mine";
    int difficulty = 16, block = 256, blocks = 1024, runs = 5;
    uint64_t limit = 0, batch = 1ull << 20;
    const char* csv_path = nullptr;

    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        const char* v = argv[i + 1];
        if (k == "--mode") mode = v;
        else if (k == "--difficulty") difficulty = atoi(v);
        else if (k == "--block") block = atoi(v);
        else if (k == "--blocks") blocks = atoi(v);
        else if (k == "--limit") limit = strtoull(v, nullptr, 10);
        else if (k == "--batch") batch = strtoull(v, nullptr, 10);
        else if (k == "--runs") runs = atoi(v);
        else if (k == "--csv") csv_path = v;
        else { fprintf(stderr, "Unknown option %s\n", argv[i]); return 1; }
    }
    bool bench = (mode == "bench");
    if ((!bench && mode != "mine") || difficulty < 1 || difficulty > 32 ||
        block < 1 || block > 1024 || blocks < 1 || batch < 1 || runs < 1) {
        fprintf(stderr, "Invalid arguments\n");
        return 1;
    }
    const uint64_t range = (uint64_t)NONCE_MAX + 1;
    if (limit == 0) limit = bench ? (1ull << 18) : range;
    if (limit > range) limit = range;
    // Bench mode covers the whole workload in one launch.
    const uint64_t step = bench ? limit : batch;

    uint32_t hdr_host[8];
    build_header_words(hdr_host);
    uint32_t *d_hdr = nullptr, *d_dig = nullptr;
    Result* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hdr, sizeof(hdr_host)));
    CUDA_CHECK(cudaMalloc(&d_dig, 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_res, sizeof(Result)));
    CUDA_CHECK(cudaMemcpy(d_hdr, hdr_host, sizeof(hdr_host), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // Warm-up (not timed).
    Result init{NOT_FOUND, 0};
    CUDA_CHECK(cudaMemcpy(d_res, &init, sizeof(Result), cudaMemcpyHostToDevice));
    search_kernel<<<blocks, block>>>(d_hdr, difficulty, 0, 4096, d_res);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    FILE* csv = nullptr;
    if (csv_path) {
        csv = fopen(csv_path, "a");
        if (!csv) { fprintf(stderr, "Cannot open %s\n", csv_path); return 1; }
        fseek(csv, 0, SEEK_END);
        if (ftell(csv) == 0)
            fprintf(csv, "mode,difficulty,candidates,block,grid,batch,run,kernel_ms,e2e_ms,"
                         "hashes,kernel_mh_s,e2e_mh_s,found,nonce,hex_nonce,digest\n");
    }

    std::vector<double> kt, et;
    for (int r = 1; r <= runs; ++r) {
        // End-to-end: state reset, all launches, result copy-back.
        auto t0 = std::chrono::steady_clock::now();
        double kernel_ms = 0;
        Result res{NOT_FOUND, 0};
        CUDA_CHECK(cudaMemcpy(d_res, &res, sizeof(Result), cudaMemcpyHostToDevice));

        for (uint64_t start = 0; start < limit && res.best_nonce == NOT_FOUND; start += step) {
            uint64_t end = std::min(start + step, limit);
            CUDA_CHECK(cudaEventRecord(ev0));
            search_kernel<<<blocks, block>>>(d_hdr, difficulty, start, end, d_res);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            kernel_ms += ms;
            CUDA_CHECK(cudaMemcpy(&res, d_res, sizeof(Result), cudaMemcpyDeviceToHost));
        }
        auto t1 = std::chrono::steady_clock::now();
        double e2e_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Independent CPU verification (not timed).
        bool found = res.best_nonce != NOT_FOUND;
        uint32_t nonce = found ? (uint32_t)res.best_nonce : 0;
        std::string hex;
        if (found) {
            digest_kernel<<<1, 1>>>(d_hdr, nonce, d_dig);
            CUDA_CHECK(cudaGetLastError());
            uint32_t words[8];
            CUDA_CHECK(cudaMemcpy(words, d_dig, sizeof(words), cudaMemcpyDeviceToHost));
            char gpu_hex[65], msg[64];
            for (int i = 0; i < 8; ++i) snprintf(gpu_hex + 8 * i, 9, "%08x", words[i]);
            snprintf(msg, sizeof(msg), "%s%08x", HEADER, nonce);
            uint8_t dig[32];
            sha256_host((const uint8_t*)msg, strlen(msg), dig);
            hex = digest_hex(dig);
            if (hex != gpu_hex || !passes_host(dig, difficulty)) {
                fprintf(stderr, "VERIFICATION FAILED for nonce %u\n", nonce);
                return 1;
            }
        }

        kt.push_back(kernel_ms);
        et.push_back(e2e_ms);
        double kr = res.hashes / kernel_ms / 1000.0, er = res.hashes / e2e_ms / 1000.0;
        printf("[CUDA][%s] diff=%d block=%d grid=%d run=%d kernel=%.3fms e2e=%.3fms "
               "hashes=%llu found=%d nonce=%u digest=%s\n",
               mode.c_str(), difficulty, block, blocks, r, kernel_ms, e2e_ms,
               res.hashes, (int)found, nonce, hex.c_str());
        if (csv)
            fprintf(csv, "%s,%d,%llu,%d,%d,%llu,%d,%.4f,%.4f,%llu,%.4f,%.4f,%d,%u,%08x,%s\n",
                    mode.c_str(), difficulty, (unsigned long long)limit, block, blocks,
                    (unsigned long long)step, r, kernel_ms, e2e_ms, res.hashes, kr, er,
                    (int)found, nonce, nonce, hex.c_str());
    }

    auto report = [](const char* name, const std::vector<double>& v) {
        double m = 0, q = 0;
        for (double x : v) m += x / v.size();
        for (double x : v) q += (x - m) * (x - m) / v.size();
        printf("Summary %s: mean=%.4fms sd=%.4fms\n", name, m, std::sqrt(q));
    };
    report("kernel", kt);
    report("end-to-end", et);

    if (csv) fclose(csv);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_hdr));
    CUDA_CHECK(cudaFree(d_dig));
    CUDA_CHECK(cudaFree(d_res));
    return 0;
}