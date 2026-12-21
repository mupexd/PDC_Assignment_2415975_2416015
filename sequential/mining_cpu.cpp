#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <openssl/sha.h>
#include <vector>

namespace {

constexpr const char* kHeader = "PDC2026-PARALLEL-MINING";

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

bool meets_difficulty(const uint8_t hash[32], int diff_bits) {
    int full_bytes = diff_bits / 8;
    int rem_bits = diff_bits % 8;
    for (int i = 0; i < full_bytes; ++i) {
        if (hash[i] != 0) return false;
    }
    if (rem_bits > 0) {
        uint8_t mask = static_cast<uint8_t>(0xFFu << (8 - rem_bits));
        if ((hash[full_bytes] & mask) != 0) return false;
    }
    return true;
}

void digest_to_hex(const uint8_t hash[32], char out[65]) {
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out[i * 2]     = kHex[(hash[i] >> 4) & 0xF];
        out[i * 2 + 1] = kHex[hash[i] & 0xF];
    }
    out[64] = '\0';
}

void compute_sha256_nonce(uint32_t nonce, uint8_t out[32]) {
    char msg[64];
    size_t hlen = std::strlen(kHeader);
    std::memcpy(msg, kHeader, hlen);
    std::snprintf(msg + hlen, sizeof(msg) - hlen, "%08x", nonce);
    SHA256(reinterpret_cast<const uint8_t*>(msg), hlen + 8, out);
}

}  // namespace

int main(int argc, char** argv) {
    const char* mode = "mine";
    int difficulty = 16;
    uint64_t limit = 0;
    int runs = 5;
    const char* csv_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (std::strcmp(argv[i], "--difficulty") == 0 && i + 1 < argc) difficulty = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--limit") == 0 && i + 1 < argc) limit = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
    }

    if (runs < 1) runs = 1;
    bool is_bench = (std::strcmp(mode, "bench") == 0);
    uint64_t max_candidates = is_bench
        ? (limit > 0 ? limit : (1ULL << 18))
        : (limit > 0 ? limit : 0x100000000ULL);

    FILE* csv = nullptr;
    if (csv_path) {
        csv = std::fopen(csv_path, "a");
        if (csv) {
            std::fseek(csv, 0, SEEK_END);
            if (std::ftell(csv) == 0) {
                std::fprintf(csv, "impl,mode,difficulty,candidates,schedule,threads,run,elapsed_ms,hashes,mh_s,found,nonce,hex_nonce,digest\n");
            }
        }
    }

    std::vector<double> times(static_cast<size_t>(runs), 0.0);
    double sum = 0.0;

    for (int r = 1; r <= runs; ++r) {
        uint64_t hashes = 0;
        int found = 0;
        uint32_t best_nonce = 0;
        uint8_t best_hash[32] = {0};

        double t0 = now_ms();
        for (uint64_t n = 0; n < max_candidates; ++n) {
            uint8_t h[32];
            compute_sha256_nonce(static_cast<uint32_t>(n), h);
            ++hashes;
            if (meets_difficulty(h, difficulty)) {
                if (!found || static_cast<uint32_t>(n) < best_nonce) {
                    found = 1;
                    best_nonce = static_cast<uint32_t>(n);
                    std::memcpy(best_hash, h, 32);
                }
                if (!is_bench) break;
            }
        }
        double elapsed = now_ms() - t0;
        times[static_cast<size_t>(r - 1)] = elapsed;
        sum += elapsed;

        char hex_digest[65] = {0};
        char hex_nonce[9] = "00000000";
        if (found) {
            digest_to_hex(best_hash, hex_digest);
            std::snprintf(hex_nonce, sizeof(hex_nonce), "%08x", best_nonce);
        }
        double mh_s = (elapsed > 0.0) ? (static_cast<double>(hashes) / (elapsed / 1000.0)) / 1e6 : 0.0;

        std::printf("[CPU][%s] diff=%d run=%d time=%.3fms hashes=%llu rate=%.2fMH/s found=%d nonce=%u (%s) digest=%s\n",
                    mode, difficulty, r, elapsed,
                    static_cast<unsigned long long>(hashes), mh_s, found, best_nonce, hex_nonce, hex_digest);

        if (csv) {
            std::fprintf(csv, "cpu,%s,%d,%llu,none,1,%d,%.3f,%llu,%.4f,%d,%u,%s,%s\n",
                         mode, difficulty, static_cast<unsigned long long>(max_candidates), r, elapsed,
                         static_cast<unsigned long long>(hashes), mh_s, found, best_nonce, hex_nonce, hex_digest);
        }
    }

    double mean = sum / runs;
    double var = 0.0;
    for (double t : times) {
        double d = t - mean;
        var += d * d;
    }
    std::printf("Summary CPU (%s, diff=%d): mean=%.3fms sd=%.3fms\n",
                mode, difficulty, mean, std::sqrt(var / runs));

    if (csv) std::fclose(csv);
    return 0;
}