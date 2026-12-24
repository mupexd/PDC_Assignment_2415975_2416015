#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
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
    const char* sched_name = "static";
    int difficulty = 16;
    int threads = 0;
    int chunk = 4096;
    uint64_t limit = 0;
    int runs = 5;
    const char* csv_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (std::strcmp(argv[i], "--schedule") == 0 && i + 1 < argc) sched_name = argv[++i];
        else if (std::strcmp(argv[i], "--difficulty") == 0 && i + 1 < argc) difficulty = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) chunk = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--limit") == 0 && i + 1 < argc) limit = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--runs") == 0 && i + 1 < argc) runs = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) csv_path = argv[++i];
    }

    if (runs < 1) runs = 1;
    if (threads > 0) omp_set_num_threads(threads);
    int actual_threads = omp_get_max_threads();

    omp_sched_t kind = (std::strcmp(sched_name, "dynamic") == 0) ? omp_sched_dynamic : omp_sched_static;
    omp_set_schedule(kind, chunk);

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
        uint64_t total_hashes = 0;
        int found = 0;
        uint32_t best_nonce = UINT32_MAX;
        uint8_t best_hash[32] = {0};

        double t0 = now_ms();
        // Mining: search ascending batches and stop after the first batch with a
        // hit (so the minimum is the smallest nonce). Bench: one full batch.
        const uint64_t batch = is_bench
            ? max_candidates
            : static_cast<uint64_t>(chunk > 0 ? chunk : 4096) * actual_threads * 8;
        for (uint64_t start = 0; start < max_candidates && !found; start += batch) {
        const uint64_t end = (start + batch < max_candidates) ? start + batch : max_candidates;
        #pragma omp parallel reduction(+:total_hashes)
        {
            uint64_t local_hashes = 0;
            int local_found = 0;
            uint32_t local_best = UINT32_MAX;
            uint8_t local_hash[32] = {0};

            #pragma omp for schedule(runtime)
            for (uint64_t n = start; n < end; ++n) {
                uint32_t cand = static_cast<uint32_t>(n);
                uint8_t h[32];
                compute_sha256_nonce(cand, h);
                ++local_hashes;

                if (meets_difficulty(h, difficulty)) {
                    if (!local_found || cand < local_best) {
                        local_found = 1;
                        local_best = cand;
                        std::memcpy(local_hash, h, 32);
                    }
                }
            }

            total_hashes += local_hashes;

            if (local_found) {
                #pragma omp critical
                {
                    if (!found || local_best < best_nonce) {
                        found = 1;
                        best_nonce = local_best;
                        std::memcpy(best_hash, local_hash, 32);
                    }
                }
            }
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
        double mh_s = (elapsed > 0.0) ? (static_cast<double>(total_hashes) / (elapsed / 1000.0)) / 1e6 : 0.0;

        std::printf("[OMP][%s][%s][t=%d] diff=%d run=%d time=%.3fms hashes=%llu rate=%.2fMH/s found=%d nonce=%u (%s) digest=%s\n",
                    mode, sched_name, actual_threads, difficulty, r, elapsed,
                    static_cast<unsigned long long>(total_hashes), mh_s, found, best_nonce, hex_nonce, hex_digest);

        if (csv) {
            std::fprintf(csv, "openmp,%s,%d,%llu,%s,%d,%d,%.3f,%llu,%.4f,%d,%u,%s,%s\n",
                         mode, difficulty, static_cast<unsigned long long>(max_candidates),
                         sched_name, actual_threads, r, elapsed,
                         static_cast<unsigned long long>(total_hashes), mh_s, found, best_nonce, hex_nonce, hex_digest);
        }
    }

    double mean = sum / runs;
    double var = 0.0;
    for (double t : times) {
        double d = t - mean;
        var += d * d;
    }
    std::printf("Summary OMP (%s, %s, t=%d, diff=%d): mean=%.3fms sd=%.3fms\n",
                mode, sched_name, actual_threads, difficulty, mean, std::sqrt(var / runs));

    if (csv) std::fclose(csv);
    return 0;
}