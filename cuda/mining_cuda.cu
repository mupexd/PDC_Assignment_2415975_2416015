#include <iostream>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <string>
#include <cuda_runtime.h>
#include <climits>
#include <openssl/sha.h>
#include <cstring>
#include <cstdlib>
#include <chrono>

// Rotate a 32-bit number to the right
__host__ __device__
uint32_t ROTR(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32 - n));
}

// Choose function
__host__ __device__
uint32_t Ch(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (~x & z);
}

// Majority function
__host__ __device__
uint32_t Maj(uint32_t x, uint32_t y, uint32_t z) {
    return (x & y) ^ (x & z) ^ (y & z);
}

// Small sigma 0
__host__ __device__
uint32_t sigma0(uint32_t x) {
    return ROTR(x, 7) ^ ROTR(x, 18) ^ (x >> 3);
}

// Small sigma 1
__host__ __device__
uint32_t sigma1(uint32_t x) {
    return ROTR(x, 17) ^ ROTR(x, 19) ^ (x >> 10);
}

// Big sigma 0
__host__ __device__
uint32_t Sigma0(uint32_t x) {
    return ROTR(x, 2) ^ ROTR(x, 13) ^ ROTR(x, 22);
}

// Big sigma 1
__host__ __device__
uint32_t Sigma1(uint32_t x) {
    return ROTR(x, 6) ^ ROTR(x, 11) ^ ROTR(x, 25);
}

__device__ __constant__ uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
    0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
    0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

__device__ __constant__ uint32_t H_INIT[8] = {
    0x6a09e667,
    0xbb67ae85,
    0x3c6ef372,
    0xa54ff53a,
    0x510e527f,
    0x9b05688c,
    0x1f83d9ab,
    0x5be0cd19
};

__host__ __device__
void prepareMessage(uint32_t W[64], uint32_t nonce) {

    unsigned char message[64] = {0};

    const char header[] = "PDC2026-PARALLEL-MINING";

    // Copy the header into the message
    for (int i = 0; i < 23; i++) {
        message[i] = header[i];
    }

    // Convert nonce into 8 lowercase hexadecimal characters
    const char hex[] = "0123456789abcdef";

    for (int i = 0; i < 8; i++) {
        message[23 + i] = hex[(nonce >> (28 - i * 4)) & 0xF];
    }

    // SHA-256 padding
    message[31] = 0x80;

    // Original message length: 31 bytes * 8 = 248 bits
    message[63] = 248;

    // Convert 64 bytes into 16 big-endian 32-bit words
    for (int i = 0; i < 16; i++) {
        W[i] =
            ((uint32_t)message[i * 4] << 24) |
            ((uint32_t)message[i * 4 + 1] << 16) |
            ((uint32_t)message[i * 4 + 2] << 8) |
            ((uint32_t)message[i * 4 + 3]);
    }

    // Expand the remaining 48 words
    for (int i = 16; i < 64; i++) {
        W[i] = sigma1(W[i - 2]) + W[i - 7]
             + sigma0(W[i - 15]) + W[i - 16];
    }
}

__device__
void sha256Compress(uint32_t W[64], uint32_t hash[8]) {

    uint32_t a = H_INIT[0];
    uint32_t b = H_INIT[1];
    uint32_t c = H_INIT[2];
    uint32_t d = H_INIT[3];
    uint32_t e = H_INIT[4];
    uint32_t f = H_INIT[5];
    uint32_t g = H_INIT[6];
    uint32_t h = H_INIT[7];

    for (int i = 0; i < 64; i++) {

        uint32_t T1 = h + Sigma1(e) + Ch(e, f, g)
                    + K[i] + W[i];

        uint32_t T2 = Sigma0(a) + Maj(a, b, c);

        h = g;
        g = f;
        f = e;
        e = d + T1;

        d = c;
        c = b;
        b = a;
        a = T1 + T2;
    }

    hash[0] = H_INIT[0] + a;
    hash[1] = H_INIT[1] + b;
    hash[2] = H_INIT[2] + c;
    hash[3] = H_INIT[3] + d;
    hash[4] = H_INIT[4] + e;
    hash[5] = H_INIT[5] + f;
    hash[6] = H_INIT[6] + g;
    hash[7] = H_INIT[7] + h;

}

__device__
void sha256(uint32_t nonce, uint32_t hash[8]) {

    uint32_t W[64];

    // Step 1: Prepare the message
    prepareMessage(W, nonce);

    // Step 2: Perform SHA-256 compression
    sha256Compress(W, hash);
}

__device__
bool meetsDifficulty(uint32_t hash[8], int difficulty) {

    // Each hash value contains 32 bits.
    // Check complete groups of 32 zero bits first.

    int fullWords = difficulty / 32;
    int remainingBits = difficulty % 32;

    for (int i = 0; i < fullWords; i++) {
        if (hash[i] != 0) {
            return false;
        }
    }

    // Check the remaining leading bits.
    if (remainingBits > 0) {

        uint32_t mask = 0xFFFFFFFF << (32 - remainingBits);

        if ((hash[fullWords] & mask) != 0) {
            return false;
        }
    }

    return true;
}

__global__
void testSHA256(uint32_t nonce, int difficulty,
                uint32_t* hash, int* result) {

    sha256(nonce, hash);

    result[0] = meetsDifficulty(hash, difficulty);
}

__global__
void testThreadID(uint32_t* results) {

    uint32_t id =
        blockIdx.x * blockDim.x + threadIdx.x;

    results[id] = id;
}

__global__
void miningKernel(
    uint32_t startNonce,
    uint32_t totalNonces,
    int difficulty,
    uint32_t* bestNonce
) {
   
    uint32_t id =
        blockIdx.x * blockDim.x + threadIdx.x;

    uint32_t totalThreads =
        gridDim.x * blockDim.x;

    // Each thread processes multiple nonces
    for (uint64_t i = id; i < totalNonces; i += totalThreads) {

        uint64_t nonce64 = (uint64_t)startNonce + i;

        if (nonce64 > UINT32_MAX) {
            break;
        }

        uint32_t nonce = (uint32_t)nonce64;

        uint32_t hash[8];

        // Calculate SHA-256
        sha256(nonce, hash);

        // Check difficulty
        if (meetsDifficulty(hash, difficulty)) {

            // Keep the smallest valid nonce
            atomicMin(bestNonce, nonce);
        }
    }
}

void cpuSHA256(uint32_t nonce, unsigned char digest[SHA256_DIGEST_LENGTH]) {

    char input[32];

    snprintf(input, sizeof(input),
             "PDC2026-PARALLEL-MINING%08x", nonce);

    SHA256(
        reinterpret_cast<const unsigned char*>(input),
        strlen(input),
        digest
    );
}

void printDigest(unsigned char digest[SHA256_DIGEST_LENGTH]) {

    for (int i = 0; i < SHA256_DIGEST_LENGTH; i++) {
        printf("%02x", digest[i]);
    }

    printf("\n");
}

bool cpuMeetsDifficulty(unsigned char digest[], int difficulty) {

    int fullBytes = difficulty / 8;
    int remainingBits = difficulty % 8;

    for (int i = 0; i < fullBytes; i++) {
        if (digest[i] != 0) {
            return false;
        }
    }

    if (remainingBits > 0) {
        unsigned char mask = 0xFF << (8 - remainingBits);

        if ((digest[fullBytes] & mask) != 0) {
            return false;
        }
    }

    return true;
}

void checkCudaError(cudaError_t error, const char* message) {

    if (error != cudaSuccess) {
        std::cerr << "CUDA Error: " << message
                  << " - " << cudaGetErrorString(error) << std::endl;
        exit(EXIT_FAILURE);
    }
}


int main(int argc, char* argv[]) {

    // 1. Read configuration
    int difficulty = (argc > 1) ? std::atoi(argv[1]) : 16;
    int threadsPerBlock = (argc > 2) ? std::atoi(argv[2]) : 256;

    if ((difficulty != 16 && difficulty != 18 &&
         difficulty != 20 && difficulty != 22) ||
        (threadsPerBlock != 64 && threadsPerBlock != 128 &&
         threadsPerBlock != 256 && threadsPerBlock != 512)) {

        std::cerr << "Invalid difficulty or block size." << std::endl;
        return 1;
    }

    // 2. Define the nonce search range
    uint32_t startNonce = 0;
    uint32_t totalNonces = 1000000;

    int blocks = (totalNonces + threadsPerBlock - 1)
                 / threadsPerBlock;

    // Initialize CUDA runtime before benchmarking
    checkCudaError(cudaFree(0), "Initialize CUDA runtime");

    // Start measuring end-to-end time
    auto endToEndStart = std::chrono::steady_clock::now();

    // 3. Allocate GPU memory for the best nonce
    uint32_t* d_bestNonce;

    checkCudaError(
        cudaMalloc(&d_bestNonce, sizeof(uint32_t)),
        "Allocate best nonce"
    );

    // Initialize best nonce to maximum possible value
    uint32_t initialBest = UINT32_MAX;

    checkCudaError(
        cudaMemcpy(d_bestNonce, &initialBest, sizeof(uint32_t),
                cudaMemcpyHostToDevice),
        "Initialize best nonce"
    );

    // 4. Create CUDA events for kernel timing
    cudaEvent_t startEvent, stopEvent;

    checkCudaError(cudaEventCreate(&startEvent), "Create start event");
    checkCudaError(cudaEventCreate(&stopEvent), "Create stop event");

    // 5. Execute mining kernel
    checkCudaError(cudaEventRecord(startEvent), "Record start event");

    miningKernel<<<blocks, threadsPerBlock>>>(
        startNonce,
        totalNonces,
        difficulty,
        d_bestNonce
    );

    checkCudaError(cudaGetLastError(), "Mining kernel launch");

    checkCudaError(cudaEventRecord(stopEvent), "Record stop event");
    checkCudaError(cudaEventSynchronize(stopEvent), "Synchronize stop event");

    // 6. Calculate kernel execution time
    float kernelTime = 0.0f;

    checkCudaError(
        cudaEventElapsedTime(&kernelTime, startEvent, stopEvent),
        "Calculate kernel time"
    );

    // 7. Retrieve result from GPU
    uint32_t bestNonce;

    checkCudaError(
        cudaMemcpy(&bestNonce, d_bestNonce, sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
        "Copy best nonce to CPU"
    );

    // End end-to-end timing
    auto endToEndEnd = std::chrono::steady_clock::now();

    double endToEndMs =
        std::chrono::duration<double, std::milli>(
            endToEndEnd - endToEndStart
        ).count();

    // 8. Calculate hash throughput
    double kernelHps = totalNonces / (kernelTime / 1000.0);
    double endToEndHps = totalNonces / (endToEndMs / 1000.0);

    // 9. Display configuration and performance
    std::cout << "\nCUDA Mining Configuration\n";
    std::cout << "Difficulty: " << difficulty << std::endl;
    std::cout << "Threads per block: " << threadsPerBlock << std::endl;
    std::cout << "Number of blocks: " << blocks << std::endl;
    std::cout << "Total threads: "
              << blocks * threadsPerBlock << std::endl;

    std::cout << "Nonce range: " << startNonce << " - "
              << (static_cast<uint64_t>(startNonce) + totalNonces - 1)
              << std::endl;

    std::cout << "\nPerformance Results\n";
    std::cout << std::fixed << std::setprecision(3);

    std::cout << "Kernel execution time: "
              << kernelTime << " ms" << std::endl;

    std::cout << "End-to-end execution time: "
              << endToEndMs << " ms" << std::endl;

    std::cout << "Kernel throughput: "
              << kernelHps / 1000000.0 << " MH/s" << std::endl;

    std::cout << "End-to-end throughput: "
              << endToEndHps / 1000000.0 << " MH/s" << std::endl;

    // 10. Verify result independently using CPU
    if (bestNonce == UINT32_MAX) {

        std::cout << "\nNo valid nonce found in this range.\n";

    } else {

        unsigned char digest[SHA256_DIGEST_LENGTH];

        cpuSHA256(bestNonce, digest);

        bool verified = cpuMeetsDifficulty(digest, difficulty);

        std::cout << "\nMining Result\n";
        std::cout << "Best nonce (decimal): " << bestNonce << std::endl;

        std::cout << "Best nonce (hex): "
                  << std::hex << std::setw(8) << std::setfill('0')
                  << bestNonce << std::dec << std::endl;

        std::cout << "SHA-256: ";
        printDigest(digest);

        std::cout << "CPU verification: "
                  << (verified ? "PASSED" : "FAILED") << std::endl;

        if (!verified) {
            return 2;
        }
    }

    // 11. Release resources
    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);
    cudaFree(d_bestNonce);

    return 0;
}




