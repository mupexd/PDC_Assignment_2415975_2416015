# PDC_Assignment_2415975_2416015

# 1. Check his hardware info

lscpu | grep -E "Model name|CPU\(s\)|Thread|Core"
nproc
nvidia-smi
g++ --version
nvcc --version

# 2. Compile CPU and OpenMP

g++ -O3 sequential/mining_cpu.cpp -lcrypto -lm -o sequential/mining_cpu
g++ -O3 -fopenmp openmp/mining_openmp.cpp -lcrypto -lm -o openmp/mining_openmp

# 3. Run Sequential baseline (mining + FW-18..FW-24)

mkdir -p results
for d in 16 18 20 22; do
./sequential/mining_cpu --mode mine --difficulty $d --runs 5 --csv results/benchmark.csv
done
for lim in 262144 1048576 4194304 16777216; do
./sequential/mining_cpu --mode bench --difficulty 16 --limit $lim --runs 5 --csv results/benchmark.csv
done

# 4. Run OpenMP sweep (FW-20 = 1,048,576 candidates)

for sched in static dynamic; do
for t in 1 2 4 8 0; do
./openmp/mining_openmp --mode bench --difficulty 16 --limit 1048576 --schedule $sched --threads $t --runs 5 --csv results/benchmark.csv
done
done

# Option A: Delete old CSV and start fresh (or use `mv` to back it up)

mv results/benchmark.csv results/benchmark_old.csv

# Option B: Re-run difficulty 22 with --limit 6000000 (covers nonce 5493501)

for sched in static dynamic; do
for t in 1 2 4 8 0; do
./openmp/mining_openmp --mode mine --difficulty 22 --limit 6000000 --schedule $sched --threads $t --runs 5 --csv results/benchmark_diff22.csv
done
done
