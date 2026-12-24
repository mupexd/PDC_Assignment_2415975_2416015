# PDC_Assignment_2415975_2416015

# 1. Check the hardware info

nvidia-smi
nvcc --version
g++ --version
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
lscpu | grep -E "Model name|CPU\(s\)|Thread|Core"
nproc

# 2. Compiling all three implementations

g++ -O3 sequential/mining_cpu.cpp -lcrypto -o sequential/mining_cpu
g++ -O3 -fopenmp openmp/mining_openmp.cpp -lcrypto -o openmp/mining_openmp
nvcc -O3 -arch=native cuda/mining_cuda.cu -o cuda/mining_cuda

# 3. Create directory for result

mkdir -p results
rm -f results/benchmark.csv results/cuda.csv

# 4. Run all the implementations

# Sequential 
- Mining mode (difficulties 16, 18, 20, 22 — 5 runs each)

for d in 16 18 20 22; do
./sequential/mining_cpu --mode mine --difficulty $d --runs 5 --csv results/benchmark.csv
done

- Fixed-workload mode (FW-18, FW-20, FW-22, FW-24 — 5 runs each)

for lim in 262144 1048576 4194304 16777216; do
./sequential/mining_cpu --mode bench --difficulty 16 --limit $lim --runs 5 --csv results/benchmark.csv
done

# openMP 

for s in static dynamic; do
  for t in 1 2 4 8 0; do
    for d in 16 18 20 22; do
      ./openmp/mining_openmp --mode mine --difficulty $d --schedule $s --threads $t --runs 5 --csv results/benchmark.csv
    done
    for n in 262144 1048576 4194304 16777216; do
      ./openmp/mining_openmp --mode bench --difficulty 16 --limit $n --schedule $s --threads $t --runs 5 --csv results/benchmark.csv
    done
  done
done



# Cuda 
# Since cuda has extra timing columns, we write it into cuda.csv first

for b in 64 128 256 512; do
  for d in 16 18 20 22; do
    ./cuda/mining_cuda --mode mine --difficulty $d --block $b --blocks 1024 --runs 5 --csv results/cuda.csv
  done
  for n in 262144 1048576 4194304 16777216; do
    ./cuda/mining_cuda --mode bench --difficulty 16 --limit $n --block $b --blocks 1024 --runs 5 --csv results/cuda.csv
  done
done

# Then, we add the cuda result to the benchmark.csv

python3 - <<'PY'
import csv
base = "impl,mode,difficulty,candidates,schedule,threads,run,elapsed_ms,hashes,mh_s,found,nonce,hex_nonce,digest".split(",")
cols = base + ["block", "grid", "kernel_ms", "kernel_mh_s"]
rows = [r for r in csv.DictReader(open("results/benchmark.csv")) if r["impl"] != "cuda"]
for r in csv.DictReader(open("results/cuda.csv")):
    r.update(impl="cuda", schedule="none", threads=int(r["block"]) * int(r["grid"]),
             elapsed_ms=r["e2e_ms"], mh_s=r["e2e_mh_s"])
    rows.append(r)
w = csv.DictWriter(open("results/benchmark.csv", "w", newline=""), cols, extrasaction="ignore")
w.writeheader()
w.writerows(rows)
print(len(rows), "rows in results/benchmark.csv")
PY



