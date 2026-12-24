#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p build results
gcc -O3 -march=native -DUSE_AVX2 -fopenmp -o build/avx2_omp src/infer.c -lm || exit 1
echo "schedule,threads,median_ms" | tee results/thread_sweep.csv
for sched in "static" "dynamic,64"; do
  for t in 1 2 4 6 8 12; do
    vals=""
    for r in 1 2 3 4 5; do
      v=$(OMP_SCHEDULE="$sched" OMP_NUM_THREADS=$t ./build/avx2_omp | awk '/median/ {print $6}')
      vals="$vals $v"
    done
    med=$(echo $vals | tr ' ' '\n' | sort -n | sed -n 3p)
    echo "${sched//,/-},$t,$med" | tee -a results/thread_sweep.csv
  done
done
