#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p build results
THREADS=${THREADS:-8}
gcc -O0 -o build/o0 src/infer.c -lm
gcc -O2 -fno-tree-vectorize -fno-tree-slp-vectorize -o build/scalar src/infer.c -lm
gcc -O3 -march=native -o build/auto src/infer.c -lm
gcc -O3 -march=native -DUSE_AVX2 -o build/avx2 src/infer.c -lm
gcc -O3 -march=native -DUSE_AVX2 -fopenmp -o build/avx2_omp src/infer.c -lm
VARIANTS="o0 scalar auto avx2 avx2_omp"
for v in $VARIANTS; do : > results/raw_$v.txt; done
for round in 1 2 3 4 5; do
  for v in $VARIANTS; do
    out=$(OMP_NUM_THREADS=$THREADS ./build/$v)
    echo "$out" | grep -q "mismatching logits: 0 " || { echo "MISMATCH in $v"; exit 1; }
    echo "$out" | awk '/median/ {print $6}' >> results/raw_$v.txt
  done
done
printf "%-10s %s\n" variant median_ms | tee results/summary.txt
for v in $VARIANTS; do
  printf "%-10s %s\n" $v "$(sort -n results/raw_$v.txt | sed -n 3p)" | tee -a results/summary.txt
done
