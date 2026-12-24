# Compiler flag experiment (10,000 INT8 images, median of 3 runs)

| Flags | Median (ms) | Speedup vs -O0 |
|---|---|---|
| -O0 | 873.7 | 1.0x |
| -O1 | 154.2 | 5.7x |
| -O2 (vectorization off) | 162.3 | 5.4x |
| -O3 (vectorization off) | 178.8 | 4.9x |
| -O2 | 36.6 | 23.9x |
| -O3 | 44.7 | 19.5x |
| -O3 -march=native | 29.1 | 30.0x |

All runs bit-exact against the Python reference (0 mismatching logits).
