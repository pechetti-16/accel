# Optimizing INT8 Neural-Network Inference on a CPU

An MNIST MLP (784-64-10) quantized to INT8 and run through a series of C
implementations, from plain scalar code to hand-written AVX2 intrinsics with
OpenMP, benchmarked on an Intel Core i5-1235U (WSL2, GCC 15.2).

## Results

10,000 test images, median of 5 runs per version, all versions run back to back
in one session. Every version reproduces the Python reference logits exactly
(0 mismatches). INT8 accuracy 97.22% vs FP32 97.26%.

| Version | ms | us/image | vs -O2 no SIMD |
|---|---|---|---|
| -O0 | 938.9 | 93.9 | 0.2x |
| -O2, SIMD disabled | 167.9 | 16.8 | 1.0x |
| GCC -O3 -march=native (auto-SIMD) | 31.6 | 3.16 | 5.3x |
| AVX2 intrinsics | 15.0 | 1.50 | 11.2x |
| AVX2 + OpenMP (8 threads) | 6.9 | 0.69 | 24.5x |

![speedup](results/speedup.png)

Highlights:
- The hand-written AVX2 kernel is 2.1x faster than GCC's best auto-vectorized build.
- Multithreading adds 2.2x on top, with irregular scaling (see below).

## Method
- Symmetric per-tensor INT8 quantization of weights and activations (quantize.py).
  Layer-1 output is requantized with a float multiplier and round-to-nearest-even.
- Python integer inference produces reference logits for all 10,000 test images.
  Each C version must match them bit for bit before it is timed.
- AVX2 kernel: input widened to int16 once per image; weights widened on the fly;
  `vpmaddwd` multiply-accumulate; four output neurons per loop iteration to reuse
  each input vector and keep four independent accumulators.
- Timing: each run is the median of 21 passes over the test set; the table reports
  the median of 5 runs.

## Thread scaling
![threads](results/thread_scaling.png)

Best result was about 2.2x at 8 threads (static scheduling). Scaling was irregular
on this hybrid CPU, with a reproducible dip at 4 threads, and dynamic scheduling
did not help consistently. I did not determine the cause.

## Limitations
- One small model and one laptop; absolute times vary 10-20% between sessions.
- Layer 2 and the requantization step are still scalar.
- Not yet compared against optimized libraries (PyTorch, ONNX Runtime).
- Each image is processed independently (no batching across images).

## Reproduce

