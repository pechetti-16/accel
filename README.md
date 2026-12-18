# Optimizing INT8 Neural-Network Inference on a CPU

Taking an MNIST MLP from a naive C baseline to SIMD (AVX2 / AVX-VNNI) and
multithreaded kernels, with profiling and roofline analysis.

## Baseline
- FP32 MLP (784-64-10) on MNIST: 97.26% test accuracy (5 epochs)
