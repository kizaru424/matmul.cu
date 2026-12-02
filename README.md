# Matrix Multiplication: CPU vs GPU (CUDA)

A hands-on comparison of dense matrix multiplication performance between a classic CPU implementation and two CUDA kernels (naive + tiled/shared-memory).

This project measures:

1. **CPU** – straightforward triple-loop baseline  
2. **H2D** – host → device transfer time (PCIe)  
3. **Naive GPU** – one thread per output element, all reads from global memory  
4. **Tiled GPU** – 16×16 shared-memory tiles for better data reuse  
5. **D2H** – device → host transfer time  

Results include wall-clock time, effective GFLOPS, correctness checks, and speed-up factors.

---

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit (tested with CUDA 11/12)
- C++17 compatible compiler (comes with `nvcc`)

---

## Build

```bash
nvcc -O3 -o matmul matmul.cuRunBash./matmul [N]
N – matrix dimension (default: 1024)
Matrices are square (N × N) and stored in row-major order.
Examples:Bash./matmul 512
./matmul 1024
./matmul 2048Output ExampleTextMatrix size: 1024 x 1024 (4.2 MB each)

GPU: NVIDIA GeForce RTX 3080 | SMs: 68 | Compute Capability: 8.6

Stage                    Time (ms)       GFLOPS      True?
CPU                        1234.567        1.74         -
H2D (RAM->GPU)               2.345           -         -
GPU naive                   12.345       174.32       Yes
GPU tiled                    3.456       622.15       Yes
D2H (GPU->RAM)               2.123           -         -

Acceleration with CPU (only kernel): naive 100.0x | tiled 357.2x
Acceleration with CPU (kernel + transmissions): tiled 185.4x(Actual numbers depend on your GPU and system.)Code Overview




























ComponentDescriptionmatmul_cpuReference implementation on the hostmatmul_naiveSimple CUDA kernel – one thread computes one C[i][j]matmul_tiledOptimized kernel using 16×16 shared-memory tilescheckCompares GPU results against CPU (relative tolerance)TimingUses std::chrono (CPU) and CUDA events (GPU + transfers)Key Optimizations in the Tiled Kernel
Threads cooperate to load 16×16 tiles of A and B into shared memory.
Each loaded value is reused TILE times before the next tile is fetched.
Significantly reduces pressure on global memory bandwidth.
