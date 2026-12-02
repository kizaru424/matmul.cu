CUDA Matrix Multiplication Benchmark (CPU vs. GPU)A self-contained CUDA C++ benchmark comparing single-threaded CPU matrix multiplication against two GPU implementations: a naive global-memory kernel and an optimized shared-memory tiled kernel. It measures execution times, computes throughput in GFLOPS, verifies numerical accuracy against the CPU baseline, and isolates PCIe host-to-device (H2D) and device-to-host (D2H) memory transfer overheads.📊 What It MeasuresFor two square matrices $A$ and $B$ of size $N \times N$ stored in row-major order, the program computes $C = A \times B$ across five distinct stages:CPU Baseline (matmul_cpu): Standard $O(N^3)$ triple nested loop running on the host CPU.H2D Transfer (RAM -> GPU): Memory copy time of input matrices $A$ and $B$ over PCIe via cudaMemcpy.Naive GPU Kernel (matmul_naive): Each thread computes one element $C_{i,j}$ by reading $2N$ elements directly from slow global memory.Tiled GPU Kernel (matmul_tiled): Thread blocks ($16 \times 16$) cooperatively load sub-matrices ("tiles") into fast on-chip __shared__ memory, reducing global memory reads by a factor of TILE ($16\times$).D2H Transfer (GPU -> RAM): Memory copy time of the resulting matrix $C$ back to host RAM.🛠️ PrerequisitesNVIDIA GPU with CUDA supportCUDA Toolkit (nvcc compiler and CUDA Runtime API)C++11 or newer compatible host compiler (g++, clang++, or MSVC)🚀 Build & RunCompilationCompile with -O3 host optimization enabled so the CPU baseline is competitive and fair:nvcc -O3 -o matmul matmul.cu
(Optional) For peak GPU code generation, pass your GPU's compute architecture flag (e.g., -arch=sm_86 for Ampere or -arch=sm_89 for Ada Lovelace):nvcc -O3 -arch=sm_86 -o matmul matmul.cu
ExecutionPass the matrix dimension $N$ as a command-line argument (defaults to 1024 if omitted):./matmul 1024
📋 Example OutputMatrix size: 1024 x 1024  (4.2 MB each)

GPU: NVIDIA GeForce RTX 3080 | SMs: 68 | Compute Capability: 8.6

Stage                     Time (ms)       GFLOPS      True?
CPU                        1420.512         1.51          -
H2D (RAM->GPU)                1.842            -          -
GPU naive                     4.120       521.23        Yes
GPU tiled                     1.385      1550.53        Yes
D2H (GPU->RAM)                0.915            -          -

Acceleration with CPU (only kernel):        naive 344.8x | tiled 1025.6x
Acceleration with CPU (kernel + transmissions):  tiled 342.9x
(Note: Replace the sample numbers above with actual measurements from your hardware.)🧠 Implementation DetailsWarm-up & Context Initialization: Calls cudaFree(0) prior to allocation and executes a warm-up kernel launch before timing to exclude driver initialization overhead from benchmark measurements.Accurate GPU Timing: Uses CUDA Events (cudaEventRecord / cudaEventElapsedTime) for microsecond-precision device timing, paired with std::chrono::high_resolution_clock on the host.Boundary Checking: Both kernels guard against out-of-bounds memory accesses, allowing arbitrary matrix dimensions $N$ that are not multiples of TILE ($16$).Floating-Point Verification: Validates GPU outputs against the CPU reference using relative tolerance (1e-3f * fmax(1.0f, fabs(ref))) to account for non-associative floating-point addition order across parallel threads.📁 Project Structure.
├── matmul.cu    # Complete host + device source code and benchmark harness
└── README.md    # Project documentation
