// matmul.cu — Project #1: Multiplying matrices CPU vs GPU
//
// Compile: nvcc -O3 -o matmul matmul.cu
// Run: ./matmul 1024 (number = matrix size N, N x N)
//
// What it measures:
// 1. CPU — normal triple cycle (baseline)
// 2. H2D — data transfer RAM -> GPU memory (PCIe)
// 3. naive — simplest GPU kernel (all reads from global memory)
// 4. tiled — kernel optimized using shared memory
// 5. D2H — return result GPU -> RAM

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>

// Every CUDA function returns an error code, always check!
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA შეცდომა: %s (%s:%d)\n",                  \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

constexpr int TILE = 16;  // Block = 16x16 = 256 thread

// 1. CPU version: C[i][j] = Σ A[i][k] * B[k][j]
// Matrices are stored in a single array in row major order: M[i][j] == M[i*N + j]

void matmul_cpu(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k)
                sum += A[i * N + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

// 2. Naive GPU kernel: Each thread counts one element of C.
// __global__ = A function that runs on the GPU and is called from the CPU.

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    // Which element am I working on?(Block number * Block size + My number in the block)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {  // Extra threads do nothing.
        float sum = 0.0f;
        for (int k = 0; k < N; ++k)
            sum += A[row * N + k] * B[k * N + col];  // 2N read from global memory
        C[row * N + col] = sum;
    }
}

// 3. Tiled kernel: The block loads A and B together in 16x16 "tiles"
// into fast shared memory, and each value is used 16 times
// instead of being read 16 times from slow global memory.

__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];  //Shared block memory(inside SM)
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        int aCol = t * TILE + tx;
        int bRow = t * TILE + ty;
        //Each thread loads one element from each tile.
        As[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        Bs[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k)
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < N && col < N)
        C[row * N + col] = sum;
}

// Compare the results(the order of addition of floats is different, so exact equality will not be obtained)
bool check(const std::vector<float>& ref, const std::vector<float>& got, int N) {
    for (int i = 0; i < N * N; ++i) {
        float diff = std::fabs(ref[i] - got[i]);
        if (diff > 1e-3f * std::fmax(1.0f, std::fabs(ref[i]))) {
            printf("  Error at index %d: CPU=%f GPU=%f\n", i, ref[i], got[i]);
            return false;
        }
    }
    return true;
}

double gflops(int N, double ms) { return 2.0 * N * N * N / (ms * 1e6); }

int main(int argc, char** argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    size_t bytes = (size_t)N * N * sizeof(float);
    printf("Matrix size: %d x %d  (%.1f MB each)\n\n", N, N, bytes / 1e6);

    // GPU information
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s | SMs: %d | Compute Capability: %d.%d\n\n",
        prop.name, prop.multiProcessorCount, prop.major, prop.minor);

    // Host(CPU) memory
    std::vector<float> hA(N * N), hB(N * N), hC_cpu(N * N), hC_gpu(N * N);
    srand(42);
    for (int i = 0; i < N * N; ++i) {
        hA[i] = rand() / (float)RAND_MAX;
        hB[i] = rand() / (float)RAND_MAX;
    }

    // CPU 
    auto t0 = std::chrono::high_resolution_clock::now();
    matmul_cpu(hA.data(), hB.data(), hC_cpu.data(), N);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // GPU preparation
    CUDA_CHECK(cudaFree(0));  //Initialize the CUDA context so that it is not included in the measurement

    float* dA, * dB, * dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float ms;

    // H2D: from RAM into GPU 
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float h2d_ms = ms;

    // grid/block configuration: enough 16x16 blocks to cover the entire matrix
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    // Naive kernel
    matmul_naive << <grid, block >> > (dA, dB, dC, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(start));
    matmul_naive << <grid, block >> > (dA, dB, dC, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float naive_ms = ms;
    CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC, bytes, cudaMemcpyDeviceToHost));
    bool naive_ok = check(hC_cpu, hC_gpu, N);

    // Tiled kernel
    matmul_tiled << <grid, block >> > (dA, dB, dC, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(start));
    matmul_tiled << <grid, block >> > (dA, dB, dC, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float tiled_ms = ms;

    // D2H: from GPU into RAM 
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(hC_gpu.data(), dC, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    float d2h_ms = ms;
    bool tiled_ok = check(hC_cpu, hC_gpu, N);

    // Results
    printf("%-22s %12s %12s %10s\n", "Stage", "Time (ms)", "GFLOPS", "True?");
    printf("%-22s %12.3f %12.2f %10s\n", "CPU", cpu_ms, gflops(N, cpu_ms), "-");
    printf("%-22s %12.3f %12s %10s\n", "H2D (RAM->GPU)", h2d_ms, "-", "-");
    printf("%-22s %12.3f %12.2f %10s\n", "GPU naive", naive_ms, gflops(N, naive_ms), naive_ok ? "Yes" : "No");
    printf("%-22s %12.3f %12.2f %10s\n", "GPU tiled", tiled_ms, gflops(N, tiled_ms), tiled_ok ? "Yes" : "No");
    printf("%-22s %12.3f %12s %10s\n", "D2H (GPU->RAM)", d2h_ms, "-", "-");

    printf("\nAcceleration with CPU (only kernel):        naive %.1fx | tiled %.1fx\n",
        cpu_ms / naive_ms, cpu_ms / tiled_ms);
    printf("Acceleration with CPU (kernel + transmissions):  tiled %.1fx\n",
        cpu_ms / (h2d_ms + tiled_ms + d2h_ms));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}