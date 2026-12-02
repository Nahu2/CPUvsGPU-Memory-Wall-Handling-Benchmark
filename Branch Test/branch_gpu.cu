// Run:
//   branch_gpu.exe        (tries reps = 4, 16, 64, 256)
//   branch_gpu.exe 16     (only reps = 16)

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

const int N = 1 << 24;
const int RUNS = 10;     // timed runs per case (we report the median)

// One thread per number. Same math as the CPU version.
__global__ void branch_kernel(const int* x, float* out, int n, int reps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float y = (float)x[i];
    if (x[i] < 50) {
        for (int r = 0; r < reps; r++) y = y * 0.9f + 1.0f;     // path A
    } else {
        for (int r = 0; r < reps; r++) y = (y + 3.0f) * 0.5f;   // path B
    }
    out[i] = y;
}

// Each run: copy-in, kernel, copy-out, timed with 4 events.
// 2 warm-up runs (k < 0), then RUNS timed runs. Returns the median KERNEL time in ms.
// (Copies are the same size for sorted and random, so only the kernel matters here.)
float time_kernel(const int* hX, float* hOut, int* dX, float* dOut, int reps) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventCreate(&e2); cudaEventCreate(&e3);

    std::vector<float> tk(RUNS);
    for (int k = -2; k < RUNS; k++) {
        cudaEventRecord(e0);
        cudaMemcpy(dX, hX, N * sizeof(int), cudaMemcpyHostToDevice);
        cudaEventRecord(e1);
        branch_kernel<<<blocks, threads>>>(dX, dOut, N, reps);
        cudaEventRecord(e2);
        cudaMemcpy(hOut, dOut, N * sizeof(float), cudaMemcpyDeviceToHost);
        cudaEventRecord(e3);
        cudaEventSynchronize(e3);
        if (k >= 0) cudaEventElapsedTime(&tk[k], e1, e2);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        exit(1);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaEventDestroy(e2); cudaEventDestroy(e3);

    std::sort(tk.begin(), tk.end());
    return (tk[RUNS / 2 - 1] + tk[RUNS / 2]) / 2.0f;
}

int main(int argc, char** argv) {
    // One array of random numbers 0-99, plus a sorted copy (same seed as the CPU test).
    std::vector<int> randomX(N), sortedX(N);
    std::vector<float> out(N);
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(0, 99);
    for (int i = 0; i < N; i++) randomX[i] = dist(gen);
    sortedX = randomX;
    std::sort(sortedX.begin(), sortedX.end());

    int* dX;
    float* dOut;
    cudaMalloc(&dX, N * sizeof(int));
    cudaMalloc(&dOut, N * sizeof(float));

    std::vector<int> repsList = {4, 16, 64, 256};
    if (argc > 1) repsList = {atoi(argv[1])};

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s\n", prop.name);
    printf("reps, sorted_ms, random_ms, slowdown\n");
    for (int reps : repsList) {
        float ts = time_kernel(sortedX.data(), out.data(), dX, dOut, reps);
        float tr = time_kernel(randomX.data(), out.data(), dX, dOut, reps);
        printf("%d, %.3f, %.3f, %.2fx\n", reps, ts, tr, tr / ts);
    }
    printf("check value: %f\n", out[N / 2]);

    cudaFree(dX);
    cudaFree(dOut);
    return 0;
}
