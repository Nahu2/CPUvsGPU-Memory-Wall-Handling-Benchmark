#include <cuda_runtime.h>
#include <vector>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <cstdlib>

using namespace std;

// CUDA matrix multiplication kernel
__global__ void matrixMultiply(float* A, float* B, float* C, int N)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N)
    {
        float sum = 0;

        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];

        C[row * N + col] = sum;
    }
}

// Run matrix multiplication on the GPU
bool gpuMultiply(const vector<float>& A, const vector<float>& B,
                 vector<float>& C, int N,
                 float& kernelTime, float& totalTime)
{
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    cudaEvent_t start, stop;

    // Declared up here so the "goto error" jumps don't skip over them
    size_t bytes = (size_t)N * N * sizeof(float);
    dim3 threads(16, 16);
    dim3 blocks((N + 15) / 16, (N + 15) / 16);
    chrono::high_resolution_clock::time_point totalStart, totalEnd;

    totalStart = chrono::high_resolution_clock::now();

    // Allocate GPU memory
    if (cudaMalloc(&d_A, bytes) != cudaSuccess ||
        cudaMalloc(&d_B, bytes) != cudaSuccess ||
        cudaMalloc(&d_C, bytes) != cudaSuccess)
    {
        cerr << "GPU memory allocation failed." << endl;
        goto error;
    }

    // Copy matrices to GPU
    if (cudaMemcpy(d_A, A.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_B, B.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
    {
        cerr << "Memory copy to GPU failed." << endl;
        goto error;
    }

    if (cudaEventCreate(&start) != cudaSuccess ||
        cudaEventCreate(&stop) != cudaSuccess)
    {
        cerr << "CUDA event creation failed." << endl;
        goto error;
    }

    // Measure kernel execution time
    cudaEventRecord(start);

    matrixMultiply<<<blocks, threads>>>(d_A, d_B, d_C, N);

    if (cudaGetLastError() != cudaSuccess ||
        cudaEventRecord(stop) != cudaSuccess ||
        cudaEventSynchronize(stop) != cudaSuccess)
    {
        cerr << "CUDA kernel execution failed." << endl;
        goto error;
    }

    cudaEventElapsedTime(&kernelTime, start, stop);

    // Copy result back to CPU
    if (cudaMemcpy(C.data(), d_C, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
    {
        cerr << "Memory copy from GPU failed." << endl;
        goto error;
    }

    totalEnd = chrono::high_resolution_clock::now();

    totalTime =
        chrono::duration<float, milli>(totalEnd - totalStart).count();

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return true;

error:
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return false;
}

int main()
{
    int sizes[] = {256, 512, 1024, 2048};
    const int RUNS = 10;

    cout << "N,kernel_ms,total_ms,GFLOPs" << endl;

    for (int N : sizes)
    {
        // Fill A and B with random values (fixed seed so runs match the CPU version)
        srand(42);
        vector<float> A((size_t)N * N), B((size_t)N * N), C((size_t)N * N);
        for (size_t i = 0; i < A.size(); i++)
        {
            A[i] = rand() / (float)RAND_MAX;
            B[i] = rand() / (float)RAND_MAX;
        }

        float kernelTime = 0, totalTime = 0;

        // Warm-up run (not timed)
        if (!gpuMultiply(A, B, C, N, kernelTime, totalTime))
            return 1;

        // Timed runs, keep the median
        vector<float> kernelTimes, totalTimes;
        for (int r = 0; r < RUNS; r++)
        {
            if (!gpuMultiply(A, B, C, N, kernelTime, totalTime))
                return 1;
            kernelTimes.push_back(kernelTime);
            totalTimes.push_back(totalTime);
        }
        sort(kernelTimes.begin(), kernelTimes.end());
        sort(totalTimes.begin(), totalTimes.end());
        float kernelMed = kernelTimes[RUNS / 2];
        float totalMed = totalTimes[RUNS / 2];

        // Quick correctness check: compare one element to a CPU calculation
        float check = 0;
        for (int k = 0; k < N; k++)
            check += A[k] * B[(size_t)k * N];
        if (abs(check - C[0]) > 1e-2f * abs(check))
            cerr << "Warning: result mismatch at N=" << N << endl;

        // Matrix multiply does 2*N^3 math operations
        double gflops = 2.0 * N * N * N / (kernelMed / 1000.0) / 1e9;

        cout << N << "," << kernelMed << "," << totalMed << "," << gflops << endl;
    }

    return 0;
}
