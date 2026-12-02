#include <algorithm>
#include <cstdio>
#include <vector>

// One GPU thread adds one pair of numbers
__global__ void vecadd(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}

// Milliseconds between two CUDA events
float elapsed(cudaEvent_t a, cudaEvent_t b) {
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return (v[4] + v[5]) / 2;   // 10 runs -> average of the middle two
}

int main() {
    const int RUNS = 10;
    const int THREADS = 256;                 // threads per block

    FILE* csv = fopen("vecadd_gpu.csv", "w");
    fprintf(csv, "device,n,data_mb,kernel_ms,kernel_gbps,h2d_ms,d2h_ms,total_gbps\n");
    printf("%12s %10s %11s %11s %9s %9s %11s\n",
           "N", "Data(MB)", "Kernel(ms)", "Kernel GB/s", "H2D(ms)", "D2H(ms)", "Total GB/s");

    // 4 timestamps: before copy-in, after copy-in, after kernel, after copy-out
    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    for (int p = 12; p <= 27; p++) {         // same sizes as the CPU test
        int n = 1 << p;
        size_t size = n * sizeof(float);

        // Host (CPU) arrays: pinned memory makes copies as fast as possible
        float *hA, *hB, *hC;
        cudaMallocHost(&hA, size); cudaMallocHost(&hB, size); cudaMallocHost(&hC, size);
        for (int i = 0; i < n; i++) { hA[i] = 1.0f; hB[i] = 2.0f; }

        // Device (GPU) arrays
        float *dA, *dB, *dC;
        cudaMalloc(&dA, size); cudaMalloc(&dB, size); cudaMalloc(&dC, size);

        int blocks = (n + THREADS - 1) / THREADS;
        int reps = std::max(1, (1 << 26) / n);   // repeat small sizes so they take measurable time

        cudaMemcpy(dA, hA, size, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB, size, cudaMemcpyHostToDevice);
        for (int w = 0; w < 3; w++) vecadd<<<blocks, THREADS>>>(dA, dB, dC, n);
        cudaDeviceSynchronize();

        std::vector<float> h2d, kern, d2h;
        for (int r = 0; r < RUNS; r++) {
            cudaEventRecord(e0);
            cudaMemcpy(dA, hA, size, cudaMemcpyHostToDevice);    // copy A, B to GPU
            cudaMemcpy(dB, hB, size, cudaMemcpyHostToDevice);
            cudaEventRecord(e1);
            for (int k = 0; k < reps; k++) vecadd<<<blocks, THREADS>>>(dA, dB, dC, n);
            cudaEventRecord(e2);
            cudaMemcpy(hC, dC, size, cudaMemcpyDeviceToHost);    // copy C back
            cudaEventRecord(e3);
            cudaEventSynchronize(e3);

            h2d.push_back(elapsed(e0, e1));
            kern.push_back(elapsed(e1, e2) / reps);              // time for ONE vector add
            d2h.push_back(elapsed(e2, e3));
        }

        // Stop if CUDA reported an error or the answer is wrong
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }
        for (int i = 0; i < n; i++)
            if (hC[i] != 3.0f) { printf("WRONG RESULT at i=%d\n", i); return 1; }

        float k_ms = median(kern), h_ms = median(h2d), d_ms = median(d2h);
        double bytes  = 3.0 * size;                                  // read A, read B, write C
        double k_gbps = bytes / (k_ms * 1e-3) / 1e9;                 // GPU memory speed
        double t_gbps = bytes / ((h_ms + k_ms + d_ms) * 1e-3) / 1e9; // including copies

        printf("%12d %10.2f %11.5f %11.2f %9.4f %9.4f %11.2f\n",
               n, bytes / 1e6, k_ms, k_gbps, h_ms, d_ms, t_gbps);
        fprintf(csv, "GPU,%d,%.4f,%.6f,%.3f,%.6f,%.6f,%.3f\n",
                n, bytes / 1e6, k_ms, k_gbps, h_ms, d_ms, t_gbps);

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        cudaFreeHost(hA); cudaFreeHost(hB); cudaFreeHost(hC);
    }

    fclose(csv);
    printf("Saved vecadd_gpu.csv\n");
    return 0;
}
