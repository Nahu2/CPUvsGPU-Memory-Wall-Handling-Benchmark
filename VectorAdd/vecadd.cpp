#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include <omp.h>

// The kernel being measured: C[i] = A[i] + B[i], split across all CPU threads.
static void vecadd(const float* A, const float* B, float* C, int n) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2) ? v[m] : (v[m - 1] + v[m]) / 2.0;
}

int main() {
    const int MIN_POW = 12;          // 2^12 = 4K elements   (48 KB total, fits in L1/L2)
    const int MAX_POW = 27;          // 2^27 = 134M elements (1.6 GB total, far bigger than L3)
    const int WARMUP  = 3;           // untimed runs first
    const int RUNS    = 10;          // timed runs so we report the median
    const long long TARGET = 1LL << 26;  // small arrays are repeated so each run takes measurable time

    FILE* csv = fopen("vecadd_cpu.csv", "w");
    if (!csv) { printf("Could not open vecadd_cpu.csv\n"); return 1; }
    fprintf(csv, "device,n,data_mb,time_ms,gbps\n");

    printf("CPU vector add | OpenMP threads: %d\n", omp_get_max_threads());
    printf("%12s %12s %12s %10s\n", "N", "Data (MB)", "Time (ms)", "GB/s");

    for (int p = MIN_POW; p <= MAX_POW; p++) {
        int n = 1 << p;
        std::vector<float> A(n), B(n), C(n);

        // Fill arrays in parallel (also makes sure memory pages are allocated before timing)
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) { A[i] = 1.0f; B[i] = 2.0f; C[i] = 0.0f; }

        int reps = (int)std::max(1LL, TARGET / n);

        for (int w = 0; w < WARMUP; w++) vecadd(A.data(), B.data(), C.data(), n);

        std::vector<double> times;
        for (int r = 0; r < RUNS; r++) {
            auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < reps; k++) vecadd(A.data(), B.data(), C.data(), n);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            times.push_back(ms / reps);   // time for ONE vector add
        }

        // Check the answer
        for (int i = 0; i < n; i++) {
            if (C[i] != 3.0f) { printf("WRONG RESULT at i=%d\n", i); return 1; }
        }

        double t_ms   = median(times);
        double bytes  = 3.0 * n * sizeof(float);   // read A, read B, write C
        double gbps   = bytes / (t_ms * 1e-3) / 1e9;
        double dataMB = bytes / 1e6;

        printf("%12d %12.2f %12.5f %10.2f\n", n, dataMB, t_ms, gbps);
        fprintf(csv, "CPU,%d,%.4f,%.6f,%.3f\n", n, dataMB, t_ms, gbps);
    }

    fclose(csv);
    printf("Saved vecadd_cpu.csv\n");
    return 0;
}
