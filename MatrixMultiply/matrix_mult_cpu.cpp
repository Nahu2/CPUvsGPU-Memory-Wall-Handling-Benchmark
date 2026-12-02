#include <omp.h>
#include <vector>
#include <iostream>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cmath>

using namespace std;

// CPU matrix multiplication with OpenMP
// Loop order i-k-j: the inner loop walks B and C row by row (in order in memory),
// which uses the cache well and lets the compiler use AVX2.
void cpuMultiply(const vector<float>& A, const vector<float>& B,
                 vector<float>& C, int N)
{
    #pragma omp parallel for
    for (int i = 0; i < N; i++)
    {
        float* c = &C[(size_t)i * N];
        for (int j = 0; j < N; j++)
            c[j] = 0;

        for (int k = 0; k < N; k++)
        {
            float a = A[(size_t)i * N + k];
            const float* b = &B[(size_t)k * N];
            for (int j = 0; j < N; j++)
                c[j] += a * b[j];
        }
    }
}

int main()
{
    int sizes[] = {256, 512, 1024, 2048};
    const int RUNS = 10;

    cout << "Threads: " << omp_get_max_threads() << endl;
    cout << "N,time_ms,GFLOPs" << endl;

    for (int N : sizes)
    {
        // Fill A and B with random values (same seed and order as the GPU version)
        srand(42);
        vector<float> A((size_t)N * N), B((size_t)N * N), C((size_t)N * N);
        for (size_t i = 0; i < A.size(); i++)
        {
            A[i] = rand() / (float)RAND_MAX;
            B[i] = rand() / (float)RAND_MAX;
        }

        // Warm-up run (not timed)
        cpuMultiply(A, B, C, N);

        // Timed runs, keep the median
        vector<float> times;
        for (int r = 0; r < RUNS; r++)
        {
            auto start = chrono::high_resolution_clock::now();
            cpuMultiply(A, B, C, N);
            auto end = chrono::high_resolution_clock::now();
            times.push_back(chrono::duration<float, milli>(end - start).count());
        }
        sort(times.begin(), times.end());
        float timeMed = times[RUNS / 2];

        // Quick correctness check: compare one element to a simple calculation
        float check = 0;
        for (int k = 0; k < N; k++)
            check += A[k] * B[(size_t)k * N];
        if (fabs(check - C[0]) > 1e-2f * fabs(check))
            cerr << "Warning: result mismatch at N=" << N << endl;

        // Matrix multiply does 2*N^3 math operations
        double gflops = 2.0 * N * N * N / (timeMed / 1000.0) / 1e9;

        cout << N << "," << timeMed << "," << gflops << endl;
    }

    return 0;
}
