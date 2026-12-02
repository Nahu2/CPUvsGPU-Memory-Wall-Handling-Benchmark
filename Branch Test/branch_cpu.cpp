// Run:
//   branch_cpu.exe        (tries reps = 4, 16, 64, 256)
//   branch_cpu.exe 16     (only reps = 16)

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>

const int N = 1 << 24;
const int RUNS = 10;     // timed runs per case (we report the median)

// The test: if the number is below 50, do math A, otherwise do math B.
// reps = how much math is inside each path.
// A and B use different math so the compiler can't merge them into one
// branchless loop.
void branch_test(const int* x, float* out, int n, int reps) {
    #pragma omp parallel for schedule(static, 1024)
    for (int i = 0; i < n; i++) {
        float y = (float)x[i];
        if (x[i] < 50) {
            for (int r = 0; r < reps; r++) y = y * 0.9f + 1.0f;     // path A
        } else {
            for (int r = 0; r < reps; r++) y = (y + 3.0f) * 0.5f;   // path B
        }
        out[i] = y;
    }
}

// 2 warm-up runs, then RUNS timed runs. Returns the median time in ms.
double time_ms(const int* x, float* out, int reps) {
    for (int w = 0; w < 2; w++) branch_test(x, out, N, reps);

    std::vector<double> t(RUNS);
    for (int k = 0; k < RUNS; k++) {
        double start = omp_get_wtime();
        branch_test(x, out, N, reps);
        t[k] = (omp_get_wtime() - start) * 1000.0;
    }
    std::sort(t.begin(), t.end());
    return (t[RUNS / 2 - 1] + t[RUNS / 2]) / 2.0;
}

int main(int argc, char** argv) {
    // One array of random numbers 0-99, plus a sorted copy of the same numbers.
    std::vector<int> randomX(N), sortedX(N);
    std::vector<float> out(N);
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(0, 99);
    for (int i = 0; i < N; i++) randomX[i] = dist(gen);
    sortedX = randomX;
    std::sort(sortedX.begin(), sortedX.end());

    std::vector<int> repsList = {4, 16, 64, 256};
    if (argc > 1) repsList = {atoi(argv[1])};

    printf("CPU threads: %d\n", omp_get_max_threads());
    printf("reps, sorted_ms, random_ms, slowdown\n");
    for (int reps : repsList) {
        double ts = time_ms(sortedX.data(), out.data(), reps);
        double tr = time_ms(randomX.data(), out.data(), reps);
        printf("%d, %.3f, %.3f, %.2fx\n", reps, ts, tr, tr / ts);
    }
    printf("check value: %f\n", out[N / 2]);  // keeps the compiler from skipping the work
    return 0;
}
