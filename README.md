# CPU vs. GPU Memory Wall Handling Comparison

## Project Description

Compare and contrast the microarchitectural foundations of General-Purpose Central Processing Units (CPUs) and Graphics Processing Units (GPUs). Students will investigate how distinct design philosophies address the memory wall and execution bottlenecks specifically comparing CPU techniques (deep pipelines, out-of-order execution, speculative branch prediction, and multi-level caching) against GPU techniques (massive SIMD/SIMT parallelism, hardware multithreading, and high bandwidth memory).

## Research Questions

1. How do memory bandwidth and latency compare between the CPU and GPU?
2. How does a program's number of math operations per byte of memory decide which processor is faster?
3. How much do branches (`if` statements) slow down each processor?

## Benchmarks

Each benchmark runs on both the CPU and the GPU.

| Benchmark | What It Tests |
|---|---|
| Vector Add | Memory bandwidth |
| Matrix Multiply | Compute speed |
| Branch Test | Branch prediction vs. GPU divergence |

## Tools

- **CPU:** C++ with OpenMP, profiled with AMD uProf
- **GPU:** CUDA C++, profiled with Nsight Compute

## Expected Outcomes

- The GPU will have much higher memory bandwidth, while the CPU will have lower latency.
- The GPU's biggest advantage will be on matrix multiply.
- On vector add, the gap should roughly match the difference in memory bandwidth.
- Random branches will hurt the GPU more than the CPU.
