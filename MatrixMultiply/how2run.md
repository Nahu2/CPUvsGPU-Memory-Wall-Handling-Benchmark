## Build and Run

Windows CMD:
cd 'the project directory'

**CPU:**

```
cl /O2 /arch:AVX2 /openmp /EHsc matrix_mult_cpu.cpp
matrix_mult_cpu.exe
```

**GPU:**

```
nvcc -O3 -arch=native matrix_mult_gpu.cu -o matrix_mult_gpu.exe
matrix_mult_gpu.exe
```
