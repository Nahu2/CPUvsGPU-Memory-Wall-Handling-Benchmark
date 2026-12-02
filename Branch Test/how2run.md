## Build and Run

Windows CMD:
cd 'the project directory'

**CPU:**
```
cl /O2 /arch:AVX2 /openmp /EHsc branch_cpu.cpp
branch_cpu.exe
```

**GPU:**
```
nvcc -O3 -arch=native branch_gpu.cu -o branch_gpu.exe
branch_gpu.exe
```