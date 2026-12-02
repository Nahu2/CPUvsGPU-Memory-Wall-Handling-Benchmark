## Build and Run

Windows CMD:
cd 'the project directory'

**CPU:**
```
cl /O2 /arch:AVX2 /openmp /EHsc vecadd.cpp
vecadd.exe
```

**GPU:**
```
nvcc -O3 -arch=native vecadd.cu -o vecadd_gpu.exe
vecadd_gpu.exe
```