# Software Setup (Windows)

Software needed to build and run the CPU and GPU benchmarks.

## Required

| Software | Needed For | Notes |
|---|---|---|
| Visual Studio Build Tools | CPU and GPU programs | Select the **"Desktop development with C++"** workload. Includes the MSVC compiler (`cl`) and OpenMP. |
| NVIDIA GPU driver | GPU program | Latest driver for your NVIDIA GPU. |
| CUDA Toolkit | GPU program | Includes the `nvcc` compiler. Install after Visual Studio Build Tools. |

## Optional (Profiling)

| Software | Needed For | Notes |
|---|---|---|
| NVIDIA Nsight Compute | GPU profiling | Comes with the CUDA Toolkit. Enable GPU counter access in the NVIDIA Control Panel. |
| AMD uProf | CPU profiling | For AMD CPUs. |

## Check the Install

Open the **"x64 Native Tools Command Prompt for VS"** and run:

```
cl
nvcc --version
nvidia-smi
```

Each command should print version information without errors.