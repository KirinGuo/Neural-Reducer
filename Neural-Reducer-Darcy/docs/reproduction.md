# Reproduction notes

## Equation and geometry

We solve $-\nabla\cdot(K\nabla p)=0$ on $[0,2]^2$ with pressure prescribed on all four walls. Each cell has a positive scalar permeability. The cell values are repeated under refinement, and the 41 pressure samples per wall are interpolated piecewise linearly. The benchmark uses 280 × 280 fine elements and a 31 × 31 array of overlapping patches. Each patch spans ten elements in each direction and starts nine elements after its neighbour.

### Local space

An interior patch uses a 22 × 22 material window, including a six-cell halo. A boundary patch uses its 10 × 10 material grid. The local pressure is represented by four coefficients. With local nodal coordinates centered at (5,5), let $X$ list the coordinates of the 121 nodes and $S$ the four sign pairs $(-1,-1),(1,-1),(1,1),(-1,1)$. The radius $r$ is 11 for an interior window and 5 for a boundary window. The basis is

$$
\Phi = \tfrac14\mathbf{1}_{121}\mathbf{1}_4^\mathsf{T}
      + \frac{X S^\mathsf{T}}{4r}
      + y z^\mathsf{T}, \qquad
z = \tfrac12(1,-1,1,-1)^\mathsf{T}.
$$

The vector $z$ is orthogonal to the constant and coordinate columns sampled at the four control points. Consequently, $\Phi [\mathbf{1}_4, r S]=[\mathbf{1}_{121}, X]$ for any predicted column $y$. This is a property of the approximation space. An affine pressure need not solve a heterogeneous Darcy problem.

The 841 interior patches use the interior FNO. The 120 exterior patches use the boundary FNO with rotations. A prescribed pressure trace replaces the local edge interpolation on a physical wall. The difference between the prescribed pressure and its endpoint interpolant is carried as a known lift. This preserves breakpoints inside an edge. The material variation in these three examples lies in the central square, so each exterior window has constant permeability.

### Assembly and solve

Each patch has an independent set of coefficients. The partition weights are bilinear on each element. The basis gradient in an overlap includes both terms in $\nabla(w_i N_a)=w_i\nabla N_a+N_a\nabla w_i$. A 3 × 3 Gauss rule integrates the products for each interacting pair of patches. The optional C++ code evaluates the same products as the NumPy implementation.

The 961 patches give 3,844 coefficients, including 244 with prescribed values. We transfer the constrained contributions to the right-hand side, retain identity rows for storage and solve for 3,600 free coefficients. The solver recomputes the basis, reduced matrix, factorization and returned field on every call. The diagnostic residual is computed on the **free reduced equations**. It measures how accurately the computed coefficients satisfy the reduced system.

The research implementation used a general sparse PARDISO factorization. This distribution exploits the regular patch ordering with a double-precision banded Cholesky solve in SciPy. It preserves the reduced equations and avoids an external solver installation. Differences in evaluation order and inference precision can affect the last digits.

## Optional C++ assembly

The built-in NumPy implementation is the default. To accelerate the local matrix products, compile the single source file on your own machine. Run the following commands from the repository root.

**Windows, x64 Native Tools Command Prompt for Visual Studio**

~~~bat
cl /nologo /O2 /EHsc /std:c++17 /openmp /LD nr_darcy\blocks.cpp /Fe:nr_darcy\nr_blocks.dll
~~~

**Linux, GCC with OpenMP**

~~~sh
g++ -std=c++17 -O3 -fPIC -shared -fopenmp nr_darcy/blocks.cpp -o nr_darcy/nr_blocks.so
~~~

**macOS, serial build**

~~~sh
clang++ -std=c++17 -O3 -dynamiclib nr_darcy/blocks.cpp -o nr_darcy/nr_blocks.dylib
~~~

Use the locally built library with either device. For the fast configuration on a CUDA machine, run

~~~sh
python run.py --device cuda --native --threads 8 --warmup 2 --repeat 5 --out results/fast
~~~

Set the environment variable NR_TEST_NATIVE to 1 before running the test suite to include a block-by-block comparison with NumPy. CUDA is the default for neural inference. Select the CPU device explicitly to run all stages on CPU. The CPU performs assembly and the reduced solve in both modes. The thread option controls the optional OpenMP kernel.

## Diagnostics and timing

Each case receives two warm-ups and five measured solves by default. The command reports the median wall time and saves every sample. Timing starts from the in-memory inputs and includes grid preparation, window extraction, transfers, inference, boundary treatment, assembly, factorization, solution and reconstruction on the host. When selected, CUDA inference is synchronized at the timing boundary. The GPU check, model and fixed geometry are initialized once, before timing. File I/O and optional diagnostics are outside the timer.

With the diagnostics flag, an additional NR solve checks the basis dimensions, affine reproduction, prescribed pressure and residual of the reduced system. The result is checked against the timed NR field.

| Output relative to the output folder | Meaning |
| --- | --- |
| summary.json | Configuration, timing samples in seconds and optional checks |
| case/pressure.npy | 281 × 281 NR pressure |

Each case folder is named continuous, saddle or contrast. Use a separate output directory for each configuration. Reusing a directory replaces files with the same names. Plotting uses the pressure files from all three cases.

### Local reproduction

Each column reports one Windows run with the same timing boundaries. The original benchmark and this distribution have different direct-solver implementations. For the second release run the archive was unpacked into a new directory and its extension rebuilt. Timings depend on the host, accelerator, BLAS implementation and software versions.

| Case | Original NR benchmark | Release run 1 | Release run 2 |
| --- | ---: | ---: | ---: |
| continuous | 26.17 ms | 24.19 ms | 29.01 ms |
| saddle | 26.24 ms | 20.49 ms | 29.33 ms |
| contrast | 25.63 ms | 19.70 ms | 28.85 ms |

Both release runs used an RTX 4090 with mixed BF16 inference, PyTorch 2.7.0 with CUDA 12.6, Python 3.11, NumPy 2.1.2 and SciPy 1.15.3. The optional kernel was compiled with MSVC and used eight threads. The CPU-only path was checked with Python 3.10, PyTorch 2.5.1, NumPy 2.0.1 and SciPy 1.15.3. The Linux and macOS compilation commands are provided for portability. The local build test used Windows.
