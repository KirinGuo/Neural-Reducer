# Neural Reducer for Darcy flow

A Neural Reducer (NR) constructs a small approximation space from local permeability maps. The pressure field follows from a single global variational solve. This repository contains the two trained networks and the complete online solver for the three four-wall Darcy benchmarks in Extended Data Fig. 2.

**3,600 free coefficients** determine the pressure at **78,961 fine-grid nodes**. The same frozen networks are used in every case.

![Permeability and NR pressure for three Darcy cases](docs/overview.png)

The rows show the continuous field and two binary fields. The pressure panels show the NR solution on the full grid. Each panel has its own scale.

## Quick start

Use a clean Python 3.11 environment and run the commands from the repository root. The default is CUDA inference. Each run writes the NR pressure fields under **results/** and the measured times to **results/summary.json**. The inputs and both trained models are included.

### GPU setup

Use a CUDA-capable NVIDIA GPU, a compatible NVIDIA driver and a CUDA-enabled build of PyTorch. First install the PyTorch build suited to your OS, GPU and driver using the [PyTorch installer guide](https://pytorch.org/get-started/locally/). Then run

~~~sh
python -m pip install -r requirements.txt
python run.py
~~~

The tested setup used an RTX 4090 and PyTorch 2.7.0 with CUDA 12.6 on Windows. The PyTorch install command for that setup is

~~~sh
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
~~~

Check GPU and driver visibility with **nvidia-smi**.

### CPU setup

On Windows or Linux, install CPU PyTorch and the project dependencies. If PyTorch is already installed and working, use the CPU switch directly.

~~~sh
python -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py --device cpu
~~~

On macOS, install the project requirements and use the CPU switch. If CUDA is unavailable, the default command exits with a diagnostic and setup instructions. Use **--device auto** to let the program fall back to CPU after reporting the reason.

The CPU handles assembly and the reduced solve in both modes. See [optional C++ assembly](docs/reproduction.md#optional-c-assembly) for the accelerated timing configuration.

## Benchmark cases

| Case | Central permeability | Wall data |
| --- | --- | --- |
| continuous | 2.142–4.600 | centered |
| saddle | 2 and 4 | saddle |
| contrast | 3 and 12 | centered |

Each material grid has 40 × 40 cells. NR subdivides each cell into 7 × 7 elements. See [inputs and provenance](data/README.md) and [the numerical and timing protocol](docs/reproduction.md).

## Use NR with your own data

~~~python
from nr_darcy import NeuralReducer, load_case

nr = NeuralReducer(device="cpu")
k, walls = load_case("saddle")
p, checks = nr.solve(k, walls, diagnostics=True)
print(p.shape, checks)
~~~

Pass a positive 40 × 40 permeability array indexed by **[y, x]** and a 4 × 41 pressure array in **bottom, top, left, right** order. Row zero is the bottom of the square. Adjacent walls must agree at the corners. The solver returns a 281 × 281 NumPy array. For example, change the wall values and call the same solver again to study a new loading condition.

## Test and plot

~~~sh
python -m unittest discover -s tests -v
python -m pip install matplotlib
python tools/plot.py --results results --output results/overview.png
~~~

Run all three cases with either device before plotting. The tests check the partition of unity, affine pressure recovery, reduced residuals and superposition for a separate heterogeneous field.

## Repository guide

| Path | Contents |
| --- | --- |
| [nr_darcy/network.py](nr_darcy/network.py) | Fourier neural operator and frozen-weight loading |
| [nr_darcy/basis.py](nr_darcy/basis.py) | Local responses, rotations, affine completion and prescribed pressures |
| [nr_darcy/assembly.py](nr_darcy/assembly.py) | Weighted weak form, direct reduced solve and reconstruction |
| [nr_darcy/blocks.cpp](nr_darcy/blocks.cpp) | Optional parallel implementation of the local matrix products |
| [weights](weights/README.md) | Interior and boundary FNO weights, architecture and scope |
| [data](data/README.md) | Input CSV files and reproducible transformations |
| [docs/reproduction.md](docs/reproduction.md) | Implementation, timing protocol, commands and output formats |

## Scope and attribution

The release covers NR inference and online solution for this benchmark. Training datasets, retraining code and other solvers are outside its scope. The continuous permeability and two pressure traces are adapted from the public [Darcy benchmark of Ouyang et al.](https://doi.org/10.1038/s43588-026-00974-2). The transformed inputs are documented in [data/README.md](data/README.md).

Distributed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for data attribution.
