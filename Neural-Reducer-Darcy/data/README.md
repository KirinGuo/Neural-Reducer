# Darcy inputs

Each case uses two headerless CSV files on the square [0, 2] × [0, 2].

* `<case>_K.csv` stores cell permeability on a 40 × 40 grid. Rows run from bottom to top (increasing y), columns from left to right (increasing x). The central 20 × 20 cells cover [0.5, 1.5] × [0.5, 1.5]. All other cells have permeability 1.
* `<case>_walls.csv` gives prescribed pressures in four rows, in the order **bottom, top, left, right**. Each row contains 41 equally spaced samples, including both endpoints. Horizontal edges run left to right and vertical edges run bottom to top. On finer grids, interpolate pressure linearly between samples and subdivide cells without changing their permeability.

| Case | Central permeability | Boundary pressure |
| --- | --- | --- |
| `continuous` | Reshaped from `K_field.npz` | Centered four-wall data |
| `saddle` | 2 or 4 | Samples of 1.6 [(x − 1)² − (y − 1)²] |
| `contrast` | 3 or 12 | Same as `continuous` |

## Sources and transformations

The continuous permeability and the two vertical pressure traces come from the [Darcy data](https://github.com/lu-group/noem/tree/35d69741627427e96e37d18e506ef420e25e4be1/darcy_flow/linear_permeability) of [Ouyang, Shin, Liu and Lu (2026)](https://doi.org/10.1038/s43588-026-00974-2). The upstream repository includes an [Apache 2.0 license](https://github.com/lu-group/noem/blob/35d69741627427e96e37d18e506ef420e25e4be1/LICENSE.txt). See also the project [NOTICE](../NOTICE).

| Original file at commit `35d69741627427e96e37d18e506ef420e25e4be1` | SHA-256 of the original archive |
| --- | --- |
| [K_field.npz](https://raw.githubusercontent.com/lu-group/noem/35d69741627427e96e37d18e506ef420e25e4be1/darcy_flow/linear_permeability/K_field.npz) | `2708c5596ce8ef0a508e7283e221afe160851bbdc90941d7361fb94d560bdf77` |
| [T_BC.npz](https://raw.githubusercontent.com/lu-group/noem/35d69741627427e96e37d18e506ef420e25e4be1/darcy_flow/linear_permeability/T_BC.npz) | `6cc1b28ea8f2fb6b03a3a36a9897c82e5c6d883af7f1a39d3c80824f2cbcfbcf` |

**Continuous permeability.** Reshape the 400 entries of `K` in row-major order and insert the result into the zero-based slice `[10:30, 10:30]`.

**Centered four-wall data.** The first 41 entries of `T_BC` specify the left edge and the remaining 41 specify the right edge. Linearly interpolate the two bottom endpoints and the two top endpoints to prescribe the horizontal edges. Compute the mean over all 160 distinct boundary nodes, counting each corner once. Subtract this single value (approximately 3.0092106059879726) from every pressure sample. The shift preserves all pressure differences.

**Two-phase permeability.** Both two-phase cases use the same generated pattern. For the 20 cell centers on each axis of the central unit square, form a covariance matrix with entries `exp(-0.5 * (distance / 0.3)**2)`. Add `1e-12` to the diagonal and take the lower Cholesky factor `L`. Draw a 20 × 20 standard normal matrix `Z` with NumPy's PCG64 generator seeded with `20261212`. Assign the higher permeability to the 335 cells where `L @ Z @ L.T` is positive and the lower permeability to the remaining 65. The saddle case uses only generated inputs.

## Optional offline check

The CSV files are ready to use. To verify their provenance, put the two original archives in one directory and run the following command from the project root with NumPy installed.

```sh
python tools/check_inputs.py /path/to/original/archives
```

The [checker](../tools/check_inputs.py) verifies both SHA-256 digests before loading the arrays, reconstructs all six tables in memory and reports the maximum absolute difference for each. It exits with a nonzero status on a hash or shape mismatch, a nonfinite value or an absolute difference above `5e-14`. It reads local files only.
