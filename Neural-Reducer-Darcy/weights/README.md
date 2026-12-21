# Frozen Darcy networks

The two models in this folder generate local basis responses. They receive permeability windows alone. Boundary pressures enter the variational solve through the prescribed coefficients and the known lift.

| File | Patch | Input | Learned response | Trainable parameters per model |
| --- | --- | --- | --- | ---: |
| boundary.npz | B, physical boundary | 10 × 10 | Interior of an 11 × 11 grid | 1,052,961 |
| interior.npz | C, interior | 22 × 22 | 9 × 9 retained nodes | 1,052,961 |

Both models use 48 channels and five residual blocks. Each block combines a 3 × 3 convolution and a Fourier multiplier with frequency indices up to four per direction. The real transform uses 41 frequency pairs including the zero mode. Each network predicts a correction to a homogeneous response.

The training inputs were local two-phase and continuously graded material windows. Local numerical responses provided supervision. The interior model was further tuned for how well its additional mode spans the non-affine parts of local responses, using values and first differences. The two models remain frozen during the benchmark.

For the interior model the implementation projects out constant and linear components, normalizes the remaining column to length 0.6 and interpolates from indices 0, 2, 3, 4, 5, 6, 7, 8, 10 in each direction. For the boundary model the implementation restores the physical orientation and computes cubic Bézier edge values in FP64. It enforces prescribed wall data separately. See [the local-space construction](../docs/reproduction.md#local-space).

Each archive contains only numeric FP32 arrays. Besides the learned parameters, the arrays include the homogeneous response, Fourier transform and coordinate channels used at inference. Loading uses NumPy with pickle disabled and strict parameter matching in PyTorch.

| File | SHA-256 |
| --- | --- |
| boundary.npz | 348569f90fdc7d94109fba914ff5a402649688ccf115034fc32c1304345f7348 |
| interior.npz | c46a0e96192f12560ddea3ed5d2943dfe1e3ee6731584e02db17b16b54d83579 |
