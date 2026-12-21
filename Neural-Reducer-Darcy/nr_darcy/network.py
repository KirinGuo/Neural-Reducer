"""Inference for the two frozen scalar Fourier neural operators."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


class FourierBlock(nn.Module):
    """Apply complex spectral weights as pairs of real matrices."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.empty(41, 2, 48, 48))
        self.local = nn.Conv2d(48, 48, 3, padding=1)
        self.norm = nn.GroupNorm(4, 48)

    def forward(self, x, transform):
        n, c, h, w = x.shape
        coeff = transform @ x.flatten(2).transpose(1, 2)
        coeff = coeff.reshape(n, -1, 2 * c).transpose(0, 1)
        r, i = self.w.unbind(1)
        multiplier = torch.cat((torch.cat((r, i), -1), torch.cat((-i, r), -1)), 1)
        modes = torch.bmm(coeff, multiplier).transpose(0, 1).reshape(n, -1, c)
        spectral = (transform.T @ modes).view(n, h, w, c).permute(0, 3, 1, 2)
        return x + F.silu(self.norm(self.local(x) + spectral))


class ScalarFNO(nn.Module):
    """Return one local response per window in [batch, y, x] order.

    The state includes the real Fourier transform, coordinate channels and
    homogeneous template. The boundary trace is imposed in double precision
    after rotation back to the physical patch orientation.
    """

    def __init__(self, kind, device):
        super().__init__()
        if kind not in ("interior", "boundary"):
            raise ValueError("Expected 'interior' or 'boundary'")
        self.interior = kind == "interior"
        side = 9 if self.interior else 11
        self.register_buffer("hom", torch.empty(1, side, side, 1))
        self.register_buffer("p", torch.empty(82, 121))
        self.register_buffer("xy", torch.empty(1, 6, 11, 11))
        self.lift = nn.Conv2d(14, 48, 1)
        self.blocks = nn.ModuleList(FourierBlock() for _ in range(5))
        self.head = nn.Sequential(nn.Conv2d(48, 64, 1), nn.SiLU(), nn.Conv2d(64, 1, 1))
        with np.load(WEIGHTS / f"{kind}.npz", allow_pickle=False) as arrays:
            self.load_state_dict({k: torch.from_numpy(arrays[k]) for k in arrays}, strict=True)
        self.to(device, memory_format=torch.channels_last).eval()

    def forward(self, a):
        z = a.clamp_min(1e-12).log()
        z = z - z.mean((1, 2), keepdim=True)
        amp = (z.square().mean((1, 2), keepdim=True) + 1e-12).sqrt()
        z = z / (amp + 0.3)
        local = torch.stack((z, torch.tanh(z)), 1)
        if self.interior:
            local = F.pixel_unshuffle(local, 2)
        else:
            v = F.pad(local, (1, 1, 1, 1), mode="replicate")
            local = torch.cat((v[:, :, :-1, :-1], v[:, :, 1:, :-1],
                               v[:, :, :-1, 1:], v[:, :, 1:, 1:]), 1)
        x = torch.cat((local, self.xy.expand(len(a), -1, -1, -1)), 1)
        x = self.lift(x.contiguous(memory_format=torch.channels_last))
        for layer in self.blocks:
            x = layer(x, self.p)
        y = self.head(x).permute(0, 2, 3, 1).float()
        if self.interior:
            y = y[:, 1:-1, 1:-1]
        scale = (amp / (amp + 0.35)).unsqueeze(-1)
        return (self.hom + y * (0.09 if self.interior else 0.17) * scale)[..., 0]


class Predictor:
    def __init__(self, device):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Supported devices are cpu and cuda")
        self.mixed = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.models = {k: ScalarFNO(k, self.device) for k in ("interior", "boundary")}

    @torch.inference_mode()
    def __call__(self, windows, kind):
        a = torch.as_tensor(np.ascontiguousarray(windows, dtype=np.float32), device=self.device)
        batch_size = 1024 if self.device.type == "cuda" else 96
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.mixed):
            values = torch.cat([self.models[kind](b) for b in a.split(batch_size)])
        return values.float().cpu().numpy().astype(np.float64)
