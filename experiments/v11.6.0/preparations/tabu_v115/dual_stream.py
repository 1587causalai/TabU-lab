"""Optional volume-preserving map for complete 128-dimensional value codes."""
import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm

from .round import WIDTH


def _coupling_net():
    half = WIDTH // 2
    left = nn.Linear(half, half, bias=False, dtype=torch.float32)
    right = nn.Linear(half, half, bias=False, dtype=torch.float32)
    for layer in (left, right):
        nn.init.orthogonal_(layer.weight)
        spectral_norm(layer)
    return nn.Sequential(left, nn.Tanh(), right)


class CouplingBlock(nn.Module):
    def __init__(self):
        super().__init__()
        rotation, _ = torch.linalg.qr(torch.randn(WIDTH, WIDTH, dtype=torch.float32))
        self.register_buffer("rotation", rotation)
        self.f = _coupling_net()
        self.g = _coupling_net()
        self.alpha_f = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.alpha_g = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, x):
        u1, u2 = (x @ self.rotation.T).chunk(2, dim=-1)
        v1 = u1 + (0.5 * self.alpha_f.tanh()) * self.f(u2)
        v2 = u2 + (0.5 * self.alpha_g.tanh()) * self.g(v1)
        return torch.cat((v1, v2), dim=-1) @ self.rotation

    def inverse(self, y):
        v1, v2 = (y @ self.rotation.T).chunk(2, dim=-1)
        u2 = v2 - (0.5 * self.alpha_g.tanh()) * self.g(v1)
        u1 = v1 - (0.5 * self.alpha_f.tanh()) * self.f(u2)
        return torch.cat((u1, u2), dim=-1) @ self.rotation


class DualStream(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([CouplingBlock(), CouplingBlock()])

    def forward(self, x):
        h = x.float()
        for block in self.blocks:
            h = block(h)
        return h.to(x.dtype)

    def inverse(self, y):
        h = y.float()
        for block in reversed(self.blocks):
            h = block.inverse(h)
        return h.to(y.dtype)
