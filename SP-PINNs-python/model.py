"""One smooth global field shared by all local spectral blocks."""
import torch
from torch import nn
from torch.nn import functional as F


class SPNetwork(nn.Module):
    def __init__(self, dim, nparams, width=128, depth=5, eddy_scale=0.01,
                 learn_eddy=True, concentration=False, activation='tanh'):
        super().__init__()
        smooth = {'tanh': nn.Tanh, 'silu': nn.SiLU, 'gelu': nn.GELU, 'softplus': nn.Softplus}
        if activation not in smooth:
            raise ValueError(f'Unsupported smooth activation: {activation}')
        if dim < 1 or nparams < 0 or width < 1 or depth < 1:
            raise ValueError('Invalid network dimensions')
        if learn_eddy and eddy_scale <= 0:
            raise ValueError('A positive eddy_viscosity_scale is required')
        self.dim, self.learn_eddy, self.eddy_scale = dim, learn_eddy, eddy_scale
        self.concentration = concentration
        layers = [nn.Linear(dim+nparams, width), smooth[activation]()]
        for _ in range(depth-1):
            layers.extend([nn.Linear(width, width), smooth[activation]()])
        layers.append(nn.Linear(width, dim+2+int(concentration)))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, xyzn, beta):
        raw = self.net(torch.cat([xyzn, beta], dim=-1))
        velocity, pressure = raw[:, :self.dim], raw[:, self.dim:self.dim+1]
        viscosity = (self.eddy_scale * F.softplus(raw[:, self.dim+1:self.dim+2]-2.0)
                     if self.learn_eddy else torch.zeros_like(pressure))
        values = [velocity, pressure, viscosity]
        if self.concentration:
            values.append(raw[:, self.dim+2:self.dim+3])
        return torch.cat(values, dim=1)
