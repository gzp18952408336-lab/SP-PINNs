"""Analytic spectral checks including the repaired Fourier truncation."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics import modal_ntk
from model import SPNetwork
from spectral import LocalSpectral
from train import residual_and_loss


def config():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / 'config_demo.yaml').read_text(encoding='utf-8'))


def test_chebyshev_projection_tail_and_gradient():
    x = torch.linspace(-1, 1, 81, dtype=torch.float64)[:, None]
    spectral = LocalSpectral(x, 'chebyshev', 5, ridge=0, min_modes=1)
    value = 1 + 0.2 * (2 * x**2 - 1)
    assert spectral.truncate_by_energy(value, 1e-12, 1) == 3
    torch.testing.assert_close(spectral.reconstruct(value), value, rtol=0, atol=1e-13)
    torch.testing.assert_close(spectral.gradient(value)[:, 0, 0], 0.8*x[:, 0], rtol=0, atol=1e-13)


def test_complete_fourier_second_derivative():
    x = torch.linspace(-1, 1, 129, dtype=torch.float64)[:, None]
    spectral = LocalSpectral(x, 'fourier', 2, ridge=0, min_modes=1)
    value = torch.cos(2*torch.pi*x)
    laplace = spectral.viscous_flux_divergence(torch.ones(len(x), dtype=x.dtype), spectral.gradient(value))
    torch.testing.assert_close(laplace, -(2*torch.pi)**2*value, rtol=0, atol=1e-11)


def test_truncated_fourier_diffusion_preserves_retained_mode():
    x = torch.linspace(-1, 1, 129, dtype=torch.float64)[:, None]
    spectral = LocalSpectral(x, 'fourier', 2, ridge=0, min_modes=1)
    value = torch.cos(2*torch.pi*x)
    spectral.truncate_by_energy(value, 1e-12, 1)
    laplace = spectral.viscous_flux_divergence(torch.ones(len(x), dtype=x.dtype), spectral.gradient(value))
    torch.testing.assert_close(laplace, -(2*torch.pi)**2*value, rtol=0, atol=1e-10)


def make_block():
    a = torch.linspace(-1, 1, 5, dtype=torch.float64)
    points = torch.cartesian_prod(a, a, a)
    spectral = LocalSpectral(points, 'chebyshev', 2, ridge=1e-12, min_modes=8)
    return SimpleNamespace(spectral=spectral, model_in=points, beta=torch.empty((len(points), 0), dtype=points.dtype),
                           sdf=torch.linspace(0, 0.5, len(points), dtype=points.dtype), sigma=0.1, delta_bl=0.1)


def test_three_dimensional_variable_viscosity_flux():
    block = make_block()
    x, y, z = block.model_in.T
    field = torch.stack((x*x+y*y+z*z, x*y, y*z), dim=1)
    diffusivity = 1 + 0.1*x
    actual = block.spectral.viscous_flux_divergence(diffusivity, block.spectral.gradient(field))
    target = torch.stack((6+0.8*x, 0.1*y, torch.zeros_like(x)), dim=1)
    torch.testing.assert_close(actual, target, rtol=0, atol=1e-8)


def test_mask_weights_and_residual_parameter_gradient():
    block = make_block()
    net = SPNetwork(3, 0, width=8, depth=1).double()
    cfg = config()
    phy, reg, info = residual_and_loss(block, net, cfg, Re=100)
    assert info['modal_count'] == block.spectral.n_modes
    assert torch.isfinite(phy+reg)
    mask = torch.exp(-block.sdf.square()/(2*block.sigma**2))
    assert mask[0] == 1 and torch.all(mask[:-1] >= mask[1:])
    value = net(block.model_in, block.beta)
    coeff = block.spectral.project(value)
    grad = block.spectral.gradient_from_coeff(coeff)
    projected = block.spectral.phi @ coeff
    velocity = projected[:, :3]
    eta = cfg['physics']['penalization_eta']
    chi = 0.5*(1-torch.tanh(block.sdf/eta))
    momentum = block.spectral.projected_convective(velocity, grad[:, :3])
    momentum -= block.spectral.viscous_flux_divergence(0.01+value[:, 4], grad[:, :3])
    momentum += grad[:, 3] + 0.01/eta*chi[:, None]*velocity
    residual = torch.cat((momentum, sum(grad[:, j, j] for j in range(3))[:, None]), dim=1)
    assert residual.shape == (len(block.sdf), 4)
    masked_coeff = block.spectral.project((1-mask[:, None])*residual)
    reference = block.spectral.sobolev_penalty(masked_coeff, cfg['spectral']['sobolev_gamma'])
    torch.testing.assert_close(reg, reference)
    assert block.spectral.weights.shape == (block.spectral.n_modes,)
    assert not block.spectral.weights.requires_grad
    (phy+reg).backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
    assert block.model_in.grad is None


def test_ema_is_modal_and_ntk_counts_complete_modal_rows():
    block = make_block()
    cfg = config()
    count = block.spectral.n_modes
    first = torch.ones((count, 4), dtype=torch.float64)
    second = torch.arange(1, count+1, dtype=torch.float64)[:, None].expand(-1, 4)
    block.spectral.update_weight(first, cfg['spectral'])
    previous = block.spectral.ema.clone()
    block.spectral.update_weight(second, cfg['spectral'])
    expected = cfg['spectral']['ema_decay']*previous + (1-cfg['spectral']['ema_decay'])*second.square().mean(1).add(1e-12).sqrt()
    torch.testing.assert_close(block.spectral.ema, expected)
    assert block.spectral.weights[0] > block.spectral.weights[-1]
    result = modal_ntk(block, SPNetwork(3, 0, width=4, depth=1).double(), 100, cfg, num_modes=2)
    assert result['num_residual_modes'] == 2
    assert result['num_residual_components'] == 8
    assert len(result['eigenvalues']) == 8
