"""Analytic checks of projection, derivative closure and Sobolev scaling."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectral import LocalSpectral


def grid(dim, count=17):
    axis = torch.linspace(-1, 1, count, dtype=torch.float64)
    return axis[:, None] if dim == 1 else torch.cartesian_prod(*[axis]*dim)


def trapezoid_weights(dim, count):
    weights = torch.ones(count, dtype=torch.float64)
    weights[[0, -1]] = 0.5
    if dim == 1:
        return weights
    return torch.cartesian_prod(*[weights]*dim).prod(1)


def test_fourier_energy_truncation_keeps_derivative_partners():
    points = grid(1, 129)
    spectral = LocalSpectral(points, 'fourier', 3, ridge=0, min_modes=1)
    value = torch.cos(2*torch.pi*points)
    assert spectral.truncate_by_energy(value, 1e-12, 1) == 5
    actual = spectral.viscous_flux_divergence(torch.ones(len(points)), spectral.gradient(value))
    torch.testing.assert_close(actual, -(2*torch.pi)**2*value, rtol=1e-11, atol=1e-11)


def test_three_dimensional_sample_cap_is_derivative_closed():
    points = grid(3, 7)
    spectral = LocalSpectral(points, 'fourier', 2, ridge=0, min_modes=1, oversampling=21)
    assert int(len(points)/21) == 16
    assert spectral.n_modes < 16
    assert spectral.n_modes in spectral.group_ends
    for mode in range(1, spectral.n_modes):
        value = spectral._full_phi[:, mode:mode+1]
        actual = spectral.viscous_flux_divergence(torch.ones(len(points)), spectral.gradient(value))
        expected = -spectral._full_mode_eigenvalues[mode]*value
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)


def test_three_dimensional_energy_truncation_preserves_laplacian():
    points = grid(3, 9)
    spectral = LocalSpectral(points, 'fourier', 2, ridge=0, min_modes=1)
    value = torch.cos(torch.pi*points).prod(1, keepdim=True)
    spectral.truncate_by_energy(value, 1e-12, 1)
    assert spectral.n_modes in spectral.group_ends
    actual = spectral.viscous_flux_divergence(torch.ones(len(points)), spectral.gradient(value))
    torch.testing.assert_close(actual, -3*torch.pi**2*value, rtol=1e-10, atol=1e-10)


def test_chebyshev_projection_and_variable_viscosity_flux():
    points = grid(3, 9)
    spectral = LocalSpectral(points, 'chebyshev', 3, ridge=0, min_modes=1)
    x, y, z = points.T
    values = torch.stack((x*x+y*y+z*z, x*y, y*z), 1)
    actual = spectral.viscous_flux_divergence(1+0.1*x, spectral.gradient(values))
    expected = torch.stack((6+0.8*x, 0.1*y, torch.zeros_like(x)), 1)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(spectral.reconstruct(values), values, rtol=1e-12, atol=1e-12)


def test_fourier_variable_viscosity_flux_in_resolved_product_space():
    points = grid(1, 129)
    spectral = LocalSpectral(points, 'fourier', 2, ridge=0, min_modes=1)
    x = points[:, 0]
    value = torch.cos(torch.pi*x)[:, None]
    viscosity = 1+0.1*torch.cos(torch.pi*x)
    actual = spectral.viscous_flux_divergence(viscosity, spectral.gradient(value))[:, 0]
    expected = -torch.pi**2*torch.cos(torch.pi*x)-0.1*torch.pi**2*torch.cos(2*torch.pi*x)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)


def test_global_derivatives_of_rotated_local_frame():
    local = grid(2, 17)
    angle = torch.tensor(0.4, dtype=torch.float64)
    frame = torch.stack((torch.stack((angle.cos(), angle.sin())),
                         torch.stack((-angle.sin(), angle.cos()))), 1)
    origin = torch.tensor((1.2, -0.3), dtype=torch.float64)
    points = local @ frame.T + origin
    spectral = LocalSpectral(points, 'chebyshev', 2, ridge=0, min_modes=1, frame=frame, origin=origin)
    value = local[:, :1]**2 + 0.5*local[:, 1:2]**2
    expected = torch.stack((2*local[:, 0], local[:, 1]), 1) @ frame.T
    torch.testing.assert_close(spectral.gradient(value)[:, 0], expected, rtol=1e-11, atol=1e-11)
    reconstructed, gradient = spectral.evaluate_at(points, spectral.project(value))
    torch.testing.assert_close(reconstructed, value, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(gradient[:, 0], expected, rtol=1e-11, atol=1e-11)


def test_positive_quadrature_defines_discrete_orthonormal_coefficients():
    points = grid(1, 81)
    weights = 0.3 + torch.exp(points[:, 0])
    spectral = LocalSpectral(points, 'chebyshev', 5, ridge=0, min_modes=1, quadrature_weights=weights)
    identity = torch.eye(spectral.n_modes, dtype=points.dtype)
    torch.testing.assert_close(spectral.discrete_mass, identity, rtol=1e-12, atol=1e-12)
    value = points**3-0.3*points
    coefficients = spectral.project(value)
    weighted_energy = (spectral.quadrature_weights[:, None]*value.square()).sum()
    torch.testing.assert_close(spectral.modal_energy(coefficients).sum(), weighted_energy)
    with pytest.raises(ValueError, match='positive'):
        LocalSpectral(points, 'chebyshev', 2, min_modes=1, quadrature_weights=-weights)


def test_chebyshev_sobolev_is_mass_plus_stiffness_at_gamma_one():
    points = grid(1, 65)
    spectral = LocalSpectral(points, 'chebyshev', 4, ridge=0, min_modes=1,
                             quadrature_weights=trapezoid_weights(1, 65))
    coefficient = torch.randn(spectral.n_modes, 2, dtype=points.dtype, requires_grad=True)
    metric = spectral.sobolev_factor(1).T @ spectral.sobolev_factor(1)
    torch.testing.assert_close(metric, spectral.discrete_mass+spectral.discrete_stiffness,
                               rtol=1e-10, atol=1e-10)
    assert torch.linalg.eigvalsh(metric).min() > 0
    assert torch.abs(metric-torch.diag(metric.diag())).max() > 1
    expected = torch.einsum('kc,kj,jc->', coefficient, metric, coefficient)
    torch.testing.assert_close(spectral.sobolev_penalty(coefficient, 1), expected)
    spectral.sobolev_penalty(coefficient, 0.5).backward()
    assert coefficient.grad is not None and torch.isfinite(coefficient.grad).all()


def test_fourier_sobolev_has_physical_pi_squared_and_block_scale():
    for half in (1.0, 0.5):
        points = half*grid(1, 129)
        spectral = LocalSpectral(points, 'fourier', 2, ridge=0, min_modes=1,
                                 quadrature_weights=trapezoid_weights(1, 129))
        expected = torch.tensor((0, torch.pi**2/half**2, torch.pi**2/half**2,
                                 4*torch.pi**2/half**2, 4*torch.pi**2/half**2), dtype=points.dtype)
        torch.testing.assert_close(spectral.eigenvalues, expected, rtol=1e-11, atol=1e-11)
        values = torch.cos(2*torch.pi*points/half)
        coefficient = spectral.project(values)
        energy = spectral.modal_energy(coefficient).sum()
        torch.testing.assert_close(spectral.sobolev_penalty(coefficient, 1),
                                   (1+4*torch.pi**2/half**2)*energy, rtol=1e-11, atol=1e-11)
        assert spectral.resolution_length == pytest.approx(half/(2*torch.pi))


def test_project_derivative_and_regularizer_keep_parameter_gradients():
    points = grid(2, 13)
    spectral = LocalSpectral(points, 'chebyshev', 3, min_modes=1)
    network = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)).double()
    value = network(points)
    coefficient = spectral.project(value)
    loss = spectral.gradient_from_coeff(coefficient).square().mean()
    loss += spectral.sobolev_penalty(coefficient, 0.5)/coefficient.numel()
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in network.parameters())
    assert sum(parameter.grad.square().sum() for parameter in network.parameters()) > 0
    assert points.grad is None


def test_operator_checkpoint_restores_truncation_projection_and_ema():
    points = grid(1, 65)
    spectral = LocalSpectral(points, 'fourier', 3, ridge=0, min_modes=1)
    value = torch.cos(2*torch.pi*points)
    spectral.truncate_by_energy(value, 1e-12, 1)
    cfg = dict(ema_decay=0.9, adaptive_gamma=0.5, spectral_weight_clip=[0.1, 10])
    spectral.update_weight(spectral.project(value), cfg)
    restored = LocalSpectral(points, 'fourier', 3, min_modes=1)
    restored.load_state_dict(spectral.state_dict())
    assert restored.n_modes == spectral.n_modes
    torch.testing.assert_close(restored.weights, spectral.weights)
    torch.testing.assert_close(restored.ema, spectral.ema)
    torch.testing.assert_close(restored.gradient(value), spectral.gradient(value), rtol=0, atol=0)
    torch.testing.assert_close(restored.sobolev_factor(0.5), spectral.sobolev_factor(0.5), rtol=0, atol=0)
