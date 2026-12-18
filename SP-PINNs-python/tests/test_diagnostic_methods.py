"""Shared-parameter kernels and finite-projection interface diagnostics."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnostics import modal_ntk
from interface import (approximate_interface_diagnostics, approximate_interface_loss,
                       build_interface_pairs)
from model import SPNetwork
from spectral import LocalSpectral


def configuration():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config_demo.yaml')
                         .read_text(encoding='utf-8'))
    cfg['train'].update(physics_weight=2.0, regularization_weight=0.3,
                        spectral_reduction='mean', block_reduction='mean')
    cfg['diagnostics'] = {'ntk_max_blocks': 2, 'ntk_max_modes_per_block': 8,
                          'ntk_return_kernels': True}
    return cfg


def blocks(order=2):
    result = []
    for i in range(2):
        x = torch.linspace(i - 1, i, 7, dtype=torch.float64)
        y = torch.linspace(-1, 1, 7, dtype=torch.float64)
        points = torch.cartesian_prod(x, y)
        spectral = LocalSpectral(points, 'chebyshev', order, ridge=1e-12, min_modes=1)
        result.append(SimpleNamespace(
            spectral=spectral, points=points, model_in=points,
            beta=torch.empty((len(points), 0), dtype=points.dtype),
            network_input_at=lambda query: query,
            sdf=torch.full((len(points),), 0.2, dtype=points.dtype),
            sigma=0.1, delta_bl=0.1, case_id=0))
    return result


def test_multiblock_shared_ntk_keeps_cross_terms_ema_and_physical_measures():
    torch.manual_seed(34)
    local_blocks = blocks(order=1)
    local_blocks[0].measure = 0.25
    local_blocks[1].measure = 1.5
    cfg = configuration()
    net = SPNetwork(2, 0, width=4, depth=1).double()
    previous = []
    for block in local_blocks:
        spectral = block.spectral
        spectral.update_weight(torch.arange(1, spectral.n_modes + 1, dtype=torch.float64)[:, None]
                               .expand(-1, 3), cfg['spectral'])
        previous.append((spectral.ema.clone(), spectral.weights.clone()))
    for parameter in net.parameters():
        parameter.grad = torch.ones_like(parameter)
    result = modal_ntk(local_blocks, net, 100, cfg, num_modes=2)
    assert result['num_blocks_sampled'] == 2
    assert result['num_residual_components'] == 12
    assert result['cross_block_kernel_frobenius_norm'] > 0
    assert result['weighted_cross_block_kernel_frobenius_norm'] > 0
    for block, (ema, weights) in zip(local_blocks, previous):
        torch.testing.assert_close(block.spectral.ema, ema)
        torch.testing.assert_close(block.spectral.weights, weights)
    assert all(torch.all(parameter.grad == 1) for parameter in net.parameters())
    assert result['ema_updated'] is False
    assert result['sampled_block_dimensionless_volumes'] == [0.25, 1.5]
    raw = np.asarray(result['unweighted_kernel'])
    weighted = np.asarray(result['weighted_regularized_kernel'])
    for kernel in (raw, weighted):
        np.testing.assert_allclose(kernel, kernel.T, atol=1e-13)
        assert np.linalg.eigvalsh(kernel).min() >= -1e-10 * max(np.linalg.norm(kernel), 1)
    # Eq. (17) is Lambda * r^2; the Jacobian row factor must be sqrt(Lambda).
    scales = []
    for block in local_blocks:
        divisor = 2 * block.spectral.n_modes * 3
        scale = (2.0 * block.measure * block.spectral.weights[:2, None] / divisor).sqrt().expand(-1, 3)
        scales.extend(scale.flatten().tolist())
    scales = np.asarray(scales)
    pde_rows = list(range(6)) + list(range(12, 18))
    np.testing.assert_allclose(weighted[np.ix_(pde_rows, pde_rows)],
                               raw * scales[:, None] * scales[None, :], atol=1e-11)
    for block in local_blocks:
        block.measure *= 4
    larger = modal_ntk(local_blocks, net, 100, cfg, num_modes=2)
    # Volume factors apply to both PDE and Sobolev rows, including cross terms.
    np.testing.assert_allclose(larger['unweighted_kernel'], raw, atol=1e-11)
    np.testing.assert_allclose(larger['weighted_regularized_kernel'], 4 * weighted, atol=1e-11)


def test_ntk_with_uninitialized_ema_does_not_create_statistics():
    local = blocks(order=1)[0]
    assert local.spectral.ema is None
    with torch.no_grad():
        result = modal_ntk(local, SPNetwork(2, 0, width=3, depth=1).double(),
                           100, configuration(), num_modes=1)
    assert result['num_residual_modes'] == 1
    assert result['num_residual_components'] == 3
    assert max(result['eigenvalues']) > 0
    assert local.spectral.ema is None


class PolynomialField(torch.nn.Module):
    dim = 2

    def forward(self, x, beta):
        field = x[:, :1] ** 3 + 0.5 * x[:, :1] ** 4
        return torch.cat([field, torch.zeros_like(field), field,
                          0.01 * torch.exp(x[:, :1])], dim=1)


def test_shared_global_field_can_have_local_projection_jumps():
    local_blocks = blocks(order=2)
    net = PolynomialField()
    midpoint = torch.tensor([[0.0, -0.3], [0.0, 0.0], [0.0, 0.3]], dtype=torch.float64)
    normal = torch.tensor([[1.0, 0.0]] * 3, dtype=torch.float64)
    pairs = [(0, 1, midpoint.numpy(), normal.numpy())]
    direct_left = net(midpoint, torch.empty((3, 0), dtype=midpoint.dtype))
    direct_right = net(midpoint, torch.empty((3, 0), dtype=midpoint.dtype))
    torch.testing.assert_close(direct_left, direct_right)
    result = approximate_interface_diagnostics(net, local_blocks, pairs, 100)
    assert result['sampling'] == 'approximate_nearest_node_midpoints'
    assert result['state_velocity_rms'] > 1e-5
    assert result['state_pressure_rms'] > 1e-5
    assert result['normal_velocity_derivative_rms'] > 1e-5
    assert result['viscous_flux_rms'] > 1e-7
    # x=0 has the single global nu_eff=0.01+1/100; a local viscosity
    # projection would give a different coefficient on each side.
    np.testing.assert_allclose(result['viscous_flux_rms'],
                               0.02 * result['normal_velocity_derivative_rms'], atol=1e-12)
    loss = approximate_interface_loss(net, local_blocks, pairs, 100)
    assert loss.item() > 0


def test_interface_penalty_backpropagates_through_shared_network():
    local_blocks = blocks(order=1)
    net = SPNetwork(2, 0, width=4, depth=1).double()
    pairs = [(0, 1, np.asarray([[0.0, 0.0]]), np.asarray([[1.0, 0.0]]))]
    loss = approximate_interface_loss(net, local_blocks, pairs, 100)
    loss.backward()
    gradients = [parameter.grad for parameter in net.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0


def test_repeated_coordinates_in_another_case_do_not_change_adjacency():
    first_case = blocks(order=1)
    baseline = build_interface_pairs(first_case, seed=7)
    assert len(baseline) == 1
    duplicated_case = [SimpleNamespace(points=block.points.clone(), case_id=1)
                       for block in first_case]
    all_blocks = first_case + duplicated_case
    combined = build_interface_pairs(all_blocks, seed=7)
    original_pairs = [pair for pair in combined if all_blocks[pair[0]].case_id == 0]
    assert len(original_pairs) == len(baseline)
    for expected, actual in zip(baseline, original_pairs):
        assert actual[:2] == expected[:2]
        np.testing.assert_array_equal(actual[2], expected[2])
        np.testing.assert_array_equal(actual[3], expected[3])
    assert all(all_blocks[i].case_id == all_blocks[j].case_id for i, j, _, _ in combined)
