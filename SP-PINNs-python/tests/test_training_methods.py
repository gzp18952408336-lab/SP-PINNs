"""Manufactured RANS fields, physical loss measures, and prescribed boundaries."""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline import compute_sdf
from spectral import LocalSpectral
from train import (block_loss_terms, boundary_loss, evaluate_block_fields,
                   validate_physical_inputs, viscosity_regularization_weight)


def configuration():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config_demo.yaml')
                         .read_text(encoding='utf-8'))
    cfg['physics'].update(penalization_strength=0.0, viscosity_regularization_weight=3.0)
    cfg['train'].update(spectral_reduction='sum', block_reduction='sum', bc_batch_size=512)
    return cfg


def block_3d():
    axis = torch.linspace(-1, 1, 6, dtype=torch.float64)
    points = torch.cartesian_prod(axis, axis, axis)
    spectral = LocalSpectral(points, 'chebyshev', 3, ridge=0, min_modes=1)
    return SimpleNamespace(
        spectral=spectral, points=points, model_in=points,
        beta=torch.empty((len(points), 0), dtype=points.dtype),
        sdf=torch.full((len(points),), 0.3, dtype=points.dtype),
        sigma=0.1, delta_bl=0.1, measure=None, case_id=0,
        idx=np.arange(len(points)), all_idx=np.arange(len(points)),
        network_input_at=lambda query: query)


class ManufacturedField(torch.nn.Module):
    dim = 3

    def __init__(self, power=1, viscosity_slope=0.0, concentration=False):
        super().__init__()
        self.power = power
        self.concentration = concentration
        self.slope = torch.nn.Parameter(torch.tensor(viscosity_slope, dtype=torch.float64))

    def forward(self, points, beta):
        y = points[:, 1:2]
        zero = torch.zeros_like(y)
        fields = [y ** self.power, zero, zero, zero, 0.2 + self.slope * y]
        if self.concentration:
            fields.append(y)
        return torch.cat(fields, dim=1)


def test_three_dimensional_steady_shear_has_zero_rans_residual():
    block = block_3d()
    fields = evaluate_block_fields(block, ManufacturedField(), configuration(), Re=100)
    assert fields['residual'].shape == (len(block.points), 4)
    torch.testing.assert_close(fields['residual'], torch.zeros_like(fields['residual']),
                               rtol=0, atol=1e-10)
    torch.testing.assert_close(fields['gradient'][:, 0, 1], torch.ones(len(block.points),
                               dtype=torch.float64), rtol=0, atol=1e-11)


def test_variable_viscosity_flux_and_s3_gradient_are_analytic():
    block, cfg = block_3d(), configuration()
    net = ManufacturedField(power=2, viscosity_slope=0.05)
    fields = evaluate_block_fields(block, net, cfg, Re=100)
    y = block.points[:, 1]
    expected_viscous = torch.stack([0.42 + 0.2 * y, torch.zeros_like(y), torch.zeros_like(y)], dim=1)
    torch.testing.assert_close(fields['viscous'], expected_viscous, rtol=0, atol=1e-10)
    torch.testing.assert_close(fields['residual'][:, :3], -expected_viscous, rtol=0, atol=1e-10)
    torch.testing.assert_close(fields['residual'][:, 3], torch.zeros_like(y), rtol=0, atol=1e-11)
    _, _, viscosity_loss, _ = block_loss_terms(block, fields, cfg)
    torch.testing.assert_close(viscosity_loss, torch.tensor(0.0025, dtype=torch.float64),
                               rtol=0, atol=1e-12)
    weighted = viscosity_regularization_weight(block, cfg) * viscosity_loss
    weighted.backward()
    torch.testing.assert_close(net.slope.grad, torch.tensor(0.3, dtype=torch.float64),
                               rtol=0, atol=1e-10)
    assert block.points.grad is None


def test_modal_losses_respect_block_volume_and_explicit_reduction():
    block, cfg = block_3d(), configuration()
    fields = evaluate_block_fields(block, ManufacturedField(power=2, viscosity_slope=0.05), cfg, Re=100)
    block.spectral.weights = torch.linspace(0.5, 1.5, block.spectral.n_modes, dtype=torch.float64)
    empirical = block_loss_terms(block, fields, cfg)[:3]
    block.measure = 2.5
    physical = block_loss_terms(block, fields, cfg)[:3]
    for actual, reference in zip(physical, empirical):
        torch.testing.assert_close(actual, 2.5 * reference, rtol=0, atol=1e-12)
    cfg['train']['spectral_reduction'] = 'mean'
    mean = block_loss_terms(block, fields, cfg)[:3]
    divisor = fields['rcoef'].numel()
    for actual, reference in zip(mean[:2], physical[:2]):
        torch.testing.assert_close(actual, reference / divisor, rtol=0, atol=1e-12)
    # S3 is a spatial quadrature integral; its value is independent of K*C.
    torch.testing.assert_close(mean[2], physical[2], rtol=0, atol=1e-12)
    assert all(float(value) > 0 for value in physical)


def test_scalar_dirichlet_and_dimensional_flux_use_spectral_traces(monkeypatch):
    block, cfg = block_3d(), configuration()
    net = ManufacturedField(concentration=True)
    cfg['data']['concentration'] = True
    cfg['physics'].update(scalar_diffusivity=0.3,
                          scalar_dirichlet={'scalar_inlet': -0.5},
                          scalar_neumann_flux={'scalar_outlet': -0.15})
    points = block.points.numpy()
    tags = np.full(len(points), 'interior', dtype=object)
    tags[points[:, 1] == -1] = 'scalar_inlet'
    tags[points[:, 1] == 1] = 'scalar_outlet'
    normal = np.zeros_like(points)
    normal[tags == 'scalar_outlet', 1] = 1
    raw = {
        'coords': 4 * points, 'case': np.zeros(len(points), dtype=int), 'btags': tags,
        'fields': {'nx': 'nx', 'ny': 'ny', 'nz': 'nz'},
        'df': pd.DataFrame(normal, columns=['nx', 'ny', 'nz']),
        'beta_columns': [], 'pair_col': None,
    }
    tensors = {'x': block.model_in, 'beta': block.beta, 'observed': np.arange(len(points))}
    scales = {'U': 1.0, 'L': 4.0, 'c_offset': 1.5, 'c_scale': 2.0}

    def forbidden_coordinate_ad(*args, **kwargs):
        raise AssertionError('Boundary derivatives must use spectral traces')

    monkeypatch.setattr(torch.autograd, 'grad', forbidden_coordinate_ad)
    loss = boundary_loss(net, tensors, raw, cfg, scales, torch.device('cpu'), 1, [block])
    assert loss is not None and float(loss) < 1e-24
    cfg['physics']['scalar_neumann_flux']['scalar_outlet'] = 0.15
    wrong_sign = boundary_loss(net, tensors, raw, cfg, scales, torch.device('cpu'), 1, [block])
    torch.testing.assert_close(wrong_sign, torch.tensor(2.0, dtype=torch.float64),
                               rtol=0, atol=1e-10)
    assert block.points.grad is None


class CaseDependentWallField(torch.nn.Module):
    dim = 3
    concentration = False

    def forward(self, points, beta):
        u = 0.2 + beta[:, :1]
        zero = torch.zeros_like(u)
        return torch.cat([u, zero, zero, zero, torch.full_like(u, 0.01)], dim=1)


def test_case_split_boundary_loss_uses_all_training_case_boundaries_only():
    cfg = configuration()
    cfg['data']['split_mode'] = 'cases'
    raw = {
        'case': np.asarray([0, 0, 1]), 'btags': np.asarray(['interior', 'wall', 'wall']),
        'beta_columns': [], 'pair_col': None, 'df': pd.DataFrame(index=range(3)),
    }
    tensors = {'x': torch.zeros((3, 3), dtype=torch.float64),
               'beta': torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float64),
               'observed': np.asarray([0]), 'heldout': np.asarray([2])}
    loss = boundary_loss(CaseDependentWallField(), tensors, raw, cfg, {'U': 1.0},
                         torch.device('cpu'), 1)
    assert loss is not None
    # The unobserved wall in the observed case is constrained; case 1 is excluded.
    torch.testing.assert_close(loss, torch.tensor(0.04 / 3, dtype=torch.float64),
                               rtol=0, atol=1e-13)


def test_physical_input_gate_accepts_the_actual_csv_sdf_source():
    cfg = copy.deepcopy(configuration())
    cfg['geometry'].update(sdf_mode='csv', sdf_sign='fluid_positive')
    cfg['train']['require_physical_metadata'] = True
    cfg['spectral']['require_quadrature_weights'] = True
    cfg['physics'].update(material_parameters_verified=True, inlet_velocity=[1.0, 0.0, 0.0],
                          outlet_pressure=0.0, require_periodic_boundaries=False)
    raw = {
        'dim': 3, 'coords': np.zeros((3, 3)), 'case': np.zeros(3, dtype=int),
        'fields': {'sdf': 'wall_distance'},
        'df': pd.DataFrame({'wall_distance': [0.1, 0.1, 0.0]}),
        'btags': np.asarray(['inlet', 'outlet', 'wall']), 'beta_columns': [],
        'pair_col': None, 'quadrature_weights': np.ones(3),
    }
    distance, source = compute_sdf(raw, cfg)
    assert source.startswith('csv')
    assert validate_physical_inputs(raw, cfg, distance, source) is None
