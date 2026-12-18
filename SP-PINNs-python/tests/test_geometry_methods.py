"""Manufactured geometry and source-provenance checks; no CFD results assumed."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blocks import build_blocks, estimate_sdf_geometry, wall_frame
from data_pipeline import compute_sdf, read_data, reservoir_csv, source_fingerprint


def test_oblique_plane_sdf_jet_and_wall_frame():
    points = np.random.default_rng(2026).uniform(-1, 1, (160, 3))
    normal = np.array([1., 2., -3.]) / np.sqrt(14)
    sdf = points @ normal - .12
    geometry = estimate_sdf_geometry(points, sdf)
    assert geometry['reliable'].all()
    np.testing.assert_allclose(geometry['normals'], np.broadcast_to(normal, points.shape), atol=5e-14)
    assert np.max(geometry['curvature']) < 1e-12
    frame = wall_frame(normal)
    np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(frame[:, 0], normal, atol=1e-14)
    assert np.linalg.det(frame) > .999999


def test_spherical_sdf_recovers_curvature():
    rng = np.random.default_rng(9)
    direction = rng.normal(size=(1000, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    radius = rng.uniform(1.8, 2.2, (1000, 1))
    points = direction * radius
    geometry = estimate_sdf_geometry(points, radius[:, 0] - 2, neighbors=30)
    reliable = geometry['reliable']
    assert reliable.mean() > .98
    assert np.mean(np.linalg.norm(geometry['normals'][reliable] - direction[reliable], axis=1)) < .015
    assert np.mean(np.abs(geometry['curvature'][reliable] - 1 / radius[reliable, 0])) < .05


def test_signed_sdf_preserves_solid_and_supports_explicit_convention():
    raw = dict(coords=np.zeros((3, 3)), case=np.zeros(3, dtype=int), dim=3,
               fields={'sdf': 'distance'}, df=pd.DataFrame({'distance': [-.2, 0., .5]}))
    cfg = {'geometry': {'sdf_mode': 'csv'}}
    distances, source = compute_sdf(raw, cfg)
    np.testing.assert_array_equal(distances, [-.2, 0., .5])
    assert 'signed' in source
    cfg['geometry']['sdf_sign'] = 'solid_positive'
    np.testing.assert_array_equal(compute_sdf(raw, cfg)[0], [.2, 0., -.5])


def test_reservoir_ids_and_fingerprint_reproduce_across_chunk_sizes(tmp_path):
    path = tmp_path / 'data.csv'
    pd.DataFrame({'x': np.arange(103)}).to_csv(path, index=False)
    first, total = reservoir_csv(path, 27, 13, 42)
    second, _ = reservoir_csv(path, 27, 31, 42)
    assert total == 103
    np.testing.assert_array_equal(first.attrs['source_row_index'], second.attrs['source_row_index'])
    np.testing.assert_array_equal(first['x'], first.attrs['source_row_index'])
    fingerprint = source_fingerprint(path)
    assert fingerprint['algorithm'] == 'sha256' and len(fingerprint['digest']) == 64
    with path.open('a') as stream:
        stream.write('103\n')
    assert source_fingerprint(path)['digest'] != fingerprint['digest']


def _plane_case():
    rng = np.random.default_rng(17)
    points = rng.uniform(-.2, .2, (320, 3))
    sdf = points[:, 0]
    raw = dict(coords=points, case=np.zeros(len(points), dtype=int),
        beta_columns=[], df=pd.DataFrame(), dim=3, quadrature_weights=None)
    scales = dict(L=1., U=1., rho=1., mu=1.)
    cfg = dict(data=dict(seed=5), geometry=dict(partition='tangential_sdf',
        grid_bins=[1, 1, 1], kmax_shell=2, delta_bl_multiplier=1.,
        cheb_buffer_C=1., min_block_points=16, max_quadrature_points=64,
        tangential_cell_size=10., mask_sigma_multiplier=2.),
        spectral=dict(min_retained_modes=2, quadrature_oversampling=2.,
        cheb_order=2, fourier_order=1, projection_ridge=1e-10))
    return raw, points, sdf, scales, cfg


def test_signed_blocks_are_separate_and_retain_full_membership():
    raw, points, sdf, scales, cfg = _plane_case()
    blocks = build_blocks(raw, points, points, np.empty((len(points), 0)), sdf,
                          scales, cfg, torch.device('cpu'), torch.float64)
    assert len(blocks) == 2
    np.testing.assert_array_equal(np.sort(np.concatenate([b.all_idx for b in blocks])), np.arange(len(points)))
    for block in blocks:
        assert np.all(sdf[block.idx] < 0) if block.region < 0 else np.all(sdf[block.idx] >= 0)
        assert len(block.idx) == 64 and len(block.all_idx) > 64
        np.testing.assert_allclose(block.frame[:, 0].numpy(), [1., 0., 0.], atol=1e-13)
        assert block.geometry_metadata['quadrature_measure'] == 'empirical_uniform_nodes'
        assert block.sigma >= block.spectral.resolution_length
        assert block.sigma >= 2 * block.delta_bl


def test_unreliable_sdf_does_not_silently_become_geometry():
    raw, points, sdf, scales, cfg = _plane_case()
    with pytest.raises(ValueError, match='unreliable SDF'):
        build_blocks(raw, points, points, np.empty((len(points), 0)), np.zeros_like(sdf),
                     scales, cfg, torch.device('cpu'), torch.float64)


def test_optional_volume_weights_and_source_ids_survive_filtering(tmp_path):
    path = tmp_path / 'data.csv'
    pd.DataFrame(dict(x=[0., 1., 2.], y=[0., 1., 2.], z=[0., 1., 2.],
        u=[1., np.nan, 3.], v=[0., 0., 0.], w=[0., 0., 0.], p=[1., 2., 3.],
        cellvolume=[.1, .2, .3], boundary_type=['interior', 'wall', 'solid'])).to_csv(path, index=False)
    cfg = {'data': dict(path=str(path), dimension=3, max_rows=10, csv_chunk_rows=2,
        seed=4, column_map={}, concentration=False, boundary_column=None,
        case_column=None, pair_column=None, parameter_columns=[])}
    raw = read_data(cfg)
    np.testing.assert_array_equal(raw['source_row_index'], [0, 2])
    np.testing.assert_allclose(raw['quadrature_weights'], [.1, .3])
    assert raw['btags'].tolist() == ['interior', 'solid']
    assert raw['quadrature_measure'] == 'provided_volume_weights'


def test_block_maps_global_network_coordinates_independently_of_wall_frame():
    raw, points, sdf, scales, cfg = _plane_case()
    lower, upper = points.min(axis=0), points.max(axis=0)
    scales.update(xyz_min=lower.tolist(), xyz_max=upper.tolist())
    inputs = 2 * (points - lower) / (upper - lower) - 1
    blocks = build_blocks(raw, points, inputs, np.empty((len(points), 0)), sdf,
                          scales, cfg, torch.device('cpu'), torch.float64)
    query = torch.tensor([[.02, -.03, .01]], dtype=torch.float64, requires_grad=True)
    expected = 2 * (query.detach().numpy() - lower) / (upper - lower) - 1
    for block in blocks:
        np.testing.assert_allclose(block.network_input_at(query).detach().numpy(), expected, atol=1e-14)
        np.testing.assert_allclose(block.network_input_at(block.points).detach().numpy(),
                                   block.model_in.numpy(), atol=1e-14)
    blocks[0].network_input_at(query).sum().backward()
    np.testing.assert_allclose(query.grad.numpy()[0], 2 / (upper - lower), atol=1e-14)


@pytest.mark.parametrize('case_labels', [['a', 'a', 'a', 'a'], ['a', 'a', 'b', 'b']])
def test_spatially_varying_case_parameters_are_rejected(tmp_path, case_labels):
    path = tmp_path / 'mixed.csv'
    pd.DataFrame(dict(x=[0., 1., 2., 3.], y=[0., 1., 2., 3.], z=[0., 1., 2., 3.],
        u=[1.] * 4, v=[0.] * 4, w=[0.] * 4, p=[1.] * 4,
        case_id=case_labels, U0=[1., 2., 3., 3.])).to_csv(path, index=False)
    cfg = {'data': dict(path=str(path), dimension=3, max_rows=10, csv_chunk_rows=2,
        seed=4, column_map={}, concentration=False, boundary_column=None,
        case_column='case_id', pair_column=None, parameter_columns=['U0'])}
    with pytest.raises(ValueError, match='spatially varying parameters'):
        read_data(cfg)
