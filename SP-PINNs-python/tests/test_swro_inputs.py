from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline import attach_case_parameters, compute_sdf
from spectral import LocalSpectral
from train import validate_physical_inputs


def test_swro_table_uses_original_ids():
    index = pd.read_csv(ROOT / 'case_rows.csv')
    assert index.file.is_unique and index.parameter_row.tolist() == list(range(1, 960))
    config = dict(parameter_table=str(ROOT / 'parameters.csv'), parameter_index='case_rows.csv',
                  parameter_row='mapped', path='Results_85.csv')
    raw = dict(df=pd.DataFrame(index=[0]), case=np.array([0]), case_names=['case_0'])
    attach_case_parameters(raw, {'data': config})
    assert raw['parameter_provenance']['explicit_rows'] == {'case_0': 81}
    config['path'] = 'Results_84.csv'
    with pytest.raises(ValueError, match='Results_84'):
        attach_case_parameters(raw, {'data': config})


def test_periodic_sides_are_not_walls():
    points = np.array([[0, 0, 0], [1, 1, 1], [.5, 0, .5]])
    raw = dict(coords=points, case=np.zeros(3), dim=3, fields={})
    geo = dict(channel_axis='x', sdf_mode='box', wall_axes=['z'], allow_box_fallback=True)
    with pytest.warns(UserWarning):
        distance, _ = compute_sdf(raw, {'geometry': geo})
    np.testing.assert_allclose(distance, [0., 0., .5])


def test_periodic_labels_checked_per_case():
    tags = ['inlet', 'outlet', 'wall', 'periodic_a', 'periodic_b']
    raw = dict(case=np.array([0]*5 + [1]*3), btags=np.array(tags + tags[:3]),
               pair_col='pair_id', df=pd.DataFrame({'pair_id': [0]*8}), beta_columns=['U0'])
    cfg = dict(train=dict(require_physical_metadata=True), data=dict(concentration=False),
               spectral={}, physics=dict(require_periodic_boundaries=True,
               material_parameters_verified=True, outlet_pressure=0.))
    with pytest.raises(ValueError, match='case 1: paired periodic'):
        validate_physical_inputs(raw, cfg, np.zeros(8), 'csv')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA')
def test_deterministic_cuda_truncation(monkeypatch):
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    x = torch.linspace(-1., 1., 129, dtype=torch.float64, device='cuda')[:, None]
    basis = LocalSpectral(x, 'fourier', 3, ridge=0, min_modes=1)
    values = torch.cos(2 * torch.pi * x)
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        assert basis.truncate_by_energy(values, 1e-10, 1) == 5
    finally:
        torch.set_deterministic_debug_mode(mode)
