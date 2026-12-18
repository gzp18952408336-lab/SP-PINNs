"""Per-case conservation and periodic pairing regression tests."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from train import mass_conservation, boundary_loss


class SyntheticNetwork:
    dim = 3
    concentration = False

    def __call__(self, x, beta):
        result = torch.zeros((len(x), 5), dtype=x.dtype, device=x.device)
        result[:, 0] = x[:, 0] if beta.shape[1] == 0 else beta[:, 0]
        return result


def test_mass_errors_cannot_cancel_between_cases():
    frame = pd.DataFrame({'nx': [-1, 1, -1, 1], 'ny': [0]*4,
                          'nz': [0]*4, 'area': [1]*4})
    raw = {'dim': 3, 'fields': {k:k for k in frame.columns},
           'btags': np.array(['inlet', 'outlet']*2), 'original_n': 4,
           'df': frame, 'case': np.array([0,0,1,1]),
           'case_names': np.array(['case_A', 'case_B'])}
    tensors = {'x': torch.tensor([[1.,0,0],[2.,0,0],[1.,0,0],[0.,0,0]]),
               'beta': torch.empty((4,0))}
    result = mass_conservation(SyntheticNetwork(), tensors, raw, {'U':1}, 'cpu')
    assert result['available']
    assert abs(result['epsilon_mass'] - 1.0) < 1e-12


def test_periodic_matching_uses_case_and_pair_id():
    # Both cases satisfy periodic equality; their CSV rows have a different order.
    raw = {'dim':3, 'btags':np.array(['periodic_a','periodic_b','periodic_a','periodic_b']),
           'pair_col':'pair_id', 'df':pd.DataFrame({'pair_id':[0]*4}),
           'beta_columns':[], 'case':np.array([0,1,1,0])}
    tensors = {'x':torch.zeros((4,3)), 'beta':torch.tensor([[1.],[2.],[2.],[1.]])}
    config = {'data':{'seed':2026},'train':{'bc_batch_size':100},
              'physics':{'outlet_pressure':None}}
    result = boundary_loss(SyntheticNetwork(), tensors, raw, config, {'U':1}, 'cpu', 0)
    assert abs(float(result)) < 1e-12
