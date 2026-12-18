import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline import csv_read_options, read_data
from model import SPNetwork


def test_comsol_preamble_and_explicit_mapping(tmp_path):
    path = tmp_path / 'export.csv'
    path.write_text(
        '% Model,channel.mph\n'
        '% Version,COMSOL 6.3.0.290\n'
        '% Dimension,3\n'
        '% Nodes,2\n'
        '% Expressions,4\n'
        '% Description,"u, v, w, p"\n'
        '% Length unit,m\n'
        '% x,y,z,u3 (m/s),v3 (m/s),w3 (m/s),p3 (Pa)\n'
        '0,0,0,1,2,3,4\n'
        '1,1,1,5,6,7,8\n', encoding='utf-8')
    columns = pd.read_csv(path, **csv_read_options(path)).columns.tolist()
    assert columns == ['% x', 'y', 'z', 'u3 (m/s)', 'v3 (m/s)', 'w3 (m/s)', 'p3 (Pa)']
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config.yaml').read_text(encoding='utf-8'))
    cfg['data'].update(path=str(path), max_rows=100, csv_chunk_rows=1, case_column=None,
        boundary_column=None, parameter_table=None, parameter_row=None, parameter_case_rows=None, parameter_columns=[], concentration=False,
        column_map={'x':'% x','y':'y','z':'z','u':'u3 (m/s)',
                    'v':'v3 (m/s)','w':'w3 (m/s)','p':'p3 (Pa)'})
    raw = read_data(cfg)
    assert raw['original_n'] == 2
    assert raw['df'].columns.tolist() == columns
    np.testing.assert_allclose(raw['coords'], [[0,0,0], [1,1,1]])
    np.testing.assert_allclose(raw['vel'], [[1,2,3], [5,6,7]])
    np.testing.assert_allclose(raw['pressure'], [4,8])


def test_regular_csv_has_no_skiprows(tmp_path):
    path = tmp_path / 'plain.csv'
    path.write_text('x,y,z\n1,2,3\n', encoding='utf-8')
    assert csv_read_options(path) == {}
    assert list(pd.read_csv(path, **csv_read_options(path))) == ['x','y','z']


def test_predict_preserves_double_and_unknown_gauge(tmp_path):
    project = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((project/'config.yaml').read_text(encoding='utf-8'))
    cfg['data'].update(column_map={}, parameter_columns=[], case_column=None,
                       concentration=False, dimension=3)
    cfg['network'].update(width=4, depth=1)
    cfg['train']['dtype'] = 'float64'
    net = SPNetwork(3,0,width=4,depth=1).double()
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.net[-1].bias[0] = 0.12345678912345678
        net.net[-1].bias[3] = 0.23456789123456789
    scales = dict(U=1.0,L=1.0,pressure_scale=2.0,pressure_offsets=[100.0],
                  xyz_min=[0.0,0.0,0.0],xyz_max=[1.0,1.0,1.0],
                  beta_mean=[],beta_std=[])
    checkpoint = tmp_path/'model.pt'
    torch.save(dict(model=net.state_dict(),config=cfg,scales=scales,
                    input_beta_dim=0,case_names=['case_0']),checkpoint)
    source = tmp_path/'points.csv'
    source.write_text('x,y,z,case_id\n0.5,0.5,0.5,unseen\n')
    output = tmp_path/'predictions.csv'
    result = subprocess.run([sys.executable,str(project/'predict.py'),
        '--checkpoint',str(checkpoint),'--csv',str(source),'--output',str(output)],
        capture_output=True,text=True,check=True)
    frame = pd.read_csv(output)
    np.testing.assert_allclose(frame['pred_u_m_per_s'], [0.12345678912345678],rtol=0,atol=1e-15)
    assert 'pred_p_Pa' not in frame
    assert 'pred_pressure_relative_Pa' in frame


def test_mixed_case_pressure_is_independent_of_batch_size(tmp_path):
    project = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((project/'config_demo.yaml').read_text(encoding='utf-8'))
    cfg['network'].update(width=4, depth=1)
    net = SPNetwork(3, 0, width=4, depth=1)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.net[-1].bias[3] = 0.25
    scales = dict(U=1.0, L=1.0, pressure_scale=2.0, pressure_offsets=[100.0],
                  xyz_min=[0.0]*3, xyz_max=[1.0]*3, beta_mean=[], beta_std=[])
    checkpoint = tmp_path/'model.pt'
    torch.save(dict(model=net.state_dict(), config=cfg, scales=scales,
                    input_beta_dim=0, case_names=['known']), checkpoint)
    source = tmp_path/'mixed.csv'
    source.write_text('x,y,z,case_id\n0.2,0.3,0.4,known\n0.3,0.2,0.5,unseen\n')
    results = []
    for batch_size in (1, 2):
        output = tmp_path/f'pred_{batch_size}.csv'
        subprocess.run([sys.executable, str(project/'predict.py'),
            '--checkpoint', str(checkpoint), '--csv', str(source),
            '--output', str(output), '--batch-size', str(batch_size)],
            capture_output=True, text=True, check=True)
        results.append(pd.read_csv(output))
    for result in results:
        assert result['pred_p_Pa'].iloc[0] == 100.5
        assert pd.isna(result['pred_p_Pa'].iloc[1])
    np.testing.assert_allclose(results[0]['pred_pressure_relative_Pa'],
                               results[1]['pred_pressure_relative_Pa'])
