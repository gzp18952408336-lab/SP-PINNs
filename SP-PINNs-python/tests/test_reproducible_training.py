"""Small CPU executions verify spectral/optimizer state and exact continuation."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from make_demo_csv import generate


PROJECT = Path(__file__).resolve().parents[1]


def configuration(tmp_path, output, epochs):
    source = tmp_path/'flow.csv'
    if not source.exists():
        first = pd.read_csv(generate(tmp_path/'first.csv', n=240))
        second = first.copy()
        first['case_id'], second['case_id'] = 'A', 'B'
        second['u'] *= 0.8
        pd.concat([first, second], ignore_index=True).to_csv(source, index=False)
    table = tmp_path/'parameters.csv'
    np.savetxt(table, [[.00045, .00025, .0003, .0003, 42, .125, .00074, .0032],
                      [.0003, .0002, .000375, .000275, 24, .175, .000665, .0032]], delimiter=',')
    cfg = yaml.safe_load((PROJECT/'config_demo.yaml').read_text(encoding='utf-8'))
    cfg['data'].update(path=str(source), case_column='case_id',
                       parameter_table=str(table), parameter_case_rows={'A': 1, 'B': 2})
    cfg['network'].update(width=6, depth=1)
    cfg['geometry'].update(grid_bins=[1, 1, 1], min_block_points=40, max_quadrature_points=80)
    cfg['spectral'].update(min_retained_modes=4, pilot_data_steps=2)
    cfg['train'].update(device='cpu', dtype='float64', epochs=epochs, output_dir=str(output),
                        data_batch_size=20, bc_batch_size=12, checkpoint_every=1,
                        loss_tolerance=0.0, print_every=100)
    return cfg


def command(*args):
    return subprocess.run([sys.executable, '-B', *map(str, args)], capture_output=True,
                          text=True, check=True)


def test_exact_resume_includes_optimizer_modal_weights_and_case_parameters(tmp_path):
    full, partial = tmp_path/'full', tmp_path/'partial'
    full_cfg = configuration(tmp_path, full, 4)
    partial_cfg = configuration(tmp_path, partial, 2)
    for name, cfg in [('full', full_cfg), ('partial', partial_cfg)]:
        path = tmp_path/f'{name}.yaml'
        path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
        command(PROJECT/'train.py', '--config', path)
    command(PROJECT/'train.py', '--resume', partial/'model.pt', '--epochs', 4)
    expected = torch.load(full/'model.pt', weights_only=True)
    actual = torch.load(partial/'model.pt', weights_only=True)
    assert actual['input_beta_dim'] == 8
    assert actual['parameter_provenance']['associated']
    assert actual['epoch'] == 4 and len(actual['history']) == 4
    for name, value in expected['model'].items():
        torch.testing.assert_close(actual['model'][name], value, rtol=0, atol=0)
    for a, b in zip(actual['blocks'], expected['blocks']):
        torch.testing.assert_close(a['spectral']['tensors']['weights'], b['spectral']['tensors']['weights'], rtol=0, atol=0)
        torch.testing.assert_close(a['spectral']['tensors']['ema'], b['spectral']['tensors']['ema'], rtol=0, atol=0)
        assert a['spectral']['metadata']['n_modes'] == b['spectral']['metadata']['n_modes']
    for key, state in actual['optimizer']['state'].items():
        assert isinstance(key, int)
        for field, value in state.items():
            torch.testing.assert_close(value, expected['optimizer']['state'][key][field], rtol=0, atol=0)
    pd.testing.assert_frame_equal(
        pd.read_csv(full/'training_history.csv').drop(columns='wall_seconds'),
        pd.read_csv(partial/'training_history.csv').drop(columns='wall_seconds'))
    assert (partial/'sampling_indices.npz').exists()
    assert (partial/'spectral_blocks.json').exists()
    queries = tmp_path/'queries.csv'
    pd.DataFrame({'x': [.2, .4], 'y': [.3, .6], 'z': [.7, .2]}).to_csv(queries, index=False)
    output = tmp_path/'predicted.csv'
    command(PROJECT/'predict.py', '--checkpoint', partial/'model.pt', '--csv', queries,
            '--parameter-row', 1, '--output', output)
    predictions = pd.read_csv(output)
    assert len(predictions) == 2
    assert predictions['alpha'].tolist() == [42, 42]
    assert np.isfinite(predictions.filter(regex='^pred_').to_numpy()).all()


def test_algorithm_one_loss_tolerance_stops_and_saves_state(tmp_path):
    cfg = configuration(tmp_path, tmp_path/'stop', 8)
    cfg['train']['loss_tolerance'] = 1e100
    path = tmp_path/'stop.yaml'
    path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    command(PROJECT/'train.py', '--config', path)
    checkpoint = torch.load(tmp_path/'stop/model.pt', weights_only=True)
    assert checkpoint['epoch'] == 1
    assert checkpoint['stop_reason'] == 'loss_tolerance'
    assert checkpoint['blocks'][0]['spectral']['tensors']['ema'] is not None
