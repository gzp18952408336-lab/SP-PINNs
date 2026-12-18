"""Explicit case-table associations preserve row numbering and response semantics."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline import PARAMETER_COLUMNS, attach_case_parameters, read_data, read_parameter_table


def _table(path, count=3):
    values = np.tile([.00045, .00025, .0003, .0003, 42., .125,
                      .00074, .003236068, .082, .268, .250, .940, .00137], (count, 1))
    values[:, 4] += np.arange(count)
    values[:, 5] += .01 * np.arange(count)
    pd.DataFrame(values).to_csv(path, header=False, index=False)
    return values


def _raw():
    return dict(df=pd.DataFrame({'p': [100., 200., 300., 400.], 'extra': [2.] * 4}),
                case=np.zeros(4, dtype=int), case_names=np.array(['case_0']),
                beta_columns=['extra'], beta=np.full((4, 1), 2.),
                pressure=np.array([100., 200., 300., 400.]))


def test_headerless_parameter_table_preserves_all_959_rows(tmp_path):
    path = tmp_path / 'data.csv'
    expected = _table(path, count=959)
    table = read_parameter_table(path)
    assert table.shape == (959, 13)
    assert table.columns[:8].tolist() == list(PARAMETER_COLUMNS)
    assert table.columns[8:].tolist() == [8, 9, 10, 11, 12]
    np.testing.assert_allclose(table.iloc[0].to_numpy(float), expected[0], atol=1e-15)
    np.testing.assert_allclose(table.iloc[-1].to_numpy(float), expected[-1], atol=1e-15)
    assert table.attrs['angle_units'] == 'degrees'


def test_explicit_table_row_adds_constant_parameters_without_changing_pressure(tmp_path):
    path = tmp_path / 'data.csv'
    expected = _table(path)
    raw = _raw()
    cfg = {'data': dict(parameter_table=str(path), parameter_row=2, parameter_columns=['extra'])}
    attach_case_parameters(raw, cfg)
    assert raw['beta_columns'] == ['extra'] + list(PARAMETER_COLUMNS)
    np.testing.assert_allclose(raw['beta'][:, 1:], np.tile(expected[1, :8], (4, 1)))
    assert raw['df']['alpha'].tolist() == [43.] * 4
    np.testing.assert_array_equal(raw['pressure'], [100., 200., 300., 400.])
    np.testing.assert_array_equal(raw['df']['p'], raw['pressure'])
    assert cfg['data']['parameter_columns'] == ['extra']
    provenance = raw['parameter_provenance']
    assert provenance['associated'] and provenance['explicit_rows'] == {'case_0': 2}
    assert len(provenance['table_sha256']) == 64 and provenance['angle_units'] == 'degrees'
    assert provenance['ignored_response_columns'] == [9, 10, 11, 12, 13]


@pytest.mark.parametrize('empty_map', [None, {}])
def test_parameter_table_without_row_does_not_infer_filename_association(tmp_path, empty_map):
    path = tmp_path / 'data.csv'
    _table(path)
    raw = _raw()
    before = raw['beta'].copy()
    attach_case_parameters(raw, {'data': dict(parameter_table=str(path), parameter_case_rows=empty_map, parameter_columns=['extra'],
                                             path=str(tmp_path / 'Results_1.csv'))})
    assert not raw['parameter_provenance']['associated']
    assert raw['parameter_provenance']['table_rows'] == 3
    assert raw['parameter_provenance']['explicit_rows'] == {}
    assert raw['beta_columns'] == ['extra']
    np.testing.assert_array_equal(raw['beta'], before)
    assert 'D1A' not in raw['df']


def test_multicase_mapping_and_conflicting_existing_parameter(tmp_path):
    path = tmp_path / 'data.csv'
    expected = _table(path)
    raw = _raw()
    raw.update(case=np.array([0, 1, 1, 0]), case_names=np.array(['a', 'b']))
    cfg = {'data': dict(parameter_table=str(path), parameter_case_rows={'a': 3, 'b': 1})}
    attach_case_parameters(raw, cfg)
    np.testing.assert_allclose(raw['df']['U0'], expected[[2, 0, 0, 2], 5])
    raw['df'].loc[0, 'Dtot'] = .5
    with pytest.raises(ValueError, match='contradicts'):
        attach_case_parameters(raw, cfg)


def test_read_data_attaches_explicit_table_parameters(tmp_path):
    parameter_path = tmp_path / 'parameters.csv'
    expected = _table(parameter_path)
    point_path = tmp_path / 'Results_1.csv'
    pd.DataFrame(dict(x=[0., 1.], y=[0., 1.], z=[0., 1.], u=[1., 1.],
                      v=[0., 0.], w=[0., 0.], p=[10., 20.])).to_csv(point_path, index=False)
    cfg = {'data': dict(path=str(point_path), dimension=3, max_rows=10, csv_chunk_rows=1,
        seed=4, column_map={}, concentration=False, boundary_column=None, case_column=None,
        pair_column=None, parameter_columns=[], parameter_table=str(parameter_path), parameter_row=1)}
    raw = read_data(cfg)
    np.testing.assert_allclose(raw['beta'], np.tile(expected[0, :8], (2, 1)))
    np.testing.assert_array_equal(raw['pressure'], [10., 20.])
    assert raw['beta_columns'] == list(PARAMETER_COLUMNS)
