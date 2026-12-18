"""CFD tables, sparse observation splits, physical scales and wall distances."""
from __future__ import annotations
import json
import hashlib
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def token(s):
    return re.sub(r'[^a-z0-9]', '', str(s).casefold())

ALIASES = {
    'x': ['x','coordx','points0','pointx','xcoordinate','coordinatex'],
    'y': ['y','coordy','points1','pointy','ycoordinate','coordinatey'],
    'z': ['z','coordz','points2','pointz','zcoordinate','coordinatez'],
    'u': ['u','velocityx','velocity0','ux','velx','uvelocity','velocityu'],
    'v': ['v','velocityy','velocity1','uy','vely','vvelocity','velocityv'],
    'w': ['w','velocityz','velocity2','uz','velz','wvelocity','velocityw'],
    'p': ['p','pressure','staticpressure','meanpressure','pmean'],
    'nut': ['nut','eddyviscosity','turbulentviscosity','nuturb','turbviscosity'],
    'c': ['c','concentration','soluteconcentration','massfraction'],
    'sdf': ['sdf','wall_distance','walldistance','distancetowall','dwall'],
    'nx': ['nx','normalx','surfacenormal0'],
    'ny': ['ny','normaly','surfacenormal1'],
    'nz': ['nz','normalz','surfacenormal2'],
    'area': ['area','facearea','surfacearea','integrationweight'],
    'volume': ['volume','cellvolume','controlvolume','quadratureweight','quadratureweights',
               'volumeweight','volumeweights'],
    'curvature': ['curvature','wallcurvature','sdfcurvature'],
}

PARAMETER_COLUMNS = ('D1A', 'D2A', 'D1B', 'D2B', 'alpha', 'U0', 'Dtot', 'Ltot')


def resolve_cols(names, mapping, dim, concentration):
    nmap = {}
    for c in names:
        nmap.setdefault(token(c), []).append(c)
    found = {}
    for key, opts in ALIASES.items():
        if key in mapping:
            if mapping[key] not in names:
                raise ValueError(f"column_map[{key}]={mapping[key]!r} not in CSV columns")
            found[key] = mapping[key]
        else:
            for opt in opts:
                if token(opt) in nmap:
                    found[key] = nmap[token(opt)][0]
                    break
    required = ['x', 'y', 'u', 'v', 'p'] + (['z', 'w'] if dim == 3 else []) + (['c'] if concentration else [])
    miss = [k for k in required if k not in found]
    if miss:
        raise ValueError(f'Missing required fields {miss}. CSV fields: {names}. '
                         'Set data.column_map in config.yaml; do not guess variable meanings.')
    if len({found[k] for k in required}) != len(required):
        raise ValueError('Column mapping unexpectedly reused a required CSV column')
    return found


def csv_read_options(path):
    """Retain the physical header after a COMSOL metadata preamble."""
    with Path(path).open(encoding='utf-8-sig') as stream:
        first = stream.readline()
        if not first.startswith('% Model,'):
            return {}
        header_row = None
        for row, line in enumerate(stream, start=1):
            if not line.startswith('%'):
                break
            header_row = row
    if header_row is None:
        raise ValueError(f'COMSOL export has no table header: {path}')
    return {'skiprows': header_row}


def reservoir_csv(path, max_rows, chunkrows, seed):
    """Uniform priority reservoir over CSV rows, keeping memory at O(max_rows)."""
    rng = np.random.default_rng(seed)
    selected = None
    keys = None
    total = 0
    for frame in pd.read_csv(path, chunksize=chunkrows, low_memory=False, **csv_read_options(path)):
        if '__sp_source_row_index' in frame.columns:
            raise ValueError('Reserved CSV field __sp_source_row_index is present')
        frame['__sp_source_row_index'] = np.arange(total, total + len(frame), dtype=np.int64)
        total += len(frame)
        if len(frame) == 0:
            continue
        pr = rng.random(len(frame))
        if len(pr) > max_rows:
            take = np.argpartition(pr, -max_rows)[-max_rows:]
            frame, pr = frame.iloc[take].copy(), pr[take]
        if selected is None:
            selected, keys = frame, pr
        else:
            selected = pd.concat([selected, frame], ignore_index=True)
            keys = np.concatenate([keys, pr])
        if len(keys) > max_rows:
            take = np.argpartition(keys, -max_rows)[-max_rows:]
            selected, keys = selected.iloc[take].copy().reset_index(drop=True), keys[take]
    if selected is None:
        raise ValueError(f'Empty CSV: {path}')
    if total > max_rows:
        warnings.warn(f'CSV has {total:,} rows; priority reservoir kept {max_rows:,}. '
                      'This limits numerical resolution and does not reproduce full-CFD experiments.')
    source_rows = selected.pop('__sp_source_row_index').to_numpy(dtype=np.int64)
    order = np.argsort(source_rows, kind='stable')
    source_rows = source_rows[order]
    selected = selected.iloc[order].reset_index(drop=True)
    selected.attrs['source_row_index'] = source_rows
    return selected, total


def source_fingerprint(path):
    """Hash the exact source bytes so saved sample IDs remain interpretable."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return dict(algorithm='sha256', digest=digest.hexdigest(),
                size_bytes=Path(path).stat().st_size)


def read_parameter_table(path, encoding='utf-8-sig'):
    """Read a headerless case table; alpha remains in degrees and responses stay unnamed."""
    table = pd.read_csv(path, header=None, encoding=encoding)
    if table.shape[1] < len(PARAMETER_COLUMNS) or not len(table):
        raise ValueError('Parameter table must contain at least eight columns and one data row')
    table = table.rename(columns=dict(enumerate(PARAMETER_COLUMNS)))
    for column in PARAMETER_COLUMNS:
        table[column] = pd.to_numeric(table[column], errors='coerce')
    if not np.isfinite(table[list(PARAMETER_COLUMNS)].to_numpy(float)).all():
        raise ValueError('The first eight parameter-table columns must contain finite numeric values')
    table.attrs['source_fingerprint'] = source_fingerprint(path)
    table.attrs['angle_units'] = 'degrees'
    table.attrs['source_path'] = str(Path(path).resolve())
    return table


def _set_case_parameters(raw, columns):
    columns = list(dict.fromkeys(columns))
    missing = [column for column in columns if column not in raw['df']]
    if missing:
        raise ValueError(f'Parameter columns not in point CSV or explicitly associated table: {missing}')
    beta = (raw['df'][columns].to_numpy(dtype=np.float64) if columns
            else np.empty((len(raw['df']), 0), dtype=np.float64))
    if not np.isfinite(beta).all():
        raise ValueError('Nonfinite parameter values')
    for ci, name in enumerate(raw['case_names']):
        if not columns:
            break
        values = beta[raw['case'] == ci]
        tolerance = 1e-10 * np.maximum(1., np.max(np.abs(values), axis=0))
        varying = np.ptp(values, axis=0) > tolerance
        if varying.any():
            names = np.asarray(columns)[varying].tolist()
            raise ValueError(f'Case {name!r} has spatially varying parameters {names}. '
                             'Provide distinct data.case_column labels for distinct parameter vectors; '
                             'spectral spatial derivatives must hold case parameters fixed.')
    raw.update(beta=beta, beta_columns=columns)
    return raw


def attach_case_parameters(raw, cfg):
    """Attach case-constant parameters only through an explicit one-based row map.

    Table responses are never substituted for pointwise pressure or concentration.
    A file name such as Results_1 does not establish a case-table row association.
    """
    dcfg = cfg['data']
    columns = list(raw.get('beta_columns', dcfg.get('parameter_columns', [])))
    path = dcfg.get('parameter_table')
    single_row, row_map = dcfg.get('parameter_row'), dcfg.get('parameter_case_rows') or None
    provenance = dict(associated=False, columns=list(PARAMETER_COLUMNS),
                      angle_units='degrees', explicit_rows={})
    raw['parameter_provenance'] = provenance
    if not path:
        if single_row is not None or row_map is not None:
            raise ValueError('Parameter row selection requires data.parameter_table')
        return _set_case_parameters(raw, columns)
    table = read_parameter_table(path, encoding=dcfg.get('parameter_table_encoding', 'utf-8-sig'))
    provenance.update(source_path=table.attrs['source_path'], table_rows=len(table),
        table_sha256=table.attrs['source_fingerprint']['digest'],
        table_fingerprint=table.attrs['source_fingerprint'],
        ignored_response_columns=list(range(9, table.shape[1] + 1)))
    if single_row is None and row_map is None:
        provenance['status'] = 'unassociated: explicit row selection is required'
        return _set_case_parameters(raw, columns)
    if single_row is not None and row_map is not None:
        raise ValueError('Use parameter_row or parameter_case_rows, not both')
    if single_row == 'mapped':
        index = Path(dcfg['parameter_index'])
        if not index.is_absolute():
            index = Path(path).parent / index
        mapping = pd.read_csv(index, encoding='utf-8-sig')
        filename = Path(dcfg['path']).name
        rows = mapping.loc[mapping['file'] == filename, 'parameter_row']
        if len(rows) != 1:
            raise ValueError(f'Expected exactly one parameter row for {filename} in {index}')
        single_row = rows.iloc[0]
    labels = [str(name) for name in raw['case_names']]
    if single_row is not None:
        if len(labels) != 1:
            raise ValueError('data.parameter_row applies only to a single case; use parameter_case_rows')
        selected = {labels[0]: single_row}
    else:
        if not isinstance(row_map, dict):
            raise ValueError('data.parameter_case_rows must map case labels to one-based row numbers')
        selected = {str(label): row for label, row in row_map.items()}
        if set(selected) != set(labels):
            raise ValueError('parameter_case_rows must explicitly map every loaded case label exactly once')
    for label, row in selected.items():
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)) or not 1 <= row <= len(table):
            raise ValueError(f'Parameter row for {label!r} must be an integer in [1, {len(table)}]')
    for column in PARAMETER_COLUMNS:
        values = np.empty(len(raw['df']), dtype=float)
        for ci, label in enumerate(labels):
            values[raw['case'] == ci] = float(table.iloc[int(selected[label]) - 1][column])
        if column in raw['df']:
            existing = pd.to_numeric(raw['df'][column], errors='coerce').to_numpy(float)
            if not np.isfinite(existing).all() or not np.allclose(existing, values, rtol=1e-10, atol=1e-12):
                raise ValueError(f'Point CSV parameter {column!r} contradicts the explicitly selected table row')
        else:
            raw['df'][column] = values
    provenance.update(associated=True, status='explicit association',
                      explicit_rows={label: int(row) for label, row in selected.items()})
    return _set_case_parameters(raw, columns + list(PARAMETER_COLUMNS))


def read_data(cfg):
    path = Path(cfg['data']['path'])
    if not path.exists():
        raise FileNotFoundError(f'CSV not accessible on this machine: {path}. '
                                'Move this Python project to the PC with that file, or change data.path.')
    dcfg = cfg['data']
    dim = dcfg['dimension']
    limit = dcfg.get('max_rows')
    if limit is not None and int(limit) <= 0:
        raise ValueError('max_rows must be positive or null for the full field')
    if limit is None:
        df = pd.read_csv(path, low_memory=False, **csv_read_options(path))
        original_n = len(df)
        df.attrs['source_row_index'] = np.arange(original_n, dtype=np.int64)
    else:
        df, original_n = reservoir_csv(path, int(limit), int(dcfg['csv_chunk_rows']), dcfg['seed'])
    source_rows = np.asarray(df.attrs['source_row_index'], dtype=np.int64)
    fields = resolve_cols(df.columns.tolist(), dcfg['column_map'], dim, dcfg['concentration'])
    boundary_col = dcfg['boundary_column']
    if boundary_col is None:
        for name in ['boundary_type','boundary','bc_type','boundarytag']:
            if token(name) in {token(c) for c in df.columns}:
                boundary_col = next(c for c in df.columns if token(c) == token(name))
                break
    if boundary_col is not None and boundary_col not in df.columns:
        raise ValueError(f'Boundary tag column not found: {boundary_col}')
    case_col = dcfg['case_column']
    if case_col is None:
        for name in ['case_id','caseid','geometry_id','simulation_id']:
            if token(name) in {token(c) for c in df.columns}:
                case_col = next(c for c in df.columns if token(c) == token(name))
                break
    if case_col is not None and case_col not in df.columns:
        raise ValueError(f'Case identifier column not found: {case_col}')
    pair_col = dcfg['pair_column']
    coords = df[[fields[k] for k in ['x','y','z'][:dim]]].to_numpy(dtype=np.float64)
    vel = df[[fields[k] for k in ['u','v','w'][:dim]]].to_numpy(dtype=np.float64)
    pressure = pd.to_numeric(df[fields['p']], errors='coerce').to_numpy(dtype=np.float64)
    c = df[fields['c']].to_numpy(dtype=np.float64) if dcfg['concentration'] else None
    nut = df[fields['nut']].to_numpy(dtype=np.float64) if 'nut' in fields else None
    all_arrays = [coords,vel,pressure] + ([c] if c is not None else [])
    good = np.ones(len(df), bool)
    for a in all_arrays:
        good &= np.isfinite(a).all(axis=1) if a.ndim == 2 else np.isfinite(a)
    if not good.all():
        warnings.warn(f'Dropped {(~good).sum()} rows with missing/nonfinite required values')
    df = df.loc[good].reset_index(drop=True)
    coords, vel, pressure = coords[good],vel[good],pressure[good]
    c, nut = (c[good] if c is not None else None),(nut[good] if nut is not None else None)
    source_rows = source_rows[good]
    case_labels = df[case_col].astype(str).to_numpy() if case_col else np.repeat('case_0',len(df))
    unique_cases, case_ids = np.unique(case_labels, return_inverse=True)
    btags = (df[boundary_col].astype(str).str.lower().str.strip().to_numpy()
             if boundary_col else np.repeat('interior',len(df)))
    btags = np.array([{'no-slip':'wall','noslip':'wall',
                       'pressure_outlet':'outlet','velocity_inlet':'inlet'}.get(v,v) for v in btags])
    beta_cols = list(dcfg['parameter_columns'])
    quadrature_weights = None
    if 'volume' in fields:
        quadrature_weights = pd.to_numeric(df[fields['volume']], errors='coerce').to_numpy(float)
        if not np.isfinite(quadrature_weights).all() or np.any(quadrature_weights <= 0):
            raise ValueError('Volume/quadrature weights must be finite and strictly positive')
    normal_keys = ['nx', 'ny', 'nz'][:dim]
    normals = None
    if all(key in fields for key in normal_keys):
        normals = df[[fields[key] for key in normal_keys]].to_numpy(float)
    elif any(key in fields for key in normal_keys):
        raise ValueError('Provide all wall-normal components, or none')
    curvature = df[fields['curvature']].to_numpy(float) if 'curvature' in fields else None
    raw = dict(df=df,coords=coords,vel=vel,pressure=pressure,c=c,nut=nut,
                case=case_ids,case_names=unique_cases,btags=btags,fields=fields,
                beta=np.empty((len(df),0)),beta_columns=beta_cols,boundary_col=boundary_col,
                pair_col=pair_col,case_col=case_col,original_n=original_n,dim=dim,
                source_row_index=source_rows,source_fingerprint=source_fingerprint(path),
                quadrature_weights=quadrature_weights,normals=normals,curvature=curvature,
                quadrature_measure=('provided_volume_weights' if quadrature_weights is not None
                                    else 'empirical_uniform_nodes'))
    return attach_case_parameters(raw, cfg)


def split_observations(raw, cfg, eligible=None):
    """Split eligible fluid observations; solid-extension nodes remain PDE nodes."""
    rng = np.random.default_rng(cfg['data']['seed'])
    ratio = cfg['data']['observations_ratio']
    if not 0 < ratio < 1:
        raise ValueError('Observation ratio must be between 0 and 1')
    eligible = np.arange(len(raw['coords'])) if eligible is None else np.asarray(eligible, dtype=int)
    if not len(eligible):
        raise ValueError('No fluid observation nodes are available')
    cases = np.unique(raw['case'][eligible])
    selected = []
    if cfg['data']['split_mode'] == 'cases':
        if len(cases) < 2:
            raise ValueError('Case-level holdout requires multiple eligible case IDs')
        nsel = max(1, min(len(cases)-1, round(len(cases)*ratio)))
        chosen = rng.choice(cases, nsel, replace=False)
        selected = eligible[np.isin(raw['case'][eligible], chosen)]
    elif cfg['data']['split_mode'] == 'points':
        for case in cases:
            rows = eligible[raw['case'][eligible] == case]
            nsel = max(1, min(len(rows)-1, round(len(rows)*ratio))) if len(rows) > 1 else 1
            selected.extend(rng.choice(rows, nsel, replace=False).tolist())
        selected = np.asarray(selected, dtype=int)
    else:
        raise ValueError('split_mode must be points or cases')
    return np.sort(selected), np.setdiff1d(eligible, selected)


def derive_scales(raw, observed, cfg):
    p=cfg['physics']
    if p['rho'] is None or p['mu'] is None or p['rho']<=0 or p['mu']<=0:
        raise ValueError('Set actual rho and mu in config, in SI units')
    coords=raw['coords']
    spans=np.ptp(coords,axis=0)
    L=float(p['length_ref'] or max(np.max(spans),1e-12))
    U=float(p['velocity_ref'] or max(np.max(np.linalg.norm(raw['vel'][observed],axis=1)),1e-8))
    if L<=0 or U<=0: raise ValueError('Length and velocity reference must be positive')
    Re=p['rho']*U*L/p['mu']
    case_offsets=[]
    for ci in range(len(raw['case_names'])):
        train=observed[raw['case'][observed]==ci]
        offset=(float(p['pressure_ref']) if p['pressure_ref'] is not None else
                float(np.median(raw['pressure'][train])) if len(train) else float(np.median(raw['pressure'][observed])))
        case_offsets.append(offset)
    c_offset=0.0;c_scale=1.0
    if raw['c'] is not None:
        c_offset=float(np.min(raw['c'][observed]));c_scale=max(1e-12,float(np.ptp(raw['c'][observed])))
    mean=np.mean(raw['beta'][observed],axis=0) if raw['beta'].shape[1] else np.empty(0)
    std=np.std(raw['beta'][observed],axis=0) if raw['beta'].shape[1] else np.empty(0)
    std=np.where(std<1e-10,1.0,std)
    return {'L':L,'U':U,'Re':float(Re),'rho':float(p['rho']),'mu':float(p['mu']),
            'pressure_scale':float(p['rho']*U*U),'pressure_offsets':case_offsets,
            'c_offset':c_offset,'c_scale':c_scale,
            'beta_mean':mean.tolist(),'beta_std':std.tolist(),
            'xyz_min':coords.min(axis=0).tolist(),'xyz_max':coords.max(axis=0).tolist()}


def nondimensionalize(raw, scales):
    cases=raw['case']
    p0=np.asarray(scales['pressure_offsets'])[cases]
    u=raw['vel']/scales['U']
    pressure=(raw['pressure']-p0)/scales['pressure_scale']
    ys=[u,pressure[:,None]]
    if raw['c'] is not None:
        ys.append(((raw['c']-scales['c_offset'])/scales['c_scale'])[:,None])
    outputs=np.concatenate(ys,axis=1)
    if raw['beta'].shape[1]:
        beta=(raw['beta']-scales['beta_mean'])/scales['beta_std']
    else: beta=raw['beta']
    return raw['coords']/scales['L'],beta,outputs


def compute_sdf(raw, cfg):
    """Return physical SDF with fluid-positive convention; never infer walls from velocity."""
    geo=cfg['geometry']; method=geo['sdf_mode']; fields=raw['fields']
    xyz=raw['coords']; case=raw['case']
    if method in ('auto','csv') and 'sdf' in fields:
        d=raw['df'][fields['sdf']].to_numpy(float)
        if not np.isfinite(d).all():
            raise ValueError('Invalid SDF field: nonfinite values')
        convention = geo.get('sdf_sign', 'fluid_positive')
        if convention == 'solid_positive':
            d = -d
        elif convention != 'fluid_positive':
            raise ValueError('geometry.sdf_sign must be fluid_positive or solid_positive')
        return d,'csv (fluid-positive signed distance)'
    if method=='csv':
        raise ValueError('sdf_mode=csv requires a wall-distance column (data.column_map.sdf)')
    if method in ('auto','wall_points'):
        d=np.zeros(len(xyz))
        can=True
        for ci in np.unique(case):
            ix=np.where(case==ci)[0]
            wall=ix[raw['btags'][ix]=='wall']
            if len(wall)==0:
                can=False;break
            d[ix]=cKDTree(xyz[wall]).query(xyz[ix])[0]
        if can:
            warnings.warn('Wall-point nearest distance is an unsigned geometric approximation; '
                          'it cannot identify an interior solid volume or its signed extension.')
            return d,'wall_points (unsigned KD-tree approximation)'
    if method=='wall_points':
        raise ValueError('wall_points mode needs wall boundary-labelled points in each case')
    if not geo.get('allow_box_fallback',False):
        raise ValueError('No actual wall geometry/SDF. Set column_map.sdf or boundary tags; '
                         'explicitly allow approximate box fallback for a smoke test.')
    warnings.warn('NO WALL GEOMETRY PROVIDED: using bounding-box channel-wall distance; '
                  'incorrect for spacer filament boundaries. NOT a faithful SP-PINN geometry reconstruction.')
    axis=['x','y','z'].index(geo['channel_axis'])
    keep=[j for j in range(raw['dim']) if j!=axis]
    if geo.get('wall_axes') is not None:
        keep = ['xyz'.index(name) for name in geo['wall_axes']]
        if not keep or axis in keep or max(keep) >= raw['dim']:
            raise ValueError('wall_axes must contain transverse coordinate axes')
    if not keep: keep=list(range(raw['dim']))
    d=np.zeros(len(xyz))
    for ci in np.unique(case):
        ix=np.where(case==ci)[0]; lo=xyz[ix].min(0);hi=xyz[ix].max(0)
        d[ix]=np.min(np.column_stack([xyz[ix,j]-lo[j] for j in keep]+
                                      [hi[j]-xyz[ix,j] for j in keep]),axis=1)
    return np.maximum(d,0),'box (approximate)'


def summarize_schema(raw):
    return json.dumps({'csv_original_rows':raw['original_n'],'sampled_rows':len(raw['df']),
            'columns':list(raw['df'].columns),'resolved_fields':raw['fields'],
            'case_count':len(raw['case_names']),
            'case_names_preview':raw['case_names'][:5].tolist(),
            'boundary_counts':pd.Series(raw['btags']).value_counts().to_dict(),
            'parameter_columns':raw['beta_columns'],
            'parameter_provenance':raw.get('parameter_provenance'),
            'source_fingerprint':raw.get('source_fingerprint'),
            'source_row_index_convention':'zero-based data row after the physical CSV header',
            'quadrature_measure':raw.get('quadrature_measure','empirical_uniform_nodes')},
            indent=2,ensure_ascii=False,default=str)
