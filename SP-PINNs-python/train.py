"""Shared-field training with local spectral RANS operators and reproducible state."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from blocks import build_blocks
from data_pipeline import (read_data, split_observations, derive_scales,
                           nondimensionalize, compute_sdf, summarize_schema)
from interface import build_interface_pairs, approximate_interface_loss
from model import SPNetwork

def make_tensors(x, beta, y, observed, heldout, raw, sdf, device, dtype):
    # Keep the sampled cloud on CPU and transfer individual batches.
    to=lambda a:torch.as_tensor(a,dtype=dtype)
    return {'x':to(x), 'beta':to(beta),'labels':to(y),
            'observed':np.asarray(observed),'heldout':np.asarray(heldout),
            'sdf':to(sdf),'btags':raw['btags']}


def data_loss(net, t, indices, device):
    if len(indices)==0:return None
    idx=torch.as_tensor(indices,dtype=torch.long)
    x=t['x'][idx].to(device);b=t['beta'][idx].to(device)
    labels=t['labels'][idx].to(device)
    pred=net(x,b)
    d=net.dim
    components=[(pred[:,:d]-labels[:,:d]).square().mean(),
                (pred[:,d]-labels[:,d]).square().mean()]
    if net.concentration:
        components.append((pred[:,d+2]-labels[:,d+1]).square().mean())
    return torch.stack(components).mean()


def sample_batch(rng, indices, n):
    return rng.choice(indices,size=min(n,len(indices)),replace=False)


def evaluate(net, t, raw, scales, indices, device, chunk=2048):
    if not len(indices):return {'note':'no held-out CFD rows'}
    values=[]
    with torch.no_grad():
        for batch in np.array_split(indices,max(1,math.ceil(len(indices)/chunk))):
            ii=torch.as_tensor(batch,dtype=torch.long)
            v=net(t['x'][ii].to(device),t['beta'][ii].to(device)).cpu().numpy()
            values.append(v)
    pred=np.concatenate(values,0)
    dim=net.dim
    truth=t['labels'][torch.as_tensor(indices,dtype=torch.long)].numpy()
    if net.concentration:
        relevant=np.concatenate([pred[:,:dim+1],pred[:,dim+2:dim+3]],axis=1)
    else:relevant=pred[:,:dim+1]
    errs=relevant-truth
    norms=np.linalg.norm(truth,axis=0)
    relative=np.array([np.linalg.norm(errs[:,j])/norms[j] if norms[j]>1e-7 else np.nan
                       for j in range(truth.shape[1])])
    sst=np.sum((truth-truth.mean(0))**2,axis=0)
    r2=np.array([1-np.sum(errs[:,j]**2)/sst[j] if sst[j]>1e-10 else np.nan
                 for j in range(truth.shape[1])])
    mape=100*np.mean(np.abs(errs)/np.maximum(np.abs(truth),1e-3),axis=0)
    names=['u','v','w'][:dim]+['p']+(['c'] if net.concentration else [])
    safe=lambda arr:dict(zip(names,[float(v) if np.isfinite(v) else None for v in arr]))
    return {'held_out_rows':len(indices),
            'relative_L2_per_component':safe(relative),
            'R2_per_component':safe(r2),
            'MAPE_percent_floor_1e-3':safe(mape),
            'units':'Metrics on normalized fields; physical units restored in predictions_sampled.csv'}


def mass_conservation(net,t,raw,scales,device):
    """Evaluate Eq. (37) per case using complete boundary face quadrature."""
    dim=net.dim;f=raw['fields']
    tags=raw['btags']
    if raw['original_n'] > len(raw['df']):
        return {'available':False,'reason':'Boundary integral invalid after CSV reservoir downsampling'}
    if not {'area','nx','ny'}.issubset(f) or (dim==3 and 'nz' not in f):
        return {'available':False,'reason':'Need true boundary normals and per-face surface integration areas'}
    bidx=np.where(np.isin(tags,['inlet','outlet','wall','periodic_a','periodic_b']))[0]
    if not len(bidx) or not np.any(tags=='inlet'):
        return {'available':False,'reason':'Need inlet + surface boundary labels'}
    normals=raw['df'].iloc[bidx][[f[k] for k in ['nx','ny','nz'][:dim]]].to_numpy(float)
    areas=raw['df'].iloc[bidx][f['area']].to_numpy(float)
    if not np.allclose(np.linalg.norm(normals,axis=1),1,rtol=1e-3,atol=1e-6):
        return {'available':False,'reason':'Boundary normals must be unit vectors'}
    if not np.isfinite(normals).all() or not np.isfinite(areas).all():
        return {'available':False,'reason':'Normals/face areas contain nonfinite entries'}
    if np.any(areas<=0):
        return {'available':False,'reason':'Areas must be positive weights on boundary quadrature'}
    vals=[]
    with torch.no_grad():
        for batch in np.array_split(bidx,max(1,math.ceil(len(bidx)/2048))):
            ind=torch.as_tensor(batch,dtype=torch.long)
            vals.append(net(t['x'][ind].to(device),t['beta'][ind].to(device))[:,:dim].cpu().numpy())
    vel=np.concatenate(vals,axis=0)*scales['U']
    flux=(vel*normals).sum(axis=1)*areas
    per_case={}
    for ci in np.unique(raw['case']):
        in_case=raw['case'][bidx]==ci
        case_tags=tags[bidx][in_case]
        if not {'inlet','outlet'}.issubset(set(case_tags)):
            return {'available':False,'reason':f'Case {ci} lacks inlet or outlet face quadrature'}
        case_flux=flux[in_case]
        denom=np.sum(np.abs(case_flux[case_tags=='inlet']))
        if denom<=1e-12:
            return {'available':False,'reason':f'Case {ci} has no resolved inlet flux'}
        name=str(raw['case_names'][ci]) if 'case_names' in raw else str(ci)
        per_case[name]=float(np.abs(case_flux.sum())/denom)
    return {'available':True,'epsilon_mass':max(per_case.values()),
            'aggregation':'maximum over cases','epsilon_mass_per_case':per_case,
            'warning':'Requires quadrature of the full closed boundary in every case'}


def prediction_export(net,t,raw,scales,device,outdir,fixed_pressure_reference=False):
    idx=np.arange(len(t['x']));output=[]
    with torch.no_grad():
        for batch in np.array_split(idx,max(1,math.ceil(len(idx)/2048))):
            ind=torch.as_tensor(batch,dtype=torch.long)
            output.append(net(t['x'][ind].to(device),t['beta'][ind].to(device)).cpu().numpy())
    pred=np.concatenate(output)
    d=net.dim
    frame=raw['df'][[raw['fields'][c] for c in ['x','y','z'][:d]]].copy()
    for i,name in enumerate(['u','v','w'][:d]):
        frame[f'pred_{name}_m_per_s']=pred[:,i]*scales['U']
        frame[f'CFD_{name}_m_per_s']=raw['vel'][:,i]
    frame['pred_pressure_relative_Pa']=pred[:,d]*scales['pressure_scale']
    frame['pred_p_Pa']=frame['pred_pressure_relative_Pa']+np.asarray(scales['pressure_offsets'])[raw['case']]
    if not fixed_pressure_reference:
        known_cases = np.unique(raw['case'][t['observed']])
        frame.loc[~np.isin(raw['case'], known_cases), 'pred_p_Pa'] = np.nan
    frame['CFD_p_Pa']=raw['pressure']
    frame['pred_nut_m2_per_s']=pred[:,d+1]*scales['U']*scales['L']
    if net.concentration:
        frame['pred_c']=pred[:,d+2]*scales['c_scale']+scales['c_offset']
    if raw.get('source_row_index') is not None:
        frame['source_row_index']=raw['source_row_index']
    for parameter in raw['beta_columns']:
        frame[parameter]=raw['df'][parameter].to_numpy()
    frame['case_id']=raw['case_names'][raw['case']]
    frame['was_sparse_observation']=np.isin(np.arange(len(raw['df'])),t['observed'])
    frame.to_csv(outdir/'predictions_sampled.csv',index=False)


def evaluate_block_fields(block, network, cfg, Re, scalar_diffusivity=None):
    """Evaluate Eqs. (15), (16), (19), (22), (27) without coordinate AD."""
    if not math.isfinite(float(Re)) or Re <= 0:
        raise ValueError('Re must be finite and positive')
    spectral = block.spectral
    values = network(block.model_in, block.beta)
    dim = network.dim
    coefficients = spectral.project(values)
    projected = spectral.phi @ coefficients
    gradient = spectral.gradient_from_coeff(coefficients)
    velocity = projected[:, :dim]
    # Eq. (27) uses the positive network viscosity at physical quadrature nodes.
    nu_eff = 1.0 / Re + values[:, dim + 1]
    convective = spectral.projected_convective(velocity, gradient[:, :dim])
    viscous = spectral.viscous_flux_divergence(nu_eff, gradient[:, :dim])
    eta = float(cfg['physics']['penalization_eta'])
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError('penalization_eta must be finite and positive')
    indicator = 0.5 * (1 - torch.tanh(block.sdf / eta))
    strength = float(cfg['physics'].get('penalization_strength', 1.0))
    penalty = strength / (Re * eta) * indicator[:, None] * velocity
    momentum = convective - viscous + gradient[:, dim] + penalty
    divergence = sum(gradient[:, j, j] for j in range(dim))
    residual = torch.cat([momentum, divergence[:, None]], dim=1)
    if network.concentration:
        if scalar_diffusivity is None or scalar_diffusivity <= 0:
            raise ValueError('A positive dimensionless scalar diffusivity is required')
        scalar_gradient = gradient[:, dim + 2:dim + 3]
        advection = spectral.projected_convective(velocity, scalar_gradient)
        diffusion = spectral.viscous_flux_divergence(
            torch.full_like(nu_eff, scalar_diffusivity), scalar_gradient)
        residual = torch.cat([residual, advection - diffusion], dim=1)
    mask = torch.exp(-block.sdf.square() / (2 * block.sigma**2))
    return {
        'network_values': values,
        'coeff': coefficients,
        'projected': projected,
        'gradient': gradient,
        'velocity': velocity,
        'nu_eff': nu_eff,
        'convective': convective,
        'viscous': viscous,
        'pressure_gradient': gradient[:, dim],
        'brinkman': penalty,
        'divergence': divergence,
        'residual': residual,
        'rcoef': spectral.project(residual),
        'mask': mask,
        'masked_coeff': spectral.project((1 - mask[:, None]) * residual),
        'viscosity_gradient': gradient[:, dim + 1],
    }


def viscosity_regularization_weight(block, cfg):
    """Dimensionless S3 scaling; an explicit lambda overrides delta_BL* squared."""
    configured = cfg['physics'].get('viscosity_regularization_weight')
    value = float(block.delta_bl)**2 if configured is None else float(configured)
    if not math.isfinite(value) or value < 0:
        raise ValueError('viscosity_regularization_weight must be nonnegative')
    return value


def block_loss_terms(block, fields, cfg, update_weights=False):
    """Separate modal physics, Sobolev and eddy-viscosity smoothness losses."""
    spectral = block.spectral
    coefficients = fields['rcoef']
    measure = getattr(block, 'measure', None)
    measure = 1.0 if measure is None else float(measure)
    if not math.isfinite(measure) or measure <= 0:
        raise ValueError('The dimensionless block quadrature measure must be positive')
    reduction = cfg['train'].get('spectral_reduction', 'sum')
    if reduction not in ('sum', 'mean'):
        raise ValueError('train.spectral_reduction must be sum or mean')
    if update_weights:
        spectral.update_weight(math.sqrt(measure) * coefficients, cfg['spectral'])
    divisor = coefficients.numel() if reduction == 'mean' else 1
    physics = measure * (spectral.weights[:, None] * coefficients.square()).sum() / divisor
    regularization = spectral.sobolev_penalty(
        fields['masked_coeff'], cfg['spectral']['sobolev_gamma']) * measure / divisor
    nodal_weights = spectral.quadrature_weights.to(device=coefficients.device, dtype=coefficients.dtype)
    smoothness = measure * (nodal_weights * fields['viscosity_gradient'].square().sum(dim=1)).sum()
    details = {
        'pde': float(physics.detach()),
        'reg': float(regularization.detach()),
        'viscosity_loss': float(smoothness.detach()),
        'viscosity_weight': viscosity_regularization_weight(block, cfg),
        'div_rms': float((nodal_weights * fields['divergence'].square()).sum().sqrt().detach()),
        'modal_count': spectral.n_modes,
        'family': spectral.family,
    }
    return physics, regularization, smoothness, details


def residual_and_loss(block, network, cfg, Re, Schmidt_factor=None):
    """Return modal PDE/Sobolev losses and diagnostics; Eqs. (16)-(21)."""
    fields = evaluate_block_fields(block, network, cfg, Re, Schmidt_factor)
    physics, regularization, _, details = block_loss_terms(
        block, fields, cfg, update_weights=True)
    return physics, regularization, details


def _boundary_normal_gradients(net, blocks, raw, rows, scales, channel):
    """Evaluate prescribed fluxes through local spectral traces at boundary nodes."""
    dim = net.dim
    fields = raw['fields']
    keys = ['nx', 'ny', 'nz'][:dim]
    if not all(key in fields for key in keys):
        raise ValueError('Scalar flux boundaries require true outward normal columns')
    normals = raw['df'].iloc[rows][[fields[key] for key in keys]].to_numpy(float)
    magnitude = np.linalg.norm(normals, axis=1)
    if not np.isfinite(normals).all() or not np.allclose(magnitude, 1, rtol=1e-3, atol=1e-6):
        raise ValueError('Boundary normals must be finite outward unit vectors')
    owners = {}
    for block in blocks:
        indices = block.all_idx if getattr(block, 'all_idx', None) is not None else block.idx
        owners.update({int(index): block for index in indices})
    if any(int(row) not in owners for row in rows):
        raise ValueError('A prescribed scalar-flux node has no containing spectral block')
    result = [None] * len(rows)
    grouped = {}
    for position, row in enumerate(rows):
        block = owners[int(row)]
        grouped.setdefault(id(block), (block, []))[1].append(position)
    for block, positions in grouped.values():
        selected = np.asarray(positions, dtype=int)
        coefficients = block.spectral.project(net(block.model_in, block.beta))
        points = torch.as_tensor(raw['coords'][rows[selected]] / scales['L'],
                                 device=block.points.device, dtype=block.points.dtype)
        _, gradient = block.spectral.evaluate_at(points, coefficients)
        normal = torch.as_tensor(normals[selected], device=points.device, dtype=points.dtype)
        trace = (gradient[:, channel] * normal).sum(dim=1)
        for position, value in zip(positions, trace):
            result[position] = value
    return torch.stack(result)


def boundary_loss(net, t, raw, cfg, scales, device, step, blocks=None):
    """Apply prescribed dimensional boundary values and case-local periodic pairs."""
    training, physics = cfg['train'], cfg['physics']
    tags, dim = raw['btags'], net.dim
    rng = np.random.default_rng(cfg['data']['seed'] + step * 1543)
    pieces = []
    allowed = np.ones(len(tags), dtype=bool)
    if cfg['data'].get('split_mode') == 'cases' and 'observed' in t:
        training_cases = np.unique(raw['case'][np.asarray(t['observed'], dtype=int)])
        allowed = np.isin(raw['case'], training_cases)

    def sample(mask):
        rows = np.flatnonzero(mask & allowed)
        return rng.choice(rows, size=min(len(rows), training['bc_batch_size']), replace=False)

    def predict(rows):
        index = torch.as_tensor(rows, dtype=torch.long)
        return net(t['x'][index].to(device), t['beta'][index].to(device))

    rows = sample(np.isin(tags, ['wall', 'noslip']))
    if len(rows):
        pieces.append(predict(rows)[:, :dim].square().mean())
    rows = sample(tags == 'inlet')
    if len(rows):
        value = physics.get('inlet_velocity')
        if value is None:
            for column in raw['beta_columns']:
                if column.casefold() in ('u0', 'uin', 'inletvelocity'):
                    value = np.zeros((len(rows), dim))
                    axis = ['x', 'y', 'z'].index(cfg.get('geometry', {}).get('channel_axis', 'x'))
                    value[:, axis] = raw['df'].iloc[rows][column].to_numpy()
                    break
        if value is not None:
            predicted = predict(rows)[:, :dim]
            prescribed = torch.as_tensor(value, device=device, dtype=predicted.dtype)
            if prescribed.ndim == 1:
                prescribed = prescribed[None, :].expand_as(predicted)
            if prescribed.shape != predicted.shape:
                raise ValueError('inlet_velocity must contain one value per velocity component')
            pieces.append((predicted - prescribed / scales['U']).square().mean())
    rows = sample(tags == 'outlet')
    if len(rows) and physics.get('outlet_pressure') is not None:
        predicted = predict(rows)[:, dim]
        offsets = np.asarray(scales['pressure_offsets'])[raw['case'][rows]]
        prescribed = (float(physics['outlet_pressure']) - offsets) / scales['pressure_scale']
        pieces.append((predicted - torch.as_tensor(prescribed, device=device,
                                                  dtype=predicted.dtype)).square().mean())

    if net.concentration:
        for tag, value in physics.get('scalar_dirichlet', {}).items():
            rows = sample(tags == str(tag))
            if len(rows):
                predicted = predict(rows)[:, dim + 2]
                target = (float(value) - scales['c_offset']) / scales['c_scale']
                pieces.append((predicted - target).square().mean())
        for tag, flux in physics.get('scalar_neumann_flux', {}).items():
            rows = sample(tags == str(tag))
            if len(rows):
                if blocks is None:
                    raise ValueError('Scalar flux conditions require containing spectral blocks')
                derivative = _boundary_normal_gradients(
                    net, blocks, raw, rows, scales, dim + 2)
                flux_scale = physics['scalar_diffusivity'] * scales['c_scale'] / scales['L']
                pieces.append((-derivative - float(flux) / flux_scale).square().mean())

    pair_column = raw['pair_col']
    if pair_column is not None:
        if pair_column not in raw['df']:
            raise ValueError(f'Periodic pair column is missing: {pair_column}')
        matches = []
        for case in np.unique(raw['case'][allowed]):
            in_case = raw['case'] == case
            left = raw['df'].loc[in_case & (tags == 'periodic_a'), pair_column]
            right = raw['df'].loc[in_case & (tags == 'periodic_b'), pair_column]
            if left.isna().any() or right.isna().any() or left.duplicated().any() or right.duplicated().any():
                raise ValueError('Periodic IDs must be present and unique per side and case')
            a = pd.Series(left.index.to_numpy(), index=left.to_numpy())
            b = pd.Series(right.index.to_numpy(), index=right.to_numpy())
            if set(a.index) != set(b.index):
                raise ValueError(f'Unmatched periodic boundary IDs in case {case}')
            common = a.index.intersection(b.index)
            matches.extend(zip(a.loc[common].to_numpy(dtype=int), b.loc[common].to_numpy(dtype=int)))
        if matches:
            indices = rng.choice(len(matches), size=min(len(matches), training['bc_batch_size']), replace=False)
            pairs = np.asarray(matches, dtype=int)[indices]
            left, right = predict(pairs[:, 0]), predict(pairs[:, 1])
            selected_fields = physics.get('periodic_fields', ['velocity'])
            if 'velocity' in selected_fields:
                pieces.append((left[:, :dim] - right[:, :dim]).square().mean())
            if 'pressure' in selected_fields:
                # Offsets cancel within a case; jump is p_b - p_a in Pa.
                jump = float(physics.get('periodic_pressure_jump', 0.0)) / scales['pressure_scale']
                pieces.append((right[:, dim] - left[:, dim] - jump).square().mean())
            if 'concentration' in selected_fields:
                if not net.concentration:
                    raise ValueError('Periodic concentration requires the scalar field')
                pieces.append((left[:, dim + 2] - right[:, dim + 2]).square().mean())
    return torch.stack(pieces).mean() if pieces else None


def select_modes(blocks, net, cfg):
    """Select a closed spectral space, then update its mask resolution."""
    for block in blocks:
        if cfg['spectral']['adaptive_truncation']:
            with torch.no_grad():
                values = net(block.model_in, block.beta)
                block.spectral.truncate_by_energy(
                    values[:, :net.dim], cfg['spectral']['modal_tail_tolerance'],
                    cfg['spectral']['min_retained_modes'])
        if hasattr(block, 'refresh_mask_scale'):
            block.refresh_mask_scale(cfg['geometry'].get('mask_sigma_multiplier', 2.0))
    print('Retained spectral modes:', [b.spectral.n_modes for b in blocks], flush=True)


def validate_physical_inputs(raw, cfg, sdf, sdf_source):
    """Check the geometry, material and boundary inputs for each case."""
    if not cfg['train'].get('require_physical_metadata', False):
        return
    missing = []
    if not str(sdf_source).startswith('csv'):
        missing.append('true geometry/SDF (a bounding box or nearest wall-node distance is insufficient)')
    if not cfg['physics'].get('material_parameters_verified', False):
        missing.append('verified CFD density and dynamic viscosity')
    required = {'inlet', 'outlet', 'wall'}
    for case in np.unique(raw['case']):
        present = set(raw['btags'][raw['case'] == case])
        if not required.issubset(present):
            missing.append(f'case {case}: labelled inlet/outlet/walls')
        if cfg['physics'].get('require_periodic_boundaries', False):
            if raw.get('pair_col') not in raw['df'] or not {'periodic_a', 'periodic_b'} <= present:
                missing.append(f'case {case}: paired periodic boundary nodes')
    if cfg['physics'].get('inlet_velocity') is None and not any(
            c.casefold() in ('u0', 'uin', 'inletvelocity') for c in raw['beta_columns']):
        missing.append('prescribed inlet velocity')
    if cfg['physics'].get('outlet_pressure') is None:
        missing.append('prescribed outlet pressure')
    if cfg['spectral'].get('require_quadrature_weights', False) and raw.get('quadrature_weights') is None:
        missing.append('physical volume/quadrature weights')
    if cfg['data']['concentration'] and not cfg['physics'].get('scalar_dirichlet'):
        missing.append('prescribed scalar Dirichlet boundary data')
    if np.any(sdf < 0) and np.any((sdf < 0) & (raw['btags'] != 'solid')):
        missing.append('explicit solid tags for negative-SDF extension nodes')
    if missing:
        raise ValueError('Physical reproduction inputs are incomplete:\n- ' + '\n- '.join(missing)
                         + '\nUse config_demo.yaml for execution tests; do not infer these values from zero velocities.')


def _block_states(blocks):
    """Save actual nodes, retained operators and adaptive state, not just settings."""
    return [{
        'case_id': block.case_id,
        'region': block.region,
        'indices': torch.as_tensor(block.idx, dtype=torch.long),
        'all_indices': torch.as_tensor(block.all_idx if getattr(block, 'all_idx', None) is not None
                                       else block.idx, dtype=torch.long),
        'sigma': block.sigma,
        'delta_bl': block.delta_bl,
        'measure': getattr(block, 'measure', None),
        'geometry_metadata': getattr(block, 'geometry_metadata', {}),
        'spectral': block.spectral.state_dict(),
    } for block in blocks]


def _restore_block_states(blocks, saved):
    if len(blocks) != len(saved):
        raise ValueError('Resume partition differs from the checkpoint')
    for block, state in zip(blocks, saved):
        if (block.case_id != state['case_id'] or block.region != state['region']
                or not np.array_equal(block.idx, state['indices'].cpu().numpy())):
            raise ValueError('Resume spectral nodes differ from the checkpoint')
        all_rows = block.all_idx if getattr(block, 'all_idx', None) is not None else block.idx
        if not np.array_equal(all_rows, state['all_indices'].cpu().numpy()):
            raise ValueError('Resume complete block membership differs from the checkpoint')
        if getattr(block, 'measure', None) != state.get('measure'):
            raise ValueError('Resume quadrature volume differs from the checkpoint')
        block.spectral.load_state_dict(state['spectral'])
        block.sigma = float(state['sigma'])
        block.delta_bl = float(state['delta_bl'])


def _plain_metadata(value):
    if isinstance(value, dict):
        return {(key.item() if isinstance(key, np.generic) else key): _plain_metadata(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_metadata(item) for item in value]
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return value


def save_checkpoint(path, net, optimizer, blocks, raw, cfg, scales, observed, heldout,
                    epoch, history, rng, stop_reason):
    state = {
        'method_version': 'SP-PINNs-equations-2026-10-15-v2',
        'model': net.state_dict(), 'optimizer': optimizer.state_dict(),
        'config': cfg, 'scales': scales, 'epoch': epoch, 'history': history,
        'input_beta_dim': raw['beta'].shape[1],
        'resolved_parameter_columns': raw['beta_columns'],
        'case_names': raw['case_names'].tolist(), 'resolved_case_column': raw['case_col'],
        'observed_cases': np.unique(raw['case'][observed]).tolist(),
        'source_fingerprint': raw.get('source_fingerprint'),
        'parameter_provenance': raw.get('parameter_provenance'),
        'sampled_source_row_indices': raw.get('source_row_index'),
        'observed_indices': torch.as_tensor(observed, dtype=torch.long),
        'heldout_indices': torch.as_tensor(heldout, dtype=torch.long),
        'blocks': _block_states(blocks), 'stop_reason': stop_reason,
        'rng': {'torch_cpu': torch.get_rng_state(), 'numpy_generator': rng.bit_generator.state,
                'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
    }
    target = Path(path)
    temporary = target.with_suffix(target.suffix + '.tmp')
    torch.save(_plain_metadata(state), temporary)
    temporary.replace(target)


def _finite_loss(value, label):
    if value is None or not torch.isfinite(value).all():
        raise FloatingPointError(f'Nonfinite {label}; optimizer update was not applied')


def _spectral_metadata(blocks):
    return [{
        'case_id': block.case_id, 'region': block.region, 'family': block.family,
        'nodes': len(block.idx), 'retained_modes': block.spectral.n_modes,
        'candidate_modes': block.spectral.available_modes,
        'sigma': block.sigma, 'delta_bl': block.delta_bl,
        'resolution_length': float(block.spectral.resolution_length),
        'geometry': getattr(block, 'geometry_metadata', {}),
    } for block in blocks]


def evaluate_physics(blocks, net, cfg, Re, scalar_diffusivity=None):
    """Report unweighted discrete PDE norms separately from adaptive training loss."""
    result = []
    with torch.no_grad():
        for block in blocks:
            fields = evaluate_block_fields(block, net, cfg, Re, scalar_diffusivity)
            weights = block.spectral.quadrature_weights
            rms = (weights[:, None] * fields['residual'].square()).sum(dim=0).sqrt()
            result.append({'case_id': block.case_id, 'region': block.region,
                           'family': block.family, 'component_rms': rms.cpu().tolist()})
    return {'blocks': result, 'units': 'dimensionless, discrete quadrature measure',
            'paper_RPE_available': False,
            'note': 'Unweighted nodal residual RMS, not the unspecified reference-normalized paper RPE.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=None)
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--ntk', action='store_true')
    parser.add_argument('--resume', default=None, help='Restore network, optimizer, spectral states and RNG')
    parser.add_argument('--strict-physics', action='store_true', help='Require actual geometry, material, quadrature and boundary data')
    parser.add_argument('--parameter-row', type=int, default=None, help='Explicit one-based parameter-table row for a single CFD case')
    args = parser.parse_args()
    resumed = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    config_path = Path(args.config or 'config.yaml').resolve()
    if resumed is not None and args.config is None:
        from copy import deepcopy
        cfg = deepcopy(resumed['config'])
    else:
        cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
        for section, key in [('data', 'path'), ('train', 'output_dir')]:
            value = Path(cfg[section][key])
            if not value.is_absolute():
                cfg[section][key] = str((config_path.parent / value).resolve())
        if cfg['data'].get('parameter_table'):
            path = Path(cfg['data']['parameter_table'])
            if not path.is_absolute():
                cfg['data']['parameter_table'] = str((config_path.parent/path).resolve())
    if args.parameter_row is not None:
        if args.parameter_row < 1:
            raise ValueError('--parameter-row is one-based and must be positive')
        cfg['data']['parameter_row'] = args.parameter_row
    if args.strict_physics:
        cfg['train']['require_physical_metadata'] = True
        cfg['physics']['require_periodic_boundaries'] = True
        cfg['geometry']['allow_box_fallback'] = False
        cfg['geometry']['partition'] = 'tangential_sdf'
        cfg['spectral']['require_quadrature_weights'] = True
    for name in ['data_weight', 'physics_weight', 'regularization_weight', 'boundary_weight', 'interface_weight']:
        weight = float(cfg['train'].get(name, 0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f'Training weight {name} must be finite and nonnegative')
    if resumed is not None:
        for section in ['data', 'physics', 'geometry', 'spectral', 'network']:
            if cfg[section] != resumed['config'][section]:
                raise ValueError(f'Resume {section} configuration differs from the checkpoint')
        for key in ['learning_rate', 'data_weight', 'physics_weight', 'regularization_weight',
                    'boundary_weight', 'spectral_reduction', 'block_reduction', 'gradient_clip',
                    'data_batch_size', 'bc_batch_size', 'interface_weight', 'dtype',
                    'deterministic', 'interface_max_pairs']:
            if cfg['train'].get(key) != resumed['config']['train'].get(key):
                raise ValueError(f'Resume training objective/optimizer differs: {key}')
    if cfg['train'].get('deterministic', True):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    seed = int(cfg['data']['seed'])
    torch.manual_seed(seed)
    np.random.seed(seed)
    raw = read_data(cfg)
    print(summarize_schema(raw), flush=True)
    if args.inspect:
        return
    sdf, sdf_source = compute_sdf(raw, cfg)
    observed, heldout = split_observations(raw, cfg, eligible=np.flatnonzero(sdf >= 0))
    validate_physical_inputs(raw, cfg, sdf, sdf_source)
    scales = derive_scales(raw, observed, cfg)
    if resumed is not None and scales != resumed['scales']:
        raise ValueError('Reconstructed physical normalization differs from the checkpoint')
    if cfg['data']['concentration'] and not cfg['physics'].get('scalar_diffusivity'):
        raise ValueError('Concentration requires the actual molecular diffusivity')
    dtype_name = cfg['train'].get('dtype', 'float64')
    if dtype_name not in ('float32', 'float64'):
        raise ValueError('dtype must be float32 or float64')
    dtype = getattr(torch, dtype_name)
    requested = cfg['train'].get('device', 'auto')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested)
    spatial, beta, labels = nondimensionalize(raw, scales)
    low = np.asarray(scales['xyz_min']) / scales['L']
    high = np.asarray(scales['xyz_max']) / scales['L']
    inputs = 2 * (spatial - low) / np.maximum(high - low, 1e-12) - 1
    blocks = build_blocks(raw, spatial, inputs, beta, sdf, scales, cfg, device, dtype)
    if cfg['data']['split_mode'] == 'cases':
        cases = np.unique(raw['case'][observed])
        blocks = [block for block in blocks if block.case_id in cases]
    if not blocks:
        raise ValueError('No physics blocks remain in the selected training cases')
    tensors = make_tensors(inputs, beta, labels, observed, heldout, raw, sdf, device, dtype)
    net = SPNetwork(raw['dim'], beta.shape[1], width=cfg['network']['width'],
                    depth=cfg['network']['depth'], activation=cfg['network'].get('activation', 'tanh'),
                    eddy_scale=cfg['physics']['eddy_viscosity_scale'],
                    learn_eddy=cfg['physics']['learn_eddy_viscosity'],
                    concentration=cfg['data']['concentration']).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg['train']['learning_rate'])
    scalar_diffusivity = (cfg['physics']['scalar_diffusivity'] / (scales['U'] * scales['L'])
                          if net.concentration else None)
    rng = np.random.default_rng(seed + 42)
    history, start = [], 0
    if resumed is not None:
        if 'blocks' not in resumed or 'optimizer' not in resumed:
            raise ValueError('Checkpoint predates resumable spectral-state storage')
        if raw.get('source_fingerprint') != resumed.get('source_fingerprint'):
            raise ValueError('Input data fingerprint differs from the checkpoint')
        if raw.get('parameter_provenance') != resumed.get('parameter_provenance'):
            raise ValueError('Parameter table or explicit case mapping differs from the checkpoint')
        saved_rows = resumed.get('sampled_source_row_indices')
        if saved_rows is not None and not np.array_equal(raw['source_row_index'], saved_rows.cpu().numpy()):
            raise ValueError('Sampled source row identities differ from the checkpoint')
        if not np.array_equal(observed, resumed['observed_indices'].cpu().numpy()):
            raise ValueError('Observation split differs from the checkpoint')
        net.load_state_dict(resumed['model'])
        optimizer.load_state_dict(resumed['optimizer'])
        _restore_block_states(blocks, resumed['blocks'])
        history, start = resumed['history'], int(resumed['epoch'])
        rng.bit_generator.state = resumed['rng']['numpy_generator']
        torch.set_rng_state(resumed['rng']['torch_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(resumed['rng']['torch_cuda'])
    else:
        for _ in range(cfg['spectral']['pilot_data_steps']):
            optimizer.zero_grad(set_to_none=True)
            rows = sample_batch(rng, observed, cfg['train']['data_batch_size'])
            loss = data_loss(net, tensors, rows, device)
            _finite_loss(loss, 'pilot data loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['train']['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
        select_modes(blocks, net, cfg)
    need_interfaces = (cfg['train'].get('interface_weight', 0) > 0
                       or cfg.get('diagnostics', {}).get('interface_diagnostics', True))
    pairs = (build_interface_pairs(blocks, limit=cfg['train'].get('interface_max_pairs', 24))
             if need_interfaces else [])
    outdir = Path(cfg['train']['output_dir'])
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
    (outdir / 'normalization.json').write_text(json.dumps(scales, indent=2), encoding='utf-8')
    (outdir / 'schema.json').write_text(summarize_schema(raw), encoding='utf-8')
    (outdir / 'spectral_blocks.json').write_text(json.dumps(_spectral_metadata(blocks), indent=2), encoding='utf-8')
    np.savez(outdir / 'sampling_indices.npz', source_rows=raw.get('source_row_index', np.arange(len(raw['df']))),
             observed=observed, heldout=heldout)
    environment = {'python': sys.version, 'executable': sys.executable, 'torch': str(torch.__version__),
                   'numpy': np.__version__, 'pandas': pd.__version__, 'device': str(device),
                   'source_fingerprint': raw.get('source_fingerprint'), 'sdf_source': sdf_source,
                   'parameter_provenance': raw.get('parameter_provenance'),
                   'geometry_partition': cfg['geometry'].get('partition'),
                   'quadrature_measure': raw.get('quadrature_measure'),
                   'material_parameters_verified': cfg['physics'].get('material_parameters_verified', False),
                   'observed_loaded_fraction': len(observed) / len(raw['df']),
                   'observed_original_fraction': len(observed) / raw['original_n'],
                   'momentum_form': 'Eq. (16): div(nu_eff grad u)',
                   'sobolev_form': 'discrete mass/stiffness spectral functional calculus',
                   'viscosity_regularization_scaling': 'explicit lambda or dimensionless delta_BL squared'}
    (outdir / 'run_manifest.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    epochs = args.epochs if args.epochs is not None else cfg['train']['epochs']
    if epochs < 0:
        raise ValueError('epochs must be nonnegative')
    block_reduction = cfg['train'].get('block_reduction', 'sum')
    if block_reduction not in ('sum', 'mean'):
        raise ValueError('block_reduction must be sum or mean')
    block_divisor = len(blocks) if block_reduction == 'mean' else 1
    tolerance = cfg['train'].get('loss_tolerance', cfg['spectral']['modal_tail_tolerance'])
    tolerance = float(tolerance) if tolerance is not None else 0.0
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('loss_tolerance must be nonnegative')
    stop_reason, epoch = 'maximum_iterations', start
    t0 = time.perf_counter()
    elapsed_before = history[-1]['wall_seconds'] if history else 0.0
    for epoch in range(start + 1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        pde_values, reg_values, viscosity_values, weighted_viscosity = [], [], [], []
        for block in blocks:
            fields = evaluate_block_fields(block, net, cfg, scales['Re'], scalar_diffusivity)
            physics, regularization, smoothness, details = block_loss_terms(block, fields, cfg, update_weights=True)
            nu_weight = details['viscosity_weight']
            objective = (cfg['train']['physics_weight'] * physics
                         + cfg['train']['regularization_weight'] * regularization
                         + nu_weight * smoothness) / block_divisor
            _finite_loss(objective, 'block objective')
            objective.backward()
            pde_values.append(float(physics.detach()))
            reg_values.append(float(regularization.detach()))
            viscosity_values.append(float(smoothness.detach()))
            weighted_viscosity.append(nu_weight * float(smoothness.detach()))
        rows = sample_batch(rng, observed, cfg['train']['data_batch_size'])
        data = data_loss(net, tensors, rows, device)
        _finite_loss(data, 'data loss')
        (cfg['train']['data_weight'] * data).backward()
        boundary = boundary_loss(net, tensors, raw, cfg, scales, device, epoch, blocks=blocks)
        if boundary is not None:
            _finite_loss(boundary, 'boundary loss')
            (cfg['train']['boundary_weight'] * boundary).backward()
        interface = (approximate_interface_loss(net, blocks, pairs, scales['Re'])
                     if pairs and cfg['train'].get('interface_weight', 0) > 0 else None)
        if interface is not None:
            _finite_loss(interface, 'interface loss')
            (cfg['train']['interface_weight'] * interface).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['train']['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        aggregate = lambda values: float(sum(values) / block_divisor)
        total = (cfg['train']['data_weight'] * float(data.detach())
                 + cfg['train']['physics_weight'] * aggregate(pde_values)
                 + cfg['train']['regularization_weight'] * aggregate(reg_values)
                 + aggregate(weighted_viscosity)
                 + cfg['train']['boundary_weight'] * (float(boundary.detach()) if boundary is not None else 0)
                 + cfg['train'].get('interface_weight', 0) * (float(interface.detach()) if interface is not None else 0))
        line = {'epoch': epoch, 'total_loss': total, 'data_loss': float(data.detach()),
                'phy_loss': aggregate(pde_values), 'reg_loss': aggregate(reg_values),
                'viscosity_loss': aggregate(viscosity_values),
                'weighted_viscosity_loss': aggregate(weighted_viscosity),
                'bc_loss': float(boundary.detach()) if boundary is not None else None,
                'interface_loss': float(interface.detach()) if interface is not None else None,
                'grad_norm': float(grad_norm), 'wall_seconds': elapsed_before + time.perf_counter() - t0}
        history.append(line)
        if epoch == start + 1 or epoch % cfg['train']['print_every'] == 0 or epoch == epochs:
            print('epoch={epoch} total={total_loss:.3e} data={data_loss:.3e} '
                  'PDE={phy_loss:.3e} Sobolev={reg_loss:.3e} nu={weighted_viscosity_loss:.3e}'.format(**line), flush=True)
        if total <= tolerance:
            stop_reason = 'loss_tolerance'
        interval = int(cfg['train'].get('checkpoint_every', 100))
        if stop_reason == 'loss_tolerance' or (interval > 0 and epoch % interval == 0):
            save_checkpoint(outdir / 'model.pt', net, optimizer, blocks, raw, cfg, scales, observed, heldout,
                            epoch, history, rng, stop_reason)
        if stop_reason == 'loss_tolerance':
            break
    save_checkpoint(outdir / 'model.pt', net, optimizer, blocks, raw, cfg, scales, observed, heldout,
                    epoch, history, rng, stop_reason)
    evaluation_fraction = float(cfg['data'].get('evaluate_fraction', 1.0))
    if not 0 < evaluation_fraction <= 1:
        raise ValueError('evaluate_fraction must be in (0,1]')
    evaluation_rows = heldout
    if len(heldout) and evaluation_fraction < 1:
        evaluation_rows = np.sort(np.random.default_rng(seed + 99).choice(
            heldout, size=max(1, round(len(heldout) * evaluation_fraction)), replace=False))
    metrics = evaluate(net, tensors, raw, scales, evaluation_rows, device)
    metrics['mass_conservation'] = mass_conservation(net, tensors, raw, scales, device)
    metrics['unweighted_physics'] = evaluate_physics(blocks, net, cfg, scales['Re'], scalar_diffusivity)
    metrics.update(sdf_source=sdf_source, stop_reason=stop_reason, completed_epoch=epoch)
    if args.ntk:
        from diagnostics import modal_ntk
        metrics['sampled_shared_parameter_NTK'] = modal_ntk(blocks, net, scales['Re'], cfg, scalar_diffusivity)
    from interface import approximate_interface_diagnostics
    metrics['interfaces'] = approximate_interface_diagnostics(net, blocks, pairs, scales['Re']) if pairs else {
        'available': False, 'reason': 'No true interface quadrature or explicitly enabled midpoint pairs'}
    metrics['notes'] = 'Execution and discrete diagnostics do not reproduce the published experiment metrics.'
    (outdir / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    pd.DataFrame(history).to_csv(outdir / 'training_history.csv', index=False)
    prediction_export(net, tensors, raw, scales, device, outdir,
                      fixed_pressure_reference=cfg['physics'].get('pressure_ref') is not None)
    print(f'FINISHED: {outdir.resolve()} ({stop_reason}, epoch {epoch})', flush=True)


if __name__ == '__main__':
    main()
