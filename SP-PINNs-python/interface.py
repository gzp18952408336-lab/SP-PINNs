"""Optional local-trace penalties and approximate interface diagnostics."""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree


def build_interface_pairs(blocks, limit=32, per_pair=10, threshold_factor=1.8, seed=2026):
    """Find nearby node-pair midpoints; these are not interface-face quadrature."""
    if len(blocks) < 2:
        return []
    if limit < 1 or per_pair < 1 or threshold_factor <= 0:
        raise ValueError('Interface sampling limits and threshold factor must be positive')
    rng = np.random.default_rng(seed)
    points = [b.points.detach().cpu().numpy() for b in blocks]
    case_points = {}
    for block, coordinates in zip(blocks, points):
        case_points.setdefault(block.case_id, []).append(coordinates)
    thresholds = {}
    for case, coordinates in case_points.items():
        # Coincident coordinates from another flow case are independent samples,
        # not zero-spacing neighbours in this physical domain.
        cloud = np.concatenate(coordinates, axis=0)
        spacing = cKDTree(cloud).query(cloud, k=2)[0][:, 1]
        spacing = float(np.median(spacing[spacing > 0])) if np.any(spacing > 0) else 0.0
        thresholds[case] = max(1e-8, threshold_factor * spacing)
    pairs = []
    for i, a in enumerate(blocks):
        for j in range(i + 1, len(blocks)):
            if a.case_id != blocks[j].case_id:
                continue
            threshold = thresholds[a.case_id]
            pa, pb = points[i], points[j]
            # Spectral bounds may be in rotated coordinates; adjacency uses x/L.
            gap = np.maximum(np.maximum(pa.min(0) - pb.max(0), pb.min(0) - pa.max(0)), 0)
            if np.linalg.norm(gap) > threshold:
                continue
            distance, nearest = cKDTree(pb).query(pa)
            candidates = np.flatnonzero((distance > 1e-9) & (distance < threshold))
            if not len(candidates):
                continue
            candidates = rng.choice(candidates, size=min(per_pair, len(candidates)), replace=False)
            left, right = pa[candidates], pb[nearest[candidates]]
            direction = right - left
            normal = direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
            pairs.append((i, j, (left + right) / 2, normal))
    if len(pairs) > limit:
        pairs = [pairs[i] for i in rng.choice(len(pairs), size=limit, replace=False)]
    return pairs


def _interface_jumps(net, blocks, pairs, Re):
    """Evaluate both local expansions using the same oriented approximate normal."""
    if Re <= 0:
        raise ValueError('The Reynolds number must be positive')
    coefficients = {}
    for i, j, midpoint, normal in pairs:
        a, b = blocks[i], blocks[j]
        if a.case_id != b.case_id:
            raise ValueError('Interface samples must belong to the same physical case')
        if a.beta.shape[1] != b.beta.shape[1]:
            raise ValueError('Interface blocks must have matching parameter dimensions')
        if (not torch.allclose(a.beta, a.beta[:1].expand_as(a.beta))
                or not torch.allclose(b.beta, b.beta[:1].expand_as(b.beta))
                or not torch.allclose(a.beta[:1], b.beta[:1].to(a.beta))):
            raise ValueError('A spatial interface requires identical constant case parameters')
        for index, block in ((i, a), (j, b)):
            if index not in coefficients:
                coefficients[index] = block.spectral.project(net(block.model_in, block.beta))
        x = torch.as_tensor(midpoint, device=a.points.device, dtype=a.points.dtype)
        n = torch.as_tensor(normal, device=x.device, dtype=x.dtype)
        if (x.ndim != 2 or x.shape != n.shape or x.shape[1] != net.dim
                or not torch.isfinite(x).all() or not torch.isfinite(n).all()):
            raise ValueError('Interface midpoint and normal arrays must be finite (nodes, dimension)')
        norm = torch.linalg.vector_norm(n, dim=1, keepdim=True)
        if (norm <= 0).any():
            raise ValueError('Interface normals must be nonzero')
        n = n / norm
        if (not callable(getattr(a, 'network_input_at', None))
                or not callable(getattr(b, 'network_input_at', None))):
            raise ValueError('Interface evaluation requires an explicit global network input mapping')
        shared_input = a.network_input_at(x)
        other_input = b.network_input_at(x)
        if not torch.allclose(shared_input, other_input):
            raise ValueError('Interface blocks disagree on global network input normalization')
        midpoint_values = net(shared_input, a.beta[:1].expand(len(x), -1))
        midpoint_nut = midpoint_values[:, net.dim + 1]
        if not torch.isfinite(midpoint_nut).all() or (midpoint_nut < 0).any():
            raise ValueError('The global network must return finite nonnegative eddy viscosity')
        pa, ga = a.spectral.evaluate_at(x, coefficients[i])
        pb, gb = b.spectral.evaluate_at(x, coefficients[j])
        dna = torch.einsum('qcd,qd->qc', ga, n)
        dnb = torch.einsum('qcd,qd->qc', gb, n)
        # Eqs. (26)-(27): the same positive neural viscosity multiplies both
        # projected velocity derivatives at the common physical midpoint.
        midpoint_nueff = (midpoint_nut + 1.0 / Re)[:, None]
        flux_a = midpoint_nueff * dna[:, :net.dim]
        flux_b = midpoint_nueff * dnb[:, :net.dim]
        yield pa - pb, dna - dnb, flux_a - flux_b


def approximate_interface_loss(net, blocks, pairs, Re):
    """Keep the optional state-plus-flux midpoint penalty; Eqs. (24), (26)."""
    if not pairs:
        return None
    return torch.stack([
        state[:, :net.dim + 1].square().mean() + flux.square().mean()
        for state, normal_derivative, flux in _interface_jumps(net, blocks, pairs, Re)
    ]).mean()


def approximate_interface_diagnostics(net, blocks, pairs, Re):
    """Separate projection trace, derivative and flux jumps; Eqs. (24)-(26).

    The global network is shared. The measured jumps belong to its finite local
    projections. Midpoint samples and connecting directions approximate traces
    and normals and cannot establish interface L2 bounds or convergence rates.
    """
    if not pairs:
        return {'available': False, 'reason': 'No approximate interface samples'}
    with torch.no_grad():
        jumps = list(_interface_jumps(net, blocks, pairs, Re))
        state = torch.cat([item[0] for item in jumps])
        derivative = torch.cat([item[1] for item in jumps])
        flux = torch.cat([item[2] for item in jumps])
        rms = lambda value: float(value.square().mean().sqrt())
        return {
            'available': True,
            'sampling': 'approximate_nearest_node_midpoints',
            'normal': 'normalized_node_connecting_direction',
            'num_pairs': len(pairs),
            'num_samples': len(state),
            'state_velocity_rms': rms(state[:, :net.dim]),
            'state_pressure_rms': rms(state[:, net.dim]),
            'state_eddy_viscosity_rms': rms(state[:, net.dim + 1]),
            'normal_velocity_derivative_rms': rms(derivative[:, :net.dim]),
            'normal_pressure_derivative_rms': rms(derivative[:, net.dim]),
            'viscous_flux_rms': rms(flux),
            'flux_definition': ('Eqs. (26)-(27): shared positive neural nu_eff at midpoint '
                                '* partial_n projected_u; same oriented normal'),
            'units': 'dimensionless fields and x/L derivatives',
            'caution': 'Projection jumps only; not true interface quadrature or proof of Eqs. (24)-(26).',
        }
