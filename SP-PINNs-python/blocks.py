"""SDF-shell partitions and local wall frames for Eqs. (8)–(10)."""
from dataclasses import dataclass, field
import warnings
import numpy as np
import torch
from scipy.spatial import cKDTree
from spectral import LocalSpectral


@dataclass
class Block:
    idx: np.ndarray
    case_id: int
    region: int
    family: str
    spectral: LocalSpectral
    sdf: torch.Tensor
    model_in: torch.Tensor
    beta: torch.Tensor
    points: torch.Tensor
    sigma: float
    delta_bl: float
    quadrature_weights: torch.Tensor | None = None
    frame: torch.Tensor | None = None
    origin: torch.Tensor | None = None
    geometry_metadata: dict = field(default_factory=dict)
    measure: float | None = None
    all_idx: np.ndarray | None = None
    input_scale: torch.Tensor | None = None
    input_shift: torch.Tensor | None = None

    def refresh_mask_scale(self, multiplier=2.0):
        """Keep Eq. (19)'s width above the retained spectral resolution (S5)."""
        resolution = float(self.spectral.resolution_length)
        self.sigma = max(float(multiplier) * self.delta_bl, resolution)
        return self.sigma

    def network_input_at(self, global_points):
        """Map global x/L into the shared network coordinates, without wall rotation."""
        points = torch.as_tensor(global_points, dtype=self.points.dtype, device=self.points.device)
        if self.input_scale is None or self.input_shift is None:
            scale, shift = _network_input_map(self.points.detach().cpu().numpy(),
                                              self.model_in.detach().cpu().numpy())
            self.input_scale = torch.as_tensor(scale, dtype=self.points.dtype, device=self.points.device)
            self.input_shift = torch.as_tensor(shift, dtype=self.points.dtype, device=self.points.device)
        return points * self.input_scale + self.input_shift


def _network_input_map(global_points, network_inputs, scales=None):
    """Validate the global axiswise affine normalization used by the shared MLP."""
    points, inputs = np.asarray(global_points), np.asarray(network_inputs)
    if points.shape != inputs.shape or points.ndim != 2:
        raise ValueError('Network coordinate inputs must have the same (nodes, dim) shape as x/L')
    if scales is not None and 'xyz_min' in scales and 'xyz_max' in scales:
        lower = np.asarray(scales['xyz_min']) / scales['L']
        upper = np.asarray(scales['xyz_max']) / scales['L']
        scale = 2 / np.maximum(upper - lower, 1e-12)
        shift = -1 - lower * scale
    else:
        center_x, center_y = points.mean(axis=0), inputs.mean(axis=0)
        variance = np.sum((points - center_x) ** 2, axis=0)
        covariance = np.sum((points - center_x) * (inputs - center_y), axis=0)
        scale = np.divide(covariance, variance, out=np.ones_like(covariance), where=variance > 1e-24)
        shift = center_y - center_x * scale
    tolerance = 50 * np.finfo(np.result_type(points.dtype, inputs.dtype, np.float32)).eps
    if not np.allclose(points * scale + shift, inputs, rtol=tolerance, atol=tolerance):
        raise ValueError('x_input is inconsistent with the global affine coordinate normalization')
    return scale, shift


def wall_frame(normal):
    """Return an orthonormal frame with the SDF normal in its first column."""
    normal = np.asarray(normal, dtype=float)
    magnitude = np.linalg.norm(normal)
    if not np.isfinite(magnitude) or magnitude < 1e-12:
        raise ValueError('Cannot construct a wall frame from a zero/nonfinite normal')
    normal = normal / magnitude
    if len(normal) == 2:
        return np.column_stack((normal, [-normal[1], normal[0]]))
    if len(normal) != 3:
        raise ValueError('Wall frames require dimension 2 or 3')
    seed = np.eye(3)[np.argmin(np.abs(normal))]
    tangent = seed - np.dot(seed, normal) * normal
    tangent /= np.linalg.norm(tangent)
    return np.column_stack((normal, tangent, np.cross(normal, tangent)))


def estimate_sdf_geometry(points, sdf, neighbors=48, max_relative_rmse=0.05,
                          eikonal_tolerance=0.35):
    """Fit local quadratic SDF jets; report reliability rather than invent normals.

    Curvature is the operator norm of the Hessian projected onto the tangent
    plane, divided by the gradient norm. Distances and points share physical units.
    """
    points = np.asarray(points, dtype=float)
    sdf = np.asarray(sdf, dtype=float)
    n, dim = points.shape
    nterms = 1 + dim + dim * (dim + 1) // 2
    k = min(n, max(int(neighbors), nterms + 2))
    nearest = cKDTree(points).query(points, k=k)[1]
    if k == 1:
        nearest = nearest[:, None]
    normals = np.zeros_like(points)
    curvature = np.full(n, np.nan)
    rmse = np.full(n, np.inf)
    gradient_norm = np.zeros(n)
    reliable = np.zeros(n, dtype=bool)
    for i, ix in enumerate(nearest):
        offsets = points[ix] - points[i]
        h = float(np.max(np.linalg.norm(offsets, axis=1)))
        if h <= 1e-14 or len(ix) < nterms:
            continue
        local = offsets / h
        columns = [np.ones(len(ix))] + [local[:, j] for j in range(dim)]
        pairs = [(j, l) for j in range(dim) for l in range(j, dim)]
        columns += [local[:, j] * local[:, l] * (0.5 if j == l else 1.0)
                    for j, l in pairs]
        design = np.column_stack(columns)
        coeff, _, rank, singular = np.linalg.lstsq(design, (sdf[ix] - sdf[i]) / h, rcond=1e-10)
        if rank < nterms:
            continue
        gradient = coeff[1:dim + 1]
        norm = float(np.linalg.norm(gradient))
        gradient_norm[i] = norm
        rmse[i] = float(np.sqrt(np.mean((design @ coeff - (sdf[ix] - sdf[i]) / h) ** 2)))
        if norm <= 1e-10:
            continue
        normals[i] = gradient / norm
        hessian = np.zeros((dim, dim))
        for value, (j, l) in zip(coeff[dim + 1:], pairs):
            hessian[j, l] = hessian[l, j] = value / h
        projector = np.eye(dim) - np.outer(normals[i], normals[i])
        curvature[i] = float(np.linalg.norm(projector @ hessian @ projector, ord=2) / norm)
        reliable[i] = (rmse[i] <= max_relative_rmse
                       and abs(norm - 1.0) <= eikonal_tolerance
                       and singular[-1] / singular[0] > 1e-9)
    return dict(normals=normals, curvature=curvature, relative_rmse=rmse,
                gradient_norm=gradient_norm, reliable=reliable)


def _normal_clusters(indices, normals, max_angle):
    groups, centers = [], []
    threshold = np.cos(np.deg2rad(max_angle))
    for ix in indices:
        if centers:
            similarity = np.asarray(centers) @ normals[ix]
            closest = int(np.argmax(similarity))
        else:
            closest, similarity = 0, np.empty(0)
        if len(similarity) and similarity[closest] >= threshold:
            groups[closest].append(ix)
            center = normals[groups[closest]].sum(axis=0)
            centers[closest] = center / np.linalg.norm(center)
        else:
            groups.append([ix])
            centers.append(normals[ix].copy())
    return [np.asarray(group, dtype=np.int64) for group in groups]


def _tangential_groups(indices, points, normals, curvature, bins, geo, minimum):
    """Bisect in tangent coordinates; sample scarcity is explicitly recorded."""
    pending, result = [indices], []
    max_rotation = float(geo.get('curvature_max_angle', 0.35))
    while pending:
        ix = pending.pop()
        frame = wall_frame(normals[ix].mean(axis=0))
        origin = points[ix].mean(axis=0)
        local = (points[ix] - origin) @ frame
        span = np.ptp(local, axis=0)
        base_size = float(geo.get('tangential_cell_size') or
                          max(np.max(np.ptp(points[indices], axis=0)), 1e-12) / max(np.max(bins), 1))
        kappa = float(np.quantile(curvature[ix], 0.95))
        curvature_size = max_rotation / kappa if kappa > 1e-12 else np.inf
        target = min(base_size, curvature_size)
        axis = 1 + int(np.argmax(span[1:]))
        needs_split = span[axis] > target * (1 + 1e-12)
        if needs_split and len(ix) >= 2 * minimum:
            order = np.argsort(local[:, axis], kind='stable')
            middle = len(order) // 2
            pending.extend((ix[order[:middle]], ix[order[middle:]]))
        else:
            result.append((ix, frame, origin, dict(
                frame_source='local_sdf_quadratic', curvature_95=kappa,
                tangent_target=target, tangent_span=float(np.max(span[1:])),
                curvature_or_grid_underresolved=bool(needs_split))))
    return result


def _cartesian_groups(indices, xyzn, bins, minimum):
    xyz = xyzn[indices]
    low, span = xyz.min(0), np.maximum(np.ptp(xyz, axis=0), 1e-12)
    cell = np.minimum(np.floor(bins * (xyz - low) / span).astype(int), bins - 1)
    groups = [indices[np.all(cell == key, axis=1)] for key in np.unique(cell, axis=0)]
    while len(groups) > 1 and any(len(group) < minimum for group in groups):
        small = min(range(len(groups)), key=lambda j: len(groups[j]))
        ix = groups.pop(small)
        target = min(range(len(groups)), key=lambda j:
                     np.linalg.norm(xyzn[groups[j]].mean(0) - xyzn[ix].mean(0)))
        groups[target] = np.concatenate((groups[target], ix))
    return [(ix, np.eye(xyzn.shape[1]), xyzn[ix].mean(0),
             dict(frame_source='cartesian', partition_approximation=True)) for ix in groups]


def build_blocks(raw, xyzn, x_input, beta, d_wall_phys, scales, cfg, device, dtype):
    """Build fixed-node spectral blocks without merging fluid and solid shells.

    Tangential grid and fit tolerances are numerical choices not specified by
    the paper. Irregular CSV nodes define an empirical measure unless supplied
    control-volume/quadrature weights are available.
    """
    geo, sc, dim = cfg['geometry'], cfg['spectral'], raw['dim']
    input_scale, input_shift = _network_input_map(xyzn, x_input, scales)
    partition = geo.get('partition', 'tangential_sdf')
    if partition not in ('tangential_sdf', 'cartesian'):
        raise ValueError('geometry.partition must be tangential_sdf or cartesian')
    distances = np.asarray(d_wall_phys, dtype=float)
    if distances.shape != (len(xyzn),) or not np.isfinite(distances).all():
        raise ValueError('SDF must be finite and have one entry per physical node')
    bins = np.asarray(geo['grid_bins'][:dim], dtype=int)
    if len(bins) != dim or np.any(bins < 1):
        raise ValueError('grid_bins must contain one positive integer per coordinate')
    required = max(8, int(np.ceil(sc['quadrature_oversampling'] * sc['min_retained_modes'])))
    preferred = max(int(geo['min_block_points']), required)
    if geo['max_quadrature_points'] < required:
        raise ValueError('max_quadrature_points cannot resolve min_retained_modes')
    rng = np.random.default_rng(cfg['data']['seed'] + 17)
    weights = raw.get('quadrature_weights')
    blocklist = []
    for ci in np.unique(raw['case']):
        rows = np.flatnonzero(raw['case'] == ci)
        velocity = scales['U']
        for key in raw['beta_columns']:
            if key.casefold() in ('u0', 'uin', 'inletvelocity'):
                velocity = max(1e-8, float(np.median(raw['df'].iloc[rows][key])))
        reynolds = scales['rho'] * velocity * scales['L'] / scales['mu']
        delta = scales['L'] * geo['delta_bl_multiplier'] / max(np.sqrt(reynolds), 1.0)
        d = distances[rows]
        shell = np.minimum(np.floor(np.abs(d) / max(delta, 1e-14)).astype(int), geo['kmax_shell'])
        shell[d < 0] = -1 - shell[d < 0]
        jets = None
        if partition == 'tangential_sdf':
            jets = estimate_sdf_geometry(raw['coords'][rows], d,
                neighbors=geo.get('sdf_fit_neighbors', 48),
                max_relative_rmse=geo.get('sdf_fit_max_relative_rmse', 0.05),
                eikonal_tolerance=geo.get('sdf_eikonal_tolerance', 0.35))
            if raw.get('normals') is not None:
                explicit = np.asarray(raw['normals'])[rows]
                norm = np.linalg.norm(explicit, axis=1)
                valid = np.isfinite(explicit).all(axis=1) & (norm > 1e-12)
                jets['normals'][valid] = explicit[valid] / norm[valid, None]
                if raw.get('curvature') is not None:
                    curved = np.abs(np.asarray(raw['curvature'])[rows])
                    usable = valid & np.isfinite(curved)
                    jets['curvature'][usable] = curved[usable]
                    jets['reliable'][usable] = True
        for region in np.unique(shell):
            local_ix = np.flatnonzero(shell == region)
            indices = rows[local_ix]
            near_wall = float(np.min(np.abs(distances[indices]))) <= geo['cheb_buffer_C'] * delta
            if partition == 'tangential_sdf' and near_wall:
                reliable = jets['reliable'][local_ix]
                if not reliable.all():
                    message = (f'Case {ci}, shell {region}: {(~reliable).sum()}/{len(reliable)} '
                               'near-wall nodes have unreliable SDF gradient/curvature fits. '
                               'Provide geometry normals and curvature, denser SDF nodes, or '
                               'explicitly choose partition=cartesian for an approximate run.')
                    if geo.get('require_reliable_sdf_frame', True):
                        raise ValueError(message)
                    warnings.warn(message)
                    groups = _cartesian_groups(indices, xyzn, bins, preferred)
                    for _, _, _, metadata in groups:
                        metadata['unreliable_sdf_frame'] = True
                else:
                    groups = []
                    for ix in _normal_clusters(local_ix, jets['normals'], geo.get('normal_cluster_angle', 35.0)):
                        part = _tangential_groups(ix, raw['coords'][rows], jets['normals'],
                                                 jets['curvature'], bins, geo, preferred)
                        for ixs, frame, origin, metadata in part:
                            metadata['sdf_fit_max_relative_rmse'] = float(np.max(jets['relative_rmse'][ixs]))
                            metadata['tangent_target'] /= scales['L']
                            metadata['tangent_span'] /= scales['L']
                            metadata['frame_source'] = ('csv_normal_sdf_curvature' if raw.get('normals') is not None
                                                        else 'local_sdf_quadratic')
                            groups.append((rows[ixs], frame, origin / scales['L'], metadata))
            else:
                groups = _cartesian_groups(indices, xyzn, bins, preferred)
                if partition == 'tangential_sdf':
                    for _, _, _, metadata in groups:
                        metadata['frame_source'] = 'bulk_cartesian'
            for indices, frame, origin, metadata in groups:
                if len(indices) < required:
                    raise ValueError(f'Case {ci}, shell {region} has {len(indices)} quadrature nodes; '
                                     f'{required} required. Add nodes or reduce minimum modes; '
                                     'cross-shell/solid-fluid merges would change the geometry partition.')
                full_count = len(indices)
                all_indices = indices.copy()
                measure = float(np.sum(weights[indices])) / scales['L']**dim if weights is not None else None
                if full_count > geo['max_quadrature_points']:
                    indices = np.sort(rng.choice(indices, size=geo['max_quadrature_points'], replace=False))
                family = 'chebyshev' if near_wall else 'fourier'
                order = sc['cheb_order'] if family == 'chebyshev' else sc['fourier_order']
                pts = torch.as_tensor(xyzn[indices], device=device, dtype=dtype)
                frame_tensor = torch.as_tensor(frame, device=device, dtype=dtype)
                origin_tensor = torch.as_tensor(origin, device=device, dtype=dtype)
                wt = (torch.as_tensor(np.asarray(weights)[indices] * full_count / len(indices),
                                      device=device, dtype=dtype) if weights is not None else None)
                local = LocalSpectral(pts, family, order, sc['projection_ridge'],
                    sc['min_retained_modes'], sc['quadrature_oversampling'],
                    quadrature_weights=wt, frame=frame_tensor, origin=origin_tensor)
                metadata.update(solid=bool(region < 0), full_node_count=full_count,
                    quadrature_measure='provided_volume_weights' if wt is not None else 'empirical_uniform_nodes',
                    measure_units='dimensionless_volume' if wt is not None else 'empirical')
                block = Block(indices, int(ci), int(region), family, local,
                    torch.as_tensor(distances[indices] / scales['L'], device=device, dtype=dtype),
                    torch.as_tensor(x_input[indices], device=device, dtype=dtype),
                    torch.as_tensor(beta[indices], device=device, dtype=dtype), pts,
                    sigma=0.0, delta_bl=delta / scales['L'], quadrature_weights=wt,
                    frame=frame_tensor, origin=origin_tensor, geometry_metadata=metadata,
                    measure=measure, all_idx=all_indices,
                    input_scale=torch.as_tensor(input_scale, device=device, dtype=dtype),
                    input_shift=torch.as_tensor(input_shift, device=device, dtype=dtype))
                block.refresh_mask_scale(geo.get('mask_sigma_multiplier', 2.0))
                blocklist.append(block)
    if not blocklist:
        raise ValueError('No adequately sampled spectral blocks')
    return blocklist
