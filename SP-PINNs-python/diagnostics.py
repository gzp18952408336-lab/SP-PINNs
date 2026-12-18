"""Sampled residual kernels from the actual shared-parameter Jacobian."""
from __future__ import annotations

import math
import numpy as np
import torch


def _jacobian_rows(values, parameters):
    """Differentiate residual rows without touching parameter .grad buffers."""
    rows = []
    for i, value in enumerate(values):
        if value.requires_grad:
            gradients = torch.autograd.grad(
                value, parameters, retain_graph=i + 1 < len(values), allow_unused=True)
        else:
            gradients = (None,) * len(parameters)
        rows.append(torch.cat([
            (torch.zeros_like(p) if g is None else g).reshape(-1)
            for p, g in zip(parameters, gradients)]).detach().double().cpu())
    return torch.stack(rows).numpy()


def _spectrum(kernel):
    eigenvalues = np.linalg.eigvalsh((kernel + kernel.T) * 0.5)
    tolerance = max(float(eigenvalues.max(initial=0)) * 1e-10, 1e-20)
    positive = eigenvalues[eigenvalues > tolerance]
    return {
        'eigenvalues': eigenvalues.tolist(),
        'condition_nonzero': float(positive[-1] / positive[0]) if len(positive) else None,
        'numerical_rank': int(len(positive)),
        'rank_threshold': tolerance,
    }


def _cross_block_norm(kernel, counts):
    off_diagonal = kernel.copy()
    start = 0
    for count in counts:
        off_diagonal[start:start + count, start:start + count] = 0
        start += count
    return float(np.linalg.norm(off_diagonal))


def _sobolev_rows(spectral, coefficients, gamma):
    """Factor the same positive quadratic form used by the training loss."""
    factor = spectral.sobolev_factor(gamma)
    return (factor[:, None] * coefficients if factor.ndim == 1
            else factor @ coefficients)


@torch.enable_grad()
def modal_ntk(block, net, Re, cfg, scalar_diffusivity=None, num_modes=8):
    """Compare sampled unweighted and weighted residual kernels; Eqs. (33)-(35).

    ``block`` accepts one block or the full block list. Rows from all sampled
    blocks share the same parameter columns, so cross-block terms are retained.
    The augmented rows factor the PDE and masked Sobolev losses, with modal and
    block reductions matching training. This excludes data, boundary, interface,
    and eddy-viscosity losses; it is not the full training NTK.
    """
    # Import lazily because train imports optional diagnostics only after training.
    from train import evaluate_block_fields

    all_blocks = list(block) if isinstance(block, (list, tuple)) else [block]
    if not all_blocks:
        raise ValueError('At least one spectral block is required for the NTK')
    options = cfg.get('diagnostics', {})
    max_blocks = int(options.get('ntk_max_blocks', 2))
    max_modes = int(options.get('ntk_max_modes_per_block', 8))
    if max_blocks < 1 or max_modes < 1 or int(num_modes) < 1:
        raise ValueError('NTK block and modal sample limits must be positive')
    selected = all_blocks[:max_blocks]
    train = cfg['train']
    spectral_reduction = train.get('spectral_reduction', 'sum')
    block_reduction = train.get('block_reduction', 'sum')
    if spectral_reduction not in ('sum', 'mean') or block_reduction not in ('sum', 'mean'):
        raise ValueError('NTK reductions must be sum or mean')
    block_divisor = len(all_blocks) if block_reduction == 'mean' else 1
    physics_weight = float(train.get('physics_weight', 1.0))
    regularization_weight = float(train.get('regularization_weight', 0.0))
    if (not math.isfinite(physics_weight) or not math.isfinite(regularization_weight)
            or min(physics_weight, regularization_weight) < 0):
        raise ValueError('NTK objective weights must be finite and nonnegative')
    parameters = [p for p in net.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError('NTK requires trainable shared network parameters')

    unweighted_vectors, regularized_vectors, row_counts, mode_counts = [], [], [], []
    weighted_scale, block_measures = [], []
    for local in selected:
        # No EMA update: this uses the fixed modal weights at the diagnostic step.
        fields = evaluate_block_fields(local, net, cfg, Re, scalar_diffusivity)
        coefficients = fields['rcoef']
        modes = min(int(num_modes), max_modes, coefficients.shape[0])
        mode_counts.append(modes)
        selected_coefficients = coefficients[:modes].reshape(-1)
        unweighted_vectors.append(selected_coefficients)
        row_counts.append(selected_coefficients.numel())
        divisor = block_divisor * (coefficients.numel() if spectral_reduction == 'mean' else 1)
        physical_measure = getattr(local, 'measure', None)
        measure = float(physical_measure) if physical_measure is not None else 1.0
        if not math.isfinite(measure) or measure <= 0:
            raise ValueError('Block integration measures must be finite and positive')
        block_measures.append(measure if physical_measure is not None else None)
        adaptive = local.spectral.weights.detach()[:modes]
        if not torch.isfinite(adaptive).all() or (adaptive < 0).any():
            raise ValueError('Adaptive modal weights must be finite and nonnegative')
        weighted_scale.append((physics_weight * measure / divisor * adaptive[:, None])
                              .sqrt().expand(-1, coefficients.shape[1]).reshape(-1))
        regularized = _sobolev_rows(
            local.spectral, fields['masked_coeff'], cfg['spectral']['sobolev_gamma'])
        regularized_vectors.append(regularized[:modes].reshape(-1)
                                   * math.sqrt(regularization_weight * measure / divisor))

    # Construct both kernels in residual space; no parameter-space Hessian is
    # added to a residual-space Gram matrix as the notation in Eq. (35) suggests.
    raw = torch.cat(unweighted_vectors)
    reg = torch.cat(regularized_vectors)
    jacobian = _jacobian_rows(torch.cat([raw, reg]), parameters)
    raw_jacobian = jacobian[:len(raw)]
    reg_jacobian = jacobian[len(raw):]
    scaled_jacobian = raw_jacobian * torch.cat(weighted_scale).double().cpu().numpy()[:, None]
    augmented, offset = [], 0
    for count in row_counts:
        augmented.extend([scaled_jacobian[offset:offset + count],
                          reg_jacobian[offset:offset + count]])
        offset += count
    augmented_jacobian = np.concatenate(augmented, axis=0)
    raw_kernel = raw_jacobian @ raw_jacobian.T
    weighted_kernel = augmented_jacobian @ augmented_jacobian.T
    raw_spectrum = _spectrum(raw_kernel)
    weighted_spectrum = _spectrum(weighted_kernel)
    result = {
        **raw_spectrum,
        'scope': 'sampled_shared_parameter_modal_residuals',
        'objective_coverage': 'PDE + masked Sobolev regularization only',
        'num_blocks_total': len(all_blocks),
        'num_blocks_sampled': len(selected),
        'sampled_block_indices': list(range(len(selected))),
        'sampled_block_families': [local.spectral.family for local in selected],
        'sampled_block_dimensionless_volumes': block_measures,
        'coefficient_inner_product': 'normalized block quadrature; unweighted coefficients retain block-average L2 units',
        'objective_measure': 'physical block volume where available; empirical measure 1 otherwise',
        'num_residual_modes': sum(mode_counts),
        'num_residual_modes_per_block': mode_counts,
        'num_residual_components': len(raw),
        'num_augmented_components': int(len(augmented_jacobian)),
        'num_network_parameters': int(raw_jacobian.shape[1]),
        'cross_block_kernel_frobenius_norm': _cross_block_norm(raw_kernel, row_counts),
        'weighted_cross_block_kernel_frobenius_norm': _cross_block_norm(
            weighted_kernel, [2 * n for n in row_counts]),
        'unweighted': raw_spectrum,
        'weighted_regularized': weighted_spectrum,
        'spectral_reduction': spectral_reduction,
        'block_reduction': block_reduction,
        'loss_row_convention': 'L = ||augmented_residual_rows||^2; K = J J^T (no factor 2)',
        'ema_updated': False,
        'caution': ('Actual shared-parameter Jacobian; sampled leading modal rows only. '
                    'Different row counts and nullspaces prevent interpreting the two '
                    'condition numbers as a guaranteed improvement or as an AD baseline.'),
    }
    if options.get('ntk_return_kernels', False):
        result['unweighted_kernel'] = raw_kernel.tolist()
        result['weighted_regularized_kernel'] = weighted_kernel.tolist()
    return result
