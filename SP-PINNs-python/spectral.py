"""Fixed-node local spectral projection and algebraic derivatives (Eqs. 9–21).

Weighted QR defines a discrete orthonormal basis of the chosen polynomial or
Fourier space. Spatial derivatives use fixed matrices; parameter gradients pass
through the field values and modal coefficients.
"""
from __future__ import annotations

import itertools
import math

import torch


def axes_1d(t, family, order):
    """Return basis values, reference derivatives and integer frequencies."""
    values, derivatives, frequencies = [torch.ones_like(t)], [torch.zeros_like(t)], [0]
    if family == 'chebyshev':
        if order:
            values.append(t)
            derivatives.append(torch.ones_like(t))
            frequencies.append(1)
        for k in range(2, order + 1):
            values.append(2 * t * values[-1] - values[-2])
            derivatives.append(2 * values[-2] + 2 * t * derivatives[-1] - derivatives[-2])
            frequencies.append(k)
    elif family == 'fourier':
        for k in range(1, order + 1):
            angle = math.pi * k * t
            values.extend((torch.cos(angle), torch.sin(angle)))
            derivatives.extend((-math.pi * k * torch.sin(angle), math.pi * k * torch.cos(angle)))
            frequencies.extend((k, k))
    else:
        raise ValueError(f'Unsupported family: {family}')
    return torch.stack(values, 1), torch.stack(derivatives, 1), frequencies


class LocalSpectral:
    """Local discrete L2 projection on global dimensionless coordinates.

    ``frame`` contains orthonormal local axes as columns. Positive quadrature
    weights are normalized within each block; absent weights define an empirical
    node measure rather than a claimed physical volume quadrature.
    """

    def __init__(self, points: torch.Tensor, family: str, order: int, ridge=1e-7,
                 min_modes=8, oversampling=2.0, quadrature_weights=None,
                 frame=None, origin=None):
        if points.ndim != 2 or len(points) < 2 or not points.is_floating_point():
            raise ValueError('points must be a floating-point (nodes, space) tensor')
        if not torch.isfinite(points).all():
            raise ValueError('Collocation coordinates must be finite')
        if order < 0 or int(order) != order or ridge < 0 or oversampling < 1 or min_modes < 1:
            raise ValueError('Invalid spectral order, ridge, oversampling or minimum modes')
        self.family, self.order = family, int(order)
        self.device, self.dtype, self.dim = points.device, points.dtype, points.shape[1]
        self.ridge, self.min_modes, self.oversampling = float(ridge), int(min_modes), float(oversampling)
        self.points = points.detach().clone()
        self.frame = (torch.eye(self.dim, device=self.device, dtype=torch.float64) if frame is None
                      else torch.as_tensor(frame, device=self.device, dtype=torch.float64).detach().clone())
        self.origin = (torch.zeros(self.dim, device=self.device, dtype=torch.float64) if origin is None
                       else torch.as_tensor(origin, device=self.device, dtype=torch.float64).detach().clone())
        identity = torch.eye(self.dim, device=self.device, dtype=torch.float64)
        if self.frame.shape != (self.dim, self.dim) or self.origin.shape != (self.dim,):
            raise ValueError('frame/origin dimensions must match the spatial dimension')
        if not torch.isfinite(self.frame).all() or not torch.isfinite(self.origin).all():
            raise ValueError('frame/origin must be finite')
        if not torch.allclose(self.frame.T @ self.frame, identity, rtol=0, atol=2e-6):
            raise ValueError('frame columns must form an orthonormal local coordinate frame')
        local = (points.detach().double() - self.origin) @ self.frame
        self.lo, self.hi = local.amin(0), local.amax(0)
        self.half, self.center = (self.hi - self.lo) / 2, (self.hi + self.lo) / 2
        if torch.any(self.half <= torch.finfo(torch.float64).eps):
            raise ValueError('Each block needs nonzero extent along every local axis')
        if quadrature_weights is None:
            weights = torch.ones(len(points), device=self.device, dtype=torch.float64)
            self.quadrature_measure = 'empirical_uniform_nodes'
        else:
            weights = torch.as_tensor(quadrature_weights, device=self.device, dtype=torch.float64)
            self.quadrature_measure = 'provided_positive_weights'
        if weights.shape != (len(points),) or not torch.isfinite(weights).all() or torch.any(weights <= 0):
            raise ValueError('quadrature_weights must be finite, positive and have one entry per node')
        self.quadrature_weights = (weights / weights.sum()).detach().clone()
        self.mode_indices, self.frequency_indices, self.group_ends = self._mode_layout()
        raw_phi, raw_dphi, raw_eigenvalues = self.basis(points)
        cap = min(int(len(points) / self.oversampling), raw_phi.shape[1])
        complete = [end for end in self.group_ends if end <= cap]
        self.available_modes = complete[-1] if complete else 0
        if self.available_modes < self.min_modes:
            raise ValueError(f'{len(points)} nodes resolve only {self.available_modes} complete modes '
                             f'at oversampling={oversampling}; at least {min_modes} are required')
        self._full_phi = raw_phi[:, :self.available_modes].detach().clone()
        self._full_dphi = raw_dphi[:, :self.available_modes].detach().clone()
        self._full_mode_eigenvalues = raw_eigenvalues[:self.available_modes].detach().clone()
        self.set_modes(self.available_modes)

    def _mode_layout(self):
        if self.family not in ('chebyshev', 'fourier'):
            raise ValueError(f'Unsupported family: {self.family}')
        frequencies = list(itertools.product(range(self.order + 1), repeat=self.dim))
        frequencies.sort(key=lambda k: (sum(k), sum(j*j for j in k), k))
        indices, labels, ends = [], [], []
        for frequency in frequencies:
            if self.family == 'fourier':
                # All sin/cos tensor partners are retained together: D maps each
                # complete frequency group to itself (Eqs. 12, 13 and 27).
                choices = [(0,) if k == 0 else (2*k-1, 2*k) for k in frequency]
                group = list(itertools.product(*choices))
            else:
                group = [frequency]
            indices.extend(group)
            labels.extend([frequency] * len(group))
            ends.append(len(indices))
        return indices, labels, ends

    def basis(self, points):
        """Evaluate raw candidate functions and global derivatives in float64."""
        local = (points.double() - self.origin) @ self.frame
        reference = (local - self.center) / self.half
        values, derivatives = [], []
        for axis in range(self.dim):
            value, derivative, _ = axes_1d(reference[:, axis], self.family, self.order)
            values.append(value)
            derivatives.append(derivative / self.half[axis])
        phi, dphi, eigenvalues = [], [], []
        for indices, frequency in zip(self.mode_indices, self.frequency_indices):
            value = torch.ones_like(reference[:, 0])
            for axis, index in enumerate(indices):
                value = value * values[axis][:, index]
            phi.append(value)
            gradient = []
            for direction in range(self.dim):
                term = torch.ones_like(value)
                for axis, index in enumerate(indices):
                    term = term * (derivatives[axis][:, index] if axis == direction
                                   else values[axis][:, index])
                gradient.append(term)
            dphi.append(torch.stack(gradient, 1) @ self.frame.T)
            scale = math.pi if self.family == 'fourier' else 1.0
            eigenvalues.append(sum((scale*k/self.half[j])**2 for j, k in enumerate(frequency)))
        return (torch.stack(phi, 1), torch.stack(dphi, 1),
                torch.stack([torch.as_tensor(e, device=self.device, dtype=torch.float64)
                             for e in eigenvalues]))

    def _complete_count(self, count, round_up=False):
        legal = [end for end in self.group_ends if end <= self.available_modes]
        minimum = next(end for end in legal if end >= self.min_modes)
        count = max(minimum, min(int(count), self.available_modes))
        if round_up:
            return next(end for end in legal if end >= count)
        return max(end for end in legal if minimum <= end <= count)

    def set_modes(self, n, matrices=None):
        """Refit a complete nested modal space; reset its adaptive EMA weights."""
        # matrices remains accepted for callers of the former prefix-fit API.
        self.n_modes = n = self._complete_count(n)
        raw_phi, raw_dphi = self._full_phi[:, :n], self._full_dphi[:, :n]
        weighted = self.quadrature_weights.sqrt()[:, None] * raw_phi
        _, triangular = torch.linalg.qr(weighted, mode='reduced')
        singular_values = torch.linalg.svdvals(triangular)
        if singular_values[-1] <= singular_values[0] * 1e-12:
            raise ValueError('Local spectral basis is rank deficient or ill conditioned; '
                             'improve spatial sampling or reduce the candidate order')
        self.basis_condition_number = float(singular_values[0] / singular_values[-1])
        identity = torch.eye(n, device=self.device, dtype=torch.float64)
        self._raw_transform = torch.linalg.solve_triangular(triangular, identity, upper=True).detach()
        phi = raw_phi @ self._raw_transform
        dphi = torch.einsum('qjd,jk->qkd', raw_dphi, self._raw_transform)
        mass = phi.T @ (self.quadrature_weights[:, None] * phi)
        stiffness = torch.einsum('qkd,qjd,q->kj', dphi, dphi, self.quadrature_weights)
        self.discrete_mass = ((mass + mass.T) / 2).detach()
        self.discrete_stiffness = ((stiffness + stiffness.T) / 2).detach()
        self.phi, self.dphi = phi.to(self.dtype).detach(), dphi.to(self.dtype).detach()
        self.mode_eigenvalues = self._full_mode_eigenvalues[:n].to(self.dtype).detach()
        self.projector = torch.linalg.solve(mass + self.ridge * identity,
            phi.T * self.quadrature_weights[None, :]).to(self.dtype).detach()
        mass_values, mass_vectors = torch.linalg.eigh(self.discrete_mass)
        if torch.any(mass_values <= 0):
            raise ValueError('The discrete spectral mass matrix must be positive definite')
        self._mass_half = (mass_vectors * mass_values.sqrt()) @ mass_vectors.T
        mass_inverse_half = (mass_vectors * mass_values.rsqrt()) @ mass_vectors.T
        laplace = mass_inverse_half @ self.discrete_stiffness @ mass_inverse_half
        spectrum, vectors = torch.linalg.eigh((laplace + laplace.T) / 2)
        # These are Ritz eigenvalues of (S,M), not polynomial degree labels.
        self.eigenvalues = spectrum.clamp_min(0).detach()
        self._sobolev_vectors = vectors.detach()
        self._sobolev_cache = {}
        self.ema = None
        self.weights = torch.ones(n, device=self.device, dtype=self.dtype)

    @property
    def resolution_length(self):
        """Return inverse highest retained physical axis wavenumber (Eq. 19).

        Fourier includes pi/half; for polynomials degree/half is a resolution
        estimate, not a claim that Chebyshev functions diagonalize the Laplacian.
        """
        factor = math.pi if self.family == 'fourier' else 1.0
        frequency = torch.tensor(self.frequency_indices[:self.n_modes],
                                 device=self.device, dtype=torch.float64)
        highest = float((factor * frequency / self.half).max())
        return 1.0/highest if highest > 0 else float((2*self.half).max())

    def modal_energy(self, coeff):
        """Return per-mode squared L2 coefficients in the discrete QR basis."""
        return coeff.square() if coeff.ndim == 1 else coeff.square().sum(dim=1)

    def truncate_by_energy(self, values: torch.Tensor, tol: float, min_keep: int):
        """Select Eq. (12)'s finite-spectrum tail without cutting Fourier groups."""
        if not 0 <= tol < 1:
            raise ValueError('Energy-tail tolerance must lie in [0,1)')
        with torch.no_grad():
            energy = self.modal_energy(self.project(values))
            # CUDA cumsum is unavailable in deterministic mode on some PyTorch builds.
            if energy.is_cuda and torch.are_deterministic_algorithms_enabled():
                energy = energy.cpu()
            total = energy.sum()
            if total <= torch.finfo(energy.dtype).tiny:
                return self.n_modes
            tail = (total - torch.cumsum(energy, 0)).clamp_min(0) / total
            candidates = torch.where(tail <= tol)[0]
            count = int(candidates[0]) + 1 if len(candidates) else self.n_modes
            count = self._complete_count(max(int(min_keep), count), round_up=True)
            self.set_modes(count)
        return self.n_modes

    def project(self, values):
        """Apply the fixed weighted projection; retain parameter AD (Eq. 9)."""
        return self.projector @ values

    def reconstruct(self, values):
        return self.phi @ self.project(values)

    def gradient(self, values):
        """Return algebraic derivatives as (nodes, fields, global space)."""
        return self.gradient_from_coeff(self.project(values))

    def gradient_from_coeff(self, coeff):
        return torch.einsum('qkd,kc->qcd', self.dphi, coeff)

    def projected_convective(self, vel, grad_vel):
        """Reproject nonlinear transport on fixed nodes (Eq. 15)."""
        return self.reconstruct(torch.einsum('qd,qcd->qc', vel, grad_vel))

    def viscous_flux_divergence(self, diffusivity, field_gradient):
        """Evaluate sum_i D_i P[a D_i f], including variable a (Eq. 27)."""
        if diffusivity.ndim == 2 and diffusivity.shape[1] == 1:
            diffusivity = diffusivity[:, 0]
        if field_gradient.ndim != 3 or field_gradient.shape[2] != self.dim:
            raise ValueError('field_gradient must have shape (nodes, fields, space)')
        if diffusivity.shape != (field_gradient.shape[0],):
            raise ValueError('diffusivity must have one scalar value per node')
        terms = [self.dphi[:, :, axis] @ self.project(diffusivity[:, None] * field_gradient[:, :, axis])
                 for axis in range(self.dim)]
        return torch.stack(terms, 0).sum(0)

    def update_weight(self, coeff_residual, cfg):
        """Update detached inverse-amplitude modal EMA weights (Eq. 18)."""
        decay, exponent = float(cfg['ema_decay']), float(cfg['adaptive_gamma'])
        low, high = map(float, cfg['spectral_weight_clip'])
        if not 0 <= decay < 1 or exponent < 0 or not 0 < low <= high:
            raise ValueError('Invalid adaptive spectral-weight settings')
        values = coeff_residual.detach().square().mean(1).add(1e-12).sqrt()
        self.ema = values if self.ema is None else decay * self.ema + (1-decay) * values
        weights = (self.ema + 1e-6).pow(-exponent)
        self.weights = (weights / weights.mean().clamp_min(1e-10)).clamp(low, high).detach()

    def sobolev_factor(self, gamma):
        """Return F with ||Fc||² = cᵀ M½(I+M⁻½SM⁻½)^gamma M½c.

        Eqs. (20)–(21) use the physical discrete Laplace spectrum. For Chebyshev
        the paper does not specify an eigenoperator; (S,M) is the stated weak
        H1/L2 convention, extended by spectral powers for other gamma values.
        """
        gamma = float(gamma)
        if gamma < 0 or not math.isfinite(gamma):
            raise ValueError('Sobolev exponent must be finite and nonnegative')
        if gamma not in self._sobolev_cache:
            factor = ((1+self.eigenvalues).pow(gamma/2)[:, None] * self._sobolev_vectors.T) @ self._mass_half
            self._sobolev_cache[gamma] = factor.to(self.dtype).detach()
        return self._sobolev_cache[gamma]

    def sobolev_penalty(self, coeff, gamma):
        """Sum Sobolev energies over modes and fields; apply no hidden mean."""
        return (self.sobolev_factor(gamma) @ coeff).square().sum()

    def sobolev_weights(self, gamma):
        """Return metric diagonal for legacy diagnostics, excluding cross terms.

        Use sobolev_penalty for the loss: a polynomial QR basis generally does
        not diagonalize the weak Laplacian, so diagonal weights are insufficient.
        """
        return self.sobolev_factor(gamma).square().sum(0)

    def evaluate_at(self, points, coeff):
        """Evaluate the retained representation and global gradients off-node."""
        raw_phi, raw_grad, _ = self.basis(points)
        phi = (raw_phi[:, :self.n_modes] @ self._raw_transform).to(coeff.dtype)
        grad = torch.einsum('qjd,jk->qkd', raw_grad[:, :self.n_modes], self._raw_transform).to(coeff.dtype)
        return phi @ coeff, torch.einsum('qkd,kc->qcd', grad, coeff)

    def state_dict(self):
        """Save fixed projection, geometry, truncation and modal EMA state."""
        keys = ('points', 'frame', 'origin', 'lo', 'hi', 'half', 'center', 'quadrature_weights',
                '_full_phi', '_full_dphi', '_full_mode_eigenvalues', '_raw_transform',
                'phi', 'dphi', 'projector', 'mode_eigenvalues', 'discrete_mass',
                'discrete_stiffness', 'eigenvalues', '_mass_half', '_sobolev_vectors',
                'weights', 'ema')
        tensors = {key: (getattr(self, key).detach().cpu().clone() if getattr(self, key) is not None else None)
                   for key in keys}
        metadata = dict(family=self.family, order=self.order, dim=self.dim, ridge=self.ridge,
                        min_modes=self.min_modes, oversampling=self.oversampling,
                        n_modes=self.n_modes, available_modes=self.available_modes,
                        mode_indices=self.mode_indices, frequency_indices=self.frequency_indices,
                        group_ends=self.group_ends, quadrature_measure=self.quadrature_measure,
                        basis_condition_number=self.basis_condition_number)
        return dict(version=2, metadata=metadata, tensors=tensors)

    def load_state_dict(self, state):
        """Restore an existing operator on its current device and field dtype."""
        if state.get('version') != 2:
            raise ValueError('Unsupported local spectral checkpoint version')
        metadata, tensors = state['metadata'], state['tensors']
        if metadata['dim'] != self.dim or metadata['family'] != self.family:
            raise ValueError('Checkpoint spectral family/dimension does not match')
        for key, value in metadata.items():
            setattr(self, key, value)
        field_keys = {'phi', 'dphi', 'projector', 'mode_eigenvalues', 'weights', 'ema', 'points'}
        for key, value in tensors.items():
            setattr(self, key, None if value is None else
                    value.to(device=self.device, dtype=self.dtype if key in field_keys else torch.float64).detach().clone())
        self._sobolev_cache = {}
