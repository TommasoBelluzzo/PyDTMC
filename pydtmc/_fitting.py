# -*- coding: utf-8 -*-

from __future__ import annotations

__all__ = [
    'hmm_fit',
    'mc_fit_function',
    'mc_fit_sequence'
]


###########
# IMPORTS #
###########

# Libraries

import numpy as _np
import scipy.special as _spc

from scipy.sparse.csgraph import (
    connected_components as _connected_components
)

# Internal

from . import _constants as _c
from . import _custom_types as _ct
from . import _dynamics as _d
from . import _inference as _i
from . import _numerical as _n
from . import _utilities as _u


#############
# FUNCTIONS #
#############

# HMM FITTING

def hmm_fit(
    fitting_type: str, fitting_param: _ct.tany,
    possible_states: _ct.tlist_str, possible_symbols: _ct.tlist_str,
    symbol_sequences: _ct.tlists_int,
    p_guess: _ct.oarray, e_guess: _ct.oarray, initial_distribution: _ct.tarray, regularization: float,
    rng: _ct.trand
) -> _ct.thmm_gen:

    def _common_iterator(ci_fitting_type, ci_p_guess, ci_e_guess, ci_initial_distribution, ci_symbols, ci_regularization, ci_fitting_param):

        ci_p_support, ci_e_support = ci_p_guess > 0.0, ci_e_guess > 0.0
        ci_p, ci_e = _np.zeros_like(ci_p_guess, dtype=float), _np.zeros_like(ci_e_guess, dtype=float)

        ci_ll = None

        for _ in range(ci_fitting_param):

            ci_p_guess_previous, ci_e_guess_previous = ci_p_guess, ci_e_guess

            ci_ll_previous = ci_ll
            ci_ll = 0.0

            ci_p.fill(0.0)
            ci_e.fill(0.0)

            for ci_symbols_current in ci_symbols:

                if ci_fitting_type == 'bw':
                    ci_result = _i.hmm_expected_counts(ci_p_guess, ci_e_guess, ci_initial_distribution, ci_symbols_current, False)
                else:
                    ci_result = _fit_prediction(ci_fitting_type, ci_p_guess, ci_e_guess, ci_initial_distribution, ci_symbols_current)

                if ci_result is None:  # pragma: no cover
                    raise ValueError('The fitting algorithm encountered an observation sequence with zero probability.')

                ci_log_prob_current, ci_p_current, ci_e_current = ci_result

                if not _np.isfinite(ci_log_prob_current):  # pragma: no cover
                    raise ValueError('The fitting algorithm produced a non-finite log likelihood.')

                ci_ll += ci_log_prob_current
                ci_p += ci_p_current
                ci_e += ci_e_current

            if not _np.isfinite(ci_ll):  # pragma: no cover
                raise ValueError('The fitting algorithm produced a non-finite log likelihood.')

            ci_p_guess = _normalize_counts(ci_p, ci_p_support, ci_regularization, 'transition')
            ci_e_guess = _normalize_counts(ci_e, ci_e_support, ci_regularization, 'emission')

            if ci_ll_previous is not None:

                ci_ll_delta = abs(ci_ll - ci_ll_previous) / (1.0 + abs(ci_ll_previous))
                ci_p_delta = _np.max(_np.abs(ci_p_guess - ci_p_guess_previous))
                ci_e_delta = _np.max(_np.abs(ci_e_guess - ci_e_guess_previous))

                if (ci_ll_delta < 1e-6) and (ci_p_delta < 1e-6) and (ci_e_delta < 1e-6):
                    return ci_p_guess, ci_e_guess

        raise ValueError('The fitting algorithm failed to converge.')  # pragma: no cover

    def _fit_online_em(oem_p_guess, oem_e_guess, oem_initial_distribution, oem_symbols, oem_regularization, oem_alpha):

        oem_n, oem_k = oem_e_guess.shape
        oem_p_support, oem_e_support = oem_p_guess > 0.0, oem_e_guess > 0.0

        oem_indices = _np.arange(oem_n)
        oem_threshold = _c.TINY ** 0.25
        oem_step = 0

        for oem_symbols_current in oem_symbols:

            oem_transition_statistics = _np.broadcast_to(oem_p_guess, (oem_n, oem_n, oem_n)).copy()
            oem_emission_statistics = _np.broadcast_to(oem_e_guess, (oem_n, oem_n, oem_k)).copy()

            oem_use_logarithms = False
            oem_filter_log, oem_filter = None, oem_initial_distribution.copy()

            for oem_position, oem_symbol in enumerate(oem_symbols_current):

                oem_backward = None
                oem_gamma = (oem_step + 2.0) ** -oem_alpha
                oem_emission = oem_e_guess[:, oem_symbol]

                if not oem_use_logarithms:

                    oem_use_logarithms = _np.any((oem_filter > 0.0) & (oem_filter < oem_threshold))
                    oem_use_logarithms = oem_use_logarithms or _np.any((oem_emission > 0.0) & (oem_emission < oem_threshold))
                    oem_use_logarithms = oem_use_logarithms or ((oem_position > 0) and _np.any((oem_p_guess > 0.0) & (oem_p_guess < oem_threshold)))

                    if oem_use_logarithms:
                        with _np.errstate(divide='ignore'):
                            oem_filter_log = _np.log(oem_filter)

                if oem_use_logarithms:

                    with _np.errstate(divide='ignore'):
                        oem_e_log = _np.log(oem_emission)

                    if oem_position == 0:
                        oem_joint_log = None
                        oem_prediction_log = oem_filter_log
                    else:

                        with _np.errstate(divide='ignore'):
                            oem_p_log = _np.log(oem_p_guess)

                        oem_joint_log = oem_filter_log[:, _np.newaxis] + oem_p_log
                        oem_prediction_log = _n.logsumexp(oem_joint_log, axis=0)

                    oem_probabilities_log = oem_prediction_log + oem_e_log
                    oem_total_log = _n.logsumexp(oem_probabilities_log)

                    if not _np.isfinite(oem_total_log):  # pragma: no cover
                        raise ValueError('The fitting algorithm encountered an observation sequence with zero probability.')

                    if oem_joint_log is not None:
                        oem_backward = _np.zeros((oem_n, oem_n), dtype=float)
                        oem_valid = _np.isfinite(oem_prediction_log)
                        oem_backward[:, oem_valid] = _np.exp(oem_joint_log[:, oem_valid] - oem_prediction_log[oem_valid][_np.newaxis, :])

                    oem_filter_log = oem_probabilities_log - oem_total_log
                    oem_filter = _np.exp(oem_filter_log)

                else:

                    oem_prediction = oem_filter if oem_position == 0 else _np.dot(oem_filter, oem_p_guess)
                    oem_probabilities = oem_prediction * oem_emission
                    oem_total = _np.sum(oem_probabilities)

                    if (not _np.isfinite(oem_total)) or (oem_total <= 0.0):  # pragma: no cover
                        raise ValueError('The fitting algorithm encountered an observation sequence with zero probability.')

                    if oem_position > 0:

                        oem_backward = _np.divide(
                            oem_filter[:, _np.newaxis] * oem_p_guess,
                            oem_prediction[_np.newaxis, :],
                            out=_np.zeros((oem_n, oem_n), dtype=float),
                            where=oem_prediction[_np.newaxis, :] > 0.0
                        )

                    oem_filter = oem_probabilities / oem_total

                if oem_backward is None:
                    oem_emission_statistics *= 1.0 - oem_gamma
                else:

                    oem_transition_statistics = (1.0 - oem_gamma) * _np.tensordot(_np.transpose(oem_backward), oem_transition_statistics, axes=(1, 0))
                    oem_emission_statistics = (1.0 - oem_gamma) * _np.tensordot(_np.transpose(oem_backward), oem_emission_statistics, axes=(1, 0))

                    for oem_j in range(oem_n):
                        oem_transition_statistics[oem_j, :, oem_j] += oem_gamma * oem_backward[:, oem_j]

                oem_emission_statistics[oem_indices, oem_indices, oem_symbol] += oem_gamma

                oem_p = _np.tensordot(oem_filter, oem_transition_statistics, axes=(0, 0))
                oem_e = _np.tensordot(oem_filter, oem_emission_statistics, axes=(0, 0))

                oem_p_guess = _normalize_counts(oem_p, oem_p_support, oem_regularization, 'transition')
                oem_e_guess = _normalize_counts(oem_e, oem_e_support, oem_regularization, 'emission')

                oem_step += 1

        return oem_p_guess, oem_e_guess

    def _fit_prediction(fp_fitting_type, fp_p_guess, fp_e_guess, fp_initial_distribution, fp_symbols):

        fp_prediction = _d.hmm_predict(fp_fitting_type, fp_p_guess, fp_e_guess, fp_initial_distribution, fp_symbols)

        if fp_prediction is None:  # pragma: no cover
            return None

        fp_n, fp_k = fp_p_guess.shape[0], fp_e_guess.shape[1]
        fp_log_prob, fp_states = fp_prediction
        fp_pc = _n.count_transitions(fp_states, fp_n, 1, True, True)
        fp_ec = _n.count_emissions(fp_states, fp_symbols, fp_n, fp_k)

        return fp_log_prob, fp_pc, fp_ec

    def _fit_variational_bayes(vb_p_base, vb_e_base, vb_p_guess, vb_e_guess, vb_initial_distribution, vb_symbols, vb_regularization, vb_fitting_param):

        vb_p_support, vb_e_support = vb_p_guess > 0.0, vb_e_guess > 0.0
        vb_p_prior = vb_p_posterior = _np.where(vb_p_support, 1.0 + (vb_regularization * vb_p_base), 0.0)
        vb_e_prior = vb_e_posterior = _np.where(vb_e_support, 1.0 + (vb_regularization * vb_e_base), 0.0)
        vb_p_mean, vb_e_mean = vb_p_guess, vb_e_guess

        vb_p_log = _np.full_like(vb_p_guess, -_np.inf, dtype=float)
        _np.log(vb_p_guess, out=vb_p_log, where=vb_p_support)

        vb_e_log = _np.full_like(vb_e_guess, -_np.inf, dtype=float)
        _np.log(vb_e_guess, out=vb_e_log, where=vb_e_support)

        vb_elbo_previous = -_np.inf

        for vb_iteration in range(vb_fitting_param):

            vb_p_counts = _np.zeros_like(vb_p_guess, dtype=float)
            vb_e_counts = _np.zeros_like(vb_e_guess, dtype=float)
            vb_log_partition = 0.0

            for vb_symbols_current in vb_symbols:

                vb_result = _i.hmm_expected_counts(vb_p_log, vb_e_log, vb_initial_distribution, vb_symbols_current, True)

                if vb_result is None:  # pragma: no cover
                    raise ValueError('The fitting algorithm encountered an observation sequence with zero probability.')

                vb_log_current, vb_p_current, vb_e_current = vb_result
                vb_p_counts += vb_p_current
                vb_e_counts += vb_e_current
                vb_log_partition += vb_log_current

            if not _np.isfinite(vb_log_partition):  # pragma: no cover
                raise ValueError('The fitting algorithm produced a non-finite log partition function.')

            if vb_iteration == 0:
                vb_elbo = -_np.inf
            else:
                vb_elbo = vb_log_partition - _n.dirichlet_divergence(vb_p_prior, vb_p_posterior) - _n.dirichlet_divergence(vb_e_prior, vb_e_posterior)

                if not _np.isfinite(vb_elbo):  # pragma: no cover
                    raise ValueError('The fitting algorithm produced a non-finite evidence lower bound.')

            vb_p_posterior = vb_p_prior + _np.where(vb_p_support, vb_p_counts, 0.0)
            vb_e_posterior = vb_e_prior + _np.where(vb_e_support, vb_e_counts, 0.0)

            with _np.errstate(over='ignore'):
                vb_p_totals = _np.sum(vb_p_posterior, axis=1, keepdims=True)
                vb_e_totals = _np.sum(vb_e_posterior, axis=1, keepdims=True)

            if (not _np.all(_np.isfinite(vb_p_totals))) or (not _np.all(_np.isfinite(vb_e_totals))):  # pragma: no cover
                raise ValueError('The fitting algorithm produced invalid Dirichlet concentrations.')

            vb_p_updated = vb_p_posterior / vb_p_totals
            vb_e_updated = vb_e_posterior / vb_e_totals

            if _np.isfinite(vb_elbo_previous):

                vb_elbo_delta = _np.abs(vb_elbo - vb_elbo_previous) / (1.0 + _np.abs(vb_elbo_previous))
                vb_p_delta = _np.max(_np.abs(vb_p_updated - vb_p_mean))
                vb_e_delta = _np.max(_np.abs(vb_e_updated - vb_e_mean))

                if (vb_elbo_delta < 1e-8) and (vb_p_delta < 1e-8) and (vb_e_delta < 1e-8):
                    return vb_p_updated, vb_e_updated

            vb_elbo_previous = vb_elbo
            vb_p_mean, vb_e_mean = vb_p_updated, vb_e_updated

            vb_p_log = _spc.digamma(vb_p_posterior) - _spc.digamma(vb_p_totals)
            vb_e_log = _spc.digamma(vb_e_posterior) - _spc.digamma(vb_e_totals)

        raise ValueError('The fitting algorithm failed to converge.')  # pragma: no cover

    def _normalize_counts(nc_counts, nc_support, nc_regularization, nc_type):

        if (not _np.all(_np.isfinite(nc_counts))) or _np.any(nc_counts < 0.0):  # pragma: no cover
            raise ValueError(f'The fitting algorithm produced invalid {nc_type} counts.')

        nc_weights = _np.copy(nc_counts)

        if nc_regularization > 0.0:
            nc_weights[~nc_support] = 0.0

        nc_scale = _np.maximum(_np.max(nc_weights, axis=1, keepdims=True), nc_regularization)

        if _np.any(nc_scale <= 0.0):  # pragma: no cover
            raise ValueError(f'The fitting algorithm produced zero total {nc_type} counts for at least one state.')

        nc_weights /= nc_scale

        if nc_regularization > 0.0:
            nc_weights += (nc_regularization / nc_scale) * nc_support

        nc_totals = _np.sum(nc_weights, axis=1, keepdims=True)

        if _np.any(nc_totals <= 0.0):  # pragma: no cover
            raise ValueError(f'The fitting algorithm produced zero total {nc_type} counts for at least one state.')

        nc_weights /= nc_totals

        return nc_weights

    n, k = len(possible_states), len(possible_symbols)

    p_base = 1.0 / n if p_guess is None else p_guess
    e_base = 1.0 / k if e_guess is None else e_guess

    if p_guess is None:
        p_guess = rng.dirichlet(_np.ones(n, dtype=float), size=n)

    if e_guess is None:
        e_guess = rng.dirichlet(_np.ones(k, dtype=float), size=n)

    if fitting_type == 'oem':
        result = _fit_online_em(p_guess, e_guess, initial_distribution, symbol_sequences, regularization, fitting_param)
    elif fitting_type == 'vb':
        result = _fit_variational_bayes(p_base, e_base, p_guess, e_guess, initial_distribution, symbol_sequences, regularization, fitting_param)
    else:
        result = _common_iterator(fitting_type, p_guess, e_guess, initial_distribution, symbol_sequences, regularization, fitting_param)

    return result


# MC FITTING

# noinspection PyBroadException
def mc_fit_function(quadrature_type: str, quadrature_interval: _ct.tival, possible_states: _ct.tlist_str, f: _ct.ttfunc) -> _ct.tmc_gen:

    size = len(possible_states)

    a = quadrature_interval[0]
    b = quadrature_interval[1]

    if quadrature_type == 'fejer':

        t1 = _np.arange(size) + 0.5
        t2 = _np.arange(0.0, size, 2.0)
        t3 = _np.concatenate((_np.array([1.0]), -2.0 / (_np.arange(1.0, size - 1.0, 2) * _np.arange(3.0, size + 1.0, 2))))

        nodes = ((b + a) / 2.0) - ((b - a) / 2.0) * _np.cos((_np.pi / size) * t1)
        weights = ((b - a) / size) * _np.cos((_np.pi / size) * _np.outer(t1, t2)) @ t3

    elif quadrature_type in ['gauss-chebyshev', 'gauss-legendre']:

        xl = 0.5 * (b - a)
        xm = 0.5 * (b + a)

        if quadrature_type == 'gauss-chebyshev':
            nodes, weights = _spc.roots_chebyt(size)
            weights *= xl * _np.sqrt(1.0 - nodes**2.0)
        else:
            nodes, weights = _spc.roots_legendre(size)
            weights *= xl

        nodes = xm + (xl * nodes)

    elif quadrature_type == 'niederreiter':

        r = b - a

        nodes = _np.arange(1.0, size + 1.0) * 2.0**0.5
        nodes -= _np.trunc(nodes)
        nodes = a + (nodes * r)

        weights = (r / size) * _np.ones(size, dtype=float)

    elif quadrature_type == 'simpson-rule':

        nodes = _np.linspace(a, b, size)
        step = nodes[1] - nodes[0]

        weights = _np.zeros(size, dtype=float)

        if size == 2:
            weights[:] = step / 2.0
        else:

            size_simpson = size if (size % 2) == 1 else size - 3

            if size_simpson >= 3:
                weights[:size_simpson] = 2.0
                weights[1:size_simpson - 1:2] = 4.0
                weights[0] = weights[size_simpson - 1] = 1.0
                weights[:size_simpson] *= step / 3.0

            if (size % 2) == 0:
                weights[-4:] += (3.0 * step / 8.0) * _np.array([1.0, 3.0, 3.0, 1.0])

    elif quadrature_type == 'trapezoid-rule':

        nodes = _np.linspace(a, b, size)

        weights = (nodes[1] - nodes[0]) * _np.ones(size)
        weights[0] *= 0.5
        weights[-1] *= 0.5

    else:

        bandwidth = (b - a) / size

        nodes = a + (_np.arange(size) + 0.5) * bandwidth
        weights = _np.repeat(bandwidth, size)

    if not _np.all(_np.isfinite(nodes)):  # pragma: no cover
        raise ValueError('The quadrature produced invalid nodes.')

    if not _np.all(_np.isfinite(weights) & (weights >= 0.0)):  # pragma: no cover
        raise ValueError('The quadrature produced invalid weights.')

    p = _np.zeros((size, size), dtype=float)

    for i in range(size):

        node_i = float(nodes[i])

        for j in range(size):

            node_j = float(nodes[j])

            try:
                f_result = f(i, node_i, j, node_j)
            except Exception:  # pragma: no cover
                raise ValueError('The transition function returned an invalid value.') from None

            if (not _u.is_number(f_result)) or (not _np.isfinite(f_result)) or (f_result < 0.0):  # pragma: no cover
                raise ValueError('The transition function returned an invalid value.')

            with _np.errstate(over='ignore', invalid='ignore'):
                weight = float(f_result * weights[j])

            if (not _np.isfinite(weight)) or (weight < 0.0):  # pragma: no cover
                raise ValueError('The transition function produced an invalid transition weight.')

            p[i, j] = weight

    p = _n.normalize_matrix(p, 'uniform')

    return p


def mc_fit_sequence(fitting_type: str, fitting_param: _ct.tany, possible_states: _ct.tlist_str, state_sequences: _ct.tlists_int, lag: int, overlapping: bool) -> _ct.tmc_gen:

    size = len(possible_states)

    counts = _np.zeros((size, size), dtype=float)

    for states in state_sequences:
        counts += _n.count_transitions(states, size, lag, overlapping, True)

    if fitting_type == 'rmle':

        row_counts = _np.sum(counts, axis=1)

        if _np.any(row_counts == 0.0):  # pragma: no cover
            raise ValueError('The reversible maximum-likelihood estimate requires outgoing observations for every state.')

        symmetric_counts = counts + _np.transpose(counts)
        components, _ = _connected_components(symmetric_counts, directed=False)

        if components != 1:  # pragma: no cover
            raise ValueError('Reversible maximum-likelihood estimation requires a connected observation graph.')

        flux = _np.copy(symmetric_counts)
        _np.fill_diagonal(flux, _np.diag(counts))
        flux /= _np.sum(flux)

        converged = False

        for _ in range(fitting_param):

            stationary = _np.sum(flux, axis=1)

            if _np.any(stationary == 0.0):  # pragma: no cover
                raise ValueError('The reversible maximum-likelihood estimate is not identifiable.')

            multipliers = row_counts / stationary
            denominators = multipliers[:, _np.newaxis] + multipliers[_np.newaxis, :]

            updated = symmetric_counts / denominators
            _np.fill_diagonal(updated, _np.diag(counts) / multipliers)

            if not _np.all(_np.isfinite(updated)):  # pragma: no cover
                raise ValueError('Reversible maximum-likelihood estimation produced invalid numerical values.')

            updated_total = _np.sum(updated)

            if not _np.isfinite(updated_total) or (updated_total <= 0.0):  # pragma: no cover
                raise ValueError('Reversible maximum-likelihood estimation produced an invalid flux matrix.')

            updated /= updated_total

            if _np.max(_np.abs(updated - flux)) < 1e-12:
                flux = updated
                converged = True
                break

            flux = updated

        if not converged:  # pragma: no cover
            raise ValueError('Reversible maximum-likelihood estimation did not converge.')

        p = flux / _np.sum(flux, axis=1, keepdims=True)

    else:

        p = counts

        if fitting_type == 'map':
            p += fitting_param - 1.0
        elif fitting_param:
            p += 0.001

        p = _n.normalize_matrix(p, 'uniform')

    return p
