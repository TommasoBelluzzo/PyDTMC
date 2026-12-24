# -*- coding: utf-8 -*-

from __future__ import annotations

__all__ = [
    'hmm_decode',
    'hmm_expected_counts',
    'hmm_log_likelihood'
]


###########
# IMPORTS #
###########

# Libraries

import numpy as _np

# Internal

from . import _constants as _c
from . import _custom_types as _ct
from . import _numerical as _n


#############
# FUNCTIONS #
#############

def _hmm_backward(
    p: _ct.tarray, e: _ct.tarray, symbols: _ct.tlist_int, scaling_factors: _ct.tarray,
    use_logarithms: bool, threshold: float = 0.0, interval: int = 1
) -> _ct.oarray:

    n, f = p.shape[1], len(symbols)

    if use_logarithms:

        backward = _np.zeros((n, f), dtype=float)

        for i in reversed(range(f - 1)):

            symbol = symbols[i + 1]
            e_i = e[:, symbol]
            scaling_factor = scaling_factors[i + 1]
            backward_i = backward[:, i + 1]

            backward[:, i] = _n.logsumexp(p + (backward_i + e_i)[_np.newaxis, :], axis=1) - scaling_factor

    else:

        backward = _np.ones((n, f), dtype=float)

        for i in reversed(range(f - 1)):

            symbol = symbols[i + 1]
            e_i = e[:, symbol]
            scaling_factor = scaling_factors[i + 1]
            backward_i = backward[:, i + 1]

            current = _np.dot(p, backward_i * e_i) / scaling_factor

            if (threshold > 0.0) and ((i == 0) or (((f - 1 - i) % interval) == 0)):  # pragma: no cover
                if _np.any((current > 0.0) & (current < threshold)) or _np.any(current > (1.0 / threshold)):
                    return None

            backward[:, i] = current

    return backward


def _hmm_checkpoint_interval(length: int, threshold: float, bound: float) -> int:

    budget = 0.5 * _np.log(threshold)
    interval = length if bound >= 0.0 else max(1, min(length, int(budget / bound)))

    return interval


def _hmm_forward(  # pylint: disable=too-many-return-statements
    p: _ct.tarray, e: _ct.tarray, initial_distribution: _ct.tarray, symbols: _ct.tlist_int,
    use_logarithms: bool, threshold: float = 0.0, interval: int = 1
) -> _ct.otup_any:

    n, f = p.shape[1], len(symbols)

    scaling_factors = _np.zeros(f, dtype=float)
    forward = _np.zeros((n, f), dtype=float)

    if use_logarithms:

        current = initial_distribution + e[:, symbols[0]]

        scaling_factor = _n.logsumexp(current)

        if _np.isneginf(scaling_factor):  # pragma: no cover
            return None

        scaling_factors[0] = scaling_factor
        current -= scaling_factor

        forward[:, 0] = current

        for i in range(1, f):

            current = e[:, symbols[i]] + _n.logsumexp(current[:, _np.newaxis] + p, axis=0)

            scaling_factor = _n.logsumexp(current)

            if _np.isneginf(scaling_factor):  # pragma: no cover
                return None

            scaling_factors[i] = scaling_factor
            current -= scaling_factor

            forward[:, i] = current

        log_probability = float(_np.sum(scaling_factors))

    else:

        current = initial_distribution * e[:, symbols[0]]

        scaling_factor = _np.sum(current)

        if scaling_factor == 0.0:  # pragma: no cover
            return None

        scaling_factors[0] = scaling_factor
        current /= scaling_factor

        if (threshold > 0.0) and ((scaling_factor < threshold) or _np.any((current > 0.0) & (current < threshold))):  # pragma: no cover
            return None

        forward[:, 0] = current

        for i in range(1, f):

            current = e[:, symbols[i]] * _np.dot(current, p)
            scaling_factor = _np.sum(current)

            if scaling_factor == 0.0:  # pragma: no cover
                return None

            scaling_factors[i] = scaling_factor
            current /= scaling_factor

            if (threshold > 0.0) and (((i % interval) == 0) or (i == (f - 1))):  # pragma: no cover
                if (scaling_factor < threshold) or _np.any((current > 0.0) & (current < threshold)):
                    return None

            forward[:, i] = current

        log_probability = float(_np.sum(_np.log(scaling_factors)))

    return log_probability, forward, scaling_factors


def _hmm_inference(p: _ct.tarray, e: _ct.tarray, initial_distribution: _ct.tarray, symbols: _ct.tlist_int, log_weights: bool = False) -> _ct.otup_any:

    probability_parameters = None if log_weights else _hmm_probability_parameters(p, e, initial_distribution, len(symbols))

    if probability_parameters is not None:

        threshold_current, bound, interval_forward = probability_parameters
        interval_backward = 1

        forward_result = _hmm_forward(p, e, initial_distribution, symbols, False, threshold_current, interval_forward)

        if forward_result is not None:

            log_probability, forward, scaling_factors = forward_result

            if bound is not None:
                bound = min(bound, _np.log(_np.min(scaling_factors)))
                interval_backward = _hmm_checkpoint_interval(len(symbols), threshold_current, bound)

            backward = _hmm_backward(p, e, symbols, scaling_factors, False, threshold_current, interval_backward)

            if backward is not None:
                return log_probability, forward, backward, scaling_factors, p, e, False

    if log_weights:
        with _np.errstate(divide='ignore'):
            initial_distribution = _np.log(initial_distribution)
    else:
        p, e, initial_distribution = _hmm_to_logarithms(p, e, initial_distribution)

    forward_result = _hmm_forward(p, e, initial_distribution, symbols, True)

    if forward_result is None:  # pragma: no cover
        return None

    log_probability, forward, scaling_factors = forward_result
    backward = _hmm_backward(p, e, symbols, scaling_factors, True)

    return log_probability, forward, backward, scaling_factors, p, e, True


def _hmm_posterior(forward: _ct.tarray, backward: _ct.tarray, use_logarithms: bool) -> _ct.tarray:

    if use_logarithms:

        posterior = forward + backward
        posterior -= _n.logsumexp(posterior, axis=0)
        posterior = _np.exp(posterior)

    else:

        posterior = _np.multiply(forward, backward)
        posterior /= _np.sum(posterior, axis=0)

    return posterior


def _hmm_posterior_transitions(
    p: _ct.tarray, e: _ct.tarray, symbols: _ct.tlist_int,
    forward: _ct.tarray, backward: _ct.tarray, scaling_factors: _ct.tarray,
    use_logarithms: bool, accumulate: bool
) -> _ct.tarray:

    n, f = p.shape[1], len(symbols)

    if accumulate:
        transitions = _np.zeros((n, n), dtype=float)
    else:
        transitions = _np.zeros((n, n, f - 1), dtype=float)

    if use_logarithms:

        for i in range(1, f):

            source = forward[:, i - 1, _np.newaxis]
            destination = (e[:, symbols[i]] + backward[:, i])[_np.newaxis, :]

            current = source + p + destination
            current -= _n.logsumexp(current)
            current = _np.exp(current)

            if accumulate:
                transitions += current
            else:
                transitions[:, :, i - 1] = current

    else:

        for i in range(1, f):

            source = forward[:, i - 1, _np.newaxis]
            destination = (e[:, symbols[i]] * backward[:, i])[_np.newaxis, :]

            current = (source * p * destination) / scaling_factors[i]

            if accumulate:
                transitions += current
            else:
                transitions[:, :, i - 1] = current

    return transitions


def _hmm_probability_parameters(p: _ct.tarray, e: _ct.tarray, initial_distribution: _ct.tarray, length: int) -> _ct.otup_any:

    p_positive = p[p > 0.0]
    e_positive = e[e > 0.0]
    initial_positive = initial_distribution[initial_distribution > 0.0]

    p_min = float(_np.min(p_positive))
    e_min = float(_np.min(e_positive))
    initial_min = float(_np.min(initial_positive))

    threshold = _c.TINY ** 0.125

    if min(p_min, e_min, initial_min) < threshold:
        return None

    if p_positive.size == p.size:
        return 0.0, None, 1

    bound = _np.log(p_min * e_min)
    interval = _hmm_checkpoint_interval(length, threshold, bound)

    return threshold, bound, interval


def _hmm_to_logarithms(p: _ct.tarray, e: _ct.tarray, initial_distribution: _ct.tarray) -> _ct.ttup_array:

    with _np.errstate(divide='ignore'):
        p = _np.log(p)
        e = _np.log(e)
        initial_distribution = _np.log(initial_distribution)

    return p, e, initial_distribution


def hmm_decode(p: _ct.tarray, e: _ct.tarray, initial_distribution: _ct.tarray, symbols: _ct.tlist_int, use_scaling: bool, compute_transitions: bool) -> _ct.ohmm_dec:

    inference = _hmm_inference(p, e, initial_distribution, symbols, False)

    if inference is None:  # pragma: no cover
        return None

    log_probability, forward, backward, scaling_factors, p, e, use_logarithms = inference
    posterior = _hmm_posterior(forward, backward, use_logarithms)

    if compute_transitions:
        posterior_transitions = _hmm_posterior_transitions(p, e, symbols, forward, backward, scaling_factors, use_logarithms, False)
    else:
        posterior_transitions = None

    if use_logarithms:

        if use_scaling:
            scaling_factors = _np.exp(scaling_factors)
        else:

            backward_scale = _np.concatenate((_np.cumsum(scaling_factors[:0:-1])[::-1], [0.0]))
            backward += backward_scale[_np.newaxis, :]

            forward_scale = _np.cumsum(scaling_factors)
            forward += forward_scale[_np.newaxis, :]

            scaling_factors = None

        with _np.errstate(over='ignore', under='ignore'):
            backward = _np.exp(backward)
            forward = _np.exp(forward)

    elif not use_scaling:

        scaling_factors_log = _np.log(scaling_factors)

        backward_scale = _np.concatenate((_np.cumsum(scaling_factors_log[:0:-1])[::-1], [0.0]))
        forward_scale = _np.cumsum(scaling_factors_log)

        with _np.errstate(divide='ignore', under='ignore'):
            backward = _np.exp(_np.log(backward) + backward_scale[_np.newaxis, :])
            forward = _np.exp(_np.log(forward) + forward_scale[_np.newaxis, :])

        scaling_factors = None

    return log_probability, posterior, posterior_transitions, backward, forward, scaling_factors


def hmm_expected_counts(p: _ct.tarray, e: _ct.tarray, initial_distribution: _ct.tarray, symbols: _ct.tlist_int, log_weights: bool) -> _ct.otup_any:

    inference = _hmm_inference(p, e, initial_distribution, symbols, log_weights)

    if inference is None:  # pragma: no cover
        return None

    log_probability, forward, backward, scaling_factors, p_current, e_current, use_logarithms = inference
    posterior = _hmm_posterior(forward, backward, use_logarithms)

    pc = _hmm_posterior_transitions(p_current, e_current, symbols, forward, backward, scaling_factors, use_logarithms, True)
    ec = _np.zeros_like(e)

    symbols_array = _np.asarray(symbols, dtype=int)
    _np.add.at(_np.transpose(ec), symbols_array, _np.transpose(posterior))

    return log_probability, pc, ec


def hmm_log_likelihood(p: _ct.tarray, e: _ct.tarray, initial_distribution: _ct.tarray, symbols: _ct.tlist_int) -> _ct.ofloat:

    f = len(symbols)
    scaling_factors = _np.zeros(f, dtype=float)

    probability_parameters = _hmm_probability_parameters(p, e, initial_distribution, f)

    if probability_parameters is not None:

        threshold, _, interval = probability_parameters
        current = initial_distribution * e[:, symbols[0]]

        for i in range(f):

            if i > 0:
                current = e[:, symbols[i]] * _np.dot(current, p)

            scaling_factor = _np.sum(current)

            if scaling_factor == 0.0:  # pragma: no cover
                break

            scaling_factors[i] = scaling_factor
            current /= scaling_factor

            if (threshold > 0.0) and (((i % interval) == 0) or (i == (f - 1))):  # pragma: no cover
                if (scaling_factor < threshold) or _np.any((current > 0.0) & (current < threshold)):
                    break

        else:

            return float(_np.sum(_np.log(scaling_factors)))

    p, e, initial_distribution = _hmm_to_logarithms(p, e, initial_distribution)
    current = initial_distribution + e[:, symbols[0]]

    for i in range(f):

        if i > 0:
            current = e[:, symbols[i]] + _n.logsumexp(current[:, _np.newaxis] + p, axis=0)

        scaling_factor = _n.logsumexp(current)

        if _np.isneginf(scaling_factor):  # pragma: no cover
            return None

        scaling_factors[i] = scaling_factor
        current -= scaling_factor

    log_probability = float(_np.sum(scaling_factors))

    return log_probability
