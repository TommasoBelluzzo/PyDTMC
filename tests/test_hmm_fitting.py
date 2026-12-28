# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Standard

import itertools as _it
import unittest.mock as _mock

# Libraries

import numpy as _np
import numpy.testing as _npt
import pytest as _pt
import scipy.special as _spc

# Internal

# noinspection PyProtectedMember
from pydtmc import _inference as _i

from pydtmc.hidden_markov_model import (
    HiddenMarkovModel as _HiddenMarkovModel
)

from tests.utilities import (
    assert_stochastic_matrix as _assert_stochastic_matrix
)


#########
# TESTS #
#########

# noinspection PyBroadException
def test_estimate(possible_states, possible_symbols, states, symbols, value):

    if value is None:

        with _pt.raises(Exception):
            _HiddenMarkovModel.estimate(possible_states, possible_symbols, states, symbols)

    else:

        hmm = _HiddenMarkovModel.estimate(possible_states, possible_symbols, states, symbols)

        actual = hmm.p
        expected = _np.array(value[0], dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
        assert _np.all(actual[expected == 0.0] == 0.0)

        actual = hmm.e
        expected = _np.array(value[1], dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
        assert _np.all(actual[expected == 0.0] == 0.0)


# noinspection PyBroadException
def test_fit(fitting_type, possible_states, possible_symbols, symbols, p_guess, e_guess, initial_status, regularization, fitting_param, value):

    p_guess = None if p_guess is None else _np.array(p_guess, dtype=float)
    e_guess = None if e_guess is None else _np.array(e_guess, dtype=float)

    if value is None:

        with _pt.raises(Exception):
            _HiddenMarkovModel.fit(
                fitting_type, possible_states, possible_symbols,
                symbols, p_guess, e_guess,
                initial_status, regularization, fitting_param,
                seed=42
            )

    else:

        hmm = _HiddenMarkovModel.fit(
            fitting_type, possible_states, possible_symbols,
            symbols,
            p_guess, e_guess,
            initial_status, regularization, fitting_param,
            seed=42
        )

        actual = hmm.p
        expected = _np.array(value[0], dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = hmm.e
        expected = _np.array(value[1], dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_fit_baum_welch_small_initial_emission_probability():

    p_guess = [[0.5, 0.5], [0.5, 0.5]]

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        e_guess = [[1.0, 0.0], [1.0 - epsilon, epsilon]]

        hmm = _HiddenMarkovModel.fit(
            'bw', ['S1', 'S2'], ['E1', 'E2'],
            ['E2', 'E1'],
            p_guess=p_guess, e_guess=e_guess,
            initial_status=[1.0 - epsilon, epsilon], regularization=1e-6
        )

        assert _np.all(_np.isfinite(hmm.p)), f'Epsilon: {epsilon}'
        _npt.assert_allclose(_np.sum(hmm.p, axis=1), 1.0, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        assert _np.all(_np.isfinite(hmm.e)), f'Epsilon: {epsilon}'
        _npt.assert_allclose(_np.sum(hmm.e, axis=1), 1.0, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')
        assert hmm.e[0, 1] == 0.0


def test_fit_extreme_regularization():

    possible_states = ['A', 'B']
    possible_symbols = ['X', 'Y']

    p_guess = _np.full((2, 2), 0.5, dtype=float)
    e_guess = _np.full((2, 2), 0.5, dtype=float)

    symbol_sequences = ['X', 'Y', 'X', 'Y']

    for fitting_type in ('bw', 'oem', 'vb'):

        hmm = _HiddenMarkovModel.fit(
            fitting_type, possible_states, possible_symbols,
            symbol_sequences,
            p_guess=p_guess, e_guess=e_guess, regularization=1e308
        )

        actual = hmm.p
        expected = p_guess

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)

        actual = hmm.e
        expected = e_guess

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)


def test_fit_extreme_regularization_support():

    possible_states = ['A', 'B']
    possible_symbols = ['X', 'Y']

    p_guess = _np.eye(2, dtype=float)
    e_guess = _np.full((2, 2), 0.5, dtype=float)

    symbol_sequences = ['X', 'Y', 'X', 'Y']

    for fitting_type in ['bw', 'oem', 'vb']:

        hmm = _HiddenMarkovModel.fit(
            fitting_type, possible_states, possible_symbols,
            symbol_sequences,
            p_guess=p_guess, e_guess=e_guess, regularization=1e308
        )

        actual = hmm.p
        expected = p_guess

        _assert_stochastic_matrix(actual)
        _npt.assert_array_equal(actual, expected)

        actual = hmm.e
        expected = e_guess

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)


def test_fit_hard_assignment_counts():

    p_guess = _np.array([[0.5, 0.5], [0.5, 0.5]], dtype=float)
    e_guess = _np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    cases = [
        (
            [[0, 0, 0, 1, 1, 2, 2], [1, 2, 1, 2]], 0.0,
            [[4.0 / 7.0, 3.0 / 7.0], [0.5, 0.5]],
            [[3.0 / 7.0, 4.0 / 7.0, 0.0], [0.0, 0.0, 1.0]]
        ),
        (
            [[0, 0, 0, 1, 1, 2, 2], [1, 2, 1, 2]], 0.5,
            [[9.0 / 16.0, 7.0 / 16.0], [0.5, 0.5]],
            [[7.0 / 16.0, 9.0 / 16.0, 0.0], [0.0, 0.0, 1.0]]
        ),
        (
            [0, 0, 0, 1, 1, 2, 2], 0.5,
            [[0.75, 0.25], [0.25, 0.75]],
            [[7.0 / 12.0, 5.0 / 12.0, 0.0], [0.0, 0.0, 1.0]]
        )
    ]

    for symbols, regularization, value_p, value_e in cases:

        for fitting_type in ['map', 'mle', 'vit']:

            hmm = _HiddenMarkovModel.fit(
                fitting_type, ['P1', 'P2'], ['E1', 'E2', 'E3'],
                symbols,
                p_guess=p_guess, e_guess=e_guess, regularization=regularization
            )

            actual = hmm.p
            expected = _np.array(value_p, dtype=float)

            _assert_stochastic_matrix(actual)
            _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

            actual = hmm.e
            expected = _np.array(value_e, dtype=float)

            _assert_stochastic_matrix(actual)
            _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_fit_oem_small_transition_emission_probability():

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        p_guess = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        e_guess = [[1.0, 0.0], [1.0 - epsilon, epsilon]]

        hmm = _HiddenMarkovModel.fit(
            'oem', ['S1', 'S2'], ['E1', 'E2'],
            ['E1', 'E2', 'E1'],
            p_guess=p_guess, e_guess=e_guess, initial_status=[1.0, 0.0], regularization=epsilon
        )

        _assert_stochastic_matrix(hmm.p)
        assert hmm.p[1, 0] == 0.0

        _assert_stochastic_matrix(hmm.e)
        assert hmm.e[0, 1] == 0.0


def test_fit_oem_multiple_sequences_small_initial_emission_probability():

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        p_guess = [[0.5, 0.5], [0.5, 0.5]]
        e_guess = [[1.0, 0.0], [1.0 - epsilon, epsilon]]

        hmm = _HiddenMarkovModel.fit(
            'oem', ['S1', 'S2'], ['E1', 'E2'],
            [['E2', 'E1'], ['E1', 'E2'], ['E1', 'E1']],
            p_guess=p_guess, e_guess=e_guess, initial_status=[1.0 - epsilon, epsilon], regularization=1e-6
        )

        assert _np.all(_np.isfinite(hmm.p)), f'Epsilon: {epsilon}'
        _assert_stochastic_matrix(hmm.p)

        assert _np.all(_np.isfinite(hmm.e)), f'Epsilon: {epsilon}'
        _assert_stochastic_matrix(hmm.e)

        assert hmm.e[0, 1] == 0.0


def test_fit_oem_small_initial_emission_probability():

    p_guess = [[0.5, 0.5], [0.5, 0.5]]

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        e_guess = [[1.0, 0.0], [1.0 - epsilon, epsilon]]

        hmm = _HiddenMarkovModel.fit(
            'oem', ['S1', 'S2'], ['E1', 'E2'],
            ['E2', 'E1'],
            p_guess=p_guess, e_guess=e_guess, initial_status=[1.0 - epsilon, epsilon], regularization=1e-6
        )

        assert _np.all(_np.isfinite(hmm.p)), f'Epsilon: {epsilon}'
        _npt.assert_allclose(_np.sum(hmm.p, axis=1), 1.0, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        assert _np.all(_np.isfinite(hmm.e)), f'Epsilon: {epsilon}'
        _npt.assert_allclose(_np.sum(hmm.e, axis=1), 1.0, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        assert hmm.e[0, 1] == 0.0


def test_fit_variational_bayes_log_weights():

    p = _np.array([[0.2, 0.1], [0.4, 0.3]], dtype=float)
    e = _np.array([[0.2, 0.3], [0.3, 0.1]], dtype=float)
    initial_distribution = _np.array([0.6, 0.4], dtype=float)
    symbols = [0, 1, 0]

    expected_p = _np.zeros_like(p, dtype=float)
    expected_e = _np.zeros_like(e, dtype=float)
    expected_partition = 0.0

    for states in _it.product(range(2), repeat=len(symbols)):

        weight = initial_distribution[states[0]] * e[states[0], symbols[0]]

        for t in range(1, len(symbols)):
            weight *= p[states[t - 1], states[t]] * e[states[t], symbols[t]]

        expected_partition += weight

        for t, state in enumerate(states):

            expected_e[state, symbols[t]] += weight

            if t > 0:
                expected_p[states[t - 1], state] += weight

    ll, actual_p, actual_e = _i.hmm_expected_counts(_np.log(p), _np.log(e), initial_distribution, symbols, True)

    actual = ll
    expected = _np.log(expected_partition)

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

    actual = actual_p
    expected = expected_p / expected_partition

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

    actual = actual_e
    expected = expected_e / expected_partition

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_fit_variational_bayes_monotonicity():

    def _kl(kl_prior, kl_posterior):

        kl_prior_totals = _np.sum(kl_prior, axis=1)
        kl_posterior_totals = _np.sum(kl_posterior, axis=1, keepdims=True)

        kl_value = _np.sum(_spc.gammaln(kl_posterior_totals)) - _np.sum(_spc.gammaln(kl_prior_totals))  # pylint: disable=no-member
        kl_value += _np.sum(_spc.gammaln(kl_prior) - _spc.gammaln(kl_posterior))  # pylint: disable=no-member
        kl_value += _np.sum((kl_posterior - kl_prior) * (_spc.digamma(kl_posterior) - _spc.digamma(kl_posterior_totals)))

        return kl_value

    def _expected_counts(ec_p, ec_e, ec_initial_distribution, ec_symbols, ec_log_weights=False):

        ec_result = expected_counts(ec_p, ec_e, ec_initial_distribution, ec_symbols, ec_log_weights)

        assert ec_log_weights
        assert ec_result is not None

        ec_ll, ec_pc, ec_ec = ec_result

        if len(counts) > 0:

            ec_previous_pc, ec_previous_ec = counts[-1]
            ec_p_posterior = p_prior + ec_previous_pc
            ec_e_posterior = e_prior + ec_previous_ec

            ec_actual = ec_p
            ec_expected = _spc.digamma(ec_p_posterior) - _spc.digamma(_np.sum(ec_p_posterior, axis=1, keepdims=True))

            _npt.assert_allclose(ec_actual, ec_expected, rtol=1e-10, atol=1e-12)

            ec_actual = ec_e
            ec_expected = _spc.digamma(ec_e_posterior) - _spc.digamma(_np.sum(ec_e_posterior, axis=1, keepdims=True))

            _npt.assert_allclose(ec_actual, ec_expected, rtol=1e-10, atol=1e-12)

            elbo.append(ec_ll - _kl(p_prior, ec_p_posterior) - _kl(e_prior, ec_e_posterior))

        counts.append((ec_pc, ec_ec))

        return ec_result

    p = _np.array([[0.70, 0.30], [0.25, 0.75]], dtype=float)
    e = _np.array([[0.85, 0.15], [0.20, 0.80]], dtype=float)

    regularization = 4.0
    p_prior = 1.0 + (regularization * p)
    e_prior = 1.0 + (regularization * e)

    counts, elbo = [], []
    expected_counts = _i.hmm_expected_counts

    with _mock.patch.object(_i, 'hmm_expected_counts', side_effect=_expected_counts):

        hmm = _HiddenMarkovModel.fit(
            'vb', ['S1', 'S2'], ['E1', 'E2'],
            [0, 0, 1, 1, 1, 0, 1, 1, 1, 0],
            p_guess=p, e_guess=e, initial_status=[0.6, 0.4], regularization=regularization
        )

    assert len(elbo) >= 2
    assert _np.all(_np.diff(elbo) >= -1e-10)

    p_posterior = p_prior + counts[-1][0]
    e_posterior = e_prior + counts[-1][1]

    actual = hmm.p
    expected = p_posterior / _np.sum(p_posterior, axis=1, keepdims=True)

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

    actual = hmm.e
    expected = e_posterior / _np.sum(e_posterior, axis=1, keepdims=True)

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
