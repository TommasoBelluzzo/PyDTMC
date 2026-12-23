# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Standard

import math as _mt

# Libraries

import numpy as _np
import numpy.linalg as _npl
import numpy.testing as _npt

# Internal

from pydtmc.assessments import (
    assess_change_point as _assess_change_point,
    assess_hidden_states as _assess_hidden_states,
    assess_homogeneity as _assess_homogeneity,
    assess_independence as _assess_independence,
    assess_markov_property as _assess_markov_property,
    assess_multistep_consistency as _assess_multistep_consistency,
    assess_order as _assess_order,
    assess_stationarity as _assess_stationarity,
    assess_theoretical_compatibility as _assess_theoretical_compatibility,
    assess_time_homogeneity as _assess_time_homogeneity,
    assess_transition_covariance as _assess_transition_covariance,
    assess_vamp_score as _assess_vamp_score
)

from pydtmc.markov_chain import (
    MarkovChain as _MarkovChain
)


#########
# TESTS #
#########

def _extract_data_change_point(result, value):

    actual_change_point, actual_p_value, actual_statistic = result
    actual_p_value = 'NaN' if _mt.isnan(actual_p_value) else round(actual_p_value, 8)
    actual_statistic = 'NaN' if _mt.isnan(actual_statistic) else round(actual_statistic, 8)

    expected_first_element, expected_p_value, expected_statistic = tuple(value)
    expected_p_value = 'NaN' if _mt.isnan(expected_p_value) else round(expected_p_value, 8)
    expected_statistic = 'NaN' if _mt.isnan(expected_statistic) else round(expected_statistic, 8)

    actual = (actual_change_point, actual_p_value, actual_statistic)
    expected = (expected_first_element, expected_p_value, expected_statistic)

    return actual, expected


def _extract_data_count(result, value):

    actual_order, actual_scores = result
    actual_scores = {int(k): round(v, 8) for k, v in actual_scores.items()}

    expected_order, expected_scores = tuple(value)
    expected_scores = {int(k): v for k, v in expected_scores.items()}

    actual = (actual_order, actual_scores)
    expected = (expected_order, expected_scores)

    return actual, expected


def _extract_data_statistic(result, value):

    actual_rejection, actual_p_value, stats = result
    actual_p_value = 'NaN' if _mt.isnan(actual_p_value) else round(actual_p_value, 8)
    actual_statistic = 'NaN' if _mt.isnan(stats['statistic']) else round(stats['statistic'], 8)
    actual_dof = 'NaN' if _mt.isnan(stats['dof']) else stats['dof']

    expected_rejection, expected_p_value, expected_statistic, expected_dof = tuple(value)
    expected_p_value = 'NaN' if _mt.isnan(expected_p_value) else expected_p_value
    expected_statistic = 'NaN' if _mt.isnan(expected_statistic) else expected_statistic
    expected_dof = 'NaN' if _mt.isnan(expected_dof) else expected_dof

    actual = (actual_rejection, actual_p_value, actual_statistic, actual_dof)
    expected = (expected_rejection, expected_p_value, expected_statistic, expected_dof)

    return actual, expected


def test_assess_change_point(possible_states, states, significance, value):

    result = _assess_change_point(possible_states, states, significance, simulations=100, seed=7331)
    actual, expected = _extract_data_change_point(result, value)

    assert actual == expected


def test_assess_hidden_states(possible_symbols, symbols, maximum_hidden_states, criterion, restarts, seed, value):

    result = _assess_hidden_states(possible_symbols, symbols, maximum_hidden_states, criterion, restarts, seed)
    actual, expected = _extract_data_count(result, value)

    assert actual == expected


def test_assess_homogeneity(possible_states, state_sequences, significance, value):

    result = _assess_homogeneity(possible_states, state_sequences, significance)
    actual, expected = _extract_data_statistic(result, value)

    assert actual == expected


def test_assess_independence(possible_states, states, method, significance, value):

    if method == 'simulation':
        result = _assess_independence(possible_states, states, method, significance, simulations=100, seed=7331)
    else:
        result = _assess_independence(possible_states, states, method, significance)

    actual, expected = _extract_data_statistic(result, value)

    assert actual == expected


def test_assess_markov_property(possible_states, states, method, significance, value):

    if method == 'simulation':
        result = _assess_markov_property(possible_states, states, method, significance, simulations=100, seed=7331)
    else:
        result = _assess_markov_property(possible_states, states, method, significance)

    actual, expected = _extract_data_statistic(result, value)

    assert actual == expected


def test_assess_multistep_consistency(possible_states, states, maximum_lag, overlapping, significance, value):

    result = _assess_multistep_consistency(possible_states, states, maximum_lag, overlapping, significance, simulations=100, seed=7331)

    for lag, (rejection, p_value, stats) in result.items():

        actual = (rejection, p_value, stats['statistic'], stats['p_value_raw'])
        expected = value[str(lag)]

        assert actual[0] is expected[0]

        for actual_i, expected_i in zip(actual[1:], expected[1:]):
            assert (_mt.isnan(actual_i) if _mt.isnan(expected_i) else _np.isclose(actual_i, expected_i, rtol=0.0, atol=1e-8))


def test_assess_multistep_consistency_invariants():

    possible_states = ['A', 'B']
    states = [0, 0, 1, 1] * 12
    maximum_lag, overlapping = 5, False
    significance = 0.05
    simulations, seed = 100, 42

    result = _assess_multistep_consistency(possible_states, states, maximum_lag, overlapping, significance, simulations, seed)
    assert list(result.keys()) == list(range(2, maximum_lag + 1))

    result_repeated = _assess_multistep_consistency(possible_states, states, maximum_lag, overlapping, significance, simulations, seed)
    assert result == result_repeated

    result_variation = _assess_multistep_consistency(['A', 'B', 'C'], states, maximum_lag, overlapping, significance, simulations, seed)
    assert result == result_variation

    counts = _np.zeros((2, 2))
    _np.add.at(counts, (states[:-1], states[1:]), 1)

    p = counts / counts.sum(axis=1, keepdims=True)

    for lag, (rejection, p_value, statistics) in result.items():

        mc = _MarkovChain(_npl.matrix_power(p, lag), possible_states)
        _, _, compatibility = _assess_theoretical_compatibility(mc, states[::lag])

        assert _np.isclose(statistics['statistic'], compatibility['statistic'], rtol=1e-10, atol=1e-12)
        assert 0.0 < statistics['p_value_raw'] <= p_value <= 1.0
        assert rejection == (p_value < significance)


def test_assess_order(possible_states, states, maximum_order, criterion, value):

    result = _assess_order(possible_states, states, maximum_order, criterion)
    actual, expected = _extract_data_count(result, value)

    assert actual == expected


def test_assess_stationarity(p, possible_states, state_sequences, significance, value):

    mc = _MarkovChain(p, possible_states)

    result = _assess_stationarity(mc, state_sequences, significance)
    actual, expected = _extract_data_statistic(result, value)

    assert actual == expected


def test_assess_theoretical_compatibility(p, possible_states, states, significance, value):

    mc = _MarkovChain(p, possible_states)

    result = _assess_theoretical_compatibility(mc, states, significance)
    actual, expected = _extract_data_statistic(result, value)

    assert actual == expected


def test_assess_time_homogeneity(possible_states, states, blocks, significance, value):

    result = _assess_time_homogeneity(possible_states, states, blocks, significance)
    actual, expected = _extract_data_statistic(result, value)

    assert actual == expected


def test_assess_transition_covariance(possible_states, state_sequences, prior, state, lag, overlapping, value):

    actual = _assess_transition_covariance(possible_states, state_sequences, prior, state, lag, overlapping)
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    matrices = actual if state is None else actual[_np.newaxis, :, :]

    for matrix in matrices:

        _npt.assert_array_equal(matrix, _np.transpose(matrix))
        _npt.assert_allclose(_np.sum(matrix, axis=1), 0.0, rtol=0.0, atol=1e-12)

        assert _np.all(_np.diag(matrix) >= 0.0)
        assert _np.all(_npl.eigvalsh(matrix) >= -1e-12)


def test_assess_vamp_score(method, possible_states, state_sequences, lag, center, value):

    actual = _assess_vamp_score(method, possible_states, state_sequences, lag, center)
    expected = value

    assert _np.isclose(actual, expected, rtol=0.0, atol=1e-8)
