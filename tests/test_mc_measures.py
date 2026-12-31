# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Standard

import ast as _ast

# Libraries

import numpy as _np
import numpy.random as _npr
import numpy.testing as _npt
import pytest as _pt
import scipy.special as _spc

# Internal

from pydtmc.markov_chain import (
    MarkovChain as _MarkovChain
)

from tests.utilities import (
    assert_stochastic_matrix as _assert_stochastic_matrix
)


#########
# TESTS #
#########

def test_absorption_probabilities(p, initial_distribution, value):

    mc = _MarkovChain(p)

    actual = mc.absorption_probabilities(initial_distribution)
    expected = value

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_absorption_probabilities_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - 3.0 * epsilon, epsilon, 2.0 * epsilon], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.absorption_probabilities()
        expected = _np.array([[1.0 / 3.0], [2.0 / 3.0]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_absorption_probabilities_subnormal_escape_probability():

    epsilon = 1e-310
    p = [[1.0, 0.0, epsilon, 2.0 * epsilon], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    mc = _MarkovChain(p)

    actual = mc.absorption_probabilities()
    expected = _np.array([[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)

    actual = mc.hitting_probabilities(2)
    expected = _np.array([1.0 / 3.0, 1.0 / 3.0, 1.0, 0.0], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


def test_absorption_times(p, value_mean, value_variance):

    mc = _MarkovChain(p)

    actual = mc.absorption_times('mean')
    expected = value_mean

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    if mc.is_absorbing and (len(mc.transient_states) > 0):

        actual = actual.size
        expected = len(mc.transient_states)

        assert actual == expected

    actual = mc.absorption_times('variance')
    expected = value_variance

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8, equal_nan=True)
    else:
        assert actual == expected


def test_absorption_times_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.absorption_times('mean')
        expected = _np.array([1.0 / epsilon], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_committor_probabilities(p, states1, states2, value_backward, value_forward):

    mc = _MarkovChain(p)

    actual = mc.committor_probabilities('backward', states1, states2)
    expected = value_backward

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.committor_probabilities('forward', states1, states2)
    expected = value_forward

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_committor_probabilities_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - 3.0 * epsilon, epsilon, 2.0 * epsilon], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.committor_probabilities('forward', 1, 2)
        expected = _np.array([2.0 / 3.0, 0.0, 1.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_commute_times_between(p, origins, targets, value_mean, value_variance):

    mc = _MarkovChain(p)

    actual = mc.commute_times_between('mean', origins, targets)
    expected = value_mean

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.commute_times_between('variance', origins, targets)
    expected = value_variance

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_commute_times_between_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.commute_times_between('mean', 0, 1)
        expected = 2.0 / epsilon

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_commute_first_passage_and_recurrence_nearly_closed_class():

    for epsilon in [0.05, 1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        mc = _MarkovChain([
            [0.5, 0.5, 0.0],
            [0.5, 0.5 - epsilon, epsilon],
            [1.0, 0.0, 0.0]
        ])

        mean = 2.0 / epsilon
        variance = (4.0 / epsilon**2.0) + (2.0 / epsilon)

        actual = mc.first_passage_times_to('mean', 2)
        expected = _np.array([mean + 2.0, mean, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.first_passage_times_to('variance', 2)
        expected = _np.array([variance + 2.0, variance, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.commute_times_between('mean', 0, 2)
        expected = mean + 3.0

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.commute_times_between('variance', 0, 2)
        expected = variance + 2.0

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.commute_times_to('mean', 2)
        expected = _np.array([mean + 3.0, mean + 3.0, 0.0])

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.commute_times_to('variance', 2)
        expected = _np.array([variance + 2.0, variance + 2.0, 0.0])

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.recurrence_times('variance')[2]
        expected = variance + 2.0

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_commute_times_to(p, targets, value_mean, value_variance):

    mc = _MarkovChain(p)

    actual = mc.commute_times_to('mean', targets)
    expected = value_mean

    if (actual is not None) and (expected is not None):

        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        if expected.ndim == 2:

            expected = _np.transpose(actual)
            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    else:
        assert actual == expected

    actual = mc.commute_times_to('variance', targets)
    expected = value_variance

    if (actual is not None) and (expected is not None):

        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8, equal_nan=True)

        if expected.ndim == 2:

            expected = _np.transpose(actual)
            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    else:
        assert actual == expected


def test_commute_times_to_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.commute_times_to('mean', 1)
        expected = _np.array([2.0 / epsilon, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_conductance(p, states, value):

    mc = _MarkovChain(p)

    actual = mc.conductance(states)
    expected = value

    if (actual is not None) and (expected is not None):
        assert 0.0 <= actual <= 1.0
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_conductance_small_stationary_flux():

    a, b = 1e-175, 1e-30
    mc = _MarkovChain([[1.0, a, 0.0], [1.0, 0.0, a], [b, 0.0, 1.0]])

    assert mc.pi[0][2] > 0.0

    actual = mc.conductance(2)
    expected = b

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)

    actual = mc.global_conductance
    expected = b

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


def test_cumulants(p, order, observable, observable_param, value):

    mc = _MarkovChain(p)

    actual = mc.cumulants(order, observable, observable_param)
    expected = value

    if (actual is not None) and (expected is not None):
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_cumulants_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.cumulants(2, 'state_occupation', 0)
        expected = _np.array([0.5, (1.0 - epsilon) / (4.0 * epsilon)], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_cumulants_nearly_disconnected_reversible():

    for epsilon in [1e-6, 1e-12, 2.0**-53, 2.0**-54, 1e-18, 1e-100]:

        p = _np.array([[0.125 - epsilon, 0.875, epsilon, 0.0], [0.875, 0.125 - epsilon, 0.0, epsilon], [epsilon, 0.0, 0.125 - epsilon, 0.875], [0.0, epsilon, 0.875, 0.125 - epsilon]])
        g = _np.tile([1.0, 1.0, 0.0, 0.0], (4, 1))
        expected = _np.array([0.5, (1.0 - epsilon) / (4.0 * epsilon)], dtype=float)

        for indices in [(0, 1, 2, 3), (3, 1, 0, 2)]:

            mc = _MarkovChain(p[_np.ix_(indices, indices)])
            observable = g[_np.ix_(indices, indices)]

            actual = mc.cumulants(1, observable)
            _npt.assert_allclose(actual, expected[:1], rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

            actual = mc.cumulants(2, observable)
            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_cumulants_nearly_disconnected_fast_observable():

    g = _np.tile([1.0, 0.0, 1.0, 0.0], (4, 1))

    for epsilon in [1e-6, 1e-12, 2.0**-53, 2.0**-54, 1e-18, 1e-100]:

        p = [[0.125 - epsilon, 0.875, epsilon, 0.0], [0.875, 0.125 - epsilon, 0.0, epsilon], [epsilon, 0.0, 0.125 - epsilon, 0.875], [0.0, epsilon, 0.875, 0.125 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.cumulants(2, g)
        expected = _np.array([0.5, 1.0 / 28.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_elasticity(p, state, value):

    mc = _MarkovChain(p)

    actual = mc.elasticity(state)
    expected = value

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_elasticity_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.elasticity(0)
        expected = _np.array([[1.0 - epsilon, -epsilon], [epsilon, -(1.0 - epsilon)]], dtype=float) / (4.0 * epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'State: 0, Epsilon: {epsilon}')

        actual = mc.elasticity(1)
        expected = _np.array([[1.0 - epsilon, -epsilon], [epsilon, -(1.0 - epsilon)]], dtype=float) / (-4.0 * epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'State: 1, Epsilon: {epsilon}')


def test_elasticity_relative_perturbation():

    p = _np.array([[0.6, 0.3, 0.1], [0.2, 0.3, 0.5], [0.4, 0.1, 0.5]], dtype=float)
    mc = _MarkovChain(p, ['A', 'B', 'C'])
    epsilon = 1e-5

    actual = mc.elasticity('B')
    expected = _np.zeros_like(p)

    for i in range(3):
        for j in range(3):

            p1, p2 = p.copy(), p.copy()
            direction = -mc.pi[0].copy()
            direction[j] += 1.0
            p1[i, :] += epsilon * p[i, j] * direction
            p2[i, :] -= epsilon * p[i, j] * direction

            expected[i, j] = (_MarkovChain(p1).pi[0][1] - _MarkovChain(p2).pi[0][1]) / (2.0 * epsilon * mc.pi[0][1])

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_expected_rewards(p, steps, rewards, discount_factor, value):

    mc = _MarkovChain(p)

    actual = mc.expected_rewards(steps, rewards, discount_factor)
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_expected_transitions(p, steps, initial_distribution, value):

    mc = _MarkovChain(p)

    actual = mc.expected_transitions(steps, initial_distribution)
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = _np.sum(actual)
    expected = float(steps)

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_expected_visits(p, steps, discount_factor, value):

    mc = _MarkovChain(p)

    actual = mc.expected_visits(steps, discount_factor)
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_expected_visits_discount_factor_close_to_one():

    discount_factor = _np.nextafter(1.0, 0.0)
    gap = 1.0 - discount_factor

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        denominator = gap + (discount_factor * epsilon)
        e1 = discount_factor * (1.0 - epsilon) / denominator
        e2 = discount_factor * epsilon / (gap * denominator)
        e3 = discount_factor / gap

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.expected_visits(discount_factor=discount_factor)
        expected = _np.array([[e1, e2], [0.0, e3]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_expected_visits_nearly_undiscounted():

    discount_factor = _np.nextafter(1.0, 0.0)
    discounted_visit = discount_factor / (2.0 * (1.0 - discount_factor))

    p = [[0.5, 0.5], [0.5, 0.5]]
    mc = _MarkovChain(p)

    actual = mc.expected_visits(discount_factor=discount_factor)
    expected = _np.full((2, 2), discounted_visit, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


def test_expected_visits_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.expected_visits()
        expected = _np.array([[(1.0 / epsilon) - 1.0, _np.inf], [0.0, _np.inf]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_expected_visits_small_return_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        e1 = epsilon / (1.0 - epsilon)
        e2 = 1.0 / (1.0 - epsilon)

        p = [[epsilon, 1.0 - epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.expected_visits()
        expected = _np.array([[e1, _np.inf], [0.0, _np.inf]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        p = [[0.0, 1.0, 0.0], [epsilon, 0.0, 1.0 - epsilon], [0.0, 0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.expected_visits()
        expected = _np.array([[e1, e2, _np.inf], [e1, e1, _np.inf], [0.0, 0.0, _np.inf]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_first_passage_probabilities(p, steps, initial_state, first_passage_states, value):

    mc = _MarkovChain(p)

    actual = mc.first_passage_probabilities(steps, initial_state, first_passage_states)
    expected = _np.array(value, dtype=float)

    if first_passage_states is None:
        assert actual.shape == (steps, mc.size)
    else:
        assert actual.size == steps

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_first_passage_reward(p, steps, initial_state, first_passage_states, rewards, value):

    mc = _MarkovChain(p)

    actual = mc.first_passage_reward(steps, initial_state, first_passage_states, rewards)
    expected = value

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_first_passage_times_between(p, origins, targets, value_mean, value_variance):

    mc = _MarkovChain(p)

    actual = mc.first_passage_times_between('mean', origins, targets)
    expected = value_mean

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.first_passage_times_between('variance', origins, targets)
    expected = value_variance

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_first_passage_times_to(p, targets, value_mean, value_variance):

    mc = _MarkovChain(p)

    actual = mc.first_passage_times_to('mean', targets)
    expected = value_mean

    if (actual is not None) and (expected is not None):

        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        if targets is None:

            expected = _np.dot(mc.p, expected) + _np.ones((mc.size, mc.size), dtype=float) - _np.diag(mc.recurrence_times('mean'))
            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    else:
        assert actual == expected

    actual = mc.first_passage_times_to('variance', targets)
    expected = value_variance

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8, equal_nan=True)
    else:
        assert actual == expected


def test_first_passage_times_to_heterogeneous_transition_probabilities():

    a = 0.25

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        e1 = (1.0 / a) + (2.0 / epsilon)
        e2 = (2.0 / a) + (1.0 / epsilon)

        p = [[1.0 - a, a, 0.0], [a, 1.0 - a - epsilon, epsilon], [0.0, epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.first_passage_times_to('mean')
        expected = _np.array([[0.0, 1.0 / a, e1], [2.0 / a, 0.0, 2.0 / epsilon], [e2, 1.0 / epsilon, 0.0]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_first_passage_times_to_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.first_passage_times_to('mean')
        expected = _np.array([[0.0, 1.0 / epsilon], [1.0 / epsilon, 0.0]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_fundamental_cycle_profile(p, fundamental_cycle_profile_data):

    mc = _MarkovChain(p)

    for data in fundamental_cycle_profile_data:

        output_indices = data['output_indices']

        actual = mc.fundamental_cycle_profile(output_indices)
        expected = data['value']

        if expected is None:
            assert actual is None
            continue

        affinities_actual, currents_actual = actual

        affinities_expected, currents_expected = expected
        affinities_expected = {_ast.literal_eval(cycle): value for cycle, value in affinities_expected.items()}
        currents_expected = [{_ast.literal_eval(cycle): value for cycle, value in current.items()} for current in currents_expected]

        assert list(affinities_actual) == list(affinities_expected)
        assert len(currents_actual) == len(currents_expected)

        for cycle in affinities_expected:
            assert _np.isclose(affinities_actual[cycle], affinities_expected[cycle], rtol=1e-5, atol=1e-8)

        for current_actual, current_expected in zip(currents_actual, currents_expected):

            assert list(current_actual) == list(current_expected)

            for cycle in current_expected:
                assert _np.isclose(current_actual[cycle], current_expected[cycle], rtol=1e-5, atol=1e-8)


def test_hitting_probabilities(p, targets, steps, by_target, value):

    mc = _MarkovChain(p)
    hp = mc.hitting_probabilities(targets, steps, by_target)

    actual = hp
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    if by_target:

        actual = _np.sum(hp, axis=1)
        expected = mc.hitting_probabilities(targets, steps, False)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    if (steps is None) and mc.is_irreducible:

        actual = _np.sum(hp, axis=1) if by_target else hp
        expected = _np.ones(mc.size, dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_hitting_probabilities_first_target():

    mc = _MarkovChain([
        [0.500, 0.250, 0.125, 0.125],
        [0.000, 0.000, 1.000, 0.000],
        [0.000, 1.000, 0.000, 0.000],
        [0.000, 0.000, 0.000, 1.000]
    ])

    actual = mc.hitting_probabilities([2, 1], steps=0, by_target=True)
    expected = _np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=float)

    _npt.assert_array_equal(actual, expected)

    actual = mc.hitting_probabilities([2, 1], steps=2, by_target=True)
    expected = _np.array([[0.3750, 0.1875], [1.0000, 0.0000], [0.0000, 1.0000], [0.0000, 0.0000]], dtype=float)

    _npt.assert_array_equal(actual, expected)

    actual = mc.hitting_probabilities([2, 1], steps=None, by_target=True)
    expected = _np.array([[0.50, 0.25], [1.00, 0.00], [0.00, 1.00], [0.00, 0.00]], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_hitting_probabilities_heterogeneous_transition_probabilities():

    for epsilon in [1e-6, 1e-12, 1e-18, 1e-100]:

        probability = (0.1 * epsilon) / (0.55 - (0.9 * epsilon))

        mc = _MarkovChain([
            [0.0, 0.9, 0.0, 0.1, 0.0],
            [0.5, 0.0, epsilon, 0.5 - epsilon, 0.0],
            [0.0, 0.9, 0.0, 0.0, 0.1],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0]
        ])

        actual = mc.hitting_probabilities(['5'])
        expected = _np.array([0.9 * probability, probability, 0.1 + (0.9 * probability), 0.0, 1.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_hitting_probabilities_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - (3.0 * epsilon), epsilon, 2.0 * epsilon], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.hitting_probabilities(1, by_target=False)
        expected = _np.array([1.0 / 3.0, 1.0, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.hitting_probabilities([1, 2], by_target=True)
        expected = _np.array([[1.0 / 3.0, 2.0 / 3.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_hitting_times(p, targets, conditional, value_mean, value_variance):

    mc = _MarkovChain(p)

    actual = mc.hitting_times('mean', targets, conditional=conditional)
    expected = _np.array(value_mean, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8, equal_nan=True)

    actual = mc.hitting_times('variance', targets, conditional=conditional)
    expected = _np.array(value_variance, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8, equal_nan=True)


def test_hitting_times_conditional_underflow():

    mc = _MarkovChain([
        [0.0000, 1e-200, 0.0000, 1.0000, 0.0000],
        [0.0000, 0.0000, 1e-200, 1.0000, 0.0000],
        [1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 1.0000, 0.0000],
        [0.0000, 0.0000, 1.0000, 0.0000, 0.0000]
    ])

    actual = mc.hitting_times('mean', 2, conditional=True)
    expected = _np.array([_np.nan, 1.0, 0.0, _np.nan, 1.0], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, equal_nan=True)

    actual = mc.hitting_times('variance', 2, conditional=True)
    expected = _np.array([_np.nan, 0.0, 0.0, _np.nan, 0.0], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, equal_nan=True)


def test_hitting_times_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.hitting_times('mean', 1, conditional=False)
        expected = _np.array([1.0 / epsilon, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.hitting_times('variance', 1, conditional=False)
        expected = _np.array([(1.0 - epsilon) / epsilon**2.0, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        p = [[1.0 - (3.0 * epsilon), epsilon, 2.0 * epsilon], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.hitting_times('mean', 1, conditional=True)
        expected = _np.array([1.0 / (3.0 * epsilon), 0.0, _np.nan], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, equal_nan=True, err_msg=f'Epsilon: {epsilon}')

        actual = mc.hitting_times('variance', 1, conditional=True)
        expected = _np.array([(1.0 - (3.0 * epsilon)) / (3.0 * epsilon)**2.0, 0.0, _np.nan], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, equal_nan=True, err_msg=f'Epsilon: {epsilon}')


def test_information_criterion(p, criterion, states, value):

    mc = _MarkovChain(p)

    actual = mc.information_criterion(criterion, states)
    expected = value

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_large_deviation_rate(p, target_average, observable, observable_param, value):

    mc = _MarkovChain(p)

    actual = mc.large_deviation_rate(target_average, observable, observable_param)
    expected = value

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_large_deviation_rate_scale_invariance():

    mc = _MarkovChain([[0.5, 0.5], [0.5, 0.5]])

    for scale in [1.0, 1e-6, 1e-9, 1e-12]:

        observable = _np.array([[0.0, scale], [0.0, scale]], dtype=float)

        for ratio in [0.0, 0.25, 0.5, 0.75, 1.0, 2.0]:

            actual = mc.large_deviation_rate(scale * ratio, observable)

            if ratio > 1.0:
                expected = _np.inf
            else:
                probabilities = _np.array([ratio, 1.0 - ratio], dtype=float)
                positive = probabilities > 0.0
                expected = _np.sum(probabilities[positive] * _np.log(2.0 * probabilities[positive]))

            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8, err_msg=f'Scale: {scale}, Ratio: {ratio}')


def test_last_visit_probabilities(p, steps, targets, initial_status, value):

    mc = _MarkovChain(p)

    actual = mc.last_visit_probabilities(steps, targets, initial_status)
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_last_visit_probabilities_consistency():

    mc = _MarkovChain([
        [0.50, 0.50, 0.00],
        [0.25, 0.50, 0.25],
        [0.00, 0.50, 0.50]
    ])

    probabilities = mc.last_visit_probabilities(4, 2, 0)

    actual = probabilities[0]
    expected = mc.visit_count_probabilities(4, 2, 0)[0]

    _npt.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)

    actual = probabilities[-1]
    expected = mc.transition_probability(2, 0, steps=4)

    _npt.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_last_visit_probabilities_small_transition_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.last_visit_probabilities(3, 0, 0)
        expected = _np.array([epsilon, (1.0 - epsilon) * epsilon, (1.0 - epsilon)**2.0 * epsilon, (1.0 - epsilon)**3.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_metastability(p, states, value):

    mc = _MarkovChain(p)

    actual = mc.metastability(states)
    expected = value

    if (actual is not None) and (expected is not None):
        assert 0.0 <= actual <= 1.0
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_metastable_decomposition(p, s, robust, value_memberships, value_partition):

    mc = _MarkovChain(p)

    result = mc.metastable_decomposition(s, robust)

    if result is None:
        assert value_memberships is None
        assert value_partition is None
    else:

        mc_memberships, mc_partition = result

        assert mc_memberships.shape == (mc.size, s)
        _assert_stochastic_matrix(mc_memberships)

        assert len(mc_partition) == s
        assert all(len(block) > 0 for block in mc_partition)
        assert sorted(state for block in mc_partition for state in block) == sorted(mc.states)

        actual = mc_memberships
        expected = _np.array(value_memberships, dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = mc_partition
        expected = value_partition

        assert actual == expected


def test_metastable_decomposition_degenerate():

    p = _np.full((3, 3), 1.0 / 3.0, dtype=float)
    mc = _MarkovChain(p)

    for robust in [False, True]:

        with _pt.raises(Exception):
            mc.metastable_decomposition(2, robust)


def test_mixing_time(p, cutoff, value):

    mc = _MarkovChain(p)

    actual = mc.mixing_time(cutoff, 100)
    expected = value

    assert actual == expected


def test_mixing_time_from(p, initial_distribution, jump, cutoff, value):

    mc = _MarkovChain(p)

    actual = mc.mixing_time_from(initial_distribution, jump, cutoff, 100)
    expected = value

    assert actual == expected


def test_mobility_index(p, method, initial_distribution, value):

    mc = _MarkovChain(p)

    actual = mc.mobility_index(method, initial_distribution)
    expected = value

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_passage_times_nearly_closed_class():

    for epsilon in [0.05, 1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        exit_probability = 3.0 * epsilon

        mean = 2.0 / exit_probability
        expected_mean = _np.array([mean + 2.0, mean, 0.0, 0.0])

        variance = (4.0 / exit_probability ** 2.0) + (2.0 / exit_probability)
        expected_variance = _np.array([variance + 2.0, variance, 0.0, 0.0])

        occupation = _np.full((2, 2), 1.0 / exit_probability, dtype=float)
        occupation[0, 0] += 2.0

        mc = _MarkovChain([
            [0.5, 0.5, 0.0, 0.0],
            [0.5, 0.5 - exit_probability, epsilon, 2.0 * epsilon],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])

        actual = mc.absorption_probabilities()
        expected = _np.array([[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.absorption_times('mean')
        expected = expected_mean[:2]

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.absorption_times('variance')
        expected = expected_variance[:2]

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.committor_probabilities('forward', 3, 2)
        expected = _np.array([1.0 / 3.0, 1.0 / 3.0, 1.0, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.hitting_probabilities(2)
        expected = _np.array([1.0 / 3.0, 1.0 / 3.0, 1.0, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.hitting_times('mean', [2, 3], conditional=False)
        expected = expected_mean

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.hitting_times('variance', [2, 3], conditional=False)
        expected = expected_variance

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.expected_visits()

        expected = _np.array([
            [occupation[0, 0] - 1.0, occupation[0, 1], _np.inf, _np.inf],
            [occupation[1, 0], occupation[1, 1] - 1.0, _np.inf, _np.inf],
            [0.0, 0.0, _np.inf, 0.0],
            [0.0, 0.0, 0.0, _np.inf]
        ])

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_passage_time_variances_nearly_deterministic():

    for epsilon in [1e-12, 1e-18, 1e-100, 1e-200]:

        probability = epsilon / (1.0 - epsilon)**2.0

        p = [[epsilon, 1.0 - epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.absorption_times('variance')
        expected = _np.array([probability], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        p = [[epsilon, 1.0 - epsilon], [1.0, 0.0]]
        mc = _MarkovChain(p)

        actual = mc.commute_times_between('variance', 0, 1)
        expected = _np.array([probability], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.commute_times_to('variance', 1)
        expected = _np.array([probability, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.first_passage_times_between('variance', 0, 1)
        expected = _np.array([probability], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.hitting_times('variance', 1, conditional=False)
        expected = _np.array([probability, 0.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.recurrence_times('variance')
        expected = _np.array([epsilon * (1.0 - epsilon), probability], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_reaction_rate(p, states1, states2, value):

    mc = _MarkovChain(p)

    actual = mc.reaction_rate(states1, states2)
    expected = value

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_reactive_density(p, states1, states2, value):

    mc = _MarkovChain(p)

    actual = mc.reactive_density(states1, states2)
    expected = value

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_reactive_flux(p, net, states1, states2, partitions, value):

    mc = _MarkovChain(p)

    actual = mc.reactive_flux(net, states1, states2, partitions)
    expected = value

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    if (actual is not None) and (partitions is not None):

        actual_sub = _np.diag(actual)
        expected = _np.zeros(len(partitions), dtype=float)

        _npt.assert_array_equal(actual_sub, expected)

        source_states = states1 if isinstance(states1, list) else [states1]
        source_states = {mc.states.index(state) if isinstance(state, str) else state for state in source_states}
        source_partitions = [i for i, partition in enumerate(partitions) if all((mc.states.index(state) if isinstance(state, str) else state) in source_states for state in partition)]

        actual_sub = mc.reaction_rate(states1, states2)
        expected = _np.sum(actual[source_partitions, :])

        _npt.assert_allclose(actual_sub, expected, rtol=1e-5, atol=1e-8)


def test_reactive_flux_coarse_graining_cancellation():

    mc = _MarkovChain([
        [0.75, 0.25, 0.00, 0.00, 0.00],
        [0.25, 0.50, 0.25, 0.00, 0.00],
        [0.00, 0.25, 0.50, 0.25, 0.00],
        [0.00, 0.00, 0.25, 0.50, 0.25],
        [0.00, 0.00, 0.00, 0.25, 0.75]
    ])

    partitions = [[0], [1, 3], [2], [4]]
    singletons = [[i] for i in range(mc.size)]

    actual = mc.reactive_flux(False, 0, 4, partitions)
    expected = [
        [0.0000, 0.0125, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0250, 0.0125],
        [0.0000, 0.0250, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000]
    ]

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.reactive_flux(True, 0, 4, partitions)
    expected = [
        [0.0000, 0.0125, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0125],
        [0.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000]
    ]

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.reactive_flux(False, 0, 4, singletons)

    expected = mc.reactive_flux(False, 0, 4)
    _np.fill_diagonal(expected, 0.0)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_reactive_flux_dominant(p, states1, states2, fraction, value):

    mc = _MarkovChain(p)

    actual = mc.reactive_flux_dominant(states1, states2, fraction)
    expected = value

    if (actual is not None) and (expected is not None):

        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        net = mc.reactive_flux(True, states1, states2)
        assert _np.all(actual <= (net + 1e-14))

        sources = _np.atleast_1d(states1)
        source_flux = _np.sum(actual[sources, :])
        total_flux = _np.sum(net[sources, :])

        assert source_flux >= (fraction * total_flux) - 1e-14

    else:
        assert actual == expected


def test_reactive_flux_dominant_cyclic_flux():

    mc = _MarkovChain([
        [0.8, 0.2, 0.0, 0.0, 0.0],
        [0.0, 0.6, 0.2, 0.0, 0.2],
        [0.0, 0.0, 0.8, 0.2, 0.0],
        [0.0, 0.2, 0.0, 0.8, 0.0],
        [0.2, 0.0, 0.0, 0.0, 0.8]
    ])

    net = mc.reactive_flux(True, 0, 4)
    dom = mc.reactive_flux_dominant(0, 4, 1.0)

    actual = [net[1, 2], net[2, 3], net[3, 1]]
    expected = 0.04

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = dom
    expected = _np.zeros((5, 5), dtype=float)
    expected[0, 1] = expected[1, 4] = 0.04

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_reactive_flux_dominant_shared_edges():

    mc = _MarkovChain([
        [0.6, 0.4, 0.0, 0.0, 0.0],
        [0.4, 0.2, 0.3, 0.1, 0.0],
        [0.0, 0.3, 0.4, 0.0, 0.3],
        [0.0, 0.1, 0.0, 0.8, 0.1],
        [0.0, 0.0, 0.3, 0.1, 0.6]
    ], ['A', 'I', 'J', 'Y', 'B'])

    expected = _np.zeros((5, 5), dtype=float)

    actual = mc.reactive_flux_dominant('A', 'B', 0.0)
    _npt.assert_array_equal(actual, expected)

    expected[0, 1] = expected[1, 2] = expected[2, 4] = 0.02

    for fraction in [0.1, 0.5, 0.75]:
        actual = mc.reactive_flux_dominant('A', 'B', fraction)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    expected[0, 1] += 1.0 / 150.0
    expected[1, 3] = expected[3, 4] = 1.0 / 150.0

    for fraction in [0.8, 1.0]:
        actual = mc.reactive_flux_dominant('A', 'B', fraction)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.reactive_flux(True, 'A', 'B')
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_reactive_paths(p, states1, states2, maximum_paths, output_indices, value):

    mc = _MarkovChain(p)

    actual = mc.reactive_paths(states1, states2, maximum_paths, output_indices)
    expected = value

    if (actual is not None) and (expected is not None):

        assert len(actual) == len(expected)

        for (path_actual, flux_actual), (path_expected, flux_expected) in zip(actual, expected):
            assert path_actual == tuple(path_expected)
            assert _np.isclose(flux_actual, flux_expected, rtol=1e-5, atol=1e-8)

    else:
        assert actual == expected


def test_reactive_paths_tie_breaking_length():

    mc = _MarkovChain([
        [0.25, 0.50, 0.25, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.50, 0.50, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.00, 0.25, 0.25, 0.25, 0.25, 0.00, 0.00],
        [0.00, 0.00, 0.00, 0.75, 0.00, 0.00, 0.25, 0.00],
        [0.00, 0.00, 0.00, 0.00, 0.75, 0.00, 0.25, 0.00],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.75, 0.25, 0.00],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.25, 0.75],
        [0.75, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.25]
    ])

    paths = [(0, 2, 3, 6, 7), (0, 1, 2, 4, 6, 7), (0, 1, 2, 5, 6, 7)]

    reactive_paths = mc.reactive_paths(0, 7, output_indices=True)
    assert [path for path, _ in reactive_paths] == paths

    actual = [flux for _, flux in reactive_paths]
    expected = 0.03125

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)

    reactive_paths = mc.reactive_paths(0, 7, maximum_paths=1, output_indices=True)
    assert [path for path, _ in reactive_paths] == paths[:1]

    actual = mc.reactive_flux_dominant(0, 7, 0.25)

    expected = _np.zeros((8, 8), dtype=float)

    for i, j in zip(paths[0][:-1], paths[0][1:]):
        expected[i, j] = 0.03125

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


def test_reactive_paths_tie_breaking_lexicographic():

    mc = _MarkovChain([
        [0.25, 0.25, 0.50, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.75, 0.00, 0.25, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.00, 0.50, 0.50, 0.00, 0.00, 0.00, 0.00],
        [0.00, 0.00, 0.00, 0.25, 0.25, 0.25, 0.25, 0.00],
        [0.00, 0.00, 0.00, 0.00, 0.75, 0.00, 0.00, 0.25],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.75, 0.00, 0.25],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.75, 0.25],
        [0.75, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.25]
    ])

    paths = [(0, 1, 3, 4, 7), (0, 2, 3, 5, 7), (0, 2, 3, 6, 7)]

    reactive_paths = mc.reactive_paths(0, 7, output_indices=True)
    assert [path for path, _ in reactive_paths] == paths

    actual = [flux for _, flux in reactive_paths]
    expected = 0.03125

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)

    actual = mc.reactive_flux_dominant(0, 7, 0.25)

    expected = _np.zeros((8, 8), dtype=float)

    for i, j in zip(paths[0][:-1], paths[0][1:]):
        expected[i, j] = 0.03125

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)


def test_recurrence_times(p, value_mean, value_variance):

    mc = _MarkovChain(p)

    actual = mc.recurrence_times('mean')
    expected = value_mean

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    if mc.is_irreducible:

        actual = _np.nan_to_num(actual**-1.0)
        expected = _np.dot(actual, mc.p)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.recurrence_times('variance')
    expected = value_variance

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8, equal_nan=True)
    else:
        assert actual == expected


def test_recurrence_times_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.recurrence_times('mean')
        expected = _np.array([2.0, 2.0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.recurrence_times('variance')
        expected = _np.full(2, 2.0 * ((1.0 - epsilon) / epsilon), dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_recurrence_times_variance_probability_weighted_overflow():

    p = [[1.0, 1e-100], [1e-200, 1.0]]
    mc = _MarkovChain(p)

    actual = mc.recurrence_times('variance')
    expected = _np.array([2e300, 2.0], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0)

    actual = mc.hitting_times('variance', 0, conditional=False)
    expected = _np.array([0.0, _np.inf], dtype=float)

    _npt.assert_array_equal(actual, expected)

    ctb = mc.commute_times_between('variance', 0, 1)
    assert _np.isposinf(ctb)

    actual = mc.commute_times_to('variance', 1)
    expected = _np.array([_np.inf, 0.0], dtype=float)

    _npt.assert_array_equal(actual, expected)


def test_residuals(p, states, seed, value):

    mc = _MarkovChain(p)

    if value is None:

        with _pt.raises(Exception):
            mc.residuals(states, seed)

    else:

        actual = mc.residuals(states, seed)
        expected = _np.array(value, dtype=float)

        assert actual.shape == (len(states) - 1,)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_residuals_small_transition_probability():

    rs = _npr.RandomState(42).random_sample()  # pylint: disable=no-member

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.residuals([0, 1], seed=42)
        expected = _np.array([-_spc.ndtri_exp(_np.log(epsilon) + _np.log1p(-rs))], dtype=float)  # pylint: disable=no-member

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_sensitivity(p, state, value):

    mc = _MarkovChain(p)

    actual = mc.sensitivity(state)
    expected = value

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_sensitivity_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.sensitivity(0)
        expected = _np.array([[1.0, -1.0], [1.0, -1.0]], dtype=float) / (8.0 * epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'State: 0, Epsilon: {epsilon}')

        actual = mc.sensitivity(1)
        expected = -1 * (_np.array([[1.0, -1.0], [1.0, -1.0]], dtype=float) / (8.0 * epsilon))

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'State: 1, Epsilon: {epsilon}')


def test_sojourn_times(p, value_mean, value_variance):

    mc = _MarkovChain(p)

    actual = mc.sojourn_times('mean')
    expected = _np.array(value_mean, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.sojourn_times('variance')
    expected = _np.array(value_variance, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8, equal_nan=True)


def test_sojourn_times_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.sojourn_times('mean')
        expected = _np.array([1.0 / epsilon, _np.inf], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = mc.sojourn_times('variance')
        expected = _np.array([(1.0 - epsilon) / epsilon**2.0, _np.nan], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, equal_nan=True, err_msg=f'Epsilon: {epsilon}')


def test_stationary_perturbation_bound(p, epsilon, value):

    mc = _MarkovChain(p)

    actual = mc.stationary_perturbation_bound(epsilon)
    expected = value

    if (actual is not None) and (expected is not None):
        assert 0.0 <= actual <= 1.0
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_stationary_perturbation_bound_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        for ratio in [0.0, 0.1, 0.5, 1.0, 2.0, 4.0]:

            perturbation = ratio * epsilon

            actual = mc.stationary_perturbation_bound(perturbation)
            expected = min(1.0, ratio / 2.0)

            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}, Ratio: {ratio}')


def test_time_correlations(p, states1, states2, time_points, value_measures, value_amplitudes):

    mc = _MarkovChain(p)

    result = mc.time_correlations(states1, states2, time_points)

    if result is None:
        assert value_measures is None
        assert value_amplitudes is None
    else:

        mc_values, mc_amplitudes = result

        actual = mc_values
        expected = _np.array(value_measures, dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = mc_amplitudes
        expected = value_amplitudes

        if (actual is not None) and (expected is not None):

            evalues, indices = _np.unique(_np.round(mc.eigenvalues, 10), return_inverse=True)

            actual = _np.zeros(evalues.size, dtype=complex)
            _np.add.at(actual, indices, mc_amplitudes)

            expected = _np.array([complex(*v) for v in value_amplitudes], dtype=complex)

            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        else:
            assert actual == expected


def test_time_relaxations(p, states, initial_distribution, time_points, value_measures, value_amplitudes):

    mc = _MarkovChain(p)

    values, amplitudes = mc.time_relaxations(states, initial_distribution, time_points)

    actual = values
    expected = _np.array(value_measures, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = amplitudes
    expected = value_amplitudes

    if (actual is not None) and (expected is not None):

        evalues, indices = _np.unique(_np.round(mc.eigenvalues, 10), return_inverse=True)

        actual = _np.zeros(evalues.size, dtype=complex)
        _np.add.at(actual, indices, amplitudes)

        expected = _np.array([complex(*v) for v in value_amplitudes], dtype=complex)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    else:
        assert actual == expected


def test_visit_count_probabilities(p, steps, targets, initial_status, value):

    mc = _MarkovChain(p)

    actual = mc.visit_count_probabilities(steps, targets, initial_status)
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_visit_count_probabilities_expected_visits():

    p = [
        [0.5, 0.25, 0.25, 0.0],
        [0.0, 0.5, 0.25, 0.25],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]

    mc = _MarkovChain(p, ['Submitted', 'Review', 'Approved', 'Rejected'])

    actual = mc.visit_count_probabilities(2, 'Review', 'Submitted')
    expected = _np.array([0.625, 0.25, 0.125], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)

    steps = 10
    initial_status = _np.array([0.5, 0.25, 0.25, 0.0], dtype=float)
    probabilities = mc.visit_count_probabilities(steps, ['Submitted', 'Review'], initial_status)

    actual = _np.dot(_np.arange(steps + 1), probabilities)
    expected = _np.dot(initial_status, _np.sum(mc.expected_visits(steps)[:, :2], axis=1))

    _npt.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_visit_count_probabilities_small_transition_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.visit_count_probabilities(2, 1, 0)
        expected = _np.array([(1.0 - epsilon)**2.0, (1.0 - epsilon) * epsilon, epsilon], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')
