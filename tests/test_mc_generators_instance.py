# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Libraries

import numpy as _np
import numpy.linalg as _npl
import numpy.testing as _npt
import pytest as _pt

# Internal

# noinspection PyProtectedMember
from pydtmc._constants import (
    FTOL as _FTOL
)

from pydtmc.markov_chain import (
    MarkovChain as _MarkovChain
)

from tests.utilities import (
    assert_stochastic_matrix as _assert_stochastic_matrix
)


#########
# TESTS #
#########

def test_bounded(p, boundary_condition, value):

    mc = _MarkovChain(p)
    mc_bounded = mc.to_bounded_chain(boundary_condition)

    actual = mc_bounded.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_canonical(p, canonical_form):

    mc = _MarkovChain(p)
    mc_canonical = mc.to_canonical_form()

    actual = mc_canonical.p

    if mc.is_canonical:
        expected = mc.p
    else:
        expected = _np.array(canonical_form, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_censor(p, states, value):

    mc = _MarkovChain(p)

    if value is None:

        with _pt.raises(Exception):
            mc.censor(states)

    else:

        mc_censored = mc.censor(states)

        actual = mc_censored.p
        expected = _np.array(value, dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_censor_nearly_closed_subset():

    mc = _MarkovChain([
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1e-20, 0.0, 1.0, 0.0]
    ])

    mc_censored = mc.censor([0, 1])

    actual = mc_censored.p
    expected = _np.eye(2, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_array_equal(actual, expected)


def test_censor_small_exit_probability():

    x = 1e-20
    y = 1.0 - x

    mc = _MarkovChain([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [x, 0.0, y]
    ])

    mc_censored = mc.censor([0, 1])

    actual = mc_censored.p
    expected = _np.eye(2, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_array_equal(actual, expected)


def test_closest_reversible(p, distribution, weighted, value):

    mc = _MarkovChain(p)
    mc_closest_reversible = mc.closest_reversible(distribution, weighted)

    assert mc_closest_reversible.is_reversible

    actual = mc_closest_reversible.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    distribution = _np.full(mc.size, 1.0 / mc.size, dtype=float) if distribution is None else _np.array(distribution, dtype=float)
    flow = distribution[:, _np.newaxis] * mc_closest_reversible.p

    actual = flow
    expected = _np.transpose(flow)

    _npt.assert_allclose(actual, expected, rtol=0.0, atol=_FTOL)


def test_compose_with(p, p_other, value):

    mc_current = _MarkovChain(p)

    if _np.ndim(p_other) == 2:
        mc_other = _MarkovChain(p_other)
    else:
        mc_other = [_MarkovChain(po) for po in p_other]

    mc = mc_current.compose_with(mc_other)

    actual = mc.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_compose_with_probability_drift():

    mc = _MarkovChain([[1.0, 1e-14], [0.0, 1.0]])
    original_p = mc.p

    mc_composed = mc.compose_with([mc] * 9)
    composed_p = mc_composed.p

    _assert_stochastic_matrix(composed_p)

    actual = composed_p[1, 0]
    expected = 0.0

    assert _np.isclose(actual, expected, rtol=1e-12, atol=0.0)

    actual = composed_p[0, 1]
    expected = 1e-13

    assert _np.isclose(actual, expected, rtol=1e-12, atol=0.0)

    _npt.assert_array_equal(mc.p, original_p)


def test_lazy(p, inertial_weights, value):

    mc = _MarkovChain(p)
    mc_lazy = mc.to_lazy_chain(inertial_weights)

    actual = mc_lazy.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_lump(p, partition, value):

    mc = _MarkovChain(p)

    if value is None:

        assert partition not in mc.lumping_partitions

        with _pt.raises(Exception):
            mc.lump(partition)

    else:

        assert partition in mc.lumping_partitions

        mc_lumped = mc.lump(partition)

        actual = mc_lumped.p
        expected = _np.array(value, dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_lump_state_names():

    cases = [
        (['A', 'B', 'C'], [[0, 1], [2]], ['A,B', 'C']),
        (['A', 'B', 'C,D'], [[0, 1], [2]], ['A,B', 'C,D']),
        (['A', 'B', 'A,B'], [[0, 1], [2]], ['A1', 'A2']),
        (['A', 'B,C', 'A,B', 'C', 'A1'], [[0, 1], [2, 3], [4]], ['A1', 'A2', 'A3'])
    ]

    for states, partition, expected in cases:

        size = len(states)
        size_f = float(size)

        partition_length = len(partition)

        p = _np.full((size, size), 1.0 / size_f, dtype=float)

        mc = _MarkovChain(p, states)
        mc_lumped = mc.lump(partition)

        assert mc_lumped.states == expected
        assert mc_lumped.to_graph().number_of_nodes() == partition_length

        actual = mc_lumped.p
        expected = _np.tile([len(block) / size_f for block in partition], (partition_length, 1))

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_merge_with(p, p_other, gamma, value):

    mc_current = _MarkovChain(p)
    mc_other = _MarkovChain(p_other)
    mc = mc_current.merge_with(mc_other, gamma)

    actual = mc.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_metastable_aggregation(p, s, robust, value):

    mc = _MarkovChain(p)

    if value is None:

        with _pt.raises(Exception):
            mc.metastable_aggregation(s, robust)

    else:

        mc_aggregated = mc.metastable_aggregation(s, robust)

        actual = mc_aggregated.p
        expected = _np.array(value, dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        if robust:

            memberships, _ = mc.metastable_decomposition(s, True)

            actual = _np.dot(mc.p, memberships)
            expected = _np.dot(memberships, mc_aggregated.p)

            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)

            actual = mc_aggregated.pi[0]
            expected = _np.dot(mc.pi[0], memberships)

            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)

            actual = _np.sort(_npl.eigvals(mc_aggregated.p))
            expected = _np.sort(_npl.eigvals(mc.p))[-s:]

            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_metastable_aggregation_non_stochastic_projection():

    p = [
        [0.95, 0.05, 0.00, 0.00, 0.00, 0.00],
        [0.05, 0.90, 0.05, 0.00, 0.00, 0.00],
        [0.00, 0.05, 0.90, 0.05, 0.00, 0.00],
        [0.00, 0.00, 0.05, 0.90, 0.05, 0.00],
        [0.00, 0.00, 0.00, 0.05, 0.90, 0.05],
        [0.00, 0.00, 0.00, 0.00, 0.05, 0.95]
    ]

    mc = _MarkovChain(p)

    memberships, _ = mc.metastable_decomposition(3, True)
    assert memberships.shape == (6, 3)

    with _pt.raises(Exception):
        mc.metastable_aggregation(3, True)


def test_metastable_aggregation_slow_dynamics():

    p = [
        [0.9, 0.1, 0.0],
        [0.1, 0.8, 0.1],
        [0.0, 0.1, 0.9]
    ]

    mc = _MarkovChain(p)
    memberships, _ = mc.metastable_decomposition(2, True)
    mc_aggregated = mc.metastable_aggregation(2, True)

    actual = mc_aggregated.p
    expected = _np.array([[0.95, 0.05], [0.05, 0.95]], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=1e-12)

    actual = _np.dot(mc.p, memberships)
    expected = _np.dot(memberships, mc_aggregated.p)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=1e-12)

    actual = mc_aggregated.pi[0]
    expected = _np.dot(mc.pi[0], memberships)

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=1e-12)

    actual = _np.sort(_npl.eigvals(mc_aggregated.p))
    expected = _np.sort(_npl.eigvalsh(mc.p))[-2:]

    _npt.assert_allclose(actual, expected, rtol=1e-8, atol=1e-12)


def test_metastable_aggregation_state_names():

    p = [
        [0.70, 0.25, 0.05],
        [0.25, 0.70, 0.05],
        [0.05, 0.05, 0.90]
    ]

    cases = [
        (['A', 'B', 'C'], ['A,B', 'C']),
        (['A', 'B', 'A,B'], ['A1', 'A2'])
    ]

    for states, aggregated_states in cases:

        mc = _MarkovChain(p, states)

        for robust in [False, True]:

            mc_aggregated = mc.metastable_aggregation(2, robust)

            assert mc_aggregated.states == aggregated_states
            assert mc_aggregated.to_graph().number_of_nodes() == 2

            actual = mc_aggregated.p
            expected = _np.array([[0.95, 0.05], [0.10, 0.90]], dtype=float)

            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_nth_order(p, order, value):

    mc = _MarkovChain(p)
    mc_lazy = mc.to_nth_order(order)

    actual = mc_lazy.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_nth_order_large_exponent():

    mc = _MarkovChain([[1.0, 1e-14], [0.0, 1.0]])
    mc_nth = mc.to_nth_order(2**60)

    actual = mc_nth.p
    expected = _np.array([[0.0, 1.0], [0.0, 1.0]], dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_nth_order_periodicity():

    mc = _MarkovChain([[0.0, 1.0], [1.0, 0.0]])
    mc_nth = mc.to_nth_order(2**60 + 1)

    actual = mc_nth.p
    expected = mc.p

    _assert_stochastic_matrix(actual)
    _npt.assert_array_equal(actual, expected)


def test_reversibilize(p, method, value):

    mc = _MarkovChain(p)

    if value is None:

        with _pt.raises(Exception):
            mc.reversibilize(method)

    else:

        mc_reversibilized = mc.reversibilize(method)

        actual = mc_reversibilized.p
        expected = _np.array(value, dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        for pi in mc.pi:

            actual = _np.dot(pi, mc_reversibilized.p)
            expected = pi

            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_reversibilize_extreme_stationary_probabilities():

    mc = _MarkovChain([
        [1.0, 1e-250, 1e-250],
        [0.5, 0.5, 1e-100],
        [0.5, 1e-100, 0.5]
    ])

    pi = mc.pi[0]

    for method in ['additive', 'multiplicative', 'multiplicative-reverse']:

        mc_reversibilized = mc.reversibilize(method)
        p = mc_reversibilized.p

        _assert_stochastic_matrix(p)

        actual = _np.dot(pi, p)
        expected = pi

        _npt.assert_allclose(actual, expected, rtol=1e-10, atol=0.0)


def test_reweight(p, weights, value):

    mc = _MarkovChain(p)
    mc_reweighted = mc.reweight(weights)

    actual = mc_reweighted.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_sort(p, states, key, descending, value):

    mc = _MarkovChain(p, states)
    key = None if key is None else eval(key)

    if value is None:

        with _pt.raises(Exception):
            mc.sort(key, descending)

    else:

        mc_sorted = mc.sort(key, descending)

        actual = mc_sorted.p
        expected = _np.array(value[0], dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        assert mc_sorted.states == value[1]


def test_spectral_aggregation(p, method, s, value):

    mc = _MarkovChain(p)

    if value is None:

        with _pt.raises(Exception):
            mc.spectral_aggregation(s, method)

    else:

        mc_aggregated = mc.spectral_aggregation(s, method)

        actual = mc_aggregated.p
        expected = _np.array(value, dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


# noinspection PyBroadException
def test_sub(p, states, value):

    mc = _MarkovChain(p)

    if value is None:

        with _pt.raises(Exception):
            mc.to_subchain(states)

    else:

        mc = _MarkovChain(p)

        try:
            mc_sub = mc.to_subchain(states)
            exception = False
        except Exception:
            mc_sub = None
            exception = True

        assert exception is False

        actual = mc_sub.p
        expected = _np.array(value, dtype=float)

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        if mc.is_ergodic:

            actual = mc_sub.p
            expected = mc.p

            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_teleport(p, probability, distribution, value):

    mc = _MarkovChain(p)
    mc_teleport = mc.teleport(probability, distribution)

    actual = mc_teleport.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    if (probability > 0.0) and ((distribution is None) or all(x > 0.0 for x in distribution)):
        assert mc_teleport.is_ergodic


def test_temper(p, temperature, value):

    mc = _MarkovChain(p)
    mc_tempered = mc.temper(temperature)

    actual = mc_tempered.p
    expected = _np.array(value, dtype=float)

    _assert_stochastic_matrix(actual)
    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_time_reversal(p, value):

    mc = _MarkovChain(p)

    if value is None:

        with _pt.raises(Exception):
            mc.time_reversal()

    else:

        for method in ['log', 'standard']:

            mc_reversed = mc.time_reversal(method)

            actual = mc_reversed.p
            expected = _np.array(value, dtype=float)

            _assert_stochastic_matrix(actual)
            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

            mc_rereversed = mc_reversed.time_reversal(method)

            actual = mc_rereversed.p
            expected = mc.p

            _assert_stochastic_matrix(actual)
            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

            if mc.is_irreducible:

                states1 = [mc.states[0]]
                states2 = [mc.states[-1]]

                actual = mc.committor_probabilities('backward', states1, states2)
                expected = mc_reversed.committor_probabilities('forward', states2, states1)

                _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_time_reversal_extreme_stationary_probabilities():

    mc = _MarkovChain([
        [1.0, 1e-250, 1e-250],
        [0.5, 0.5, 1e-100],
        [0.5, 1e-100, 0.5]
    ])

    for method in ['standard', 'log']:

        mc_reversed = mc.time_reversal(method)

        actual = mc_reversed.p
        expected = mc.p

        _assert_stochastic_matrix(actual)
        assert actual[1, 2] > 0.0
        assert actual[2, 1] > 0.0

        _npt.assert_allclose(actual, expected, rtol=1e-10, atol=0.0)

        actual = mc_reversed.time_reversal(method).p
        expected = mc.p

        _assert_stochastic_matrix(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-10, atol=0.0)
