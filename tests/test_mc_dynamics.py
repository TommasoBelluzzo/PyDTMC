# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Libraries

import numpy as _np
import numpy.testing as _npt
import pytest as _pt

# Internal

from pydtmc.markov_chain import (
    MarkovChain as _MarkovChain
)


#########
# TESTS #
#########

def test_predict(p, steps, initial_state, output_indices, value):

    mc = _MarkovChain(p)

    actual = mc.predict(steps, initial_state, output_indices)
    expected = value

    assert actual == expected


def test_predict_trajectory(p, steps, initial_state, output_indices, value):

    mc = _MarkovChain(p)

    actual = mc.predict_trajectory(steps, initial_state, output_indices)
    expected = value

    assert actual == expected


def test_next(p, seed, initial_state, output_index, value):

    mc = _MarkovChain(p)

    actual = mc.next(initial_state, output_index, seed)
    expected = value

    assert actual == expected


def test_propagate(p, steps, initial_status, output_last, value):

    mc = _MarkovChain(p)

    distributions = mc.propagate(steps, initial_status, output_last)
    distributions = distributions if isinstance(distributions, list) else [distributions]

    actual = _np.vstack(distributions, dtype=float)
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    if (initial_status is not None) and (not output_last):

        actual = distributions[0]

        if isinstance(initial_status, int):
            expected = _np.eye(mc.size, dtype=float)[initial_status]
        else:
            expected = initial_status

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_sequence_probability(p, states, value):

    mc = _MarkovChain(p)

    actual = mc.sequence_probability(states)
    expected = value

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_simulate(p, seed, steps, initial_state, final_state, output_indices, value):

    mc = _MarkovChain(p)

    actual_sequence = mc.simulate(steps, initial_state, final_state, output_indices, seed)
    expected_sequence = value

    actual = actual_sequence
    expected = expected_sequence

    assert actual == expected

    if initial_state is not None:

        actual = actual[0]
        expected = initial_state

        assert actual == expected

    if final_state is None:

        actual = len(actual_sequence)
        expected = len(expected_sequence)

        assert actual == expected


def test_stationary_sampling(p, seed, maximum_doublings, output_index, value):

    mc = _MarkovChain(p)

    if not mc.is_ergodic:

        with _pt.raises(ValueError):
            mc.stationary_sampling(maximum_doublings, output_index, seed)

        return

    actual = mc.stationary_sampling(maximum_doublings, output_index, seed)
    expected = value

    assert actual == expected
