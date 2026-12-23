# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Libraries

import numpy as _np
import numpy.testing as _npt

# Internal

from pydtmc.hidden_markov_model import (
    HiddenMarkovModel as _HiddenMarkovModel
)


#########
# TESTS #
#########

def test_hash_equality_matrix_preservation():

    p = _np.array([[1.00, -0.00], [0.25, 0.75]], dtype=float)
    e = _np.array([[0.50, 0.50, -0.00], [-0.00, 0.25, 0.75]], dtype=float)
    hmm = _HiddenMarkovModel(p, e)

    expected = (hmm.p.tobytes(), hmm.e.tobytes())
    actual = (hmm.p.tobytes(), hmm.e.tobytes())

    assert actual == expected


def test_hash_equality_signed_zeros_emission():

    p = [[1.00, 0.00], [0.25, 0.75]]
    e1 = [[0.50, 0.50, 0.00], [0.00, 0.25, 0.75]]
    e2 = [[0.50, 0.50, -0.00], [-0.00, 0.25, 0.75]]

    hmm1 = _HiddenMarkovModel(p, e1)
    hmm2 = _HiddenMarkovModel(p, e2)

    assert hmm1 == hmm2
    assert hash(hmm1) == hash(hmm2)
    assert len({hmm1, hmm2}) == 1


def test_hash_equality_signed_zeros_transition():

    p1 = [[1.00, 0.00], [0.25, 0.75]]
    p2 = [[1.00, -0.00], [0.25, 0.75]]
    e = [[0.50, 0.50, 0.00], [0.00, 0.25, 0.75]]

    hmm1 = _HiddenMarkovModel(p1, e)
    hmm2 = _HiddenMarkovModel(p2, e)

    assert hmm1 == hmm2
    assert hash(hmm1) == hash(hmm2)
    assert len({hmm1, hmm2}) == 1


def test_hash_equality_signed_zeros_both():

    p1 = [[1.00, 0.00], [0.25, 0.75]]
    e1 = [[0.50, 0.50, 0.00], [0.00, 0.25, 0.75]]
    hmm1 = _HiddenMarkovModel(p1, e1)

    p2 = [[1.00, -0.00], [0.25, 0.75]]
    e2 = [[0.50, 0.50, -0.00], [-0.00, 0.25, 0.75]]
    hmm2 = _HiddenMarkovModel(p2, e2)

    assert hmm1 == hmm2
    assert hash(hmm1) == hash(hmm2)
    assert len({hmm1, hmm2}) == 1


def test_emissive_overlap(p, e, value):

    hmm = _HiddenMarkovModel(p, e)

    actual = hmm.emissive_overlap
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_probabilities(p, e):

    hmm = _HiddenMarkovModel(p, e)

    transition_matrix = hmm.p
    states = hmm.states

    for index1, state1 in enumerate(states):

        actual = hmm.transition_probabilities(state1)
        expected = transition_matrix[index1, :]

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        for index2, state2 in enumerate(states):

            actual = hmm.transition_probability(state1, state2)
            expected = transition_matrix[index2, index1]

            assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

    emission_matrix = hmm.e
    symbols = hmm.symbols

    for index1, state in enumerate(states):

        actual = hmm.emission_probabilities(state)
        expected = emission_matrix[index1, :]

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        for index2, symbol in enumerate(symbols):

            actual = hmm.emission_probability(symbol, state)
            expected = emission_matrix[index1, index2]

            assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_properties(p, e, value):

    hmm = _HiddenMarkovModel(p, e)

    actual = hmm.is_ergodic
    expected = value[0]

    assert actual == expected

    actual = hmm.is_regular
    expected = value[1]

    assert actual == expected

    actual = hmm.is_identifiable
    expected = value[2]

    assert actual == expected
