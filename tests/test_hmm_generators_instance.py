# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Libraries

import numpy as _np
import numpy.testing as _npt
import pytest as _pt

# Internal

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
def test_restrict(p, e, states, symbols, value):

    hmm = _HiddenMarkovModel(p, e)

    try:
        hmm_restricted = hmm.restrict(states, symbols)
    except Exception:
        hmm_restricted = None

    if hmm_restricted is None:

        actual = hmm_restricted
        expected = value

        assert actual == expected

    else:

        actual = hmm_restricted.p
        expected = _np.array(value[0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
        _assert_stochastic_matrix(actual)

        actual = hmm_restricted.e
        expected = _np.array(value[1], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
        _assert_stochastic_matrix(actual)


def test_sort(p, e, states, symbols, target, key, descending, value):

    hmm = _HiddenMarkovModel(p, e, states, symbols)
    key = None if key is None else eval(key)

    if value is None:

        with _pt.raises(ValueError):
            hmm.sort(target, key, descending)

    else:

        hmm_sorted = hmm.sort(target, key, descending)

        actual = hmm_sorted.p
        expected = _np.array(value[0], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
        _assert_stochastic_matrix(actual)

        actual = hmm_sorted.e
        expected = _np.array(value[1], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
        _assert_stochastic_matrix(actual)

        assert hmm_sorted.states == value[2]
        assert hmm_sorted.symbols == value[3]
