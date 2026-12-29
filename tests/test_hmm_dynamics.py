# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Standard

import itertools as _it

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

def test_decode(p, e, symbols, initial_status, use_scaling, value):

    hmm = _HiddenMarkovModel(p, e)
    initial_status = _np.array(initial_status, dtype=float) if isinstance(initial_status, list) else initial_status

    decoding = hmm.decode(symbols, initial_status, use_scaling)

    if decoding is None:

        actual = decoding
        expected = value

        assert actual == expected

    else:

        actual = round(decoding[0], 8)
        expected = value[0]

        assert actual == expected

        actual = decoding[1]
        expected = _np.array(value[1], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = decoding[2]
        expected = _np.array(value[2], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = decoding[3]
        expected = _np.array(value[3], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = decoding[4]
        expected = _np.array(value[4], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        if use_scaling:

            actual = decoding[5]
            expected = _np.array(value[5], dtype=float)

            _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_decode_backward_probability_overflow():

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        p = [[1.0, 0.0], [0.0, 1.0]]
        e = [[epsilon, 1.0 - epsilon], [1.0, 0.0]]
        hmm = _HiddenMarkovModel(p, e)

        decoding = hmm.decode([0] * 10, initial_status=[1.0, 0.0])
        assert decoding is not None, f'Epsilon: {epsilon}'

        actual = decoding[0]
        expected = 10.0 * _np.log(epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = decoding[1]
        expected = _np.array([[1.0] * 10, [0.0] * 10], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = decoding[2]

        expected = _np.zeros((2, 2, 9), dtype=float)
        expected[0, 0, :] = 1.0

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_decode_competing_trajectories_underflow():

    for epsilon in [0.1, 0.01, 1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        p = [[1.0, 0.0], [0.0, 1.0]]
        e = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        hmm = _HiddenMarkovModel(p, e)

        for length in [2, 10, 200, 1000]:

            symbols = ([0] * length) + ([1] * length)

            for use_scaling in [True, False]:

                decoding = hmm.decode(symbols, initial_status=[0.5, 0.5], use_scaling=use_scaling)
                assert decoding is not None, f'Epsilon: {epsilon}, Length: {length}, Scaling: {use_scaling}'
                assert _np.isfinite(decoding[0]), f'Epsilon: {epsilon}, Length: {length}, Scaling: {use_scaling}'

                actual = decoding[0]
                expected = length * (_np.log(epsilon) + _np.log1p(-epsilon))

                _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, err_msg=f'Epsilon: {epsilon}, Length: {length}, Scaling: {use_scaling}')

                actual = decoding[1]
                expected = _np.full((2, len(symbols)), 0.5, dtype=float)

                _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, err_msg=f'Epsilon: {epsilon}, Length: {length}, Scaling: {use_scaling}')

                actual = decoding[2]

                expected = _np.zeros((2, 2, len(symbols) - 1), dtype=float)
                expected[0, 0, :] = 0.5
                expected[1, 1, :] = 0.5

                _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, err_msg=f'Epsilon: {epsilon}, Length: {length}, Scaling: {use_scaling}')
                assert _np.all(actual[expected == 0.0] == 0.0)


def test_decode_intermediate_underflow():

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        p = [[1.0, 0.0], [0.0, 1.0]]
        e = [[1.0, 0.0], [epsilon, 1.0 - epsilon]]
        hmm = _HiddenMarkovModel(p, e)

        for use_scaling in [True, False]:

            decoding = hmm.decode([0, 0, 1], initial_status=[0.5, 0.5], use_scaling=use_scaling)
            assert decoding is not None, f'Epsilon: {epsilon}, Scaling: {use_scaling}'

            actual = decoding[0]
            expected = _np.log(0.5) + (2.0 * _np.log(epsilon)) + _np.log1p(-epsilon)

            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}, Scaling: {use_scaling}')

            actual = decoding[1]
            expected = _np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=float)

            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}, Scaling: {use_scaling}')

            actual = decoding[2]

            expected = _np.zeros((2, 2, 2), dtype=float)
            expected[1, 1, :] = 1.0

            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}, Scaling: {use_scaling}')


def test_decode_small_emission_probability():

    symbols = [0] * 100

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        p = [[0.5, 0.5], [0.5, 0.5]]
        e = [[epsilon, 1.0 - epsilon], [epsilon, 1.0 - epsilon]]
        hmm = _HiddenMarkovModel(p, e)

        decoding = hmm.decode(symbols)
        assert decoding is not None, f'Epsilon: {epsilon}'

        actual = decoding[0]
        expected = 100.0 * _np.log(epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = decoding[1]
        expected = 0.5

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = decoding[2]
        expected = 0.25

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_decode_small_initial_state_probability():

    p = [[1.0, 0.0], [0.0, 1.0]]
    e = [[1.0, 0.0], [0.0, 1.0]]
    hmm = _HiddenMarkovModel(p, e)

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        decoding = hmm.decode([1, 1], initial_status=[1.0 - epsilon, epsilon])
        assert decoding is not None, f'Epsilon: {epsilon}'

        actual = decoding[0]
        expected = _np.log(epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = decoding[1]
        expected = _np.array([[0.0, 0.0], [1.0, 1.0]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_decode_small_transition_emission_probability():

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        e = [[1.0, 0.0], [1.0 - epsilon, epsilon]]
        hmm = _HiddenMarkovModel(p, e)

        decoding = hmm.decode([0, 1], initial_status=[1.0, 0.0])
        assert decoding is not None, f'Epsilon: {epsilon}'

        actual = decoding[0]
        expected = 2.0 * _np.log(epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = decoding[1]
        expected = _np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

        actual = decoding[2]
        expected = _np.array([[[0.0], [1.0]], [[0.0], [0.0]]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_decode_sparse_transition_support():

    p = _np.array([[0.8, 0.2, 0.0], [0.0, 0.7, 0.3], [0.4, 0.0, 0.6]], dtype=float)
    e = _np.array([[0.7, 0.3], [0.4, 0.6], [0.2, 0.8]], dtype=float)
    hmm = _HiddenMarkovModel(p, e)

    symbols = [0, 1, 0, 1, 1, 0]
    initial_distribution = [1.0, 0.0, 0.0]

    probability = 0.0
    posterior = _np.zeros((3, len(symbols)), dtype=float)
    posterior_transitions = _np.zeros((3, 3, len(symbols) - 1), dtype=float)

    for path in _it.product(range(3), repeat=len(symbols)):

        path_probability = initial_distribution[path[0]] * e[path[0], symbols[0]]

        for t in range(1, len(symbols)):
            path_probability *= p[path[t - 1], path[t]] * e[path[t], symbols[t]]

        probability += path_probability

        for t in range(len(symbols)):
            posterior[path[t], t] += path_probability

        for t in range(1, len(symbols)):
            posterior_transitions[path[t - 1], path[t], t - 1] += path_probability

    posterior /= probability
    posterior_transitions /= probability

    for use_scaling in [True, False]:

        decoding = hmm.decode(symbols, initial_status=initial_distribution, use_scaling=use_scaling)
        assert decoding is not None

        actual = decoding[0]
        expected = _np.log(probability)

        _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)

        actual = decoding[1]
        expected = posterior

        _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        assert _np.all(actual[expected == 0.0] == 0.0)

        actual = decoding[2]
        expected = posterior_transitions

        _npt.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        assert _np.all(actual[expected == 0.0] == 0.0)


def test_next(p, e, seed, initial_state, target, output_index, value):

    hmm = _HiddenMarkovModel(p, e)

    actual = hmm.next(initial_state, target, output_index, seed)
    expected = tuple(value) if target == 'both' else value

    assert actual == expected


def test_predict(p, e, prediction_type, symbols, initial_distribution, output_indices, value):

    hmm = _HiddenMarkovModel(p, e)

    actual = hmm.predict(prediction_type, symbols, initial_distribution, output_indices)

    if actual is not None:
        actual = (round(actual[0], 8), actual[1])

    expected = value

    if expected is not None:
        expected = tuple(expected)

    assert actual == expected


def test_predict_small_transition_emission_probability():

    for epsilon in [1e-6, 1e-12, 1e-50, 1e-100, 1e-200, 1e-300]:

        hmm = _HiddenMarkovModel([[1.0 - epsilon, epsilon], [0.0, 1.0]], [[1.0, 0.0], [1.0 - epsilon, epsilon]])

        for prediction_type in ['map', 'mle', 'vit']:

            actual = hmm.predict(prediction_type, [0, 1], initial_status=[1.0, 0.0], output_indices=True)
            assert actual is not None, f'Type: {prediction_type}, Epsilon: {epsilon}'
            assert actual[1] == [0, 1], f'Type: {prediction_type}, Epsilon: {epsilon}'

            expected = 2.0 * _np.log(epsilon)
            _npt.assert_allclose(actual[0], expected, rtol=1e-8, atol=0.0, err_msg=f'Type: {prediction_type}, Epsilon: {epsilon}')


def test_predict_trajectories(p, e, steps, initial_state, output_indices, value):

    hmm = _HiddenMarkovModel(p, e)

    actual = hmm.predict_trajectory(steps, initial_state, output_indices)
    expected = value

    assert actual == expected


def test_predict_viterbi_bruteforce():

    models = [
        (
            [[0.95, 0.05], [0.10, 0.90]],
            [[0.2, 0.2, 0.2, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1, 0.6]],
            [4, 1, 1, 4]
        ),
        (
            [[0.6, 0.4], [0.7, 0.3]],
            [[0.5, 0.1, 0.4], [0.2, 0.2, 0.6]],
            [2, 2, 2, 2]
        ),
        (
            [[0.6, 0.4], [0.7, 0.3]],
            [[1.0, 0.0, 0.0], [0.2, 0.2, 0.6]],
            [2, 0, 2, 2]
        ),
        (
            [[0.5, 0.5], [0.5, 0.5]],
            [[0.5, 0.5], [0.5, 0.5]],
            [0, 1, 0, 1]
        )
    ]

    for p, e, symbols in models:

        hmm = _HiddenMarkovModel(p, e)
        p = _np.array(p, dtype=float)
        e = _np.array(e, dtype=float)

        initial_distributions = [
            _np.ones(hmm.n, dtype=float) / hmm.n,
            _np.eye(hmm.n, dtype=float)[0],
            _np.eye(hmm.n, dtype=float)[-1]
        ]

        for initial_distribution in initial_distributions:

            probabilities = {}

            for path in _it.product(range(hmm.n), repeat=len(symbols)):

                probability = initial_distribution[path[0]] * e[path[0], symbols[0]]

                for t, symbol in enumerate(symbols[1:], start=1):

                    probability *= p[path[t - 1], path[t]]
                    probability *= e[path[t], symbol]

                probabilities[path] = probability

            maximum_probability = max(probabilities.values())

            actual = hmm.predict('vit', symbols, initial_distribution, True)

            if maximum_probability == 0.0:
                assert actual is None
            else:

                assert actual is not None

                log_probability, states = actual
                predicted_path = tuple(states)

                expected = _np.log(maximum_probability)

                _npt.assert_allclose(log_probability, expected, rtol=1e-10, atol=1e-12)
                _npt.assert_allclose(probabilities[predicted_path], maximum_probability, rtol=1e-10, atol=1e-12)


def test_predict_viterbi_log_probability():

    p = [[0.6, 0.4], [0.7, 0.3]]
    e = [[0.5, 0.1, 0.4], [0.2, 0.2, 0.6]]
    hmm = _HiddenMarkovModel(p, e)

    symbols = [2, 2, 2, 2]

    for initial_distribution in [None, 0, 1, [0.7, 0.3]]:

        prediction = hmm.predict('vit', symbols, initial_distribution, True)
        assert prediction is not None

        decoding = hmm.decode(symbols, initial_distribution)
        assert decoding is not None

        viterbi_log_probability = prediction[0]
        observation_log_probability = decoding[0]

        assert viterbi_log_probability <= observation_log_probability + 1e-12


def test_predict_viterbi_unfeasibility():

    p = [[1.0, 0.0], [0.0, 1.0]]
    e = [[1.0, 0.0], [0.0, 1.0]]
    hmm = _HiddenMarkovModel(p, e)

    symbols = [0, 1]

    prediction = hmm.predict('vit', symbols, None, True)

    assert prediction is None


def test_propagate(p, e, target, steps, initial_status, output_last, value):

    hmm = _HiddenMarkovModel(p, e)

    distributions = hmm.propagate(target, steps, initial_status, output_last)
    distributions = distributions if isinstance(distributions, list) else [distributions]

    actual = _np.vstack(distributions, dtype=float)
    expected = _np.array(value, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_sequence_probability(p, e, symbols, initial_status, value):

    hmm = _HiddenMarkovModel(p, e)

    actual = hmm.sequence_probability(symbols, initial_status)
    expected = _np.array(value, dtype=float)

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_simulate(p, e, seed, steps, initial_state, final_state, final_symbol, output_indices, value):

    hmm = _HiddenMarkovModel(p, e)

    actual = hmm.simulate(steps, initial_state, final_state, final_symbol, output_indices, seed)
    expected = tuple(value)

    assert actual == expected

    if initial_state is not None:

        actual = actual[0][0]
        expected = initial_state

        assert actual == expected
