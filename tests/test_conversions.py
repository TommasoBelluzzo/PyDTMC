# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Standard

import os as _os
import random as _rd
import tempfile as _tf

# Libraries

import networkx as _nx
import numpy as _np
import numpy.random as _npr
import numpy.testing as _npt
import pytest as _pt

# Internal

# noinspection PyProtectedMember
from pydtmc._constants import (
    TINY as _TINY
)

from pydtmc.hidden_markov_model import (
    HiddenMarkovModel as _HiddenMarkovModel
)

from pydtmc.markov_chain import (
    MarkovChain as _MarkovChain
)

from tests.utilities import (
    assert_stochastic_matrix as _assert_stochastic_matrix
)


#############
# FUNCTIONS #
#############

def _generate_objects(seed, runs, maximum_size):

    random_state = _rd.getstate()
    _rd.seed(seed)

    rng = _npr.RandomState(seed)  # pylint: disable=no-member

    objects = []

    for _ in range(runs):

        obj_mc = _rd.random() < 0.5
        obj_from_matrix = _rd.random() < 0.5
        size = _rd.randint(2, maximum_size)

        if obj_mc:

            if obj_from_matrix:
                m = rng.randint(101, size=(size, size))
                obj = _MarkovChain.from_matrix(m)
            else:
                zeros = _rd.randint(0, size)
                obj = _MarkovChain.random(size, zeros=zeros, seed=seed)

            objects.append((obj, lambda x: [x.to_matrix()]))

        else:

            size_multiplier = _rd.randint(1, 3)
            n, k = size, size * size_multiplier

            if obj_from_matrix:
                mp, me = rng.randint(101, size=(n, n)), rng.randint(101, size=(n, k))
                obj = _HiddenMarkovModel.from_matrices(mp, me)
            else:
                zeros = _rd.randint(0, size)
                p_zeros, e_zeros = zeros, zeros * size_multiplier
                obj = _HiddenMarkovModel.random(n, k, p_zeros=p_zeros, e_zeros=e_zeros, seed=seed)

            objects.append((obj, lambda x: x.to_matrices()))

    _rd.setstate(random_state)

    return objects


#########
# TESTS #
#########

def test_dictionary(seed, runs, maximum_size):

    objects = _generate_objects(seed, runs, maximum_size)

    for obj, to_matrices in objects:

        obj_matrices = to_matrices(obj)

        d = obj.to_dictionary()

        obj_from = obj.from_dictionary(d)
        obj_from_matrices = to_matrices(obj_from)

        for index, obj_matrix in enumerate(obj_matrices):

            obj_from_matrix = obj_from_matrices[index]

            _npt.assert_allclose(obj_from_matrix, obj_matrix, rtol=1e-5, atol=1e-8)
            _assert_stochastic_matrix(obj_from_matrix)


# noinspection PyBroadException
@_pt.mark.slow
def test_file(seed, runs, maximum_size, file_extension):

    objects = _generate_objects(seed, runs, maximum_size)

    for obj, to_matrices in objects:

        obj_matrices = to_matrices(obj)

        file_handler, file_path = _tf.mkstemp(suffix=file_extension)
        _os.close(file_handler)

        try:
            obj.to_file(file_path)
            obj_from = obj.from_file(file_path)
            exception = False
        except Exception:
            obj_from = None
            exception = True

        try:
            _os.remove(file_path)
        except Exception:
            # Failure is intentionally ignored.
            pass

        assert exception is False

        if isinstance(obj, _HiddenMarkovModel):
            assert obj.states == obj_from.states
            assert obj.symbols == obj_from.symbols
        else:
            assert obj.states == obj_from.states

        obj_from_matrices = to_matrices(obj_from)

        for index, obj_matrix in enumerate(obj_matrices):
            obj_from_matrix = obj_from_matrices[index]
            _npt.assert_array_equal(obj_from_matrix, obj_matrix)
            _assert_stochastic_matrix(obj_from_matrix)


def test_file_txt_invalid():

    lines = (
        'S"1 S2 0.5',
        '"S1 S2 0.5',
        '"S1"S2 0.5',
        r'"S\q1" S2 0.5',
        '"S1" "S2" "0.5"',
        '"S1" "S2" 0.5 extra'
    )

    with _tf.TemporaryDirectory() as directory:

        file_path = _os.path.join(directory, 'invalid.txt')

        for line in lines:

            with open(file_path, mode='w', encoding='utf-8') as file:
                file.write(f'{line}\n')

            with _pt.raises(ValueError, match='The file contains invalid lines.'):
                _MarkovChain.from_file(file_path)


def test_file_roundtrip():

    subnormal = _np.nextafter(0.0, 1.0)

    p = _np.array([
        [1.0, _TINY, subnormal],
        [0.12345678901234567, 0.23456789012345678, 0.64197532086419755],
        [-0.0, 0.0, 1.0]
    ], dtype=float)

    e = _np.array([
        [1.0, _TINY, subnormal, -0.0],
        [0.1, 0.2, 0.3, 0.4],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

    states = [' 東京 ', 'S"2', 'S\\1']
    symbols = ['E\n4', 'E\t2', 'E\r1', 'É,<&3>']

    objects = [
        _MarkovChain(p, states),
        _HiddenMarkovModel(p, e, states, symbols)
    ]

    with _tf.TemporaryDirectory() as directory:

        for extension in ('.csv', '.json', '.txt', '.xml'):

            for index, obj in enumerate(objects):

                file_path = _os.path.join(directory, f'model_{index}{extension}')

                obj_from = obj

                for _ in range(3):

                    obj_from.to_file(file_path)
                    obj_from = obj.from_file(file_path)

                    assert obj.states == obj_from.states

                    _npt.assert_array_equal(obj_from.p, obj.p)
                    _assert_stochastic_matrix(obj_from.p)

                    assert obj_from.p.tobytes() == obj.p.tobytes()

                    if isinstance(obj, _HiddenMarkovModel):

                        assert obj.symbols == obj_from.symbols

                        _npt.assert_array_equal(obj_from.e, obj.e)
                        _assert_stochastic_matrix(obj_from.e)

                        assert obj_from.e.tobytes() == obj.e.tobytes()


@_pt.mark.slow
def test_graph(seed, runs, maximum_size):

    objects = _generate_objects(seed, runs, maximum_size)

    for obj, to_matrices in objects:

        obj_matrices = to_matrices(obj)

        graph = obj.to_graph()

        obj_from = obj.from_graph(graph)
        obj_from_matrices = to_matrices(obj_from)

        for index, obj_matrix in enumerate(obj_matrices):
            obj_from_matrix = obj_from_matrices[index]
            _npt.assert_allclose(obj_from_matrix, obj_matrix, rtol=1e-5, atol=1e-8)

        graph = _nx.MultiDiGraph(graph)

        obj_from = obj.from_graph(graph)
        obj_from_matrices = to_matrices(obj_from)

        for index, obj_matrix in enumerate(obj_matrices):
            obj_from_matrix = obj_from_matrices[index]
            _npt.assert_allclose(obj_from_matrix, obj_matrix, rtol=1e-5, atol=1e-8)
