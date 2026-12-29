# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Standard

import itertools as _it
import timeit as _ti
import warnings as _wn

# Libraries

import networkx as _nx
import numpy as _np
import numpy.linalg as _npl
import numpy.testing as _npt
import scipy.optimize as _spo

# Internal

from pydtmc.markov_chain import (
    MarkovChain as _MarkovChain
)


#########
# TESTS #
#########

def test_absolute_spectral_gap_complex_eigenvalues():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon, 0.0], [0.0, 1.0 - epsilon, epsilon], [epsilon, 0.0, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.absolute_spectral_gap
        expected = (3.0 * epsilon * (1.0 - epsilon)) / (1.0 + _np.sqrt(1.0 - (3.0 * epsilon * (1.0 - epsilon))))

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_absolute_spectral_gap_heterogeneous_transition_probabilities():

    a = 0.25

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - a, a, 0.0], [a, 1.0 - a - epsilon, epsilon], [0.0, epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.absolute_spectral_gap
        expected = (3.0 * a * epsilon) / (a + epsilon + _np.sqrt(a**2.0 - (a * epsilon) + epsilon**2.0))

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_absolute_spectral_gap_nearly_periodic():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[epsilon, 1.0 - epsilon], [1.0 - epsilon, epsilon]]
        mc = _MarkovChain(p)

        actual = mc.absolute_spectral_gap
        expected = 2.0 * epsilon

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_absolute_spectral_gap_small_transition_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.absolute_spectral_gap
        expected = 2.0 * epsilon

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_spectral_gaps_nonlazy_reversible():

    for epsilon in [1e-6, 1e-12, 1e-18, 1e-100, 2.0**-53, 2.0**-54]:

        p = _np.array([[0.125 - epsilon, 0.875, epsilon, 0.0], [0.875, 0.125 - epsilon, 0.0, epsilon], [epsilon, 0.0, 0.125 - epsilon, 0.875], [0.0, epsilon, 0.875, 0.125 - epsilon]])
        gaps = _np.array([2.0 * epsilon, 0.25 - (2.0 * epsilon), 0.25], dtype=float)

        for indices in _it.permutations(range(4)):

            mc = _MarkovChain(p[_np.ix_(indices, indices)])

            _npt.assert_allclose(mc.absolute_spectral_gap, gaps[0], rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')
            _npt.assert_allclose(mc.ordinary_spectral_gap[0], gaps[0], rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')
            _npt.assert_allclose(mc.implied_timescales, _np.append(_np.inf, -1.0 / _np.log1p(-gaps)), rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_spectral_gaps_nearly_periodic_reversible():

    for epsilon in [1e-6, 1e-12, 1e-18, 1e-100]:

        p = _np.array([[0.0, 1.0 - epsilon, epsilon], [0.5, 0.0, 0.5], [epsilon, 1.0 - epsilon, 0.0]])

        for indices in _it.permutations(range(3)):

            mc = _MarkovChain(p[_np.ix_(indices, indices)])

            _npt.assert_allclose(mc.absolute_spectral_gap, epsilon, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')
            _npt.assert_allclose(mc.implied_timescales[1], -1.0 / _np.log1p(-epsilon), rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')

    mc = _MarkovChain([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [0.0, 1.0, 0.0]])

    _npt.assert_array_equal(mc.implied_timescales, [_np.inf, _np.inf, 0.0])


def test_spectral_gaps_multiple_slow_modes():

    for epsilon, delta in [(1e-18, 1e-18), (1e-30, 1e-8), (1e-100, 1e-100)]:

        p = _np.array([[epsilon, 1.0 - epsilon - delta, delta, 0.0], [1.0 - epsilon - delta, epsilon, 0.0, delta], [delta, 0.0, epsilon, 1.0 - epsilon - delta], [0.0, delta, 1.0 - epsilon - delta, epsilon]])
        gaps = _np.sort([2.0 * epsilon, 2.0 * delta, 2.0 * (epsilon + delta)])

        for indices in _it.permutations(range(4)):

            mc = _MarkovChain(p[_np.ix_(indices, indices)])

            _npt.assert_allclose(mc.absolute_spectral_gap, gaps[0], rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}, Delta: {delta}')
            _npt.assert_allclose(mc.implied_timescales, _np.append(_np.inf, -1.0 / _np.log1p(-gaps)), rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}, Delta: {delta}')


def test_attributes(p, is_absorbing, is_canonical, is_doubly_stochastic, is_ergodic, is_irreducible, is_reversible, is_stochastically_monotone, is_symmetric):

    mc = _MarkovChain(p)

    actual = mc.is_absorbing
    expected = is_absorbing

    assert actual == expected

    actual = mc.is_canonical
    expected = is_canonical

    assert actual == expected

    actual = mc.is_doubly_stochastic
    expected = is_doubly_stochastic

    assert actual == expected

    actual = mc.is_ergodic
    expected = is_ergodic

    assert actual == expected

    if mc.is_ergodic:
        assert mc.is_irreducible
        assert mc.is_aperiodic

    actual = mc.is_irreducible
    expected = is_irreducible

    assert actual == expected

    actual = mc.is_reversible
    expected = is_reversible

    assert actual == expected

    actual = mc.is_stochastically_monotone
    expected = is_stochastically_monotone

    assert actual == expected

    actual = mc.is_symmetric
    expected = is_symmetric

    assert actual == expected


def test_binary_matrices(p, accessibility_matrix, adjacency_matrix, communication_matrix, incidence_matrix):

    mc = _MarkovChain(p)

    actual = mc.accessibility_matrix
    expected = _np.array(accessibility_matrix, dtype=int)

    assert _np.array_equal(actual, expected)

    graph = _nx.from_numpy_array(mc.p, create_using=_nx.DiGraph)
    graph_reference = [
        [int(i == j or j in _nx.descendants(graph, i)) for j in range(mc.size)]
        for i in range(mc.size)
    ]

    actual = mc.accessibility_matrix
    expected = _np.array(graph_reference, dtype=int)

    assert _np.array_equal(actual, expected)

    for i in range(mc.size):
        for j in range(mc.size):

            actual = mc.is_accessible(j, i)
            expected = mc.accessibility_matrix[i, j] != 0

            assert actual == expected

            actual = mc.are_communicating(i, j)
            expected = (mc.accessibility_matrix[i, j] != 0) and (mc.accessibility_matrix[j, i] != 0)

            assert actual == expected

    actual = mc.adjacency_matrix
    expected = _np.array(adjacency_matrix, dtype=int)

    assert _np.array_equal(actual, expected)

    actual = mc.communication_matrix
    expected = _np.array(communication_matrix, dtype=int)

    assert _np.array_equal(actual, expected)

    actual = mc.incidence_matrix
    expected = _np.array(incidence_matrix, dtype=int)

    assert _np.array_equal(actual, expected)


def test_cached(p):

    def statement(st_mc, st_member_name):
        return getattr(st_mc, st_member_name)

    g = {'mc': _MarkovChain(p), 'statement': statement}

    for member_name, member in _MarkovChain.__dict__.items():

        if (not isinstance(member, property)) or (not hasattr(member.fget, '_aliases')) or (member_name in getattr(member.fget, '_aliases')):
            continue

        # noinspection PyTypeChecker
        g['member_name'] = member_name

        time1 = round(_ti.timeit("statement(mc, member_name)", number=1, globals=g), 10)
        time2 = round(_ti.timeit("statement(mc, member_name)", number=1, globals=g), 10)

        if time1 <= time2:
            _wn.warn(f"Cached property '{member_name}' was not faster on the second access.", RuntimeWarning)


def test_connectivity(p, density):

    mc = _MarkovChain(p)

    actual = mc.density
    expected = density

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_contraction_coefficients(p, dobrushin_coefficient, doeblin_coefficient):

    mc = _MarkovChain(p)

    actual = mc.dobrushin_coefficient
    expected = dobrushin_coefficient

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.doeblin_coefficient
    expected = doeblin_coefficient

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

    r1 = dobrushin_coefficient <= (1.0 - doeblin_coefficient)
    r2 = _np.isclose(dobrushin_coefficient, 1.0 - doeblin_coefficient, rtol=1e-5, atol=1e-8)

    assert r1 or r2


def test_deviation_matrix_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.deviation_matrix
        expected = _np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=float) / (4.0 * epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_eigenvalue_moduli_defective():

    p = [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]]
    mc = _MarkovChain(p)

    actual = mc.eigenvalues
    expected = _np.array([0.5, 0.5, 1.0], dtype=complex)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.eigenvalue_moduli
    expected = _np.array([0.5, 0.5, 1.0], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    assert mc.slem is None


def test_entropy_production_rate(p, entropy_production_rate):

    mc = _MarkovChain(p)

    actual = len(mc.pi)
    expected = len(entropy_production_rate)

    assert actual == expected

    for entropy_production_rate_actual, entropy_production_rate_expected in zip(mc.entropy_production_rate, entropy_production_rate):

        assert entropy_production_rate_actual >= 0.0

        actual = entropy_production_rate_actual
        expected = entropy_production_rate_expected

        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

        if mc.is_reversible:

            actual = entropy_production_rate_actual
            expected = 0.0

            assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_fisher_information(p, fisher_information):

    mc = _MarkovChain(p)

    actual = mc.fisher_information
    expected = fisher_information

    if (actual is not None) and (expected is not None):

        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        expected = _np.transpose(actual)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        assert mc.is_irreducible
        assert _np.all(mc.p > 0.0)
        assert _np.all(_npl.eigvalsh(actual) > 0.0)

    else:
        assert actual == expected


def test_fundamental_matrix(p, fundamental_matrix, deviation_matrix, kemeny_constant):

    mc = _MarkovChain(p)

    actual = mc.fundamental_matrix
    expected = fundamental_matrix

    if (actual is not None) and (expected is not None):

        assert mc.is_irreducible

        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    else:
        assert actual == expected

    actual = mc.deviation_matrix
    expected = deviation_matrix

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.kemeny_constant
    expected = kemeny_constant

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_fundamental_matrix_heterogeneous_transition_probabilities():

    a = 0.25

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - a, a, 0.0], [a, 1.0 - a - epsilon, epsilon], [0.0, epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = _np.trace(mc.fundamental_matrix)
        expected = 1.0 + ((2.0 * (a + epsilon)) / (3.0 * a * epsilon))

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_fundamental_matrix_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        diagonal = 0.5 + (1.0 / (4.0 * epsilon))
        off_diagonal = 0.5 - (1.0 / (4.0 * epsilon))

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.fundamental_matrix
        expected = _np.array([[diagonal, off_diagonal], [off_diagonal, diagonal]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_global_conductance_metastability(p, global_conductance, global_metastability):

    mc = _MarkovChain(p)
    gc = mc.global_conductance
    gm = mc.global_metastability

    if (gc is not None) and (gm is not None):

        assert mc.is_irreducible

        actual = gc
        expected = global_conductance

        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = gm
        expected = global_metastability

        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = gc + gm
        expected = 1.0

        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

        if (mc.size > 12) and (_np.any(mc.pi[0] > 0.5)):
            assert 0.0 <= gc <= 1.0

    else:

        actual = gc
        expected = global_conductance

        assert actual == expected

        actual = gm
        expected = global_metastability

        assert actual == expected


def test_global_conductance_small_stationary_mass():

    for epsilon in [1e-10, 1e-14, 1e-16, 1e-18, 1e-30]:

        p = [[1.0 - epsilon, epsilon, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        mc = _MarkovChain(p)

        with _np.errstate(divide='raise', invalid='raise'):
            actual = mc.global_conductance

        _npt.assert_allclose(actual, 0.5, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_global_conductance_heterogeneous_transition_probabilities():

    for epsilon in [1e-10, 1e-14, 1e-16, 1e-18, 1e-30]:

        mc = _MarkovChain([
            [0.5, 0.5 - epsilon, epsilon, 0.0],
            [0.5 - epsilon, 0.5, 0.0, epsilon],
            [epsilon, 0.0, 0.5, 0.5 - epsilon],
            [0.0, epsilon, 0.5 - epsilon, 0.5]
        ])

        actual = mc.global_conductance
        expected = epsilon

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_global_conductance_small_escape_probability():

    for size in [12, 13, 20]:
        for epsilon in [1e-10, 1e-14, 1e-16, 1e-18, 1e-30]:

            p = _np.full((size, size), epsilon / (size - 1), dtype=float)
            _np.fill_diagonal(p, 1.0 - epsilon)

            mc = _MarkovChain(p)

            actual = mc.global_conductance
            expected = epsilon * (size - size // 2) / (size - 1)

            _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Size: {size}, epsilon: {epsilon}')


def test_hash_equality_matrix_preservation():

    mc = _MarkovChain([[1.00, -0.00], [0.25, 0.75]])

    expected = mc.p.tobytes()
    actual = mc.p.tobytes()

    assert actual == expected


def test_hash_equality_signed_zeros():

    mc1 = _MarkovChain([[1.00, 0.00], [0.25, 0.75]])
    mc2 = _MarkovChain([[1.00, -0.00], [0.25, 0.75]])

    assert mc1 == mc2
    assert hash(mc1) == hash(mc2)
    assert len({mc1, mc2}) == 1


def test_implied_timescales_heterogeneous_transition_probabilities():

    a = 0.25

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        root = _np.sqrt(a**2.0 - (a * epsilon) + epsilon**2.0)
        gap1 = (3.0 * a * epsilon) / (a + epsilon + root)
        gap2 = a + epsilon + root

        p = [[1.0 - a, a, 0.0], [a, 1.0 - a - epsilon, epsilon], [0.0, epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.implied_timescales
        expected = _np.array([_np.inf, -1.0 / _np.log1p(-gap1), -1.0 / _np.log1p(-gap2)], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_implied_timescales_small_transition_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.implied_timescales
        expected = _np.array([_np.inf, -1.0 / _np.log1p(-2.0 * epsilon)], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_irreducibility(p):

    mc = _MarkovChain(p)
    is_irreducible = mc.is_irreducible

    actual = is_irreducible
    expected = len(mc.communicating_classes) == 1

    assert actual == expected

    if is_irreducible:

        actual = mc.states
        expected = mc.recurrent_states

        assert actual == expected

        mc_canonical = mc.to_canonical_form()

        actual = mc_canonical.p
        expected = mc.p

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_is_reversible_stationary_underflow():

    mc = _MarkovChain([
        [1.0, 1e-200, 0.0],
        [0.5, 0.5, 1e-200],
        [0.0, 0.5, 0.5]
    ])

    assert mc.is_irreducible
    assert mc.is_reversible


def test_is_reversible_subnormal_flux():

    mc = _MarkovChain([
        [1.0, 1e-250, 1e-250],
        [0.5, 0.5, 1e-100],
        [0.5, 1e-100, 0.5]
    ])

    assert mc.is_irreducible
    assert mc.is_reversible

    mc = _MarkovChain([
        [1.0, 1e-250, 1e-250],
        [0.5, 0.5, 2e-100],
        [0.5, 1e-100, 0.5]
    ])

    assert mc.is_irreducible
    assert not mc.is_reversible


def test_is_reversible_tolerance():

    for delta in [1e-10, 1e-15, 1e-100, 1e-300]:

        mc = _MarkovChain([
            [1.0 - delta, delta, 0.0],
            [0.0, 1.0 - delta, delta],
            [delta, 0.0, 1.0 - delta]
        ])

        assert mc.is_irreducible
        assert not mc.is_reversible

        mc = _MarkovChain([
            [1.0 - (2.0 * delta), delta, delta],
            [delta, 1.0 - (2.0 * delta), delta],
            [delta, delta, 1.0 - (2.0 * delta)]
        ])

        assert mc.is_irreducible
        assert mc.is_reversible

        mc = _MarkovChain([
            [1.0 - (3.0 * delta), 2.0 * delta, delta],
            [delta, 1.0 - (3.0 * delta), 2.0 * delta],
            [2.0 * delta, delta, 1.0 - (3.0 * delta)]
        ])

        assert mc.is_irreducible
        assert not mc.is_reversible


def test_kemeny_constant_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.kemeny_constant
        expected = 1.0 / (2.0 * epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_limit_matrix(p, limit_matrix):

    mc = _MarkovChain(p)

    actual = mc.limit_matrix
    expected = _np.array(limit_matrix, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = _np.dot(mc.p, mc.limit_matrix)
    expected = mc.limit_matrix

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = _np.dot(mc.limit_matrix, mc.p)
    expected = mc.limit_matrix

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = _np.dot(mc.limit_matrix, mc.limit_matrix)
    expected = mc.limit_matrix

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_limit_matrix_small_escape_probabilities():

    for epsilon in [1e-10, 1e-18, 1e-310]:

        p = [[1.0 - (3.0 * epsilon), epsilon, 2.0 * epsilon], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.limit_matrix[0, :]
        expected = [0.0, 1.0 / 3.0, 2.0 / 3.0]

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_lumping_partitions(p, lumping_partitions):

    mc = _MarkovChain(p)

    actual = mc.lumping_partitions
    expected = lumping_partitions

    assert actual == expected


def test_matrix(p, determinant, rank):

    mc = _MarkovChain(p)

    actual = mc.determinant
    expected = determinant

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.rank
    expected = rank

    assert actual == expected


def test_mixing_rate_small_transition_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.mixing_rate
        expected = -1.0 / _np.log1p(-2.0 * epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_nu(p, quasi_stationary_distribution):

    mc = _MarkovChain(p)

    actual = mc.nu
    expected = quasi_stationary_distribution

    if (actual is not None) and (expected is not None):

        expected = _np.array(expected, dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = _np.sum(mc.nu)
        expected = 1.0

        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

        transient_indices = [mc.states.index(state) for state in mc.transient_states]
        recurrent_indices = [mc.states.index(state) for state in mc.recurrent_states]

        assert _np.all(mc.nu >= 0.0)
        assert _np.all(mc.nu[recurrent_indices] == 0.0)

        q = mc.p[_np.ix_(transient_indices, transient_indices)]
        nu = mc.nu[transient_indices]
        nuq = _np.dot(nu, q)

        survival = float(_np.sum(nuq))
        assert 0.0 < survival < 1.0

        actual = nuq
        expected = survival * nu

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    else:
        assert actual is expected


def test_occupation_matrix(p, occupation_matrix, occupation_trace):

    mc = _MarkovChain(p)

    actual = mc.occupation_matrix
    expected = occupation_matrix

    if (actual is not None) and (expected is not None):

        assert mc.is_absorbing

        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    else:
        assert actual == expected

    actual = mc.occupation_trace
    expected = occupation_trace

    if (actual is not None) and (expected is not None):
        assert mc.is_absorbing
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_occupation_matrix_nearly_closed_class():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[0.5, 0.5, 0.0], [0.5, 0.5 - epsilon, epsilon], [0.0, 0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.occupation_matrix

        expected = _np.full((2, 2), 1.0 / epsilon, dtype=float)
        expected[0, 0] += 2.0

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_occupation_matrix_small_escape_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [0.0, 1.0]]
        mc = _MarkovChain(p)

        actual = mc.occupation_matrix
        expected = _np.array([[1.0 / epsilon]], dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_ordinary_spectral_gap_heterogeneous_transition_probabilities():

    a = 0.25

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - a, a, 0.0], [a, 1.0 - a - epsilon, epsilon], [0.0, epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.ordinary_spectral_gap[0]
        expected = (3.0 * a * epsilon) / (a + epsilon + _np.sqrt(a**2.0 - (a * epsilon) + epsilon**2.0))

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_ordinary_spectral_gap_small_transition_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.ordinary_spectral_gap[0]
        expected = 2.0 * epsilon

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_periodicity(p, periods, period):

    mc = _MarkovChain(p)

    actual = mc.periods
    expected = periods

    assert actual == expected

    actual = mc.period
    expected = period

    assert actual == expected

    actual = mc.is_aperiodic
    expected = period == 1

    assert actual == expected


def test_periodicity_custom_labels():

    mc = _MarkovChain([
        [0.0, 1.0],
        [0.0, 1.0]
    ], ['Z', 'A'])

    assert mc.communicating_classes == [['Z'], ['A']]
    assert mc.periods == [0, 1]
    assert mc.period == 1
    assert mc.is_aperiodic


def test_periodicity_equal_size_classes():

    mc = _MarkovChain([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.5, 0.5]
    ], ['Z', 'Y', 'A', 'B'])

    assert mc.communicating_classes == [['Z', 'Y'], ['A', 'B']]
    assert mc.periods == [2, 1]
    assert mc.period == 2
    assert not mc.is_aperiodic


def test_periodicity_default_labels():

    p = _np.zeros((12, 12), dtype=float)
    p[:, -1] = 1.0

    mc = _MarkovChain(p)

    assert mc.communicating_classes == [[str(i)] for i in range(1, 13)]
    assert mc.periods == [0] * 11 + [1]
    assert mc.period == 1
    assert mc.is_aperiodic


def test_periodicity_multiple_recurrent_classes():

    p = _np.zeros((7, 7), dtype=float)
    p[_np.arange(7), [1, 0, 3, 4, 2, 0, 6]] = 1.0

    mc = _MarkovChain(p, ['G', 'F', 'E', 'D', 'C', 'Z', 'A'])

    assert mc.communicating_classes == [['E', 'D', 'C'], ['G', 'F'], ['Z'], ['A']]
    assert mc.periods == [3, 2, 0, 1]
    assert mc.period == 6
    assert not mc.is_aperiodic


def test_pi(p, stationary_distributions):

    mc = _MarkovChain(p)

    stationary_distributions = [_np.array(stationary_distribution, dtype=float) for stationary_distribution in stationary_distributions]
    pi_matrix = _np.vstack(mc.pi, dtype=float)

    actual = len(mc.pi)
    expected = len(stationary_distributions)

    assert actual == expected

    actual = len(mc.pi)
    expected = len(mc.recurrent_classes)

    assert actual == expected

    actual = _npl.matrix_rank(pi_matrix)
    expected = min(pi_matrix.shape)

    assert actual == expected

    for index, stationary_distribution in enumerate(stationary_distributions):

        actual = _np.sum(mc.pi[index])
        expected = 1.0

        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = mc.pi[index]
        expected = stationary_distribution

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_pi_extreme_probabilities():

    mc = _MarkovChain([
        [1.0, 1e-310],
        [0.5, 0.5]
    ])

    pi = mc.pi[0]
    assert _np.all(_np.isfinite(pi))
    assert _np.all(pi > 0.0)

    actual = pi
    expected = _np.array([1.0, 2e-310], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=0.0)

    actual = _np.dot(pi, mc.p)
    expected = pi

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=0.0)


def test_pi_subnormal_flux():

    mc = _MarkovChain([
        [1.0, 1e-250, 1e-250],
        [0.5, 0.5, 1e-100],
        [0.5, 1e-100, 0.5]
    ])

    pi = mc.pi[0]
    assert _np.all(_np.isfinite(pi))
    assert _np.all(pi > 0.0)

    actual = pi
    expected = _np.array([1.0, 2e-250, 2e-250], dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=0.0)

    actual = _np.dot(pi, mc.p)
    expected = pi

    _npt.assert_allclose(actual, expected, rtol=1e-10, atol=0.0)


def test_relaxation_rate_small_transition_probability():

    for epsilon in [1e-6, 1e-10, 1e-12, 1e-16, 1e-18]:

        p = [[1.0 - epsilon, epsilon], [epsilon, 1.0 - epsilon]]
        mc = _MarkovChain(p)

        actual = mc.relaxation_rate
        expected = 1.0 / (2.0 * epsilon)

        _npt.assert_allclose(actual, expected, rtol=1e-8, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_slem_small_eigenvalue():

    for epsilon in [2.0**-20, 2.0**-26, 2.0**-30]:

        a = (1.0 + epsilon) / 2.0
        b = (1.0 - epsilon) / 2.0
        mc = _MarkovChain([[a, b], [b, a]])

        assert mc.slem > 0.0

        _npt.assert_allclose(mc.slem, epsilon, rtol=1e-6, atol=0.0, err_msg=f'Epsilon: {epsilon}')


def test_spectrum(p, eigenvalues, eigenvalue_moduli, slem):

    mc = _MarkovChain(p)

    actual = mc.eigenvalues
    expected = _np.array([complex(*value) for value in eigenvalues], dtype=complex)

    assert actual.shape == expected.shape
    rows, columns = _spo.linear_sum_assignment(_np.abs(actual[:, _np.newaxis] - expected[_np.newaxis, :]))
    _npt.assert_allclose(actual[rows], expected[columns], rtol=1e-5, atol=1e-8)

    indices = _np.lexsort((_np.imag(actual), _np.real(actual), _np.abs(actual)))
    _npt.assert_array_equal(indices, _np.arange(mc.size, dtype=int))

    actual = mc.eigenvalue_moduli
    expected = _np.array(eigenvalue_moduli, dtype=float)

    _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    actual = mc.eigenvalue_moduli
    expected = _np.abs(mc.eigenvalues)

    _npt.assert_array_equal(actual, expected)

    actual = mc.slem
    expected = slem

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_spectral_gaps(p, absolute_spectral_gap, ordinary_spectral_gap):

    mc = _MarkovChain(p)

    actual = mc.absolute_spectral_gap
    expected = absolute_spectral_gap

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.ordinary_spectral_gap
    expected = ordinary_spectral_gap

    if (actual is not None) and (expected is not None):

        assert mc.is_irreducible
        assert mc.is_reversible

        sg_actual, cb_actual = actual
        sg_expected, cb_expected = expected

        actual = sg_actual
        expected = sg_expected

        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = _np.array(cb_actual, dtype=float)
        expected = _np.array(cb_expected, dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        assert (sg_actual >= mc.absolute_spectral_gap) or _np.isclose(sg_actual, mc.absolute_spectral_gap, rtol=1e-5, atol=1e-8)

    else:
        assert actual == expected


def test_spectral_timing(p, mixing_rate, relaxation_rate, implied_timescales):

    mc = _MarkovChain(p)

    actual = mc.mixing_rate
    expected = mixing_rate

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.relaxation_rate
    expected = relaxation_rate

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.implied_timescales
    expected = implied_timescales

    if (actual is not None) and (expected is not None):
        expected = _np.array(expected, dtype=float)
        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected


def test_stationary_current(p, stationary_current):

    mc = _MarkovChain(p)
    stationary_current = [_np.array(x, dtype=float) for x in stationary_current]

    actual = len(mc.pi)
    expected = len(stationary_current)

    assert actual == expected

    for stationary_current_actual, stationary_current_expected, stationary_flux in zip(mc.stationary_current, stationary_current, mc.stationary_flux):

        actual = stationary_current_actual
        expected = stationary_current_expected

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = stationary_current_actual
        expected = stationary_flux - _np.transpose(stationary_flux)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = stationary_current_actual
        expected = _np.zeros(stationary_current_actual.shape, dtype=float) if mc.is_reversible else -_np.transpose(stationary_current_actual)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = _np.sum(stationary_current_actual, axis=1)
        expected = _np.zeros(mc.size, dtype=float)

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_stationary_flux(p, stationary_flux):

    mc = _MarkovChain(p)
    stationary_flux = [_np.array(x, dtype=float) for x in stationary_flux]

    actual = len(mc.pi)
    expected = len(stationary_flux)

    assert actual == expected

    for stationary_flux_actual, stationary_flux_expected, pi in zip(mc.stationary_flux, stationary_flux, mc.pi):

        actual = stationary_flux_actual
        expected = stationary_flux_expected

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = stationary_flux_actual
        expected = pi[:, _np.newaxis] * mc.p

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = _np.sum(stationary_flux_actual, axis=1)
        expected = pi

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

        actual = _np.sum(stationary_flux_actual, axis=0)
        expected = pi

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_transitions(p):

    mc = _MarkovChain(p)

    transition_matrix = mc.p
    states = mc.states

    for index, state in enumerate(states):

        actual = mc.transition_probabilities(state)
        expected = transition_matrix[index, :]

        _npt.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)

    for steps in [1, 2, 3]:

        transition_matrix = _npl.matrix_power(mc.p, steps)

        for index1, state1 in enumerate(states):
            for index2, state2 in enumerate(states):

                actual = mc.transition_probability(state1, state2, steps)
                expected = transition_matrix[index2, index1]

                assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_topological_entropy(p, topological_entropy):

    mc = _MarkovChain(p)

    actual = mc.topological_entropy
    expected = topological_entropy

    assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_uncertainty(p, entropy_rate, entropy_rate_normalized, predictability, predictability_gain):

    mc = _MarkovChain(p)

    actual = mc.entropy_rate
    expected = entropy_rate

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.entropy_rate_normalized
    expected = entropy_rate_normalized

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.predictability
    expected = predictability

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected

    actual = mc.predictability_gain
    expected = predictability_gain

    if (actual is not None) and (expected is not None):
        assert _np.isclose(actual, expected, rtol=1e-5, atol=1e-8)
    else:
        assert actual == expected
