# -*- coding: utf-8 -*-

from __future__ import annotations

__all__ = [
    'hmm_block_entropy',
    'hmm_conditional_probabilities',
    'hmm_entropy',
    'hmm_entropy_rate',
    'hmm_entropy_rate_normalized',
    'hmm_excess_entropy',
    'hmm_hitting_probabilities',
    'hmm_information_criterion',
    'hmm_mutual_information',
    'hmm_residuals',
    'hmm_synchronization_entropy',
    'hmm_synchronization_information',
    'mc_absolute_spectral_gap',
    'mc_absorption_probabilities',
    'mc_absorption_times',
    'mc_committor_probabilities',
    'mc_commute_times_between',
    'mc_commute_times_to',
    'mc_conductance',
    'mc_cumulants',
    'mc_deviation_matrix',
    'mc_dobrushin_coefficient',
    'mc_doeblin_coefficient',
    'mc_elasticity',
    'mc_entropy_production_rate',
    'mc_entropy_rate',
    'mc_entropy_rate_normalized',
    'mc_expected_rewards',
    'mc_expected_transitions',
    'mc_expected_visits',
    'mc_first_passage_probabilities',
    'mc_first_passage_reward',
    'mc_first_passage_times_between',
    'mc_first_passage_times_to',
    'mc_fisher_information',
    'mc_fundamental_cycle_profile',
    'mc_fundamental_matrix',
    'mc_global_conductance',
    'mc_hitting_probabilities',
    'mc_hitting_times',
    'mc_implied_timescales',
    'mc_information_criterion',
    'mc_is_absorbing',
    'mc_is_aperiodic',
    'mc_is_canonical',
    'mc_is_reversible',
    'mc_kemeny_constant',
    'mc_last_visit_probabilities',
    'mc_large_deviation_rate',
    'mc_limit_matrix',
    'mc_mixing_rate',
    'mc_mixing_time',
    'mc_mixing_time_from',
    'mc_mobility_index',
    'mc_ordinary_spectral_gap',
    'mc_occupation_matrix',
    'mc_period',
    'mc_predictability_gain',
    'mc_quasi_stationary_distribution',
    'mc_reaction_rate',
    'mc_reactive_density',
    'mc_reactive_flux',
    'mc_reactive_flux_dominant',
    'mc_reactive_paths',
    'mc_recurrence_times',
    'mc_relaxation_rate',
    'mc_residuals',
    'mc_sensitivity',
    'mc_sojourn_times',
    'mc_stationary_current',
    'mc_stationary_distributions',
    'mc_stationary_flux',
    'mc_stationary_perturbation_bound',
    'mc_time_correlations',
    'mc_time_relaxations',
    'mc_time_reversal',
    'mc_topological_entropy',
    'mc_visit_count_probabilities'
]


###########
# IMPORTS #
###########

# Standard

import collections as _cl
import heapq as _hq
import itertools as _it
import math as _mt

# Libraries

import networkx as _nx
import numpy as _np
import numpy.linalg as _npl
import scipy.linalg as _spl
import scipy.optimize as _spo

# Internal

from . import _constants as _c
from . import _custom_types as _ct
from . import _inference as _i
from . import _numerical as _n


#############
# FUNCTIONS #
#############

# PRIVATE HELPERS

def _build_observable_matrix(p: _ct.tarray, observable: _ct.tobsv, observable_param: _ct.tany) -> _ct.tarray:

    if not isinstance(observable, str):
        return observable

    size = p.shape[0]
    g = _np.zeros((size, size), dtype=float)

    if observable == 'state_occupation':
        g[:, observable_param] = 1.0
    elif observable == 'transition_count':
        origin, target = observable_param
        g[origin, target] = 1.0
    elif observable == 'transition_current':
        origin, target = observable_param
        g[origin, target] = 1.0
        g[target, origin] = -1.0
    else:

        positive = p > 0.0

        if _np.any(positive != _np.transpose(positive)):  # pragma: no cover
            raise ValueError('The entropy production observable requires bidirectional transition support.')

        g[positive] = _np.log(p[positive]) - _np.log(_np.transpose(p)[positive])

    return g


def _extract_reactive_paths(rf: _ct.tarray, states1: _ct.tlist_int, states2: _ct.tlist_int) -> _ct.titer:

    size = rf.shape[0]

    sources = sorted(set(states1))
    targets = set(states2)

    rf[:, states1] = 0.0
    rf[states2, :] = 0.0

    while True:

        heap = [(-float('inf'), i) for i in sources]
        _hq.heapify(heap)

        best = {i: float('inf') for i in sources}
        maximum_flux = 0.0

        while heap:

            negative_flux, i = _hq.heappop(heap)
            flux = -negative_flux

            if best.get(i) != flux:  # pragma: no cover
                continue

            if i in targets:
                maximum_flux = flux
                break

            for j in range(size):

                next_flux = min(flux, float(rf[i, j]))

                if next_flux > best.get(j, 0.0):

                    best[j] = next_flux
                    _hq.heappush(heap, (-next_flux, j))

        if maximum_flux == 0.0:
            break

        queue = _cl.deque((i,) for i in sources)
        visited = set(sources)

        while True:

            path = queue.popleft()
            i = path[-1]

            if i in targets:
                break

            for j in range(size):

                if (j not in visited) and (rf[i, j] >= maximum_flux):

                    visited.add(j)
                    queue.append(path + (j,))

        flux = maximum_flux

        for i, j in zip(path[:-1], path[1:]):
            rf[i, j] = max(0.0, float(rf[i, j]) - flux)

        yield path, flux


def _hitting_times_statistics(p: _ct.tarray, states: _ct.tarray, mean: _ct.oarray = None, variance: _ct.oarray = None, scale: float = 1.0, solve: _ct.tany = None) -> _ct.ttup_any:

    size = p.shape[0]

    if mean is None:
        mean = _np.zeros(size, dtype=float)

    if variance is None:
        variance = _np.zeros(size, dtype=float)

    if states.size == 0:  # pragma: no cover
        return mean, variance, scale

    if solve is None:
        solve = _n.factor_restricted_system(p, states)

    boundary = _np.ones(size, dtype=bool)
    boundary[states] = False

    r = p[_np.ix_(states, boundary)]

    with _np.errstate(over='ignore', invalid='ignore'):
        values = solve((1.0 / scale) + _np.dot(r, mean[boundary]))

    if not _np.all(_np.isfinite(values)):  # pragma: no cover

        factor = 1e150

        mean /= factor
        variance = (variance / factor) / factor
        scale *= factor
        values = solve((1.0 / scale) + _np.dot(r, mean[boundary]))

    mean[states] = values

    factor = max(1.0, float(_np.max(mean)) / 1e150)

    if factor > 1.0:
        mean /= factor
        variance = (variance / factor) / factor
        scale *= factor

    probabilities = p[states, :]
    reference = _np.argmax(probabilities, axis=1)

    differences = mean[_np.newaxis, :] - mean[reference, _np.newaxis]
    differences[probabilities == 0.0] = 0.0
    differences -= _np.sum(probabilities * differences, axis=1)[:, _np.newaxis]
    differences *= _np.sqrt(probabilities)

    b = _np.sum(differences**2.0, axis=1) + _np.dot(r, variance[boundary])
    variance[states] = _n.clean_variance(solve(b))

    return mean, variance, scale


def _passage_times_mixture_variance(probabilities: _ct.tarray, mean: _ct.tarray, variance: _ct.tarray, scale: float) -> float:

    positive = probabilities > 0.0
    probabilities = probabilities[positive]
    mean = mean[positive]
    variance = variance[positive]

    differences = mean - mean[_np.argmax(probabilities)]
    differences -= _np.dot(probabilities, differences)
    differences *= _np.sqrt(probabilities)

    ptmv = _np.dot(probabilities, variance) + _np.dot(differences, differences)
    ptmv = float(_rescale_passage_variance(ptmv, scale))

    return ptmv


def _recurrent_class_probabilities(p: _ct.tarray, transient_indices: _ct.tlist_int, recurrent_classes_indices: _ct.tlists_int) -> _ct.tarray:

    b = _np.zeros((len(transient_indices), len(recurrent_classes_indices)), dtype=float)

    for i, recurrent_indices in enumerate(recurrent_classes_indices):
        r = p[_np.ix_(transient_indices, recurrent_indices)]
        b[:, i] = _np.sum(r, axis=1)

    rcp = _n.solve_restricted_system(p, b, transient_indices)

    return rcp


def _rescale_passage_variance(variance: _ct.tany, scale: float) -> _ct.tany:

    with _np.errstate(over='ignore'):
        variance = (variance * scale) * scale

    return variance


def _stable_fundamental_matrix(mc: _ct.tmc) -> _ct.tarray:

    p, size, pi = mc.p, mc.size, mc.pi[0]

    reference = int(_np.argmax(pi))

    states = _np.delete(_np.arange(size, dtype=int), reference)
    count = states.size

    b = _n.solve_restricted_system(p, _np.eye(count, dtype=float), states)

    g = _np.zeros((size, size), dtype=float)
    g[_np.ix_(states, states)] = b

    centering = _np.eye(size)
    centering -= pi[_np.newaxis, :]

    fm = _np.dot(_np.dot(centering, g), centering)
    fm += pi[_np.newaxis, :]

    return fm


def _stable_spectral_gaps(mc: _ct.tmc) -> _ct.tarray:

    p = mc.p

    pi = mc.pi[0] if mc.is_reversible else None

    if (pi is not None) and _np.all(pi > 0.0):

        evalues = _n.reversible_laplacian_eigenvalues(p, pi)

        gaps = _np.minimum(evalues, 2.0 - evalues)

        unstable = evalues >= 2.0 - (_c.EPS / 1e-8)
        nonzero = _np.count_nonzero(unstable)

        if nonzero > 0:
            signless = _n.reversible_laplacian_eigenvalues(p, pi, True)
            gaps[unstable] = signless[:nonzero][::-1]

        gaps = _np.sort(_np.clip(gaps, 0.0, 1.0))
        gaps[gaps >= 1.0 - _c.FTOL] = 1.0
        gaps[:mc.period - 1] = 0.0

        return gaps

    diagonal = 1.0 - _np.diag(p)
    scale = float(_np.max(diagonal))

    use_laplacian = scale < 0.5

    if use_laplacian:

        matrix = _n.build_restricted_system(p, _np.arange(mc.size))
        scale = float(_np.max(_np.abs(matrix)))
        matrix /= scale

        evalues = _npl.eigvals(matrix)
        stationary = int(_np.argmin(_np.abs(evalues)))
        evalues = 1.0 - (evalues * scale)

    else:

        matrix = p

        evalues = _npl.eigvals(matrix)
        stationary = int(_np.argmin(_np.abs(evalues - 1.0)))

    moduli = _np.minimum(1.0, _np.abs(evalues))
    gaps = 1.0 - moduli

    threshold = _c.EPS / 1e-8

    unstable = gaps <= threshold
    unstable[stationary] = False

    if _np.any(unstable):

        evalues, evectors = _npl.eig(matrix)

        if use_laplacian:
            stationary = int(_np.argmin(_np.abs(evalues)))
            evalues = 1.0 - (evalues * scale)
        else:
            stationary = int(_np.argmin(_np.abs(evalues - 1.0)))

        moduli = _np.minimum(1.0, _np.abs(evalues))
        gaps = 1.0 - moduli

        unstable = gaps <= threshold
        unstable[stationary] = False

        pi = mc.pi[0]
        weights = pi[:, _np.newaxis] * p

        for i in _np.flatnonzero(unstable):

            evector = evectors[:, i]

            prediction = _np.dot(p, evector)
            differences = evector[_np.newaxis, :] - prediction[:, _np.newaxis]

            numerator = _np.sum(weights * (_np.abs(differences) ** 2.0))
            denominator = _np.sum(pi * (_np.abs(evector) ** 2.0))

            gaps[i] = numerator / (denominator * (1.0 + moduli[i]))

    gaps[moduli <= _c.FTOL] = 1.0
    gaps = _np.delete(gaps, stationary)
    gaps = _np.sort(_np.clip(gaps, 0.0, 1.0))
    gaps[:mc.period - 1] = 0.0

    return gaps


def _state_exit_probabilities(p: _ct.tarray) -> _ct.tarray:

    p = _np.copy(p)
    _np.fill_diagonal(p, 0.0)

    sep = _np.sum(p, axis=1)

    return sep


def _synchronization_entropies_iterator(p: _ct.tarray, e: _ct.tarray, pi: _ct.tarray) -> _ct.titer:

    sequences = [pi.copy()]

    while True:

        entropy = 0.0

        for probabilities in sequences:

            probability = _np.sum(probabilities)

            if probability > 0.0:

                posterior = probabilities / probability
                positive = posterior > 0.0

                entropy -= float(probability * _np.sum(posterior[positive] * _np.log(posterior[positive])))

        yield entropy, len(sequences)

        next_sequences = []

        for probabilities in sequences:

            predicted = _np.dot(probabilities, p)

            for symbol in range(e.shape[1]):

                updated = predicted * e[:, symbol]

                if _np.any(updated > 0.0):
                    next_sequences.append(updated)

        sequences = next_sequences


# ABSORPTION & PASSAGE

def hmm_hitting_probabilities(hmm: _ct.thmm, targets: _ct.tlist_int) -> _ct.tarray:

    p, e = hmm.p, hmm.e
    n = p.shape[0]

    r = _np.sum(e[:, targets], axis=1)

    complement = _np.ones(e.shape[1], dtype=bool)
    complement[targets] = False

    q = _np.sum(e[:, complement], axis=1, keepdims=True) * p

    initial = _np.flatnonzero(r > 0.0)
    reachable = _n.verify_reachability(q, initial)

    solve = _np.flatnonzero(reachable)

    hp = _np.zeros(n, dtype=float)

    if solve.size > 0:
        hp[solve] = _n.solve_restricted_system(q, r[solve], solve, r)

    hp = _np.clip(hp, 0.0, 1.0)

    return hp


def mc_absorption_probabilities(mc: _ct.tmc, initial_distribution: _ct.oarray = None) -> _ct.oarray:

    if (not mc.is_absorbing) or (len(mc.transient_states) == 0):
        return None

    p, states = mc.p, mc.states

    states_indices = {state: index for index, state in enumerate(states)}
    transient_indices = [states_indices[state] for state in mc.transient_states]
    recurrent_classes_indices = [[states_indices[state] for state in recurrent_class] for recurrent_class in mc.recurrent_classes]

    ap = _np.transpose(_recurrent_class_probabilities(p, transient_indices, recurrent_classes_indices))

    if initial_distribution is None:
        return ap

    ap = _np.dot(ap, initial_distribution[transient_indices])

    for i, recurrent_indices in enumerate(recurrent_classes_indices):
        ap[i] += _np.sum(initial_distribution[recurrent_indices])

    return ap


def mc_absorption_times(mc: _ct.tmc, statistic: str) -> _ct.oarray:

    if (not mc.is_absorbing) or (len(mc.transient_states) == 0):
        return None

    p = mc.p
    states_indices = {state: index for index, state in enumerate(mc.states)}
    transient_indices = _np.array([states_indices[state] for state in mc.transient_states], dtype=int)

    if statistic == 'mean':
        mean = _n.solve_restricted_system(p, _np.ones(transient_indices.size, dtype=float), transient_indices)
        return mean

    _, ht_variance, scale = _hitting_times_statistics(p, transient_indices)
    variance = _rescale_passage_variance(ht_variance[transient_indices], scale)

    return variance


def mc_committor_probabilities(mc: _ct.tmc, committor_type: str, states1: _ct.tlist_int, states2: _ct.tlist_int) -> _ct.oarray:

    def _solve_committor_probabilities(scp_p, scp_size, scp_states1, scp_states2):

        output = _np.zeros(scp_size, dtype=float)
        output[scp_states2] = 1.0

        excluded = set(scp_states1)
        predecessors = [[] for _ in range(scp_size)]

        for i in range(scp_size):

            if i in excluded:
                continue

            for j in range(scp_size):
                if j not in excluded and scp_p[i, j] > 0.0:
                    predecessors[j].append(i)

        reachable = set(scp_states2)
        stack = list(scp_states2)

        while stack:

            j = stack.pop()

            for i in predecessors[j]:
                if i not in reachable:
                    reachable.add(i)
                    stack.append(i)

        s = sorted(reachable.difference(scp_states1).difference(scp_states2))

        if len(s) > 0:
            b = _np.sum(scp_p[_np.ix_(s, scp_states2)], axis=1)
            output[s] = _n.solve_restricted_system(scp_p, b, s)

        output = _np.clip(output, 0.0, 1.0)

        return output

    p, size = mc.p, mc.size

    if committor_type == 'forward':
        cp = _solve_committor_probabilities(p, size, states1, states2)
    else:

        if not mc.is_irreducible:
            return None

        pi = mc.pi[0]
        p = mc_time_reversal('standard', p, pi)
        cp = _solve_committor_probabilities(p, size, states2, states1)

    return cp


def mc_commute_times_between(mc: _ct.tmc, statistic: str, origins: _ct.tlist_int, targets: _ct.tlist_int) -> _ct.ofloat:

    if not mc.is_irreducible:
        return None

    p, size, pi = mc.p, mc.size, mc.pi[0]

    pi_origins = pi[origins]
    mu = pi_origins / _np.sum(pi_origins)

    origin = _np.array(origins, dtype=int)
    non_origin = _np.setdiff1d(_np.arange(size, dtype=int), origin)

    target = _np.array(targets, dtype=int)
    non_target = _np.setdiff1d(_np.arange(size, dtype=int), target)

    if statistic == 'mean':

        mean = _np.zeros(size, dtype=float)

        if non_origin.size > 0:
            mean[non_origin] = _n.solve_restricted_system(p, _np.ones(non_origin.size, dtype=float), non_origin)

        if non_target.size > 0:
            r = p[_np.ix_(non_target, target)]
            mean[non_target] = _n.solve_restricted_system(p, _np.dot(r, mean[target]) + 1.0, non_target)

        mean = float(_np.dot(mu, mean[origins]))

        return mean

    ht_mean, ht_variance, scale = _hitting_times_statistics(p, non_origin)

    if non_target.size > 0:
        ht_mean, ht_variance, scale = _hitting_times_statistics(p, non_target, ht_mean, ht_variance, scale)

    variance = _passage_times_mixture_variance(mu, ht_mean[origins], ht_variance[origins], scale)

    return variance


def mc_commute_times_to(mc: _ct.tmc, statistic: str, targets: _ct.olist_int) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    if targets is None:

        fptt = mc_first_passage_times_to(mc, statistic, None)
        ct = fptt + _np.transpose(fptt)

        _np.fill_diagonal(ct, 0.0)

        return ct

    p, size = mc.p, mc.size

    target = _np.array(targets, dtype=int)
    non_target = _np.setdiff1d(_np.arange(size, dtype=int), target)

    if statistic == 'mean':

        mean = mc_first_passage_times_to(mc, 'mean', None)

        if non_target.size > 0:

            r = p[_np.ix_(non_target, target)]
            solve = _n.factor_restricted_system(p, non_target)

            mean[non_target, :] = solve(1.0 + _np.dot(r, mean[target, :]))

        mean = _np.diag(mean)

        return mean

    variance_to = _np.zeros(size, dtype=float)

    if non_target.size > 0:

        solve = _n.factor_restricted_system(p, non_target)

        for origin in non_target:

            non_origin = _np.delete(_np.arange(size, dtype=int), origin)

            ht_mean, ht_variance, scale = _hitting_times_statistics(p, non_origin)
            _, ht_variance, scale = _hitting_times_statistics(p, non_target, ht_mean, ht_variance, scale, solve)

            variance_to[origin] = _rescale_passage_variance(ht_variance[origin], scale)

    return variance_to


def mc_first_passage_probabilities(mc: _ct.tmc, steps: int, initial_state: int, first_passage_states: _ct.olist_int) -> _ct.tarray:

    p, size = mc.p, mc.size

    e = _np.ones((size, size), dtype=float) - _np.eye(size)
    g = _np.copy(p)

    z: _ct.tarray

    if first_passage_states is None:

        z = _np.zeros((steps, size), dtype=float)
        z[0, :] = p[initial_state, :]

        for i in range(1, steps):
            g = _np.dot(p, g * e)
            z[i, :] = g[initial_state, :]  # pylint: disable=invalid-sequence-index

    else:

        z = _np.zeros(steps, dtype=float)
        z[0] = _np.sum(p[initial_state, first_passage_states])

        for i in range(1, steps):
            g = _np.dot(p, g * e)
            z[i] = _np.sum(g[initial_state, first_passage_states])  # pylint: disable=invalid-sequence-index

    return z


def mc_first_passage_reward(mc: _ct.tmc, steps: int, initial_state: int, first_passage_states: _ct.tlist_int, rewards: _ct.tarray) -> float:

    p, size = mc.p, mc.size

    other_states = sorted(set(range(size)) - set(first_passage_states))

    m = p[_np.ix_(other_states, other_states)]
    mt = _np.copy(m)
    mr = rewards[other_states]

    k = 1
    offset = 0

    for j in range(size):

        if j not in first_passage_states:

            if j == initial_state:
                offset = k
                break

            k += 1

    i = _np.zeros(len(other_states))
    i[offset - 1] = 1.0

    reward = 0.0

    for _ in range(steps):
        reward += _np.dot(i, _np.dot(mt, mr))
        mt = _np.dot(mt, m)

    reward = float(reward)

    return reward


def mc_first_passage_times_between(mc: _ct.tmc, statistic: str, origins: _ct.tlist_int, targets: _ct.tlist_int) -> _ct.ofloat:

    if not mc.is_irreducible:
        return None

    p, size, pi = mc.p, mc.size, mc.pi[0]

    pi_origins = pi[origins]
    mu = pi_origins / _np.sum(pi_origins)

    if statistic == 'mean':

        fptt_mean = mc_first_passage_times_to(mc, 'mean', targets)
        mean = float(_np.dot(mu, fptt_mean[origins]))

        return mean

    target = _np.array(targets, dtype=int)
    non_target = _np.setdiff1d(_np.arange(size, dtype=int), target)

    if non_target.size == 0:  # pragma: no cover
        return 0.0

    ht_mean, ht_variance, scale = _hitting_times_statistics(p, non_target)
    variance = _passage_times_mixture_variance(mu, ht_mean[origins], ht_variance[origins], scale)

    return variance


def mc_first_passage_times_to(mc: _ct.tmc, statistic: str, targets: _ct.olist_int) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    if targets is not None:
        return mc_hitting_times(mc, statistic, targets, False)

    size, pi = mc.size, mc.pi[0]

    if statistic == 'mean':

        fm = mc.fundamental_matrix

        diagonal = _np.diag(fm)[_np.newaxis, :]
        differences = diagonal - fm

        mean = differences / pi[_np.newaxis, :]

        threshold = (_c.EPS / 1e-8) * (_np.abs(diagonal) + _np.abs(fm))
        unstable = _np.abs(differences) <= threshold
        _np.fill_diagonal(unstable, False)

        targets_unstable = _np.flatnonzero(_np.any(unstable, axis=0))

        for target in targets_unstable:

            states = _np.delete(_np.arange(size, dtype=int), target)
            b = _np.ones(states.size, dtype=float)

            mean[states, target] = _n.solve_restricted_system(mc.p, b, states)

        _np.fill_diagonal(mean, 0.0)

        return mean

    variance = _np.zeros((size, size), dtype=float)

    for i in range(size):
        variance[:, i] = mc_hitting_times(mc, 'variance', [i], False)

    return variance


def mc_hitting_probabilities(mc: _ct.tmc, targets: _ct.tlist_int, steps: _ct.oint, by_target: bool) -> _ct.tarray:

    size, p = mc.size, mc.p

    target = _np.array(targets, dtype=int)
    non_target = _np.setdiff1d(_np.arange(size, dtype=int), target)

    if (steps is not None) and (steps > 0) and (non_target.size > 0):

        p[target, :] = 0.0
        p[target, target] = 1.0

        transition = _n.stochastic_matrix_power(p, steps)

        hp = transition[:, target]

        if not by_target:
            hp = _np.sum(hp, axis=1)

        hp = _np.clip(hp, 0.0, 1.0)

        return hp

    if by_target:
        hp = _np.zeros((size, target.size), dtype=float)
        hp[target, _np.arange(target.size)] = 1.0
    else:
        hp = _np.zeros(size, dtype=float)
        hp[target] = 1.0

    if (steps == 0) or (non_target.size == 0):
        return hp

    reachable = _n.verify_reachability(p, target)
    solve = non_target[reachable[non_target]]

    if solve.size > 0:

        b = p[_np.ix_(solve, target)]

        if not by_target:
            b = _np.sum(b, axis=1)

        hp[solve] = _n.solve_restricted_system(p, b, solve)

    hp = _np.clip(hp, 0.0, 1.0)

    return hp


def mc_hitting_times(mc: _ct.tmc, statistic: str, targets: _ct.tlist_int, conditional: bool) -> _ct.tarray:

    p, size = mc.p, mc.size

    target = _np.array(targets, dtype=int)
    non_target = _np.setdiff1d(_np.arange(size, dtype=int), target)

    p_modified = p.copy()
    p_modified[target, :] = 0.0
    p_modified[target, target] = 1.0

    reachable = _np.eye(size, dtype=bool) | (p_modified > 0.0)

    for k in range(size):
        reachable |= reachable[:, [k]] & reachable[[k], :]

    can_hit = _np.any(reachable[:, target], axis=1)
    bad = non_target[~can_hit[non_target]]
    can_fail = _np.any(reachable[:, bad], axis=1)
    finite = non_target[~can_fail[non_target]]

    if conditional:

        possible = non_target[can_hit[non_target]]
        partial = possible[can_fail[possible]]

        if partial.size > 0:

            hp = mc_hitting_probabilities(mc, targets, None, False)
            hp[finite] = 1.0

            unresolved = partial[~_np.isfinite(hp[partial]) | (hp[partial] <= 0.0)]
            hp[unresolved] = 0.0

            finite = possible[~_np.any(reachable[_np.ix_(possible, unresolved)], axis=1)]
            partial = finite[can_fail[finite]]

            rows = p[partial, :]
            weights = _np.minimum(rows, hp) / hp[partial, _np.newaxis]
            p_modified[partial, :] = weights * _np.maximum(rows, hp)
            p_modified[partial, partial] = p[partial, partial]

            p = p_modified

    non_finite = _np.setdiff1d(non_target, finite)

    if statistic == 'mean':

        mean = _np.zeros(size, dtype=float)
        mean[non_finite] = _np.nan if conditional else _np.inf

        if finite.size > 0:
            mean[finite] = _n.solve_restricted_system(p, _np.ones(finite.size, dtype=float), finite)

        return mean

    variance = _np.zeros(size, dtype=float)
    variance[non_finite] = _np.nan

    if finite.size > 0:
        _, ht_variance, scale = _hitting_times_statistics(p, finite)
        variance[finite] = _rescale_passage_variance(ht_variance[finite], scale)

    return variance


def mc_is_absorbing(graph: _ct.tgraph, states: _ct.tlist_str, absorbing_states_indices: _ct.tlist_int) -> bool:

    if len(absorbing_states_indices) == 0:
        return False

    absorbing_states = [states[index] for index in absorbing_states_indices]
    graph = graph.reverse(copy=False)

    reachable = _nx.multi_source_dijkstra_path_length(graph, absorbing_states, weight='weight')
    result = len(reachable) == len(states)

    return result


def mc_last_visit_probabilities(mc: _ct.tmc, steps: int, targets: _ct.tlist_int, initial_status: _ct.tarray) -> _ct.tarray:

    size = mc.size

    probabilities = _np.zeros(steps + 1, dtype=float)

    if (steps == 0) or (len(targets) == size):
        probabilities[steps] = 1.0
        return probabilities

    p = mc.p

    occupancy = _np.empty((steps, len(targets)), dtype=float)
    distribution = initial_status

    for step in range(steps):
        distribution = _np.dot(distribution, p)
        occupancy[step, :] = distribution[targets]

    avoidance = _np.ones(size, dtype=float)

    for step in range(steps, 0, -1):

        probabilities[step] = _np.dot(occupancy[step - 1, :], avoidance[targets])

        avoidance[targets] = 0.0
        avoidance = _np.dot(p, avoidance)

    probabilities[0] = _np.dot(initial_status, avoidance)

    return probabilities


def mc_occupation_matrix(mc: _ct.tmc, transient_states_indices: _ct.tlist_int) -> _ct.oarray:

    if (not mc.is_absorbing) or (len(mc.transient_states) == 0):
        return None

    indices = transient_states_indices
    i = _np.eye(len(indices))

    om = _n.solve_restricted_system(mc.p, i, indices)

    return om


# CONDUCTANCE

def mc_conductance(mc: _ct.tmc, states: _ct.tlist_int) -> _ct.ofloat:

    if not mc.is_irreducible:
        return None

    complement = _np.ones(mc.size, dtype=bool)
    complement[states] = False

    p, pi = mc.p, mc.pi[0]

    weights = pi[states]
    weights /= _np.sum(weights)

    exits = _np.sum(p[_np.ix_(states, complement)], axis=1)
    value = float(_np.dot(weights, exits))

    return value


def mc_global_conductance(mc: _ct.tmc) -> _ct.ofloat:

    if not mc.is_irreducible:
        return None

    size, p, pi = mc.size, mc.p, mc.pi[0]

    gc = float('inf')

    if size <= 12:

        selected = _np.zeros(size, dtype=bool)
        previous = 0

        for i in range(1, 1 << size):

            current = i ^ (i >> 1)
            changed = current ^ previous
            index = changed.bit_length() - 1

            selected[index] = bool(current & changed)
            previous = current

            if current == ((1 << size) - 1):
                continue

            weights = pi[selected]
            mass = _np.sum(weights)

            if mass > (0.5 + _c.FTOL):
                continue

            exits = _np.sum(p[_np.ix_(selected, ~selected)], axis=1)
            conductance = _np.dot(weights / mass, exits)

            gc = min(gc, float(conductance))

    else:

        exits = _state_exit_probabilities(p)
        pi_root = _np.sqrt(pi)

        normalized = p * (pi_root[:, _np.newaxis] / pi_root[_np.newaxis, :])

        laplacian = -0.5 * (normalized + _np.transpose(normalized))
        _np.fill_diagonal(laplacian, exits)

        _, evectors = _npl.eigh(laplacian)

        fiedler = evectors[:, 1] / pi_root
        order = _np.argsort(fiedler, kind='stable')

        for i in range(size):

            if pi[i] > (0.5 + _c.FTOL):
                continue

            gc = min(gc, float(exits[i]))

        for ordering in (order, order[::-1]):

            p_ordered = p[_np.ix_(ordering, ordering)]
            pi_ordered = pi[ordering]

            suffix_exits = _np.cumsum(p_ordered[:, ::-1], axis=1)[:, ::-1]
            masses = _np.cumsum(pi_ordered)

            for i in range(1, size):

                mass = masses[i - 1]

                if mass > (0.5 + _c.FTOL):
                    continue

                weights = pi_ordered[:i] / mass
                conductance = _np.dot(weights, suffix_exits[:i, i])

                gc = min(gc, float(conductance))

    return gc


# CONTRACTION

def mc_dobrushin_coefficient(mc: _ct.tmc) -> float:

    p = mc.p
    dc = 0.0

    for i in range(mc.size - 1):
        distances = 0.5 * _np.sum(_np.abs(p[i + 1:, :] - p[i, :]), axis=1)
        dc = max(dc, float(_np.max(distances)))

    return dc


def mc_doeblin_coefficient(mc: _ct.tmc) -> float:

    dc = float(_np.sum(_np.min(mc.p, axis=0)))

    return dc


# DIAGNOSTICS

def hmm_residuals(hmm: _ct.thmm, symbols: _ct.tlist_int, initial_distribution: _ct.tarray, rng: _ct.trand) -> _ct.tarray:

    with _np.errstate(divide='ignore'):
        p_log = _np.log(hmm.p)
        e_log = _np.log(hmm.e)
        initial_distribution_log = _np.log(initial_distribution)

    size = len(symbols)
    probabilities_log = _np.zeros((size, hmm.k), dtype=float)

    for i, symbol in enumerate(symbols):

        probabilities_log[i, :] = _n.logsumexp(initial_distribution_log[:, _np.newaxis] + e_log, axis=0)
        probability_log = probabilities_log[i, symbol]

        if _np.isneginf(probability_log):
            raise ValueError(f'The observed symbol at index {i:d} has zero predictive probability.')

        initial_distribution_log += e_log[:, symbol] - probability_log
        initial_distribution_log = _n.logsumexp(initial_distribution_log[:, _np.newaxis] + p_log, axis=0)

    residuals = _n.randomized_quantile_residuals(probabilities_log, symbols, rng)

    return residuals


def mc_residuals(mc: _ct.tmc, states: _ct.tlist_int, rng: _ct.trand) -> _ct.tarray:

    with _np.errstate(divide='ignore'):
        probabilities_log = _np.log(mc.p[states[:-1], :])

    residuals = _n.randomized_quantile_residuals(probabilities_log, states[1:], rng)

    return residuals


# DISTRIBUTIONS & PROBABILITIES

def hmm_conditional_probabilities(hmm: _ct.thmm, symbol: int) -> _ct.tlist_array:

    p, e = hmm.p, hmm.e

    results = []

    for pi in hmm.pi:

        marginal = _np.dot(pi, e[:, symbol])

        if marginal > 0.0:
            joint = _np.dot(pi * e[:, symbol], _np.dot(p, e))
            probabilities = joint / marginal
        else:
            probabilities = _np.zeros(e.shape[1], dtype=float)

        results.append(probabilities)

    return results


def hmm_information_criterion(hmm: _ct.thmm, criterion: str, symbols: _ct.tlist_int, initial_distribution: _ct.tarray) -> float:

    log_probability = _i.hmm_log_likelihood(hmm.p, hmm.e, initial_distribution, symbols)

    if log_probability is None:  # pragma: no cover
        return float('inf')

    parameters = hmm.parameters
    observations = len(symbols)

    ic = _n.information_criterion(criterion, log_probability, parameters, observations)

    return ic


def mc_information_criterion(mc: _ct.tmc, criterion: str, states: _ct.tlist_int) -> float:

    p, parameters = mc.p, mc.parameters
    probabilities = p[states[:-1], states[1:]]

    if _np.any(probabilities == 0.0):
        return float('inf')

    log_probability = float(_np.sum(_np.log(probabilities)))
    observations = len(states) - 1

    ic = _n.information_criterion(criterion, log_probability, parameters, observations)

    return ic


# INFORMATION THEORY

def hmm_block_entropy(hmm: _ct.thmm, length: int) -> _ct.tarray:

    p, e, pi = hmm.p, hmm.e, hmm.pi
    k = e.shape[1]

    hb = _np.zeros(len(pi), dtype=float)

    for index, pi_current in enumerate(pi):

        entropy = 0.0

        for sequence in _it.product(range(k), repeat=length):

            probabilities = pi_current.copy()

            for t, symbol in enumerate(sequence):

                if t > 0:
                    probabilities = _np.dot(probabilities, p)

                probabilities *= e[:, symbol]

            probability = float(_np.sum(probabilities))

            if probability > 0.0:
                entropy -= probability * _np.log(probability)

        hb[index] = float(entropy)

    return hb


def hmm_entropy(hmm: _ct.thmm, target: str, conditional: bool) -> _ct.tarray:

    e, pi = hmm.e, hmm.pi

    h = _np.zeros(len(pi), dtype=float)

    for index, pi_current in enumerate(pi):

        if target == 'states':

            if conditional:
                q = _np.dot(pi_current, e)
                joint = pi_current[:, _np.newaxis] * e
                value = _n.entropy(joint) - _n.entropy(q)
            else:
                value = _n.entropy(pi_current)

        else:

            if conditional:
                value = float(_np.dot(pi_current, [_n.entropy(row) for row in e]))
            else:
                q = _np.dot(pi_current, e)
                value = _n.entropy(q)

        h[index] = value

    return h


def hmm_entropy_rate(hmm: _ct.thmm, steps: int, samples: int, rng: _ct.trand) -> _ct.obndvals:

    n, k = hmm.size
    p, e = hmm.p, hmm.e

    pc = _np.cumsum(p, axis=1)
    pc[:, -1] = 1.0

    ec = _np.cumsum(e, axis=1)
    ec[:, -1] = 1.0

    emission_entropies = _np.zeros(n, dtype=float)

    for i in range(n):
        probabilities = e[i, e[i] > 0.0]
        emission_entropies[i] = -float(_np.sum(probabilities * _np.log(probabilities)))

    h = []

    for pi in hmm.pi:

        q = _np.dot(pi, e)
        joint = _np.dot(_np.transpose(e), _np.dot(pi[:, _np.newaxis] * p, e))

        lower_bound = float(_np.dot(pi, emission_entropies))
        upper_bound = 0.0

        for i in range(k):

            if q[i] <= 0.0:
                continue

            positive = joint[i] > 0.0
            probabilities = _np.clip(joint[i, positive] / q[i], 0.0, 1.0)

            upper_bound -= float(_np.sum(joint[i, positive] * _np.log(probabilities)))

        lower_bound = max(0.0, lower_bound)
        upper_bound = max(0.0, upper_bound)

        if (not _np.isfinite(lower_bound)) or (not _np.isfinite(upper_bound)):  # pragma: no cover
            return None

        if upper_bound < lower_bound:  # pragma: no cover
            lower_bound, upper_bound = upper_bound, lower_bound

        losses = []

        pic = _np.cumsum(pi)
        pic[-1] = 1.0

        for _ in range(samples):

            state = int(_np.searchsorted(pic, rng.random_sample(), side='left'))

            filtered = _np.array(pi, dtype=float, copy=True)
            loss = 0.0

            for t in range(steps):

                if t > 0:
                    state = int(_np.searchsorted(pc[state], rng.random_sample(), side='left'))
                    filtered = _np.dot(filtered, p)

                symbol = int(_np.searchsorted(ec[state], rng.random_sample(), side='left'))
                emissions = e[:, symbol]
                probability = _np.dot(filtered, emissions)

                if (probability <= 0.0) or (not _np.isfinite(probability)):  # pragma: no cover
                    return None

                loss -= _np.log(probability)
                filtered = (filtered * emissions) / probability

            losses.append(loss / steps)

        value = float(_np.mean(losses))

        if not _np.isfinite(value):  # pragma: no cover
            return None

        value = max(lower_bound, min(upper_bound, value))

        h.append((value, (lower_bound, upper_bound)))

    return h


def hmm_entropy_rate_normalized(hmm: _ct.thmm, steps: int, samples: int, rng: _ct.trand) -> _ct.obndvals:

    h = hmm_entropy_rate(hmm, steps, samples, rng)

    if h is None:  # pragma: no cover
        return None

    _, k = hmm.size
    divisor = float(_np.log(k))

    hn = []

    for value, (lower, upper) in h:
        value = min(1.0, max(0.0, value / divisor))
        lower = min(1.0, max(0.0, lower / divisor))
        upper = min(1.0, max(0.0, upper / divisor))

        hn.append((value, (lower, upper)))

    return hn


def hmm_excess_entropy(hmm: _ct.thmm, length: int) -> _ct.tarray:

    h1 = hmm.block_entropy(length)
    h2 = hmm.block_entropy(2 * length)

    he = (2.0 * h1) - h2
    he[(-_c.FTOL < he) & (he < 0.0)] = 0.0

    return he


def hmm_mutual_information(hmm: _ct.thmm, process1: str, process2: str, steps: int) -> _ct.tarray:

    p, e, pi = hmm.p, hmm.e, hmm.pi
    transition = _n.stochastic_matrix_power(p, steps)

    mi = _np.zeros(len(pi), dtype=float)

    for index, pi_current in enumerate(pi):

        if (steps == 0) and (process1 == 'symbols') and (process2 == 'symbols'):
            joint = _np.diag(_np.dot(pi_current, e))
            mi[index] = _n.mutual_information(joint)
        else:

            joint = pi_current[:, _np.newaxis] * transition

            if process1 == 'symbols':
                joint = _np.dot(_np.transpose(e), joint)

            if process2 == 'symbols':
                joint = _np.dot(joint, e)

            mi[index] = _n.mutual_information(joint)

    return mi


def hmm_synchronization_entropy(hmm: _ct.thmm, length: int) -> _ct.tarray:

    p, e, pi = hmm.p, hmm.e, hmm.pi

    hs = _np.zeros(len(pi), dtype=float)

    for index, pi_current in enumerate(pi):

        iterator = _synchronization_entropies_iterator(p, e, pi_current)

        for _ in range(length):
            next(iterator)

        hs[index] = next(iterator)[0]

    return hs


def hmm_synchronization_information(hmm: _ct.thmm, extended: bool) -> _ct.tarray:

    p, e, pi = hmm.p, hmm.e, hmm.pi
    si = _np.zeros(len(hmm.pi), dtype=float)

    if extended:
        maximum_length = 100
        maximum_sequences = 1000000
    else:
        maximum_length = 50
        maximum_sequences = 100000

    for index, pi_current in enumerate(pi):

        states = _np.flatnonzero(pi_current > 0.0)

        pr = p[_np.ix_(states, states)]
        er = e[states, :]

        initial = pi_current[states]
        size, symbols = er.shape

        if size == 1:
            continue

        destinations = _np.full((size, symbols), -1, dtype=int)
        weights = _np.zeros((size, symbols), dtype=float)
        ambiguous = False

        for i in range(size):

            for symbol in range(symbols):

                probabilities = pr[i, :] * er[:, symbol]
                targets = _np.flatnonzero(probabilities > 0.0)

                if targets.size > 1:
                    ambiguous = True
                    break

                if targets.size == 1:
                    destinations[i, symbol] = targets[0]
                    weights[i, symbol] = probabilities[targets[0]]

            if ambiguous:
                break

        if ambiguous:
            si[index] = _np.inf
            continue

        pairs = [(i, j) for i in range(size) for j in range(size) if i != j]
        indices = {pair: i for i, pair in enumerate(pairs)}
        count = len(pairs)

        q = _np.zeros((count, count), dtype=float)
        distribution = _np.zeros(count, dtype=float)

        for position, (i, j) in enumerate(pairs):

            distribution[position] = initial[i]

            for symbol in range(symbols):

                target_i = destinations[i, symbol]
                target_j = destinations[j, symbol]

                if (target_i < 0) or (target_j < 0) or (target_i == target_j):
                    continue

                target = indices[(target_i, target_j)]
                q[position, target] += weights[i, symbol]

        radius = _np.max(_np.abs(_npl.eigvals(q)))

        if (1.0 - radius) <= 1e-10:
            si[index] = _np.nan
            continue

        tail = _npl.solve(_np.eye(count) - q, _np.ones(count, dtype=float))
        iterator = _synchronization_entropies_iterator(pr, er, initial)

        information = 0.0

        for _ in range(maximum_length + 1):

            uncertainty, sequences_count = next(iterator)
            information += uncertainty

            distribution = _np.dot(distribution, q)
            remaining = float(_np.log(size) * _np.dot(distribution, tail))

            if remaining <= 1e-10:
                si[index] = information
                break

            if (sequences_count * symbols) > maximum_sequences:  # pragma: no cover
                si[index] = _np.nan
                break

        else:  # pragma: no cover

            si[index] = _np.nan

    return si


def mc_cumulants(mc: _ct.tmc, order: int, observable: _ct.tobsv, observable_param: _ct.tany) -> _ct.tarray:

    p, size, pi = mc.p, mc.size, mc.pi[0]

    g = _build_observable_matrix(p, observable, observable_param)
    offset = _np.dot(pi, _np.sum(p * g, axis=1))
    g = g - offset

    matrices = [p]

    for _ in range(order):
        matrices.append(matrices[-1] * g)

    reference = int(_np.argmax(pi))
    states = _np.delete(_np.arange(size, dtype=int), reference)
    solve = _n.factor_restricted_system(p, states) if order > 1 else None

    evalues = [1.0]
    evectors = [_np.ones(size, dtype=float)]

    cumulants = _np.zeros(order, dtype=float)

    for n in range(1, order + 1):

        rhs = _np.zeros(size, dtype=float)

        for k in range(1, n + 1):
            rhs += _mt.comb(n, k) * _np.dot(matrices[k], evectors[n - k])

        evalue = float(_np.dot(pi, rhs))
        evalues.append(evalue)

        if n < order:

            for k in range(1, n + 1):
                rhs -= _mt.comb(n, k) * evalues[k] * evectors[n - k]

            rhs -= _np.dot(pi, rhs)

            eigenvector = _np.zeros(size, dtype=float)
            eigenvector[states] = solve(rhs[states])
            eigenvector -= _np.dot(pi, eigenvector)

            evectors.append(eigenvector)

        cumulant = evalue

        for k in range(1, n):
            cumulant -= _mt.comb(n - 1, k - 1) * cumulants[k - 1] * evalues[n - k]

        cumulants[n - 1] = cumulant

    cumulants[0] += offset

    return cumulants


def mc_entropy_rate(mc: _ct.tmc) -> _ct.ofloat:

    if len(mc.pi) > 1:
        return None

    p = mc.p

    contributions = _np.zeros((mc.size, mc.size), dtype=float)
    _np.log(p, out=contributions, where=p > 0.0)
    contributions *= p

    h = -float(_np.dot(mc.pi[0], _np.sum(contributions, axis=1)))

    if -_c.FTOL < h < 0.0:  # pragma: no cover
        h = 0.0

    if not _np.isfinite(h) or (h < 0.0):  # pragma: no cover
        h = None

    return h


def mc_entropy_rate_normalized(mc: _ct.tmc) -> _ct.ofloat:

    h = mc.entropy_rate

    if h is None:
        return None

    ht = mc.topological_entropy

    if (h == 0.0) or (ht == 0.0):
        hn = 0.0
    else:
        hn = h / ht
        hn = min(1.0, max(0.0, hn))

    return hn


def mc_entropy_production_rate(mc: _ct.tmc) -> _ct.tlist_float:

    indices = _np.triu_indices(mc.size, k=1)

    epr = []

    for sf in mc.stationary_flux:

        forward = sf[indices]
        backward = _np.transpose(sf)[indices]

        if _np.any((forward == 0.0) != (backward == 0.0)):
            rate = float('inf')
        else:

            mask = (forward > 0.0) & (backward > 0.0)

            current = forward[mask] - backward[mask]
            affinity = _np.log(forward[mask]) - _np.log(backward[mask])

            rate = float(_np.sum(current * affinity))

        epr.append(rate)

    return epr


def mc_fisher_information(mc: _ct.tmc) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    p = mc.p

    if _np.any(p <= 0.0):
        return None

    n, pi = mc.n, mc.pi[0]
    m = n - 1

    fi = _np.zeros((n * m, n * m), dtype=float)

    for i in range(n):

        start = i * m
        end = start + m

        block = _np.diag(1.0 / p[i, :m]) + 1.0 / p[i, m]
        fi[start:end, start:end] = pi[i] * block

    return fi


def mc_large_deviation_rate(mc: _ct.tmc, target_average: float, observable: _ct.tobsv, observable_param: _ct.tany) -> float:  # pylint: disable=too-many-return-statements

    def _evaluate_tilt(et_tilt, et_bound, et_increments):

        et_matrix = _np.zeros_like(p)
        et_matrix[origins, targets] = probabilities * _np.exp(et_tilt * et_increments)

        et_eigenvalues, et_left, et_right = _spl.eig(et_matrix, left=True, right=True)

        et_index = int(_np.argmax(et_eigenvalues.real))
        et_radius = float(et_eigenvalues[et_index].real)

        if (not _np.isfinite(et_radius)) or (et_radius <= 0.0):  # pragma: no cover
            raise ValueError('The large-deviation optimization produced an invalid spectral radius.')

        et_left = et_left[:, et_index].real
        et_right = et_right[:, et_index].real

        et_weights = et_left[origins] * et_matrix[origins, targets] * et_right[targets]

        et_derivative = float(_np.dot(et_weights, values) / (et_radius * _np.dot(et_left, et_right)))
        et_scgf = float(et_tilt * et_bound + _np.log(et_radius))

        if (not _np.isfinite(et_derivative)) or (not _np.isfinite(et_scgf)):  # pragma: no cover
            raise ValueError('The large-deviation optimization produced invalid numerical values.')

        return et_scgf, et_derivative

    def _prepare_tilt(pt_p, pt_origins, pt_targets, pt_values, pt_bound):

        pt_size = pt_p.shape[0]
        pt_potentials = _np.zeros(pt_size, dtype=float)

        for _ in range(pt_size - 1):
            for i, j, v in zip(pt_origins, pt_targets, pt_values):
                pt_potentials[j] = min(pt_potentials[j], pt_potentials[i] + pt_bound - v)

        pt_increments = pt_values + pt_potentials[pt_targets] - pt_potentials[pt_origins] - pt_bound
        pt_probabilities = pt_p[pt_origins, pt_targets]

        pt_critical = _np.zeros_like(pt_p)
        pt_critical[pt_origins, pt_targets] = _np.where(_np.abs(pt_increments) <= 1e-9, pt_probabilities, 0.0)

        pt_radius = float(_np.max(_np.abs(_npl.eigvals(pt_critical))))

        return pt_increments, pt_radius

    p, size = mc.p, mc.size
    g = _build_observable_matrix(p, observable, observable_param)

    origins, targets = _np.nonzero(p > 0.0)
    values = g[origins, targets]
    count = values.size
    probabilities = p[origins, targets]

    scale = float(_np.max(_np.abs(values)))

    if scale == 0.0:
        return 0.0 if target_average == 0.0 else float('inf')

    values = values / scale
    target_average = target_average / scale

    offset = float(_np.min(values))

    values -= offset
    target_average -= offset

    scale = float(_np.max(values))

    if scale == 0.0:
        return 0.0 if target_average == 0.0 else float('inf')

    values /= scale
    target_average /= scale

    constraints = _np.zeros((size + 1, count), dtype=float)
    constraints[origins, _np.arange(count)] += 1.0
    constraints[targets, _np.arange(count)] -= 1.0
    constraints[-1, :] = 1.0

    rhs = _np.zeros(size + 1, dtype=float)
    rhs[-1] = 1.0

    minimum = _spo.linprog(values, A_eq=constraints, b_eq=rhs, bounds=(0.0, None), method='highs')

    if not minimum.success:  # pragma: no cover
        raise ValueError('The attainable range of the observable could not be computed.')

    maximum = _spo.linprog(-values, A_eq=constraints, b_eq=rhs, bounds=(0.0, None), method='highs')

    if not maximum.success:  # pragma: no cover
        raise ValueError('The attainable range of the observable could not be computed.')

    lower = float(minimum.fun)
    upper = float(-maximum.fun)
    tolerance = 1e-10 * max(1.0, abs(lower), abs(upper))

    if (target_average < (lower - tolerance)) or (target_average > (upper + tolerance)):
        return float('inf')

    increments_upper, radius_upper = _prepare_tilt(p, origins, targets, values, upper)
    increments_lower, radius_lower = _prepare_tilt(p, origins, targets, -values, -lower)

    if abs(target_average - lower) <= tolerance:
        return max(0.0, float(-_np.log(radius_lower)))

    if abs(target_average - upper) <= tolerance:
        return max(0.0, float(-_np.log(radius_upper)))

    _, typical = _evaluate_tilt(0.0, upper, increments_upper)

    if abs(target_average - typical) <= tolerance:  # pragma: no cover
        return 0.0

    if target_average > typical:

        bound = 1.0

        while _evaluate_tilt(bound, upper, increments_upper)[1] < target_average:

            bound *= 2.0

            if bound > 1e8:  # pragma: no cover
                raise ValueError('The large-deviation optimization did not converge.')

        tilt = _spo.brentq(lambda k: _evaluate_tilt(k, upper, increments_upper)[1] - target_average, 0.0, bound)
        scgf, _ = _evaluate_tilt(tilt, upper, increments_upper)

    else:

        bound = 1.0

        while _evaluate_tilt(bound, -lower, increments_lower)[1] > target_average:

            bound *= 2.0

            if bound > 1e8:  # pragma: no cover
                raise ValueError('The large-deviation optimization did not converge.')

        tilt = -1.0 * _spo.brentq(lambda k: _evaluate_tilt(k, -lower, increments_lower)[1] - target_average, 0.0, bound)
        scgf, _ = _evaluate_tilt(-tilt, -lower, increments_lower)

    ldr = max(0.0, float(tilt * target_average - scgf))

    return ldr


def mc_predictability_gain(mc: _ct.tmc) -> _ct.ofloat:

    h = mc.entropy_rate

    if h is None:
        return None

    pi = mc.pi[0]
    positive = pi > 0.0
    entropy = -float(_np.sum(pi[positive] * _np.log(pi[positive])))

    gain = entropy - h

    if -_c.FTOL < gain < 0.0:  # pragma: no cover
        gain = 0.0

    if (not _np.isfinite(gain)) or (gain < 0.0):  # pragma: no cover
        return None

    return gain


def mc_topological_entropy(mc: _ct.tmc) -> float:

    evalues = _n.calculate_eigenvalues(mc.adjacency_matrix)
    ht = float(_np.log(_np.max(_np.abs(evalues))))

    if ht < _c.FTOL:  # pragma: no cover
        ht = 0.0

    return ht


# MIXING & TEMPORAL ANALYSIS

def mc_mixing_rate(mc: _ct.tmc) -> _ct.ofloat:

    asg = mc.absolute_spectral_gap

    if asg is None:
        mr = None
    elif asg >= 1.0:
        mr = 0.0
    elif asg <= 0.0:
        mr = float('inf')
    else:
        mr = float(-1.0 / _np.log1p(-asg))

    return mr


def mc_mixing_time(mc: _ct.tmc, cutoff: float, maximum_iterations: int) -> _ct.oint:

    if not mc.is_ergodic:
        return None

    p, pi = mc.p, mc.pi[0]
    pt = _np.copy(p)

    for t in range(1, maximum_iterations + 1):

        distances = 0.5 * _np.sum(_np.abs(pt - pi), axis=1)

        if _np.max(distances) <= cutoff:
            return t

        pt = _n.normalize_matrix(pt.dot(p))

    return None  # pragma: no cover


def mc_mixing_time_from(mc: _ct.tmc, initial_distribution: _ct.tarray, jump: int, cutoff: float, maximum_iterations: int) -> _ct.oint:

    if not mc.is_ergodic:
        return None

    p, pi = mc.p, mc.pi[0]

    p = _n.stochastic_matrix_power(p, jump)

    d = initial_distribution.dot(p)
    d /= _np.sum(d)

    tvd, mtf = 1.0, 0
    iterations = 0

    while (iterations < maximum_iterations) and (tvd > cutoff):

        iterations += 1

        tvd = 0.5 * _np.sum(_np.abs(d - pi))

        d = d.dot(p)
        d /= _np.sum(d)

        mtf += jump

    if tvd > cutoff:  # pragma: no cover
        return None

    return mtf


def mc_mobility_index(mc: _ct.tmc, method: str, initial_distribution: _ct.oarray) -> float:

    p, size = mc.p, mc.size

    if method == 'sd':

        _, log_determinant = _npl.slogdet(p)

        if _np.abs(log_determinant) < _c.ETOL:

            indices = _np.arange(size, dtype=int)
            permutation = _np.argmax(p, axis=1)

            if (_np.unique(permutation).size == size) and _np.all(p[indices, permutation] > 0.75):

                matrix = _n.build_restricted_system(p[:, permutation], indices)
                scale = float(_np.max(_np.abs(matrix)))

                if scale == 0.0:
                    return 0.0

                evalues = _npl.eigvals(matrix / scale) * scale  # pragma: no cover
                log_determinant = 0.5 * _np.sum(_np.log1p((-2.0 * evalues.real) + _np.abs(evalues)**2.0))  # pragma: no cover

        mi = float(_np.clip(-_np.expm1(log_determinant), 0.0, 1.0))

        return mi

    if method == 'bd':
        indices = _np.arange(size, dtype=int)
        distances = _np.abs(indices[:, _np.newaxis] - indices)
        mi = _np.dot(initial_distribution, _np.sum(p * distances, axis=1))
    elif method == 'bp':
        mi = size * _np.dot(initial_distribution, _state_exit_probabilities(p))
    else:
        mi = _np.sum(_state_exit_probabilities(p))

    mi = float(mi / (size - 1))

    return mi


def mc_relaxation_rate(mc: _ct.tmc) -> _ct.ofloat:

    asg = mc.absolute_spectral_gap

    if asg is None:
        rr = None
    elif asg <= 0.0:
        rr = float('inf')
    else:
        rr = 1.0 / asg

    return rr


def mc_time_correlations(mc: _ct.tmc, states1: _ct.tseq, states2: _ct.oseq, time_points: _ct.tlist_int) -> _ct.otimes_out:

    p, size, pi = mc.p, mc.size, mc.pi

    if len(pi) > 1:
        return None

    pi = pi[0]

    observations1 = _np.zeros(size, dtype=float)

    for state in states1:
        observations1[state] += 1.0

    if states2 is None:
        observations2 = _np.copy(observations1)
    else:

        observations2 = _np.zeros(size, dtype=int)

        for state in states2:
            observations2[state] += 1.0

    k = len(time_points)

    tcs = _np.zeros(k, dtype=float)

    if time_points[-1] > size:

        for i in range(k):

            p_times = _n.stochastic_matrix_power(p, time_points[i])

            m1 = _np.multiply(observations1, pi)
            m2 = _np.dot(p_times, observations2)

            tcs[i] = _np.dot(m1, m2)

    else:

        start_values = (None, None)

        m = _np.multiply(observations1, pi)

        for i in range(k):

            time_point = time_points[i]

            if start_values[0] is not None:

                pk_i = start_values[1]
                time_prev = start_values[0]
                t_diff = time_point - time_prev

                for _ in range(t_diff):
                    pk_i = _np.dot(p, pk_i)

            else:

                if time_point >= 2:

                    pk_i = _np.dot(p, _np.dot(p, observations2))

                    for _ in range(time_point - 2):
                        pk_i = _np.dot(p, pk_i)

                elif time_point == 1:
                    pk_i = _np.dot(p, observations2)
                else:
                    pk_i = observations2

            start_values = (time_point, pk_i)

            tcs[i] = _np.dot(m, pk_i)

    evalues = mc.eigenvalues
    left, right = _np.multiply(observations1, pi), observations2
    amplitudes = _n.spectral_amplitudes(p, evalues, left, right)

    return tcs, amplitudes


def mc_time_relaxations(mc: _ct.tmc, states: _ct.tseq, initial_distribution: _ct.tarray, time_points: _ct.tlist_int) -> _ct.ttimes_out:

    p, size = mc.p, mc.size

    observations = _np.zeros(size, dtype=float)

    for state in states:
        observations[state] += 1.0

    k = len(time_points)

    trs = _np.zeros(k, dtype=float)

    if time_points[-1] > size:

        for i in range(k):
            p_times = _n.stochastic_matrix_power(p, time_points[i])
            trs[i] = _np.dot(_np.dot(initial_distribution, p_times), observations)

    else:

        start_values = (None, None)

        for i in range(k):

            time_point = time_points[i]

            if start_values[0] is not None:

                pk_i = start_values[1]
                time_prev = start_values[0]
                t_diff = time_point - time_prev

                for _ in range(t_diff):
                    pk_i = _np.dot(pk_i, p)

            else:

                if time_point >= 2:

                    pk_i = _np.dot(_np.dot(initial_distribution, p), p)

                    for _ in range(time_point - 2):
                        pk_i = _np.dot(pk_i, p)

                elif time_point == 1:
                    pk_i = _np.dot(initial_distribution, p)
                else:
                    pk_i = initial_distribution

            start_values = (time_point, pk_i)

            trs[i] = _np.dot(pk_i, observations)

    evalues = mc.eigenvalues
    left, right = initial_distribution, observations
    amplitudes = _n.spectral_amplitudes(p, evalues, left, right)

    return trs, amplitudes


# RECURRENCE & EXPECTATIONS

def mc_expected_rewards(mc: _ct.tmc, steps: int, rewards: _ct.tarray, discount_factor: float) -> _ct.tarray:

    p = mc.p

    mg_sum = _n.stochastic_matrix_geometric_sum(p, steps + 1, discount_factor)
    er = _np.dot(mg_sum, rewards)

    return er


def mc_expected_transitions(mc: _ct.tmc, steps: int, initial_distribution: _ct.tarray) -> _ct.tarray:

    p = mc.p

    mg_sum = _n.stochastic_matrix_geometric_sum(p, steps, 1.0)
    idist_sum = _np.dot(initial_distribution, mg_sum)
    et = idist_sum[:, _np.newaxis] * p

    return et


def mc_expected_visits(mc: _ct.tmc, steps: _ct.oint, discount_factor: float) -> _ct.tarray:

    p, size = mc.p, mc.size

    if (steps == 0) or (discount_factor == 0.0):
        return _np.zeros((size, size), dtype=float)

    if steps is not None:

        mg_sum = _n.stochastic_matrix_geometric_sum(p, steps, discount_factor)
        ev = discount_factor * _np.dot(p, mg_sum)

        return ev

    if discount_factor < 1.0:

        m = discount_factor * p
        exits = _np.full(size, 1.0 - discount_factor, dtype=float)

        ev = _n.solve_restricted_system(m, m, _np.arange(size, dtype=int), exits)

        return ev

    states = mc.states

    states_indices = {state: index for index, state in enumerate(states)}
    transient_indices = [states_indices[state] for state in mc.transient_states]
    recurrent_indices = [states_indices[state] for state in mc.recurrent_states]

    ev = _np.zeros((size, size), dtype=float)

    if len(transient_indices) > 0:

        q = p[_np.ix_(transient_indices, transient_indices)]
        n = _n.solve_restricted_system(p, q, transient_indices)

        ev[_np.ix_(transient_indices, transient_indices)] = n

    if len(recurrent_indices) > 0:

        accessible = mc.accessibility_matrix[:, recurrent_indices] != 0
        ev[:, recurrent_indices] = _np.where(accessible, _np.inf, 0.0)

    return ev


def mc_recurrence_times(mc: _ct.tmc, statistic: str) -> _ct.tarray:

    if statistic == 'mean':

        mean = _np.full(mc.size, _np.inf, dtype=float)

        for pi in mc.pi:
            positive = pi > 0.0
            mean[positive] = 1.0 / pi[positive]

        return mean

    p, states = mc.p, mc.states
    states_indices = {state: index for index, state in enumerate(states)}

    variance = _np.full(mc.size, _np.nan, dtype=float)

    for recurrent_class in mc.recurrent_classes:

        recurrent_indices = [states_indices[state] for state in recurrent_class]

        for target in recurrent_indices:

            other = [index for index in recurrent_indices if index != target]

            if len(other) == 0:
                variance[target] = 0.0
                continue

            ht_mean, ht_variance, scale = _hitting_times_statistics(p, _np.array(other, dtype=int))
            variance[target] = _passage_times_mixture_variance(p[target, :], ht_mean, ht_variance, scale)

    return variance


def mc_sojourn_times(mc: _ct.tmc, statistic: str) -> _ct.tarray:

    p = mc.p

    probabilities = _state_exit_probabilities(p)

    if statistic == 'mean':

        with _np.errstate(divide='ignore', over='ignore'):
            mean = 1.0 / probabilities

        return mean

    positive = probabilities > 0.0
    probabilities = probabilities[positive]
    d = _np.diag(p)[positive]

    variance = _np.full(mc.size, _np.nan, dtype=float)

    with _np.errstate(over='ignore'):
        variance[positive] = (d / probabilities) / probabilities

    return variance


def mc_visit_count_probabilities(mc: _ct.tmc, steps: int, targets: _ct.tlist_int, initial_status: _ct.tarray) -> _ct.tarray:

    size = mc.size

    if (steps == 0) or (len(targets) == size):

        probabilities = _np.zeros(steps + 1, dtype=float)
        probabilities[steps] = 1.0

        return probabilities

    p = mc.p

    non_target = _np.setdiff1d(_np.arange(size, dtype=int), targets)

    joint = _np.zeros((steps + 1, size), dtype=float)
    joint[0, :] = initial_status

    for step in range(1, steps + 1):

        propagated = _np.dot(joint[:step, :], p)

        joint[:step, non_target] = propagated[:, non_target]
        joint[1:step + 1, targets] = propagated[:, targets]
        joint[0, targets] = 0.0

    probabilities = _np.sum(joint, axis=1)

    return probabilities


# STATIONARY & ASYMPTOTIC ANALYSIS

def mc_absolute_spectral_gap(mc: _ct.tmc) -> _ct.ofloat:

    if not mc.is_irreducible:
        asg = None
    elif mc.period > 1:
        asg = 0.0
    else:
        gaps = _stable_spectral_gaps(mc)
        asg = float(gaps[0])

    return asg


def mc_deviation_matrix(mc: _ct.tmc) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    fm = mc.fundamental_matrix
    dm = fm - mc.pi[0]

    return dm


def mc_fundamental_cycle_profile(mc: _ct.tmc) -> _ct.ofcprof:

    p, states = mc.p, mc.states
    indices = {state: index for index, state in enumerate(states)}

    cycles, chords = [], []

    for recurrent_class in sorted(mc.recurrent_classes, key=lambda c: min(indices[state] for state in c)):

        start = len(cycles)

        vertices = sorted(indices[state] for state in recurrent_class)
        neighbors = {vertex: [] for vertex in vertices}
        edges = []

        for position, origin in enumerate(vertices):
            for target in vertices[position + 1:]:

                forward = p[origin, target] > 0.0
                backward = p[target, origin] > 0.0

                if forward != backward:
                    return None

                if forward:
                    neighbors[origin].append(target)
                    neighbors[target].append(origin)
                    edges.append((origin, target))

        root = vertices[0]
        parent = {root: None}
        queue = [root]
        tree_edges = set()

        index = 0

        while index < len(queue):

            origin = queue[index]
            index += 1

            for target in sorted(neighbors[origin]):

                if target not in parent:
                    parent[target] = origin
                    queue.append(target)
                    tree_edges.add((min(origin, target), max(origin, target)))

        for origin, target in edges:

            if (origin, target) in tree_edges:
                continue

            origin_ancestors = []
            vertex = origin

            while vertex is not None:
                origin_ancestors.append(vertex)
                vertex = parent[vertex]

            target_ancestors = []
            vertex = target

            while vertex is not None:
                target_ancestors.append(vertex)
                vertex = parent[vertex]

            common = next(vertex for vertex in target_ancestors if vertex in origin_ancestors)
            path = (target_ancestors[:target_ancestors.index(common) + 1] + list(reversed(origin_ancestors[:origin_ancestors.index(common)])))
            cycle = [origin] + path[:-1]

            offset = cycle.index(min(cycle))
            cycle = cycle[offset:] + cycle[:offset]

            cycles.append(tuple(cycle))
            chords.append((origin, target))

        ordered = sorted(zip(cycles[start:], chords[start:]), key=lambda item: (len(item[0]), item[0]))
        cycles[start:] = [cycle for cycle, chord in ordered]
        chords[start:] = [chord for cycle, chord in ordered]

    affinities = {}
    currents = []

    if len(cycles) == 0:
        return affinities, currents

    for cycle in cycles:

        affinity = float(sum(
            _mt.log(p[origin, target]) - _mt.log(p[target, origin])
            for origin, target in zip(cycle, cycle[1:] + cycle[:1])
        ))

        affinities[tuple(states[index] for index in cycle)] = float(affinity)

    for current in mc.stationary_current:

        currents.append({
            tuple(states[index] for index in cycle): float(current[origin, target])
            for cycle, (origin, target) in zip(cycles, chords)
        })

    return affinities, currents


def mc_fundamental_matrix(mc: _ct.tmc) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    size, pi = mc.size, mc.pi[0]

    system = _n.build_restricted_system(mc.p, _np.arange(size, dtype=int))
    scale = float(_np.max(_np.abs(system)))

    system /= scale
    system += pi[_np.newaxis, :]

    norm = float(_npl.norm(system, ord=1))

    getrf, gecon = _spl.get_lapack_funcs(('getrf', 'gecon'), (system,))
    lu, pivots, info = getrf(system, overwrite_a=True)

    if info != 0:  # pragma: no cover
        return _stable_fundamental_matrix(mc)

    rcond, info = gecon(lu, norm, norm='1')

    if (info != 0) or (not _np.isfinite(rcond)) or (rcond < (_c.EPS / 1e-8)):
        return _stable_fundamental_matrix(mc)

    fm = _np.eye(size)
    fm -= pi[_np.newaxis, :]

    fm = _spl.lu_solve((lu, pivots), fm, overwrite_b=True, check_finite=False)
    fm /= scale
    fm += pi[_np.newaxis, :]

    return fm


def mc_implied_timescales(mc: _ct.tmc) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    gaps = _stable_spectral_gaps(mc)

    infinite_mask = gaps <= 0.0
    zero_mask = gaps >= 1.0
    finite_mask = ~(infinite_mask | zero_mask)

    timescales = _np.zeros(gaps.shape, dtype=float)
    timescales[infinite_mask] = _np.inf
    timescales[zero_mask] = 0.0
    timescales[finite_mask] = -1.0 / _np.log1p(-gaps[finite_mask])

    it = _np.append(_np.inf, timescales)

    return it


def mc_is_aperiodic(mc: _ct.tmc) -> bool:

    if mc.is_irreducible:
        ia = set(mc.periods).pop() == 1
    else:

        recurrent_periods = [
            mc.periods[mc.communicating_classes.index(recurrent_class)]
            for recurrent_class in mc.recurrent_classes
        ]

        ia = all(period == 1 for period in recurrent_periods)

    return ia


def mc_is_reversible(mc: _ct.tmc, recurrent_classes_indices: _ct.tlists_int) -> bool:

    p = mc.p
    tolerance = _np.log1p(_c.ETOL)

    for indices in recurrent_classes_indices:

        pr = p[_np.ix_(indices, indices)]
        size = pr.shape[0]

        support = pr > 0.0

        if not _np.array_equal(support, _np.transpose(support)):
            return False

        with _np.errstate(divide='ignore'):
            log_pr = _np.log(pr)

        weights = _np.full(size, _np.nan, dtype=float)
        weights[0] = 0.0

        worklist = [0]
        position = 0

        while position < len(worklist):

            i = worklist[position]
            position += 1

            for j in _np.flatnonzero(support[i, :]):

                if i == j:
                    continue

                weight = weights[i] + (log_pr[i, j] - log_pr[j, i])

                if _np.isnan(weights[j]):

                    weights[j] = weight
                    worklist.append(j)

                elif abs(weights[j] - weight) > tolerance:

                    return False

    return True


def mc_kemeny_constant(mc: _ct.tmc) -> _ct.ofloat:

    if not mc.is_irreducible:
        return None

    fm = mc.fundamental_matrix
    kc = float(_np.trace(fm)) - 1.0

    if not _np.isfinite(kc):  # pragma: no cover
        kc = None

    return kc


def mc_limit_matrix(mc: _ct.tmc, transient_states_indices: _ct.tlist_int, recurrent_classes_indices: _ct.tlists_int) -> _ct.tarray:

    pi = _np.vstack(mc.pi, dtype=float)

    if len(recurrent_classes_indices) == 1:
        lm = _np.repeat(pi, mc.size, axis=0)
    else:

        lm = _np.zeros((mc.size, mc.size), dtype=float)

        for i, indices in enumerate(recurrent_classes_indices):
            lm[indices, :] = pi[i, :]

        if transient_states_indices:
            probabilities = _recurrent_class_probabilities(mc.p, transient_states_indices, recurrent_classes_indices)
            lm[transient_states_indices, :] = _np.dot(probabilities, pi)

    return lm


def mc_ordinary_spectral_gap(mc: _ct.tmc) -> _ct.obndval:

    if (not mc.is_irreducible) or (not mc.is_reversible):
        return None

    evalues = _n.reversible_laplacian_eigenvalues(mc.p, mc.pi[0])
    osg = float(evalues[0])

    if -_c.FTOL < osg < 0.0:  # pragma: no cover
        osg = 0.0

    gc = mc.global_conductance

    if mc.size <= 12:
        cb = (0.5 * gc ** 2.0, 2.0 * gc)
    else:  # pragma: no cover
        cb = (0.0, 2.0 * gc)

    return osg, cb


def mc_period(mc: _ct.tmc) -> int:

    if mc.is_aperiodic:
        period = 1
    elif mc.is_irreducible:
        period = set(mc.periods).pop()
    else:  # pragma: no cover

        period = 1

        for p in [mc.periods[mc.communicating_classes.index(recurrent_class)] for recurrent_class in mc.recurrent_classes]:
            period = (period * p) // _mt.gcd(period, p)

    return period


def mc_quasi_stationary_distribution(mc: _ct.tmc) -> _ct.oarray:  # pylint: disable=too-many-return-statements

    p, size, states = mc.p, mc.size, mc.states
    transient_indices = [states.index(state) for state in mc.transient_states]

    if len(transient_indices) == 0:
        return None

    q = p[_np.ix_(transient_indices, transient_indices)]

    graph = _nx.from_numpy_array((q > 0.0).astype(int), create_using=_nx.DiGraph)
    classes = list(_nx.strongly_connected_components(graph))
    component_of = {state: index for index, component in enumerate(classes) for state in component}

    dag = _nx.DiGraph()
    dag.add_nodes_from(range(len(classes)))
    dag.add_edges_from(
        (component_of[i], component_of[j])
        for i, j in graph.edges
        if component_of[i] != component_of[j]
    )

    radii = []

    for component in classes:
        indices = sorted(component)
        evalues = _npl.eigvals(q[_np.ix_(indices, indices)])
        radii.append(float(_np.max(_np.abs(evalues))))

    distinguished = []

    for index, radius in enumerate(radii):

        if radius <= 0.0:
            continue

        descendants = _nx.descendants(dag, index)

        if any((radius != radii[j]) and _np.isclose(min(radius, radii[j]), max(radius, radii[j]), rtol=_c.FTOL, atol=0.0) for j in descendants):  # pragma: no cover
            return None

        if all(radius > radii[j] for j in descendants):  # pragma: no cover
            distinguished.append(index)

    if len(distinguished) != 1:
        return None

    evalues, evectors = _npl.eig(_np.transpose(q))
    survival = radii[distinguished[0]]
    index = _np.argmin(_np.abs(evalues - survival))
    evalue, evector = evalues[index], evectors[:, index]

    if (_np.abs(evalue.imag) / survival > _c.FTOL) or (_np.abs(evalue.real - survival) / survival > _c.FTOL) or (_np.max(_np.abs(evector.imag)) > _c.FTOL):  # pragma: no cover
        return None

    evector = evector.real

    if _np.sum(evector) < 0.0:
        evector = -evector

    if (_np.sum(evector) <= _c.FTOL) or (_np.min(evector) < -_c.FTOL):  # pragma: no cover
        return None

    evector = _np.maximum(evector, 0.0)
    evector /= evector.sum()

    updated = _np.dot(evector, q)
    actual_survival = float(_np.sum(updated))

    if not 0.0 < actual_survival < 1.0:  # pragma: no cover
        return None

    updated /= actual_survival

    if not _np.allclose(updated, evector, rtol=_c.FTOL, atol=_c.FTOL):  # pragma: no cover
        return None

    nu = _np.zeros(size, dtype=float)
    nu[transient_indices] = evector

    return nu


def mc_elasticity(mc: _ct.tmc, state: int) -> _ct.oarray:

    s = mc_sensitivity(mc, state)

    if s is None:
        return None

    pi = mc.pi[0]
    e = (mc.p * s) / pi[state]

    return e


def mc_sensitivity(mc: _ct.tmc, state: int) -> _ct.oarray:

    fm = mc.fundamental_matrix

    if fm is None:
        return None

    pi = mc.pi[0]
    s = _np.outer(pi, fm[:, state] - pi[state])

    return s


def mc_stationary_current(mc: _ct.tmc) -> _ct.tlist_array:

    sc = [f - _np.transpose(f) for f in mc.stationary_flux]

    return sc


def mc_stationary_distributions(mc: _ct.tmc, recurrent_classes_indices: _ct.tlists_int) -> _ct.tlist_array:

    p = mc.p

    if mc.is_irreducible:
        s = _np.reshape(_n.gth_solve(p), (1, mc.size))
    else:

        s = _np.zeros((len(mc.recurrent_classes), mc.size), dtype=float)

        for index, indices in enumerate(recurrent_classes_indices):
            pr = p[_np.ix_(indices, indices)]
            s[index, indices] = _n.gth_solve(pr)

    pi = [s[i, :] for i in range(s.shape[0])]

    return pi


def mc_stationary_flux(mc: _ct.tmc) -> _ct.tlist_array:

    p = mc.p
    sf = [pi[:, _np.newaxis] * p for pi in mc.pi]

    return sf


def mc_stationary_perturbation_bound(mc: _ct.tmc, epsilon: float) -> _ct.ofloat:

    if not mc.is_irreducible:
        return None

    p, fm = mc.p, mc.fundamental_matrix

    differences = fm[:, _np.newaxis, :] - fm[_np.newaxis, :, :]
    coefficient = 0.5 * _np.max(_np.sum(_np.abs(differences), axis=2))

    spb = epsilon * coefficient

    overlaps = _np.minimum(p[:, _np.newaxis, :], p[_np.newaxis, :, :])
    contraction_complement = float(_np.min(_np.sum(overlaps, axis=2)))

    if contraction_complement > 0.0:
        spb = min(spb, epsilon / contraction_complement)

    spb = min(1.0, float(spb))

    return spb


# noinspection PyBroadException
def mc_time_reversal(method: str, p: _ct.tarray, pi: _ct.tarray) -> _ct.tarray:

    if (not _np.all(_np.isfinite(pi))) or _np.any(pi <= 0.0):  # pragma: no cover
        raise ValueError('The stationary distribution contains invalid probabilities.')

    if method == 'standard':

        try:

            with _np.errstate(divide='raise', invalid='raise', over='raise', under='raise'):
                pr = _np.transpose(p) * pi[_np.newaxis, :]
                pr /= _np.sum(pr, axis=1, keepdims=True)

            return pr

        except Exception:  # pragma: no cover
            pass

    with _np.errstate(divide='ignore', under='ignore'):

        log_p = _np.log(p)
        log_pi = _np.log(pi)

        log_pr = _np.transpose(log_p) + log_pi[_np.newaxis, :]
        log_pr -= _np.max(log_pr, axis=1, keepdims=True)

        pr = _np.exp(log_pr)
        pr /= _np.sum(pr, axis=1, keepdims=True)

    return pr


# STRUCTURAL & CLASS ANALYSIS

def mc_is_canonical(mc: _ct.tmc, transient_states_indices: _ct.tlist_int, recurrent_classes_indices: _ct.tlists_int) -> bool:

    transient_indices = transient_states_indices

    if transient_indices != list(range(len(transient_indices))):
        return False

    recurrent_classes = sorted(recurrent_classes_indices, key=lambda x: x[0])
    recurrent_indices = list(_it.chain.from_iterable(recurrent_classes))

    result = recurrent_indices == list(range(len(transient_indices), mc.size))

    return result


# TRANSITION PATH THEORY

def mc_reaction_rate(mc: _ct.tmc, states1: _ct.tlist_int, states2: _ct.tlist_int) -> _ct.ofloat:

    if not mc.is_irreducible:
        return None

    rf = mc_reactive_flux(mc, states1, states2, False)
    rr = float(_np.sum(rf[states1, :]))

    return rr


def mc_reactive_density(mc: _ct.tmc, states1: _ct.tlist_int, states2: _ct.tlist_int) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    q_forward = mc_committor_probabilities(mc, 'forward', states1, states2)
    q_backward = mc_committor_probabilities(mc, 'backward', states1, states2)
    rd = mc.pi[0] * q_backward * q_forward

    return rd


def mc_reactive_flux(mc: _ct.tmc, states1: _ct.tlist_int, states2: _ct.tlist_int, net: bool, partitions: _ct.olists_int = None) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    q_forward = mc_committor_probabilities(mc, 'forward', states1, states2)
    q_backward = mc_committor_probabilities(mc, 'backward', states1, states2)

    rf = mc.stationary_flux[0] * q_backward[:, _np.newaxis] * q_forward[_np.newaxis, :]

    if partitions is not None:

        indices = _np.empty(mc.size, dtype=int)

        for i, partition in enumerate(partitions):
            indices[partition] = i

        partitions_length = len(partitions)

        rf_coarse = _np.zeros((partitions_length, partitions_length), dtype=float)
        _np.add.at(rf_coarse, (indices[:, _np.newaxis], indices[_np.newaxis, :]), rf)
        _np.fill_diagonal(rf_coarse, 0.0)

        rf = rf_coarse

    if net:
        rf = _np.maximum(rf - _np.transpose(rf), 0.0)

    return rf


def mc_reactive_flux_dominant(mc: _ct.tmc, states1: _ct.tlist_int, states2: _ct.tlist_int, fraction: float) -> _ct.oarray:

    if not mc.is_irreducible:
        return None

    rf = mc_reactive_flux(mc, states1, states2, True)
    rfd = _np.zeros_like(rf, dtype=float)

    if fraction == 0.0:
        return rfd

    total = float(_np.sum(rf[states1, :]))

    if total == 0.0:  # pragma: no cover
        return rfd

    threshold = fraction * total
    accumulated = 0.0

    for path, flux in _extract_reactive_paths(rf, states1, states2):

        for i, j in zip(path[:-1], path[1:]):
            rfd[i, j] += flux

        accumulated += flux

        if (fraction < 1.0) and ((accumulated >= threshold) or _np.isclose(accumulated, threshold, rtol=_c.FTOL, atol=0.0)):
            break

    return rfd


def mc_reactive_paths(mc: _ct.tmc, states1: _ct.tlist_int, states2: _ct.tlist_int, maximum_paths: int) -> _ct.orpaths_str:

    if not mc.is_irreducible:
        return None

    states = mc.states
    rf = mc_reactive_flux(mc, states1, states2, True)

    rp = [
        (tuple(states[index] for index in path), flux)
        for _, (path, flux) in zip(range(maximum_paths), _extract_reactive_paths(rf, states1, states2))
    ]

    return rp
