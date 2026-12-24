# -*- coding: utf-8 -*-

from __future__ import annotations

__all__ = [
    'accessibility_matrix',
    'aggregate_spectral_amplitudes',
    'build_restricted_system',
    'calculate_eigenvalues',
    'calculate_periods',
    'calculate_slem',
    'clean_variance',
    'combination_index',
    'communication_matrix',
    'count_emissions',
    'count_transitions',
    'density',
    'dirichlet_divergence',
    'entropy',
    'factor_restricted_system',
    'find_cyclic_classes',
    'find_lumping_partitions',
    'find_redundant_states',
    'gth_solve',
    'incidence_matrix',
    'information_criterion',
    'inverse_sqrt',
    'is_stochastically_monotone',
    'kullback_leibler_divergence',
    'logsumexp',
    'metastable_decomposition',
    'mutual_information',
    'normalize_matrix',
    'pearson_statistic',
    'permutation_index',
    'randomized_quantile_residuals',
    'reversible_laplacian_eigenvalues',
    'solve_restricted_system',
    'spectral_amplitudes',
    'stochastic_matrix_geometric_sum',
    'stochastic_matrix_power',
    'verify_reachability'
]


###########
# IMPORTS #
###########

# Standard

import collections as _cl
import math as _mt
import typing as _tp

# Libraries

import numpy as _np
import numpy.linalg as _npl
import scipy.linalg as _spl
import scipy.optimize as _spo
import scipy.special as _spc


# Internal

from . import _constants as _c
from . import _custom_types as _ct


#############
# FUNCTIONS #
#############

# GRAPH & STRUCTURAL ALGORITHMS

def accessibility_matrix(adm: _ct.tarray) -> _ct.tarray:

    acm = adm.astype(bool)
    _np.fill_diagonal(acm, True)

    for k in range(acm.shape[0]):
        acm |= acm[:, [k]] & acm[[k], :]

    acm = acm.astype(int)

    return acm


def calculate_periods(graph: _ct.tgraph, communicating_classes: _ct.tlists_str) -> _ct.tlist_int:

    def _calculate_period(subgraph, component):

        component = list(component)

        levels = {vertex: None for vertex in component}
        vertices = levels.copy()

        x = component[0]
        levels[x] = 0

        current_level = (x,)
        previous_level = 1

        gcd = 0

        while current_level:

            next_level = []

            for u in current_level:
                for v in subgraph[u]:

                    if v not in vertices:  # pragma: no cover
                        continue

                    level = levels[v]

                    if level is not None:

                        gcd = _mt.gcd(gcd, previous_level - level)

                        if gcd == 1:
                            return 1

                    else:

                        next_level.append(v)
                        levels[v] = previous_level

            current_level = tuple(next_level)
            previous_level += 1

        return gcd

    periods = [
        _calculate_period(graph.subgraph(component), component)
        for component in communicating_classes
    ]

    return periods


def combination_index(combination: tuple, n: int) -> int:

    k = len(combination)
    index = _mt.comb(n, k) - 1

    for i, value in enumerate(combination):
        index -= _mt.comb(n - value - 1, k - i)

    return index


def communication_matrix(size: int, communicating_classes_indices: _ct.tlists_int) -> _ct.tarray:

    cm = _np.zeros((size, size), dtype=int)

    for index in communicating_classes_indices:
        cm[_np.ix_(index, index)] = 1

    return cm


def density(adm: _ct.tarray) -> float:

    am = _np.copy(adm)
    am[_np.diag_indices_from(am)] = 0

    e = float(_np.sum(am))
    n = float(am.shape[0])
    d = e / (n * (n - 1.0))

    return d


def find_cyclic_classes(p: _ct.tarray) -> _ct.tlists_int:

    size = p.shape[0]

    v = _np.zeros(size, dtype=int)
    v[0] = 1

    visited = _np.zeros(size, dtype=bool)
    visited[0] = True

    queue = _cl.deque([0])

    d = 0

    while queue and d != 1:

        i = queue.popleft()
        v_ip = v[i] + 1

        for j in _np.flatnonzero(p[i, :] > 0.0):

            if visited[j]:

                d = _mt.gcd(d, v_ip - v[j])

                if d == 1:  # pragma: no cover
                    break

            else:

                visited[j] = True
                v[j] = v_ip
                queue.append(int(j))

    v = _np.remainder(v, d)

    indices = [_np.flatnonzero(v == u).tolist() for u in _np.unique(v)]

    return indices


def find_lumping_partitions(p: _ct.tarray) -> _ct.tparts_int:

    size = p.shape[0]

    if size == 2:
        return []

    k = size - 1
    indices = list(range(size))

    partitions = []

    for i in range(2**k):

        partition = []
        subset = []

        for position in range(size):

            subset.append(indices[position])

            if ((1 << position) & i) or position == k:
                partition.append(subset)
                subset = []

        partition_length = len(partition)

        if partition_length < 2 or partition_length >= size:
            continue

        is_lumpable = True

        for lumping in partition:

            if len(lumping) == 1:
                continue

            rows = p[lumping, :]

            for block in partition:

                start = block[0]
                stop = block[-1] + 1

                actual = _np.sum(rows[:, start:stop], axis=1)

                minimum = _np.min(actual)
                maximum = _np.max(actual)

                if not _np.isclose(minimum, maximum, rtol=_c.FTOL, atol=0.0):
                    is_lumpable = False
                    break

            if not is_lumpable:
                break

        if is_lumpable:
            partitions.append(partition)

    return partitions


def find_redundant_states(p: _ct.tarray, e: _ct.tarray) -> _ct.tlist_int:

    size = p.shape[0]

    classes: _ct.tlists_int = []

    for i in range(size):

        for group in classes:

            if _np.array_equal(e[i, :], e[group[0], :]):
                group.append(i)
                break

        else:
            classes.append([i])

    for _ in range(size):

        refined = []

        for group in classes:

            signatures: _ct.tlist_any = []
            subgroups: _ct.tlists_int = []

            for i in group:

                signature = _np.array([_np.sum(p[i, c]) for c in classes])

                for j, (lower, upper) in enumerate(signatures):

                    minimum = _np.minimum(signature, lower)
                    maximum = _np.maximum(signature, upper)

                    if _np.allclose(minimum, maximum, rtol=_c.FTOL, atol=0.0):
                        signatures[j] = (minimum, maximum)
                        subgroups[j].append(i)
                        break

                else:
                    signatures.append((signature, signature))
                    subgroups.append([i])

            refined.extend(subgroups)

        if refined == classes:
            break

        classes = refined

    else:  # pragma: no cover
        return []

    indices = sorted(i for group in classes for i in group[1:])

    return indices


def incidence_matrix(states_indices: _ct.tlist_int) -> _ct.tarray:

    n = len(states_indices)
    k = n**2
    im = _np.zeros((n, k), dtype=int)

    us = _np.repeat(states_indices, n)
    vs = _np.tile(states_indices, n)

    for index, (u, v) in enumerate(zip(us, vs)):

        if u == v:
            continue

        im[u, index] = 1
        im[v, index] = 1

    return im


def is_stochastically_monotone(m: _ct.tarray) -> bool:

    cumulative = _np.cumsum(m[:, ::-1], axis=1)[:, ::-1]
    lower = cumulative[:-1, 1:]
    upper = cumulative[1:, 1:]

    result = bool(_np.all((upper >= lower) | _np.isclose(upper, lower, rtol=_c.FTOL, atol=0.0)))

    return result


def permutation_index(permutation: tuple) -> int:

    size = len(permutation)
    remaining = list(range(size))

    index = 0

    for i, value in enumerate(permutation):

        position = remaining.index(value)
        index = index * (size - i) + position

        remaining.pop(position)

    return index


def verify_reachability(p: _ct.tarray, targets: _ct.tarray) -> _ct.tarray:

    size = p.shape[0]

    predecessors: _ct.tlists_int = [[] for _ in range(size)]

    for i in range(size):
        for j in _np.flatnonzero(p[i, :] > 0.0):
            predecessors[j].append(i)

    reachable = _np.zeros(size, dtype=bool)
    reachable[targets] = True

    stack = list(targets)

    while stack:

        j = stack.pop()

        for i in predecessors[j]:

            if not reachable[i]:
                reachable[i] = True
                stack.append(i)

    return reachable


# INFORMATION THEORY

def dirichlet_divergence(prior: _ct.tarray, posterior: _ct.tarray) -> float:

    priors = (prior, _np.sum(prior, axis=1))
    posteriors = (posterior, _np.sum(posterior, axis=1))

    results = []

    for a, b in zip(priors, posteriors):

        delta = b - a
        result = _np.zeros_like(a)

        mask = delta > 0.0

        x, y, d = a[mask], b[mask], delta[mask]
        result[mask] = _spc.betaln(x, d) - _spc.gammaln(d) + d * _spc.digamma(y)  # pylint: disable=no-member

        mask = delta < 0.0

        x, y, d = a[mask], b[mask], -delta[mask]
        result[mask] = _spc.gammaln(d) - _spc.betaln(y, d) - d * _spc.digamma(y)  # pylint: disable=no-member

        results.append(result)

    terms, totals = results
    dd = float(_np.sum(_np.maximum(_np.sum(terms, axis=1) - totals, 0.0)))

    return dd


def entropy(probabilities: _ct.tarray) -> float:

    probabilities = probabilities[probabilities > 0.0]
    hv = float(-_np.sum(probabilities * _np.log(probabilities)))

    return hv


def kullback_leibler_divergence(p: _ct.tarray, pi: _ct.tarray, phi: _ct.tarray, q: _ct.tarray) -> float:

    positive = pi > 0.0

    super_q = _np.dot(_np.dot(phi, q), _np.transpose(phi))
    super_pi = _np.dot(_np.dot(pi, phi), _np.transpose(phi))

    theta = _np.sum(_spc.rel_entr(p[positive, :], super_q[positive, :]), axis=1)  # pylint: disable=no-member
    t = _np.dot(pi[positive], theta)
    u = _np.sum(_spc.rel_entr(pi[positive], super_pi[positive]))  # pylint: disable=no-member

    kld = float((t - u) / _np.log(2.0))

    return kld


def mutual_information(joint: _ct.tarray) -> float:

    marginal_rows = _np.sum(joint, axis=1)
    marginal_columns = _np.sum(joint, axis=0)

    rows, columns = _np.nonzero(joint > 0.0)
    probabilities = joint[rows, columns]

    log_rows = _np.log(marginal_rows, out=_np.zeros_like(marginal_rows, dtype=float), where=marginal_rows > 0.0)
    log_columns = _np.log(marginal_columns, out=_np.zeros_like(marginal_columns, dtype=float), where=marginal_columns > 0.0)

    mi_values = probabilities * (_np.log(probabilities) - log_rows[rows] - log_columns[columns])
    mi = float(_np.sum(mi_values))

    return mi


# LINEAR ALGEBRA

def build_restricted_system(p: _ct.tarray, states: _ct.tidx) -> _ct.tarray:

    states = _np.asarray(states, dtype=int)

    rs = -p[_np.ix_(states, states)]

    off_diagonal = p[states, :].copy()
    off_diagonal[_np.arange(states.size), states] = 0.0
    _np.fill_diagonal(rs, _np.sum(off_diagonal, axis=1))

    return rs


def factor_restricted_system(p: _ct.tarray, states: _ct.tidx, exit_probabilities: _ct.oarray = None) -> _ct.trfunc:

    states = _np.asarray(states, dtype=int)
    count = states.size

    q = _np.asarray(p[_np.ix_(states, states)], dtype=float)
    _np.fill_diagonal(q, 0.0)

    complement = _np.ones(p.shape[0], dtype=bool)
    complement[states] = False

    exits = _np.sum(p[_np.ix_(states, complement)], axis=1, dtype=float)

    if exit_probabilities is not None:
        exits += exit_probabilities[states]

    scales = _np.sum(q, axis=1) + exits

    if _np.any(scales == 0.0):  # pragma: no cover
        raise ValueError('The restricted system is singular.')

    q /= scales[:, _np.newaxis]
    exits /= scales

    lu = None
    pivots = None
    stable_pivots = None
    singular = False

    if count > 0:

        a = _np.empty_like(q, order='F')
        _np.negative(q, out=a)
        _np.fill_diagonal(a, 1.0)

        norm = float(_npl.norm(a, ord=1))

        getrf, gecon = _spl.get_lapack_funcs(('getrf', 'gecon'), (a,))
        factors, permutation, info = getrf(a, overwrite_a=True)

        if (info == 0) and _np.array_equal(permutation, _np.arange(count)):

            rcond, info = gecon(factors, norm, norm='1')

            if (info == 0) and _np.isfinite(rcond) and (rcond >= (_c.EPS / 1e-8)):
                lu, pivots = factors, permutation

    def _solve(b: _ct.tarray) -> _ct.tarray:

        nonlocal stable_pivots, singular

        b = _np.array(b, dtype=float, copy=True)
        vector = b.ndim == 1

        if vector:
            b = b[:, _np.newaxis]

        b /= scales[:, _np.newaxis]

        if (lu is not None) and _np.all(_np.isfinite(b)):

            x = _spl.lu_solve((lu, pivots), b, check_finite=False)

            if _np.all(_np.isfinite(x)) and ((not _np.all(b >= 0.0)) or _np.all(x >= 0.0)):
                return x[:, 0] if vector else x

        if singular:  # pragma: no cover
            raise ValueError('The restricted system is singular.')

        if stable_pivots is None:

            stable_pivots = _np.empty(count, dtype=float)

            for k in range(count):

                pivot = _np.sum(q[k, k + 1:]) + exits[k]

                if pivot == 0.0:  # pragma: no cover
                    singular = True
                    raise ValueError('The restricted system is singular.')

                stable_pivots[k] = pivot

                q[k, k + 1:] /= pivot
                exits[k] /= pivot

                incoming = q[k + 1:, k]

                q[k + 1:, k + 1:] += incoming[:, _np.newaxis] * q[k, k + 1:]
                _np.fill_diagonal(q[k + 1:, k + 1:], 0.0)

                exits[k + 1:] += incoming * exits[k]

        for k in range(count):

            b[k, :] /= stable_pivots[k]

            updated = _np.flatnonzero(q[k + 1:, k]) + k + 1

            if updated.size == count - k - 1:
                b[k + 1:, :] += q[k + 1:, k, _np.newaxis] * b[k, :]
            else:
                b[updated, :] += q[updated, k, _np.newaxis] * b[k, :]

        for k in reversed(range(count)):

            updated = _np.flatnonzero(q[k, k + 1:]) + k + 1

            if updated.size == count - k - 1:
                b[k, :] += _np.dot(q[k, k + 1:], b[k + 1:, :])
            else:
                b[k, :] += _np.dot(q[k, updated], b[updated, :])

        return b[:, 0] if vector else b

    return _solve


def gth_solve(p: _ct.tarray) -> _ct.tarray:

    def _solve_log(sl_p):

        with _np.errstate(under='ignore'):

            sl_a = _np.full(sl_p.shape, -_np.inf, dtype=float)
            _np.log(sl_p, out=sl_a, where=sl_p > 0.0)
            _np.fill_diagonal(sl_a, -_np.inf)

            sl_n = sl_a.shape[0]

            for sl_i in range(sl_n - 1):

                sl_scale = _spc.logsumexp(sl_a[sl_i, sl_i + 1:sl_n])

                if _np.isneginf(sl_scale):  # pragma: no cover
                    sl_n = sl_i + 1
                    break

                sl_a[sl_i + 1:sl_n, sl_i] -= sl_scale

                sl_a[sl_i + 1:sl_n, sl_i + 1:sl_n] = _np.logaddexp(
                    sl_a[sl_i + 1:sl_n, sl_i + 1:sl_n],
                    sl_a[sl_i + 1:sl_n, sl_i:sl_i + 1] + sl_a[sl_i:sl_i + 1, sl_i + 1:sl_n]
                )

            sl_x = _np.full(sl_n, -_np.inf, dtype=float)
            sl_x[sl_n - 1] = 0.0

            for sl_i in range(sl_n - 2, -1, -1):
                sl_x[sl_i] = _spc.logsumexp(sl_x[sl_i + 1:sl_n] + sl_a[sl_i + 1:sl_n, sl_i])

            sl_x = _np.exp(sl_x - _np.max(sl_x))
            sl_x /= _np.sum(sl_x)

        return sl_x

    try:

        with _np.errstate(divide='raise', invalid='raise', over='raise', under='raise'):

            a = _np.copy(p)
            n = a.shape[0]

            for i in range(n - 1):

                scale = _np.sum(a[i, i + 1:n])

                if scale <= 0.0:  # pragma: no cover
                    n = i + 1
                    break

                a[i + 1:n, i] /= scale
                a[i + 1:n, i + 1:n] += _np.dot(a[i + 1:n, i:i + 1], a[i:i + 1, i + 1:n])

            x = _np.zeros(n, dtype=float)
            x[n - 1] = 1.0

            for i in range(n - 2, -1, -1):
                x[i] = _np.dot(x[i + 1:n], a[i + 1:n, i])

            total = _np.sum(x)

            if (not _np.isfinite(total)) or (total <= 0.0):  # pragma: no cover
                raise FloatingPointError

            x /= total

    except FloatingPointError:

        x = _solve_log(p)

    else:

        if _np.any(x == 0.0):  # pragma: no cover
            x = _solve_log(p)

    return x


def inverse_sqrt(m: _ct.tarray) -> _ct.tarray:

    evalues, evectors = _npl.eigh(m)

    tolerance = _c.EPS * len(evalues) * max(1.0, _np.max(evalues))  # pylint: disable=no-member
    positive = evalues > tolerance

    if not _np.any(positive):
        return _np.zeros_like(m)

    vectors = evectors[:, positive]
    values = evalues[positive]**-0.5

    isqrt = _np.dot((vectors * values), _np.transpose(vectors))

    return isqrt


def logsumexp(values: _ct.tarray, axis: _ct.oint = None) -> _ct.tarray:

    if values.size <= 2500:
        lse = _np.logaddexp.reduce(values, axis=axis)
    else:
        lse = _spc.logsumexp(values, axis=axis)

    lse = _np.asarray(lse, dtype=float)

    return lse


def normalize_matrix(m: _ct.tarray, zero_policy: str = 'raise') -> _ct.tarray:

    with _np.errstate(over='ignore'):
        totals = _np.sum(m, axis=1, keepdims=True)

    overflow = _np.isinf(totals[:, 0])

    if _np.any(overflow):

        rows = m[overflow, :]
        rows /= _np.max(rows, axis=1, keepdims=True)

        m[overflow, :] = rows
        totals[overflow, :] = _np.sum(rows, axis=1, keepdims=True)

    zeros = totals[:, 0] == 0.0

    if _np.any(zeros):

        if zero_policy == 'raise':  # pragma: no cover
            raise ValueError('The matrix contains rows with zero total weight.')

        if zero_policy == 'uniform':
            m[zeros, :] = 1.0 / m.shape[1]

        totals[zeros, :] = 1.0

    m /= totals

    return m


def solve_restricted_system(p: _ct.tarray, b: _ct.tarray, states: _ct.tidx, exit_probabilities: _ct.oarray = None) -> _ct.tarray:

    solve = factor_restricted_system(p, states, exit_probabilities)

    return solve(b)


def stochastic_matrix_geometric_sum(p: _ct.tarray, terms: int, discount_factor: float) -> _ct.tarray:

    size = p.shape[0]

    result_sum = _np.zeros(p.shape, dtype=float)

    if terms == 0:
        return result_sum

    result_power = _np.eye(size, dtype=float)

    if discount_factor == 0.0:
        return result_power

    block_power = normalize_matrix(_np.array(p, dtype=float, copy=True))
    block_sum = _np.eye(size, dtype=float)

    result_discount = 1.0
    block_discount = discount_factor
    block_log_discount = _mt.log(discount_factor)

    while terms > 0:

        if terms & 1:
            result_sum += result_discount * _np.dot(result_power, block_sum)
            result_power = normalize_matrix(_np.dot(result_power, block_power))
            result_discount *= block_discount

        terms >>= 1

        if terms > 0:
            block_sum += block_discount * _np.dot(block_power, block_sum)
            block_power = normalize_matrix(_np.dot(block_power, block_power))
            block_log_discount *= 2.0
            block_discount = _mt.exp(block_log_discount)

    return result_sum


def stochastic_matrix_power(p: _ct.tarray, exponent: int) -> _ct.tarray:

    if exponent == 0:
        return _np.eye(p.shape[0], dtype=float)

    if exponent < 0:  # pragma: no cover
        raise ValueError('The exponent must be non-negative.')

    base = normalize_matrix(_np.array(p, dtype=float, copy=True))
    result = None

    while exponent > 0:

        if exponent & 1:
            result = _np.copy(base) if result is None else normalize_matrix(_np.matmul(result, base))

        exponent >>= 1

        if exponent > 0:
            base = normalize_matrix(_np.matmul(base, base))

    return _tp.cast(_ct.tarray, result)


# SPECTRAL ALGORITHMS

def aggregate_spectral_amplitudes(evalues: _ct.tarray, amplitudes: _ct.tarray) -> _ct.tpair_array:

    groups: _ct.tlists_int = []

    for i, evalue in enumerate(evalues):

        for group in groups:
            if _np.all(_np.abs(evalues[group] - evalue) <= _c.FTOL):
                group.append(i)
                break
        else:
            groups.append([i])

    evalues = _np.array([_np.mean(evalues[group]) for group in groups])
    amplitudes = _np.array([_np.sum(amplitudes[group]) for group in groups])

    return evalues, amplitudes


def calculate_eigenvalues(m: _ct.tarray) -> _ct.tarray:

    evalues = _npl.eigvals(m).astype(complex)

    indices = _np.lexsort((_np.imag(evalues), _np.real(evalues), _np.abs(evalues)))
    evalues = evalues[indices]

    return evalues


def calculate_slem(evalues_moduli: _ct.tarray) -> _ct.ofloat:

    value = min(1.0, float(evalues_moduli[-2]))

    if value <= _c.FTOL:
        value = 0.0

    return value


def metastable_decomposition(p: _ct.tarray, pi: _ct.tarray, s: int, robust: bool) -> _ct.tmsdec_int:

    def _memberships(m_flat, m_x, m_s):

        return _np.dot(m_x, _np.reshape(m_flat, (m_s, m_s)))

    def _objective(o_flat, o_x, o_pi, o_s):

        o_chi = _memberships(o_flat, o_x, o_s)
        o_masses = _np.dot(o_pi, o_chi)

        if (not _np.all(_np.isfinite(o_masses))) or _np.any(o_masses <= 0.0):  # pragma: no cover
            return 1e6

        o_weighted = (o_pi[:, _np.newaxis] * o_chi) / o_masses[_np.newaxis, :]
        o_ratios = o_weighted * o_chi

        output = -_np.sum(o_ratios)

        return output

    def _jacobian(j_flat, j_x, j_pi, j_s):

        j_chi = _memberships(j_flat, j_x, j_s)
        j_masses = _np.dot(j_pi, j_chi)

        if (not _np.all(_np.isfinite(j_masses))) or _np.any(j_masses <= 0.0):  # pragma: no cover
            return _np.zeros(j_s * j_s, dtype=float)

        j_masses_row = j_masses[_np.newaxis, :]
        j_weighted = (j_pi[:, _np.newaxis] * j_chi) / j_masses_row
        j_ratios = _np.sum(j_weighted * j_chi, axis=0)

        j_term1 = 2.0 * j_weighted
        j_term2 = (j_pi[:, _np.newaxis] * j_ratios[_np.newaxis, :]) / j_masses_row

        j_dchi = j_term2 - j_term1

        output = _np.ravel(_np.dot(_np.transpose(j_x), j_dchi))

        return output

    if (not _np.all(_np.isfinite(pi))) or _np.any(pi <= 0.0):  # pragma: no cover
        raise ValueError('The stationary distribution contains non-finite or non-positive probabilities.')

    size = p.shape[0]
    root = _np.sqrt(pi)

    sym = (root[:, _np.newaxis] * p) / root[_np.newaxis, :]
    evalues, evectors = _spl.eigh(0.5 * (sym + _np.transpose(sym)))

    x = evectors[:, _np.arange(size - 1, size - s - 1, -1)] / root[:, _np.newaxis]
    x[:, 0] = 1.0

    if _np.abs(evalues[size - s] - evalues[size - s - 1]) < 1e-10:
        raise ValueError('The requested dimension splits a degenerate eigenspace.')

    s = x.shape[1]
    coordinates = x[:, 1:]
    center = _np.mean(coordinates, axis=0)
    scale = max(1.0, float(_npl.norm(coordinates, ord=2)))

    vertices = [_np.argmax(_np.sum((coordinates - center)**2.0, axis=1))]

    for _ in range(1, s):

        v = len(vertices)

        differences = coordinates - coordinates[vertices[0]]
        directions = differences[_np.asarray(vertices[1:], dtype=int)]

        if v == 1:
            residuals = differences
        else:

            _, singular, right = _npl.svd(directions, full_matrices=False)
            rank = _np.sum(singular > (1e-12 * scale))

            if rank != (v - 1):  # pragma: no cover
                raise ValueError('The metastable simplex is rank deficient.')

            residuals = differences - _np.dot(_np.dot(differences, _np.transpose(right[:rank])), right[:rank])

        distances = _np.sum(residuals**2.0, axis=1)
        distances[vertices] = -1.0
        candidate = _np.argmax(distances)

        if distances[candidate] <= (1e-12 * scale)**2.0:  # pragma: no cover
            raise ValueError('The requested number of simplex vertices could not be identified.')

        vertices.append(candidate)

    if _npl.cond(x[vertices, :]) > 1e12:  # pragma: no cover
        raise ValueError('The metastable simplex is ill-conditioned.')

    transform = _spl.solve(x[vertices, :], _np.eye(s), assume_a='gen')

    if not robust:

        coordinates = _np.dot(x, transform)

        if not _np.all(_np.isfinite(coordinates)):  # pragma: no cover
            raise ValueError('Non-finite metastable coordinates have been detected.')

        groups = _np.argmax(coordinates, axis=1)
        memberships = _np.eye(s, dtype=float)[groups]

    else:

        uniform = _np.zeros_like(transform)
        uniform[0, :] = 1.0 / s

        minimum = _np.min(_np.dot(x, transform))

        if minimum < 0.0:
            factor = min(1.0, ((1.0 / s) - 1e-8) / ((1.0 / s) - minimum))
            transform = factor * transform + (1.0 - factor) * uniform

        x0 = _np.ravel(transform)

        equation = _np.kron(_np.eye(s), _np.ones((1, s)))
        inequality = _np.kron(x, _np.eye(s))

        target = _np.zeros(s)
        target[0] = 1.0

        constraints = (
            _spo.LinearConstraint(equation, target, target),
            _spo.LinearConstraint(inequality, 0.0, _np.inf)
        )

        # noinspection PyTypeChecker
        result = _spo.minimize(
            _objective, x0,
            args=(x, pi, s),
            jac=_jacobian,
            constraints=constraints,
            method='SLSQP',
            options={'ftol': 1e-12, 'maxiter': 1000, 'disp': False}
        )

        memberships = _memberships(result.x, x, s)

        if not result.success:  # pragma: no cover
            raise ValueError('The PCCA+ membership optimization did not converge.')

        if (not _np.all(_np.isfinite(memberships))) or (_np.min(memberships) < -_c.ETOL) or (not _np.allclose(_np.sum(memberships, axis=1), 1.0, atol=0.0, rtol=_c.ETOL)):  # pragma: no cover
            raise ValueError('The PCCA+ membership optimization did not converge.')

        memberships = _np.maximum(memberships, 0.0)
        memberships = normalize_matrix(memberships)

    if (not _np.all(_np.isfinite(memberships))) or (_np.min(memberships) < 0.0):  # pragma: no cover
        raise ValueError('Non-finite or negative membership values have been detected.')

    if not _np.allclose(_np.sum(memberships, axis=1), 1.0, atol=0.0, rtol=_c.FTOL):  # pragma: no cover
        raise ValueError('The membership matrix is not row-stochastic.')

    masses = _np.dot(pi, memberships)

    if (not _np.all(_np.isfinite(masses))) or _np.any(masses <= 0.0):  # pragma: no cover
        raise ValueError('At least one macrostate has non-finite or non-positive stationary probability mass.')

    groups = _np.argmax(memberships, axis=1)
    s = memberships.shape[1]

    if len(_np.unique(groups)) != s:  # pragma: no cover
        raise ValueError('A metastable macrostate has no assigned microstates.')

    order = sorted(range(s), key=lambda k: int(_np.flatnonzero(groups == k)[0]))
    memberships = memberships[:, order]
    groups = _np.argmax(memberships, axis=1)

    partition = [_np.flatnonzero(groups == k).tolist() for k in range(s)]

    if any(len(block) == 0 for block in partition):  # pragma: no cover
        raise ValueError('A metastable macrostate has no assigned microstates.')

    return memberships, partition


def reversible_laplacian_eigenvalues(p: _ct.tarray, pi: _ct.tarray, signless: bool = False) -> _ct.tarray:

    size = p.shape[0]

    a = p.copy()
    _np.fill_diagonal(a, 0.0)

    diagonal = _np.sum(a, axis=1)

    if signless:
        diagonal += 2.0 * _np.diag(p)
    else:
        a *= -1.0

    _np.fill_diagonal(a, diagonal)

    w = _np.sqrt(pi)
    a *= w[:, _np.newaxis]
    a /= w[_np.newaxis, :]

    a = 0.5 * (a + _np.transpose(a))
    scale = float(_np.max(_np.abs(a)))
    a /= scale

    count = size if signless else size - 1
    evalues = _npl.eigvalsh(a)[-count:] * scale
    threshold = (_c.EPS * scale) / 1e-8

    if evalues[0] <= threshold:

        support = p > 0.0

        if _np.array_equal(support, _np.transpose(support)):

            rows, columns = _np.where(_np.triu(support, k=1))
            loops = _np.flatnonzero(_np.diag(p)) if signless else _np.empty(0, dtype=int)

            weights = _np.concatenate((_np.maximum(p[rows, columns], p[columns, rows]), 2.0 * p[loops, loops]))
            order = _np.argsort(-weights, kind='stable')
            indices = _np.empty_like(order)
            indices[order] = _np.arange(order.size)

            b = _np.zeros((order.size, size), dtype=float)
            b[indices[:rows.size], rows] = _np.sqrt(p[rows, columns])

            sign = 1.0 if signless else -1.0
            b[indices[:rows.size], columns] = sign * _np.sqrt(p[columns, rows])

            if loops.size > 0:
                b[indices[rows.size:], loops] = _np.sqrt(2.0 * p[loops, loops])

            matrix = b if b.shape[0] >= b.shape[1] else _np.transpose(b)
            gejsv = _spl.get_lapack_funcs('gejsv', (matrix,))
            svalues, _, _, work, _, info = gejsv(matrix, joba=0, jobu=3, jobv=3, jobr=0, jobp=0)

            if (info == 0) and (work[1] > 0.0):
                svalues *= work[0] / work[1]
            else:  # pragma: no cover
                svalues = _npl.svd(b, compute_uv=False)

            svalues = _np.pad(svalues, (0, max(0, count - svalues.size)))
            evalues = _np.sort(svalues[:count] ** 2.0)

    return evalues


# noinspection PyBroadException
def spectral_amplitudes(p: _ct.tarray, evalues: _ct.tarray, left: _ct.tarray, right: _ct.tarray) -> _ct.oarray:  # pylint: disable=too-many-return-statements

    try:
        values, vectors = _npl.eig(p)
    except Exception:  # pragma: no cover
        return None

    if (not _np.all(_np.isfinite(values))) or (not _np.all(_np.isfinite(vectors))):  # pragma: no cover
        return None

    distances = _np.abs(evalues[:, _np.newaxis] - values[_np.newaxis, :])

    if not _np.all(_np.isfinite(distances)):  # pragma: no cover
        return None

    scale = max(1.0, _npl.norm(p, ord=_np.inf))

    rows, columns = _spo.linear_sum_assignment(distances)

    if _np.any(distances[rows, columns] > (_c.FTOL * scale)):  # pragma: no cover
        return None

    vectors = vectors[:, columns]
    residual = _npl.norm(_np.dot(p, vectors) - vectors * evalues, ord=_np.inf)

    if (not _np.isfinite(residual)) or (residual > (_npl.norm(vectors, ord=_np.inf) * _c.FTOL * scale)):  # pragma: no cover
        return None

    try:
        condition = _npl.cond(vectors)
    except Exception:  # pragma: no cover
        return None

    if (not _np.isfinite(condition)) or ((condition * _c.EPS) > _c.ETOL):  # pragma: no cover
        return None

    try:
        coefficients = _npl.solve(vectors, right)
    except Exception:  # pragma: no cover
        return None

    if not _np.all(_np.isfinite(coefficients)):  # pragma: no cover
        return None

    amplitudes = _np.dot(left, vectors) * coefficients

    if not _np.all(_np.isfinite(amplitudes)):  # pragma: no cover
        return None

    amplitudes = amplitudes.astype(complex, copy=False)

    return amplitudes


# STATISTICAL ALGORITHMS

def clean_variance(variance: _ct.tarray) -> _ct.tarray:

    variance = _np.where(variance < -_c.FTOL, _np.nan, _np.maximum(variance, 0.0))

    return variance


def count_emissions(states: _ct.tlist_int, symbols: _ct.tlist_int, n: int, k: int) -> _ct.tarray:

    state_indices = _np.asarray(states, dtype=int)
    symbol_indices = _np.asarray(symbols, dtype=int)

    counts = _np.zeros((n, k), dtype=float)
    _np.add.at(counts, (state_indices, symbol_indices), 1.0)

    return counts


def count_transitions(sequence: _ct.tlist_int | _ct.tarray, size: int, lag: int, overlapping: bool, as_float: bool) -> _ct.tarray:

    sequence = _np.asarray(sequence, dtype=int)

    step = 1 if overlapping else lag
    origins = sequence[:-lag:step]
    destinations = sequence[lag::step]

    counts = _np.bincount(origins * size + destinations, minlength=size * size).reshape(size, size)

    if as_float:
        counts = counts.astype(float)

    return counts


def information_criterion(criterion: str, log_probability: float, parameters: int, observations: int) -> float:

    if criterion == 'aic':
        ic = float(2.0 * (parameters - log_probability))
    else:
        ic = float(parameters * _np.log(observations) - (2.0 * log_probability))

    return ic


def pearson_statistic(counts: _ct.tarray) -> _ct.ttup_any:

    counts = counts[_np.sum(counts, axis=1) > 0, :]
    counts = counts[:, _np.sum(counts, axis=0) > 0]

    r, c = counts.shape

    if (r < 2) or (c < 2):
        return 0.0, 0

    row_totals = _np.sum(counts, axis=1)
    column_totals = _np.sum(counts, axis=0)
    expected = _np.outer(row_totals, column_totals) / _np.sum(counts)

    statistic = float(_np.sum((counts - expected)**2.0 / expected))
    dof = (r - 1) * (c - 1)

    return statistic, dof


def randomized_quantile_residuals(probabilities_log: _ct.tarray, observations: _ct.tlist_int, rng: _ct.trand) -> _ct.tarray:

    size = len(observations)
    residuals = _np.zeros(size, dtype=float)

    values = rng.random_sample(size)
    values = _np.clip(values, _np.nextafter(0.0, 1.0), _np.nextafter(1.0, 0.0))

    for i, observation in enumerate(observations):

        observed_log = probabilities_log[i, observation]

        if _np.isneginf(observed_log):
            raise ValueError('The sequence contains observations with zero predictive probability.')

        lower_log = _spc.logsumexp(probabilities_log[i, :observation])
        upper_log = _spc.logsumexp(probabilities_log[i, observation + 1:])

        value_log = _np.logaddexp(lower_log, observed_log + _np.log(values[i]))
        complement_log = _np.logaddexp(upper_log, observed_log + _np.log1p(-values[i]))

        if value_log <= complement_log:
            residuals[i] = _spc.ndtri_exp(value_log)  # pylint: disable=no-member
        else:
            residuals[i] = -_spc.ndtri_exp(complement_log)  # pylint: disable=no-member

    return residuals
