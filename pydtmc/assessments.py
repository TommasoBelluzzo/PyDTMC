# -*- coding: utf-8 -*-

from __future__ import annotations

__all__ = [
    'assess_change_point',
    'assess_hidden_states',
    'assess_homogeneity',
    'assess_independence',
    'assess_markov_property',
    'assess_multistep_consistency',
    'assess_order',
    'assess_stationarity',
    'assess_theoretical_compatibility',
    'assess_time_homogeneity',
    'assess_transition_covariance',
    'assess_vamp_score'
]


###########
# IMPORTS #
###########

# Standard

import inspect as _ins
import itertools as _it
import math as _mt

# Libraries

import numpy as _np
import numpy.linalg as _npl
import scipy.special as _spc
import scipy.stats as _sps

# Internal

from . import _constants as _c
from . import _custom_types as _ct
from . import _fitting as _ft
from . import _numerical as _n
from . import _utilities as _u
from . import _validation as _v

from .hidden_markov_model import (
    HiddenMarkovModel as _HiddenMarkovModel
)


#############
# FUNCTIONS #
#############

def assess_change_point(possible_states: _ct.tlist_str, states: _ct.tseq, significance: float = 0.05, simulations: int = 1000, seed: _ct.oint = None) -> _ct.tass_cp:

    r"""
    | The function assesses whether the transition probabilities of the given sequence change at a single unknown point:
    | :math:`H_0: P_{ij}^{(1)} = P_{ij}^{(2)}` for every pair of states :math:`i,j`

    | **Notes:**

    - The assessment uses the maximum likelihood-ratio (G) statistic, with p-values estimated through Monte Carlo simulation.
    - The change point identifies the first transition of the second regime, using zero-based indexing, and is returned only when the null hypothesis is rejected.
    - The returned tuple contains the detected change-point index, the p-value, and the likelihood-ratio test statistic.
    - If an observed state has no outgoing transitions, then :py:obj:`None` and *NaN* are returned for the change-point index and p-value, respectively.

    | **References:**

    - The methodology is described in `Detecting change-points in Markov chains (Polansky, 2007) <https://doi.org/10.1016/j.csda.2006.11.040>`_.

    :param possible_states: the possible states of the process.
    :param states: the observed sequence of states.
    :param significance: the significance level used to determine whether to reject the null hypothesis.
    :param simulations: the number of Monte Carlo simulations.
    :param seed: a seed to be used as RNG initializer for reproducibility purposes.
    :raises ValidationError: if any input argument is not compliant.
    """

    def _log_likelihood(ll_counts):

        ll_totals = _np.sum(ll_counts, axis=1)
        ll_positive = ll_counts > 0

        if not _np.any(ll_positive):  # pragma: no cover
            return 0.0

        ll_probabilities = ll_counts / _np.maximum(ll_totals[:, _np.newaxis], 1)
        ll = float(_np.sum(ll_counts[ll_positive] * _np.log(ll_probabilities[ll_positive])))

        return ll

    def _change_point_statistic(cps_n, cps_sequence):

        cps_counts = _n.count_transitions(cps_sequence, cps_n, 1, True, False)
        cps_pooled_likelihood = _log_likelihood(cps_counts)

        cps_first = _np.zeros((cps_n, cps_n), dtype=int)
        cps_second = _np.copy(cps_counts)

        cps_best_statistic, cps_best_change_point = 0.0, 1

        for t in range(1, len(cps_sequence) - 1):

            cps_i, cps_j = cps_sequence[t - 1], cps_sequence[t]

            cps_first[cps_i, cps_j] += 1
            cps_second[cps_i, cps_j] -= 1

            cps_likelihood = _log_likelihood(cps_first) + _log_likelihood(cps_second)
            cps_statistic = max(0.0, 2.0 * (cps_likelihood - cps_pooled_likelihood))

            if cps_statistic > cps_best_statistic:
                cps_best_statistic = cps_statistic
                cps_best_change_point = t

        best_statistic = float(cps_best_statistic)

        return best_statistic, cps_best_change_point, cps_counts

    try:

        rng = _u.create_rng(seed)
        possible_states = _v.validate_labels_input(possible_states)
        states = _v.validate_sequence(states, possible_states, 3)
        significance = _v.validate_float(significance, lower_limit=(0.0, True), upper_limit=(0.2, False))
        simulations = _v.validate_integer(simulations, lower_limit=(10, False))

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    n, length = len(possible_states), len(states)

    statistic, change_point, transitions = _change_point_statistic(n, states)

    total_transitions = _np.sum(transitions, axis=1)
    observed_states = _np.unique(states)

    if _np.any(total_transitions[observed_states] == 0):
        return None, float('nan'), statistic

    probabilities = _np.zeros((n, n), dtype=float)

    active_transitions = total_transitions > 0
    probabilities[active_transitions, :] = transitions[active_transitions, :] / total_transitions[active_transitions, _np.newaxis]

    exceedances = 0

    for _ in range(simulations):

        simulated_sequence = _np.empty(length, dtype=int)
        simulated_sequence[0] = states[0]

        for i in range(1, length):
            simulated_sequence[i] = rng.choice(n, p=probabilities[simulated_sequence[i - 1], :])

        simulated_statistic, _, _ = _change_point_statistic(n, simulated_sequence)

        if simulated_statistic >= statistic:
            exceedances += 1

    p_value = float((exceedances + 1) / (simulations + 1))
    change_point = change_point if p_value < significance else None

    return change_point, p_value, statistic


# noinspection PyBroadException
def assess_hidden_states(possible_symbols: _ct.tlist_str, symbols: _ct.tseq, maximum_hidden_states: int = 5, criterion: str = 'bic', restarts: int = 5, seed: _ct.oint = None) -> _ct.tass_cnt:

    r"""
    | The function assesses the preferred number of hidden states for an observed sequence of emitted symbols using the selected information criterion.

    | **Notes:**

    - Candidate numbers of hidden states range from 2 through *maximum_hidden_states*, inclusive, with at least two candidates required.
    - Each candidate is fitted using Baum-Welch estimation with independently randomized initial transition and emission matrices.
    - The initial hidden-state distribution is uniform and fixed throughout estimation.
    - The lowest information criterion score across the successful fitting attempts is retained for each candidate.
    - The number of hidden states with the lowest score is selected; ties are resolved in favor of fewer hidden states.
    - The returned tuple contains the selected number of hidden states and a dictionary mapping each candidate to its information criterion score.

    | **References:**

    - The use of information criteria for hidden-state number selection is discussed in `Selecting the Number of States in Hidden Markov Models: Pragmatic Solutions Illustrated Using Animal Movement (Pohle et al., 2017) <https://doi.org/10.1007/s13253-017-0283-8>`_.

    :param possible_symbols: the possible emitted symbols of the process.
    :param symbols: the observed sequence of emitted symbols.
    :param maximum_hidden_states: the maximum number of hidden states to assess.
    :param criterion:
     - **aic** for the Akaike information criterion;
     - **bic** for the Bayesian information criterion.
    :param restarts: the number of randomized fitting attempts per candidate.
    :param seed: a seed to be used as RNG initializer for reproducibility purposes.
    :raises ValidationError: if any input argument is not compliant.
    :raises ValueError: if no candidate model can be fitted successfully.
    """

    try:

        rng = _u.create_rng(seed)
        possible_symbols = _v.validate_labels_input(possible_symbols)
        symbols = _v.validate_sequence(symbols, possible_symbols, 2)
        maximum_hidden_states = _v.validate_integer(maximum_hidden_states, lower_limit=(3, False))
        restarts = _v.validate_integer(restarts, lower_limit=(1, False))
        criterion = _v.validate_enumerator(criterion, ['aic', 'bic'])

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    k = len(possible_symbols)

    scores = {}

    for n in range(2, maximum_hidden_states + 1):

        initial_distribution = _np.full(n, 1.0 / n)
        best_score = float('inf')

        for _ in range(restarts):

            p_guess = rng.dirichlet(_np.ones(n), size=n)
            e_guess = rng.dirichlet(_np.ones(k), size=n)

            try:
                p, e = _ft.hmm_fit('bw', p_guess, e_guess, initial_distribution, [symbols], 0.0, 500)
            except Exception:
                continue

            hmm = _HiddenMarkovModel(p, e)

            score = hmm.information_criterion(criterion, symbols, initial_distribution)
            best_score = min(best_score, score)

        scores[n] = float(best_score)

    if all(not _np.isfinite(score) for score in scores.values()):  # pragma: no cover
        raise ValueError('The fitting algorithm failed for all candidate numbers of hidden states.')

    selected_states = min(scores, key=scores.get)

    return selected_states, scores


def assess_homogeneity(possible_states: _ct.tlist_str, state_sequences: _ct.tseqs, significance: float = 0.05) -> _ct.tass_stat:

    r"""
    | The function assesses whether the given observed sequences share the same transition probabilities:
    | :math:`H_0: P_{ij}^{(s)} = P_{ij}` for every sequence :math:`s` and pair of states :math:`i,j`

    | **Notes:**

    - The assessment requires at least 2 observed sequences.
    - The assessment uses a likelihood-ratio (G) test, comparing transition frequencies across the sequences.
    - The returned tuple contains the null-hypothesis rejection decision, the p-value, and a dictionary containing the test statistic and degrees of freedom under the keys **statistic** and **dof**, respectively.
    - If the test has 0 degrees of freedom, then :py:obj:`None` and *NaN* are returned for the rejection decision and p-value, respectively.

    | **References:**

    - The statistical foundations of the assessment are described in `Statistical Inference about Markov Chains (Anderson & Goodman, 1957) <https://doi.org/10.1214/aoms/1177707039>`_.

    :param possible_states: the possible states of the processes.
    :param state_sequences: the observed sequences of states.
    :param significance: the significance level used to determine whether to reject the null hypothesis.
    :raises ValidationError: if any input argument is not compliant.
    """

    try:

        possible_states = _v.validate_labels_input(possible_states)
        state_sequences = _v.validate_sequences(state_sequences, possible_states, 2, 2)
        significance = _v.validate_float(significance, lower_limit=(0.0, True), upper_limit=(0.2, False))

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    n = len(possible_states)

    fs, f_pooled = [], _np.zeros((n, n), dtype=float)

    for states in state_sequences:

        f = _n.count_transitions(states, n, 1, True, True)

        fs.append(f)
        f_pooled += f

    statistic, dof = 0.0, 0

    for i in range(n):

        f_pooled_i = _np.sum(f_pooled[i, :])

        if f_pooled_i == 0.0:  # pragma: no cover
            continue

        active_sequences = 0

        for f in fs:

            f_i = _np.sum(f[i, :])

            if f_i == 0.0:
                continue

            active_sequences += 1

            for j in range(n):

                f_ij = f[i, j]
                f_pooled_ij = f_pooled[i, j]

                if f_ij > 0.0:
                    statistic += f_ij * _np.log((f_pooled_i * f_ij) / (f_i * f_pooled_ij))

        active_destinations = int(_np.count_nonzero(f_pooled[i, :]))
        dof += (active_sequences - 1) * (active_destinations - 1)

    statistic = float(statistic * 2.0)

    if dof == 0:  # pragma: no cover
        return None, float('nan'), {'statistic': statistic, 'dof': dof}

    p_value = float(_sps.chi2.sf(statistic, dof))
    rejection = p_value < significance

    return rejection, p_value, {'statistic': statistic, 'dof': dof}


def assess_independence(possible_states: _ct.tlist_str, states: _ct.tseq, method: str = 'asymptotic', significance: float = 0.05, simulations: int = 1000, seed: _ct.oint = None) -> _ct.tass_stat:

    r"""
    | The function assesses whether consecutive observations of the given sequence are independent:
    | :math:`H_0: \mathbb{P}(X_{t+1}=j \mid X_t=i) = \mathbb{P}(X_{t+1}=j)`

    | **Notes:**

    - Both methods use Pearson's chi-squared statistic.
    - The simulation method estimates the p-value by permuting the observations after the initial state, preserving their frequencies under the independence hypothesis.
    - The returned tuple contains the null-hypothesis rejection decision, the p-value, and a dictionary containing the test statistic and degrees of freedom under the keys **statistic** and **dof**, respectively.
    - If the test has 0 degrees of freedom, then :py:obj:`None` and *NaN* are returned for the rejection decision and p-value, respectively.

    | **References:**

    - The statistical foundations of the assessment are described in `Statistical Inference about Markov Chains (Anderson & Goodman, 1957) <https://doi.org/10.1214/aoms/1177707039>`_.

    :param possible_states: the possible states of the process.
    :param states: the observed sequence of states.
    :param method:
     - **asymptotic** for p-values computed from the asymptotic chi-squared distribution;
     - **simulation** for p-values estimated through Monte Carlo permutations under the independence hypothesis.
    :param significance: the significance level used to determine whether to reject the null hypothesis.
    :param simulations: the number of Monte Carlo simulations (*used only with the simulation method*).
    :param seed: a seed to be used as RNG initializer for reproducibility purposes.
    :raises ValidationError: if any input argument is not compliant.
    """

    def _pearson_statistic(ps_n, ps_sequence):

        ps_counts = _n.count_transitions(ps_sequence, ps_n, 1, True, False)
        ps_counts = ps_counts[_np.sum(ps_counts, axis=1) > 0, :]
        ps_counts = ps_counts[:, _np.sum(ps_counts, axis=0) > 0]

        ps_r, ps_c = ps_counts.shape

        if (ps_r < 2) or (ps_c < 2):
            return 0.0, 0

        ps_row_totals = _np.sum(ps_counts, axis=1)
        ps_column_totals = _np.sum(ps_counts, axis=0)
        ps_expected = _np.outer(ps_row_totals, ps_column_totals) / _np.sum(ps_counts)

        ps_statistic = float(_np.sum((ps_counts - ps_expected)**2.0 / ps_expected))
        ps_dof = (ps_r - 1) * (ps_c - 1)

        return ps_statistic, ps_dof

    try:

        rng = _u.create_rng(seed)
        possible_states = _v.validate_labels_input(possible_states)
        states = _v.validate_sequence(states, possible_states, 2)
        method = _v.validate_enumerator(method, ['asymptotic', 'simulation'])
        significance = _v.validate_float(significance, lower_limit=(0.0, True), upper_limit=(0.2, False))
        simulations = _v.validate_integer(simulations, lower_limit=(10, False))

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    n, length = len(possible_states), len(states)
    statistic, dof = _pearson_statistic(n, states)

    if dof == 0:  # pragma: no cover
        return None, float('nan'), {'statistic': statistic, 'dof': dof}

    if method == 'asymptotic':
        p_value = float(_sps.chi2.sf(statistic, dof))
    else:

        exceedances = 0

        for _ in range(simulations):

            simulated_sequence = _np.empty(length, dtype=int)
            simulated_sequence[0] = states[0]
            simulated_sequence[1:] = rng.permutation(states[1:])

            simulated_statistic, _ = _pearson_statistic(n, simulated_sequence)

            if simulated_statistic >= statistic:
                exceedances += 1

        p_value = (exceedances + 1) / (simulations + 1)

    p_value = float(p_value)
    rejection = p_value < significance

    return rejection, p_value, {'statistic': statistic, 'dof': dof}


def assess_markov_property(possible_states: _ct.tlist_str, states: _ct.tseq, method: str = 'asymptotic', significance: float = 0.05, simulations: int = 1000, seed: _ct.oint = None) -> _ct.tass_stat:

    r"""
    | The function assesses whether the given sequence is compatible with a first-order Markov process:
    | :math:`H_0: \mathbb{P}(X_{t+1}=k \mid X_t=j, X_{t-1}=i) = \mathbb{P}(X_{t+1}=k \mid X_t=j)`

    | **Notes:**

    - Both methods use Pearson's chi-squared statistic.
    - The returned tuple contains the null-hypothesis rejection decision, the p-value, and a dictionary containing the test statistic and degrees of freedom under the keys **statistic** and **dof**, respectively.
    - If the test has 0 degrees of freedom, then :py:obj:`None` and *NaN* are returned for the rejection decision and p-value, respectively.
    - The simulation method also returns an undefined result if an observed state has no outgoing transitions.

    | **References:**

    - The statistical foundations of the assessment are described in `Statistical Inference about Markov Chains (Anderson & Goodman, 1957) <https://doi.org/10.1214/aoms/1177707039>`_.

    :param possible_states: the possible states of the process.
    :param states: the observed sequence of states.
    :param method:
     - **asymptotic** for p-values computed from the asymptotic chi-squared distribution;
     - **simulation** for p-values estimated through Monte Carlo simulation under a fitted first-order Markov model.
    :param significance: the significance level used to determine whether to reject the null hypothesis.
    :param simulations: the number of Monte Carlo simulations (*used only with the simulation method*).
    :param seed: a seed to be used as RNG initializer for reproducibility purposes.
    :raises ValidationError: if any input argument is not compliant.
    """

    def _pearson_statistic(ps_n, ps_sequence):

        counts = _np.zeros((ps_n, ps_n, ps_n), dtype=int)
        _np.add.at(counts, (ps_sequence[:-2], ps_sequence[1:-1], ps_sequence[2:]), 1)

        ps_statistic, ps_dof = 0.0, 0

        for state in range(ps_n):

            ct = counts[:, state, :]
            ct = ct[_np.sum(ct, axis=1) > 0, :]
            ct = ct[:, _np.sum(ct, axis=0) > 0]

            r, c = ct.shape[0], ct.shape[1]

            if r < 2 or c < 2:
                continue

            row_totals = _np.sum(ct, axis=1)
            column_totals = _np.sum(ct, axis=0)

            expected = _np.outer(row_totals, column_totals) / _np.sum(ct)

            ps_statistic += float(_np.sum((ct - expected)**2.0 / expected))
            ps_dof += (r - 1) * (c - 1)

        ps_statistic = float(ps_statistic)

        return ps_statistic, ps_dof

    try:

        rng = _u.create_rng(seed)
        possible_states = _v.validate_labels_input(possible_states)
        states = _v.validate_sequence(states, possible_states, 2)
        method = _v.validate_enumerator(method, ['asymptotic', 'simulation'])
        significance = _v.validate_float(significance, lower_limit=(0.0, True), upper_limit=(0.2, False))
        simulations = _v.validate_integer(simulations, lower_limit=(10, False))

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    n, length = len(possible_states), len(states)
    statistic, dof = _pearson_statistic(n, states)

    if dof == 0:  # pragma: no cover
        return None, float('nan'), {'statistic': statistic, 'dof': dof}

    if method == 'asymptotic':
        p_value = float(_sps.chi2.sf(statistic, dof))
    else:

        counts = _n.count_transitions(states, n, 1, True, False)
        total_transitions = _np.sum(counts, axis=1)

        if _np.any(total_transitions[_np.unique(states)] == 0):
            return None, float('nan'), {'statistic': statistic, 'dof': dof}

        active = total_transitions > 0

        probabilities = _np.zeros((n, n), dtype=float)
        probabilities[active, :] = counts[active, :] / total_transitions[active, _np.newaxis]

        probabilities_cs = _np.cumsum(probabilities, axis=1)
        probabilities_cs[active, :] /= probabilities_cs[active, -1, _np.newaxis]

        exceedances = 0

        for _ in range(simulations):

            simulated_sequence = _np.empty(length, dtype=int)
            simulated_sequence[0] = states[0]

            draws = rng.random_sample(length - 1)

            for i, draw in enumerate(draws, 1):
                simulated_sequence[i] = _np.searchsorted(probabilities_cs[simulated_sequence[i - 1], :], draw, side='right')

            simulated_statistic, _ = _pearson_statistic(n, simulated_sequence)

            if simulated_statistic >= statistic:
                exceedances += 1

        p_value = (exceedances + 1) / (simulations + 1)

    p_value = float(p_value)
    rejection = p_value < significance

    return rejection, p_value, {'statistic': statistic, 'dof': dof}


def assess_multistep_consistency(possible_states: _ct.tlist_str, states: _ct.tseq, maximum_lag: int = 5, overlapping: bool = True, significance: float = 0.05, simulations: int = 1000, seed: _ct.oint = None) -> _ct.tass_msc:

    r"""
    | The function assesses whether the multistep transition probabilities of the given sequence are consistent with the Chapman-Kolmogorov equation:
    | :math:`H_0: P(k) = P(1)^k` for each lag :math:`k = 2, \ldots, \text{maximum_lag}`.

    | **Notes:**

    - Overlapping observation pairs advance by one step, whereas non-overlapping pairs advance by the lag.
    - The assessment uses a likelihood-ratio (G) statistic, with p-values estimated through Monte Carlo simulation under a fitted first-order Markov model and the transition matrix re-estimated from each simulated sequence.
    - The p-values are adjusted for multiple testing using the Holm-Bonferroni method.
    - The returned dictionary maps each lag to a tuple containing the null-hypothesis rejection decision, the adjusted p-value, and a dictionary containing the test statistic and unadjusted p-value under the keys **statistic** and **p_value_raw**, respectively.
    - If the predicted transitions at a given lag are deterministic for all observed origin states, then :py:obj:`None` and *NaN* are returned for the rejection decision and both p-values, respectively.
    - If an observed state has no outgoing transitions, all assessments return undefined results.
    - If a finite test statistic cannot be computed for the observed sequence or any simulated sequence at a given lag, the corresponding assessment returns an undefined result.
    - Non-rejection of the null hypothesis does not imply that the process satisfies the first-order Markov property.

    | **References:**

    - The statistical foundations of the assessment are described in `Statistical Inference about Markov Chains (Anderson & Goodman, 1957) <https://doi.org/10.1214/aoms/1177707039>`_.
    - The Holm-Bonferroni multiple-testing correction is described in `A Simple Sequentially Rejective Multiple Test Procedure (Holm, 1979) <https://www.jstor.org/stable/4615733>`_.

    :param possible_states: the possible states of the process.
    :param states: the observed sequence of states.
    :param maximum_lag: the largest lag between paired observations to investigate.
    :param overlapping: a boolean indicating whether to count overlapping lagged observations.
    :param significance: the significance level used to determine whether to reject the null hypotheses.
    :param simulations: the number of Monte Carlo simulations.
    :param seed: a seed to be used as RNG initializer for reproducibility purposes.
    :raises ValidationError: if any input argument is not compliant.
    """

    def _calculate_statistics(cs_observed, cs_n, cs_maximum_lag, cs_overlapping, cs_sequence, cs_p):

        cs_statistics = _np.zeros(cs_maximum_lag - 1)
        cs_informative = _np.ones(cs_maximum_lag - 1, dtype=bool)

        if _np.all(_np.count_nonzero(cs_p, axis=1) == 1):
            cs_informative.fill(False)
            return cs_statistics, cs_informative

        cs_power = cs_p
        cs_log_min = _np.log(_np.min(cs_p[cs_p > 0])) if cs_observed else 0.0

        with _np.errstate(divide='ignore'):
            cs_log_p = _np.log(cs_p)

        for cs_lag in range(2, cs_maximum_lag + 1):

            cs_counts = _n.count_transitions(cs_sequence, cs_n, cs_lag, cs_overlapping, False)
            cs_power = _n.normalize_matrix(_np.dot(cs_power, cs_p))

            cs_totals = _np.sum(cs_counts, axis=1, keepdims=True)
            cs_expected = cs_totals * cs_power
            cs_small = (cs_counts > 0) & (cs_power < _c.TINY)

            if not _np.any(cs_small):
                cs_statistic = _np.sum(_spc.kl_div(cs_counts, cs_expected))  # pylint: disable=no-member
            else:  # pragma: no cover

                cs_regular = ~cs_small
                cs_statistic = _np.sum(_spc.kl_div(cs_counts[cs_regular], cs_expected[cs_regular]))  # pylint: disable=no-member

                for cs_i in _np.flatnonzero(_np.any(cs_small, axis=1)):

                    cs_distribution = _np.copy(cs_log_p[cs_i, :])

                    for _ in range(1, cs_lag):
                        cs_distribution = _spc.logsumexp(cs_distribution[:, _np.newaxis] + cs_log_p, axis=0)

                    cs_mask = cs_small[cs_i, :]
                    cs_c = cs_counts[cs_i, cs_mask]
                    cs_log_e = _np.log(cs_totals[cs_i, 0]) + cs_distribution[cs_mask]

                    cs_statistic += _np.sum(cs_c * (_np.log(cs_c) - cs_log_e) - cs_c + _np.exp(cs_log_e))

            cs_statistic *= 2.0

            if not _np.isfinite(cs_statistic):  # pragma: no cover
                cs_statistics[cs_lag - 2] = _np.nan
                cs_informative[cs_lag - 2] = False
                continue

            cs_statistics[cs_lag - 2] = max(0.0, cs_statistic)

            if cs_observed:

                cs_active = cs_totals[:, 0] > 0
                cs_informative[cs_lag - 2] = _np.any(_np.count_nonzero(cs_power[cs_active, :], axis=1) > 1)

                if (not cs_informative[cs_lag - 2]) and ((cs_lag * cs_log_min) < _np.log(_c.TINY)):  # pragma: no cover

                    cs_support = cs_p > 0
                    cs_reachable = cs_support[cs_active, :]

                    for _ in range(1, cs_lag):
                        cs_reachable = cs_reachable @ cs_support

                    cs_informative[cs_lag - 2] = _np.any(_np.count_nonzero(cs_reachable, axis=1) > 1)

        return cs_statistics, cs_informative

    try:

        rng = _u.create_rng(seed)

        maximum_lag = _v.validate_integer(maximum_lag, lower_limit=(2, False))

        possible_states = _v.validate_labels_input(possible_states)
        states = _v.validate_sequence(states, possible_states, maximum_lag + 1)
        overlapping = _v.validate_boolean(overlapping)
        significance = _v.validate_float(significance, lower_limit=(0.0, True), upper_limit=(0.2, False))
        simulations = _v.validate_integer(simulations, lower_limit=(10, False))

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    observed_states, sequence = _np.unique(states, return_inverse=True)
    n, length = len(observed_states), len(sequence)
    lags = range(2, maximum_lag + 1)

    counts = _n.count_transitions(sequence, n, 1, overlapping, False)

    if _np.any(_np.sum(counts, axis=1) == 0):
        return {lag: (None, float('nan'), {'statistic': float('nan'), 'p_value_raw': float('nan')}) for lag in lags}

    p = _n.normalize_matrix(counts.astype(float))
    statistics, informative = _calculate_statistics(True, n, maximum_lag, overlapping, sequence, p)

    raw = _np.ones(maximum_lag - 1, dtype=float)

    if _np.any(informative):

        batch_size = max(1, min(64, (2**20) // max(length, n)))

        p_cs = _np.cumsum(p, axis=1)
        p_cs /= p_cs[:, -1, _np.newaxis]

        exceedances = _np.zeros(maximum_lag - 1, dtype=int)

        for start in range(0, simulations, batch_size):

            size = min(batch_size, simulations - start)
            draws = rng.random_sample((size, length - 1))

            simulated_sequences = _np.empty((size, length), dtype=int)
            simulated_sequences[:, 0] = sequence[0]

            if size == 1:  # pragma: no cover
                for i, draw in enumerate(draws[0, :], 1):
                    simulated_sequences[0, i] = _np.searchsorted(p_cs[simulated_sequences[0, i - 1], :], draw, side='right')
            else:
                for i in range(1, length):
                    simulated_sequences[:, i] = _np.sum(draws[:, i - 1, _np.newaxis] >= p_cs[simulated_sequences[:, i - 1], :], axis=1)

            for simulated_sequence in simulated_sequences:

                simulated_counts = _n.count_transitions(simulated_sequence, n, 1, overlapping, True)
                simulated_p = _n.normalize_matrix(simulated_counts, 'uniform')
                simulated_statistics, _ = _calculate_statistics(False, n, maximum_lag, overlapping, simulated_sequence, simulated_p)

                informative &= _np.isfinite(simulated_statistics)

                exceedances += (simulated_statistics >= statistics) | _np.isclose(simulated_statistics, statistics, rtol=1e-12, atol=1e-12)

        raw[informative] = (exceedances[informative] + 1) / (simulations + 1)

    order = _np.argsort(raw)
    adjusted = _np.empty_like(raw)
    adjusted[order] = _np.minimum(1.0, _np.maximum.accumulate(raw[order] * _np.arange(maximum_lag - 1, 0, -1)))

    results = {}

    for i, lag in enumerate(lags):

        statistic = float(statistics[i])

        if informative[i]:
            p_value = float(adjusted[i])
            results[lag] = (p_value < significance, p_value, {'statistic': statistic, 'p_value_raw': float(raw[i])})
        else:
            results[lag] = (None, float('nan'), {'statistic': statistic, 'p_value_raw': float('nan')})

    return results


def assess_order(possible_states: _ct.tlist_str, states: _ct.tseq, maximum_order: int = 3, criterion: str = 'bic') -> _ct.tass_cnt:

    r"""
    | The function assesses the preferred Markov order of the given sequence using maximum-likelihood estimation and the selected criterion.

    | **Notes:**

    - Candidate orders range from 0 through *maximum_order*, inclusive, where order 0 represents an independent process in which observations do not depend on preceding states.
    - All candidate orders are evaluated on the same observations, excluding the first *maximum_order* observations from the likelihood.
    - The number of free parameters for order :math:`m` is :math:`n^m(n-1)`, where :math:`n` is the number of possible states.
    - The order with the lowest score is selected; ties are resolved in favor of the lower order.
    - The returned tuple contains the selected order and a dictionary mapping each candidate order to its information criterion score.

    | **References:**

    - The use of information criteria for Markov order selection is described in `On Some Criteria for Estimating the Order of a Markov Chain (Katz, 1981) <https://doi.org/10.2307/1267787>`_.

    :param possible_states: the possible states of the process.
    :param states: the observed sequence of states.
    :param maximum_order: the maximum Markov order to assess.
    :param criterion:
     - **aic** for the Akaike information criterion;
     - **bic** for the Bayesian information criterion.
    :raises ValidationError: if any input argument is not compliant.
    """

    try:

        maximum_order = _v.validate_integer(maximum_order, lower_limit=(1, False))

        possible_states = _v.validate_labels_input(possible_states)
        states = _v.validate_sequence(states, possible_states, maximum_order + 2)
        criterion = _v.validate_enumerator(criterion, ['aic', 'bic'])

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    n, length = len(possible_states), len(states)
    observations = length - maximum_order

    penalty = 2.0 if criterion == 'aic' else _np.log(observations)

    scores = {}

    for order in range(maximum_order + 1):

        counts = {}

        for i in range(maximum_order, length):

            context = tuple(states[i - order:i]) if order > 0 else ()
            state = states[i]

            if context not in counts:
                counts[context] = _np.zeros(n, dtype=int)

            counts[context][state] += 1

        log_likelihood = 0.0

        for frequencies in counts.values():

            total = _np.sum(frequencies)
            positive = frequencies > 0

            log_likelihood += _np.sum(frequencies[positive] * _np.log(frequencies[positive] / total))

        parameters = n**order * (n - 1)

        scores[order] = float(-2.0 * log_likelihood + penalty * parameters)

    selected_order = min(scores, key=scores.get)

    return selected_order, scores


def assess_stationarity(mc: _ct.tmc, state_sequences: _ct.tseqs, significance: float = 0.05) -> _ct.tass_stat:

    r"""
    | The function assesses whether independent sequences of the given Markov chain are initialized according to its stationary distribution:
    | :math:`H_0: \mu = \pi`, where:

    - :math:`\mu` is the initial state distribution;
    - :math:`\pi` is the stationary distribution.

    | **Notes:**

    - The assessment requires a unique stationary distribution and at least 2 observed sequences, which are assumed to be statistically independent.
    - The assessment uses Pearson's chi-squared statistic, with exact p-values when computationally feasible and an asymptotic approximation when applicable.
    - Exact multinomial enumeration is limited to 100,000 configurations; the asymptotic approximation requires every positive expected count to be at least 10.
    - The returned tuple contains the null-hypothesis rejection decision, the p-value, and a dictionary containing the test statistic and degrees of freedom under the keys **statistic** and **dof**, respectively.

    | **References:**

    - Exact multinomial goodness-of-fit tests are discussed in `A Simple Algorithm for Exact Multinomial Tests (Resin, 2023) <https://doi.org/10.1080/10618600.2022.2102026>`_.

    :param mc: the theoretical Markov chain.
    :param state_sequences: the observed sequences of states.
    :param significance: the significance level used to determine whether to reject the null hypothesis.
    :raises ValidationError: if any input argument is not compliant.
    """

    def _exact_multinomial(em_count, em_probabilities, em_statistic):

        em_n = len(em_probabilities)
        em_expected = em_count * em_probabilities
        em_counts = _np.zeros(em_n, dtype=int)
        em_p_value = 0.0

        for separators in _it.combinations(range(em_count + em_n - 1), em_n - 1):

            em_counts[0] = separators[0]
            em_counts[1:-1] = _np.diff(separators) - 1
            em_counts[-1] = em_count + em_n - 2 - separators[-1]

            em_current = _np.sum((em_counts - em_expected)**2.0 / em_expected)

            if (em_current >= em_statistic) or _np.isclose(em_current, em_statistic, rtol=1e-12, atol=1e-12):
                em_p_value += float(_sps.multinomial.pmf(em_counts, em_count, em_probabilities))

        em_p_value = min(1.0, float(em_p_value))

        return em_p_value

    try:

        mc = _v.validate_markov_chain(mc)
        significance = _v.validate_float(significance, lower_limit=(0.0, True), upper_limit=(0.2, False))
        state_sequences = _v.validate_sequences(state_sequences, mc.states, 2, 1)

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    stationary_distributions = mc.pi

    if len(stationary_distributions) != 1:
        return None, float('nan'), {'statistic': float('nan'), 'dof': 0}

    initial_states = [sequence[0] for sequence in state_sequences]

    probabilities = stationary_distributions[0]

    positive_probabilities = probabilities > 0.0
    counts = _np.bincount(initial_states, minlength=mc.n)

    k = int(_np.count_nonzero(positive_probabilities))
    dof = k - 1

    if _np.any(counts[~positive_probabilities] > 0):
        return True, 0.0, {'statistic': float('inf'), 'dof': dof}

    lengths = len(state_sequences)
    probabilities = probabilities[positive_probabilities]
    counts = counts[positive_probabilities]
    expected = lengths * probabilities

    statistic = float(_np.sum((counts - expected)**2.0 / expected))

    if k == 1:
        p_value = 1.0
    elif k == 2:

        probability = float(probabilities[0])
        observed = int(counts[0])
        mean = lengths * probability

        if observed <= mean:
            lower = observed
            upper = int(_np.ceil((2.0 * mean) - observed - 1e-12))
        else:
            upper = observed
            lower = int(_np.floor((2.0 * mean) - observed + 1e-12))

        lower = max(-1, min(lengths, lower))
        upper = max(0, min(lengths + 1, upper))

        p_value = _sps.binom.cdf(lower, lengths, probability) + _sps.binom.sf(upper - 1, lengths, probability)

    else:

        configurations = _mt.comb(lengths + k - 1, k - 1)

        if configurations <= 100000:
            p_value = _exact_multinomial(lengths, probabilities, statistic)
        elif _np.all(expected >= 10.0):  # pragma: no cover
            p_value = _sps.chi2.sf(statistic, dof)
        else:  # pragma: no cover
            return None, float('nan'), {'statistic': statistic, 'dof': dof}

    p_value = float(_np.clip(p_value, 0.0, 1.0))
    rejection = p_value < significance

    return rejection, p_value, {'statistic': statistic, 'dof': dof}


def assess_theoretical_compatibility(mc: _ct.tmc, states: _ct.tseq, significance: float = 0.05) -> _ct.tass_stat:

    r"""
    | The function assesses whether the given sequence is compatible with the transition probabilities of the specified Markov chain:
    | :math:`H_0: \mathbb{P}(X_{t+1}=j \mid X_t=i) = P_{ij}` for every state pair :math:`i,j`

    | **Notes:**

    - The assessment uses a likelihood-ratio (G) test against the theoretical transition probabilities.
    - The returned tuple contains the null-hypothesis rejection decision, the p-value, and a dictionary containing the test statistic and degrees of freedom under the keys **statistic** and **dof**, respectively.
    - An observed transition with theoretical probability equal to 0 results in rejection with a p-value of 0.
    - If the test has 0 degrees of freedom, then :py:obj:`None` and *NaN* are returned for the rejection decision and p-value, respectively.

    | **References:**

    - The statistical foundations of the assessment are described in `Statistical Inference about Markov Chains (Anderson & Goodman, 1957) <https://doi.org/10.1214/aoms/1177707039>`_.

    :param mc: the Markov chain representing the theoretical process.
    :param states: the observed sequence of states.
    :param significance: the significance level used to determine whether to reject the null hypothesis.
    :raises ValidationError: if any input argument is not compliant.
    """

    try:

        mc = _v.validate_markov_chain(mc)
        states = _v.validate_sequence(states, mc.states, 2)
        significance = _v.validate_float(significance, lower_limit=(0.0, True), upper_limit=(0.2, False))

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    p, n = mc.p, mc.size

    f = _n.count_transitions(states, n, 1, True, False)

    if _np.any(f[p == 0.0] > 0):
        return True, 0.0, {'statistic': float('inf'), 'dof': float('nan')}

    statistic, dof = 0.0, 0

    for i in range(n):

        f_i = _np.sum(f[i, :])

        if f_i == 0:  # pragma: no cover
            continue

        dof += int(_np.count_nonzero(p[i, :]) - 1)

        for j in range(n):

            p_ij = p[i, j]
            f_ij = f[i, j]

            if p_ij > 0.0 and f_ij > 0:
                statistic += f_ij * (_np.log(f_ij / f_i) - _np.log(p_ij))

    statistic = float(statistic * 2.0)

    if dof == 0:  # pragma: no cover
        return None, float('nan'), {'statistic': statistic, 'dof': dof}

    p_value = float(_sps.chi2.sf(statistic, dof))
    rejection = p_value < significance

    return rejection, p_value, {'statistic': statistic, 'dof': dof}


def assess_time_homogeneity(possible_states: _ct.tlist_str, states: _ct.tseq, blocks: int = 2, significance: float = 0.05) -> _ct.tass_stat:

    r"""
    | The function assesses whether the transition probabilities of the given sequence remain constant across consecutive time blocks:
    | :math:`H_0: P_{ij}^{(b)} = P_{ij}` for every block :math:`b` and pair of states :math:`i,j`

    | **Notes:**

    - The assessment uses Pearson's chi-squared test on the transition frequencies of the blocks.
    - Time-homogeneity concerns transition probabilities and does not imply a stationary state distribution.
    - The returned tuple contains the null-hypothesis rejection decision, the p-value, and a dictionary containing the test statistic and degrees of freedom under the keys **statistic** and **dof**, respectively.
    - If the test has 0 degrees of freedom, then :py:obj:`None` and *NaN* are returned for the rejection decision and p-value, respectively.

    | **References:**

    - The statistical foundations of the assessment are described in `Statistical Inference about Markov Chains (Anderson & Goodman, 1957) <https://doi.org/10.1214/aoms/1177707039>`_.

    :param possible_states: the possible states of the process.
    :param states: the observed sequence of states.
    :param blocks: the number of consecutive blocks into which the observed transitions are divided.
    :param significance: the significance level used to determine whether to reject the null hypothesis.
    :raises ValidationError: if any input argument is not compliant.
    """

    try:

        blocks = _v.validate_integer(blocks, lower_limit=(2, False))

        possible_states = _v.validate_labels_input(possible_states)
        states = _v.validate_sequence(states, possible_states, blocks + 1)
        significance = _v.validate_float(significance, lower_limit=(0.0, True), upper_limit=(0.2, False))

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    n, length = len(possible_states), len(states)

    iterations = length - 1
    statistic, dof = 0.0, 0

    for state in range(n):

        ct = _np.zeros((blocks, n), dtype=float)

        for i in range(iterations):
            if states[i] == state:
                b = (i * blocks) // iterations
                f = states[i + 1]
                ct[b, f] += 1.0

        ct = ct[_np.sum(ct, axis=1) > 0.0, :]
        ct = ct[:, _np.sum(ct, axis=0) > 0.0]

        r, c = ct.shape

        if (r < 2) or (c < 2):
            continue

        expected = _np.outer(_np.sum(ct, axis=1), _np.sum(ct, axis=0)) / _np.sum(ct)

        statistic += _np.sum((ct - expected)**2.0 / expected)
        dof += (r - 1) * (c - 1)

    statistic = float(statistic)

    if dof == 0:  # pragma: no cover
        return None, float('nan'), {'statistic': statistic, 'dof': dof}

    p_value = float(_sps.chi2.sf(statistic, dof))
    rejection = p_value < significance

    return rejection, p_value, {'statistic': statistic, 'dof': dof}


def assess_transition_covariance(possible_states: _ct.tlist_str, state_sequences: _ct.tseqs_f, prior: _ct.omat = None, state: _ct.ostate = None, lag: int = 1, overlapping: bool = False) -> _ct.tarray:

    r"""
    | The function computes the posterior covariance of transition probabilities from one or more observed sequences of states.
    | Assuming independent Dirichlet priors for the rows of the transition matrix, the covariance for origin state :math:`i` is:
    | :math:`\operatorname{Cov}(P_{ij},P_{ik}) = \frac{m_{ij}(\delta_{jk} - m_{ik})}{a_i + 1}` where:

    - :math:`\alpha_{ij} = c_{ij} + \eta_{ij}` is the sum of the transition counts and the prior parameter;
    - :math:`a_i = \sum_j \alpha_{ij}` is the sum of the posterior parameters;
    - :math:`m_{ij} = \alpha_{ij}/a_i` is the posterior mean of :math:`P_{ij}`;
    - :math:`\delta_{jk}` is the Kronecker delta.

    | **Notes:**

    - Transition counts are accumulated independently across sequences, ignoring those whose length does not exceed the lag.
    - Overlapping observation pairs advance by one step, whereas non-overlapping pairs advance by the lag.
    - States with no observed outgoing transitions retain their prior covariance.
    - For lags greater than 1, overlapping pairs produce a composite-likelihood approximation that may underestimate posterior uncertainty.
    - The returned array has shape :math:`(n,n,n)`, with entries :math:`\operatorname{Cov}(P_{ij},P_{ik})`, where :math:`n` is the number of states.
    - If an origin state is specified, only its covariance matrix, of shape :math:`(n,n)`, is returned.

    :param possible_states: the possible states of the process.
    :param state_sequences: the observed sequence(s) of states.
    :param prior: a matrix of integer Dirichlet prior parameters greater than or equal to 1 (*if omitted, all entries are set to 1*).
    :param state: the origin state for which the covariance is computed (*if omitted, all states are considered*).
    :param lag: the lag between paired observations.
    :param overlapping: a boolean indicating whether to count overlapping lagged observations.
    :raises ValidationError: if any input argument is not compliant.
    """

    try:

        possible_states = _v.validate_labels_input(possible_states)
        state_sequences = _v.validate_sequences(state_sequences, possible_states, 1, 1)

        if prior is not None:
            prior = _v.validate_hyperparameter(prior, len(possible_states))

        if state is not None:
            state = _v.validate_label(state, possible_states)

        lag = _v.validate_integer(lag, lower_limit=(1, False), upper_limit=(max(map(len, state_sequences)), True))
        overlapping = _v.validate_boolean(overlapping)

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    n = len(possible_states)

    counts = _np.zeros((n, n), dtype=float)

    for states in state_sequences:
        counts += _n.count_transitions(states, n, lag, overlapping, True)

    parameters = counts + (1.0 if prior is None else prior)

    rows = range(n) if state is None else [state]
    covariances = _np.empty((len(rows), n, n), dtype=float)

    for i, row in enumerate(rows):

        posterior = parameters[row, :]
        scale = _np.max(posterior)
        posterior_scaled = posterior / scale

        total_scaled = _np.sum(posterior_scaled)
        posterior_means = posterior_scaled / total_scaled
        covariance_factor = (1.0 / scale) / (total_scaled + (1.0 / scale))

        covariance = -_np.outer(posterior_means, posterior_means)
        _np.fill_diagonal(covariance, 0.0)
        _np.fill_diagonal(covariance, -_np.sum(covariance, axis=1))

        covariances[i, :, :] = covariance * covariance_factor

    covariances = covariances if state is None else covariances[0]

    return covariances


def assess_vamp_score(method: str, possible_states: _ct.tlist_str, state_sequences: _ct.tseqs_f, lag: int = 1, center: bool = False) -> float:

    r"""
    | The function computes a Variational Approach for Markov Processes (VAMP) score from one or more observed sequences of states.
    | The score is computed from the singular values of the whitened time-lagged covariance matrix:
    | :math:`K = C_{00}^{-1/2} C_{01} C_{11}^{-1/2}`.

    | **Notes:**

    - The assessment uses one-hot encoding of the observed states.
    - Time-lagged observations are paired within each sequence independently.
    - Singular covariance matrices are handled by discarding eigenvalues below a numerical tolerance.
    - If **center** is :py:obj:`True`, the empirical means are subtracted independently from the initial and lagged features.
    - The **vamp1** score returns the sum of the singular values; the **vamp2** score returns the sum of their squares.

    | **References:**

    - The methodology is described in `Variational Approach for Learning Markov Processes from Time Series Data (Wu & Noé, 2020) <https://doi.org/10.1007/s00332-019-09567-y>`_.

    :param method: the scoring method.
    :param possible_states: the possible states of the process.
    :param state_sequences: the observed sequence(s) of states.
    :param lag: the positive integer time lag.
    :param center: a boolean indicating whether to center the feature vectors.
    :raises ValidationError: if any input argument is not compliant.
    :raises ValueError: if the observed sequences contain no valid time-lagged pairs.
    """

    def _inverse_sqrt(is_matrix):

        is_evalues, is_evectors = _npl.eigh(is_matrix)

        is_tolerance = _c.EPS * len(is_evalues) * max(1.0, _np.max(is_evalues))  # pylint: disable=no-member
        is_positive = is_evalues > is_tolerance

        if not _np.any(is_positive):
            return _np.zeros_like(is_matrix)

        is_vectors = is_evectors[:, is_positive]
        is_values = is_evalues[is_positive]**-0.5

        is_isqrt = _np.dot((is_vectors * is_values), _np.transpose(is_vectors))

        return is_isqrt

    try:

        method = _v.validate_enumerator(method, ['vamp1', 'vamp2'])
        possible_states = _v.validate_labels_input(possible_states)
        state_sequences = _v.validate_sequences(state_sequences, possible_states, 1, 1)
        lag = _v.validate_integer(lag, lower_limit=(1, False))
        center = _v.validate_boolean(center)

    except Exception as ex:  # pragma: no cover
        raise _u.create_validation_error(ex, _ins.trace()) from None

    n = len(possible_states)

    counts = _np.zeros((n, n), dtype=float)

    for states in state_sequences:
        counts += _n.count_transitions(states, n, lag, True, True)

    total_transitions = _np.sum(counts)

    if total_transitions == 0.0:  # pragma: no cover
        raise ValueError('The observed sequences do not contain any valid time-lagged pairs.')

    frequencies = counts / total_transitions

    mean_initial = _np.sum(frequencies, axis=1)
    mean_lagged = _np.sum(frequencies, axis=0)

    c00 = _np.diag(mean_initial)
    c01 = frequencies
    c11 = _np.diag(mean_lagged)

    if center:
        c00 -= _np.outer(mean_initial, mean_initial)
        c01 -= _np.outer(mean_initial, mean_lagged)
        c11 -= _np.outer(mean_lagged, mean_lagged)

    inverse00 = _inverse_sqrt(c00)
    inverse11 = _inverse_sqrt(c11)

    operator = _np.dot(_np.dot(inverse00, c01), inverse11)
    svalues = _npl.svd(operator, compute_uv=False)

    if method == 'vamp1':
        score = float(_np.sum(svalues))
    else:
        score = float(_np.sum(svalues**2.0))

    return score
