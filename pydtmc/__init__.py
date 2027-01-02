# -*- coding: utf-8 -*-

__title__ = 'PyDTMC'
__version__ = '12.0.0'
__author__ = 'Tommaso Belluzzo'

__all__ = [
    'ValidationError',
    'MarkovChain',
    'HiddenMarkovModel',
    'MarkovPosteriorSamples',
    # Assessments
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
    'assess_vamp_score',
    # Comparisons
    'calculate_first_passage_distance',
    'calculate_stationary_distance',
    'calculate_stationary_divergence',
    'calculate_transition_distance',
    'calculate_transition_divergence',
    # Plotting
    'plot_comparison',
    'plot_convergence',
    'plot_correlation_fingerprint',
    'plot_decoding',
    'plot_flow',
    'plot_graph',
    'plot_implied_timescales',
    'plot_matrix',
    'plot_posterior',
    'plot_redistributions',
    'plot_relaxation_fingerprint',
    'plot_residuals',
    'plot_sequence',
    'plot_spectrum',
    'plot_trellis'
]

from pydtmc.exceptions import (
    ValidationError
)

from pydtmc.markov_chain import (
    MarkovChain
)

from pydtmc.hidden_markov_model import (
    HiddenMarkovModel
)

from pydtmc.markov_posterior_samples import (
    MarkovPosteriorSamples
)

from pydtmc.assessments import (
    assess_change_point,
    assess_hidden_states,
    assess_homogeneity,
    assess_independence,
    assess_markov_property,
    assess_multistep_consistency,
    assess_order,
    assess_stationarity,
    assess_theoretical_compatibility,
    assess_time_homogeneity,
    assess_transition_covariance,
    assess_vamp_score
)

from pydtmc.comparisons import (
    calculate_first_passage_distance,
    calculate_stationary_distance,
    calculate_stationary_divergence,
    calculate_transition_distance,
    calculate_transition_divergence
)

from pydtmc.plotting import (
    plot_comparison,
    plot_convergence,
    plot_correlation_fingerprint,
    plot_decoding,
    plot_flow,
    plot_graph,
    plot_implied_timescales,
    plot_matrix,
    plot_posterior,
    plot_redistributions,
    plot_relaxation_fingerprint,
    plot_residuals,
    plot_sequence,
    plot_spectrum,
    plot_trellis
)

from pydtmc import _custom_types as _ct
_ct.initialize_library_types()
