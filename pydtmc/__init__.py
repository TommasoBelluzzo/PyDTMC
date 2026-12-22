# -*- coding: utf-8 -*-

__title__ = 'PyDTMC'
__version__ = '11.1.0'
__author__ = 'Tommaso Belluzzo'

__all__ = [
    'ValidationError',
    'HiddenMarkovModel', 'MarkovChain',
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


from pathlib import Path
import matplotlib.pyplot as plt

OUTPUT_DIRECTORY = Path('fingerprint_plots')


def run_examples():
    OUTPUT_DIRECTORY.mkdir(exist_ok=True)
    plt.ioff()

    # 1. Weather: real eigenvalues and decaying transients.
    weather = MarkovChain([
        [0.8, 0.2, 0.0],
        [0.3, 0.4, 0.3],
        [0.0, 0.6, 0.4]
    ], ['Sunny', 'Cloudy', 'Rainy'])

    points = list(range(21))
    figure, _ = plot_correlation_fingerprint(weather, ['Sunny'], time_points=points)
    figure.savefig(OUTPUT_DIRECTORY / '01_weather_correlation.png')
    figure, _ = plot_relaxation_fingerprint(weather, ['Sunny'], [1.0, 0.0, 0.0], time_points=points)
    figure.savefig(OUTPUT_DIRECTORY / '02_weather_relaxation.png')

    # 2. Cyclic process: damped oscillations from complex-conjugate eigenvalues.
    cycle = MarkovChain([
        [0.1, 0.9, 0.0],
        [0.0, 0.1, 0.9],
        [0.9, 0.0, 0.1]
    ], ['A', 'B', 'C'])

    points = list(range(31))
    figure, _ = plot_correlation_fingerprint(cycle, ['A'], ['B'], time_points=points)
    figure.savefig(OUTPUT_DIRECTORY / '03_cycle_correlation.png')
    figure, _ = plot_relaxation_fingerprint(cycle, ['A'], [0.0, 0.0, 1.0], time_points=points)
    figure.savefig(OUTPUT_DIRECTORY / '04_cycle_relaxation.png')

    # 3. Absorbing process: a defective transition matrix.
    absorbing = MarkovChain([
        [0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5],
        [0.0, 0.0, 1.0]
    ], ['Start', 'Intermediate', 'Done'])

    points = list(range(16))
    figure, _ = plot_correlation_fingerprint(absorbing, ['Done'], time_points=points)
    figure.savefig(OUTPUT_DIRECTORY / '05_absorbing_correlation.png')
    figure, _ = plot_relaxation_fingerprint(absorbing, ['Done'], [1.0, 0.0, 0.0], time_points=points)
    figure.savefig(OUTPUT_DIRECTORY / '06_absorbing_relaxation.png')


    mc = MarkovChain([
        [0.7, 0.1, 0.2],
        [0.1, 0.7, 0.2],
        [0.2, 0.2, 0.6]
    ], ['A', 'B', 'C'])

    points = list(range(21))

    figure, _ = plot_correlation_fingerprint(mc, ['C'], time_points=points)
    figure.savefig(OUTPUT_DIRECTORY / '07_abxxxon.png')
    figure, _ = plot_relaxation_fingerprint(mc, ['C'], [0.0, 0.0, 1.0], time_points=points)
    figure.savefig(OUTPUT_DIRECTORY / '08_xxxn.png')


if __name__ == '__main__':
    run_examples()
