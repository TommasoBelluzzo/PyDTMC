Complete API Usage
==================

| This section provides usage examples for all public properties, methods, and functions of PyDTMC, using their canonical names.
| The code blocks are intended to be executed sequentially, as models and data defined in earlier blocks are reused throughout the examples.
| For parameter descriptions, return values, and applicability conditions, refer to the :doc:`API reference <index>`.

Markov Chains
-------------

Construction
~~~~~~~~~~~~

.. code-block:: python

   from pathlib import Path
   from tempfile import TemporaryDirectory

   import numpy as np

   from pydtmc import MarkovChain

   states = ['A', 'B', 'C', 'D']
   p = [
       [0.65, 0.25, 0.06, 0.04],
       [0.25, 0.65, 0.04, 0.06],
       [0.06, 0.04, 0.70, 0.20],
       [0.04, 0.06, 0.20, 0.70]
   ]

   mc = MarkovChain(p, states)

   mc_absorbing = MarkovChain([
       [0.5, 0.3, 0.2],
       [0.2, 0.5, 0.3],
       [0.0, 0.0, 1.0]
   ], ['A', 'B', 'C'])

   mc_other = MarkovChain([
       [0.60, 0.25, 0.10, 0.05],
       [0.20, 0.55, 0.15, 0.10],
       [0.10, 0.10, 0.65, 0.15],
       [0.05, 0.10, 0.25, 0.60]
   ], states)

   state_sequence = mc.simulate(300, initial_state='A', seed=42)
   state_sequences = [state_sequence, mc.simulate(300, initial_state='B', seed=43)]

   directory = TemporaryDirectory()
   mc_path = Path(directory.name) / 'mc.json'

Properties
~~~~~~~~~~

.. code-block:: python

   print(mc.absolute_spectral_gap)
   print(mc_absorbing.absorbing_states)
   print(mc.accessibility_matrix)
   print(mc.adjacency_matrix)
   print(mc.communicating_classes)
   print(mc.communication_matrix)
   print(mc.cyclic_classes)
   print(mc.cyclic_states)
   print(mc.density)
   print(mc.determinant)
   print(mc.deviation_matrix)
   print(mc.dobrushin_coefficient)
   print(mc.doeblin_coefficient)
   print(mc.eigenvalue_moduli)
   print(mc.eigenvalues)
   print(mc.entropy_production_rate)
   print(mc.entropy_rate)
   print(mc.entropy_rate_normalized)
   print(mc.fisher_information)
   print(mc.fundamental_matrix)
   print(mc.global_conductance)
   print(mc.global_metastability)
   print(mc.implied_timescales)
   print(mc.incidence_matrix)
   print(mc_absorbing.is_absorbing)
   print(mc.is_aperiodic)
   print(mc_absorbing.is_canonical)
   print(mc.is_doubly_stochastic)
   print(mc.is_ergodic)
   print(mc.is_irreducible)
   print(mc.is_reversible)
   print(mc.is_stochastically_monotone)
   print(mc.is_symmetric)
   print(mc.kemeny_constant)
   print(mc.lumping_partitions)
   print(mc.mixing_rate)
   print(mc.n)
   print(mc_absorbing.nu)
   print(mc_absorbing.occupation_matrix)
   print(mc_absorbing.occupation_trace)
   print(mc.ordinary_spectral_gap)
   print(mc.p)
   print(mc.parameters)
   print(mc.period)
   print(mc.periods)
   print(mc.pi)
   print(mc.predictability)
   print(mc.predictability_gain)
   print(mc.rank)
   print(mc.recurrent_classes)
   print(mc.recurrent_states)
   print(mc.relaxation_rate)
   print(mc.size)
   print(mc.slem)
   print(mc.states)
   print(mc.stationary_current)
   print(mc.stationary_flux)
   print(mc.topological_entropy)
   print(mc_absorbing.transient_classes)
   print(mc_absorbing.transient_states)

Instance Methods
~~~~~~~~~~~~~~~~

.. code-block:: python

   print(mc_absorbing.absorption_probabilities())
   print(mc_absorbing.absorption_times('mean'))
   print(mc.are_communicating('A', 'B'))
   print(mc.censor(['A', 'B']))
   print(mc_other.closest_reversible())
   print(mc.committor_probabilities('forward', ['A'], ['D']))
   print(mc.commute_times_between('mean', ['A'], ['D']))
   print(mc.commute_times_to('mean', ['D']))
   print(mc.compose_with(mc_other))
   print(mc.conductance(['A', 'B']))
   print(mc.cumulants(2, 'state_occupation', 'A'))
   print(mc.elasticity('A'))
   print(mc.expected_rewards(5, [1.0, 2.0, 3.0, 4.0]))
   print(mc.expected_transitions(5))
   print(mc.expected_visits(5))
   print(mc.first_passage_probabilities(5, 'A', ['D']))
   print(mc.first_passage_reward(5, 'A', ['D'], [1.0, 2.0, 3.0, 4.0]))
   print(mc.first_passage_times_between('mean', ['A'], ['D']))
   print(mc.first_passage_times_to('mean', ['D']))
   print(mc_other.fundamental_cycle_profile())
   print(mc.hitting_probabilities(['D']))
   print(mc.hitting_times('mean', ['D']))
   print(mc.information_criterion('aic', state_sequence))
   print(mc_absorbing.is_absorbing_state('C'))
   print(mc.is_accessible('B', 'A'))
   print(mc.is_cyclic_state('A'))
   print(mc.is_recurrent_state('A'))
   print(mc_absorbing.is_transient_state('A'))
   print(mc.large_deviation_rate(0.4, 'state_occupation', 'A'))
   print(mc.lump([['A', 'B'], ['C', 'D']]))
   print(mc.merge_with(mc_other, 0.5))
   print(mc.metastability(['A', 'B']))
   print(mc.metastable_aggregation(2, robust=True))
   print(mc.metastable_decomposition(2, robust=True))
   print(mc.mixing_time())
   print(mc.mixing_time_from([1.0, 0.0, 0.0, 0.0]))
   print(mc.mobility_index())
   print(mc.next('A', seed=42))
   print(mc.predict(5, 'A'))
   print(mc.predict_trajectory(5, 'A'))
   print(mc.propagate(5, 'A'))
   print(mc.reaction_rate(['A'], ['D']))
   print(mc.reactive_density(['A'], ['D']))
   print(mc.reactive_flux(True, ['A'], ['D']))
   print(mc.reactive_flux_dominant(['A'], ['D'], 0.8))
   print(mc.reactive_paths(['A'], ['D']))
   print(mc.recurrence_times('mean'))
   print(mc.residuals(state_sequence, seed=42))
   print(mc_other.reversibilize())
   print(mc.reweight([1.0, 2.0, 3.0, 4.0]))
   print(mc.sensitivity('A'))
   print(mc.sequence_probability(['A', 'B', 'C', 'D']))
   print(mc.simulate(5, initial_state='A', seed=42))
   print(mc.sojourn_times('mean'))
   print(mc.sort(descending=True))
   print(mc.spectral_aggregation(2))
   print(mc.stationary_perturbation_bound(0.01))
   print(mc.stationary_sampling(seed=42))
   print(mc.teleport(0.1))
   print(mc.temper(2.0))
   print(mc.time_correlations(['A', 'B'], time_points=[0, 1, 2]))
   print(mc.time_relaxations(['A', 'B'], time_points=[0, 1, 2]))
   print(mc_other.time_reversal())
   print(mc.to_bounded_chain('absorbing'))
   print(mc_absorbing.to_canonical_form())
   mc_dictionary = mc.to_dictionary()
   print(mc_dictionary)
   mc.to_file(str(mc_path))
   mc_graph = mc.to_graph()
   print(mc_graph)
   print(mc.to_lazy_chain())
   print(mc.to_matrix())
   print(mc.to_nth_order(2))
   print(mc.to_subchain(['A', 'B']))
   print(mc.transition_probabilities('A', steps=2))
   print(mc.transition_probability('B', 'A', steps=2))

Static Methods
~~~~~~~~~~~~~~

.. code-block:: python

   def transition_function(x_index, x_value, y_index, y_value):
       return float(np.exp(-abs(x_value - y_value)))

   print(MarkovChain.approximation(5, 'tauchen', 0.1, 0.8))
   print(MarkovChain.bernoulli_trials(4, 0.5))
   print(MarkovChain.birth_death([0.3, 0.3, 0.0], [0.0, 0.2, 0.2]))
   print(MarkovChain.bonus_malus_model(5, 0.5))
   print(MarkovChain.card_shuffling('riffle', 3))
   print(MarkovChain.coupon_collector(4))
   print(MarkovChain.dirichlet_process(4, 1.0, seed=42))
   print(MarkovChain.epidemic_model('sir', 3, 0.2, 0.3))
   print(MarkovChain.exclusion_process('ssep', 4, 2))
   print(MarkovChain.fit_function('gauss-legendre', states, transition_function))
   print(MarkovChain.fit_sequence('mle', states, state_sequences))
   print(MarkovChain.from_dictionary(mc_dictionary))
   print(MarkovChain.from_file(str(mc_path)))
   print(MarkovChain.from_graph(mc_graph))
   print(MarkovChain.from_matrix(p, states))
   print(MarkovChain.gamblers_ruin(5, 0.5))
   print(MarkovChain.gibbs_sampling([2, 2], [0.1, 0.2, 0.3, 0.4]))
   print(MarkovChain.identity(4))
   print(MarkovChain.ising_model('glauber', 3, 0.5))
   print(MarkovChain.metropolis_hastings(4, [0.1, 0.2, 0.3, 0.4]))
   print(MarkovChain.pattern_matching('ABA', {'A': 0.5, 'B': 0.5}))
   print(MarkovChain.population_genetics_model('moran', 4))
   print(MarkovChain.random(4, seed=42))
   print(MarkovChain.random_distribution(4, 'uniform', seed=42))
   print(MarkovChain.random_walk(4))
   print(MarkovChain.self_attention([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]))
   print(MarkovChain.urn_model('ehrenfest', 4))

Hidden Markov Models
--------------------

Construction
~~~~~~~~~~~~

.. code-block:: python

   from pydtmc import HiddenMarkovModel

   hidden_states = ['H1', 'H2', 'H3']
   symbols = ['X', 'Y', 'Z']

   hp = [
       [0.75, 0.20, 0.05],
       [0.15, 0.70, 0.15],
       [0.05, 0.20, 0.75]
   ]

   he = [
       [0.80, 0.15, 0.05],
       [0.15, 0.70, 0.15],
       [0.05, 0.15, 0.80]
   ]

   hmm = HiddenMarkovModel(hp, he, hidden_states, symbols)

   hidden_sequence, symbol_sequence = hmm.simulate(100, initial_state='H1', seed=42)

   hmm_path = Path(directory.name) / 'hmm.json'

Properties
~~~~~~~~~~

.. code-block:: python

   print(hmm.e)
   print(hmm.emissive_overlap)
   print(hmm.is_ergodic)
   print(hmm.is_fully_emissive)
   print(hmm.is_identifiable)
   print(hmm.is_regular)
   print(hmm.k)
   print(hmm.n)
   print(hmm.p)
   print(hmm.parameters)
   print(hmm.pi)
   print(hmm.redundant_states)
   print(hmm.size)
   print(hmm.states)
   print(hmm.symbols)

Instance Methods
~~~~~~~~~~~~~~~~

.. code-block:: python

   print(hmm.block_entropy(3))
   print(hmm.conditional_probabilities('X'))
   print(hmm.decode(symbol_sequence))
   print(hmm.emission_probabilities('H1'))
   print(hmm.emission_probability('X', 'H1'))
   print(hmm.entropy('symbols'))
   print(hmm.entropy_rate(False, steps=100, samples=3, seed=42))
   print(hmm.excess_entropy(3))
   print(hmm.hitting_probabilities(['Z']))
   print(hmm.information_criterion('aic', symbol_sequence))
   print(hmm.mutual_information('states', 'symbols'))
   print(hmm.next('H1', seed=42))
   print(hmm.perplexity(symbol_sequence))
   print(hmm.predict('mle', symbol_sequence))
   print(hmm.predict_trajectory(5, 'H1'))
   print(hmm.propagate('symbols', 5, 'H1'))
   print(hmm.residuals(symbol_sequence, seed=42))
   print(hmm.restrict(states=['H1', 'H2'], symbols=['X', 'Y']))
   print(hmm.sequence_probability(['X', 'Y', 'Z']))
   print(hmm.simulate(5, initial_state='H1', seed=42))
   print(hmm.sort('symbols', descending=True))
   print(hmm.synchronization_entropy(3))
   print(hmm.synchronization_information())  # Infinite for this model.
   hmm_dictionary = hmm.to_dictionary()
   print(hmm_dictionary)
   hmm.to_file(str(hmm_path))
   hmm_graph = hmm.to_graph()
   print(hmm_graph)
   print(hmm.to_matrices())
   print(hmm.transition_probabilities('H1', steps=2))
   print(hmm.transition_probability('H2', 'H1', steps=2))

Static Methods
~~~~~~~~~~~~~~

.. code-block:: python

   island_transitions = [
       [0.15, 0.35, 0.35, 0.15],
       [0.10, 0.20, 0.60, 0.10],
       [0.15, 0.35, 0.35, 0.15],
       [0.15, 0.35, 0.35, 0.15]
   ]
   background_transitions = np.full((4, 4), 0.25)

   print(HiddenMarkovModel.cpg_islands(0.1, 0.2, island_transitions, background_transitions))
   print(HiddenMarkovModel.dishonest_casino(0.1, 0.2))
   print(HiddenMarkovModel.estimate(hidden_states, symbols, hidden_sequence, symbol_sequence))
   print(HiddenMarkovModel.fit('bw', hidden_states, symbols, hp, he, symbol_sequence))
   print(HiddenMarkovModel.from_dictionary(hmm_dictionary))
   print(HiddenMarkovModel.from_file(str(hmm_path)))
   print(HiddenMarkovModel.from_graph(hmm_graph))
   print(HiddenMarkovModel.from_matrices(hp, he, hidden_states, symbols))
   print(HiddenMarkovModel.gilbert_elliott(0.1, 0.2, 0.01, 0.3))
   print(HiddenMarkovModel.random(3, 3, seed=42))

   directory.cleanup()

Assessments
-----------

.. code-block:: python

   from pydtmc import (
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

   print(assess_change_point(states, state_sequence, simulations=100, seed=42))
   print(assess_hidden_states(symbols, symbol_sequence[:75], maximum_hidden_states=3, restarts=2, seed=42))
   print(assess_homogeneity(states, state_sequences))
   print(assess_independence(states, state_sequence))
   print(assess_markov_property(states, state_sequence))
   print(assess_multistep_consistency(states, state_sequence, maximum_lag=3, simulations=100, seed=42))
   print(assess_order(states, state_sequence))
   print(assess_stationarity(mc, state_sequences))
   print(assess_theoretical_compatibility(mc, state_sequence))
   print(assess_time_homogeneity(states, state_sequence))
   print(assess_transition_covariance(states, state_sequences))
   print(assess_vamp_score('vamp2', states, state_sequences))

Comparisons
-----------

.. code-block:: python

   from pydtmc import (
       calculate_first_passage_distance,
       calculate_stationary_distance,
       calculate_stationary_divergence,
       calculate_transition_distance,
       calculate_transition_divergence
   )

   print(calculate_first_passage_distance('f', mc, mc_other))
   print(calculate_stationary_distance('tv', mc, mc_other))
   print(calculate_stationary_divergence('js', mc, mc_other))
   print(calculate_transition_distance('f', mc, mc_other))
   print(calculate_transition_divergence('js', mc, mc_other))

Plotting
--------

.. code-block:: python

   import matplotlib.pyplot as plt

   from pydtmc import (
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

   plot_comparison([mc, mc_other])
   plot_convergence(mc, 10, initial_status='A')
   plot_correlation_fingerprint(mc, [0, 1, 2, 3], ['A', 'B'])
   plot_decoding(hmm, symbol_sequence[:10])
   plot_flow(mc, 5, 1, initial_status='A')
   plot_graph(mc, force_standard=True)
   plot_implied_timescales([1, 2, 3], 'mle', states, state_sequence)
   plot_matrix(mc)
   plot_posterior(hmm, symbol_sequence[:10])
   plot_redistributions(mc, 5, initial_status='A')
   plot_relaxation_fingerprint(mc, [0, 1, 2, 3], ['A', 'B'])
   plot_residuals(mc, state_sequence, seed=42)
   plot_sequence(mc, 10, initial_state='A', seed=42)
   plot_spectrum(mc)
   plot_trellis(hmm, 5, initial_state='H1', seed=42, force_standard=True)

   plt.show()
