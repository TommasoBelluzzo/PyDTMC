Complete API Usage
==================

| This section provides usage examples for all public properties, methods, and functions of PyDTMC, using their canonical names.
| The code blocks are intended to be executed sequentially, as models and data defined in earlier blocks are reused throughout the examples.
| For parameter descriptions, return values, and applicability conditions, refer to the other sections of the :doc:`API reference <index>`.

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np

| These imports provide the numerical and plotting functionality required by the subsequent examples.

Markov Chains
-------------

Construction
~~~~~~~~~~~~

.. code-block:: python

   from pydtmc import MarkovChain

   states = ['A', 'B', 'C', 'D']

   mc = MarkovChain([
       [0.65, 0.25, 0.06, 0.04],
       [0.25, 0.65, 0.04, 0.06],
       [0.06, 0.04, 0.70, 0.20],
       [0.04, 0.06, 0.20, 0.70]
   ], states)

   mc_other = MarkovChain([
       [0.60, 0.25, 0.10, 0.05],
       [0.20, 0.55, 0.15, 0.10],
       [0.10, 0.10, 0.65, 0.15],
       [0.05, 0.10, 0.25, 0.60]
   ], states)

   state_sequence = mc.simulate(300, initial_state='A', seed=42)
   state_sequences = [state_sequence, mc.simulate(300, initial_state='B', seed=104)]

Properties
~~~~~~~~~~

.. code-block:: python

   print(mc.absolute_spectral_gap)
   print(mc.absorbing_states)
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
   print(mc.is_absorbing)
   print(mc.is_aperiodic)
   print(mc.is_canonical)
   print(mc.is_doubly_stochastic)
   print(mc.is_ergodic)
   print(mc.is_irreducible)
   print(mc.is_reversible)
   print(mc.is_stochastically_monotone)
   print(mc.is_symmetric)
   print(mc.kemeny_constant)
   print(mc.limit_matrix)
   print(mc.lumping_partitions)
   print(mc.mixing_rate)
   print(mc.n)
   print(mc.nu)
   print(mc.occupation_matrix)
   print(mc.occupation_trace)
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
   print(mc.transient_classes)
   print(mc.transient_states)

Instance Methods
~~~~~~~~~~~~~~~~

.. code-block:: python

   print(mc.absorption_probabilities())
   print(mc.absorption_times('mean'))
   print(mc.are_communicating('A', 'B'))
   print(mc.censor(['A', 'B']).to_matrix())
   print(mc.closest_reversible().to_matrix())
   print(mc.committor_probabilities('forward', 'A', 'D'))
   print(mc.commute_times_between('mean', 'A', 'D'))
   print(mc.commute_times_to('mean', 'D'))
   print(mc.compose_with(mc_other).to_matrix())
   print(mc.conductance(['A', 'B']))
   print(mc.cumulants(2, 'state_occupation', 'A'))
   print(mc.elasticity('A'))
   print(mc.expected_rewards(5, [1.0, 2.0, 3.0, 4.0]))
   print(mc.expected_transitions(5))
   print(mc.expected_visits(5))
   print(mc.first_passage_probabilities(5, 'A', 'D'))
   print(mc.first_passage_reward(5, 'A', 'D', [1.0, 2.0, 3.0, 4.0]))
   print(mc.first_passage_times_between('mean', 'A', 'D'))
   print(mc.first_passage_times_to('mean', 'D'))
   print(mc.fundamental_cycle_profile())
   print(mc.hitting_probabilities(['C', 'D'], steps=5, by_target=True))
   print(mc.hitting_times('mean', 'D'))
   print(mc.information_criterion('aic', state_sequence))
   print(mc.is_absorbing_state('C'))
   print(mc.is_accessible('B', 'A'))
   print(mc.is_cyclic_state('A'))
   print(mc.is_recurrent_state('A'))
   print(mc.is_transient_state('A'))
   print(mc.large_deviation_rate(0.4, 'state_occupation', 'A'))
   print(mc.last_visit_probabilities(5, ['C', 'D'], initial_status='A'))
   print(mc.lump([['A', 'B'], ['C', 'D']]).to_matrix())
   print(mc.merge_with(mc_other, 0.5).to_matrix())
   print(mc.metastability(['A', 'B']))
   print(mc.metastable_aggregation(2, robust=True).to_matrix())
   print(mc.metastable_decomposition(2, robust=True))
   print(mc.mixing_time())
   print(mc.mixing_time_from([1.0, 0.0, 0.0, 0.0]))
   print(mc.mobility_index())
   print(mc.next('A', seed=42))
   print(mc.predict(5, 'A'))
   print(mc.predict_trajectory(5, 'A'))
   print(mc.propagate(5, 'A'))
   print(mc.reaction_rate('A', 'D'))
   print(mc.reactive_density('A', 'D'))
   print(mc.reactive_flux(True, 'A', 'D'))
   print(mc.reactive_flux_dominant('A', 'D', 0.8))
   print(mc.reactive_paths('A', 'D'))
   print(mc.recurrence_times('mean'))
   print(mc.residuals(state_sequence, seed=42))
   print(mc.reversibilize().to_matrix())
   print(mc.reweight([1.0, 2.0, 3.0, 4.0]).to_matrix())
   print(mc.sensitivity('A'))
   print(mc.sequence_probability(['A', 'B', 'C', 'D']))
   print(mc.simulate(5, initial_state='A', seed=42))
   print(mc.sojourn_times('mean'))
   print(mc.sort(descending=True).to_matrix())
   print(mc.spectral_aggregation(2).to_matrix())
   print(mc.stationary_perturbation_bound(0.01))
   print(mc.stationary_sampling(seed=42))
   print(mc.teleport(0.1).to_matrix())
   print(mc.temper(2.0).to_matrix())
   print(mc.time_correlations(['A', 'B'], time_points=[0, 1, 2]))
   print(mc.time_relaxations(['A', 'B'], time_points=[0, 1, 2]))
   print(mc.time_reversal().to_matrix())
   print(mc.to_bounded_chain('absorbing').to_matrix())
   print(mc.to_canonical_form().to_matrix())
   print(mc.to_lazy_chain().to_matrix())
   print(mc.to_nth_order(2).to_matrix())
   print(mc.to_subchain(['A', 'B']).to_matrix())
   print(mc.transition_probabilities('A', steps=2))
   print(mc.transition_probability('B', 'A', steps=2))
   print(mc.visit_count_probabilities(5, ['C', 'D'], initial_status='A'))

   mc_matrix = mc.to_matrix()
   print(mc_matrix)

   mc_dictionary = mc.to_dictionary()
   print(mc_dictionary)

   mc_graph = mc.to_graph()
   print(mc_graph)

Static Methods
~~~~~~~~~~~~~~

.. code-block:: python

   def transition_function(x_index, x_value, y_index, y_value):
       return float(np.exp(-abs(x_value - y_value)))

   print(MarkovChain.approximation(5, 'tauchen', 0.1, 0.8).to_matrix())
   print(MarkovChain.bernoulli_trials(4, 0.5).to_matrix())
   print(MarkovChain.birth_death([0.3, 0.3, 0.0], [0.0, 0.2, 0.2]).to_matrix())
   print(MarkovChain.bonus_malus_model(5, 0.5).to_matrix())
   print(MarkovChain.card_shuffling('riffle', 3).to_matrix())
   print(MarkovChain.coupon_collector(4).to_matrix())
   print(MarkovChain.dirichlet_process(4, 1.0, seed=42).to_matrix())
   print(MarkovChain.epidemic_model('sir', 3, 0.2, 0.3).to_matrix())
   print(MarkovChain.exclusion_process('ssep', 4, 2).to_matrix())
   print(MarkovChain.fit_function('gauss-legendre', states, transition_function).to_matrix())
   print(MarkovChain.fit_sequence('mle', states, state_sequences).to_matrix())
   print(MarkovChain.from_dictionary(mc_dictionary).to_matrix())
   print(MarkovChain.from_graph(mc_graph).to_matrix())
   print(MarkovChain.from_matrix(mc_matrix, states).to_matrix())
   print(MarkovChain.gamblers_ruin(5, 0.5).to_matrix())
   print(MarkovChain.gibbs_sampling([2, 2], [0.1, 0.2, 0.3, 0.4]).to_matrix())
   print(MarkovChain.identity(4).to_matrix())
   print(MarkovChain.ising_model('glauber', 3, 0.5).to_matrix())
   print(MarkovChain.metropolis_hastings(4, [0.1, 0.2, 0.3, 0.4]).to_matrix())
   print(MarkovChain.pattern_matching('ABA', {'A': 0.5, 'B': 0.5}).to_matrix())
   print(MarkovChain.population_genetics_model('moran', 4).to_matrix())
   print(MarkovChain.random(4, seed=42).to_matrix())
   print(MarkovChain.random_distribution(4, 'uniform', seed=42).to_matrix())
   print(MarkovChain.random_walk(4).to_matrix())
   print(MarkovChain.self_attention([[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]).to_matrix())
   print(MarkovChain.urn_model('ehrenfest', 4).to_matrix())

Hidden Markov Models
--------------------

Construction
~~~~~~~~~~~~

.. code-block:: python

   from pydtmc import HiddenMarkovModel

   hidden_states = ['H1', 'H2', 'H3']
   symbols = ['X', 'Y', 'Z']

   hmm = HiddenMarkovModel([
       [0.75, 0.20, 0.05],
       [0.15, 0.70, 0.15],
       [0.05, 0.20, 0.75]
   ], [
       [0.80, 0.15, 0.05],
       [0.15, 0.70, 0.15],
       [0.05, 0.15, 0.80]
   ], hidden_states, symbols)

   hidden_state_sequence, symbol_sequence = hmm.simulate(100, initial_state='H1', seed=42)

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
   print(hmm.hitting_probabilities('Z'))
   print(hmm.information_criterion('aic', symbol_sequence))
   print(hmm.mutual_information('states', 'symbols'))
   print(hmm.next('H1', seed=42))
   print(hmm.perplexity(symbol_sequence))
   print(hmm.predict('mle', symbol_sequence))
   print(hmm.predict_trajectory(5, 'H1'))
   print(hmm.propagate('symbols', 5, 'H1'))
   print(hmm.residuals(symbol_sequence, seed=42))
   print(hmm.restrict(states=['H1', 'H2'], symbols=['X', 'Y']).to_matrices())
   print(hmm.sequence_probability(['X', 'Y', 'Z']))
   print(hmm.simulate(5, initial_state='H1', seed=42))
   print(hmm.sort('symbols', descending=True).to_matrices())
   print(hmm.synchronization_entropy(3))
   print(hmm.synchronization_information())
   print(hmm.transition_probabilities('H1', steps=2))
   print(hmm.transition_probability('H2', 'H1', steps=2))

   hmm_matrices = hmm.to_matrices()
   print(hmm_matrices)

   hmm_dictionary = hmm.to_dictionary()
   print(hmm_dictionary)

   hmm_graph = hmm.to_graph()
   print(hmm_graph)

Static Methods
~~~~~~~~~~~~~~

.. code-block:: python

   print(HiddenMarkovModel.dishonest_casino(0.1, 0.2).to_matrices())
   print(HiddenMarkovModel.estimate(hidden_states, symbols, hidden_state_sequence, symbol_sequence).to_matrices())
   print(HiddenMarkovModel.fit('bw', hidden_states, symbols, symbol_sequence, seed=42).to_matrices())
   print(HiddenMarkovModel.from_dictionary(hmm_dictionary).to_matrices())
   print(HiddenMarkovModel.from_graph(hmm_graph).to_matrices())
   print(HiddenMarkovModel.from_matrices(hmm_matrices[0], hmm_matrices[1], hidden_states, symbols).to_matrices())
   print(HiddenMarkovModel.gilbert_elliott(0.1, 0.2, 0.01, 0.3).to_matrices())
   print(HiddenMarkovModel.random(3, 3, seed=42).to_matrices())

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
