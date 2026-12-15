# Server Reliability

This standalone example demonstrates server availability analysis with PyDTMC through a discrete-time Markov chain.\
It estimates stationary availability, failure-state occupancy, and expected available hours from a synthetic service-health log.\
The model assumes that hourly service states depend only on the preceding state and that transition probabilities remain constant over time.

With PyDTMC installed, open a terminal in the example directory:

```bash
# Run the example with the included synthetic dataset.
python main.py

# Analyze a custom hourly log over a 48-hour horizon.
python main.py --incidents path/to/incidents.csv --hours 48
```

The synthetic `incidents.csv` contains consecutive hourly observations during January 2025, with two columns:
* `timestamp`: an hourly timestamp in the strict format `YYYY-MM-DD HH:MM`;
* `state`: one of `operational`, `degraded`, `failed`, or `recovering`.

The `operational` and `degraded` states count as available; the `failed` and `recovering` states count as unavailable.\
Each observation represents a one-hour service interval.

The `ReliabilityModel` class:
1. Reads and validates the ordered, consecutive hourly observations.
2. Estimates a PyDTMC `MarkovChain` from observed state transitions.
3. Enforces irreducibility to guarantee a unique stationary distribution.
4. Calculates stationary availability and failure-state occupancy.
5. Calculates mean recurrence times and finite-horizon availability through `recurrence_times('mean')` and `expected_rewards()`.

The following metrics are calculated and reported:
* **Long-run availability:** the stationary probability of being `operational` or `degraded`.
* **Long-run failed fraction:** the stationary probability of being `failed`.
* **Mean failure-state recurrence:** expected hours between successive visits to the `failed` state.
* **Expected available hours:** expected number of available hours over the selected horizon, starting from the `operational` state.
* **Stationary distribution:** stationary probabilities of all service states.

The model does not account for scheduled maintenance, changing traffic, or nonstationary failure rates.\
Consecutive failed hours count as separate state visits, not distinct outages.\
Expected available hours include the initial observation.\
Availability is a modelled state fraction, not a service-level agreement measurement.