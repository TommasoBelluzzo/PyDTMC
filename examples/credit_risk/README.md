# Credit Risk

This standalone example demonstrates how PyDTMC can be used to analyze credit rating migrations and default probabilities through Markov chains.\
It compares credit rating distributions and default risk under normal and stressed economic scenarios using synthetic annual transition matrices.\
The model assumes that annual transition probabilities depend only on the current credit rating and remain constant over time within each scenario.\
Default is an absorbing state, and recovery from default is not modelled.

With PyDTMC installed, open a terminal in the example directory:

```bash
# Run the example with the included synthetic scenario matrices.
python main.py

# Analyze a BBB-rated obligor over a ten-year horizon.
python main.py --years 10 --rating BBB

# Analyze custom scenario matrices for a BB-rated obligor over a three-year horizon.
python main.py --scenarios path/to/scenarios.json --years 3 --rating BB
```

The synthetic `scenarios.json` contains three fields:
* `ratings`: the ordered credit ratings `AAA`, `AA`, `A`, `BBB`, `BB`, `B`, `CCC`, and `D` (default);
* `normal`: the annual rating transition matrix under normal economic conditions;
* `stressed`: the annual rating transition matrix under stressed economic conditions.

Rows represent initial ratings, and columns represent destination ratings in the same order.

The `CreditRiskModel` class:
1. Reads and validates the scenario transition matrices and their rating order.
2. Constructs a PyDTMC `MarkovChain` for each scenario.
3. Uses `propagate()` to calculate multi-year rating migration probabilities.
4. Uses `first_passage_probabilities()` to calculate annual marginal default probabilities.
5. Accumulates marginal default probabilities and compares the two scenarios.

The following metrics are calculated and reported for both normal and stressed scenarios:
* **Cumulative default probability:** probability of default by the forecast horizon, starting from each non-default rating, with scenario differences expressed in percentage points.
* **Rating distribution:** probabilities of occupying each rating at the forecast horizon, given the initial rating.
* **Migration outcomes:** probabilities of upgrade, unchanged rating, downgrade, and default, given the initial rating.
* **Default probability term structure:** cumulative and marginal default probabilities for each forecast year.

Both scenarios are assumed to persist throughout the forecast horizon; no switching between scenarios or macroeconomic calibration is included.\
Marginal default probabilities are unconditional on prior survival.\
Migration outcomes reflect the final rating rather than intermediate transitions.