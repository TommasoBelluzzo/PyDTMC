# Credit Risk

This standalone example uses PyDTMC to analyze credit rating migrations and default probabilities through absorbing Markov chains.\
It compares credit rating distributions and default risk under normal and stressed economic scenarios using synthetic annual transition matrices.\
The model assumes that annual transition probabilities depend only on the current credit rating and remain constant over time within each scenario. Default is absorbing, and recovery from default is not modelled.

With PyDTMC installed, open a terminal in the example directory:

```bash
# Run the example with the included synthetic scenario matrices.
python main.py

# Analyze a BBB-rated obligor over a ten-year horizon.
python main.py --rating BBB --years 10

# Load custom scenario matrices.
python main.py --scenarios path/to/scenarios.json --rating BB --years 3
```

The synthetic `scenarios.json` contains three fields:
- `ratings`: the ordered credit ratings `AAA`, `AA`, `A`, `BBB`, `BB`, `B`, `CCC`, and `D` (default);
- `normal`: the annual rating transition matrix under normal economic conditions;
- `stressed`: the annual rating transition matrix under stressed economic conditions.

Rows represent initial ratings, and columns represent destination ratings in the same order. Probabilities are expressed as decimals and each row sums to 1.\
The `D` row assigns probability 1 to remaining in default. The included stressed matrix assigns higher one-year default probabilities to all non-default ratings.\
The matrices are illustrative assumptions, not estimates from historical ratings, observed defaults, or a rating agency.

The `CreditRiskModel` class:
1. Reads and validates the scenario transition matrices and their rating order.
2. Constructs a PyDTMC `MarkovChain` for each scenario.
3. Uses `propagate()` to calculate multi-year rating migration probabilities.
4. Uses `first_passage_probabilities()` to calculate annual marginal default probabilities.
5. Accumulates marginal default probabilities and compares the two scenarios.

The following metrics are calculated:
- **Cumulative default probability:** probability of entering default by the selected horizon, starting from a given non-default rating.
- **Marginal default probability:** unconditional probability of first entering default during a particular forecast year, given the initial rating.
- **Rating distribution:** probabilities of occupying each rating, including default, at the forecast horizon.
- **Migration outcomes:** probabilities of ending at a better rating, the initial rating, a worse non-default rating, or default.
- **Default probability change:** stressed cumulative default probability minus normal cumulative default probability, expressed in percentage points.

Migration outcomes describe the rating at the horizon, not every intermediate rating change. Marginal default probabilities are not conditional on survival to the beginning of each year.\
Both scenarios are assumed to persist throughout the forecast horizon; no switching between scenarios or macroeconomic calibration is included.\
The example does not estimate exposures, loss given default, expected credit losses, or regulatory capital requirements.
