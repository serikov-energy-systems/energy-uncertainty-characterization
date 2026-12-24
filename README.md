# Characterising input uncertainty of an energy planning model from data

How much does the way input uncertainty is described change the capacity plan of an energy system model? A small PyPSA capacity-expansion model of a single-node greenfield German power system (one weather year, 6-hourly steps, ten uncertain inputs) is run under three characterisations of the same inputs, and the resulting capacity decisions are compared. A research study on public data and a stylised model. Results are about the method, not a forecast of the German system.

## Question

Three ways to describe the uncertainty of the same ten inputs (six capital costs, gas price, CO2 price, discount rate, demand):

- **A, expert ranges**: symmetric ranges around a central value, sampled with a Latin hypercube.
- **B, data-based**: distributions of past forecast errors (EIA Annual Energy Outlook retrospective) fitted by Bayesian updating with drift and variance growing with the horizon; capital-cost revisions from the 14 releases v0.3.0 to v0.16.0 of the PyPSA technology-data with their rank correlation imposed by Iman-Conover.
- **C, B plus regimes**: the gas price follows a mean-reverting log price whose shocks come from a two-state hidden Markov model fitted to weekly TTF, so calm and crisis periods both appear.

Variants: B without the correlation (B_indep) and B with the drift of the gas-price errors left in (B_bias).

## Data and methods

EIA AEO retrospective (US projections, 190 forecast-error observations per series), technology-data releases, weekly TTF front-month closes and German day-ahead prices (power-market repositories of the same author), 2018 weather and load for the host model. Methods are in `src/uqchar/`: `bayes.py` (normal-inverse-gamma regression of log forecast errors on the horizon), `regimes.py` (Gaussian HMM, BIC for the number of states, an OU-HMM for the gas price), `sampling.py` (Latin hypercube, Iman-Conover), `characterise.py` (the five sampling methods), `model.py` (PyPSA and HiGHS). The literature background, with the reading depth of each source, is in `docs/review.md`.

## Results

All numbers are produced by the scripts in `scripts/` and stored in `results/`.

1. **Past forecasts were too narrow where it matters.** For the EIA gas price the posterior has a drift of -0.065 and a spread of 0.178 per sqrt(year) of horizon. On 55 held-out errors the 90% predictive interval covers 0.69 of them (a naive plus or minus 50% range covers 0.51) (`results/fit_checks.csv`).
2. **Two gas-price regimes.** The HMM on weekly TTF shocks selects two states by BIC (weekly shock sd 5.4% and 15.0%); 83% of the crisis weeks fall in the stressed state (`results/hmm_ttf_bic.csv`, `characterisation.json`). The mean reversion is weakly identified (kappa 0.0051 with standard error 0.0054), so the simulation is anchored at 35 EUR/MWh and a run with kappa doubled is stored. Simulated 2035 gas price quantiles 5/50/95%: 8.9/39/243 EUR/MWh.
3. **The characterisation changes the spread of cost more than its centre.** Mean (sd) of the system cost over 300 runs per method, bn EUR/year: A 41.7 (6.0), B 43.0 (8.8), C 45.4 (12.5). The 95th percentile of the cost per MWh is 103 under A, 114 under B and 135 EUR/MWh under C (`results/mc_summary.csv`).
4. **Some decisions are robust, some are not.** Offshore wind is never built in any run. Gas capacity above 40 GW in 99.7% of A runs and 83% of C runs. A fossil share of energy below 10% occurs in 0% of A runs and 12% of C runs. Battery power above 1 GW appears in 67%, 67% and 64% of runs under A, B and C but in 35% when the drift of the gas-price errors is left in (`results/decision_frequencies.csv`).
5. **A plan chosen under one characterisation costs more under another.** Out of 37 candidate capacity plans, the plan with the lowest mean regret under A has a mean regret of 2.7% of the cost in A worlds, 6.1% in B worlds and 18.3% in C worlds; the plan chosen under C has 8.3%, 6.7% and 12.5% (`results/cross_characterisation_regret.csv`). The regret of the best plan is an upper bound of the expected value of perfect information for this plan set: 1.1, 2.1 and 5.8 bn EUR/year in the A, B and C worlds (60 held-out scenarios each).
6. **Screening and decisions disagree.** Morris screening on method B ranks gas price, discount rate, onshore-wind cost and CO2 price highest for the cost per MWh (`results/morris_B.csv`), but the partial value of information about the inputs, computed from terciles of the 60 B scenarios, is concentrated in the gas price (0.9 bn EUR/year), demand (0.4) and the CO2 price (0.3); the capital costs of onshore wind, gas plants and batteries are worth about nothing for the plan (`results/evppi_B_terciles.csv`). Terciles of 60 scenarios are noisy: read the ordering, not the digits.

![capacity distributions](figures/capacity_distributions.png)

![characterisation](figures/characterisation.png)

## Limits and checks

- Stylised model: one node, one weather year, no existing fleet, no network, 6-hour steps; capacities are for a greenfield system.
- The EIA forecast errors are US data transferred to the German gas price as an assumption. The capital-cost revisions of technology-data mix re-estimation with a change of currency year, and the revisions of the technologies are almost perfectly correlated (mean pairwise correlation 0.94) because a common update drives most of them.
- Few independent observations: the 190 errors per series come from projections of many years that overlap in time, so the effective sample is small and dependent.
- The carbon price and the discount rate keep expert ranges in B and C because no comparable data were used.
- The decision comparison uses 37 candidate plans taken from earlier runs and 60 held-out scenarios per characterisation; 13 of 6,660 dispatch runs did not solve and are ignored in the means.
- No cross-check in a second language or second implementation of the Bayesian regression was run; its tests are on simulated data with known parameters.
- 13 automated tests (`pytest`): the normal-inverse-gamma update recovers known parameters and gives the same result sequentially and in one batch, predictive coverage on synthetic data, the t family wins on heavy tails, the HMM finds two regimes and BIC selects two and is stable over seeds, the simulation matches the stationary mixture, Iman-Conover keeps marginals and imposes the correlation, fixed capacities reproduce the optimum as a dispatch problem, a higher gas price lowers the fossil share.

## Reproduce

```
pip install -e ".[test]"
python scripts/01_download.py        # EIA retrospective and technology-data releases
python scripts/02_build_inputs.py    # needs the sibling repositories for TTF and German prices (paths in the script)
python scripts/03_characterise.py
python scripts/04_montecarlo.py      # 5 x 300 runs, 6 processes
python scripts/05_regret_matrix.py   # 6,660 dispatch runs, 7,736 s on 6 processes under load
python scripts/07_morris.py
python scripts/06_analysis.py
python examples/quickstart.py
pytest
```

Data come from the public sources listed in `scripts/01_download.py`; their own terms apply.

Code: MIT licence. Data keep the licences of their sources.
