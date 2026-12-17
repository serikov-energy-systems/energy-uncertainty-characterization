# Short review: characterising uncertainty in energy planning models

Scope: what kinds of uncertainty an energy system planning model has, how inputs are characterised today and what this study takes from the literature. It is a working note for the study, not a literature survey. The reading depth of every source is stated in the list at the end: for most entries only the abstract or the bibliographic record was read, and no claim below goes beyond that.

## 1. Types of uncertainty

Walker et al. (2003) separate uncertainty by location (where in the model it sits: context, model structure, inputs, parameters, outcomes), by level (from statistical uncertainty through scenario uncertainty to recognised ignorance) and by nature (lack of knowledge against natural variability). For an energy planning model this gives three working groups used in this study.

- **Parametric**: costs, fuel and carbon prices, demand, discount rate. Data on past values and past forecasts exist, so a distribution can be estimated. This is the part the study characterises.
- **Structural**: which technologies and constraints the model contains (here: one node, one weather year, no existing fleet). Not described by a distribution; handled by changing the model, which this study does not do.
- **Deep**: events with no usable record (policy regime, technology that does not yet exist). Scenarios are the usual tool; the study only touches it through the stressed regime of the gas price.

## 2. How inputs are characterised

1. **Expert ranges and scenarios.** A low and a high value per input, often symmetric around a central estimate, sampled uniformly or run as scenarios. Common in energy system optimisation studies and the baseline (method A) here. Its weakness is that the range is a convention: it carries no information about how large past errors were or about the horizon.
2. **Distributions from past forecast errors.** The error of earlier projections against what happened, by projection horizon. Kann and Weyant (2000) treat uncertainty analysis for large energy and economic policy models. The US Energy Information Administration publishes a retrospective comparison of its own projections with outcomes (EIA, Annual Energy Outlook Retrospective Review), which is the data for method B. Way et al. (2022) use probabilistic cost forecasts validated by backtesting on more than 50 technologies and compare them with scenario-based projections for solar, wind, batteries and electrolysers (abstract read).
3. **Bayesian updating.** Prior knowledge plus data gives a posterior and a posterior predictive distribution that reflects how little data exist. Used in method B for the drift and the volatility of the error as functions of the horizon.
4. **Regime models.** Hidden Markov models (Rabiner, 1989) and regime-switching time series (Hamilton, 1989) describe a series that moves between calm and stressed states. Used in method C for the shocks of the gas price.
5. **Dependence.** Inputs move together (cost revisions of all technologies shift with a common factor). Rank correlation can be imposed on a sampled design with the Iman and Conover (1982) method.

## 3. Propagation and decisions

Monte Carlo sampling with a Latin hypercube design; screening with elementary effects (Morris, 1991); comparison of plans by regret. DeCarolis et al. (2017) set out good practice for energy system optimisation modelling, which includes the treatment of uncertainty. Yue et al. (2018) review approaches to uncertainty assessment in energy system optimisation models. Moret et al. (2020) present a robust optimisation framework for strategic energy planning. Trutnevyte (2016) asks whether cost-optimal pathways approximate what happens in real transitions, which is a reason to look at distributions of decisions and not only at one optimum. The host model uses PyPSA (Brown et al., 2018).

## 4. What this study takes from it

- Parametric inputs are characterised from data where data exist (gas price, demand, six capital costs) and left as expert ranges where they do not (carbon price, discount rate), so the comparison shows what the data-based step changes.
- The decision of interest is the capacity plan, not the total cost: the comparison reports which decisions are robust to the characterisation and which are not.
- Structural and deep uncertainty are named and left out of scope.

## Sources and reading depth

| # | Source | Read |
|---|--------|------|
| 1 | Walker, Harremoës, Rotmans, van der Sluijs, van Asselt, Janssen, Krayer von Krauss (2003). Defining uncertainty: a conceptual basis for uncertainty management in model-based decision support. Integrated Assessment 4(1), 5-17. doi:10.1076/iaij.4.1.5.16466 | abstract |
| 2 | Yue, Pye, DeCarolis, Li et al. (2018). A review of approaches to uncertainty assessment in energy system optimization models. Energy Strategy Reviews 21. doi:10.1016/j.esr.2018.06.003 | title and record |
| 3 | DeCarolis, Daly, Dodds, Keppo et al. (2017). Formalizing best practice for energy system optimization modelling. Applied Energy. doi:10.1016/j.apenergy.2017.03.001 | title and record |
| 4 | Moret, Babonneau, Bierlaire, Maréchal (2020). Decision support for strategic energy planning: a robust optimization framework. European Journal of Operational Research 280, 539-554. doi:10.1016/j.ejor.2019.06.015 | title and record |
| 5 | Way, Ives, Mealy, Farmer (2022). Empirically grounded technology forecasts and the energy transition. Joule. doi:10.1016/j.joule.2022.08.009 | abstract |
| 6 | Trutnevyte (2016). Does cost optimization approximate the real-world energy transition? Energy. doi:10.1016/j.energy.2016.03.038 | title and record |
| 7 | Kann, Weyant (2000). Approaches for performing uncertainty analysis in large-scale energy/economic policy models. Environmental Modeling & Assessment. doi:10.1023/A:1019041023520 | title and record |
| 8 | Morris (1991). Factorial sampling plans for preliminary computational experiments. Technometrics. doi:10.1080/00401706.1991.10484804 | title and record |
| 9 | Iman, Conover (1982). A distribution-free approach to inducing rank correlation among input variables. Communications in Statistics, Simulation and Computation. doi:10.1080/03610918208812265 | title and record |
| 10 | Rabiner (1989). A tutorial on hidden Markov models and selected applications in speech recognition. Proceedings of the IEEE 77, 257-286. doi:10.1109/5.18626 | title and record |
| 11 | Hamilton (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. Econometrica 57, 357-384. doi:10.2307/1912559 | title and record |
| 12 | Brown, Hörsch, Schlachtberger (2018). PyPSA: Python for Power System Analysis. Journal of Open Research Software 6, 4. doi:10.5334/jors.188 | abstract |
| 13 | US Energy Information Administration, Annual Energy Outlook Retrospective Review (data workbook used in this study, https://www.eia.gov/outlooks/aeo/retrospective/) | workbook opened and tabulated |
| 14 | PyPSA technology-data, releases v0.3.0 to v0.16.0, file outputs/costs_2030.csv (https://github.com/PyPSA/technology-data) | files opened and tabulated |

The authors, years and DOIs were checked against the Crossref record on 17 December 2026. Statements in section 2 and 3 about what a title-only source contains are limited to its title; they are not a summary of its findings.
