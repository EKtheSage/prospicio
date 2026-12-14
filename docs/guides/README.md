# Guides

Explanations for actuaries, in prose, written around what the library does.
Each guide starts from a question an actuary asks (what is a reinsurance price,
how is a submission evaluated) and answers it with a running example, so a
reader who knows primary pricing can follow it without the reinsurance
vocabulary. The notebooks in [`examples/`](../../examples/README.md) are
worked analyses; the guides are the reading that goes before them.

The guides are also published on the [docs site](https://ekthesage.github.io/prospicio/),
in the Python site's User Guide beside the notebooks, which the site runs so
their results show there (the repository keeps the notebooks without outputs).
`cargo xtask python` builds that User Guide from this folder: every `.md` file
here but this README becomes a page, its first `#` heading the page's title,
and a link to a notebook in `examples/` points to the notebook's page.
The table of contents of both sites is [`toc.yml`](toc.yml) in this folder:
its sections (Start here, Basics, Fitting distributions, Reserving, Pricing,
Property catastrophe reinsurance, Capital modelling and allocation), in order,
each with its pages in reading order. A page is a guide here or a notebook in
`examples/`, so the notebooks sit in the section of their subject, not in a
section of their own. The Python site's sidebar shows the sections and pages
in that order (`cargo xtask python` numbers the staged files). The R twins
(the `.qmd` files) are pages too, under "Articles" on the R site:
`cargo xtask r` stages each one as a pkgdown article and writes the articles
index from `toc.yml`, with the pages that have an R twin. A new guide or
notebook needs an entry in `toc.yml`; both builds fail with a list of the
files that are missing from it or that it names but are not there.
The [reading list](reading-list.md) groups the source texts in the same
sections.

Every guide's code is tested. `python/tests/test_guides.py` runs each guide's
```` ```python ```` blocks in order in one namespace, and when a block is
followed by a ```` ```text ```` block, requires the block to print exactly that
text, so a number in a guide cannot go stale when the library changes. A
great_tables table on a block's last line prints as its column labels and
formatted cells, so a table's numbers are checked the same way. A block
marked ```` ```python no-run ```` is shown but not run. To run the tests:

```sh
cd python
maturin develop
pytest tests/test_guides.py
```

Looking for the guide that follows a particular text (a CAS monograph, a book)? See [`reading-list.md`](reading-list.md), which maps each source to its guides, its knowledge file and the open issues.

Start here, in this order:

1. [`a-first-course.md`](a-first-course.md), a first course for a student or
   new analyst: the ideas from a loss distribution to allocation, two worked
   decisions and a ten-step checklist.
2. [`examples/reading_path.ipynb`](../../examples/reading_path.ipynb), the same
   ideas on a realistic book: it carries one small book through seven stations
   (severity and counts, the aggregate distribution, layer pricing, the
   indication, reserving, risk loads and allocation, and the Bayesian and GLM
   guides) and names the guides to read at each. Its R twin is
   [`examples/reading_path.qmd`](../../examples/reading_path.qmd).
3. [`choosing-a-method.md`](choosing-a-method.md), which maps each situation (a
   rate indication, a per-risk or casualty layer, a catastrophe cover, a quota
   share, a stop loss, a reserve, capital) to the method and the calls, and
   sends you to the guide that goes deeper.

| Guide | What it answers |
|---|---|
| [`a-first-course.md`](a-first-course.md) | A first course, from premium and losses to a priced book: a loss as a distribution, the aggregate loss by FFT, why a price exceeds the mean, distortions, diversification and the allocation methods; then two decisions on small books (whether to write a new unit, which treaty a cedant should buy) and a ten-step checklist with a template for your own data |
| [`choosing-a-method.md`](choosing-a-method.md) | Which prospicio tool for which job: a decision table over the situations an actuary meets, the calls, the traps and where the library stops |

**Pricing**

| Guide | What it answers |
|---|---|
| [`reinsurance-price.md`](reinsurance-price.md) | What a reinsurance price is: what is priced and what comes out, the technical premium of an excess of loss layer and a quota share, how price follows a risk profile without a rating plan, a contract alone and in a book, hard and soft markets, what the reinsurer decides, and what the model leaves out |
| [`submission-schema.md`](submission-schema.md) | What a submission's files hold, column by column (type, unit, meaning, which calls read it), the checks a file must pass before an analysis uses it, and the tidy tables a deal analysis writes for the investor report template (`examples/templates/`), with a quota share for an ILS investor run from the sample submission to the report |
| [`experience-and-exposure-rating.md`](experience-and-exposure-rating.md) | Rating a layer from the cedant's own losses (preparing them as-if for currency, development, trend and an index clause, then the burning cost, as-if history under past programs, a fitted Pareto), from its exposure (curves, increased limit factors, risk profiles), and how to blend the two |
| [`logistic-credibility.md`](logistic-credibility.md) | Logistic credibility with temporal decay (Morris 2026) on a synthetic 36-account commercial fleet portfolio: response and family choice, fitting on earlier years, pricing 2025 renewals without future-outcome leakage (including a missing policy year and an unseen account), checking a renewal blend by hand, out-of-time evaluation, and comparing Bayesian conservative rates `R*(0.95)` against the 95th percentile of a future annual loss ratio |
| [`risk-loads-and-distortions.md`](risk-loads-and-distortions.md) | Which risk load or distortion to use (constant cost of capital, proportional hazard, Wang, TVaR and others), how to calibrate it to quotes, and how to price a contract in a portfolio |
| [`capital-modeling-monograph-15.md`](capital-modeling-monograph-15.md) | CAS Monograph 15 (Major and Mildenhall) reproduced: the InsCo example priced by five distortions and allocated to units, the 35 xs 65 reinsurance decision, and the correlated three-unit book, with the monograph's printed numbers beside prospicio's |
| [`capital-modeling-monograph-15-theory.md`](capital-modeling-monograph-15-theory.md) | CAS Monograph 15, chapters 3 and 4: VaR and TVaR by the monograph's algorithms, coTVaR, the pentagon, pricing layers, the five calibrated distortions and their event weights, the natural allocation by hand and by `Portfolio`, and the industry standard approach, on InsCo with the printed tables beside prospicio's |
| [`capital-modeling-monograph-15-applications.md`](capital-modeling-monograph-15-applications.md) | CAS Monograph 15, chapters 5 and 6: performance by unit, the 35 xs 65 reinsurance decision, new business and acquisition pricing, portfolio optimization by grid search, and choosing a distortion from the range of unit premiums (`premium_bounds`), with the printed tables beside prospicio's |
| [`capital-modeling-monograph-15-practice.md`](capital-modeling-monograph-15-practice.md) | CAS Monograph 15, chapters 1, 2 and 7: the parts of a capital model mapped to prospicio, InsCo's simulation table and funding equation, loss ratio, leverage and return by unit, reinsurance as a negative unit, the capital structure and pro forma statements for every outcome, back testing by PIT, and section 7.3's platform checklist answered for prospicio |
| [`capital-modeling-monograph-15-iman-conover.md`](capital-modeling-monograph-15-iman-conover.md) | CAS Monograph 15, chapter 8: parameter uncertainty, Iman-Conover Examples 1 and 2 (achieved correlations against sampling ranges, the algorithm by hand, t scores, the normal copula, block Iman-Conover by `reorder_groups`), capital by layer (Tables 8.8 to 8.11) and Bodoff's allocation (Table 8.12), with the printed numbers beside prospicio's |
| [`esg-multi-year-projection.md`](esg-multi-year-projection.md) | A five-year DFA: an economic scenario generator (Vasicek short rate, inflation and superimposed inflation, correlated), a company's premium, losses, reserves, assets and tax along each path, ruin and capital breach with their standard errors, losses that move with the index by a copula, the underwriting cycle and dividend and injection rules |
| [`pricing-insurance-risk-case-studies.md`](pricing-insurance-risk-case-studies.md) | The case studies of *Pricing Insurance Risk* (Mildenhall and Major): Discrete, Tame, Cat/Non-Cat gross and net of an aggregate cover, Hurricane/SCS gross and net of an occurrence cover, each priced by five distortions and allocated to units, with `aggregate` 0.30.1's numbers beside prospicio's |
| [`pir-price-allocation.md`](pir-price-allocation.md) | Part III of *Pricing Insurance Risk* (Mildenhall and Major): the classical allocations (haircut, equal risk, coTVaR, Merton-Perold, Shapley, covariance), equal priority, the natural allocation linear and lifted, margin and capital by unit, Bodoff's percentile layer of capital, pricing bounds, with the book's printed numbers beside prospicio's |
| [`pir-price-allocation-practice.md`](pir-price-allocation-practice.md) | *Pricing Insurance Risk* in practice: the Cat/Non-Cat case study allocated by chapter 13's nine classical recipes and by chapter 15's natural allocation and PLC (Tables 13.3, 15.36, 15.39), and chapter 19's test of a reinsurance cover, with the book's printed numbers beside prospicio's |
| [`pir-risk-measures.md`](pir-risk-measures.md) | *Pricing Insurance Risk* (Mildenhall and Major), Part I: risk represented two ways, quantiles and VaR, a hurricane PML table, VaR's failures of subadditivity and the worst VaR by rearrangement, TVaR and CTE, VaR, TVaR and EPD for the Tame and Cat/Non-Cat case studies, the properties of risk measures, and how a `Distortion` represents a spectral risk measure, with the book's printed numbers beside prospicio's |
| [`pir-portfolio-pricing.md`](pir-portfolio-pricing.md) | *Pricing Insurance Risk*, Part II: the portfolio constant cost of capital price, ten classical premium principles stand-alone and pooled, ruin theory and the natural scale of a market, Bernoulli layer statistics, the five distortions and the Blend calibrated and applied to each unit, gross and net, with the book's printed numbers beside prospicio's |
| [`ratemaking-werner-modlin.md`](ratemaking-werner-modlin.md) | Werner and Modlin's *Basic Ratemaking* (CAS study note), the steps of the overall rate indication reproduced: dates on the book's half-month grid, policy-level earned exposure (exact-day, half-month and twenty-fourths), premium at the current rate level by the parallelogram method, premium and loss trend fits, loss development, expenses and the permissible loss ratio, and limited fluctuation and Bühlmann credibility, with the book's printed numbers beside prospicio's |
| [`ratemaking-werner-modlin-indications.md`](ratemaking-werner-modlin-indications.md) | Werner and Modlin's three worked indications end to end (Appendix A auto by the loss ratio method, B homeowners by the pure premium method, C medical malpractice with a net trend), chapter 11's increased limits and deductibles, and every place the book's rounding moves a printed digit |
| [`glm-to-comprehensive-pricing-chalk.md`](glm-to-comprehensive-pricing-chalk.md) | CAS Monograph 16 (Chalk, Deacon, Guillen and Martinelli), chapters 3 to 6: pseudo-R2 and folds from the policy number, null, baseline and boosting benchmark models, ridge, lasso and the penalty chosen by cross-validation, step functions picked by the lasso against a GAM, and credibility-weighted target encoding of a 300-level make, on a simulated portfolio with a known truth and with the monograph's printed worked examples beside prospicio's |
| [`glm-to-comprehensive-pricing-chalk-2.md`](glm-to-comprehensive-pricing-chalk-2.md) | CAS Monograph 16, chapters 7 to 10: highly correlated features under a GLM, ridge and the lasso, the chapter 8 offset example reproduced from its printed cell counts, offsets and residuals in two-stage models, learning from a boosting model (permutation importance, partial dependence, an interaction screen), and ratemaking challenges |
| [`glm-ratemaking-goldburd.md`](glm-ratemaking-goldburd.md) | CAS Monograph 5 (Goldburd, Khare, Tevet and Guller), part 1: the GLM as a multiplicative rating plan, base levels, offsets and weights, Poisson, negative binomial, gamma, inverse Gaussian and Tweedie, the F-test, AIC and BIC, with the monograph's printed arithmetic beside prospicio's |
| [`glm-ratemaking-goldburd-validation.md`](glm-ratemaking-goldburd-validation.md) | CAS Monograph 5, part 2: partial residuals, bins, polynomials, hinges and GAM splines, interactions, deviance and binned working residuals, holdout lift, double lift and loss ratio charts, the Gini index and ROC, stability and the elastic net |

**Property catastrophe reinsurance**

Read in order; each page builds on the one before it.

| Guide | What it answers |
|---|---|
| [`cat-0-overview.md`](cat-0-overview.md) | A property-catastrophe track on one synthetic book: Larkspur Re, a fictional reinsurer, renews five contracts for three cedents; the story, the four data files, the pages in order and the notation they share. |
| [`cat-1-loss-tables.md`](cat-1-loss-tables.md) | What the cat model hands over: year event loss tables, year loss tables and event loss tables, secondary uncertainty, reading a YELT into prospicio with its checks, event times, and an ELT reconciled with the simulated years. |
| [`cat-2-risk-metrics.md`](cat-2-risk-metrics.md) | How bad a cedent's year can get: VaR and TVaR on simulated years and the quantile conventions behind them (Hyndman and Fan), a window TVaR, occurrence and aggregate exceedance curves, return-period losses, and how often a layer is attached or used up. |
| [`cat-3-contract-terms.md`](cat-3-contract-terms.md) | Cat contracts in code: the hours clause, occurrence layers with paid reinstatements, a capped quota share, an aggregate cover and the losses it sees, the contract year, and surplus and per-risk covers beside a cat program. |
| [`cat-4-programs.md`](cat-4-programs.md) | Stacked covers and who keeps what: layers in a program, a signed line against the whole layer, a quota share inuring to a cat cover, what an aggregate cover can reach, a split by peril, and a retro on the reinsurer's own deals. |
| [`cat-5-beyond-loss.md`](cat-5-beyond-loss.md) | The money around the loss: reinstatement premium and the season, ceding and profit commissions, sliding scales and brokerage, a no-claims bonus over one year and over several, and the reinsurer's deal ledger. |
| [`cat-6-pricing.md`](cat-6-pricing.md) | A price for one cat layer: cost of capital and distortion prices, the technical quote with expenses and brokerage, the reinstatement premium inside the price by a root-find, sensitivities, and whether the market price is adequate. |
| [`cat-7-portfolio.md`](cat-7-portfolio.md) | The reinsurer's whole book: five deals on shared simulated years, the book's tail, Euler capital allocation and diversification, the book priced on its capital, marginal prices of a new deal, and a return on allocated capital. |

**Distributions**

| Guide | What it answers |
|---|---|
| [`severity-and-frequency.md`](severity-and-frequency.md) | Choosing and fitting a severity and a claim count: lognormal, Pareto family, mixtures, censoring and truncation, and count families by dispersion |
| [`aggregate-distributions.md`](aggregate-distributions.md) | The distribution of a year's total loss: FFT, Panjer, simulation or moments, the grid, and when each is exact, fast or unsafe |
| [`prospicio-for-aggregate-users.md`](prospicio-for-aggregate-users.md) | The twenty-minute tour of Mildenhall's `aggregate` package run in prospicio: the same books, with both libraries' numbers side by side, a DecL-to-prospicio table, and grid auditing |
| [`distributions-for-actuaries-claim-size.md`](distributions-for-actuaries-claim-size.md) | CAS Monograph 2 (Bahnemann), chapters 2, 5 and 6 reproduced: limited expected values, fits to grouped, censored and truncated data, excess severity and layers, the leveraging effect of inflation, increased limit factors with ALAE and risk loads, and straight, franchise and diminishing deductibles, with the monograph's printed numbers beside prospicio's |
| [`distributions-for-actuaries-counts-aggregates.md`](distributions-for-actuaries-counts-aggregates.md) | CAS Monograph 2 (Bahnemann), chapters 3 and 4 and its aggregate limits reproduced: Poisson, mixed Poisson and negative binomial counts with contagion, aggregate moments and moment-matched approximations against Panjer's recursion, the FFT and simulation, and aggregate limits priced exactly and by the monograph's shifted gamma |

**Reserving**

| Guide | What it answers |
|---|---|
| [`reserving-methods.md`](reserving-methods.md) | Which reserving method when: chain ladder, Mack, Bornhuetter-Ferguson, bootstraps, Bayesian models, tails and the one-year view, with the reserve's uncertainty as a distribution, and the completed triangle with each projected cell's range from a bootstrap |
| [`reserving-meyers.md`](reserving-meyers.md) | CAS Monograph 8 (Meyers) reproduced: from Mack and the ODP bootstrap to the Bayesian CRC, CSR and CAY models, what each changes, the validation by the outcome's percentile, p-p plots and the KS test, and his printed results on group 353 beside prospicio's with their Monte Carlo error, and CRC's completed triangle, each projected cell's range against the outcome of the lower triangle |
| [`reserving-compartmental.md`](reserving-compartmental.md) | Gesmann and Morris' hierarchical compartmental models 1 and 2 on company 337: paid and outstanding as two compartments with reporting and payment rates, the prior predictive check, both fits with the paper's printed posteriors beside prospicio's, the fitted development and test diagonal, the reserve against the outcome, why their elpd_loo values do not compare, and the one-year view |
| [`reserving-friedland.md`](reserving-friedland.md) | Friedland's *Estimating Unpaid Claims Using Basic Techniques* (CAS) reproduced on its own data: age-to-age averages and selected factors, the development, expected claims, Bornhuetter-Ferguson, Benktander and Cape Cod techniques on U.S. Industry Auto and XYZ Insurer, and the book's reasonableness checks, with its printed ultimates and IBNR beside prospicio's and the rounding conventions that explain every difference, and the completed paid triangle of the development and Bornhuetter-Ferguson techniques |
| [`plotting-results.md`](plotting-results.md) | How to plot a cumulative triangle and compare ultimate loss ratios, then check premium trends, held-out claim frequencies and Bayesian fits |
| [`reserving-taylor-mcguire.md`](reserving-taylor-mcguire.md) | CAS Monograph 3 (Taylor and McGuire) reproduced: the chain ladder as an over-dispersed Poisson GLM, its prediction error by the delta method and the parametric bootstrap, residual diagnostics and heat maps, and the reduced models with accident-year and development-year curves and interactions, with the monograph's printed numbers beside prospicio's |
| [`reserving-industry-prior.md`](reserving-industry-prior.md) | An industry prior for a thin program from a Schedule P line fetched at run time: one triangle per company, `IndustryPrior` and its report, what `min_developed` and `subtract_process` change, a four-origin program with `at_age` and the tail outside the model, and every company of four lines held out in turn: the prior steadies a weak triangle, gains little on the chain ladder, and its intervals are too narrow |
| [`reserving-excess-layers.md`](reserving-excess-layers.md) | Excess-layer loss development: why a layer develops slowly and its own triangle is sparse, layer factors from the ground-up triangle and a severity (scale shift, Pareto shape drift) with Bloom and Patrik's, Pinto and Gogol's and Bear's printed factors beside prospicio's, the derived pattern in the chain ladder, Mack, BF and Cape Cod, credibility blending with the layer's own development, and a BF prior from the layer share, Bayesian with `LayerSharePrior` |
| [`ifrs17-measurement.md`](ifrs17-measurement.md) | IFRS 17 for a group of contracts, period by period: recognition and the CSM (Examples 1A and 1B), a year rolled forward with its reconciliations (Example 2), the state saved as JSON, a change in estimates that makes the group onerous, the OCI option, the premium allocation approach and a reinsurance contract held with its loss-recovery component |

## R versions

Every guide below has an R twin, a Quarto document next to it with the same name
and the same sections, models and numbers, written with the R package like the R
twins in [`examples/`](../../examples/README.md):

| R twin | Python guide |
|---|---|
| [`a-first-course.qmd`](a-first-course.qmd) | `a-first-course.md` |
| [`prospicio-for-aggregate-users.qmd`](prospicio-for-aggregate-users.qmd) | `prospicio-for-aggregate-users.md` |
| [`capital-modeling-monograph-15.qmd`](capital-modeling-monograph-15.qmd) | `capital-modeling-monograph-15.md` |
| [`capital-modeling-monograph-15-theory.qmd`](capital-modeling-monograph-15-theory.qmd) | `capital-modeling-monograph-15-theory.md` |
| [`capital-modeling-monograph-15-applications.qmd`](capital-modeling-monograph-15-applications.qmd) | `capital-modeling-monograph-15-applications.md` |
| [`capital-modeling-monograph-15-practice.qmd`](capital-modeling-monograph-15-practice.qmd) | `capital-modeling-monograph-15-practice.md` |
| [`capital-modeling-monograph-15-iman-conover.qmd`](capital-modeling-monograph-15-iman-conover.qmd) | `capital-modeling-monograph-15-iman-conover.md` |
| [`pricing-insurance-risk-case-studies.qmd`](pricing-insurance-risk-case-studies.qmd) | `pricing-insurance-risk-case-studies.md` |
| [`pir-price-allocation.qmd`](pir-price-allocation.qmd) | `pir-price-allocation.md` |
| [`pir-price-allocation-practice.qmd`](pir-price-allocation-practice.qmd) | `pir-price-allocation-practice.md` |
| [`distributions-for-actuaries-claim-size.qmd`](distributions-for-actuaries-claim-size.qmd) | `distributions-for-actuaries-claim-size.md` |
| [`distributions-for-actuaries-counts-aggregates.qmd`](distributions-for-actuaries-counts-aggregates.qmd) | `distributions-for-actuaries-counts-aggregates.md` |
| [`ratemaking-werner-modlin.qmd`](ratemaking-werner-modlin.qmd) | `ratemaking-werner-modlin.md` |
| [`ratemaking-werner-modlin-indications.qmd`](ratemaking-werner-modlin-indications.qmd) | `ratemaking-werner-modlin-indications.md` |
| [`reserving-methods.qmd`](reserving-methods.qmd) | `reserving-methods.md` |
| [`reserving-friedland.qmd`](reserving-friedland.qmd) | `reserving-friedland.md` |
| [`plotting-results.qmd`](plotting-results.qmd) | `plotting-results.md` |
| [`reserving-taylor-mcguire.qmd`](reserving-taylor-mcguire.qmd) | `reserving-taylor-mcguire.md` |
| [`reserving-meyers.qmd`](reserving-meyers.qmd) | `reserving-meyers.md` |
| [`glm-ratemaking-goldburd.qmd`](glm-ratemaking-goldburd.qmd) | `glm-ratemaking-goldburd.md` |
| [`glm-ratemaking-goldburd-validation.qmd`](glm-ratemaking-goldburd-validation.qmd) | `glm-ratemaking-goldburd-validation.md` |
| [`glm-to-comprehensive-pricing-chalk.qmd`](glm-to-comprehensive-pricing-chalk.qmd) | `glm-to-comprehensive-pricing-chalk.md` |
| [`glm-to-comprehensive-pricing-chalk-2.qmd`](glm-to-comprehensive-pricing-chalk-2.qmd) | `glm-to-comprehensive-pricing-chalk-2.md` |
| [`pir-portfolio-pricing.qmd`](pir-portfolio-pricing.qmd) | `pir-portfolio-pricing.md` |
| [`pir-risk-measures.qmd`](pir-risk-measures.qmd) | `pir-risk-measures.md` |
| [`reserving-compartmental.qmd`](reserving-compartmental.qmd) | `reserving-compartmental.md` |
| [`reserving-excess-layers.qmd`](reserving-excess-layers.qmd) | `reserving-excess-layers.md` |
| [`reserving-industry-prior.qmd`](reserving-industry-prior.qmd) | `reserving-industry-prior.md` |
| [`cat-0-overview.qmd`](cat-0-overview.qmd) | `cat-0-overview.md` |
| [`cat-1-loss-tables.qmd`](cat-1-loss-tables.qmd) | `cat-1-loss-tables.md` |
| [`cat-2-risk-metrics.qmd`](cat-2-risk-metrics.qmd) | `cat-2-risk-metrics.md` |
| [`cat-3-contract-terms.qmd`](cat-3-contract-terms.qmd) | `cat-3-contract-terms.md` |
| [`cat-4-programs.qmd`](cat-4-programs.qmd) | `cat-4-programs.md` |
| [`cat-5-beyond-loss.qmd`](cat-5-beyond-loss.qmd) | `cat-5-beyond-loss.md` |
| [`cat-6-pricing.qmd`](cat-6-pricing.qmd) | `cat-6-pricing.md` |
| [`cat-7-portfolio.qmd`](cat-7-portfolio.qmd) | `cat-7-portfolio.md` |
| [`ifrs17-measurement.qmd`](ifrs17-measurement.qmd) | `ifrs17-measurement.md` |
| [`esg-multi-year-projection.qmd`](esg-multi-year-projection.qmd) | `esg-multi-year-projection.md` |
| [`logistic-credibility.qmd`](logistic-credibility.qmd) | `logistic-credibility.md` |

Each R chunk is followed by the text it prints, and
`R/prospicio/tests/test-guides.R` (run by CI's R job with the other R tests) runs
every `.qmd` here and requires each chunk to print exactly that text. The `.qmd`
files are the R site's articles (`R/prospicio/_pkgdown.yml` holds the rest of the site's configuration):
`cargo xtask r` copies each into `R/prospicio/vignettes/articles` (gitignored)
as R Markdown before pkgdown builds the site, with links to a Python guide
pointing to its page on the Python site and links to a sibling `.qmd` to its
article. The site does not run a guide's chunks; it shows each with the text
block that the harness checks. The articles index is generated from [`toc.yml`](toc.yml), so it lists the
guides and notebooks in the same sections and order as the Python site. With the R package installed, render one
with `quarto render docs/guides/prospicio-for-aggregate-users.qmd`, or check them
all from the repository root with `Rscript R/prospicio/tests/test-guides.R`.
Two blocks in `reserving-meyers` (the heavy Bayesian fits) are plain code fences
with recorded numbers, which neither harness re-runs.

Money in the guides is in millions of a synthetic currency, and every example is
synthetic. The guides write about the library and do not change it; a gap found
while writing one becomes an issue for the lane that owns the code
(`AGENTS.md`).

## Writing style

A guide tells what prospicio does and how to use it.

- Do not write about what prospicio does not do.
- Put a gap in an issue for the lane that owns the code. Do not put the gap in a guide.
- Keep a limit in a guide only when it prevents a wrong result. Write it as one plain fact.
- Use established actuarial terms, name each action or quantity directly, and keep literal argument names in code.
- Write explanatory text in ASD-STE100 Simplified Technical English, in its flavored mode. Use short sentences, the active voice and one instruction in each sentence.
- Do not change code blocks or the output blocks that the test harnesses check.

An optional local check is `ste-lint.py` from the user's `asd-ste100` skill. CI does not run it.

## Figures and tables

Show a result as a figure or a formatted table when a reader compares many
numbers: a fit against the data, a distribution, values by band or by year.
Print a single number or a short sentence; show three or more rows of numbers
as a table. A book-against-prospicio comparison is a table with a `book` and a
`prospicio` column.

- A guide that draws them holds the line `<!-- site: execute -->`, and so
  does its R twin. The Python site then runs the guide's `python` blocks
  (`cargo xtask python`) and the R site the twin's chunks (`cargo xtask r`),
  and each shows their output in place of the checked `text` blocks. The
  other guides are shown as written.
- Draw with plain matplotlib, at most three series a panel. Leave the colours
  at their defaults, and use greys (`color="0.75"`) for data in the
  background. `docs/guides/site/figures.py` maps the colours to the site's
  light and dark modes. Do not call `plt.show()`.
- In the R twin, draw with plain ggplot2 and print the plot. Leave the
  colours at their defaults and use greys (`"grey75"`) for data in the
  background; `docs/guides/site/figures.R` maps them to the R site's modes.
  Attach ggplot2 with `library(ggplot2, exclude = "layer")`: its `layer()`
  would mask prospicio's.
- An executed R twin calls `library(prospicio)` itself. The site renders it
  as an article on its own, with nothing attached; `test-guides.R` checks
  the line.
- Lay out a table with great_tables (`GT`) on a pandas DataFrame, or gt
  (`gt()`) on a data frame in R, with a title and the units. Make the table
  the block's last expression (the chunk's last value in R) and follow the
  block with a `text` block: the tests print the table as its column labels
  and formatted cells (the stub left-aligned, the other columns
  right-aligned, two spaces apart) and compare that text, so every number in
  the table is checked. Format the numbers (`fmt_number`) to the digits the
  reader needs; those are the digits CI checks.
- Draw every figure from values the guide computes. CI runs the code under
  `python/tests/test_guides.py` and `R/prospicio/tests/test-guides.R`, so a
  figure cannot fail silently.
