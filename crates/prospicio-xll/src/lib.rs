//! prospicio as an Excel add-in: an XLL for 64-bit Excel on Windows
//! (`docs/design/xll.md`).
//!
//! Thin wrappers only, as in the Python and R bindings. The crate has two
//! halves:
//!
//! - a portable core: worksheet values ([`sheet`]), the functions on them
//!   ([`reserving`], [`pricing`]) and the catalogue Excel registers ([`FUNCTIONS`]),
//!   tested with plain `cargo test` on any host;
//! - the Excel C API layer (`xll`, Windows only): XLOPER12 conversion, the
//!   exported functions and `xlAutoOpen`, which registers the catalogue.
//!
//! Build the add-in with `cargo xtask xll` (or `cargo build --release -p
//! prospicio-xll --target x86_64-pc-windows-msvc`, or `-gnu` from Linux)
//! and rename `prospicio_xll.dll` to `prospicio.xll`.

pub mod aggregate;
pub mod allocation;
pub mod bayes;
pub mod cashflow;
pub mod cat;
pub mod chf;
pub mod completed;
pub mod copulas;
pub mod counts;
pub mod credibility;
pub mod curves;
pub mod diagnostics;
pub mod diagonal;
pub mod distortions;
pub mod evt;
pub mod exhibits;
pub mod expenses;
pub mod experience;
pub mod exposure;
pub mod fitting;
pub mod glm;
pub mod jobs;
pub mod layers;
pub mod odp_glm;
pub mod paid_incurred;
pub mod payout;
pub mod pnl;
pub mod pricing;
pub mod quote;
pub mod ratemaking;
pub mod regression;
pub mod reserving;
pub mod sheet;
pub mod terms;
pub mod tower_panel;
pub mod triangles;
#[cfg(windows)]
mod xll;

use sheet::{Grid, Value};

/// One worksheet argument.
#[derive(Debug)]
pub struct Arg {
    pub name: &'static str,
    pub help: &'static str,
}

/// The error for an option name not in a core enum's `NAMES` (#834): one
/// message format, `arg must be "a", "b" or "c", got "x"`.
pub(crate) fn unknown_name<T>(arg: &str, got: &str, names: &[(&str, T)]) -> String {
    let quoted: Vec<String> = names.iter().map(|(n, _)| format!("{n:?}")).collect();
    let list = match quoted.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
        None => String::new(),
    };
    format!("{arg} must be {list}, got {got:?}")
}

/// One worksheet function: its exported symbol, its name in Excel, its
/// help and arguments, and the call on worksheet values.
#[derive(Debug)]
pub struct Function {
    pub symbol: &'static str,
    pub name: &'static str,
    pub help: &'static str,
    pub args: &'static [Arg],
    pub run: fn(&[Grid]) -> Result<Grid, String>,
}

/// The groups of the catalogue (`docs/design/xll.md`, decision 47): the
/// word after `PRO.` names one, and each is a category of its own in
/// Excel's Insert Function dialog.
pub const GROUP_CATEGORIES: &[(&str, &str)] = &[
    ("RES", "Prospicio \u{2013} Reserving"),
    ("PRC", "Prospicio \u{2013} Pricing"),
    ("CAP", "Prospicio \u{2013} Capital"),
];

/// The category of the functions every group uses (severities, EVT
/// tails, triangle helpers, dates and the version), which keep a name
/// without a group.
pub const COMMON: &str = "Prospicio \u{2013} Common";

/// The first words of the names in [`COMMON`].
pub const COMMON_PREFIXES: &[&str] = &["SEV", "EVT", "TRI", "VERSION", "YEARFRACTION", "REVERSE"];

impl Function {
    /// The function's category in Excel's Insert Function dialog.
    pub fn category(&self) -> &'static str {
        let group = self.name.split('.').nth(1).unwrap_or("");
        GROUP_CATEGORIES
            .iter()
            .find(|(g, _)| *g == group)
            .map_or(COMMON, |(_, category)| category)
    }
}

/// The add-in's name in Excel's Add-ins dialog.
pub const ADDIN_NAME: &str = "prospicio";

const TERM_LOSSES: Arg = Arg {
    name: "losses",
    help: "Ceded losses: one row a term (a simulated path), one column a year in order",
};
const CARRY_YEARS: Arg = Arg {
    name: "carry_years",
    help: "Later years a carried amount may be used in, then dropped (until used up if omitted)",
};
const COPULA_FAMILY: Arg = Arg {
    name: "family",
    help: "gaussian, t, clayton, gumbel, frank or joe",
};
const COPULA_PARAMETER: Arg = Arg {
    name: "parameter",
    help: "gaussian and t: a correlation for every pair, or a square correlation matrix; clayton, gumbel, frank, joe: theta",
};
const DATA: Arg = Arg {
    name: "data",
    help: "The losses: a range; blank cells are skipped",
};
const TRIANGLE: Arg = Arg {
    name: "triangle",
    help: "Cumulative values: one row per origin (oldest first), one column per age; blank where unobserved",
};
const SELECTED: Arg = Arg {
    name: "selected",
    help: "Selected factors, one cell per triangle column (or at pattern_ages); a blank keeps the estimate",
};
const SELECTED_AGES: Arg = Arg {
    name: "pattern_ages",
    help: "Each selected value's age in months, such as 3, 6, 9, ... for a monthly pattern on the triangle's 12, 24, ... columns; omitted for 12, 24, ... by cell",
};
const KIND: Arg = Arg {
    name: "kind",
    help: "How selected is expressed: \"ldf\" (age-to-age, default), \"cdf\" (to ultimate) or \"percent\" (developed)",
};
const WEIGHT: Arg = Arg {
    name: "weight",
    help: "Weight on the selected factors against the estimates, 0 to 1; 1 if omitted",
};
const SIGMA: Arg = Arg {
    name: "sigma",
    help: "How Mack's last sigma is filled in: \"log-linear\" (default) or \"mack\" (Mack 1993)",
};
const AVERAGE: Arg = Arg {
    name: "average",
    help: "volume (default), simple, regression or geometric; or a row: kind, n_periods (latest calendar periods), drop_high, drop_low (link ratios left out at each age)",
};
const ODP_AVERAGE: Arg = Arg {
    name: "average",
    help: "Link ratios kept: a row \"volume\", n_periods (latest calendar periods), drop_high, drop_low; all of them if omitted",
};
const TAIL: Arg = Arg {
    name: "tail",
    help: "A tail factor to ultimate, or \"exponential\", \"inverse_power\", \"bondy\" or \"log-linear\" (R's tail = TRUE); omitted for none",
};
const PAID: Arg = Arg {
    name: "paid",
    help: "Cumulative paid: one row per origin (oldest first), one column per age; blank where unobserved",
};
const INCURRED: Arg = Arg {
    name: "incurred",
    help: "Cumulative incurred, the same size as paid and observed at the same cells",
};
const MUNICH_SIGMA: Arg = Arg {
    name: "sigma",
    help: "How Mack's last sigma is filled in: \"log-linear\" (default) or \"mack\"; or two cells, paid then incurred",
};
const TAIL_PAID: Arg = Arg {
    name: "tail_paid",
    help: "The paid tail: a factor, or \"log-linear\" (R's tailP = TRUE), \"exponential\", \"inverse_power\" or \"bondy\"; omitted for none",
};
const TAIL_INCURRED: Arg = Arg {
    name: "tail_incurred",
    help: "The incurred tail, as tail_paid",
};
const PIC_SIGMA: Arg = Arg {
    name: "sigma",
    help: "Paid standard deviations, one per development period; omitted to estimate them",
};
const PIC_TAU: Arg = Arg {
    name: "tau",
    help: "Incurred standard deviations, one per development period but the last; omitted to estimate them",
};
const PIC_EXTRAPOLATION: Arg = Arg {
    name: "extrapolation",
    help: "How the last estimated sigma and tau are filled in: \"log-linear\" (default, R's) or \"mack\"",
};
const PIC_CONVENTION: Arg = Arg {
    name: "convention",
    help: "\"model\" (default, the model's posterior) or \"r\" (R ChainLadder's PaidIncurredChain exactly)",
};
const PHI_MEAN: Arg = Arg {
    name: "phi_mean",
    help: "Prior means of the paid log link parameters, one per development period; omitted for non-informative",
};
const PHI_SD: Arg = Arg {
    name: "phi_sd",
    help: "Their prior standard deviations, given with phi_mean",
};
const PSI_MEAN: Arg = Arg {
    name: "psi_mean",
    help: "Prior means of the incurred log link parameters, one per development period but the last; omitted for non-informative",
};
const PSI_SD: Arg = Arg {
    name: "psi_sd",
    help: "Their prior standard deviations, given with psi_mean",
};
const ORIGINS: Arg = Arg {
    name: "origins",
    help: "Origin labels, one per triangle row; omitted for 1, 2, ...",
};
const RESIDUALS_BY: Arg = Arg {
    name: "by",
    help: "cell (default: a row per observed increment), or origin, development or calendar for the count, mean and SD of each group's standardized deviance residuals",
};

const SIMS: Arg = Arg {
    name: "sims",
    help: "Number of simulations, 10000 if omitted (at most 1000000)",
};
const NESTED_FAMILY: Arg = Arg {
    name: "family",
    help: "\"clayton\" (lower-tail dependence) or \"gumbel\" (upper-tail), the same at every node",
};
const NESTED_NODES: Arg = Arg {
    name: "nodes",
    help: "One row per node: its name, its parent's name (blank for the root) and theta; a child's theta at least its parent's",
};
const NESTED_MEMBERS: Arg = Arg {
    name: "members",
    help: "A row or column with the node each dimension joins, one cell a dimension",
};
const SEED: Arg = Arg {
    name: "seed",
    help: "Random seed, 0 if omitted; the same seed gives the same result",
};
const PERCENTILES: Arg = Arg {
    name: "percentiles",
    help: "Probabilities to report, a row or column such as {0.75,0.95,0.995}; omitted for 75%, 90%, 95%, 99.5%",
};
const PROCESS: Arg = Arg {
    name: "process",
    help: "\"gamma\" (default) for process error on future values, or \"none\" for parameter error only",
};

const SIM_ROWS: Arg = Arg {
    name: "sims",
    help: "Number of simulations, 10000 if omitted (at most 100000, one row each)",
};
const MACK_PROCESS: Arg = Arg {
    name: "process",
    help: "\"gamma\" (default), \"lognormal\", \"residuals\", \"normal\", or \"none\" for parameter error only",
};

const STATISTIC: Arg = Arg {
    name: "statistic",
    help: "\"value\" (default), \"incremental\" or \"status\" (observed, projected or missing per cell)",
};
const MACK_STATISTIC: Arg = Arg {
    name: "statistic",
    help: "\"value\" (default), \"se\" (Mack's standard error per projected cell), \"incremental\" or \"status\"",
};
const SIM_STATISTIC: Arg = Arg {
    name: "statistic",
    help: "\"mean\" (default), \"sd\", \"percentile\" (one grid per level), \"incremental\" or \"status\" (observed, projected or missing per cell)",
};
const LEVELS: Arg = Arg {
    name: "levels",
    help: "Percentile levels of each projected cell, a row or column of probabilities such as {0.05,0.5,0.95,0.995}; omitted for 5%, 50%, 95%",
};
const EXPOSURE: Arg = Arg {
    name: "exposure",
    help: "Exposure (premium) per origin, a row or column, one value per triangle row",
};
const APRIORI: Arg = Arg {
    name: "apriori",
    help: "The a priori expected loss ratio, ultimate per unit of exposure, such as 0.75; or a row or column, one per triangle row",
};

const DIAG_ORIGINS: Arg = Arg {
    name: "origins",
    help: "Each origin's start, a row or column: a year such as 2024, or an Excel date (floored to grain); in any order, every period from the first to the last",
};
const DIAG_AGES: Arg = Arg {
    name: "ages",
    help: "Each origin's age in months (an accident year at its first year-end is 12); leave empty when valuation is given",
};
const DIAG_LATEST: Arg = Arg {
    name: "latest",
    help: "Each origin's latest cumulative value; 0 for an origin with nothing reported",
};
const DIAG_EXPOSURE: Arg = Arg {
    name: "exposure",
    help: "Exposure (premium) per origin, a row or column, one positive value per origin",
};
const DIAG_PATTERN: Arg = Arg {
    name: "pattern",
    help: "The selected pattern's values, a row or column, such as PRO.RES.CL.LDF's; a blank value is skipped, so an age-to-age factor before it runs to the next age given (give 1 for no development)",
};
const PATTERN_AGES: Arg = Arg {
    name: "pattern_ages",
    help: "Each pattern value's age in months, such as 3, 6, 9, ...; omitted for 12, 24, ... by cell",
};
const PATTERN_KIND: Arg = Arg {
    name: "kind",
    help: "How pattern is expressed: \"ldf\" (age-to-age to the next age given, default), \"cdf\" (to ultimate) or \"percent\" (developed)",
};
const DIAG_TAIL: Arg = Arg {
    name: "tail",
    help: "A tail factor past the pattern's end, or \"exponential\", \"inverse_power\" or \"bondy\" fitted on its factors; omitted for none",
};
const DIAG_GRAIN: Arg = Arg {
    name: "grain",
    help: "The origins' grain: \"year\" (default), \"semiannual\", \"quarter\" or \"month\"",
};
const DIAG_VALUATION: Arg = Arg {
    name: "valuation",
    help: "The Excel date all origins are valued at, in place of ages: an accident year 2024 at 31 December 2024 is 12 months",
};
const PAST_END: Arg = Arg {
    name: "past_end",
    help: "An origin older than the pattern's end: \"reject\" (default, an error), \"none\" (a factor of 1; rescales a cumulative level to 100% for every origin) or \"tail\" (the tail spread on)",
};
const PATTERN_ORIGIN: Arg = Arg {
    name: "pattern_origin",
    help: "The origin basis pattern was measured on, such as \"month\", averaged to grain; omitted to read it as given. An estimated tail is then fitted on monthly factors: a constant tail is safer",
};

const CDR_PERCENTILES: Arg = Arg {
    name: "percentiles",
    help: "Probabilities to report, a row or column; omitted for 0.5%, 5%, 95%, 99.5% (a negative CDR is adverse)",
};

const CLARK_EXPOSURE: Arg = Arg {
    name: "exposure",
    help: "Premium per origin for Clark's Cape Cod; omitted for Clark's LDF method",
};
const ULTIMATES: Arg = Arg {
    name: "ultimates",
    help: "Each method's ultimates: a column per method, a row per origin; blank where a method does not project",
};
const METHOD_WEIGHTS: Arg = Arg {
    name: "weights",
    help: "A weight per method for every origin (a row), per origin and method (a table like ultimates), or with ages a table: age from which a row holds, then a weight per method",
};
const ORIGIN_AGES: Arg = Arg {
    name: "ages",
    help: "Each origin's age in months at the valuation date, for weights by age",
};
const REPORTED: Arg = Arg {
    name: "reported",
    help: "Reported claims to date, one per origin, for IBNR; omitted for none",
};
const PAID_TO_DATE: Arg = Arg {
    name: "paid",
    help: "Paid claims to date, one per origin, for the unpaid; omitted for none",
};
const METHOD_NAMES: Arg = Arg {
    name: "methods",
    help: "A name per column of ultimates, for the weight columns; omitted for Method 1, 2, ...",
};
const CURVE_SHAPE: Arg = Arg {
    name: "shape",
    help: "\"exponential\" (default), \"inverse_power\", \"hoerl\", \"sherman\", \"loglogistic\" or \"weibull\"",
};
const CURVE_SHAPES: Arg = Arg {
    name: "shapes",
    help: "Shapes to compare, a row or column of names as in PRO.RES.CURVE; omitted for all six",
};
const FIT_PERIOD: Arg = Arg {
    name: "fit_period",
    help: "Ages fitted, in months: the first and the age the fit stops before, either blank for open; omitted for every age",
};
const KEEP_OBSERVED_UNTIL: Arg = Arg {
    name: "keep_observed_until",
    help: "Age in months before which the observed factors are kept; omitted to use the curve at every age",
};
const TAIL_PERIODS: Arg = Arg {
    name: "tail_periods",
    help: "Periods past the oldest age the curve runs on for its tail; 100 if omitted, 0 for none",
};
const CURVE: Arg = Arg {
    name: "curve",
    help: "Growth curve: \"loglogistic\" (default) or \"weibull\"",
};
const MAX_AGE: Arg = Arg {
    name: "max_age",
    help: "Age in months development stops at, such as 240; omitted (or \"inf\") for none",
};

const TRUNCATION: Arg = Arg {
    name: "truncation",
    help: "Loss size the Pareto is truncated at; omitted (or \"unlimited\") for none",
};
const fn arg(name: &'static str, help: &'static str) -> Arg {
    Arg { name, help }
}

const LIMIT: Arg = Arg {
    name: "limit",
    help: "Limit(s): a number, a range, or \"unlimited\"",
};
const ATTACHMENT: Arg = Arg {
    name: "attachment",
    help: "Attachment(s): a number or a range; a column against a row of limits gives a table",
};
const FAMILY: Arg = Arg {
    name: "family",
    help: "pareto, lognormal, lognormal_cv, gamma, gamma_cv, weibull, loglogistic, exponential, inverse_gamma, inverse_gaussian, burr, lomax, gpd, piecewise_pareto or gen_pareto (see the README for p1, p2, p3)",
};
const BODY_FAMILY: Arg = Arg {
    name: "family",
    help: "lognormal, gamma, weibull, loglogistic, exponential, burr or lomax",
};
const P1: Arg = Arg {
    name: "p1",
    help: "First parameter: Pareto t, lognormal meanlog, the mean (_cv families, inverse Gaussian, exponential), shape, Burr or Lomax alpha, GPD xi, piecewise thresholds (a range) or gen_pareto t",
};
const P2: Arg = Arg {
    name: "p2",
    help: "Second parameter: Pareto alpha, lognormal sdlog, the CV (_cv families), scale, inverse Gaussian shape, Burr gamma, GPD beta, piecewise alphas (a range) or gen_pareto alpha_ini",
};
const P3: Arg = Arg {
    name: "p3",
    help: "Third parameter: the Burr scale, gen_pareto alpha_tail, a Pareto truncation, or a piecewise truncation and \"lp\" or \"wd\"; omitted otherwise",
};
const EXPOSURE_CURVE: Arg = Arg {
    name: "curve",
    help: "swiss_re (p1 = c), mbbefd (p1 = b, p2 = g) or tabulated (p1 = x, p2 = G(x), p3 = \"linear\" or \"log-log\")",
};
const CP1: Arg = Arg {
    name: "p1",
    help: "Swiss Re c, MBBEFD b, or a tabulated curve's x values (a range from 0 to 1)",
};
const CP2: Arg = Arg {
    name: "p2",
    help: "MBBEFD g, or a tabulated curve's G(x) values (a range from 0 to 1); omitted for swiss_re",
};
const CP3: Arg = Arg {
    name: "p3",
    help: "A tabulated curve's interpolation, \"linear\" (default) or \"log-log\"; omitted otherwise",
};
const MPL: Arg = Arg {
    name: "mpl",
    help: "Maximum possible loss (or sum insured) of the risk(s): a number or a range",
};
const RATIOS: Arg = Arg {
    name: "ratios",
    help: "Loss per unit of exposure, one row per group and one column per period; blank where missing",
};
const WEIGHTS: Arg = Arg {
    name: "weights",
    help: "Exposures of the same shape as ratios, blank where missing; omitted for Buhlmann's model (equal weights)",
};
const ESTIMATOR: Arg = Arg {
    name: "estimator",
    help: "Between-group variance: \"unbiased\" (default) or \"iterative\" (Bichsel-Straub)",
};
const GROUPS: Arg = Arg {
    name: "groups",
    help: "Labels for the groups, one per row of ratios; omitted for 1, 2, ...",
};
const EFFECTIVE: Arg = Arg {
    name: "effective",
    help: "Each rate change's effective date (a year fraction such as 2011.5, or an Excel date), in order",
};
const CHANGES: Arg = Arg {
    name: "changes",
    help: "Each rate change, 0.05 for +5% (or the cumulative levels, with given \"levels\")",
};
const FROM: Arg = Arg {
    name: "from",
    help: "Each period's start (a year fraction or an Excel date): a number or a range",
};
const TO: Arg = Arg {
    name: "to",
    help: "Each period's end, exclusive (2012 for calendar year 2011)",
};
const PERIOD: Arg = Arg {
    name: "period",
    help: "\"calendar\" (default: premium earned, losses occurring in the window) or \"policy\" (policies written in it)",
};
const TERM: Arg = Arg {
    name: "term",
    help: "Policy term in years, 1 if omitted (0.5 for six-month policies)",
};
const APPLIES: Arg = Arg {
    name: "applies",
    help: "\"written\" (default: new and renewal policies) or \"in_force\" (all premium earned after the date), one or one per change",
};
const GIVEN: Arg = Arg {
    name: "given",
    help: "\"changes\" (default) or \"levels\": whether changes holds each change or the cumulative level after it",
};
const X: Arg = Arg {
    name: "x",
    help: "Loss size(s): a number or a range",
};
const PROBABILITY: Arg = Arg {
    name: "p",
    help: "Probability or probabilities, between 0 and 1: a number or a range",
};

const COUNTS_RESPONSE: Arg = Arg {
    name: "response",
    help: "The name of the column of counts, whole numbers from 0",
};
const COUNTS_MODEL: Arg = Arg {
    name: "model",
    help: "\"zero_inflated\" (default) or \"hurdle\"",
};
const COUNTS_COUNT: Arg = Arg {
    name: "count",
    help: "The count part: \"poisson\" (default) or \"negative_binomial\" (theta estimated)",
};
const COUNTS_ZERO_TERMS: Arg = Arg {
    name: "zero_terms",
    help: "The zero part's predictors as terms reads them; the count part's if omitted, 1 for an intercept alone",
};
const COUNTS_ZERO_LINK: Arg = Arg {
    name: "zero_link",
    help: "The zero part's link: \"logit\" (default), \"probit\" or \"cloglog\"",
};
const QUANTREG_TAU: Arg = Arg {
    name: "tau",
    help: "The quantile or expectile, such as 0.9, or a row or column of them",
};
const QUANTREG_METHOD: Arg = Arg {
    name: "method",
    help: "\"quantile\" (default; quantreg's rq) or \"expectile\" (asymmetric least squares)",
};
const QUANTREG_BANDWIDTH: Arg = Arg {
    name: "bandwidth",
    help: "The quantile's kernel standard errors' bandwidth: \"hall_sheather\" (default) or \"bofinger\"",
};
const EXCESS_ATTACHMENT: Arg = Arg {
    name: "attachment",
    help: "The layer's attachment",
};
const EXCESS_LIMIT: Arg = Arg {
    name: "limit",
    help: "The layer's limit; unlimited if omitted",
};
const EXCESS_OUTPUT: Arg = Arg {
    name: "output",
    help: "\"summary\" (default), \"ldf\" (the layer's age-to-age factors and tail, a row for selected) or \"cdf\" (factors to ultimate)",
};
const GLM_DATA: Arg = Arg {
    name: "data",
    help: "The table: a header row of column names, then one row per observation; text columns are factors",
};
const GLM_RESPONSE: Arg = Arg {
    name: "response",
    help: "The response's column name, such as \"claims\" (a proportion with binomial)",
};
const GLM_TERMS: Arg = Arg {
    name: "terms",
    help: "The predictors' column names, a row or column: \"age\", \"region=A\" (a factor with base level A) or \"age:region\" (an interaction)",
};
const GLM_FAMILY: Arg = Arg {
    name: "family",
    help: "poisson (default), quasipoisson, gamma, tweedie, gaussian, inverse_gaussian, binomial or negative_binomial",
};
const GLM_LINK: Arg = Arg {
    name: "link",
    help: "log (default; logit for binomial, identity for gaussian), identity, logit, probit, cloglog, inverse or inverse_squared",
};
const GLM_EXPOSURE: Arg = Arg {
    name: "exposure",
    help: "The exposure's column name: ln(exposure) as offset on the log link; omitted for none",
};
const GLM_WEIGHTS: Arg = Arg {
    name: "weights",
    help: "The prior weights' column name (claim counts for an average severity, trials for binomial); omitted for 1",
};
const GLM_P: Arg = Arg {
    name: "p",
    help: "The tweedie power (such as 1.5) or the negative_binomial theta; omitted otherwise",
};

fn version(_: &[Grid]) -> Result<Grid, String> {
    Ok(Grid::scalar(Value::Text(format!(
        "prospicio {}",
        env!("CARGO_PKG_VERSION")
    ))))
}

/// Every worksheet function, in registration order. Each `symbol` is
/// exported by `xll.rs` with `args.len()` arguments.
pub static FUNCTIONS: &[Function] = &[
    Function {
        symbol: "pro_version",
        name: "PRO.VERSION",
        help: "The prospicio version this add-in was built from.",
        args: &[],
        run: version,
    },
    Function {
        symbol: "pro_res_cl",
        name: "PRO.RES.CL",
        help: "Chain ladder exhibit: latest, CDF, ultimate and reserve per origin, with a total.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::cl_summary,
    },
    Function {
        symbol: "pro_res_cl_ldf",
        name: "PRO.RES.CL.LDF",
        help: "Selected age-to-age factors, one per triangle column; the last is the tail.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::cl_ldf,
    },
    Function {
        symbol: "pro_res_cl_cdf",
        name: "PRO.RES.CL.CDF",
        help: "Age-to-ultimate factors, one per triangle column.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::cl_cdf,
    },
    Function {
        symbol: "pro_res_cl_ultimate",
        name: "PRO.RES.CL.ULTIMATE",
        help: "Chain ladder ultimate per origin.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::cl_ultimate,
    },
    Function {
        symbol: "pro_res_cl_reserve",
        name: "PRO.RES.CL.RESERVE",
        help: "Chain ladder reserve (ultimate less latest) per origin.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::cl_reserve,
    },
    Function {
        symbol: "pro_res_cl_factors",
        name: "PRO.RES.CL.FACTORS",
        help: "Development exhibit: LDF, CDF, Mack sigma and standard error per link, and the tail.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            SELECTED,
            KIND,
            WEIGHT,
            SIGMA,
            SELECTED_AGES,
        ],
        run: reserving::cl_factors,
    },
    Function {
        symbol: "pro_res_mack",
        name: "PRO.RES.MACK",
        help: "Mack exhibit: ultimate, reserve, process, parameter and total standard error and CV per origin, with a total.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SIGMA,
            SELECTED_AGES,
        ],
        run: reserving::mack_summary,
    },
    Function {
        symbol: "pro_res_odp",
        name: "PRO.RES.ODP",
        help: "ODP bootstrap exhibit: CL reserve, simulated mean, SD, CV and percentiles per origin, with a total.",
        args: &[
            TRIANGLE,
            SIMS,
            SEED,
            PERCENTILES,
            TAIL,
            PROCESS,
            ORIGINS,
            ODP_AVERAGE,
        ],
        run: reserving::odp_summary,
    },
    Function {
        symbol: "pro_res_odp_sims",
        name: "PRO.RES.ODP.SIMS",
        help: "ODP bootstrap's simulated reserves: one row per simulation, a column per origin and the total.",
        args: &[
            TRIANGLE,
            Arg {
                name: "sims",
                help: "Number of simulations, 10000 if omitted (at most 100000, one row each)",
            },
            SEED,
            TAIL,
            PROCESS,
            ORIGINS,
            ODP_AVERAGE,
        ],
        run: reserving::odp_sims,
    },
    Function {
        symbol: "pro_res_mack_boot",
        name: "PRO.RES.MACK.BOOT",
        help: "Mack bootstrap exhibit: CL reserve, simulated mean, SD, CV and percentiles per origin, with a total.",
        args: &[
            TRIANGLE,
            SIMS,
            SEED,
            PERCENTILES,
            AVERAGE,
            TAIL,
            MACK_PROCESS,
            ORIGINS,
            SIGMA,
        ],
        run: reserving::mack_bootstrap_summary,
    },
    Function {
        symbol: "pro_res_mack_boot_sims",
        name: "PRO.RES.MACK.BOOT.SIMS",
        help: "Mack bootstrap's simulated reserves: one row per simulation, a column per origin and the total.",
        args: &[
            TRIANGLE,
            SIM_ROWS,
            SEED,
            AVERAGE,
            TAIL,
            MACK_PROCESS,
            ORIGINS,
            SIGMA,
        ],
        run: reserving::mack_bootstrap_sims,
    },
    Function {
        symbol: "pro_res_mack_cdr",
        name: "PRO.RES.MACK.CDR",
        help: "Merz-Wuthrich one-year view: reserve, CDR(1) SE and run-off (Mack) SE per origin, with a total.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SIGMA,
            SELECTED_AGES,
        ],
        run: reserving::mack_cdr,
    },
    Function {
        symbol: "pro_res_mack_cdr_years",
        name: "PRO.RES.MACK.CDR.YEARS",
        help: "Merz-Wuthrich CDR standard error per origin in each future calendar year, with the total.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SIGMA,
            SELECTED_AGES,
        ],
        run: reserving::mack_cdr_years,
    },
    Function {
        symbol: "pro_res_odp_cdr",
        name: "PRO.RES.ODP.CDR",
        help: "ODP bootstrap one-year view: simulated CDR mean, SD and percentiles per origin; negative is adverse.",
        args: &[
            TRIANGLE,
            SIMS,
            SEED,
            CDR_PERCENTILES,
            TAIL,
            PROCESS,
            ORIGINS,
            ODP_AVERAGE,
        ],
        run: reserving::odp_cdr,
    },
    Function {
        symbol: "pro_res_mack_boot_cdr",
        name: "PRO.RES.MACK.BOOT.CDR",
        help: "Mack bootstrap one-year view: simulated CDR mean, SD and percentiles per origin; negative is adverse.",
        args: &[
            TRIANGLE,
            SIMS,
            SEED,
            CDR_PERCENTILES,
            AVERAGE,
            TAIL,
            MACK_PROCESS,
            ORIGINS,
            SIGMA,
        ],
        run: reserving::mack_bootstrap_cdr,
    },
    Function {
        symbol: "pro_res_el",
        name: "PRO.RES.EL",
        help: "Expected loss method: ultimate is exposure times the a priori loss ratio.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            APRIORI,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::expected_loss,
    },
    Function {
        symbol: "pro_res_bf",
        name: "PRO.RES.BF",
        help: "Bornhuetter-Ferguson: latest plus the a priori ultimate's unreported share, per origin, with a total.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            APRIORI,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::bornhuetter_ferguson,
    },
    Function {
        symbol: "pro_res_benktander",
        name: "PRO.RES.BENKTANDER",
        help: "Benktander: Bornhuetter-Ferguson iterated on its own ultimate (1 iteration is BF).",
        args: &[
            TRIANGLE,
            EXPOSURE,
            APRIORI,
            Arg {
                name: "iterations",
                help: "Number of iterations, 1 (Bornhuetter-Ferguson) if omitted",
            },
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::benktander,
    },
    Function {
        symbol: "pro_res_capecod",
        name: "PRO.RES.CAPECOD",
        help: "Cape Cod (Stanard-Buhlmann): the a priori loss ratio estimated from the triangle and exposure.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            Arg {
                name: "trend",
                help: "Annual trend of the loss ratio between origins, 0 if omitted",
            },
            Arg {
                name: "decay",
                help: "Weight decay by distance between origins, 0 to 1; 1 if omitted",
            },
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: reserving::cape_cod,
    },
    Function {
        symbol: "pro_res_cl_completed",
        name: "PRO.RES.CL.COMPLETED",
        help: "Chain ladder completed triangle: the observed cells and each projected cell, every row ending at its ultimate; or the increments or each cell's status.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
            STATISTIC,
        ],
        run: completed::cl_completed,
    },
    Function {
        symbol: "pro_res_mack_completed",
        name: "PRO.RES.MACK.COMPLETED",
        help: "Mack completed triangle: the chain ladder's, or each projected cell's standard error, the increments or each cell's status.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SIGMA,
            SELECTED_AGES,
            MACK_STATISTIC,
        ],
        run: completed::mack_completed,
    },
    Function {
        symbol: "pro_res_el_completed",
        name: "PRO.RES.EL.COMPLETED",
        help: "Expected loss method's completed triangle by the chain ladder's pattern; an origin with no development left (factor to ultimate 1) stays at its latest value, not the a priori ultimate.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            APRIORI,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
            STATISTIC,
        ],
        run: completed::el_completed,
    },
    Function {
        symbol: "pro_res_bf_completed",
        name: "PRO.RES.BF.COMPLETED",
        help: "Bornhuetter-Ferguson completed triangle: the reserve emerges by the chain ladder's pattern, every row ending at its ultimate.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            APRIORI,
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
            STATISTIC,
        ],
        run: completed::bf_completed,
    },
    Function {
        symbol: "pro_res_benktander_completed",
        name: "PRO.RES.BENKTANDER.COMPLETED",
        help: "Benktander completed triangle: the reserve emerges by the chain ladder's pattern, every row ending at its ultimate.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            APRIORI,
            Arg {
                name: "iterations",
                help: "Number of iterations, 1 (Bornhuetter-Ferguson) if omitted",
            },
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
            STATISTIC,
        ],
        run: completed::benktander_completed,
    },
    Function {
        symbol: "pro_res_capecod_completed",
        name: "PRO.RES.CAPECOD.COMPLETED",
        help: "Cape Cod completed triangle: the reserve emerges by the chain ladder's pattern, every row ending at its ultimate.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            Arg {
                name: "trend",
                help: "Annual trend of the loss ratio between origins, 0 if omitted",
            },
            Arg {
                name: "decay",
                help: "Weight decay by distance between origins, 0 to 1; 1 if omitted",
            },
            AVERAGE,
            TAIL,
            ORIGINS,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
            STATISTIC,
        ],
        run: completed::capecod_completed,
    },
    Function {
        symbol: "pro_res_odp_completed",
        name: "PRO.RES.ODP.COMPLETED",
        help: "ODP bootstrap completed triangle: each projected cell's simulated mean, SD or percentiles at the levels asked for, one grid per statistic.",
        args: &[
            TRIANGLE,
            SIMS,
            SEED,
            LEVELS,
            TAIL,
            PROCESS,
            ORIGINS,
            ODP_AVERAGE,
            SIM_STATISTIC,
        ],
        run: completed::odp_completed,
    },
    Function {
        symbol: "pro_res_mack_boot_completed",
        name: "PRO.RES.MACK.BOOT.COMPLETED",
        help: "Mack bootstrap completed triangle: each projected cell's simulated mean, SD or percentiles at the levels asked for, one grid per statistic.",
        args: &[
            TRIANGLE,
            SIMS,
            SEED,
            LEVELS,
            AVERAGE,
            TAIL,
            MACK_PROCESS,
            ORIGINS,
            SIGMA,
            SIM_STATISTIC,
        ],
        run: completed::mack_boot_completed,
    },
    Function {
        symbol: "pro_res_diag_cl",
        name: "PRO.RES.DIAG.CL",
        help: "Chain ladder on a latest diagonal (a bordereau) with a selected pattern: each origin's age, latest, CDF, ultimate and reserve, oldest first, with a total.",
        args: &[
            DIAG_ORIGINS,
            DIAG_AGES,
            DIAG_LATEST,
            DIAG_PATTERN,
            PATTERN_AGES,
            PATTERN_KIND,
            DIAG_TAIL,
            DIAG_GRAIN,
            DIAG_VALUATION,
            PAST_END,
            PATTERN_ORIGIN,
        ],
        run: diagonal::chain_ladder,
    },
    Function {
        symbol: "pro_res_diag_el",
        name: "PRO.RES.DIAG.EL",
        help: "Expected loss method on a latest diagonal with a selected pattern: ultimate is exposure times the a priori loss ratio.",
        args: &[
            DIAG_ORIGINS,
            DIAG_AGES,
            DIAG_LATEST,
            DIAG_EXPOSURE,
            APRIORI,
            DIAG_PATTERN,
            PATTERN_AGES,
            PATTERN_KIND,
            DIAG_TAIL,
            DIAG_GRAIN,
            DIAG_VALUATION,
            PAST_END,
            PATTERN_ORIGIN,
        ],
        run: diagonal::expected_loss,
    },
    Function {
        symbol: "pro_res_diag_bf",
        name: "PRO.RES.DIAG.BF",
        help: "Bornhuetter-Ferguson on a latest diagonal with a selected pattern: latest plus the a priori ultimate's unreported share, per origin, with a total.",
        args: &[
            DIAG_ORIGINS,
            DIAG_AGES,
            DIAG_LATEST,
            DIAG_EXPOSURE,
            APRIORI,
            DIAG_PATTERN,
            PATTERN_AGES,
            PATTERN_KIND,
            DIAG_TAIL,
            DIAG_GRAIN,
            DIAG_VALUATION,
            PAST_END,
            PATTERN_ORIGIN,
        ],
        run: diagonal::bornhuetter_ferguson,
    },
    Function {
        symbol: "pro_res_diag_benktander",
        name: "PRO.RES.DIAG.BENKTANDER",
        help: "Benktander on a latest diagonal with a selected pattern: Bornhuetter-Ferguson iterated on its own ultimate (1 iteration is BF).",
        args: &[
            DIAG_ORIGINS,
            DIAG_AGES,
            DIAG_LATEST,
            DIAG_EXPOSURE,
            APRIORI,
            DIAG_PATTERN,
            Arg {
                name: "iterations",
                help: "Number of iterations, 1 (Bornhuetter-Ferguson) if omitted",
            },
            PATTERN_AGES,
            PATTERN_KIND,
            DIAG_TAIL,
            DIAG_GRAIN,
            DIAG_VALUATION,
            PAST_END,
            PATTERN_ORIGIN,
        ],
        run: diagonal::benktander,
    },
    Function {
        symbol: "pro_res_diag_capecod",
        name: "PRO.RES.DIAG.CAPECOD",
        help: "Cape Cod on a latest diagonal with a selected pattern: the a priori loss ratio estimated from the diagonal and exposure, trended to the latest valuation.",
        args: &[
            DIAG_ORIGINS,
            DIAG_AGES,
            DIAG_LATEST,
            DIAG_EXPOSURE,
            DIAG_PATTERN,
            Arg {
                name: "trend",
                help: "Annual trend of the loss ratio between origins, 0 if omitted",
            },
            Arg {
                name: "decay",
                help: "Weight decay by distance between origins, 0 to 1; 1 if omitted",
            },
            PATTERN_AGES,
            PATTERN_KIND,
            DIAG_TAIL,
            DIAG_GRAIN,
            DIAG_VALUATION,
            PAST_END,
            PATTERN_ORIGIN,
        ],
        run: diagonal::cape_cod,
    },
    Function {
        symbol: "pro_res_pattern_average",
        name: "PRO.RES.PATTERN.AVERAGE",
        help: "A pattern measured on one origin basis (such as accident months) averaged to a coarser one: age, percent developed and CDF for every month.",
        args: &[
            Arg {
                name: "pattern_ages",
                help: "Each pattern value's age in months; omitted for 12, 24, ... by cell",
            },
            DIAG_PATTERN,
            Arg {
                name: "pattern_origin",
                help: "The origin basis pattern was measured on: \"month\", \"quarter\" or \"semiannual\"",
            },
            Arg {
                name: "grain",
                help: "The origin basis to average to, a whole multiple of pattern_origin: \"year\" (default), \"semiannual\" or \"quarter\"",
            },
            PATTERN_KIND,
        ],
        run: diagonal::pattern_average,
    },
    Function {
        symbol: "pro_res_clark",
        name: "PRO.RES.CLARK",
        help: "Clark's growth curve: LDF method, or Cape Cod with exposure; reserve and its SEs per origin, with a total.",
        args: &[TRIANGLE, CLARK_EXPOSURE, CURVE, MAX_AGE, ORIGINS],
        run: reserving::clark,
    },
    Function {
        symbol: "pro_res_clark_params",
        name: "PRO.RES.CLARK.PARAMS",
        help: "Clark's fitted parameters: curve, omega, theta, the ELR (Cape Cod), the scale and the observations.",
        args: &[TRIANGLE, CLARK_EXPOSURE, CURVE, MAX_AGE],
        run: reserving::clark_params,
    },
    Function {
        symbol: "pro_res_odp_glm",
        name: "PRO.RES.ODP.GLM",
        help: "ODP GLM exhibit: latest, ultimate, reserve, process and parameter SE, RMSEP and CV per origin, with a total (Taylor and McGuire's Table 5-4).",
        args: &[TRIANGLE, ORIGINS],
        run: odp_glm::summary,
    },
    Function {
        symbol: "pro_res_odp_glm_params",
        name: "PRO.RES.ODP.GLM.PARAMS",
        help: "The ODP GLM's coefficients: term, level, estimate and SE (intercept, origins and development periods from the second), then Pearson's dispersion.",
        args: &[TRIANGLE, ORIGINS],
        run: odp_glm::params,
    },
    Function {
        symbol: "pro_res_odp_glm_residuals",
        name: "PRO.RES.ODP.GLM.RESIDUALS",
        help: "The ODP GLM's residuals: a row per observed increment (actual, fitted, Pearson, deviance, leverage, standardized), or grouped by origin, development or calendar period.",
        args: &[TRIANGLE, RESIDUALS_BY, ORIGINS],
        run: odp_glm::residuals,
    },
    Function {
        symbol: "pro_res_dev_exhibit",
        name: "PRO.RES.DEV.EXHIBIT",
        help: "Friedland's development exhibit: six averages of the link ratios, then the selected factors, CDF and percent developed, a column per link and the tail.",
        args: &[
            TRIANGLE,
            AVERAGE,
            TAIL,
            SELECTED,
            KIND,
            WEIGHT,
            SELECTED_AGES,
        ],
        run: exhibits::development,
    },
    Function {
        symbol: "pro_res_select",
        name: "PRO.RES.SELECT",
        help: "The selected ultimate per origin, weighting the methods' ultimates by origin or by age: ultimate, IBNR, unpaid and each method's weight, with a total.",
        args: &[
            ULTIMATES,
            METHOD_WEIGHTS,
            ORIGIN_AGES,
            REPORTED,
            PAID_TO_DATE,
            ORIGINS,
            METHOD_NAMES,
        ],
        run: exhibits::select,
    },
    Function {
        symbol: "pro_res_curve",
        name: "PRO.RES.CURVE",
        help: "A development curve fitted over every age: per link the observed, fitted and selected factor, the residual and whether it was fitted, then the curve's tail.",
        args: &[
            TRIANGLE,
            CURVE_SHAPE,
            AVERAGE,
            FIT_PERIOD,
            KEEP_OBSERVED_UNTIL,
            TAIL_PERIODS,
        ],
        run: curves::curve,
    },
    Function {
        symbol: "pro_res_curve_stats",
        name: "PRO.RES.CURVE.STATS",
        help: "Development curves compared: per shape its parameters, points, sum of squares, R-squared and adjusted R-squared, and tail.",
        args: &[TRIANGLE, CURVE_SHAPES, AVERAGE, FIT_PERIOD, TAIL_PERIODS],
        run: curves::stats,
    },
    Function {
        symbol: "pro_res_munich",
        name: "PRO.RES.MUNICH",
        help: "Munich chain ladder exhibit: latest paid, incurred and P/I, Munich ultimates and P/I, paid reserve, incurred IBNR and the separate chain ladders per origin, with a total.",
        args: &[
            PAID,
            INCURRED,
            MUNICH_SIGMA,
            TAIL_PAID,
            TAIL_INCURRED,
            ORIGINS,
        ],
        run: paid_incurred::summary,
    },
    Function {
        symbol: "pro_res_munich_params",
        name: "PRO.RES.MUNICH.PARAMS",
        help: "The Munich chain ladder's parameters by development period (q, q^-1, rho, each column's factor and sigma), then lambda paid and incurred with their residual counts.",
        args: &[PAID, INCURRED, MUNICH_SIGMA, TAIL_PAID, TAIL_INCURRED],
        run: paid_incurred::params,
    },
    Function {
        symbol: "pro_res_pic",
        name: "PRO.RES.PIC",
        help: "Merz and Wuthrich's paid-incurred chain: latest paid and incurred, weight on incurred, ultimate, reserve, SE and CV per origin, with a total.",
        args: &[
            PAID,
            INCURRED,
            PIC_SIGMA,
            PIC_TAU,
            PIC_EXTRAPOLATION,
            PIC_CONVENTION,
            PHI_MEAN,
            PHI_SD,
            PSI_MEAN,
            PSI_SD,
            ORIGINS,
        ],
        run: paid_incurred::summary_pic,
    },
    Function {
        symbol: "pro_res_pic_params",
        name: "PRO.RES.PIC.PARAMS",
        help: "The paid-incurred chain's parameters by development period: sigma and tau, and the posterior mean and SD of Phi and Psi.",
        args: &[
            PAID,
            INCURRED,
            PIC_SIGMA,
            PIC_TAU,
            PIC_EXTRAPOLATION,
            PIC_CONVENTION,
            PHI_MEAN,
            PHI_SD,
            PSI_MEAN,
            PSI_SD,
        ],
        run: paid_incurred::params_pic,
    },
    Function {
        symbol: "pro_res_freqsev",
        name: "PRO.RES.FREQSEV",
        help: "Frequency-severity (Friedland approach 1): ultimate counts times the severity developed by the chain ladder; latest, severities, ultimate and reserve per origin, with a total.",
        args: &[
            Arg {
                name: "amounts",
                help: "Cumulative claim amounts (reported or paid): one row per origin, one column per age",
            },
            Arg {
                name: "counts",
                help: "Cumulative claim counts at the same cells as amounts (reported counts for reported amounts)",
            },
            Arg {
                name: "ultimate_counts",
                help: "Ultimate claim counts, one per origin (from PRO.RES.CL.ULTIMATE on the count triangles)",
            },
            AVERAGE,
            TAIL,
            SELECTED,
            KIND,
            ORIGINS,
        ],
        run: counts::frequency_severity,
    },
    Function {
        symbol: "pro_res_freqsev_trended",
        name: "PRO.RES.FREQSEV.TRENDED",
        help: "Frequency-severity (Friedland approach 2): exposure times a trended frequency, times a trended severity; latest, severities, ultimate and reserve per origin, with a total.",
        args: &[
            Arg {
                name: "amounts",
                help: "Cumulative claim amounts (reported or paid): one row per origin, one column per age",
            },
            Arg {
                name: "counts",
                help: "Cumulative claim counts at the same cells as amounts (reported counts for reported amounts)",
            },
            Arg {
                name: "exposure",
                help: "Exposure per origin (latest earned premium, payroll), a row or column",
            },
            Arg {
                name: "frequency",
                help: "Selected frequency per unit of exposure at the base origin's level",
            },
            Arg {
                name: "severity",
                help: "Selected severity at the base origin's level",
            },
            Arg {
                name: "base",
                help: "The origin the selections are at: one of origins (or its row number); the latest if omitted",
            },
            Arg {
                name: "frequency_trend",
                help: "Annual claim count trend, 0 if omitted",
            },
            Arg {
                name: "severity_trend",
                help: "Annual severity trend, 0 if omitted",
            },
            Arg {
                name: "exposure_factors",
                help: "Per origin, factors that bring exposure to the base level (on-level factors); none if omitted",
            },
            Arg {
                name: "frequency_factors",
                help: "Per origin, factors that bring frequency to the base level besides the trend; none if omitted",
            },
            Arg {
                name: "severity_factors",
                help: "Per origin, factors that bring severity to the base level besides the trend (tort reform); none if omitted",
            },
            ORIGINS,
        ],
        run: counts::frequency_severity_trended,
    },
    Function {
        symbol: "pro_res_disposal",
        name: "PRO.RES.DISPOSAL",
        help: "Disposal rate method: closed counts projected by selected disposal rates, times trended incremental severities; the table per origin, or the selections and projected squares.",
        args: &[
            Arg {
                name: "closed",
                help: "Cumulative closed claim counts: one row per origin, one column per age",
            },
            PAID,
            Arg {
                name: "ultimate_counts",
                help: "Ultimate claim counts, one per origin (from PRO.RES.CL.ULTIMATE on the count triangles)",
            },
            Arg {
                name: "rates",
                help: "Disposal rates: blank: average of all origins; n or \"latest n\"; \"medial n\" or \"medial nxk\"; \"diagonal\"; or a row of values, one per triangle column",
            },
            Arg {
                name: "severities",
                help: "Incremental severities at the base level: blank: average of all origins; n or \"latest n\"; \"medial n\" or \"medial nxk\"; \"diagonal\"; or a row of values, one per triangle column",
            },
            Arg {
                name: "tail_severity_from",
                help: "From this age on, the pooled severity of those ages (Friedland's trended tail severity); omitted for none",
            },
            Arg {
                name: "trend",
                help: "Annual severity trend, 0 if omitted",
            },
            Arg {
                name: "base",
                help: "The origin whose cost level severities are selected at: one of origins; the latest if omitted",
            },
            Arg {
                name: "factors",
                help: "Per origin, factors that bring severity to the base level besides the trend (tort reform); none if omitted",
            },
            ORIGINS,
            Arg {
                name: "output",
                help: "\"ultimate\" (default), \"rates\", \"severities\", \"counts\" or \"payments\"",
            },
        ],
        run: counts::disposal,
    },
    Function {
        symbol: "pro_res_case_os",
        name: "PRO.RES.CASE.OS",
        help: "Case outstanding development (Friedland ch. 12): payments and case outstanding projected from the case by selected ratios; the table per origin, or the ratios and squares.",
        args: &[
            PAID,
            INCURRED,
            Arg {
                name: "paid_on_case",
                help: "Incremental paid over prior case: blank: average of all origins; n or \"latest n\"; \"medial n\" or \"medial nxk\"; \"diagonal\"; or a row of values, one per triangle column",
            },
            Arg {
                name: "case_on_case",
                help: "Case over prior case: blank: average of all origins; n or \"latest n\"; \"medial n\" or \"medial nxk\"; \"diagonal\"; or a row of values, one per triangle column",
            },
            Arg {
                name: "paid_to_ultimate",
                help: "Paid to ultimate over the last case outstanding, 1 if omitted",
            },
            ORIGINS,
            Arg {
                name: "output",
                help: "\"ultimate\" (default), \"paid_on_case\", \"case_on_case\", \"case\" or \"payments\"",
            },
        ],
        run: counts::case_outstanding,
    },
    Function {
        symbol: "pro_res_trend_by_age",
        name: "PRO.RES.TREND.BY.AGE",
        help: "Exponential trend across origins at each age of a severity triangle (or amounts over counts), then pooled over every age: rate, R-squared and points.",
        args: &[
            Arg {
                name: "amounts",
                help: "A triangle of severities, or of amounts with counts",
            },
            Arg {
                name: "counts",
                help: "Counts at the same cells, to divide amounts by; omitted when amounts are severities",
            },
        ],
        run: counts::trend_by_age_table,
    },
    Function {
        symbol: "pro_res_bs_case",
        name: "PRO.RES.BS.CASE",
        help: "Berquist-Sherman case adequacy adjustment: the adjusted incurred triangle, the latest average case trended back times open counts plus paid.",
        args: &[
            INCURRED,
            PAID,
            Arg {
                name: "open",
                help: "Open claim counts at the same cells (reported less closed)",
            },
            Arg {
                name: "trend",
                help: "Annual severity trend (0.05 for 5%), or \"average_case\" to fit it to the average case",
            },
            Arg {
                name: "max_age",
                help: "The oldest age adjusted, in months; every age if omitted",
            },
            Arg {
                name: "output",
                help: "\"adjusted\" (default) or \"average_case\" (the observed average case outstanding)",
            },
        ],
        run: counts::bs_case,
    },
    Function {
        symbol: "pro_res_bs_settlement",
        name: "PRO.RES.BS.SETTLEMENT",
        help: "Berquist-Sherman settlement rate adjustment: the adjusted paid (or closed count) triangle at the selected disposal rates.",
        args: &[
            PAID,
            Arg {
                name: "closed",
                help: "Cumulative closed claim counts: one row per origin, one column per age",
            },
            Arg {
                name: "ultimate_counts",
                help: "Ultimate claim counts, one per origin (from PRO.RES.CL.ULTIMATE on the count triangles)",
            },
            Arg {
                name: "rates",
                help: "Disposal rates: the latest diagonal's if omitted; or a selection as in PRO.RES.DISPOSAL",
            },
            Arg {
                name: "interpolation",
                help: "How paid is read between closed counts: \"exponential\" (default) or \"linear\"",
            },
            Arg {
                name: "output",
                help: "\"paid\" (default) or \"closed\"",
            },
        ],
        run: counts::bs_settlement,
    },
    Function {
        symbol: "pro_res_bs",
        name: "PRO.RES.BS",
        help: "Both Berquist-Sherman adjustments: incurred from the adjusted average case on adjusted open counts, paid and closed from the settlement adjustment.",
        args: &[
            INCURRED,
            PAID,
            Arg {
                name: "reported_counts",
                help: "Cumulative reported claim counts at the same cells",
            },
            Arg {
                name: "closed",
                help: "Cumulative closed claim counts: one row per origin, one column per age",
            },
            Arg {
                name: "ultimate_counts",
                help: "Ultimate claim counts, one per origin (from PRO.RES.CL.ULTIMATE on the count triangles)",
            },
            Arg {
                name: "trend",
                help: "Annual severity trend (0.05 for 5%), or \"average_case\" to fit it to the average case",
            },
            Arg {
                name: "max_age",
                help: "The oldest age the case adjustment adjusts, in months; every age if omitted",
            },
            Arg {
                name: "rates",
                help: "Disposal rates: the latest diagonal's if omitted; or a selection as in PRO.RES.DISPOSAL",
            },
            Arg {
                name: "interpolation",
                help: "How paid is read between closed counts: \"exponential\" (default) or \"linear\"",
            },
            Arg {
                name: "output",
                help: "\"incurred\" (default), \"paid\" or \"closed\"",
            },
        ],
        run: counts::bs_both,
    },
    Function {
        symbol: "pro_res_ratio",
        name: "PRO.RES.RATIO",
        help: "Friedland's ratio approach (salvage and subrogation, ALAE): a ratio of two triangles developed to ultimate and applied to ultimate claims; the table per origin, or its factors or ratios.",
        args: &[
            Arg {
                name: "numerator",
                help: "Cumulative numerator (received recoveries, paid ALAE): one row per origin, one column per age",
            },
            Arg {
                name: "denominator",
                help: "Cumulative denominator (paid claims) at the same cells",
            },
            Arg {
                name: "ultimate_claims",
                help: "Ultimate claims per origin, from any method",
            },
            Arg {
                name: "average",
                help: "How the ratio's link ratios are averaged: simple (default here), volume, ... or a row as in PRO.RES.CL",
            },
            Arg {
                name: "tail",
                help: "A tail factor (multiplicative) or the addition past the oldest age (additive); none if omitted",
            },
            Arg {
                name: "selected",
                help: "Selected factors or differences, one cell per triangle column; a blank keeps the average",
            },
            KIND,
            Arg {
                name: "factors",
                help: "\"multiplicative\" (default) or \"additive\" (Wiser's differences, for small early ratios)",
            },
            Arg {
                name: "ultimate_ratios",
                help: "Per origin, a selected ultimate ratio replacing the projected one; blank cells keep it",
            },
            ORIGINS,
            Arg {
                name: "output",
                help: "\"ultimate\" (default), \"factors\" or \"ratios\"",
            },
        ],
        run: expenses::ratio,
    },
    Function {
        symbol: "pro_res_cy_test",
        name: "PRO.RES.CY.TEST",
        help: "Mack's test for calendar-year effects (ChainLadder's cyEffTest): Z, its mean, variance and interval, or a row per calendar diagonal.",
        args: &[
            TRIANGLE,
            Arg {
                name: "ci",
                help: "The interval's confidence level, 0.95 if omitted",
            },
            Arg {
                name: "output",
                help: "\"summary\" (default) or \"diagonals\"",
            },
            ORIGINS,
        ],
        run: diagnostics::calendar_year,
    },
    Function {
        symbol: "pro_res_devcor_test",
        name: "PRO.RES.DEVCOR.TEST",
        help: "Mack's test for correlation between adjacent development factors (ChainLadder's dfCorTest): T, its variance and interval, or a row per pair of links.",
        args: &[
            TRIANGLE,
            Arg {
                name: "ci",
                help: "The interval's confidence level, 0.5 if omitted (Mack's)",
            },
            Arg {
                name: "output",
                help: "\"summary\" (default) or \"pairs\"",
            },
        ],
        run: diagnostics::development_factors,
    },
    Function {
        symbol: "pro_res_backtest",
        name: "PRO.RES.BACKTEST",
        help: "Backtest on held-out calendar diagonals: each model forecasts each of the latest diagonals from the earlier ones; CRPS, coverage, actual over expected and the total's percentile.",
        args: &[
            TRIANGLE,
            Arg {
                name: "models",
                help: "GLMs on the incremental cells with origin and development factors: \"odp\" (default), \"poisson\" or \"gamma\", one or several",
            },
            Arg {
                name: "diagonals",
                help: "How many of the latest calendar diagonals to hold out, one at a time; 3 if omitted",
            },
            Arg {
                name: "sims",
                help: "Joint draws per forecast, 1000 if omitted",
            },
            SEED,
            Arg {
                name: "interval",
                help: "The central interval whose coverage is scored, 0.9 if omitted",
            },
            Arg {
                name: "output",
                help: "\"summary\" (default: each metric's mean per model) or \"diagonals\" (a row per model and diagonal)",
            },
            ORIGINS,
        ],
        run: diagnostics::backtest,
    },
    Function {
        symbol: "pro_res_excess_pattern",
        name: "PRO.RES.EXCESS.PATTERN",
        help: "An excess layer's development factors derived from a ground-up incurred triangle and the ultimate severity by the scale shift, with claim counts optional.",
        args: &[
            Arg {
                name: "triangle",
                help: "Cumulative ground-up incurred losses, one row per origin, one column per age",
            },
            EXCESS_ATTACHMENT,
            EXCESS_LIMIT,
            Arg {
                name: "family",
                help: "The ultimate severity's family, as PRO.SEV.CDF's, trended to the origins' level",
            },
            Arg {
                name: "p1",
                help: "The severity's first parameter",
            },
            Arg {
                name: "p2",
                help: "The severity's second parameter",
            },
            Arg {
                name: "p3",
                help: "The severity's third parameter, for the families that take one",
            },
            Arg {
                name: "counts",
                help: "Reported claim counts on the same cells; without them counts are taken as complete at every age",
            },
            Arg {
                name: "tail",
                help: "The ground-up tail factor; 1 if omitted",
            },
            Arg {
                name: "cap",
                help: "The per-claim limit the ground-up triangle is capped at; uncapped if omitted",
            },
            EXCESS_OUTPUT,
        ],
        run: layers::scale_shift,
    },
    Function {
        symbol: "pro_res_excess_shape",
        name: "PRO.RES.EXCESS.SHAPE",
        help: "An excess layer's development by Pinto and Gogol's shape drift: the Pareto shape above a threshold moving with maturity, from counts or a base layer's losses.",
        args: &[
            Arg {
                name: "triangle",
                help: "Cumulative counts above the threshold, or losses in the base layer, one row per origin",
            },
            EXCESS_ATTACHMENT,
            EXCESS_LIMIT,
            Arg {
                name: "threshold",
                help: "The Pareto tail's lower bound; the layer attaches at or above it",
            },
            Arg {
                name: "alphas",
                help: "The Pareto shape at each age, one per triangle column",
            },
            Arg {
                name: "ultimate_alpha",
                help: "The shape of the fully developed claims",
            },
            Arg {
                name: "base",
                help: "\"counts\" (default) when the triangle holds the counts above the threshold, or the attachment of the base layer whose losses it holds",
            },
            Arg {
                name: "base_limit",
                help: "The base layer's limit; unlimited if omitted",
            },
            Arg {
                name: "tail",
                help: "The base development's tail factor; 1 if omitted",
            },
            EXCESS_OUTPUT,
        ],
        run: layers::shape_drift,
    },
    Function {
        symbol: "pro_res_benchmark_curve",
        name: "PRO.RES.BENCHMARK.CURVE",
        help: "A log-logistic or Weibull growth curve fitted to a benchmark pattern by weighted least squares: the fit, or the pattern at any ages with a tail.",
        args: &[
            Arg {
                name: "ages",
                help: "The benchmark's ages in months",
            },
            Arg {
                name: "values",
                help: "The benchmark at those ages, as kind says",
            },
            Arg {
                name: "kind",
                help: "\"percent\" (default) for percents developed or \"cdf\" for factors to ultimate",
            },
            Arg {
                name: "curve",
                help: "\"loglogistic\" (default) or \"weibull\"",
            },
            Arg {
                name: "weights",
                help: "A weight per age for the least squares; 1 if omitted",
            },
            Arg {
                name: "max_age",
                help: "The age in months at which development stops; never if omitted",
            },
            Arg {
                name: "origin_width",
                help: "Measure ages from the average date of loss of origin periods this many months wide (12 for accident years); from the period's start if omitted",
            },
            Arg {
                name: "at_ages",
                help: "The ages at which \"pattern\" and \"cdf\" give the curve; the benchmark's if omitted",
            },
            Arg {
                name: "output",
                help: "\"fit\" (default), \"pattern\" (percents developed, a row) or \"cdf\" (factors to ultimate, a row)",
            },
        ],
        run: layers::benchmark_curve,
    },
    Function {
        symbol: "pro_res_ulae",
        name: "PRO.RES.ULAE",
        help: "Unpaid ULAE (Friedland ch. 17): paid ULAE over a claims basis by calendar year, the ratio applied to what remains; classical, Kittel or Conger and Nolibos.",
        args: &[
            Arg {
                name: "paid_ulae",
                help: "Paid ULAE by calendar year",
            },
            Arg {
                name: "paid",
                help: "Paid claims by calendar year (expected paid for Mango and Allen)",
            },
            Arg {
                name: "case_outstanding",
                help: "Case outstanding at the valuation date: one total, or one per accident year",
            },
            Arg {
                name: "ibnr",
                help: "Total IBNR at the valuation date, as case_outstanding",
            },
            Arg {
                name: "technique",
                help: "\"classical\" (default), \"kittel\" or \"conger_nolibos\"",
            },
            Arg {
                name: "ratio",
                help: "The selected ULAE ratio; the ratio of the totals if omitted",
            },
            Arg {
                name: "weights",
                help: "Classical: the share spent opening a claim (0.5). Conger and Nolibos: U1 and U2, or U1, U2 and U3",
            },
            Arg {
                name: "reported",
                help: "By calendar year: incurred claims (Kittel) or the ultimate of claims reported (Conger and Nolibos, R)",
            },
            Arg {
                name: "closed",
                help: "By calendar year: the ultimate of claims closed (Conger and Nolibos, C), when U3 is not 0",
            },
            Arg {
                name: "pure_ibnr",
                help: "IBNR on claims not yet reported, as case_outstanding; needed by Conger and Nolibos when U1 is not 0",
            },
            Arg {
                name: "unclosed",
                help: "Ultimate of claims not yet closed, as case_outstanding, when U3 is not 0",
            },
            Arg {
                name: "ultimate",
                help: "Ultimate claims by accident year, for Conger and Nolibos' three total forms",
            },
            Arg {
                name: "output",
                help: "\"summary\" (default), \"years\" (basis and ratio by calendar year) or \"rows\" (unpaid by row)",
            },
        ],
        run: expenses::ulae,
    },
    Function {
        symbol: "pro_tri_incremental",
        name: "PRO.TRI.INCREMENTAL",
        help: "A cumulative triangle's incremental values, laid out as the triangle.",
        args: &[TRIANGLE],
        run: triangles::incremental,
    },
    Function {
        symbol: "pro_tri_cumulative",
        name: "PRO.TRI.CUMULATIVE",
        help: "An incremental triangle's cumulative values, laid out as the triangle.",
        args: &[Arg {
            name: "triangle",
            help: "Incremental values: one row per origin (oldest first), one column per age; blank where unobserved",
        }],
        run: triangles::cumulative,
    },
    Function {
        symbol: "pro_tri_linkratios",
        name: "PRO.TRI.LINKRATIOS",
        help: "A cumulative triangle's age-to-age link ratios, one column fewer than its ages.",
        args: &[TRIANGLE],
        run: triangles::link_ratios,
    },
    Function {
        symbol: "pro_tri_latest",
        name: "PRO.TRI.LATEST",
        help: "Each origin's latest observed value (the latest diagonal), a column.",
        args: &[TRIANGLE],
        run: triangles::latest,
    },
    Function {
        symbol: "pro_sev_cdf",
        name: "PRO.SEV.CDF",
        help: "A severity's distribution function P(X <= x) at each x.",
        args: &[X, FAMILY, P1, P2, P3],
        run: pricing::cdf,
    },
    Function {
        symbol: "pro_sev_survival",
        name: "PRO.SEV.SURVIVAL",
        help: "A severity's survival function P(X > x) at each x.",
        args: &[X, FAMILY, P1, P2, P3],
        run: pricing::survival,
    },
    Function {
        symbol: "pro_sev_quantile",
        name: "PRO.SEV.QUANTILE",
        help: "A severity's quantile (VaR) at each probability p.",
        args: &[PROBABILITY, FAMILY, P1, P2, P3],
        run: pricing::quantile,
    },
    Function {
        symbol: "pro_sev_stats",
        name: "PRO.SEV.STATS",
        help: "A severity's family, mean, SD and CV.",
        args: &[FAMILY, P1, P2, P3],
        run: pricing::stats,
    },
    Function {
        symbol: "pro_prc_ler",
        name: "PRO.PRC.LER",
        help: "Loss elimination ratio of a deductible, LEV(d) / E[X]: the credit for a straight deductible.",
        args: &[
            Arg {
                name: "deductible",
                help: "Deductible(s): a number or a range",
            },
            FAMILY,
            P1,
            P2,
            P3,
        ],
        run: pricing::ler,
    },
    Function {
        symbol: "pro_prc_pareto_extrapolate",
        name: "PRO.PRC.PARETO.EXTRAPOLATE",
        help: "Pareto extrapolation: expected loss of each to layer per unit of the from layer's, at this alpha.",
        args: &[
            arg("from_limit", "The rated layer's limit, or \"unlimited\""),
            arg("from_attachment", "The rated layer's attachment"),
            arg(
                "to_limit",
                "Limit(s) of the layer(s) to rate: a number, a range or \"unlimited\"",
            ),
            arg(
                "to_attachment",
                "Attachment(s) of the layer(s) to rate; a column against a row of limits gives a table",
            ),
            arg("alpha", "The Pareto alpha"),
            TRUNCATION,
        ],
        run: pricing::pareto_extrapolate,
    },
    Function {
        symbol: "pro_prc_pareto_alpha",
        name: "PRO.PRC.PARETO.ALPHA",
        help: "The Pareto alpha at which two layers have the given expected losses.",
        args: &[
            arg("limit1", "First layer's limit, or \"unlimited\""),
            arg("attachment1", "First layer's attachment"),
            arg("loss1", "First layer's expected loss"),
            arg("limit2", "Second layer's limit, or \"unlimited\""),
            arg("attachment2", "Second layer's attachment"),
            arg("loss2", "Second layer's expected loss"),
            TRUNCATION,
        ],
        run: pricing::pareto_alpha_layers,
    },
    Function {
        symbol: "pro_prc_pareto_alpha_freqlayer",
        name: "PRO.PRC.PARETO.ALPHA.FREQLAYER",
        help: "The Pareto alpha at which a frequency of losses above a threshold gives a layer its expected loss.",
        args: &[
            arg(
                "threshold",
                "The loss size the frequency counts losses above",
            ),
            arg(
                "frequency",
                "Expected number of losses above the threshold a year",
            ),
            arg("limit", "The layer's limit, or \"unlimited\""),
            arg("attachment", "The layer's attachment"),
            arg("loss", "The layer's expected loss a year"),
            TRUNCATION,
        ],
        run: pricing::pareto_alpha_frequency_layer,
    },
    Function {
        symbol: "pro_prc_pareto_alpha_freqs",
        name: "PRO.PRC.PARETO.ALPHA.FREQS",
        help: "The Pareto alpha between two frequencies above two thresholds.",
        args: &[
            arg("threshold1", "First threshold"),
            arg(
                "frequency1",
                "Expected number of losses above the first threshold a year",
            ),
            arg("threshold2", "Second threshold"),
            arg(
                "frequency2",
                "Expected number of losses above the second threshold a year",
            ),
            TRUNCATION,
        ],
        run: pricing::pareto_alpha_frequencies,
    },
    Function {
        symbol: "pro_prc_lev",
        name: "PRO.PRC.LEV",
        help: "Limited expected value E[min(X, limit)] of a severity, per limit.",
        args: &[LIMIT, FAMILY, P1, P2, P3],
        run: pricing::lev,
    },
    Function {
        symbol: "pro_prc_layer",
        name: "PRO.PRC.LAYER",
        help: "Expected loss to the layer limit xs attachment per ground-up loss.",
        args: &[LIMIT, ATTACHMENT, FAMILY, P1, P2, P3],
        run: pricing::layer,
    },
    Function {
        symbol: "pro_prc_layer_var",
        name: "PRO.PRC.LAYER.VAR",
        help: "Variance of the loss to the layer limit xs attachment per ground-up loss.",
        args: &[LIMIT, ATTACHMENT, FAMILY, P1, P2, P3],
        run: pricing::layer_variance,
    },
    Function {
        symbol: "pro_prc_layer_cv",
        name: "PRO.PRC.LAYER.CV",
        help: "CV of the loss to the layer, given a loss above its attachment.",
        args: &[LIMIT, ATTACHMENT, FAMILY, P1, P2, P3],
        run: pricing::layer_coefficient_of_variation,
    },
    Function {
        symbol: "pro_prc_ilf",
        name: "PRO.PRC.ILF",
        help: "Increased limit factor LEV(limit) / LEV(basic_limit).",
        args: &[
            LIMIT,
            Arg {
                name: "basic_limit",
                help: "The basic limit the factors are relative to",
            },
            FAMILY,
            P1,
            P2,
            P3,
        ],
        run: pricing::increased_limit_factor,
    },
    Function {
        symbol: "pro_prc_exposure_curve",
        name: "PRO.PRC.EXPOSURE.CURVE",
        help: "Exposure curve G(x): the share of a risk's expected loss below a fraction x of its MPL. A column of x against a row of c (or b, g) gives one column per curve.",
        args: &[
            Arg {
                name: "x",
                help: "Fraction(s) of the MPL, between 0 and 1: a number or a range",
            },
            EXPOSURE_CURVE,
            CP1,
            CP2,
            CP3,
        ],
        run: exposure::exposure_curve,
    },
    Function {
        symbol: "pro_prc_exposure_share",
        name: "PRO.PRC.EXPOSURE.SHARE",
        help: "Share of a risk's expected loss in the layer limit xs attachment, for a risk of the given MPL.",
        args: &[LIMIT, ATTACHMENT, MPL, EXPOSURE_CURVE, CP1, CP2, CP3],
        run: exposure::share,
    },
    Function {
        symbol: "pro_prc_exposure_quantile",
        name: "PRO.PRC.EXPOSURE.QUANTILE",
        help: "Destruction rate (loss over MPL) at each probability, for simulating losses from the curve. A column of u against a row of c (or b, g) gives one column per curve.",
        args: &[PROBABILITY, EXPOSURE_CURVE, CP1, CP2, CP3],
        run: exposure::quantile,
    },
    Function {
        symbol: "pro_prc_exposure_stats",
        name: "PRO.PRC.EXPOSURE.STATS",
        help: "The curve's b, g, mean destruction rate and probability of a total loss.",
        args: &[EXPOSURE_CURVE, CP1, CP2, CP3],
        run: exposure::stats,
    },
    Function {
        symbol: "pro_prc_swissre_c",
        name: "PRO.PRC.SWISSRE.C",
        help: "The Swiss Re c whose mean destruction rate (expected loss over MPL) is rate.",
        args: &[Arg {
            name: "rate",
            help: "Mean destruction rate(s), in (0, 1]: a number or a range",
        }],
        run: exposure::swiss_re_c,
    },
    Function {
        symbol: "pro_prc_swissre_c_layer",
        name: "PRO.PRC.SWISSRE.C.LAYER",
        help: "The Swiss Re c whose share of a risk's expected loss in limit xs attachment is share.",
        args: &[
            LIMIT,
            ATTACHMENT,
            MPL,
            Arg {
                name: "share",
                help: "The layer's share(s) of the risk's expected loss, between 0 and 1",
            },
        ],
        run: exposure::swiss_re_c_layer,
    },
    Function {
        symbol: "pro_prc_profile",
        name: "PRO.PRC.PROFILE",
        help: "Exposure-rated risk profile: each band's expected claims, surplus cession and loss to a per-risk layer, with a total.",
        args: &[
            Arg {
                name: "sums_insured",
                help: "Each band's sum insured (its representative risk, taken as the MPL): a row or column",
            },
            Arg {
                name: "expected_losses",
                help: "Each band's expected annual loss (premium times loss ratio): one per band",
            },
            Arg {
                name: "limit",
                help: "The per-risk layer's limit, or \"unlimited\"",
            },
            Arg {
                name: "attachment",
                help: "The per-risk layer's attachment; 0 if omitted",
            },
            EXPOSURE_CURVE,
            Arg {
                name: "p1",
                help: "Swiss Re c or MBBEFD b (one, or one per band), or a tabulated curve's x values",
            },
            Arg {
                name: "p2",
                help: "MBBEFD g (one, or one per band), or a tabulated curve's G(x) values",
            },
            CP3,
            Arg {
                name: "lower",
                help: "Each band's lowest sum insured, a blank for a band without bounds; omitted for none",
            },
            Arg {
                name: "upper",
                help: "Each band's highest sum insured, a blank for a band without bounds",
            },
            Arg {
                name: "spread",
                help: "How a band spreads its sums insured between its bounds: \"uniform\" (default), \"tilted\" or \"auto\"",
            },
            Arg {
                name: "retention",
                help: "A surplus treaty's retention line, which the layer inures to; omitted for none",
            },
            Arg {
                name: "lines",
                help: "The surplus treaty's number of lines",
            },
        ],
        run: exposure::profile,
    },
    Function {
        symbol: "pro_prc_cred_standard",
        name: "PRO.PRC.CRED.STANDARD",
        help: "Full credibility standard in expected claims (limited fluctuation): within k of the mean with probability p.",
        args: &[
            Arg {
                name: "p",
                help: "Probability, such as 0.90: a number or a range",
            },
            Arg {
                name: "k",
                help: "Tolerance, such as 0.05: a number or a range; a row against a column of p gives a table",
            },
            Arg {
                name: "kind",
                help: "\"frequency\" (default), \"severity\" or \"pure_premium\"",
            },
            Arg {
                name: "cv",
                help: "The severity's coefficient of variation, for the severity and pure premium standards",
            },
        ],
        run: credibility::standard,
    },
    Function {
        symbol: "pro_prc_cred_z",
        name: "PRO.PRC.CRED.Z",
        help: "Partial credibility by the square root rule, min(1, sqrt(n / standard)).",
        args: &[
            Arg {
                name: "n",
                help: "Observed claims: a number or a range",
            },
            Arg {
                name: "standard",
                help: "The full credibility standard in claims: a number or a range",
            },
        ],
        run: credibility::z,
    },
    Function {
        symbol: "pro_prc_buhlmann",
        name: "PRO.PRC.BUHLMANN",
        help: "Buhlmann-Straub credibility: each group's weight, mean, credibility factor and premium.",
        args: &[RATIOS, WEIGHTS, ESTIMATOR, GROUPS],
        run: credibility::buhlmann,
    },
    Function {
        symbol: "pro_prc_buhlmann_params",
        name: "PRO.PRC.BUHLMANN.PARAMS",
        help: "Buhlmann-Straub structure parameters: collective mean, between and within variances, k.",
        args: &[RATIOS, WEIGHTS, ESTIMATOR],
        run: credibility::buhlmann_params,
    },
    Function {
        symbol: "pro_yearfraction",
        name: "PRO.YEARFRACTION",
        help: "An Excel date on Werner and Modlin's half-month grid, as a year fraction (30 June 2013 is 2013.5).",
        args: &[Arg {
            name: "date",
            help: "Excel date(s): a date or a range",
        }],
        run: ratemaking::year_fraction_of,
    },
    Function {
        symbol: "pro_reverse",
        name: "PRO.REVERSE",
        help: "A row or column reversed into a column, padded on top or cut to the last values at a length.",
        args: &[
            Arg {
                name: "row",
                help: "Numbers: a row or a column",
            },
            Arg {
                name: "length",
                help: "Rows out: longer pads the top with pad, shorter keeps the last values (default all)",
            },
            Arg {
                name: "pad",
                help: "The value padded on top (default 1)",
            },
        ],
        run: ratemaking::reverse,
    },
    Function {
        symbol: "pro_prc_onlevel",
        name: "PRO.PRC.ONLEVEL",
        help: "On-level factor of each period's premium by the parallelogram method: current over average rate level.",
        args: &[EFFECTIVE, CHANGES, FROM, TO, PERIOD, TERM, APPLIES, GIVEN],
        run: ratemaking::on_level,
    },
    Function {
        symbol: "pro_prc_ratelevel",
        name: "PRO.PRC.RATELEVEL",
        help: "One period's premium by rate level (the parallelogram's cells), average and current levels, on-level factor.",
        args: &[EFFECTIVE, CHANGES, FROM, TO, PERIOD, TERM, APPLIES, GIVEN],
        run: ratemaking::rate_level,
    },
    Function {
        symbol: "pro_prc_avgdate",
        name: "PRO.PRC.AVGDATE",
        help: "Average written or earned (accident) date of each period, for trend lengths.",
        args: &[
            FROM,
            TO,
            PERIOD,
            TERM,
            Arg {
                name: "basis",
                help: "\"earned\" (default; the average accident date of losses) or \"written\"",
            },
        ],
        run: ratemaking::average_date,
    },
    Function {
        symbol: "pro_prc_trend_fit",
        name: "PRO.PRC.TREND.FIT",
        help: "Least-squares trend of values over time: annual change, intercept, slope, R-squared.",
        args: &[
            Arg {
                name: "times",
                help: "Times in years (2011.25 for a quarter) or Excel dates",
            },
            Arg {
                name: "values",
                help: "Values at those times (frequencies, severities, average premiums), the same number of cells",
            },
            Arg {
                name: "kind",
                help: "\"exponential\" (default; ln y on time) or \"linear\"",
            },
        ],
        run: ratemaking::trend_fit,
    },
    Function {
        symbol: "pro_prc_trend_factors",
        name: "PRO.PRC.TREND.FACTORS",
        help: "Trend factor of each accident year's losses or premium to a treaty period by a calendar-year rate schedule.",
        args: &[
            Arg {
                name: "years",
                help: "Accident years, one factor each, in order",
            },
            Arg {
                name: "trend_years",
                help: "The schedule's calendar years; a fully blank row is skipped",
            },
            Arg {
                name: "trend_rates",
                help: "The schedule's annual rates as decimals, one per calendar year; a year not listed takes the latest year's rate",
            },
            Arg {
                name: "inception",
                help: "The treaty's inception: a decimal year (2026.0) or an Excel date",
            },
            Arg {
                name: "basis",
                help: "\"RAD\" (default; losses to inception + 1, premium + 0.5) or \"LOD\" (losses + 0.5, premium at inception)",
            },
            Arg {
                name: "incomplete",
                help: "TRUE when the latest accident year is incomplete (default FALSE)",
            },
            Arg {
                name: "cutoff",
                help: "Months complete in an incomplete latest year, 1 to 12 (default 12)",
            },
            Arg {
                name: "kind",
                help: "\"loss\" (default; from mid-year) or \"premium\" (from the start of the year)",
            },
            Arg {
                name: "output",
                help: "\"factors\" (default; one column) or \"detail\" (Year, Start, Target, Factor)",
            },
        ],
        run: ratemaking::trend_factors,
    },
    Function {
        symbol: "pro_prc_lr_experience",
        name: "PRO.PRC.LR.EXPERIENCE",
        help: "Loss ratio method: each year's projected premium, losses and loss ratio, and the total.",
        args: &[
            Arg {
                name: "earned_premium",
                help: "Earned premium per experience year",
            },
            Arg {
                name: "losses",
                help: "Reported (or paid) losses per year, the same count",
            },
            Arg {
                name: "on_level",
                help: "Factor to the current rate level: one value for every year, or one per year; 1 if omitted",
            },
            Arg {
                name: "premium_trend",
                help: "Premium trend factor: one value for every year, or one per year; 1 if omitted",
            },
            Arg {
                name: "development",
                help: "Loss development factor to ultimate: one value for every year, or one per year; 1 if omitted",
            },
            Arg {
                name: "loss_trend",
                help: "Loss trend factor: one value for every year, or one per year; 1 if omitted",
            },
            Arg {
                name: "lae",
                help: "1 + the LAE ratio not in losses: one value for every year, or one per year; 1 if omitted",
            },
        ],
        run: ratemaking::lr_experience,
    },
    Function {
        symbol: "pro_prc_lr_cumulative",
        name: "PRO.PRC.LR.CUMULATIVE",
        help: "Running premium-weighted loss ratio: each row's sum of loss ratio x premium over the sum of premium to date (0 with no premium).",
        args: &[
            Arg {
                name: "loss_ratios",
                help: "Loss ratios: a row or column",
            },
            Arg {
                name: "premiums",
                help: "Earned premiums, one per loss ratio; a row with both blank adds nothing",
            },
        ],
        run: ratemaking::lr_cumulative,
    },
    Function {
        symbol: "pro_prc_pp_experience",
        name: "PRO.PRC.PP.EXPERIENCE",
        help: "Pure premium method: each year's exposure, projected losses and pure premium, and the total.",
        args: &[
            Arg {
                name: "exposure",
                help: "Earned exposure per experience year",
            },
            Arg {
                name: "losses",
                help: "Reported (or paid) losses per year, the same count",
            },
            Arg {
                name: "development",
                help: "Loss development factor to ultimate: one value for every year, or one per year; 1 if omitted",
            },
            Arg {
                name: "loss_trend",
                help: "Loss trend factor: one value for every year, or one per year; 1 if omitted",
            },
            Arg {
                name: "lae",
                help: "1 + the LAE ratio not in losses: one value for every year, or one per year; 1 if omitted",
            },
        ],
        run: ratemaking::pp_experience,
    },
    Function {
        symbol: "pro_prc_indicated_change",
        name: "PRO.PRC.INDICATED.CHANGE",
        help: "Loss ratio method's indicated change, (LR + F) / (1 - V - Q) - 1.",
        args: &[
            Arg {
                name: "loss_ratio",
                help: "Projected loss and LAE ratio at current rates: a number or a range",
            },
            Arg {
                name: "variable",
                help: "Variable expense provision, a fraction of premium (0.25 for 25%)",
            },
            Arg {
                name: "profit",
                help: "Underwriting profit provision, a fraction of premium (may be negative)",
            },
            Arg {
                name: "fixed_ratio",
                help: "Fixed expense ratio to premium; 0 if omitted",
            },
        ],
        run: ratemaking::indicated_change,
    },
    Function {
        symbol: "pro_prc_indicated_rate",
        name: "PRO.PRC.INDICATED.RATE",
        help: "Pure premium method's indicated rate, (PP + fixed) / (1 - V - Q).",
        args: &[
            Arg {
                name: "pure_premium",
                help: "Projected pure premium with LAE (and other costs per exposure): a number or a range",
            },
            Arg {
                name: "variable",
                help: "Variable expense provision, a fraction of premium (0.25 for 25%)",
            },
            Arg {
                name: "profit",
                help: "Underwriting profit provision, a fraction of premium (may be negative)",
            },
            Arg {
                name: "fixed_per_exposure",
                help: "Fixed expense per exposure; 0 if omitted",
            },
        ],
        run: ratemaking::indicated_rate,
    },
    Function {
        symbol: "pro_prc_permissible_lr",
        name: "PRO.PRC.PERMISSIBLE.LR",
        help: "Permissible loss ratio, 1 - F - V - Q.",
        args: &[
            Arg {
                name: "variable",
                help: "Variable expense provision, a fraction of premium (0.25 for 25%)",
            },
            Arg {
                name: "profit",
                help: "Underwriting profit provision, a fraction of premium (may be negative)",
            },
            Arg {
                name: "fixed_ratio",
                help: "Fixed expense ratio to premium; 0 if omitted",
            },
        ],
        run: ratemaking::permissible_lr,
    },
    Function {
        symbol: "pro_prc_trended_present",
        name: "PRO.PRC.TRENDED.PRESENT",
        help: "Trended present rates complement as a change: (1 + indicated) / (1 + implemented) * trend - 1.",
        args: &[
            Arg {
                name: "prior_indicated",
                help: "The last review's indicated change",
            },
            Arg {
                name: "prior_implemented",
                help: "The change taken then",
            },
            Arg {
                name: "trend",
                help: "Trend factor from the last target effective date to the new one",
            },
        ],
        run: ratemaking::trended_present,
    },
    Function {
        symbol: "pro_prc_cred_weighted",
        name: "PRO.PRC.CRED.WEIGHTED",
        help: "Credibility-weighted estimate, Z * estimate + (1 - Z) * complement.",
        args: &[
            Arg {
                name: "estimate",
                help: "The indication: a number or a range",
            },
            Arg {
                name: "credibility",
                help: "Z, between 0 and 1",
            },
            Arg {
                name: "complement",
                help: "The complement of credibility",
            },
        ],
        run: ratemaking::cred_weighted,
    },
    Function {
        symbol: "pro_prc_expenses",
        name: "PRO.PRC.EXPENSES",
        help: "Premium-based projection: fixed and variable expense ratios from each category's ratio and fixed share.",
        args: &[
            Arg {
                name: "ratios",
                help: "Each expense category's ratio to premium",
            },
            Arg {
                name: "fixed_shares",
                help: "Each category's fixed share, 0 to 1; all variable if omitted",
            },
        ],
        run: ratemaking::expenses,
    },
    Function {
        symbol: "pro_prc_burningcost",
        name: "PRO.PRC.BURNINGCOST",
        help: "Burning cost from large losses: each accident year's trended layer losses, developed, over its premium.",
        args: &[
            Arg {
                name: "accident",
                help: "Each loss's accident date (an Excel date or a decimal year): a column",
            },
            Arg {
                name: "amounts",
                help: "Each loss's amount (incurred at the latest valuation), the same count",
            },
            Arg {
                name: "limits",
                help: "Each layer's limit, a row (or \"unlimited\")",
            },
            Arg {
                name: "attachments",
                help: "Each layer's attachment: one, or one per limit",
            },
            Arg {
                name: "years",
                help: "The accident years to rate, a column",
            },
            Arg {
                name: "premiums",
                help: "Each year's on-level subject premium (or exposure)",
            },
            Arg {
                name: "development",
                help: "Each year's excess development factor for its layer losses: one, or one per year; 1 if omitted",
            },
            Arg {
                name: "trend",
                help: "Annual severity trend (0.05 for 5%) to trend_to, or a trend factor per loss; none if omitted",
            },
            Arg {
                name: "trend_to",
                help: "The prospective period's average accident date the losses are trended to",
            },
            Arg {
                name: "threshold",
                help: "The reporting threshold: losses trended below threshold times the largest trend factor are left out",
            },
            Arg {
                name: "agg_deductible",
                help: "Each layer's annual aggregate deductible: one, or one per layer; none if omitted",
            },
            Arg {
                name: "agg_limit",
                help: "Each layer's annual aggregate limit: one, or one per layer; none if omitted",
            },
        ],
        run: experience::burning_cost,
    },
    Function {
        symbol: "pro_cap_agg_stats",
        name: "PRO.CAP.AGG.STATS",
        help: "Aggregate (compound) annual loss, ground up or to a per-occurrence layer: mean, SD, CV, skewness, VaR, TVaR.",
        args: &[
            Arg {
                name: "count_mean",
                help: "Expected number of claims a year",
            },
            Arg {
                name: "dispersion",
                help: "Var N / E N: 1 Poisson (default), above 1 negative binomial, below 1 binomial",
            },
            FAMILY,
            P1,
            P2,
            P3,
            Arg {
                name: "limit",
                help: "A per-occurrence layer's limit (or \"unlimited\"); ground up if limit and attachment are omitted",
            },
            Arg {
                name: "attachment",
                help: "The per-occurrence layer's attachment; 0 if omitted",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities for VaR and TVaR: a row or column; 0.99, 0.995, 0.999 if omitted",
            },
            Arg {
                name: "step",
                help: "The grid's step, with points; sized automatically if both are omitted",
            },
            Arg {
                name: "points",
                help: "The grid's number of points: the severity is rounded onto it, its mass above lumped at the top",
            },
        ],
        run: aggregate::stats,
    },
    Function {
        symbol: "pro_cap_agg_layers",
        name: "PRO.CAP.AGG.LAYERS",
        help: "Per-occurrence layer statistics, one column per layer: chances of attaching and exhausting, annual moments.",
        args: &[
            Arg {
                name: "count_mean",
                help: "Expected number of claims a year",
            },
            Arg {
                name: "dispersion",
                help: "Var N / E N: 1 Poisson (default), above 1 negative binomial, below 1 binomial",
            },
            FAMILY,
            P1,
            P2,
            P3,
            Arg {
                name: "limits",
                help: "Each layer's limit (or \"unlimited\"): a row",
            },
            Arg {
                name: "attachments",
                help: "Each layer's attachment: one, or one per limit",
            },
            Arg {
                name: "shares",
                help: "Each layer's placed share: one, or one per limit; 1 if omitted",
            },
            Arg {
                name: "step",
                help: "The grid's step, with points; sized automatically if both are omitted",
            },
            Arg {
                name: "points",
                help: "The grid's number of points: the severity is rounded onto it, its mass above lumped at the top",
            },
        ],
        run: aggregate::layers,
    },
    Function {
        symbol: "pro_cap_agg_cover",
        name: "PRO.CAP.AGG.COVER",
        help: "Aggregate covers (a stop loss) on the annual total, one column per cover: chances of attaching and exhausting, annual moments.",
        args: &[
            Arg {
                name: "count_mean",
                help: "Expected number of claims a year",
            },
            Arg {
                name: "dispersion",
                help: "Var N / E N: 1 Poisson (default), above 1 negative binomial, below 1 binomial",
            },
            FAMILY,
            P1,
            P2,
            P3,
            Arg {
                name: "limits",
                help: "Each cover's annual limit (or \"unlimited\"): a row",
            },
            Arg {
                name: "retentions",
                help: "Each cover's annual retention: one, or one per limit",
            },
            Arg {
                name: "shares",
                help: "Each cover's placed share: one, or one per limit; 1 if omitted",
            },
            Arg {
                name: "occ_limits",
                help: "Per-occurrence layers inuring to the covers: their limits (a row); none if omitted",
            },
            Arg {
                name: "occ_attachments",
                help: "The per-occurrence layers' attachments: one, or one per occurrence limit",
            },
            Arg {
                name: "occ_shares",
                help: "The per-occurrence layers' placed shares: one, or one per occurrence limit; 1 if omitted",
            },
            Arg {
                name: "subject",
                help: "With occurrence layers, the covers sit on the total \"net\" of them (default) or on their \"ceded\" total",
            },
            Arg {
                name: "step",
                help: "The grid's step, with points; sized automatically if both are omitted",
            },
            Arg {
                name: "points",
                help: "The grid's number of points: the severity is rounded onto it, its mass above lumped at the top",
            },
        ],
        run: aggregate::cover,
    },
    Function {
        symbol: "pro_prc_tower_price",
        name: "PRO.PRC.TOWER.PRICE",
        help: "A reinsurance tower on the annual grid, each view (gross, layers, cover, net) priced by a distortion: loss, SD, premium, margin, loss ratio, rate on line.",
        args: &[
            Arg {
                name: "count_mean",
                help: "Expected number of claims a year",
            },
            Arg {
                name: "dispersion",
                help: "Var N / E N: 1 Poisson (default), above 1 negative binomial, below 1 binomial",
            },
            FAMILY,
            P1,
            P2,
            P3,
            Arg {
                name: "limit",
                help: "The gross per-claim limit (a policy limit) or \"unlimited\"; none if omitted",
            },
            Arg {
                name: "attachment",
                help: "The gross per-claim deductible; 0 if omitted",
            },
            Arg {
                name: "limits",
                help: "Each per-occurrence layer's limit (or \"unlimited\"): a row",
            },
            Arg {
                name: "attachments",
                help: "Each layer's attachment: one, or one per limit",
            },
            Arg {
                name: "shares",
                help: "Each layer's placed share: one, or one per limit; 1 if omitted",
            },
            Arg {
                name: "agg_deductibles",
                help: "Each layer's annual aggregate deductible: one, or one per limit; 0 if omitted",
            },
            Arg {
                name: "agg_limits",
                help: "Each layer's annual aggregate limit (or \"unlimited\"): one, or one per limit; unlimited if omitted",
            },
            Arg {
                name: "cover_limit",
                help: "A stop loss on the annual total net of the layers: its limit (or \"unlimited\"); none if omitted",
            },
            Arg {
                name: "cover_retention",
                help: "The stop loss's annual retention",
            },
            Arg {
                name: "distortion",
                help: "ccoc, ph, wang, tsallis, dual, tvar, exp, bitvar, beta, wtdtvar, clin, cll, lep or ly (aggregate's names)",
            },
            Arg {
                name: "parameter",
                help: "A number (ccoc r, ph rho, wang lambda, tsallis alpha, dual beta, tvar p, exp k), or a range: bitvar p0, p1, w; beta a, b; wtdtvar levels | weights; clin, cll, lep, ly r0 and the parameter",
            },
            Arg {
                name: "step",
                help: "The grid's step, with points; sized automatically if both are omitted",
            },
            Arg {
                name: "points",
                help: "The grid's number of points: the severity is rounded onto it, its mass above lumped at the top",
            },
        ],
        run: aggregate::tower_price,
    },
    Function {
        symbol: "pro_cap_agg_pml",
        name: "PRO.CAP.AGG.PML",
        help: "Occurrence and aggregate PML curves by return period: the year's largest occurrence and its total.",
        args: &[
            Arg {
                name: "count_mean",
                help: "Expected number of occurrences a year",
            },
            Arg {
                name: "dispersion",
                help: "Var N / E N: 1 Poisson (default), above 1 negative binomial, below 1 binomial",
            },
            FAMILY,
            P1,
            P2,
            P3,
            Arg {
                name: "return_periods",
                help: "Return periods in years (a row or column; below 1 read as probabilities); 2 to 1000 if omitted",
            },
            Arg {
                name: "step",
                help: "The aggregate grid's step, with points; sized automatically if both are omitted",
            },
            Arg {
                name: "points",
                help: "The aggregate grid's number of points: the severity is rounded onto it, its mass above lumped at the top",
            },
        ],
        run: aggregate::pml,
    },
    Function {
        symbol: "pro_res_bayes_odp",
        name: "PRO.RES.BAYES.ODP",
        help: "Bayesian ODP chain ladder sampled by MCMC (NUTS): reserves, parameters' posterior, or diagnostics.",
        args: &[
            TRIANGLE,
            Arg {
                name: "output",
                help: "\"reserves\" (default), \"params\" (posterior with R-hat and ESS) or \"diagnostics\"",
            },
            Arg {
                name: "draws",
                help: "Kept draws per chain, after as many warm-up draws (1000 if omitted, at most 20000)",
            },
            Arg {
                name: "chains",
                help: "Number of chains, run in parallel (4 if omitted, at most 8)",
            },
            SEED,
            SIMS,
            PERCENTILES,
            Arg {
                name: "prior_sd",
                help: "SD of the normal priors on the log-scale intercept, origin and development effects (10 if omitted). Keep it wide: a tight one pulls late columns toward the first column's level and raises the reserve",
            },
            PROCESS,
            ORIGINS,
        ],
        run: bayes::bayes_odp,
    },
    Function {
        symbol: "pro_res_bayes_bf",
        name: "PRO.RES.BAYES.BF",
        help: "Bayesian Bornhuetter-Ferguson by MCMC (NUTS): a gamma prior on each ultimate, a normalised pattern; reserves, ultimates, posterior or diagnostics.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            Arg {
                name: "apriori",
                help: "The a priori expected loss ratio, ultimate per unit of exposure, such as 0.75: one number for every origin",
            },
            Arg {
                name: "cv",
                help: "CV of the gamma prior on each origin's ultimate (0.1 if omitted); small holds the a priori firmly (classical BF), \"flat\" is the Bayesian chain ladder",
            },
            Arg {
                name: "output",
                help: "\"reserves\" (default), \"ultimates\", \"params\", \"diagnostics\" or \"new_year\" (a new year's predictive loss ratio and ultimate)",
            },
            Arg {
                name: "draws",
                help: "Kept draws per chain, after as many warm-up draws (1000 if omitted, at most 20000)",
            },
            Arg {
                name: "chains",
                help: "Number of chains, run in parallel (4 if omitted, at most 8)",
            },
            SEED,
            SIMS,
            PERCENTILES,
            Arg {
                name: "prior_sd",
                help: "SD of the normal priors on the pattern's log share ratios to the first age (10 if omitted)",
            },
            PROCESS,
            ORIGINS,
            Arg {
                name: "common_cv",
                help: "CV of one multiplier common to all origins' prior ultimates (omitted for none); needs a numeric cv",
            },
            Arg {
                name: "new_premium",
                help: "The premium of a new underwriting year, for output \"new_year\" (its predictive loss ratio and ultimate)",
            },
            Arg {
                name: "pattern_mean",
                help: "Prior mean of the log share ratio to the first age, one cell per triangle column (first blank): PRO.RES.INDUSTRY.PRIOR's pattern",
            },
            Arg {
                name: "pattern_sd",
                help: "Its prior SD, as pattern_mean; with both, prior_sd is unused",
            },
        ],
        run: bayes::bayes_bf,
    },
    Function {
        symbol: "pro_res_bayes_odp_completed",
        name: "PRO.RES.BAYES.ODP.COMPLETED",
        help: "Bayesian ODP completed triangle by MCMC (NUTS): each projected cell's posterior predictive mean, SD or percentiles at the levels asked for.",
        args: &[
            TRIANGLE,
            SIM_STATISTIC,
            Arg {
                name: "draws",
                help: "Kept draws per chain, after as many warm-up draws (1000 if omitted, at most 20000)",
            },
            Arg {
                name: "chains",
                help: "Number of chains, run in parallel (4 if omitted, at most 8)",
            },
            SEED,
            SIMS,
            LEVELS,
            Arg {
                name: "prior_sd",
                help: "SD of the normal priors on the log-scale intercept, origin and development effects (10 if omitted)",
            },
            PROCESS,
            ORIGINS,
        ],
        run: bayes::bayes_odp_completed,
    },
    Function {
        symbol: "pro_res_bayes_bf_completed",
        name: "PRO.RES.BAYES.BF.COMPLETED",
        help: "Bayesian BF completed triangle by MCMC (NUTS): each projected cell's posterior predictive mean, SD or percentiles at the levels asked for.",
        args: &[
            TRIANGLE,
            EXPOSURE,
            Arg {
                name: "apriori",
                help: "The a priori expected loss ratio, ultimate per unit of exposure, such as 0.75: one number for every origin",
            },
            Arg {
                name: "cv",
                help: "CV of the gamma prior on each origin's ultimate (0.1 if omitted); \"flat\" is the Bayesian chain ladder",
            },
            SIM_STATISTIC,
            Arg {
                name: "draws",
                help: "Kept draws per chain, after as many warm-up draws (1000 if omitted, at most 20000)",
            },
            Arg {
                name: "chains",
                help: "Number of chains, run in parallel (4 if omitted, at most 8)",
            },
            SEED,
            SIMS,
            LEVELS,
            Arg {
                name: "prior_sd",
                help: "SD of the normal priors on the pattern's log share ratios to the first age (10 if omitted)",
            },
            PROCESS,
            ORIGINS,
            Arg {
                name: "common_cv",
                help: "CV of one multiplier common to all origins' prior ultimates (omitted for none); needs a numeric cv",
            },
            Arg {
                name: "pattern_mean",
                help: "Prior mean of the log share ratio to the first age, one cell per triangle column (first blank): PRO.RES.INDUSTRY.PRIOR's pattern",
            },
            Arg {
                name: "pattern_sd",
                help: "Its prior SD, as pattern_mean; with both, prior_sd is unused",
            },
        ],
        run: bayes::bayes_bf_completed,
    },
    Function {
        symbol: "pro_res_industry_prior",
        name: "PRO.RES.INDUSTRY.PRIOR",
        help: "An industry prior for PRO.RES.BAYES.BF from other companies' triangles: the mean loss ratio, its CVs between and within companies, and a pattern prior.",
        args: &[
            Arg {
                name: "triangles",
                help: "The companies' cumulative triangles stacked: a row per origin, each company's rows together, oldest first",
            },
            Arg {
                name: "companies",
                help: "A company label per row of triangles",
            },
            Arg {
                name: "premiums",
                help: "The premium of each row's origin",
            },
            Arg {
                name: "min_developed",
                help: "Smallest share developed, by the industry pattern, for an origin's loss ratio to count (0.5 if omitted)",
            },
            Arg {
                name: "subtract_process",
                help: "TRUE: the CV less each company's ODP process error; FALSE (default): the realised spread",
            },
            Arg {
                name: "age",
                help: "The prior for a triangle that stops at this age (months): loss ratio and pattern to it; omitted for ultimate",
            },
            Arg {
                name: "output",
                help: "\"summary\" (default: apriori, CV, common CV, ...), \"pattern\" (prior by age) or \"report\" (exclusions, warnings)",
            },
        ],
        run: bayes::industry_prior,
    },
    Function {
        symbol: "pro_sev_fit",
        name: "PRO.SEV.FIT",
        help: "Maximum likelihood severity fit to large losses with reporting thresholds and censoring: parameters, fit against the data, or the families compared and ranked by AIC.",
        args: &[
            Arg {
                name: "losses",
                help: "The losses: a range; blank cells are skipped",
            },
            Arg {
                name: "family",
                help: "lognormal, gamma, weibull, loglogistic, exponential, burr, lomax, pareto, piecewise_pareto or gen_pareto; for \"compare\", blank or a range of names to fit only those",
            },
            Arg {
                name: "output",
                help: "\"params\" (default: parameters in PRO.SEV's order, SEs, AIC), \"gof\" (survival and Q-Q at each loss), \"compare\" (ranked by AIC when t is given) or \"curves\" (every fit's survival beside the plotting positions)",
            },
            Arg {
                name: "t",
                help: "Pareto families: the threshold (a row of thresholds for piecewise_pareto); for \"compare\", adds pareto and gen_pareto from it",
            },
            Arg {
                name: "truncation",
                help: "Pareto and piecewise_pareto: a truncation point, then optionally \"lp\" or \"wd\"",
            },
            Arg {
                name: "thresholds",
                help: "Reporting thresholds: one value or one per loss (0 if omitted)",
            },
            Arg {
                name: "censored",
                help: "TRUE where a policy limit capped the loss: one value or one per loss (FALSE if omitted)",
            },
            Arg {
                name: "weights",
                help: "Weights: one value or one per loss (1 if omitted)",
            },
            Arg {
                name: "upper",
                help: "Body families: truncation from above, the most a loss could be and still be kept; one value or one per loss (none if omitted)",
            },
            Arg {
                name: "points",
                help: "\"curves\": the most rows, the smallest and largest loss always kept (200 if omitted)",
            },
        ],
        run: fitting::severity_fit,
    },
    Function {
        symbol: "pro_sev_fit_ks",
        name: "PRO.SEV.FIT.KS",
        help: "Each fitted family's KS distance with its classical p-value and the p-value by the parametric bootstrap, which accounts for the fit, the thresholds and censoring.",
        args: &[
            Arg {
                name: "losses",
                help: "The losses: a range; blank cells are skipped",
            },
            Arg {
                name: "family",
                help: "A family name, a range of names, or blank for every body family (with t, the Pareto families too, ranked by AIC as in \"compare\")",
            },
            Arg {
                name: "t",
                help: "The threshold of pareto and gen_pareto; adds them to a blank family",
            },
            Arg {
                name: "thresholds",
                help: "Reporting thresholds: one value or one per loss (0 if omitted)",
            },
            Arg {
                name: "censored",
                help: "TRUE where a policy limit capped the loss: one value or one per loss (FALSE if omitted)",
            },
            Arg {
                name: "weights",
                help: "Whole numbers of losses: one value or one per loss (1 if omitted)",
            },
            Arg {
                name: "upper",
                help: "Body families: truncation from above; one value or one per loss (none if omitted)",
            },
            Arg {
                name: "limits",
                help: "Policy limits a replicate loss is censored at: one value or one per loss; blank: a censored loss's own value, none for the others",
            },
            Arg {
                name: "replicates",
                help: "Bootstrap samples per family, 999 if omitted (at most 100000); the p-value's error is about sqrt(p(1-p)/replicates)",
            },
            SEED,
        ],
        run: fitting::ks,
    },
    Function {
        symbol: "pro_sev_fit_grouped",
        name: "PRO.SEV.FIT.GROUPED",
        help: "A body family fitted to counts of losses in size bands, by maximum likelihood or minimum chi-square: parameters, SEs, chi-square and p-value, or each band's expected count.",
        args: &[
            Arg {
                name: "bounds",
                help: "Band bounds, one more than counts: a row or column; a last cell blank or \"inf\" opens the top band",
            },
            Arg {
                name: "counts",
                help: "The number of losses in each band (b_k, b_k+1]",
            },
            BODY_FAMILY,
            Arg {
                name: "method",
                help: "\"ml\" (default, maximum likelihood) or \"chi_square\" (minimum chi-square)",
            },
            Arg {
                name: "output",
                help: "\"params\" (default) or \"table\" (observed and expected count per band)",
            },
        ],
        run: fitting::grouped,
    },
    Function {
        symbol: "pro_sev_fit_lev",
        name: "PRO.SEV.FIT.LEV",
        help: "A body family fitted by the minimum distance between its limited expected values and empirical ones (Bahnemann): parameters and distance, or each size's fitted limited mean.",
        args: &[
            Arg {
                name: "sizes",
                help: "The sizes x at which the limited means are known: a row or column, increasing",
            },
            Arg {
                name: "lev",
                help: "The empirical limited expected value E[X; x] at each size",
            },
            BODY_FAMILY,
            Arg {
                name: "weights",
                help: "A weight per size for the squared distances (1 if omitted)",
            },
            Arg {
                name: "output",
                help: "\"params\" (default) or \"table\" (empirical and fitted limited mean per size)",
            },
        ],
        run: fitting::lev_distance,
    },
    Function {
        symbol: "pro_evt_thresholds",
        name: "PRO.EVT.THRESHOLDS",
        help: "Threshold choice for a GPD tail: at each threshold the mean excess and the fitted shape and modified scale, with SEs (R ismev).",
        args: &[
            DATA,
            Arg {
                name: "thresholds",
                help: "Thresholds: a row or column (the data's 50%, 55%, ..., 95% quantiles if omitted)",
            },
        ],
        run: evt::thresholds,
    },
    Function {
        symbol: "pro_evt_fit",
        name: "PRO.EVT.FIT",
        help: "Peaks over threshold: the GPD fitted to the exceedances with SEs, and the tail's VaR and TVaR.",
        args: &[
            DATA,
            Arg {
                name: "threshold",
                help: "The threshold u; the GPD fits the values above it, minus u",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities for VaR and TVaR (0.99, 0.995, 0.999 if omitted)",
            },
        ],
        run: evt::fit,
    },
    Function {
        symbol: "pro_evt_hill",
        name: "PRO.EVT.HILL",
        help: "Hill's estimate of the tail index from the k largest values, with its threshold and Pareto alpha.",
        args: &[
            DATA,
            Arg {
                name: "k",
                help: "Numbers of largest values: a row or column (ten from 5% to 50% of the data if omitted)",
            },
        ],
        run: evt::hill_estimates,
    },
    Function {
        symbol: "pro_prc_payout_pattern",
        name: "PRO.PRC.PAYOUT.PATTERN",
        help: "A payment pattern by time: share paid, paid to date, outstanding and the discount at a rate.",
        args: &[
            Arg {
                name: "times",
                help: "Payment times in years from inception: a row or column",
            },
            Arg {
                name: "values",
                help: "One per time: shares paid then, the share paid to date, or factors to ultimate (see kind)",
            },
            Arg {
                name: "kind",
                help: "\"shares\" (default, summing to 1), \"paid\" (share paid to date, the last 1) or \"factors\" (to ultimate, such as PRO.RES.CL.CDF, the last 1)",
            },
            Arg {
                name: "shift",
                help: "Years to move the pattern later (0 if omitted; 0.5 for losses occurring evenly over a year)",
            },
            Arg {
                name: "rate",
                help: "Annual effective discount rate (0 if omitted)",
            },
        ],
        run: payout::pattern_table,
    },
    Function {
        symbol: "pro_prc_payout_stats",
        name: "PRO.PRC.PAYOUT.STATS",
        help: "A payment pattern's discount factor, duration and discounted capital years at a rate.",
        args: &[
            Arg {
                name: "times",
                help: "Payment times in years from inception: a row or column",
            },
            Arg {
                name: "values",
                help: "One per time: shares paid then, the share paid to date, or factors to ultimate (see kind)",
            },
            Arg {
                name: "rate",
                help: "Annual effective discount rate, such as 0.04",
            },
            Arg {
                name: "kind",
                help: "\"shares\" (default, summing to 1), \"paid\" (share paid to date, the last 1) or \"factors\" (to ultimate, such as PRO.RES.CL.CDF, the last 1)",
            },
            Arg {
                name: "shift",
                help: "Years to move the pattern later (0 if omitted; 0.5 for losses occurring evenly over a year)",
            },
        ],
        run: payout::stats,
    },
    Function {
        symbol: "pro_prc_payout_price",
        name: "PRO.PRC.PAYOUT.PRICE",
        help: "A cost-of-capital price over the payout: P = E d + coc (assets - P) A, capital held while losses are outstanding.",
        args: &[
            Arg {
                name: "expected_loss",
                help: "Expected loss E[X], undiscounted",
            },
            Arg {
                name: "assets",
                help: "Assets backing the loss: the one-year risk measure, such as a VaR from PRO.CAP.AGG.STATS",
            },
            Arg {
                name: "coc",
                help: "Cost of capital, a spread over the discount rate, such as 0.1",
            },
            Arg {
                name: "times",
                help: "Payment times in years from inception: a row or column",
            },
            Arg {
                name: "values",
                help: "One per time: shares paid then, the share paid to date, or factors to ultimate (see kind)",
            },
            Arg {
                name: "rate",
                help: "Annual effective discount rate, such as 0.04",
            },
            Arg {
                name: "kind",
                help: "\"shares\" (default, summing to 1), \"paid\" (share paid to date, the last 1) or \"factors\" (to ultimate, such as PRO.RES.CL.CDF, the last 1)",
            },
            Arg {
                name: "shift",
                help: "Years to move the pattern later (0 if omitted; 0.5 for losses occurring evenly over a year)",
            },
        ],
        run: payout::price,
    },
    Function {
        symbol: "pro_prc_quote",
        name: "PRO.PRC.QUOTE",
        help: "A cover's technical premium (R + f) / (1 - e - b) with its build-up and market ratios, and the cover at each quoted premium.",
        args: &[
            Arg {
                name: "expected_loss",
                help: "Expected loss E[X]",
            },
            Arg {
                name: "risk_premium",
                help: "The risk-loaded premium R, such as PRO.PRC.TOWER.PRICE's premium",
            },
            Arg {
                name: "assets",
                help: "Assets backing the loss, for capital and its return (blank leaves them out)",
            },
            Arg {
                name: "expenses",
                help: "Internal expenses as a share of the premium (0 if omitted)",
            },
            Arg {
                name: "brokerage",
                help: "Brokerage as a share of the premium (0 if omitted)",
            },
            Arg {
                name: "fixed",
                help: "A fixed expense per contract, an amount (0 if omitted)",
            },
            Arg {
                name: "limit",
                help: "The limit at the placed share, for the rate on line and payback",
            },
            Arg {
                name: "quoted",
                help: "Quoted premiums: a value or a row, one column each",
            },
        ],
        run: quote::quote,
    },
    Function {
        symbol: "pro_cap_distortion",
        name: "PRO.CAP.DISTORTION",
        help: "A distortion's g(s) at each exceedance probability s.",
        args: &[
            Arg {
                name: "s",
                help: "Exceedance probabilities in [0, 1]: a number or a range",
            },
            Arg {
                name: "family",
                help: "ccoc, ph, wang, tsallis, dual, tvar, exp, bitvar, beta, wtdtvar, or with r0 clin, cll, lep, ly (aggregate's names)",
            },
            Arg {
                name: "parameter",
                help: "r (ccoc), rho (ph), lambda (wang), alpha (tsallis), beta (dual), p (tvar), k (exp), slope (clin), b (cll), r (lep, ly); a range for bitvar (p0, p1, w), beta (a, b) and wtdtvar (levels | weights)",
            },
            Arg {
                name: "r0",
                help: "clin, cll, lep and ly only: the intercept r0",
            },
        ],
        run: distortions::g,
    },
    Function {
        symbol: "pro_cap_distortion_price",
        name: "PRO.CAP.DISTORTION.PRICE",
        help: "A distortion's risk measure of a discrete or simulated distribution, with its mean and margin.",
        args: &[
            Arg {
                name: "values",
                help: "Outcomes: a range, any order (simulated draws when probs is omitted)",
            },
            Arg {
                name: "probs",
                help: "One probability per value, summing to 1 (equally likely if omitted)",
            },
            Arg {
                name: "family",
                help: "ccoc, ph, wang, tsallis, dual, tvar, exp, bitvar, beta, wtdtvar, or with r0 clin, cll, lep, ly (aggregate's names)",
            },
            Arg {
                name: "parameter",
                help: "r (ccoc), rho (ph), lambda (wang), alpha (tsallis), beta (dual), p (tvar), k (exp), slope (clin), b (cll), r (lep, ly); a range for bitvar (p0, p1, w), beta (a, b) and wtdtvar (levels | weights)",
            },
            Arg {
                name: "r0",
                help: "clin, cll, lep and ly only: the intercept r0",
            },
        ],
        run: distortions::price,
    },
    Function {
        symbol: "pro_cap_distortion_calibrate",
        name: "PRO.CAP.DISTORTION.CALIBRATE",
        help: "Each family's parameter that prices the outcomes at a target premium (CCoC, PH, Wang, dual, TVaR by default).",
        args: &[
            Arg {
                name: "values",
                help: "Outcomes: a range, any order (simulated draws when probs is omitted)",
            },
            Arg {
                name: "probs",
                help: "One probability per value, summing to 1 (equally likely if omitted)",
            },
            Arg {
                name: "premium",
                help: "The target premium, between the mean and the largest outcome (cap the outcomes at the assets first)",
            },
            Arg {
                name: "families",
                help: "Family names: a row or column (ccoc, ph, wang, dual, tvar if omitted), or \"extended\" (with tsallis)",
            },
            Arg {
                name: "r0",
                help: "clin, cll, lep and ly only: the intercept r0",
            },
        ],
        run: distortions::calibrate_families,
    },
    Function {
        symbol: "pro_cap_copula_cdf",
        name: "PRO.CAP.COPULA.CDF",
        help: "A copula's distribution function C(u) at each point, one point a row (Gaussian in any dimension, exact in two and within about 1e-5 in more; Archimedean in any).",
        args: &[
            Arg {
                name: "points",
                help: "Points in [0, 1]^d, one a row, one column a dimension",
            },
            COPULA_FAMILY,
            COPULA_PARAMETER,
            Arg {
                name: "nu",
                help: "t only: the degrees of freedom (the t has no closed-form cdf)",
            },
        ],
        run: copulas::cdf,
    },
    Function {
        symbol: "pro_cap_copula_sim",
        name: "PRO.CAP.COPULA.SIM",
        help: "Uniforms simulated from a copula, one row a simulation and one column a dimension; reproducible by seed. Turn them into losses with PRO.SEV.QUANTILE.",
        args: &[
            COPULA_FAMILY,
            COPULA_PARAMETER,
            Arg {
                name: "sims",
                help: "Simulations (rows), 1 to 1,000,000 (10,000 if omitted)",
            },
            Arg {
                name: "dim",
                help: "Dimensions (columns): 2 if omitted, or the correlation matrix's size",
            },
            Arg {
                name: "seed",
                help: "A whole number from 0 (0 if omitted); row i is stream i of the seed",
            },
            Arg {
                name: "nu",
                help: "t only: the degrees of freedom",
            },
        ],
        run: copulas::sim,
    },
    Function {
        symbol: "pro_cap_nested_cdf",
        name: "PRO.CAP.NESTED.CDF",
        help: "A nested Archimedean copula's C(u) at each point, one point a row: groups of dimensions joined more strongly within than between (Clayton or Gumbel).",
        args: &[
            Arg {
                name: "points",
                help: "Points in [0, 1]^d, one a row, one column a dimension in members' order",
            },
            NESTED_FAMILY,
            NESTED_NODES,
            NESTED_MEMBERS,
        ],
        run: copulas::nested_cdf,
    },
    Function {
        symbol: "pro_cap_nested_sim",
        name: "PRO.CAP.NESTED.SIM",
        help: "Uniforms simulated from a nested Archimedean copula, one row a simulation and one column a dimension in members' order; reproducible by seed.",
        args: &[
            NESTED_FAMILY,
            NESTED_NODES,
            NESTED_MEMBERS,
            Arg {
                name: "sims",
                help: "Simulations (rows), 1 to 1,000,000 (10,000 if omitted)",
            },
            SEED,
        ],
        run: copulas::nested_sim,
    },
    Function {
        symbol: "pro_cap_iman_conover",
        name: "PRO.CAP.IMAN.CONOVER",
        help: "Simulated columns reordered to a target rank correlation by Iman and Conover's method, each column keeping its own values.",
        args: &[
            Arg {
                name: "draws",
                help: "Simulations: one column a variable, one row a simulation",
            },
            Arg {
                name: "correlation",
                help: "The target correlation: a square matrix, one row and column a variable, or one number for every pair",
            },
            Arg {
                name: "seed",
                help: "A whole number from 0 (0 if omitted)",
            },
            Arg {
                name: "dof",
                help: "Student t scores with these degrees of freedom, for more joint extremes (normal scores if omitted)",
            },
            Arg {
                name: "shuffle",
                help: "TRUE shuffles the result's rows (FALSE if omitted: the first column comes back sorted)",
            },
        ],
        run: copulas::iman_conover,
    },
    Function {
        symbol: "pro_prc_swing",
        name: "PRO.PRC.SWING",
        help: "A swing-rated or retro premium at each loss: clip(basic + lcm x loss, minimum, maximum) (aggregate's contract_terms).",
        args: &[
            Arg {
                name: "loss",
                help: "Losses: a number or a range (a swing layer's ceded loss at its share)",
            },
            Arg {
                name: "basic",
                help: "Basic premium at 100%",
            },
            Arg {
                name: "lcm",
                help: "Loss conversion factor, such as 100/80 (times the tax multiplier for a retro plan)",
            },
            Arg {
                name: "minimum",
                help: "Minimum premium at 100% (basic if omitted)",
            },
            Arg {
                name: "maximum",
                help: "Maximum premium at 100% (no cap if omitted)",
            },
            Arg {
                name: "share",
                help: "Placed share of a swing-rated layer (1 if omitted)",
            },
        ],
        run: terms::swing,
    },
    Function {
        symbol: "pro_prc_sliding_scale",
        name: "PRO.PRC.SLIDING.SCALE",
        help: "A sliding-scale ceding commission at each ceded loss: the rate at loss / premium, linear between anchors, times the premium.",
        args: &[
            Arg {
                name: "loss",
                help: "Ceded losses: a number or a range",
            },
            Arg {
                name: "premium",
                help: "The premium at 100%, for the loss ratio",
            },
            Arg {
                name: "commissions",
                help: "Commission rates at the anchors: a row or column",
            },
            Arg {
                name: "loss_ratios",
                help: "The anchors' loss ratios, increasing: one per commission",
            },
        ],
        run: terms::sliding_scale,
    },
    Function {
        symbol: "pro_prc_profit_commission",
        name: "PRO.PRC.PROFIT.COMMISSION",
        help: "A profit commission at each ceded loss: share x max(premium x (1 - allowance) - loss, 0).",
        args: &[
            Arg {
                name: "loss",
                help: "Ceded losses: a number or a range",
            },
            Arg {
                name: "premium",
                help: "The premium at 100%, for the loss ratio",
            },
            Arg {
                name: "share",
                help: "Share of the profit returned to the cedant",
            },
            Arg {
                name: "allowance",
                help: "The reinsurer's expense and margin allowance, a share of premium",
            },
        ],
        run: terms::profit_commission,
    },
    Function {
        symbol: "pro_prc_profit_commission_term",
        name: "PRO.PRC.PROFIT.COMMISSION.TERM",
        help: "A profit commission in each year of a term, deficits carried forward and used oldest first; one row a term, one column a year.",
        args: &[
            TERM_LOSSES,
            Arg {
                name: "premium",
                help: "The premium a year at 100%",
            },
            Arg {
                name: "share",
                help: "Share of the profit returned to the cedant",
            },
            Arg {
                name: "allowance",
                help: "The reinsurer's expense and margin allowance, a share of premium",
            },
            CARRY_YEARS,
        ],
        run: terms::profit_commission_term,
    },
    Function {
        symbol: "pro_prc_sliding_scale_term",
        name: "PRO.PRC.SLIDING.SCALE.TERM",
        help: "A sliding-scale ceding commission in each year of a term, deficits and credits carried forward; one row a term, one column a year.",
        args: &[
            TERM_LOSSES,
            Arg {
                name: "premium",
                help: "The premium a year at 100%, for the loss ratio",
            },
            Arg {
                name: "commissions",
                help: "Commission rates at the anchors: a row or column",
            },
            Arg {
                name: "loss_ratios",
                help: "The anchors' loss ratios, increasing, one per commission",
            },
            Arg {
                name: "carry",
                help: "deficit (loss above the last anchor), credit (below the first) or both (if omitted)",
            },
            CARRY_YEARS,
        ],
        run: terms::sliding_scale_term,
    },
    Function {
        symbol: "pro_prc_layer_terms",
        name: "PRO.PRC.LAYER.TERMS",
        help: "A layer's contract terms in expectation over its annual loss: premium, reinstatement premium, ceding and profit commissions, margin.",
        args: &[
            Arg {
                name: "count_mean",
                help: "Expected number of claims a year",
            },
            Arg {
                name: "dispersion",
                help: "Var N / E N: 1 Poisson (default), above 1 negative binomial, below 1 binomial",
            },
            FAMILY,
            P1,
            P2,
            P3,
            Arg {
                name: "layer_limit",
                help: "The layer's per-occurrence limit",
            },
            Arg {
                name: "layer_attachment",
                help: "The layer's attachment",
            },
            Arg {
                name: "premium",
                help: "Deposit premium at 100%",
            },
            Arg {
                name: "reinstatements",
                help: "Paid reinstatements: a row of rates, each a share of the deposit (pro rata as to amount)",
            },
            Arg {
                name: "commissions",
                help: "A flat ceding commission rate, or a range of rates with loss_ratios for a sliding scale",
            },
            Arg {
                name: "loss_ratios",
                help: "A sliding scale's anchor loss ratios, one per commission",
            },
            Arg {
                name: "profit_share",
                help: "Profit commission: the share of profit returned",
            },
            Arg {
                name: "profit_allowance",
                help: "Profit commission: the reinsurer's allowance, a share of premium",
            },
            Arg {
                name: "share",
                help: "Placed share (1 if omitted)",
            },
            Arg {
                name: "policy_limit",
                help: "A per-claim limit on the gross loss (none if omitted)",
            },
            Arg {
                name: "step",
                help: "Grid step; give with points, or omit both to size the grid automatically",
            },
            Arg {
                name: "points",
                help: "Grid points; give with step",
            },
        ],
        run: aggregate::layer_terms,
    },
    Function {
        symbol: "pro_prc_glm",
        name: "PRO.PRC.GLM",
        help: "A GLM fitted to a table: each coefficient's estimate, SE, statistic, p-value and exp(estimate), then deviance, dispersion, AIC and the other statistics.",
        args: &[
            GLM_DATA,
            GLM_RESPONSE,
            GLM_TERMS,
            GLM_FAMILY,
            GLM_LINK,
            GLM_EXPOSURE,
            GLM_WEIGHTS,
            GLM_P,
        ],
        run: glm::summary,
    },
    Function {
        symbol: "pro_prc_glm_predict",
        name: "PRO.PRC.GLM.PREDICT",
        help: "The fitted mean of each row of newdata under a GLM fitted to data, as a column.",
        args: &[
            GLM_DATA,
            GLM_RESPONSE,
            GLM_TERMS,
            Arg {
                name: "newdata",
                help: "The rows to predict: a header row with the same column names (the exposure's too, when one is named), then one row each",
            },
            GLM_FAMILY,
            GLM_LINK,
            GLM_EXPOSURE,
            GLM_WEIGHTS,
            GLM_P,
        ],
        run: glm::predict,
    },
    Function {
        symbol: "pro_prc_glm_relativities",
        name: "PRO.PRC.GLM.RELATIVITIES",
        help: "A log-link GLM's relativities: exp(estimate) per factor level (the base at 1) and per unit of a numeric term, with a confidence interval.",
        args: &[
            GLM_DATA,
            GLM_RESPONSE,
            GLM_TERMS,
            GLM_FAMILY,
            GLM_LINK,
            GLM_EXPOSURE,
            GLM_WEIGHTS,
            GLM_P,
            Arg {
                name: "level",
                help: "The confidence interval's level, 0.95 if omitted",
            },
        ],
        run: glm::relativities,
    },
    Function {
        symbol: "pro_prc_counts",
        name: "PRO.PRC.COUNTS",
        help: "A zero-inflated or hurdle Poisson or negative binomial model fitted to a table of counts: each part's coefficients with SE, z and p-value, then theta, log-likelihood, AIC and BIC.",
        args: &[
            GLM_DATA,
            COUNTS_RESPONSE,
            GLM_TERMS,
            COUNTS_MODEL,
            COUNTS_COUNT,
            COUNTS_ZERO_TERMS,
            COUNTS_ZERO_LINK,
            GLM_EXPOSURE,
            GLM_WEIGHTS,
        ],
        run: regression::two_part,
    },
    Function {
        symbol: "pro_prc_counts_predict",
        name: "PRO.PRC.COUNTS.PREDICT",
        help: "Each row of newdata's expected count, probability of a zero, or probabilities of 0 to max_count under a zero-inflated or hurdle model fitted to data.",
        args: &[
            GLM_DATA,
            COUNTS_RESPONSE,
            GLM_TERMS,
            Arg {
                name: "newdata",
                help: "The rows to predict: a header row with the same column names (the exposure's too, when one is named), then one row each",
            },
            COUNTS_MODEL,
            COUNTS_COUNT,
            COUNTS_ZERO_TERMS,
            COUNTS_ZERO_LINK,
            GLM_EXPOSURE,
            GLM_WEIGHTS,
            Arg {
                name: "output",
                help: "\"mean\" (default), \"zero\" for P(0), or \"probabilities\" for P(0) to P(max_count) under a header of the counts",
            },
            Arg {
                name: "max_count",
                help: "The largest count whose probability \"probabilities\" gives, 10 if omitted",
            },
        ],
        run: regression::two_part_predict,
    },
    Function {
        symbol: "pro_prc_quantreg",
        name: "PRO.PRC.QUANTREG",
        help: "A linear quantile or expectile regression fitted to a table at one or more tau: each coefficient's estimate and SE per tau, then the objective and iterations.",
        args: &[
            GLM_DATA,
            GLM_RESPONSE,
            GLM_TERMS,
            QUANTREG_TAU,
            QUANTREG_METHOD,
            GLM_WEIGHTS,
            QUANTREG_BANDWIDTH,
        ],
        run: regression::linear,
    },
    Function {
        symbol: "pro_prc_quantreg_predict",
        name: "PRO.PRC.QUANTREG.PREDICT",
        help: "Each row of newdata's fitted quantile or expectile, a column per tau, under a linear quantile or expectile regression fitted to data.",
        args: &[
            GLM_DATA,
            GLM_RESPONSE,
            GLM_TERMS,
            QUANTREG_TAU,
            Arg {
                name: "newdata",
                help: "The rows to predict: a header row with the same column names, then one row each",
            },
            QUANTREG_METHOD,
            GLM_WEIGHTS,
            QUANTREG_BANDWIDTH,
            Arg {
                name: "rearrange",
                help: "TRUE to sort the taus and each row's values so the quantiles do not cross; FALSE if omitted",
            },
        ],
        run: regression::linear_predict,
    },
    Function {
        symbol: "pro_cap_cashflow",
        name: "PRO.CAP.CASHFLOW",
        help: "A collateralised deal's monthly cash flows on each simulated loss ratio: IRR, MOIC and totals per simulation, the monthly flows, or one simulation's accounts.",
        args: &[
            Arg {
                name: "u",
                help: "Simulated ultimate loss ratios, one per simulation",
            },
            Arg {
                name: "terms",
                help: "Rows of a label and its values: premium, commutation_month, and the optional rules (see the manual)",
            },
            Arg {
                name: "patterns",
                help: "Three columns: cumulative shares written, earned and paid at the end of each month from 0",
            },
            Arg {
                name: "requirement",
                help: "Rows of a base (unearned-premium, reserve, outstanding, written, earned, fixed) and its load; floor and limit rows",
            },
            Arg {
                name: "commission",
                help: "The commission rate: one, or one per simulation; 0 if omitted",
            },
            Arg {
                name: "output",
                help: "\"simulations\" (default), \"flows\" or \"trace\" (the first simulation's accounts)",
            },
            Arg {
                name: "rate",
                help: "A discount rate: adds each simulation's NPV",
            },
            Arg {
                name: "commutation_requirement",
                help: "The requirement at commutation, as requirement; the same if omitted",
            },
        ],
        run: cashflow::cashflow,
    },
    Function {
        symbol: "pro_cap_pnl",
        name: "PRO.CAP.PNL",
        help: "A book's P&L ledger over annual gross losses, with the annual covers it buys: every line's distribution and the scenarios that foot, the card, or the ratios.",
        args: &[
            Arg {
                name: "values",
                help: "The annual gross losses: a grid's points or simulated years",
            },
            Arg {
                name: "probs",
                help: "Each value's probability; equally likely if omitted",
            },
            Arg {
                name: "premium",
                help: "The book's gross premium",
            },
            Arg {
                name: "expenses",
                help: "Rows of label, rate on premium, rate on loss, fixed amount",
            },
            Arg {
                name: "covers",
                help: "Annual stop losses: a header row (name, limit, attachment, share, premium, commission, profit_share, profit_allowance), a cover a row",
            },
            Arg {
                name: "face",
                help: "\"walk\" (default), \"consolidated\", \"top-down\" or \"bottom-up\"",
            },
            Arg {
                name: "output",
                help: "\"sheet\" (default), \"card\" or \"ratios\"",
            },
            Arg {
                name: "levels",
                help: "The scenario levels, 0.01 to 0.99 (aggregate's nine) if omitted",
            },
            Arg {
                name: "expense_at_mean",
                help: "TRUE to book a loss-basis expense at the expected gross loss on the consolidated face",
            },
        ],
        run: pnl::pnl,
    },
    Function {
        symbol: "pro_cap_ylt_stats",
        name: "PRO.CAP.YLT.STATS",
        help: "A year loss table's annual loss: years, occurrences, mean (AAL), SD, CV, skewness, VaR and TVaR.",
        args: &[
            Arg {
                name: "years",
                help: "Each loss's year, from 1: a column",
            },
            Arg {
                name: "losses",
                help: "Each loss, a column beside years (a row per non-zero event loss)",
            },
            Arg {
                name: "n_years",
                help: "The table's number of years, if its last years have no loss; the largest year if omitted",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities for VaR and TVaR: a row or column; 0.99, 0.995, 0.999 if omitted",
            },
            Arg {
                name: "quantile",
                help: "\"inverted_cdf\" (default, R type 1, exact TVaR), \"linear\" (R type 7) or \"kth_largest\" (the k-th worst year, the mean of the k worst)",
            },
            Arg {
                name: "times",
                help: "Each loss's time, the fraction of its year elapsed, such as ((day - 1) * 24 + hour) / 8760; only for an hours clause",
            },
            Arg {
                name: "hours",
                help: "An hours clause: losses within this many hours of a window's first are one occurrence (needs times)",
            },
            Arg {
                name: "negative",
                help: "TRUE if the table stores losses as negative numbers",
            },
            Arg {
                name: "occurrence_ids",
                help: "Each loss's occurrence id, a column beside years: losses of one year with the same id are one occurrence (a storm across classes), a blank cell its own; whole numbers below 2^53; not with hours",
            },
        ],
        run: cat::ylt_stats,
    },
    Function {
        symbol: "pro_cap_ylt_oep",
        name: "PRO.CAP.YLT.OEP",
        help: "A year loss table's occurrence (OEP) and aggregate (AEP) exceedance curves: PMLs by return period, or exceedance at amounts.",
        args: &[
            Arg {
                name: "years",
                help: "Each loss's year, from 1: a column",
            },
            Arg {
                name: "losses",
                help: "Each loss, a column beside years (a row per non-zero event loss)",
            },
            Arg {
                name: "return_periods",
                help: "Return periods in years (a row or column; below 1 read as probabilities); 2 to 1000 if omitted (those past the table's years left out)",
            },
            Arg {
                name: "amounts",
                help: "Amounts to read the OEP and AEP at, instead of return periods",
            },
            Arg {
                name: "n_years",
                help: "The table's number of years, if its last years have no loss; the largest year if omitted",
            },
            Arg {
                name: "quantile",
                help: "\"inverted_cdf\" (default, R type 1, exact TVaR), \"linear\" (R type 7) or \"kth_largest\" (the k-th worst year, the mean of the k worst)",
            },
            Arg {
                name: "times",
                help: "Each loss's time, the fraction of its year elapsed, such as ((day - 1) * 24 + hour) / 8760; only for an hours clause",
            },
            Arg {
                name: "hours",
                help: "An hours clause: losses within this many hours of a window's first are one occurrence (needs times)",
            },
            Arg {
                name: "negative",
                help: "TRUE if the table stores losses as negative numbers",
            },
            Arg {
                name: "occurrence_ids",
                help: "Each loss's occurrence id, a column beside years: losses of one year with the same id are one occurrence (a storm across classes), a blank cell its own; whole numbers below 2^53; not with hours",
            },
        ],
        run: cat::ylt_oep,
    },
    Function {
        symbol: "pro_cap_elt_stats",
        name: "PRO.CAP.ELT.STATS",
        help: "An event loss table's events a year, expected annual loss, SD and CV (compound Poisson).",
        args: &[
            Arg {
                name: "rates",
                help: "Each event's annual rate: a column",
            },
            Arg {
                name: "means",
                help: "Each event's mean loss",
            },
            Arg {
                name: "sd_independent",
                help: "Each event's independent standard deviation; 0 if omitted",
            },
            Arg {
                name: "sd_correlated",
                help: "Each event's correlated standard deviation (added to the independent one); 0 if omitted",
            },
            Arg {
                name: "exposures",
                help: "Each event's exposure, the most it can lose",
            },
        ],
        run: cat::elt_stats,
    },
    Function {
        symbol: "pro_cap_elt_oep",
        name: "PRO.CAP.ELT.OEP",
        help: "An event loss table's occurrence exceedance (OEP) curve: occurrence PMLs by return period, or exceedance at amounts.",
        args: &[
            Arg {
                name: "rates",
                help: "Each event's annual rate: a column",
            },
            Arg {
                name: "means",
                help: "Each event's mean loss",
            },
            Arg {
                name: "sd_independent",
                help: "Each event's independent standard deviation; 0 if omitted",
            },
            Arg {
                name: "sd_correlated",
                help: "Each event's correlated standard deviation (added to the independent one); 0 if omitted",
            },
            Arg {
                name: "exposures",
                help: "Each event's exposure, the most it can lose",
            },
            Arg {
                name: "return_periods",
                help: "Return periods in years (a row or column; below 1 read as probabilities); 2 to 1000 if omitted",
            },
            Arg {
                name: "amounts",
                help: "Amounts to read the exceedance frequency and OEP at, instead of return periods",
            },
        ],
        run: cat::elt_oep,
    },
    Function {
        symbol: "pro_cap_elt_agg",
        name: "PRO.CAP.ELT.AGG",
        help: "An event loss table's annual total on an FFT grid (compound Poisson), ground up or to an occurrence layer: moments, VaR and TVaR.",
        args: &[
            Arg {
                name: "rates",
                help: "Each event's annual rate: a column",
            },
            Arg {
                name: "means",
                help: "Each event's mean loss",
            },
            Arg {
                name: "sd_independent",
                help: "Each event's independent standard deviation; 0 if omitted",
            },
            Arg {
                name: "sd_correlated",
                help: "Each event's correlated standard deviation (added to the independent one); 0 if omitted",
            },
            Arg {
                name: "exposures",
                help: "Each event's exposure, the most it can lose",
            },
            Arg {
                name: "limit",
                help: "The occurrence layer's limit (or \"unlimited\"); ground up if limit and attachment are omitted",
            },
            Arg {
                name: "attachment",
                help: "The occurrence layer's attachment; 0 if omitted",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities for VaR and TVaR; 0.99, 0.995, 0.999 if omitted",
            },
            Arg {
                name: "bucketing",
                help: "\"nearest\" (each loss's beta to the nearest node) or \"linear\" (means alone, split to keep them); nearest with SDs, linear without, if omitted",
            },
            Arg {
                name: "step",
                help: "The grid's step (with points); sized automatically if omitted",
            },
            Arg {
                name: "points",
                help: "The grid's number of points (with step)",
            },
        ],
        run: cat::elt_agg,
    },
    Function {
        symbol: "pro_cap_chf",
        name: "PRO.CAP.CHF",
        help: "A law's distribution on an FFT grid from its characteristic function (stable, NIG, variance gamma, tempered stable, Tweedie at any power...): moments, VaR, TVaR and the inversion's errors.",
        args: &[
            Arg {
                name: "law",
                help: "\"normal\", \"gamma\", \"inverse_gaussian\", \"tweedie\", \"stable\", \"stable_s0\", \"normal_inverse_gaussian\", \"variance_gamma\" or \"tempered_stable\"",
            },
            Arg {
                name: "params",
                help: "The law's parameters as a row or column: mu, sigma; shape, scale; mean, shape; power, mean, dispersion; alpha, beta, [scale], [loc]; alpha, beta, delta, [mu]; sigma, nu, [theta], [mu]; C, G, M, Y, [mu]",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities for VaR and TVaR; 0.99, 0.995, 0.999 if omitted",
            },
            Arg {
                name: "output",
                help: "\"summary\" (moments, VaR, TVaR and the inversion's report; the default) or \"masses\" (each grid point and its bucket mass)",
            },
            Arg {
                name: "log2",
                help: "The grid has 2^log2 buckets; 16 if omitted",
            },
            Arg {
                name: "step",
                help: "The bucket; sized from the law's tails if omitted",
            },
            Arg {
                name: "x_min",
                help: "The grid's left edge, with step; placed by the rule if omitted",
            },
            Arg {
                name: "tilt",
                help: "TRUE or omitted: tilt a power tail automatically; FALSE: never; a number: that many e-folds",
            },
        ],
        run: chf::chf,
    },
    Function {
        symbol: "pro_cap_stable",
        name: "PRO.CAP.STABLE",
        help: "An alpha-stable law: its parameters in S1, its S0 location, mean, right and left tail constants and P(X > location).",
        args: &[
            Arg {
                name: "alpha",
                help: "The index of stability, in (0, 2]",
            },
            Arg {
                name: "beta",
                help: "The skewness, in [-1, 1]",
            },
            Arg {
                name: "scale",
                help: "Positive; 1 if omitted",
            },
            Arg {
                name: "loc",
                help: "The location; 0 if omitted",
            },
            Arg {
                name: "parameterization",
                help: "\"S1\" (scipy's; the default) or \"S0\" (Nolan's), the one loc is read in",
            },
        ],
        run: chf::stable,
    },
    Function {
        symbol: "pro_cap_stable_pareto",
        name: "PRO.CAP.STABLE.PARETO",
        help: "The stable limit of a Poisson compound with a Pareto-tailed severity (the generalized central limit theorem), in PRO.CAP.STABLE's layout.",
        args: &[
            Arg {
                name: "frequency",
                help: "The expected claim count",
            },
            Arg {
                name: "alpha",
                help: "The severity's tail index, strictly between 1 and 2",
            },
            Arg {
                name: "theta",
                help: "The severity's tail scale: P(X > x) ~ (theta / x)^alpha",
            },
            Arg {
                name: "sev_mean",
                help: "The severity's mean",
            },
        ],
        run: chf::stable_pareto,
    },
    Function {
        symbol: "pro_cap_allocate",
        name: "PRO.CAP.ALLOCATE",
        help: "A distortion risk measure of the portfolio allocated to its units: Euler (natural), covariance, proportional, marginal or Shapley.",
        args: &[
            Arg {
                name: "draws",
                help: "Simulated draws: a column per unit, a row per simulation, an optional header row of names",
            },
            Arg {
                name: "family",
                help: "The distortion: \"tvar\", \"ph\", \"wang\", \"dual\", \"ccoc\" and the others PRO.CAP.DISTORTION names",
            },
            Arg {
                name: "parameter",
                help: "The distortion's parameter, such as 0.99 for TVaR",
            },
            Arg {
                name: "method",
                help: "\"euler\" (default, or \"natural\"), \"covariance\", \"covariance_margin\", \"proportional\", \"marginal\" or \"shapley\" (up to 12 units)",
            },
            Arg {
                name: "r0",
                help: "The intercept of \"clin\", \"cll\", \"lep\" or \"ly\"",
            },
        ],
        run: allocation::allocate,
    },
    Function {
        symbol: "pro_cap_allocate_total",
        name: "PRO.CAP.ALLOCATE.TOTAL",
        help: "An amount from outside (a premium or a capital) allocated to the units: the haircut or equal risk rule on stand-alone VaR, TVaR or EPD.",
        args: &[
            Arg {
                name: "draws",
                help: "Simulated draws: a column per unit, a row per simulation, an optional header row of names",
            },
            Arg {
                name: "total",
                help: "The amount to allocate",
            },
            Arg {
                name: "method",
                help: "\"haircut\" (default) or \"equal_risk\" (the one level at which the stand-alone measures add up to total)",
            },
            Arg {
                name: "measure",
                help: "\"tvar\" (default), \"var\" or \"epd\" (the assets with an EPD of level times the mean)",
            },
            Arg {
                name: "level",
                help: "The haircut's level: a probability for VaR and TVaR (0.99 if omitted), an EPD ratio for EPD; none for equal risk",
            },
        ],
        run: allocation::allocate_total,
    },
    Function {
        symbol: "pro_cap_tower_apply",
        name: "PRO.CAP.TOWER.APPLY",
        help: "Apply a reinsurance tower to simulated years (annual gross losses or a YLT): year-by-year spill table or summary.",
        args: &[
            Arg {
                name: "losses",
                help: "Annual gross losses (one per year), or event losses beside years for a year loss table",
            },
            Arg {
                name: "layers",
                help: "Layer table with header (name, kind, stage, limit, attachment, share, agg_deductible, agg_limit, premium, reinstatements, commission, profit_share, profit_allowance, brokerage), or Tower JSON",
            },
            Arg {
                name: "years",
                help: "Event years from 1 for a year loss table; omit for plain annual gross losses",
            },
            Arg {
                name: "n_years",
                help: "Total simulated years for a YLT when trailing years have no loss; largest year if omitted",
            },
            Arg {
                name: "times",
                help: "Event times as year fractions for a YLT (needed for hours clause or pro-rata-time reinstatements)",
            },
            Arg {
                name: "hours",
                help: "Hours clause window for a YLT (needs times)",
            },
            Arg {
                name: "output",
                help: "\"years\" (default: spilled year-by-year table for PRO.CAP.PANEL.*) or \"summary\" (moments, VaR, TVaR)",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities in (0, 1) for VaR and TVaR in \"summary\"; 0.99, 0.995, 0.999 if omitted",
            },
            Arg {
                name: "quantile",
                help: "\"inverted_cdf\" (default, R type 1), \"linear\" (R type 7) or \"kth_largest\"",
            },
            Arg {
                name: "occurrence_ids",
                help: "Each loss's occurrence id, a column beside years: losses of one year with the same id are one occurrence (a storm across classes), a blank cell its own; whole numbers below 2^53; not with hours",
            },
        ],
        run: tower_panel::tower_apply,
    },
    Function {
        symbol: "pro_cap_tower_sim",
        name: "PRO.CAP.TOWER.SIM",
        help: "Simulate years from a Panjer count and parametric severity with explicit seed and apply a reinsurance tower.",
        args: &[
            Arg {
                name: "count_mean",
                help: "Expected number of claims a year",
            },
            Arg {
                name: "dispersion",
                help: "Var N / E N: 1 Poisson (default), above 1 negative binomial, below 1 binomial",
            },
            FAMILY,
            P1,
            P2,
            P3,
            Arg {
                name: "layers",
                help: "Layer table with header (name, kind, stage, limit, attachment, share, agg_deductible, agg_limit, premium, reinstatements, commission, profit_share, profit_allowance, brokerage), or Tower JSON",
            },
            Arg {
                name: "sims",
                help: "Simulated years: 10,000 if omitted (up to 1,000,000 for \"summary\", 100,000 for \"years\")",
            },
            Arg {
                name: "seed",
                help: "Random seed, whole number from 0 (0 if omitted); same seed gives the same draws",
            },
            Arg {
                name: "output",
                help: "\"summary\" (default: moments, VaR, TVaR) or \"years\" (spilled year table for PRO.CAP.PANEL.*)",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities in (0, 1) for VaR and TVaR in \"summary\"; 0.99, 0.995, 0.999 if omitted",
            },
            Arg {
                name: "quantile",
                help: "\"inverted_cdf\" (default, R type 1), \"linear\" (R type 7) or \"kth_largest\"",
            },
        ],
        run: tower_panel::tower_sim,
    },
    Function {
        symbol: "pro_cap_tower_investor",
        name: "PRO.CAP.TOWER.INVESTOR",
        help: "The investor's premium after outwards deposits and paid reinstatements, retained loss and commission credits by year. Supply a terms block for rates and monthly cash flows.",
        args: &[
            Arg {
                name: "tower_result",
                help: "Full year-by-year table from PRO.CAP.TOWER.APPLY or PRO.CAP.TOWER.SIM",
            },
            Arg {
                name: "layers",
                help: "The same outwards layer table or Tower JSON used to produce tower_result",
            },
            Arg {
                name: "gross_premium",
                help: "Gross premium, or PRO.CAP.CASHFLOW terms with premium set to gross and deduct_commission TRUE to collect credits",
            },
            Arg {
                name: "patterns",
                help: "With terms, cumulative written, earned and paid shares by month",
            },
            Arg {
                name: "requirement",
                help: "With terms, the collateral requirement as in PRO.CAP.CASHFLOW",
            },
            Arg {
                name: "commutation_requirement",
                help: "With terms, the requirement at commutation, the same as requirement if omitted",
            },
        ],
        run: tower_panel::tower_investor,
    },
    Function {
        symbol: "pro_cap_panel_apply",
        name: "PRO.CAP.PANEL.APPLY",
        help: "Apply a counterparty reinsurer panel to a simulated-year tower table: credit loss, net recovery and net loss after default.",
        args: &[
            Arg {
                name: "tower_result",
                help: "Spilled year-by-year table from PRO.CAP.TOWER.APPLY or PRO.CAP.TOWER.SIM",
            },
            Arg {
                name: "reinsurers",
                help: "Reinsurer table (name, probability, recovery, collateral, correlation), or Panel / Tower-with-Panel JSON",
            },
            Arg {
                name: "lines",
                help: "Signed lines table (reinsurer, layer, line) summing to 1 per named layer; omit with JSON",
            },
            Arg {
                name: "seed",
                help: "Random seed for default draws, whole number from 0 (0 if omitted)",
            },
            Arg {
                name: "output",
                help: "\"summary\" (default: moments, VaR, TVaR) or \"years\" (spilled year-by-year table)",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities in (0, 1) for VaR and TVaR in \"summary\"; 0.99, 0.995, 0.999 if omitted",
            },
            Arg {
                name: "quantile",
                help: "\"inverted_cdf\" (default, R type 1), \"linear\" (R type 7) or \"kth_largest\"",
            },
            Arg {
                name: "driver",
                help: "Optional wrong-way risk driver, one finite value per simulated year; gross loss if omitted",
            },
            Arg {
                name: "factor",
                help: "Systematic default factor: \"gaussian\" (default), \"student_t\" or \"clayton\"",
            },
            Arg {
                name: "factor_param",
                help: "Degrees of freedom (>= 0.25) for \"student_t\", or theta (> 0) for \"clayton\"; omit for \"gaussian\"",
            },
        ],
        run: tower_panel::panel_apply,
    },
    Function {
        symbol: "pro_cap_panel_reinsurers",
        name: "PRO.CAP.PANEL.REINSURERS",
        help: "Per-reinsurer credit loss, exposure after collateral and default indicator on a simulated-year tower table.",
        args: &[
            Arg {
                name: "tower_result",
                help: "Spilled year-by-year table from PRO.CAP.TOWER.APPLY or PRO.CAP.TOWER.SIM",
            },
            Arg {
                name: "reinsurers",
                help: "Reinsurer table (name, probability, recovery, collateral, correlation), or Panel / Tower-with-Panel JSON",
            },
            Arg {
                name: "lines",
                help: "Signed lines table (reinsurer, layer, line) summing to 1 per named layer; omit with JSON",
            },
            Arg {
                name: "seed",
                help: "Random seed for default draws, whole number from 0 (0 if omitted); matches PRO.CAP.PANEL.APPLY",
            },
            Arg {
                name: "output",
                help: "\"summary\" (default: moments, VaR, TVaR) or \"years\" (spilled year-by-year table)",
            },
            Arg {
                name: "probabilities",
                help: "Probabilities in (0, 1) for VaR and TVaR in \"summary\"; 0.99, 0.995, 0.999 if omitted",
            },
            Arg {
                name: "quantile",
                help: "\"inverted_cdf\" (default, R type 1), \"linear\" (R type 7) or \"kth_largest\"",
            },
            Arg {
                name: "driver",
                help: "Optional wrong-way risk driver, one finite value per simulated year; gross loss if omitted",
            },
            Arg {
                name: "factor",
                help: "Systematic default factor: \"gaussian\" (default), \"student_t\" or \"clayton\"",
            },
            Arg {
                name: "factor_param",
                help: "Degrees of freedom (>= 0.25) for \"student_t\", or theta (> 0) for \"clayton\"; omit for \"gaussian\"",
            },
        ],
        run: tower_panel::panel_reinsurers,
    },
];

/// Runs the function exported as `symbol` on `args`, catching a panic so
/// that it never unwinds into Excel. An error comes back as a single text
/// cell starting with `#PROSPICIO!`, which shows the user why.
///
/// Arguments past those given are omitted ones, as Excel passes for an
/// optional argument left out.
pub fn call(symbol: &str, mut args: Vec<Grid>) -> Grid {
    let Some(f) = FUNCTIONS.iter().find(|f| f.symbol == symbol) else {
        return error_cell(&format!("no function {symbol}"));
    };
    if args.len() > f.args.len() {
        return error_cell(&format!(
            "{} takes {} arguments, got {}",
            f.name,
            f.args.len(),
            args.len()
        ));
    }
    args.resize_with(f.args.len(), Grid::missing);
    finish(std::panic::catch_unwind(|| (f.run)(&args)))
}

/// A function's outcome as the grid Excel receives: an error cell for an
/// error, a panic or a result with no rows or no columns, which Excel
/// cannot hold (#832).
fn finish(outcome: std::thread::Result<Result<Grid, String>>) -> Grid {
    match outcome {
        Ok(Ok(grid)) if grid.rows == 0 || grid.columns == 0 => {
            error_cell("the result is empty (no rows or no columns)")
        }
        Ok(Ok(grid)) => grid,
        Ok(Err(message)) => error_cell(&message),
        Err(_) => error_cell("internal error (a panic); please report it"),
    }
}

fn error_cell(message: &str) -> Grid {
    Grid::scalar(Value::Text(format!("#PROSPICIO! {message}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_or_ragged_result_is_an_error_cell() {
        // #832: Excel reads rows x columns cells from the result.
        let empty = finish(Ok(Ok(Grid::from_rows(vec![vec![], vec![]]))));
        assert_eq!(
            empty.as_scalar(),
            Some(&Value::Text(
                "#PROSPICIO! the result is empty (no rows or no columns)".into()
            ))
        );
        let ragged = std::panic::catch_unwind(|| {
            Grid::from_rows(vec![vec![Value::Empty], vec![Value::Empty, Value::Empty]])
        });
        assert!(ragged.is_err());
        let ok = finish(Ok(Ok(Grid::scalar(Value::Number(1.0)))));
        assert_eq!(ok.as_scalar(), Some(&Value::Number(1.0)));
    }
}
