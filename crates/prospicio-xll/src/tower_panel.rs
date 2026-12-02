//! Simulated-year reinsurance towers and counterparty default panels on a
//! sheet (`docs/design/xll.md`, decision 69; #1223), wrapping
//! `prospicio_aggregate::Tower`, `simulate_events`, `Panel`, `Reinsurer` and
//! `DefaultFactor` with no calculation logic in this crate (decision 65).
//!
//! A simulated-year tower result lives on the sheet as a spilled table with
//! one header row and one row per simulated year (`Year`, `Gross`,
//! `ceded:<layer>`, ..., `Net`, and any annual term components), or as a
//! component summary table (mean, SD, CV, min, max, VaR and TVaR from
//! `prospicio_prob::statistics`). The spilled year table feeds
//! `PRO.CAP.PANEL.APPLY` and `PRO.CAP.PANEL.REINSURERS` directly so no
//! object handle or hidden state is kept between calls (decision 4).

use std::collections::HashSet;

use prospicio_aggregate::{DefaultFactor, Layer, Panel, Reinsurer, Tower, simulate_events};
use prospicio_prob::statistics::{QuantileMethod, TvarMethod, sample_moments};
use prospicio_prob::{Empirical, KeyValue, PanjerClass, PredictiveDistribution, Provenance};

use crate::aggregate::percent;
use crate::cat::{methods, probabilities, years as ylt_years};
use crate::pricing::{Result, amount, scalar, severity};
use crate::reserving::{count as whole_count, number, seed, text_option};
use crate::sheet::{Grid, Value, position};

fn err(e: prospicio_core::Error) -> String {
    e.to_string()
}

/// The most simulated years `PRO.CAP.TOWER.SIM` runs (same cap as
/// `PRO.RES.ODP`, decision 14).
const MAX_SIMS: usize = 1_000_000;

/// Spill caps for `output = "years"` (under Excel's 1,048,576 rows and
/// `jobs::KEPT_CELLS`).
const MAX_SPILL_ROWS: usize = 100_000;
const MAX_SPILL_CELLS: usize = 2_000_000;

/// Output view for simulated-year tower and panel functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Output {
    Years,
    Summary,
}

fn output_option(grid: &Grid, default: Output) -> Result<Output> {
    match text_option(grid, "output")?.as_deref() {
        None => Ok(default),
        Some("years") => Ok(Output::Years),
        Some("summary") => Ok(Output::Summary),
        Some(other) => Err(crate::unknown_name(
            "output",
            other,
            &[("years", ()), ("summary", ())],
        )),
    }
}

/// Reads a 1-D range (row or column) of finite numbers without shifting
/// indices on interior blanks: trailing blank cells are dropped, interior
/// blanks are an error.
fn series(grid: &Grid, name: &str) -> Result<Vec<f64>> {
    if grid.rows != 1 && grid.columns != 1 {
        return Err(format!("{name} must be a row or a column"));
    }
    let coords: Vec<(usize, usize)> = (0..grid.rows)
        .flat_map(|r| (0..grid.columns).map(move |c| (r, c)))
        .collect();
    let end = coords
        .iter()
        .rposition(|&(r, c)| !grid.get(r, c).is_blank())
        .map_or(0, |i| i + 1);
    if end == 0 {
        return Err(format!("{name} is required"));
    }
    let mut out = Vec::with_capacity(end);
    for &(r, c) in &coords[..end] {
        match grid.get(r, c) {
            Value::Number(x) => out.push(*x),
            v if v.is_blank() => {
                return Err(format!(
                    "{name} {} is blank inside the series",
                    position(r, c)
                ));
            }
            other => {
                return Err(format!(
                    "{name} {} must be a number, got {other:?}",
                    position(r, c)
                ));
            }
        }
    }
    Ok(out)
}

/// A header cell normalized to lower snake_case.
fn normalize_header(s: &str) -> String {
    s.trim().to_ascii_lowercase().replace([' ', '-'], "_")
}

/// Reads a table's header row, validating every column name against `allowed`
/// and refusing duplicates.
fn read_headers(grid: &Grid, table_name: &str, allowed: &[&str]) -> Result<Vec<String>> {
    let list = allowed.join(", ");
    if grid.rows < 2 {
        return Err(format!(
            "{table_name} needs a header row ({list}) and at least one data row"
        ));
    }
    let names = (0..grid.columns)
        .map(|c| match grid.get(0, c) {
            Value::Text(s) => {
                let k = normalize_header(s);
                if allowed.contains(&k.as_str()) {
                    Ok(k)
                } else {
                    Err(format!(
                        "{table_name} {}: unknown column {s:?}; the columns are {list}",
                        position(0, c)
                    ))
                }
            }
            _ => Err(format!(
                "{table_name} {} must be a column name ({list})",
                position(0, c)
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(i) = (1..names.len()).find(|&i| names[..i].contains(&names[i])) {
        return Err(format!("{table_name} has two {} columns", names[i]));
    }
    Ok(names)
}

fn cell_number(v: &Value, what: &str, r: usize, c: usize) -> Result<Option<f64>> {
    match v {
        Value::Number(x) => Ok(Some(*x)),
        v if v.is_blank() => Ok(None),
        _ => Err(format!("{what} {} must be a number", position(r, c))),
    }
}

fn cell_text(v: &Value, what: &str, r: usize, c: usize) -> Result<Option<String>> {
    match v {
        Value::Text(s) if !s.trim().is_empty() => Ok(Some(s.trim().to_owned())),
        Value::Number(x) => Ok(Some(crate::glm::number_text(*x))),
        v if v.is_blank() => Ok(None),
        _ => Err(format!("{what} {} must be text", position(r, c))),
    }
}

fn parse_reinstatement_rates(v: &Value, r: usize, c: usize) -> Result<Option<Vec<f64>>> {
    match v {
        v if v.is_blank() => Ok(None),
        Value::Number(x) => Ok(Some(vec![*x])),
        Value::Text(s) => {
            let mut rates = Vec::new();
            for part in s.split([',', ';']) {
                let t = part.trim();
                if t.is_empty() {
                    continue;
                }
                let x = t.parse::<f64>().map_err(|_| {
                    format!(
                        "layers {}: reinstatements must be a number or comma-separated numbers, got {s:?}",
                        position(r, c)
                    )
                })?;
                rates.push(x);
            }
            if rates.is_empty() {
                return Err(format!(
                    "layers {}: reinstatements must list at least one rate",
                    position(r, c)
                ));
            }
            Ok(Some(rates))
        }
        _ => Err(format!(
            "layers {}: reinstatements must be a number or comma-separated rates",
            position(r, c)
        )),
    }
}

const LAYER_COLUMNS: &[&str] = &[
    "name",
    "kind",
    "stage",
    "limit",
    "attachment",
    "share",
    "agg_deductible",
    "agg_limit",
    "premium",
    "reinstatements",
    "commission",
    "profit_share",
    "profit_allowance",
    "brokerage",
];

/// Reads a `Tower` from either a single-cell JSON document (`Tower::from_json`)
/// or a header-row worksheet table of layers.
fn parse_tower(grid: &Grid) -> Result<Tower> {
    if grid.is_blank() {
        return Err(
            "layers is required: a table with a header row, or a Tower JSON document".into(),
        );
    }
    if let Some(Value::Text(s)) = grid.as_scalar()
        && s.trim_start().starts_with('{')
    {
        return Tower::from_json(s.trim()).map_err(err);
    }
    let headers = read_headers(grid, "layers", LAYER_COLUMNS)?;
    let col = |name: &str| headers.iter().position(|h| h == name);

    let mut staged: Vec<(usize, Layer)> = Vec::new();
    for r in 1..grid.rows {
        if (0..grid.columns).all(|c| grid.get(r, c).is_blank()) {
            continue;
        }
        let get_num = |name: &str| -> Result<Option<f64>> {
            col(name).map_or(Ok(None), |c| cell_number(grid.get(r, c), "layers", r, c))
        };
        let get_amt = |name: &str| -> Result<Option<f64>> {
            col(name).map_or(Ok(None), |c| amount(grid.get(r, c), "layers", r, c, true))
        };
        let name = match col("name") {
            Some(c) => cell_text(grid.get(r, c), "layers", r, c)?
                .unwrap_or_else(|| format!("layer {}", staged.len() + 1)),
            None => format!("layer {}", staged.len() + 1),
        };
        let kind = match col("kind") {
            Some(c) => match grid.get(r, c) {
                Value::Text(s) if !s.trim().is_empty() => normalize_header(s),
                v if v.is_blank() => "xol".into(),
                _ => {
                    return Err(format!(
                        "layers {}: kind must be \"xol\", \"stop_loss\" or \"quota_share\"",
                        position(r, c)
                    ));
                }
            },
            None => "xol".into(),
        };
        let stage = match get_num("stage")? {
            None => 1usize,
            Some(x) if x >= 1.0 && x.fract() == 0.0 && x <= 1000.0 => x as usize,
            Some(x) => {
                return Err(format!(
                    "layers row {}: stage must be a whole number from 1, got {x}",
                    r + 1
                ));
            }
        };

        let limit = get_amt("limit")?;
        let attachment = get_num("attachment")?;
        let share = get_num("share")?;
        let agg_ded = get_num("agg_deductible")?;
        let agg_lim = get_amt("agg_limit")?;

        let mut layer = match kind.as_str() {
            "xol" | "excess_of_loss" => {
                let l = limit.ok_or_else(|| format!("layers row {} needs a limit", r + 1))?;
                let a = attachment
                    .ok_or_else(|| format!("layers row {} needs an attachment", r + 1))?;
                let mut layer = Layer::xol(&name, l, a).map_err(err)?;
                if let Some(s) = share {
                    layer = layer.share(s).map_err(err)?;
                }
                if let Some(aad) = agg_ded {
                    layer = layer.aggregate_deductible(aad).map_err(err)?;
                }
                if let Some(aal) = agg_lim {
                    layer = layer.aggregate_limit(aal).map_err(err)?;
                }
                layer
            }
            "stop_loss" | "stoploss" | "aggregate" => {
                if agg_ded.is_some() || agg_lim.is_some() {
                    return Err(format!(
                        "layers row {}: stop_loss uses limit and attachment for its annual terms; leave agg_deductible and agg_limit blank",
                        r + 1
                    ));
                }
                let l = limit.ok_or_else(|| format!("layers row {} needs a limit", r + 1))?;
                let a = attachment
                    .ok_or_else(|| format!("layers row {} needs an attachment", r + 1))?;
                let mut layer = Layer::stop_loss(&name, l, a).map_err(err)?;
                if let Some(s) = share {
                    layer = layer.share(s).map_err(err)?;
                }
                layer
            }
            "quota_share" | "quotashare" | "qs" => {
                if limit.is_some() || attachment.is_some() {
                    return Err(format!(
                        "layers row {}: quota_share takes share (not limit or attachment)",
                        r + 1
                    ));
                }
                let s = share
                    .ok_or_else(|| format!("layers row {} needs a share for quota_share", r + 1))?;
                let mut layer = Layer::quota_share(&name, s).map_err(err)?;
                if let Some(aad) = agg_ded {
                    layer = layer.aggregate_deductible(aad).map_err(err)?;
                }
                if let Some(aal) = agg_lim {
                    layer = layer.aggregate_limit(aal).map_err(err)?;
                }
                layer
            }
            other => {
                return Err(format!(
                    "layers row {}: unknown kind {other:?}; use \"xol\", \"stop_loss\" or \"quota_share\"",
                    r + 1
                ));
            }
        };

        let premium = get_num("premium")?;
        let reinst = col("reinstatements").map_or(Ok(None), |c| {
            parse_reinstatement_rates(grid.get(r, c), r, c)
        })?;
        match (premium, reinst) {
            (Some(p), Some(rates)) => {
                if agg_lim.is_some() {
                    return Err(format!(
                        "layers row {}: paid reinstatements set the annual limit; leave agg_limit blank",
                        r + 1
                    ));
                }
                let placed = layer.share * p;
                layer = layer.paid_reinstatements(placed, rates).map_err(err)?;
            }
            (None, Some(_)) => {
                return Err(format!(
                    "layers row {}: give premium with reinstatements (for free reinstatements, set agg_limit)",
                    r + 1
                ));
            }
            (Some(p), None) => {
                layer = layer.deposit_premium(p).map_err(err)?;
            }
            (None, None) => {}
        }

        if let Some(c) = get_num("commission")? {
            layer = layer.ceding_commission(c).map_err(err)?;
        }
        match (get_num("profit_share")?, get_num("profit_allowance")?) {
            (None, None) => {}
            (Some(s), a) => layer = layer.profit_commission(s, a.unwrap_or(0.0)).map_err(err)?,
            (None, Some(_)) => {
                return Err(format!(
                    "layers row {} has profit_allowance without profit_share",
                    r + 1
                ));
            }
        }
        if let Some(b) = get_num("brokerage")? {
            layer = layer.brokerage(b).map_err(err)?;
        }

        staged.push((stage, layer));
    }
    if staged.is_empty() {
        return Err("layers has a header and no layers".into());
    }

    let max_stage = staged.iter().map(|(s, _)| *s).max().unwrap();
    let mut stages = vec![Vec::new(); max_stage];
    for (s, layer) in staged {
        stages[s - 1].push(layer);
    }
    if let Some(empty) = stages.iter().position(Vec::is_empty) {
        return Err(format!(
            "layers stages must run 1, 2, ... without gaps: stage {} has no layers",
            empty + 1
        ));
    }
    Tower::inuring(stages).map_err(err)
}

const REINSURER_COLUMNS: &[&str] = &[
    "name",
    "probability",
    "recovery",
    "collateral",
    "correlation",
];

const LINE_COLUMNS: &[&str] = &["reinsurer", "layer", "line"];

/// Reads a `Panel` from either a single-cell JSON document (`Panel::from_json`
/// or `Tower::from_json_with_panel`) or worksheet `reinsurers` and `lines`
/// tables, then applies optional `driver` and `factor` overrides.
fn parse_panel(
    reinsurers: &Grid,
    lines: &Grid,
    driver: &Grid,
    factor: &Grid,
    factor_param: &Grid,
) -> Result<Panel> {
    if reinsurers.is_blank() {
        return Err(
            "reinsurers is required: a table with a header row, or a Panel / Tower JSON document"
                .into(),
        );
    }
    let mut panel = if let Some(Value::Text(s)) = reinsurers.as_scalar()
        && s.trim_start().starts_with('{')
    {
        if !lines.is_blank() {
            return Err("reinsurers is a JSON document, so leave lines blank".into());
        }
        let text = s.trim();
        match Panel::from_json(text) {
            Ok(p) => p,
            Err(panel_err) => match Tower::from_json_with_panel(text) {
                Ok((_, Some(p))) => p,
                Ok((_, None)) => {
                    return Err("the tower JSON document has no \"panel\"".into());
                }
                Err(tower_err) => {
                    if text.contains("risk_rs.tower") {
                        return Err(err(tower_err));
                    }
                    return Err(err(panel_err));
                }
            },
        }
    } else {
        let headers = read_headers(reinsurers, "reinsurers", REINSURER_COLUMNS)?;
        for req in ["name", "probability", "recovery"] {
            if !headers.iter().any(|h| h == req) {
                return Err(format!("reinsurers needs a {req} column"));
            }
        }
        let col = |name: &str| headers.iter().position(|h| h == name);
        let mut list = Vec::new();
        for r in 1..reinsurers.rows {
            if (0..reinsurers.columns).all(|c| reinsurers.get(r, c).is_blank()) {
                continue;
            }
            let c_name = col("name").unwrap();
            let name = cell_text(reinsurers.get(r, c_name), "reinsurers", r, c_name)?
                .ok_or_else(|| format!("reinsurers row {} needs a name", r + 1))?;
            let c_pd = col("probability").unwrap();
            let pd = cell_number(reinsurers.get(r, c_pd), "reinsurers", r, c_pd)?
                .ok_or_else(|| format!("reinsurers row {} needs a probability", r + 1))?;
            let c_rec = col("recovery").unwrap();
            let rec = cell_number(reinsurers.get(r, c_rec), "reinsurers", r, c_rec)?
                .ok_or_else(|| format!("reinsurers row {} needs a recovery", r + 1))?;
            let mut re = Reinsurer::new(&name, pd, rec).map_err(err)?;
            if let Some(c) = col("collateral")
                && let Some(val) = cell_number(reinsurers.get(r, c), "reinsurers", r, c)?
            {
                re = re.collateral(val).map_err(err)?;
            }
            if let Some(c) = col("correlation")
                && let Some(val) = cell_number(reinsurers.get(r, c), "reinsurers", r, c)?
            {
                re = re.correlation(val).map_err(err)?;
            }
            list.push(re);
        }
        if list.is_empty() {
            return Err("reinsurers has a header and no reinsurers".into());
        }
        let mut panel = Panel::new(list).map_err(err)?;

        if lines.is_blank() {
            return Err(
                "lines is required when reinsurers is a table (header: reinsurer, layer, line)"
                    .into(),
            );
        }
        let lheaders = read_headers(lines, "lines", LINE_COLUMNS)?;
        for req in LINE_COLUMNS {
            if !lheaders.iter().any(|h| h == req) {
                return Err(format!("lines needs a {req} column"));
            }
        }
        let lcol = |name: &str| lheaders.iter().position(|h| h == name).unwrap();
        let (cr, cl, cs) = (lcol("reinsurer"), lcol("layer"), lcol("line"));
        let mut any_line = false;
        for r in 1..lines.rows {
            if (0..lines.columns).all(|c| lines.get(r, c).is_blank()) {
                continue;
            }
            let re = cell_text(lines.get(r, cr), "lines", r, cr)?
                .ok_or_else(|| format!("lines row {} needs a reinsurer", r + 1))?;
            let layer = cell_text(lines.get(r, cl), "lines", r, cl)?
                .ok_or_else(|| format!("lines row {} needs a layer", r + 1))?;
            let share = cell_number(lines.get(r, cs), "lines", r, cs)?
                .ok_or_else(|| format!("lines row {} needs a line", r + 1))?;
            panel = panel.line(&re, &layer, share).map_err(err)?;
            any_line = true;
        }
        if !any_line {
            return Err("lines has a header and no lines".into());
        }
        panel
    };

    if !driver.is_blank() {
        let vals = series(driver, "driver")?;
        panel = panel.driver(vals).map_err(err)?;
    }

    match text_option(factor, "factor")?.as_deref() {
        None => {
            if !factor_param.is_blank() {
                return Err("factor_param requires factor (\"student_t\" or \"clayton\")".into());
            }
        }
        Some("gaussian") => {
            if !factor_param.is_blank() {
                return Err("the Gaussian factor takes no factor_param".into());
            }
            panel = panel.factor(DefaultFactor::Gaussian).map_err(err)?;
        }
        Some("student_t") => {
            if factor_param.is_blank() {
                return Err("factor \"student_t\" needs factor_param (degrees of freedom)".into());
            }
            let df = number(factor_param, "factor_param")?;
            panel = panel
                .factor(DefaultFactor::student_t(df).map_err(err)?)
                .map_err(err)?;
        }
        Some("clayton") => {
            if factor_param.is_blank() {
                return Err("factor \"clayton\" needs factor_param (theta)".into());
            }
            let theta = number(factor_param, "factor_param")?;
            panel = panel
                .factor(DefaultFactor::clayton(theta).map_err(err)?)
                .map_err(err)?;
        }
        Some(other) => {
            return Err(crate::unknown_name(
                "factor",
                other,
                &[("gaussian", ()), ("student_t", ()), ("clayton", ())],
            ));
        }
    }

    Ok(panel)
}

/// Formats one component's `(kind, name)` key as a single unambiguous column
/// header for `output = "years"`.
fn component_header(key: &[KeyValue]) -> String {
    let k = match &key[0] {
        KeyValue::Text(s) => s.as_str(),
        other => return format!("{other}:{}", key[1]),
    };
    let l = match &key[1] {
        KeyValue::Text(s) => s.as_str(),
        other => return format!("{k}:{other}"),
    };
    match (k, l) {
        ("gross", "ground_up") => "Gross".into(),
        ("net", "retained") => "Net".into(),
        ("net_after_default", "retained") => "Net after default".into(),
        _ => format!("{k}:{l}"),
    }
}

/// Parses a spilled simulated-year tower column header back into its
/// `["kind", "layer"]` key.
fn parse_component_header(raw: &str, col: usize) -> Result<Vec<KeyValue>> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("gross") {
        return Ok(vec![KeyValue::from("gross"), KeyValue::from("ground_up")]);
    }
    if s.eq_ignore_ascii_case("net") {
        return Ok(vec![KeyValue::from("net"), KeyValue::from("retained")]);
    }
    if s.eq_ignore_ascii_case("net after default") || s.eq_ignore_ascii_case("net_after_default") {
        return Ok(vec![
            KeyValue::from("net_after_default"),
            KeyValue::from("retained"),
        ]);
    }
    if let Some((kind, layer)) = s.split_once(':') {
        let kind = kind.trim();
        let layer = layer.trim();
        if !kind.is_empty() && !layer.is_empty() {
            return Ok(vec![KeyValue::from(kind), KeyValue::from(layer)]);
        }
    }
    Err(format!(
        "tower_result {}: header {raw:?} must be \"Gross\", \"Net\", \"Net after default\", or \"kind:layer\" (such as \"ceded:L1\")",
        position(0, col)
    ))
}

/// Reads a spilled simulated-year tower table back into a
/// `PredictiveDistribution` with dims `["kind", "layer"]`, checking header
/// labels, optional leading `Year` index (`1..=n`), and numeric data cells.
fn parse_tower_result(grid: &Grid) -> Result<PredictiveDistribution> {
    if grid.is_blank() {
        return Err("tower_result is required: a simulated-year table from PRO.CAP.TOWER.APPLY or PRO.CAP.TOWER.SIM".into());
    }
    if grid.rows < 2 || grid.columns < 2 {
        return Err(
            "tower_result needs a header row and at least one simulated year (at least 2 rows and 2 columns)".into(),
        );
    }

    let has_year_col = matches!(
        grid.get(0, 0),
        Value::Text(s) if s.trim().eq_ignore_ascii_case("year")
    );
    let first_data_col = usize::from(has_year_col);
    if grid.columns <= first_data_col {
        return Err("tower_result has a Year column and no component columns".into());
    }

    let mut components = Vec::with_capacity(grid.columns - first_data_col);
    let mut seen = HashSet::with_capacity(grid.columns - first_data_col);
    for c in first_data_col..grid.columns {
        let raw = match grid.get(0, c) {
            Value::Text(s) if !s.trim().is_empty() => s.as_str(),
            _ => {
                return Err(format!(
                    "tower_result {} must be a component header (such as \"Gross\", \"ceded:L1\", \"Net\")",
                    position(0, c)
                ));
            }
        };
        let key = parse_component_header(raw, c)?;
        let sig = (key[0].to_string(), key[1].to_string());
        if !seen.insert(sig) {
            return Err(format!(
                "tower_result {}: duplicate component header {raw:?}",
                position(0, c)
            ));
        }
        components.push(key);
    }

    // Trim trailing completely blank rows; refuse interior blank rows so year
    // indices never silently shift.
    let last_non_blank = (1..grid.rows)
        .rfind(|&r| (0..grid.columns).any(|c| !grid.get(r, c).is_blank()))
        .ok_or("tower_result has a header row and no simulated years")?;

    let n_years = last_non_blank;
    let n_comp = components.len();
    let mut draws = Vec::with_capacity(n_years * n_comp);
    for r in 1..=last_non_blank {
        if has_year_col {
            match grid.get(r, 0) {
                Value::Number(y) if *y == r as f64 => {}
                other => {
                    return Err(format!(
                        "tower_result {}: expected Year {r}, got {other:?}",
                        position(r, 0)
                    ));
                }
            }
        }
        for c in first_data_col..grid.columns {
            match grid.get(r, c) {
                Value::Number(x) if x.is_finite() => draws.push(*x),
                other => {
                    return Err(format!(
                        "tower_result {} must be a finite number, got {other:?}",
                        position(r, c)
                    ));
                }
            }
        }
    }

    PredictiveDistribution::from_draws(
        vec!["kind".into(), "layer".into()],
        components,
        draws,
        Provenance::new("worksheet_tower"),
    )
    .map_err(err)
}

fn key_value_cell(k: &KeyValue) -> Value {
    match k {
        KeyValue::Text(s) => Value::Text(s.clone()),
        KeyValue::Int(i) => Value::Number(*i as f64),
        KeyValue::Period(p) => Value::Text(p.to_string()),
    }
}

/// Formats a `PredictiveDistribution` with dims `["kind", dim1]` as either
/// a year-by-year spill table (`Output::Years`) or a component summary table
/// (`Output::Summary`, using `prospicio_prob::statistics`).
fn format_predictive(
    pd: &PredictiveDistribution,
    output: Output,
    dim1_header: &str,
    probs: &[f64],
    q: QuantileMethod,
    t: TvarMethod,
) -> Result<Grid> {
    match output {
        Output::Years => {
            let n_sims = pd.n_sims();
            let n_comp = pd.n_components();
            if n_sims > MAX_SPILL_ROWS {
                return Err(format!(
                    "output \"years\" has {n_sims} rows (at most {MAX_SPILL_ROWS}); use \"summary\" instead"
                ));
            }
            let total_cells = (n_sims + 1).saturating_mul(n_comp + 1);
            if total_cells > MAX_SPILL_CELLS {
                return Err(format!(
                    "output \"years\" has {total_cells} cells (at most {MAX_SPILL_CELLS}); use \"summary\" instead"
                ));
            }
            let mut header = Vec::with_capacity(n_comp + 1);
            header.push(Value::from("Year"));
            header.extend(
                pd.components()
                    .iter()
                    .map(|k| Value::Text(component_header(k))),
            );
            let mut rows = Vec::with_capacity(n_sims + 1);
            rows.push(header);
            for i in 0..n_sims {
                let mut row = Vec::with_capacity(n_comp + 1);
                row.push(Value::Number((i + 1) as f64));
                row.extend(
                    pd.row(i)
                        .expect("a row per simulated year")
                        .iter()
                        .map(|&x| Value::number(x)),
                );
                rows.push(row);
            }
            Ok(Grid::from_rows(rows))
        }
        Output::Summary => {
            let mut header: Vec<Value> = vec![
                Value::from("Kind"),
                Value::from(dim1_header),
                Value::from("Mean"),
                Value::from("SD"),
                Value::from("CV"),
                Value::from("Min"),
                Value::from("Max"),
            ];
            for &p in probs {
                header.push(Value::Text(format!("VaR {}", percent(p))));
            }
            for &p in probs {
                header.push(Value::Text(format!("TVaR {}", percent(p))));
            }
            let mut rows = Vec::with_capacity(pd.n_components() + 1);
            rows.push(header);
            for key in pd.components() {
                let marginal = pd
                    .marginal(key)
                    .ok_or_else(|| format!("missing component {key:?}"))?;
                let draws = Empirical::draws(&marginal);
                let moments = sample_moments(draws).map_err(err)?;
                let mut sorted = draws.to_vec();
                sorted.sort_by(f64::total_cmp);
                let mut row = Vec::with_capacity(7 + 2 * probs.len());
                row.push(key_value_cell(&key[0]));
                row.push(key_value_cell(&key[1]));
                row.push(Value::number(moments.mean));
                row.push(Value::number(moments.sd));
                row.push(Value::number(moments.cv));
                row.push(Value::number(sorted[0]));
                row.push(Value::number(sorted[sorted.len() - 1]));
                for &p in probs {
                    row.push(Value::number(q.quantile(&sorted, p).map_err(err)?));
                }
                for &p in probs {
                    row.push(Value::number(t.tvar(&sorted, p).map_err(err)?));
                }
                rows.push(row);
            }
            Ok(Grid::from_rows(rows))
        }
    }
}

/// Applies a reinsurance tower to simulated years on the sheet:
/// `PRO.CAP.TOWER.APPLY(losses, layers, [years], [n_years], [times], [hours],
/// [output], [probabilities], [quantile])`.
///
/// With `years` omitted, `losses` is one annual gross loss per simulated year
/// (`Tower::apply_annual`). With `years` given, `(years, losses)` is a year
/// loss table of occurrences (`YearLossTable` + `Tower::apply`), with
/// optional `n_years`, `times` and `hours`. `output` defaults to `"years"`
/// (the spilled year-by-year table that feeds `PRO.CAP.PANEL.APPLY`);
/// `"summary"` returns each component's mean, SD, CV, min, max, VaR and TVaR.
pub fn tower_apply(args: &[Grid]) -> Result<Grid> {
    let tower = parse_tower(&args[1])?;
    let out = output_option(&args[6], Output::Years)?;
    let probs = probabilities(&args[7])?;
    let (q, t) = methods(&args[8])?;

    let pd = if args[2].is_blank() {
        if !args[3].is_blank() || !args[4].is_blank() || !args[5].is_blank() {
            return Err(
                "n_years, times and hours apply to a year loss table: give years with losses"
                    .into(),
            );
        }
        let annual = series(&args[0], "losses")?;
        tower.apply_annual(&annual).map_err(err)?
    } else {
        let (events, _) = ylt_years(
            &args[2],
            &args[0],
            &args[3],
            &args[4],
            &args[5],
            &Grid::missing(),
        )?;
        tower.apply(&events).map_err(err)?
    };
    format_predictive(&pd, out, "Layer", &probs, q, t)
}

/// Simulates years from a Panjer count and a parametric severity with an
/// explicit `seed` and applies a reinsurance tower (`simulate_events` +
/// `Tower::apply`): `PRO.CAP.TOWER.SIM(count_mean, [dispersion], family, p1,
/// p2, [p3], layers, [sims], [seed], [output], [probabilities], [quantile])`.
///
/// Runs asynchronously (decision 48). `sims` defaults to 10,000 (at most
/// 1,000,000 for `"summary"` and 100,000 for `"years"`), `seed` to 0, and
/// `output` to `"summary"`. Pass `output = "years"` to spill the simulated
/// year table for `PRO.CAP.PANEL.APPLY`.
pub fn tower_sim(args: &[Grid]) -> Result<Grid> {
    let d = if args[1].is_blank() {
        1.0
    } else {
        scalar(&args[1], "dispersion")?
    };
    let n = PanjerClass::from_mean_dispersion(scalar(&args[0], "count_mean")?, d).map_err(err)?;
    let sev = severity(&args[2], &args[3], &args[4], &args[5])?;
    let tower = parse_tower(&args[6])?;
    let sims = whole_count(&args[7], "sims", 10_000, MAX_SIMS)?;
    let seed = seed(&args[8])?;
    let out = output_option(&args[9], Output::Summary)?;
    let probs = probabilities(&args[10])?;
    let (q, t) = methods(&args[11])?;

    if out == Output::Years && sims > MAX_SPILL_ROWS {
        return Err(format!(
            "output \"years\" allows at most {MAX_SPILL_ROWS} sims, got {sims}; use \"summary\" instead"
        ));
    }

    let events = match n {
        PanjerClass::Binomial(b) => simulate_events(&b, &sev, sims, seed),
        PanjerClass::Poisson(p) => simulate_events(&p, &sev, sims, seed),
        PanjerClass::NegativeBinomial(nb) => simulate_events(&nb, &sev, sims, seed),
    }
    .map_err(err)?;
    let pd = tower.apply(&events).map_err(err)?;
    format_predictive(&pd, out, "Layer", &probs, q, t)
}

/// Applies a counterparty reinsurer `Panel` to a simulated-year tower result
/// (`Panel::apply`): `PRO.CAP.PANEL.APPLY(tower_result, reinsurers, [lines],
/// [seed], [output], [probabilities], [quantile], [driver], [factor],
/// [factor_param])`.
///
/// `tower_result` is the year-by-year table spilled by `PRO.CAP.TOWER.APPLY`
/// or `PRO.CAP.TOWER.SIM`. `output` defaults to `"summary"` (Gross, Ceded,
/// Net, Credit loss, Recovered and Net after default); `"years"` spills every
/// simulated year bit for bit with `Panel::apply`.
pub fn panel_apply(args: &[Grid]) -> Result<Grid> {
    let tower_pd = parse_tower_result(&args[0])?;
    let panel = parse_panel(&args[1], &args[2], &args[7], &args[8], &args[9])?;
    let seed = seed(&args[3])?;
    let out = output_option(&args[4], Output::Summary)?;
    let probs = probabilities(&args[5])?;
    let (q, t) = methods(&args[6])?;

    let after = panel.apply(&tower_pd, seed).map_err(err)?;
    format_predictive(&after, out, "Layer", &probs, q, t)
}

/// Per-reinsurer credit loss, exposure after collateral and default indicator
/// on a simulated-year tower result (`Panel::by_reinsurer`):
/// `PRO.CAP.PANEL.REINSURERS(tower_result, reinsurers, [lines], [seed],
/// [output], [probabilities], [quantile], [driver], [factor], [factor_param])`.
///
/// Uses the exact same random draws as `PRO.CAP.PANEL.APPLY` for the same
/// `seed`, so layer credit losses and reinsurer credit losses reconcile in
/// every simulated year.
pub fn panel_reinsurers(args: &[Grid]) -> Result<Grid> {
    let tower_pd = parse_tower_result(&args[0])?;
    let panel = parse_panel(&args[1], &args[2], &args[7], &args[8], &args[9])?;
    let seed = seed(&args[3])?;
    let out = output_option(&args[4], Output::Summary)?;
    let probs = probabilities(&args[5])?;
    let (q, t) = methods(&args[6])?;

    let by_re = panel.by_reinsurer(&tower_pd, seed).map_err(err)?;
    format_predictive(&by_re, out, "Reinsurer", &probs, q, t)
}
