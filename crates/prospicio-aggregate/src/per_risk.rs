//! A per-risk excess of loss with an event limit, inuring to a cat cover
//! (#585).
//!
//! A catastrophe programme often sits above a per-risk excess of loss: the
//! per-risk layer applies to each risk's loss within an event, an event
//! limit caps the sum of its recoveries from one event, and the cat layer
//! sees each event net of those recoveries. An [`EventSet`] holds one loss
//! per event, so the risks of an event are given here as years of events
//! of risk losses, and [`per_risk_inuring`] returns the per-risk layer's
//! cession and the event set net of it, one loss per event, for any tower
//! of cat layers ([`Tower::apply`](crate::Tower::apply)) to take as its
//! gross. [`per_risk_inuring_events`] takes the risks as an event set
//! instead, each loss one risk's and the occurrence ids grouping them into
//! events (#1383), and keeps each risk's labels, so the cat tower on its
//! net reads each event whole and still splits its result by class.

use prospicio_core::{Error, Result};

use crate::monte_carlo::EventSet;
use crate::reinsurance::{Basis, Layer};

/// What [`per_risk_inuring_events`] returns: the per-risk layer's cession
/// and the risks net of it.
#[derive(Debug, Clone, PartialEq)]
pub struct PerRiskEvents {
    /// Each year's ceded loss to the per-risk layer, at its share.
    pub ceded: Vec<f64>,
    /// Each risk's ceded loss, at the layer's share, with its time, labels
    /// and occurrence id; risks that cede nothing are left out, as in
    /// [`Tower::ceded_events`](crate::Tower::ceded_events).
    pub ceded_events: EventSet,
    /// Each risk's loss net of its cession, every risk kept with its sum
    /// insured, time, labels and occurrence id: the cat stage's gross.
    pub net: EventSet,
}

fn check_per_risk(layer: &Layer, event_limit: Option<f64>) -> Result<()> {
    if layer.basis != Basis::Loss {
        return Err(Error::Data(format!(
            "per-risk layer {:?} must be on the loss basis",
            layer.name
        )));
    }
    if layer.needs_times() || layer.needs_event_order() || layer.scope.is_some() {
        return Err(Error::Data(format!(
            "per-risk layer {:?} reads whole events (reinstatements pro rata as to time, an \
             nth-event or top-and-drop cover, or a scope); give a plain per-risk layer",
            layer.name
        )));
    }
    if let Some(l) = event_limit
        && (l.is_nan() || l < 0.0)
    {
        return Err(Error::InvalidParameter {
            name: "event_limit",
            value: l,
            reason: "must be at least 0",
        });
    }
    Ok(())
}

// Subtracting rounded cumulative recoveries can pay more than the loss
// (or nothing after a much larger event). Without annual terms use the
// event directly. With annual terms the increment cannot exceed its input.
fn event_cession(layer: &Layer, annual: &mut f64, amount: f64) -> f64 {
    let before = *annual;
    *annual += amount;
    let paid = if layer.has_annual_terms() {
        (layer.after_terms(*annual) - layer.after_terms(before)).clamp(0.0, amount)
    } else {
        amount
    };
    layer.share * paid
}

/// [`per_risk_inuring`] on an event set whose losses are risks' losses
/// and whose occurrence ids ([`EventSet::with_occurrence_ids`]) group the
/// risks hit by one event (#1383); a risk without an id is an event of its
/// own.
///
/// Each risk's recovery is the layer's occurrence terms on its loss; an
/// event's recoveries are summed and capped at `event_limit`; the layer's
/// annual terms then use up the events' capped recoveries in order of
/// their first risk, at the layer's share. Each event's cession is split
/// back to its risks pro rata to their recoveries, so a risk below the
/// retention cedes nothing. The net keeps each risk's labels, so a cat
/// tower on it ([`Tower::apply`](crate::Tower::apply)) reads each event
/// net across classes and splits its result by class.
///
/// Refuses the layers [`per_risk_inuring`] refuses, a negative event limit
/// and a set with an aggregate part.
///
/// ```
/// use prospicio_aggregate::per_risk::per_risk_inuring_events;
/// use prospicio_aggregate::{EventSet, Layer};
///
/// // One event hits risks of 12, 8 and 15: recoveries 5, 3 and 5, capped
/// // at 10 and split 5:3:5.
/// let events = EventSet::from_years(vec![vec![12.0, 8.0, 15.0]], 0)
///     .unwrap()
///     .with_occurrence_ids(vec![Some(1), Some(1), Some(1)])
///     .unwrap();
/// let per_risk = Layer::xol("PR", 5.0, 5.0).unwrap();
/// let r = per_risk_inuring_events(&per_risk, Some(10.0), &events).unwrap();
/// assert_eq!(r.ceded, [10.0]);
/// assert_eq!(r.net.occurrence_losses(0).as_ref(), [25.0]);
/// ```
pub fn per_risk_inuring_events(
    layer: &Layer,
    event_limit: Option<f64>,
    events: &EventSet,
) -> Result<PerRiskEvents> {
    check_per_risk(layer, event_limit)?;
    if events.has_aggregate_part() {
        return Err(Error::Data(
            "a per-risk layer reads risks' losses: give the events without an aggregate part"
                .into(),
        ));
    }
    let cap = event_limit.unwrap_or(f64::INFINITY);
    let n = events.n_sims();
    let mut ceded = Vec::with_capacity(n);
    let mut by_risk = Vec::with_capacity(events.losses().len());
    let mut net = Vec::with_capacity(events.losses().len());
    let (mut r, mut event, mut of) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let losses = events.events(i);
        r.clear();
        r.extend(losses.iter().map(|&x| layer.recovery(x)));
        of.clear();
        let m = match events.occurrence_view(i) {
            Some(v) => {
                of.extend(v.of.iter().map(|&o| o as usize));
                v.n
            }
            None => {
                of.extend(0..losses.len());
                losses.len()
            }
        };
        event.clear();
        event.resize(m, 0.0);
        for (&re, &o) in r.iter().zip(&of) {
            event[o] += re;
        }
        // Each event's cession, its recoveries capped, in order.
        let mut recovery = 0.0;
        let cession: Vec<f64> = event
            .iter()
            .map(|&e| event_cession(layer, &mut recovery, e.min(cap)))
            .collect();
        ceded.push(layer.share * layer.after_terms(recovery));
        for ((&x, &re), &o) in losses.iter().zip(&r).zip(&of) {
            let c = if event[o] > 0.0 {
                (re * (cession[o] / event[o])).min(re * layer.share).min(x)
            } else {
                0.0
            };
            by_risk.push(c);
            net.push(x - c);
        }
    }
    Ok(PerRiskEvents {
        ceded,
        ceded_events: events.with_amounts(&by_risk, events.offsets(), false),
        net: events.with_losses(net),
    })
}

/// The per-risk layer's cession and what it leaves for the cat stage.
#[derive(Debug, Clone, PartialEq)]
pub struct PerRiskInuring {
    /// Each year's ceded loss to the per-risk layer, at its share.
    pub ceded: Vec<f64>,
    /// Each year's ceded loss by event, at its share, in the events' order.
    pub ceded_by_event: Vec<Vec<f64>>,
    /// Each event's loss net of the per-risk cession: the cat stage's
    /// gross, with the events' times when they were given.
    pub net: EventSet,
}

/// Applies the per-risk excess of loss `layer` to years of events of risk
/// losses (`years[i][e]` the losses of the risks hit by event `e` of year
/// `i`, events in order), with `event_limit` capping the sum of one
/// event's per-risk recoveries (at 100%, before the layer's annual terms),
/// and returns its cession and the net events.
///
/// Each risk's recovery is the layer's occurrence terms on its loss; the
/// event's recoveries are summed and capped at the event limit; the
/// layer's annual terms (deductible, corridor, annual limit, at its share)
/// then use up the events' capped recoveries in order, as they use up a
/// year's occurrences ([`Layer::ceded_by_event`]). The net event is the
/// event's gross less its cession. `times`, when given, are each event's
/// time in the year and pass to the net event set.
///
/// The layer must be on the loss basis without reinstatements pro rata as
/// to time, an nth-event or top-and-drop cover or a scope, which read the
/// order or labels of whole events; an event limit must be at least 0.
///
/// ```
/// use prospicio_aggregate::per_risk::per_risk_inuring;
/// use prospicio_aggregate::{Layer, Tower};
///
/// // One event hits three risks of 12, 8 and 15; a 5 xs 5 per-risk layer
/// // recovers 5, 3 and 5, capped at 10 for the event.
/// let per_risk = Layer::xol("PR", 5.0, 5.0).unwrap();
/// let r = per_risk_inuring(&per_risk, Some(10.0), &[vec![vec![12.0, 8.0, 15.0]]], None, 0)
///     .unwrap();
/// assert_eq!(r.ceded, [10.0]);
/// assert_eq!(r.net.events(0), [25.0]);
/// // The cat layer above sees the event net of the per-risk cession.
/// let cat = Tower::new(vec![Layer::xol("Cat", 20.0, 10.0).unwrap()]).unwrap();
/// assert_eq!(cat.ceded(r.net.events(0)), [15.0]);
/// ```
pub fn per_risk_inuring(
    layer: &Layer,
    event_limit: Option<f64>,
    years: &[Vec<Vec<f64>>],
    times: Option<&[Vec<f64>]>,
    seed: u64,
) -> Result<PerRiskInuring> {
    check_per_risk(layer, event_limit)?;
    if let Some(t) = times
        && (t.len() != years.len() || t.iter().zip(years).any(|(t, y)| t.len() != y.len()))
    {
        return Err(Error::Data(
            "give one time for each event of each year".into(),
        ));
    }
    let cap = event_limit.unwrap_or(f64::INFINITY);
    let mut ceded = Vec::with_capacity(years.len());
    let mut by_event = Vec::with_capacity(years.len());
    let mut net = Vec::with_capacity(years.len());
    for year in years {
        let mut recovery = 0.0;
        let mut before = 0.0;
        let mut row = Vec::with_capacity(year.len());
        let mut net_row = Vec::with_capacity(year.len());
        for risks in year {
            if let Some(&x) = risks.iter().find(|x| !(x.is_finite() && **x >= 0.0)) {
                return Err(Error::InvalidParameter {
                    name: "losses",
                    value: x,
                    reason: "must be finite and non-negative",
                });
            }
            let event: f64 = risks.iter().map(|&x| layer.recovery(x)).sum();
            recovery += event.min(cap);
            let after = layer.share * layer.after_terms(recovery);
            let c = after - before;
            before = after;
            row.push(c);
            net_row.push(risks.iter().sum::<f64>() - c);
        }
        ceded.push(before);
        by_event.push(row);
        net.push(net_row);
    }
    let mut events = EventSet::from_years(net, seed)?;
    if let Some(t) = times {
        events = events.with_times(t.iter().flatten().copied().collect())?;
    }
    Ok(PerRiskInuring {
        ceded,
        ceded_by_event: by_event,
        net: events,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tower;
    use prospicio_core::StreamRng;

    /// Years of events of risk losses, a few risks an event.
    fn years(n: usize, risks: usize, seed: u64) -> Vec<Vec<Vec<f64>>> {
        (0..n as u64)
            .map(|i| {
                let mut rng = StreamRng::new(seed, i);
                let events = (rng.next_open01() * 4.0) as usize;
                (0..events)
                    .map(|_| {
                        let k = 1 + (rng.next_open01() * risks as f64) as usize;
                        (0..k).map(|_| -20.0 * rng.next_open01().ln()).collect()
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn one_risk_an_event_is_an_occurrence_layer_inuring() {
        let ys = years(2_000, 1, 3);
        let per_risk = Layer::xol("PR", 30.0, 10.0)
            .unwrap()
            .aggregate_limit(60.0)
            .unwrap();
        let cat = Layer::xol("Cat", 40.0, 25.0).unwrap();
        let r = per_risk_inuring(&per_risk, None, &ys, None, 0).unwrap();
        let tower = Tower::inuring(vec![vec![per_risk.clone()], vec![cat.clone()]]).unwrap();
        let cat_alone = Tower::new(vec![cat]).unwrap();
        for (i, y) in ys.iter().enumerate() {
            let flat: Vec<f64> = y.iter().map(|e| e[0]).collect();
            let both = tower.ceded(&flat);
            assert!((r.ceded[i] - both[0]).abs() < 1e-9);
            let c = cat_alone.ceded(r.net.events(i))[0];
            assert!((c - both[1]).abs() < 1e-9, "{i}: {c} {}", both[1]);
        }
    }

    #[test]
    fn an_event_limit_of_zero_leaves_the_gross() {
        let ys = years(500, 4, 5);
        let per_risk = Layer::xol("PR", 30.0, 10.0).unwrap();
        let r = per_risk_inuring(&per_risk, Some(0.0), &ys, None, 0).unwrap();
        for (i, y) in ys.iter().enumerate() {
            assert_eq!(r.ceded[i], 0.0);
            let gross: Vec<f64> = y.iter().map(|e| e.iter().sum()).collect();
            assert_eq!(r.net.events(i), gross.as_slice());
        }
        // No event limit cedes each risk's recovery.
        let open = per_risk_inuring(&per_risk, None, &ys, None, 0).unwrap();
        for (i, y) in ys.iter().enumerate() {
            let want: f64 = y.iter().flatten().map(|&x| per_risk.recovery(x)).sum();
            assert!((open.ceded[i] - want).abs() < 1e-9);
        }
    }

    #[test]
    fn the_event_limit_caps_each_event_before_the_annual_terms() {
        let per_risk = Layer::xol("PR", 5.0, 5.0)
            .unwrap()
            .aggregate_limit(16.0)
            .unwrap();
        // Recoveries 5 + 3 + 5 = 13, capped at 10; then 5 + 5 = 10; the
        // annual limit of 16 leaves 6 for the second event.
        let ys = vec![vec![vec![12.0, 8.0, 15.0], vec![20.0, 11.0]]];
        let t = vec![vec![0.2, 0.7]];
        let r = per_risk_inuring(&per_risk, Some(10.0), &ys, Some(&t), 0).unwrap();
        assert_eq!(r.ceded_by_event[0], [10.0, 6.0]);
        assert_eq!(r.net.events(0), [25.0, 25.0]);
        assert_eq!(r.net.times(0), Some(&[0.2, 0.7][..]));
        // Checks.
        assert!(per_risk_inuring(&per_risk, Some(-1.0), &ys, None, 0).is_err());
        assert!(per_risk_inuring(&per_risk, None, &[vec![vec![-1.0]]], None, 0).is_err());
        assert!(per_risk_inuring(&per_risk, None, &ys, Some(&[vec![0.1]]), 0).is_err());
        let surplus = Layer::surplus("S", 1.0, 2.0).unwrap();
        assert!(per_risk_inuring(&surplus, None, &ys, None, 0).is_err());
        let nth = Layer::xol("N", 5.0, 5.0)
            .unwrap()
            .nth_event(2, 5.0)
            .unwrap();
        assert!(per_risk_inuring(&nth, None, &ys, None, 0).is_err());
    }
}
