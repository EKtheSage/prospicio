// The built package as a JavaScript program uses it: `cargo xtask wasm`
// runs this under Node on target/wasm/pkg. The Rust tests in ../tests
// check the numbers against the parity rows; this checks what only
// JavaScript sees: the names, the argument and result types, thrown errors
// and the package's entry points.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..", "..");
const pkg = process.env.PROSPICIO_WASM_PKG ?? join(root, "target", "wasm", "pkg");
const require = createRequire(import.meta.url);
const p = require(pkg);

/** GenIns as columns, from the repository's data file. */
function genins() {
  const rows = readFileSync(join(root, "validation", "data", "genins.csv"), "utf8")
    .split("\n")
    .filter((l) => l && !l.startsWith("#"))
    .slice(1)
    .map((l) => l.split(",").map(Number));
  return {
    origin: rows.map((r) => r[0]),
    development: rows.map((r) => r[1]),
    value: rows.map((r) => r[2]),
  };
}

/** A reference row's expected value. */
function reference(file, pick) {
  const lines = readFileSync(join(root, "validation", "reference", file), "utf8")
    .split("\n")
    .filter((l) => l && !l.startsWith("#"));
  const header = lines[0].split(",");
  for (const line of lines.slice(1)) {
    const row = Object.fromEntries(line.split(",").slice(0, header.length).map((v, i) => [header[i], v]));
    if (pick(row)) return Number(row.expected);
  }
  throw new Error(`no such row in ${file}`);
}

const near = (got, want, rel = 1e-9) =>
  assert.ok(Math.abs(got - want) <= rel * Math.abs(want), `got ${got}, want ${want}`);

test("the package names its version and entry points", () => {
  const manifest = JSON.parse(readFileSync(join(pkg, "package.json"), "utf8"));
  assert.equal(p.version(), manifest.version);
  for (const entry of [manifest.main, manifest.module, manifest.types, manifest.exports["./web"].default]) {
    assert.ok(readFileSync(join(pkg, entry)).length > 0, entry);
  }
});

test("Mack on GenIns matches R ChainLadder", () => {
  const tri = p.Triangle.fromLong(genins());
  assert.deepEqual([...tri.shape], [1, 1, 10, 10]);
  assert.deepEqual(tri.columns, ["value"]);
  assert.equal(tri.origins[0], "2001");
  const cl = p.chainLadder(tri, "value");
  const total = (row) => row.dataset === "genins" && row.method === "chain_ladder" && row.quantity === "total_reserve";
  near(cl.totals.reserve[0], reference("reserving_chainladder_r.csv", total));
  assert.ok(cl.byOrigin.reserve instanceof Float64Array);
  assert.equal(cl.byOrigin.origin.length, 10);
  const mack = p.mack(tri, "value", {});
  const se = (row) => row.dataset === "genins" && row.method === "mack" && row.quantity === "total_standard_error";
  near(mack.totals.standard_error[0], reference("reserving_chainladder_r.csv", se));
  // A constant tail raises every ultimate by its factor.
  const tailed = p.chainLadder(tri, "value", { tail: 1.05 });
  near(tailed.totals.ultimate[0], 1.05 * cl.totals.ultimate[0]);
  tri.free();
});

test("the bootstrap is reproducible by seed and typed arrays go in", () => {
  const g = genins();
  const tri = p.Triangle.fromLong({
    origin: Float64Array.from(g.origin),
    development: Uint32Array.from(g.development),
    values: { paid: Float64Array.from(g.value) },
  });
  const a = p.odpBootstrap(tri, "paid", { nSims: 300, seed: 3 });
  const b = p.odpBootstrap(tri, "paid", { nSims: 300, seed: 3 });
  const c = p.odpBootstrap(tri, "paid", { nSims: 300, seed: 4 });
  assert.deepEqual(a.reserves.dims, ["origin"]);
  assert.equal(a.reserves.nSims, 300);
  assert.deepEqual(a.reserves.total(), b.reserves.total());
  assert.notDeepEqual(a.reserves.total(), c.reserves.total());
  assert.ok(a.reserves.tvar(0.99) >= a.reserves.var(0.99));
  assert.equal(a.reserves.summary().origin.length, 10);
});

test("an error from the core is a thrown Error with its message", () => {
  const tri = p.Triangle.fromLong(genins());
  assert.throws(() => p.chainLadder(tri, "incurred"), (e) => e instanceof Error && /incurred/.test(e.message));
  assert.throws(() => p.odpBootstrap(tri, "value", { nSim: 500 }), /unknown field "nSim"/);
  assert.throws(() => p.Triangle.fromLong({ origin: [2020], development: [12] }), /value/);
  assert.throws(() => p.Dist.fromJson({ family: "lognormal" }), Error);
});

test("a severity, an aggregate, a tower and a price", () => {
  const sev = p.Dist.fromJson({
    format: "risk_rs.distribution", format_version: 1, family: "lognormal", meanlog: 4, sdlog: 1,
  });
  near(sev.mean(), Math.exp(4.5), 1e-14);
  assert.ok(sev.lev(100) < sev.mean() && sev.tvar(0.99) > sev.quantile(0.99));
  const n = p.Count.poisson(5);
  const agg = p.fft(n, sev);
  near(agg.mean(), 5 * sev.mean(), 1e-3);
  assert.ok(agg.probs() instanceof Float64Array && agg.aliasingError < 1e-9);
  const events = p.simulateEvents(n, sev, { nSims: 2000, seed: 1 });
  const tower = p.Tower.fromJson(p.Tower.fromJson(towerJson()).toJson());
  const ceded = tower.apply(events);
  assert.equal(ceded.nSims, 2000);
  assert.ok(ceded.components.length >= 3);
  const curve = p.oep(n, sev, [100, 500, 1000]);
  assert.ok(curve[0] > curve[1] && curve[1] > curve[2]);
  near(p.oep(n, sev, p.occurrencePml(n, sev, [0.01]))[0], 0.01, 1e-9);
  const assets = p.Distortion.fromName("tvar", 0.99);
  const quote = p.priceAtCostOfCapital(events.totals().total(), 0.1, assets);
  near(quote.returnOnCapital, 0.1, 1e-12);
  assert.ok(quote.premium > quote.expectedLoss && quote.assets > quote.premium);
  const wang = p.price(events.totals().total(), p.Distortion.fromName("wang", 0.3), assets);
  assert.ok(wang.premium > wang.expectedLoss);
});

/** A two-layer tower's saved document, written by the Rust core's `Tower::to_json`. */
function towerJson() {
  return readFileSync(join(here, "tower.json"), "utf8");
}

/** A two-reinsurer panel on that tower's layers, as Rust's `Panel::to_json` writes it. */
function panelJson() {
  return readFileSync(join(here, "panel.json"), "utf8");
}

test("a seed or a count of years must be a number: anything else is a TypeError, never converted", () => {
  const sev = p.Dist.fromJson({
    format: "risk_rs.distribution", format_version: 1, family: "lognormal", meanlog: 5, sdlog: 1,
  });
  const events = p.simulateEvents(p.Count.poisson(3), sev, { nSims: 400, seed: 2 });
  const tower = p.Tower.fromJson(towerJson());
  const panel = p.Panel.fromJson(panelJson());
  const ceded = tower.apply(events);
  const term = tower.applyTerm(events, 2);
  const years = [[150], [900], [40, 260]];
  // A number argument's glue would read "2" as 2, true as 1 and null as 0.
  const typeError = (name) => (e) => e instanceof TypeError && new RegExp(`${name} must be a number`).test(e.message);
  for (const bad of ["2", "1", true, false, null, {}, [], 2n]) {
    const label = typeof bad === "bigint" ? `${bad}n` : JSON.stringify(bad);
    assert.throws(() => p.EventSet.fromYears(years, bad), typeError("seed"), label);
    assert.throws(() => panel.apply(ceded, bad), typeError("seed"), label);
    assert.throws(() => panel.byReinsurer(ceded, bad), typeError("seed"), label);
    assert.throws(() => tower.applyTerm(events, bad), typeError("nYears"), label);
    assert.throws(() => panel.applyTerm(term, bad), typeError("nYears"), label);
    assert.throws(() => panel.applyTerm(term, 2, bad), typeError("seed"), label);
    assert.throws(() => panel.byReinsurerTerm(term, bad), typeError("nYears"), label);
    assert.throws(() => panel.byReinsurerTerm(term, 2, bad), typeError("seed"), label);
  }
  assert.throws(() => tower.applyTerm(events), typeError("nYears"));
  // A number out of range is an Error that is not a TypeError.
  const rangeError = (e) => e instanceof Error && !(e instanceof TypeError);
  assert.throws(() => panel.apply(ceded, 1.5), (e) => rangeError(e) && /seed must be a whole number/.test(e.message));
  assert.throws(() => panel.apply(ceded, 2 ** 53), rangeError);
  assert.throws(() => tower.applyTerm(events, 0), (e) => rangeError(e) && /at least 1/.test(e.message));
  // Numbers are taken, and an omitted seed is 0.
  assert.deepEqual(panel.apply(ceded).draws(), panel.apply(ceded, 0).draws());
  assert.deepEqual(panel.applyTerm(term, 2).draws(), panel.applyTerm(term, 2, 0).draws());
  assert.equal(panel.byReinsurerTerm(term, 2, Number.MAX_SAFE_INTEGER).nSims, 200);
  assert.equal(p.EventSet.fromYears(years, 7).nSims, 3);
});

/** One component's draws, by its key as text. */
function column(pd, ...key) {
  const j = pd.components.findIndex((c) => c.length === key.length && c.every((k, i) => k === String(key[i])));
  assert.ok(j >= 0, `no component ${key}`);
  const all = pd.draws();
  return Array.from({ length: pd.nSims }, (_, i) => all[i * pd.nComponents + j]);
}

test("a structural panel: built from objects, applied with an industry loss, over a term", () => {
  const tower = p.Tower.fromJson(towerJson()); // "first" 200 xs 100, "second" 700 xs 300
  const ceded = tower.apply(p.EventSet.fromYears([[150], [900], [40, 260]]));
  const panel = new p.StructuralPanel([
    { name: "Re A", marketShare: 0.1, capital: 50, recovery: 0.25 },
    { name: "Re B", marketShare: 0.2, capital: 100, recovery: 0, collateral: 0, proRataEstate: false },
  ])
    .withLine("Re A", "first", 1)
    .withLine("Re B", "second", 1);
  assert.deepEqual(panel.reinsurers.map((r) => r.name), ["Re A", "Re B"]);
  assert.equal(panel.reinsurers[0].proRataEstate, false);
  // Both owe more than their capital in year 2 alone: (1 - 0.25) 200 and 600.
  const after = panel.apply(ceded, [100, 800, 400]);
  assert.deepEqual(column(after, "credit_loss", "first"), [0, 150, 0]);
  assert.deepEqual(column(after, "credit_loss", "second"), [0, 600, 0]);
  const by = panel.byReinsurer(ceded, new Float64Array([100, 800, 400]));
  assert.deepEqual(by.dims, ["kind", "reinsurer"]);
  assert.deepEqual(column(by, "default", "Re A"), [0, 1, 0]);
  // A term of two paths: path 0 cedes 50 then 160 to "first"; the industry
  // loss is path-major, so Re A fails in path 0's second year alone.
  const term = tower.applyTerm(p.EventSet.fromYears([[150], [900], [40, 260], [500]]), 2);
  const sole = new p.StructuralPanel([{ name: "Re A", marketShare: 0.1, capital: 50, recovery: 0.25 }])
    .withLine("Re A", "first", 1);
  const termAfter = sole.applyTerm(term, 2, [0, 600, 0, 0]);
  assert.deepEqual(column(termAfter, "credit_loss", "first", 1), [0, 0]);
  assert.deepEqual(column(termAfter, "credit_loss", "first", 2), [120, 0]);
  const termBy = sole.byReinsurerTerm(term, 2, [0, 600, 0, 0]);
  assert.deepEqual(termBy.dims, ["kind", "reinsurer", "year"]);
  // What JavaScript would convert is refused.
  assert.throws(() => new p.StructuralPanel([{ name: "Re A", marketShare: "0.1", capital: 50, recovery: 0 }]), /reinsurer 0/);
  assert.throws(() => new p.StructuralPanel([{ name: "Re A", marketshare: 0.1, capital: 50, recovery: 0 }]), /unknown field/);
  assert.throws(() => sole.withLine("Re A", "second", "1"), TypeError);
  assert.throws(() => sole.apply(ceded, ["100", 800, 400]), TypeError);
  assert.throws(() => sole.apply(ceded, [100, 800]), /3 simulated years/);
  assert.throws(() => sole.applyTerm(term, "2", [0, 0, 0, 0]), TypeError);
});

test("a set-off, a default factor and a long payout: built, inspected, saved and applied", () => {
  const tower = p.Tower.fromJson(towerJson());
  const panel = p.Panel.fromJson(panelJson());
  const ceded = tower.apply(p.EventSet.fromYears([[150], [900], [40, 260], [500]]));
  assert.equal(panel.setoff, undefined);
  assert.equal(panel.factor.kind, "gaussian");
  const setoff = p.Setoff.counterparty()
    .withBrokerage()
    .withReinstatementPremiums()
    .withUnpaidPremium("first", 2)
    .withSwingPaid("second", 1.5);
  assert.equal(setoff.scope, "counterparty");
  assert.deepEqual(setoff.counts, ["reinstatement_premium", "brokerage"]);
  assert.deepEqual(setoff.unpaidPremiums, [{ layer: "first", amount: 2 }]);
  assert.deepEqual(setoff.swingPaid, [{ layer: "second", amount: 1.5 }]);
  assert.equal(p.Setoff.perLayer().scope, "per_layer");
  const t = p.DefaultFactor.studentT(4);
  assert.deepEqual([t.kind, t.df, t.theta], ["student_t", 4, undefined]);
  const c = p.DefaultFactor.clayton(2);
  assert.deepEqual([c.kind, c.df, c.theta], ["clayton", undefined, 2]);
  // Saved: a set-off at version 2, a t or Clayton factor at version 3, the
  // Gaussian factor not at all; read back, each is the same.
  const withSetoff = panel.withSetoff(setoff);
  assert.equal(JSON.parse(withSetoff.toJson()).format_version, 2);
  assert.ok(p.Panel.fromJson(withSetoff.toJson()).setoff.equals(setoff));
  const withT = panel.withFactor(t);
  assert.deepEqual(JSON.parse(withT.toJson()).factor, { df: 4, kind: "student_t" });
  assert.equal(JSON.parse(withT.toJson()).format_version, 3);
  assert.ok(p.Panel.fromJson(withT.toJson()).factor.equals(t));
  assert.equal(panel.withFactor(p.DefaultFactor.gaussian()).toJson(), panel.toJson());
  // A payout of one period draws as apply does; a longer one adds a period.
  const both = withSetoff.withFactor(c);
  const once = new p.Payout([1]);
  assert.deepEqual(both.applyPayout(ceded, once, 7).draws(), both.apply(ceded, 7).draws());
  const long = new p.Payout(new Float64Array([0.5, 0.5])).withLayer("second", [0.25, 0.25, 0.5]);
  assert.equal(long.periods, 3);
  assert.deepEqual(Array.from(long.shares), [0.5, 0.5]);
  assert.deepEqual(long.layers.map((l) => [l.layer, Array.from(l.shares)]), [["second", [0.25, 0.25, 0.5]]]);
  assert.equal(both.applyPayout(ceded, long, 7).nSims, 4);
  assert.equal(both.byReinsurerPayout(ceded, long).nSims, 4);
  assert.deepEqual(both.byReinsurerPayout(ceded, long).draws(), both.byReinsurerPayout(ceded, long, 0).draws());
  // What JavaScript would convert is refused, and Rust's checks hold.
  assert.throws(() => p.DefaultFactor.studentT("4"), TypeError);
  assert.throws(() => p.DefaultFactor.clayton(null), TypeError);
  assert.throws(() => p.DefaultFactor.studentT(0.2), /df/);
  assert.throws(() => p.DefaultFactor.clayton(0), /theta/);
  assert.throws(() => p.Setoff.perLayer().withUnpaidPremium("first", "2"), TypeError);
  assert.throws(() => p.Setoff.perLayer().withSwingPaid("first", -1), /non-negative/);
  assert.throws(() => new p.Payout([0.5, "0.5"]), TypeError);
  assert.throws(() => new p.Payout([0.5, 0.4]), /sum/);
  assert.throws(() => both.applyPayout(ceded, long, "7"), TypeError);
  // Layer names must be string primitives: a number, a boolean or a boxed
  // String throws a TypeError, and a normal name still works afterwards.
  for (const bad of [1, true, null, undefined, new String("A"), {}]) {
    const layerError = (e) => e instanceof TypeError && /layer must be a string/.test(e.message);
    assert.throws(() => p.Setoff.perLayer().withUnpaidPremium(bad, 1), layerError);
    assert.throws(() => p.Setoff.perLayer().withSwingPaid(bad, 1), layerError);
    assert.throws(() => once.withLayer(bad, [1]), layerError);
  }
  assert.deepEqual(p.Setoff.perLayer().withUnpaidPremium("A", 0.5).unpaidPremiums, [{ layer: "A", amount: 0.5 }]);
  assert.equal(once.withLayer("A", [1]).layers.length, 1);
  // A continuous number's error does not ask for a whole number.
  for (const call of [
    () => p.DefaultFactor.studentT("0.5"),
    () => p.DefaultFactor.clayton("0.5"),
    () => p.Setoff.perLayer().withUnpaidPremium("A", "0.5"),
    () => p.Setoff.perLayer().withSwingPaid("A", "0.5"),
  ]) {
    assert.throws(call, (e) => e instanceof TypeError && /must be a number, got string/.test(e.message) && !/whole/.test(e.message));
  }
  assert.equal(p.DefaultFactor.studentT(0.5).df, 0.5);
  // Seeds and year counts keep their whole-number message.
  assert.throws(() => both.applyPayout(ceded, long, "7"), /whole number/);
});

test("a labelled structural example, from the events to the panel's results", () => {
  // Year 1: a wind loss of 15 and a flood loss of 12; year 2: wind 25.
  const events = p.EventSet.fromYears([[15, 12], [25]]).withLabels({ peril: ["wind", "flood", "wind"] });
  const layer = {
    aggregate_deductible: 0, aggregate_limit: "inf", attachment: 10, basis: "loss", limit: 10,
    name: "10x10", premium: 0, pro_rata_time: false, reinstatement_rates: [], share: 1,
  };
  const tower = p.Tower.fromJson({ format: "risk_rs.tower", format_version: 1, stages: [[layer]] });
  const ceded = tower.apply(events);
  assert.deepEqual(ceded.dims, ["kind", "layer", "peril"]);
  assert.deepEqual(column(ceded, "ceded", "10x10", "flood"), [2, 0]);
  assert.deepEqual(column(ceded, "ceded", "10x10", "wind"), [5, 10]);
  const panel = new p.StructuralPanel([
    { name: "Re A", marketShare: 0.1, capital: 50, recovery: 0 },
    { name: "Re B", marketShare: 0.2, capital: 1000, recovery: 0 },
  ])
    .withLine("Re A", "10x10", 0.5)
    .withLine("Re B", "10x10", 0.5);
  // Re A owes 0.1 x 600 = 60 > 50 in year 1 and fails; Re B owes 120 < 1000.
  // Its half of the 7 ceded is lost, summed across the perils.
  const after = panel.apply(ceded, [600, 0]);
  assert.deepEqual(after.dims, ["kind", "layer", "peril"]);
  assert.deepEqual(column(after, "credit_loss", "10x10", ""), [3.5, 0]);
  assert.deepEqual(column(after, "ceded", "10x10", "wind"), [5, 10]);
  // The tower's labelled components keep their order; the panel's new
  // ones follow with an empty label.
  assert.deepEqual(after.components, [
    ["gross", "ground_up", "flood"], ["gross", "ground_up", "wind"],
    ["ceded", "10x10", "flood"], ["ceded", "10x10", "wind"],
    ["net", "retained", "flood"], ["net", "retained", "wind"],
    ["credit_loss", "10x10", ""], ["recovered", "10x10", ""], ["net_after_default", "retained", ""],
  ]);
  assert.deepEqual(column(after, "recovered", "10x10", ""), [3.5, 10]);
  assert.deepEqual(column(after, "net_after_default", "retained", ""), [23.5, 15]);
  const by = panel.byReinsurer(ceded, [600, 0]);
  assert.deepEqual(by.dims, ["kind", "reinsurer"]);
  assert.deepEqual(column(by, "default", "Re A"), [1, 0]);
  assert.deepEqual(column(by, "default", "Re B"), [0, 0]);
  assert.deepEqual(column(by, "credit_loss", "Re A"), [3.5, 0]);
  // Names must be strings and a line a number above 0 and at most 1.
  const bare = new p.StructuralPanel([{ name: "Re A", marketShare: 0.1, capital: 50, recovery: 0 }]);
  for (const bad of [1, null, undefined, true, {}]) {
    assert.throws(() => bare.withLine(bad, "10x10", 0.5), (e) => e instanceof TypeError && /reinsurer must be a string/.test(e.message));
    assert.throws(() => bare.withLine("Re A", bad, 0.5), (e) => e instanceof TypeError && /layer must be a string/.test(e.message));
  }
  assert.throws(() => bare.withLine("Re A", "10x10", "0.5"), (e) => e instanceof TypeError && /line must be a number above 0 and at most 1/.test(e.message));
  for (const bad of [0, -0.5, 1.5, NaN]) {
    assert.throws(() => bare.withLine("Re A", "10x10", bad), (e) => e instanceof RangeError && /line must be above 0 and at most 1/.test(e.message));
  }
  assert.equal(bare.withLine("Re A", "10x10", 0.5).reinsurers.length, 1);
  assert.throws(() => p.EventSet.fromYears([[15]]).withLabels({ peril: [1] }), TypeError);
  assert.throws(() => p.EventSet.fromYears([[15]]).withLabels([["peril", ["wind"]]]), TypeError);
});
